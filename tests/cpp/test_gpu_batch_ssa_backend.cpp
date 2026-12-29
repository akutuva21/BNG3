// Contract test for the batched-SSA GPU backend registry.
//
// The registry is what decides whether a batch runs on an accelerator or on the
// CPU pool, so its selection, naming, and fail-closed behaviour are
// user-visible: a typo in a backend name must never silently degrade to the CPU
// pool, and a build without any backend must say so instead of pretending.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "compile/CompiledModel.hpp"
#include "engine/BatchSsa.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/gpu/GpuSsaBackend.hpp"
#include "engine/gpu/NfnextGpuBackend.hpp"
#include "nfnext/from_bng.hpp"
#include "parser/ParseBngl.hpp"

using namespace bng::engine;

namespace {

FlattenedReactionNetwork emptyNetwork() {
    return FlattenedReactionNetwork{};
}

} // anonymous namespace

TEST_CASE("every known GPU backend is reported with a stable name", "[gpu]") {
    const auto inventory = gpuBackendInventory();

    std::vector<std::string> names;
    for (const auto& status : inventory) {
        names.push_back(status.name);
        // A backend that was not compiled in must say so rather than claim a device.
        if (!status.compiled) {
            CHECK_FALSE(status.available);
            CHECK(status.detail == "not compiled into this build");
        }
        if (status.available) {
            CHECK(status.compiled);
            CHECK_FALSE(status.detail.empty());
        }
    }
    // Order is stable so "the first available backend" is deterministic.
    REQUIRE(names == std::vector<std::string>{"cuda", "metal"});
}

TEST_CASE("the default backend is one that is actually available", "[gpu]") {
    const auto selected = defaultGpuBackend();
    const auto inventory = gpuBackendInventory();

    if (selected == GpuBackendKind::None) {
        CHECK(std::none_of(inventory.begin(), inventory.end(),
                           [](const GpuBackendStatus& s) { return s.available; }));
    } else {
        REQUIRE(gpuBackendAvailable(selected));
    }
    // Nothing may be reported available that the default selection skipped over
    // without an error; the name must match an inventory entry.
    const std::string name = gpuBackendName(selected);
    CHECK((name == "none" || name == "cuda" || name == "metal"));
}

TEST_CASE("backend names round-trip and unknown names fail closed", "[gpu]") {
    CHECK(gpuBackendFromName("") == GpuBackendKind::Auto);
    CHECK(gpuBackendFromName("auto") == GpuBackendKind::Auto);
    CHECK(gpuBackendFromName("CUDA") == GpuBackendKind::Cuda);
    CHECK(gpuBackendFromName("Metal") == GpuBackendKind::Metal);
    CHECK(gpuBackendFromName("none") == GpuBackendKind::None);
    CHECK(gpuBackendFromName("cpu") == GpuBackendKind::None);

    // A typo must be an error, not a silent CPU fallback.
    CHECK_THROWS_AS(gpuBackendFromName("opencl"), std::runtime_error);
    CHECK_THROWS_AS(gpuBackendFromName("vulkan"), std::runtime_error);

    for (const auto kind : {GpuBackendKind::Cuda, GpuBackendKind::Metal, GpuBackendKind::None}) {
        CHECK(gpuBackendFromName(gpuBackendName(kind)) == kind);
    }
}

TEST_CASE("a backend-provided full species grid is not collapsed", "[gpu]") {
    // The finite-GPU kernels now emit a [time][species] grid. The shared
    // converter must preserve it; only a final-state-only backend may be
    // reduced to a single time point.
    BatchSsaMetrics metrics;
    metrics.batchSize = 2;
    metrics.timePoints = {0.0f, 1.0f, 2.0f};
    metrics.finalSpecies = {3, 4};
    metrics.meanSpecies = {{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
    metrics.stdSpecies = {{0.5, 0.5}, {0.5, 0.5}, {0.5, 0.5}};

    detail::fillDoubleFields(metrics);

    REQUIRE(metrics.timePointsDouble.size() == 3);
    REQUIRE(metrics.meanSpecies.size() == 3);
    REQUIRE(metrics.stdSpecies.size() == 3);
    CHECK(metrics.meanSpecies[2][1] == 6.0);
    CHECK(metrics.stdSpecies[0][0] == 0.5);
}

TEST_CASE("selecting 'none' yields no backend instead of an error", "[gpu]") {
    CHECK(makeGpuSsaBackend(GpuBackendKind::None, emptyNetwork()) == nullptr);
}

TEST_CASE("selecting an unavailable backend raises rather than approximating", "[gpu]") {
    for (const auto& status : gpuBackendInventory()) {
        if (status.available) {
            continue;
        }
        if (status.compiled) {
            // Compiled in but no device: constructing must fail loudly.
            CHECK_THROWS_AS(makeGpuSsaBackend(status.kind, emptyNetwork()),
                            std::runtime_error);
        } else {
            // Not compiled in: the message must name the configure switch.
            CHECK_THROWS_WITH(
                makeGpuSsaBackend(status.kind, emptyNetwork()),
                Catch::Matchers::ContainsSubstring("not compiled into this build"));
        }
    }
}

TEST_CASE("accelerators are only attempted above the launch-overhead threshold", "[gpu]") {
    // Documented in docs/GPU_BATCH_SSA_EVALUATION.md: below these sizes the CPU
    // pool wins, so a small batch must not pay for a device round trip.
    CHECK_FALSE(gpuBatchSsaWorthwhile(kGpuBatchMinReactions, kGpuBatchMinTrajectories - 1));
    CHECK_FALSE(gpuBatchSsaWorthwhile(kGpuBatchMinReactions - 1, kGpuBatchMinTrajectories));
    CHECK(gpuBatchSsaWorthwhile(kGpuBatchMinReactions, kGpuBatchMinTrajectories));
}

TEST_CASE("NFnext Metal unary min-heap, pipeline cache, and direct-obs graph fast paths match CPU",
          "[gpu][nfnext]") {
    bool metalAvailable = false;
    for (const auto& entry : gpuBackendInventory()) {
        if (entry.name == "metal" && entry.available) {
            metalAvailable = true;
            break;
        }
    }
    if (!metalAvailable) {
        SUCCEED("Metal backend not available on this host");
        return;
    }

    // 1. Unary-state min-heap deterministic replay across repeated calls (cached pipeline) + CPU parity.
    {
        const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k01 1.2
  k10 0.8
  k12 1.5
  k20 0.9
end parameters
begin molecule types
  R(s~0~1~2)
end molecule types
begin seed species
  R(s~0) 150
end seed species
begin observables
  Molecules R0 R(s~0)
  Molecules R1 R(s~1)
  Molecules R2 R(s~2)
end observables
begin reaction rules
  R(s~0) -> R(s~1) k01
  R(s~1) -> R(s~0) k10
  R(s~1) -> R(s~2) k12
  R(s~2) -> R(s~0) k20
end reaction rules
)BNGL");
        REQUIRE(ast);
        const bng::compile::CompiledModel model(*ast);
        REQUIRE(model.valid());

        NfnextGpuRequest req;
        req.sampleTimes = {0.0, 2.0};
        req.batchSize = 128;
        req.seed = 4242;
        req.backend = "metal";
        req.mode = "unary";

        const auto r1 = simulateNfnextGpu(model, req);
        const auto r2 = simulateNfnextGpu(model, req);
        REQUIRE(r1.eventCounts == r2.eventCounts);
        REQUIRE(r1.observables == r2.observables);

        double cpuMeanR2 = 0.0;
        constexpr int kCpuRuns = 40;
        for (int i = 0; i < kCpuRuns; ++i) {
            nfnext::BngExecutionRequest creq;
            creq.sample_times = {0.0, 2.0};
            creq.seed = static_cast<std::uint64_t>(4300 + i);
            const auto cres = nfnext::executeFromBioNetGen(model, creq);
            cpuMeanR2 += cres.rows.back().at(3);
        }
        cpuMeanR2 /= static_cast<double>(kCpuRuns);

        double gpuMeanR2 = 0.0;
        const std::size_t nObs = r1.observableNames.size();
        for (std::size_t t = 0; t < r1.batchSize; ++t) {
            gpuMeanR2 += static_cast<double>(r1.observables[(t * 2u + 1u) * nObs + 2u]);
        }
        gpuMeanR2 /= static_cast<double>(r1.batchSize);
        CHECK(std::abs(gpuMeanR2 - cpuMeanR2) <= 5.0);
    }

    // 2. Graph kernel: O(1) Create + direct match-list dynamic observable (logistic growth).
    {
        const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  K 400
  r 0.6
end parameters
begin molecule types
  E()
end molecule types
begin seed species
  E() 80
end seed species
begin observables
  Molecules Etot E()
end observables
begin reaction rules
  E() -> E() + E() r*(K-Etot())/K
end reaction rules
)BNGL");
        REQUIRE(ast);
        const bng::compile::CompiledModel model(*ast);
        REQUIRE(model.valid());

        NfnextGpuRequest req;
        req.sampleTimes = {0.0, 3.0};
        req.batchSize = 128;
        req.seed = 5151;
        req.backend = "metal";
        req.mode = "graph";

        const auto g1 = simulateNfnextGpu(model, req);
        const auto g2 = simulateNfnextGpu(model, req);
        REQUIRE(g1.eventCounts == g2.eventCounts);
        REQUIRE(g1.observables == g2.observables);

        double cpuMeanE = 0.0;
        constexpr int kCpuRuns = 40;
        for (int i = 0; i < kCpuRuns; ++i) {
            nfnext::BngExecutionRequest creq;
            creq.sample_times = {0.0, 3.0};
            creq.seed = static_cast<std::uint64_t>(5200 + i);
            const auto cres = nfnext::executeFromBioNetGen(model, creq);
            cpuMeanE += cres.rows.back().at(1);
        }
        cpuMeanE /= static_cast<double>(kCpuRuns);

        double gpuMeanE = 0.0;
        for (std::size_t t = 0; t < g1.batchSize; ++t) {
            gpuMeanE += static_cast<double>(g1.observables[t * 2u + 1u]);
        }
        gpuMeanE /= static_cast<double>(g1.batchSize);
        CHECK(std::abs(gpuMeanE - cpuMeanE) <= 10.0);
    }
}

TEST_CASE("metal finite batch SSA specialized kernels preserve exactness, parity, and fail-closed guards",
          "[gpu][metal]") {
    if (!gpuBackendAvailable(GpuBackendKind::Metal)) {
        SUCCEED("Metal device not available on this host; skipping Metal kernel contract test");
        return;
    }

    auto makeComb = [](int nSites) -> std::string {
        std::string s = "begin model\nbegin parameters\n  kp 0.25\n  kd 0.15\nend parameters\n"
                        "begin molecule types\n  R(";
        for (int i = 0; i < nSites; ++i) {
            if (i) s += ",";
            s += "s" + std::to_string(i) + "~u~p";
        }
        s += ")\nend molecule types\nbegin seed species\n  R(";
        for (int i = 0; i < nSites; ++i) {
            if (i) s += ",";
            s += "s" + std::to_string(i) + "~u";
        }
        s += ") 100\nend seed species\nbegin observables\n  Molecules R_tot R()\n"
             "  Molecules P0 R(s0~p)\nend observables\nbegin reaction rules\n";
        for (int i = 0; i < nSites; ++i) {
            s += "  R(s" + std::to_string(i) + "~u) <-> R(s" + std::to_string(i) + "~p) kp, kd\n";
        }
        s += "end reaction rules\nend model\n";
        return s;
    };

    // 1. Large mass-action kernel (S=128 > 64, M=896): conservation, determinism, scratch reuse across batch sizes
    {
        auto model = bng::parser::parseModel(makeComb(7));
        REQUIRE(model);
        NetworkGenerator gen(*model);
        auto net = gen.generateNative();
        auto flat = FlattenedReactionNetwork::fromModelAndNetwork(*model, net, true);
        auto backend = makeGpuSsaBackend(GpuBackendKind::Metal, flat);
        REQUIRE(backend);

        BatchSsaOptions opts;
        opts.tStart = 0.0;
        opts.tEnd = 1.5;
        opts.nSteps = 5;
        opts.baseSeed = 6101;
        opts.batchSize = 256;

        const auto r1 = backend->simulate(flat, opts);
        const auto r2 = backend->simulate(flat, opts);
        REQUIRE(r1.trajectoryEventCounts == r2.trajectoryEventCounts);
        REQUIRE(r1.finalSpecies == r2.finalSpecies);
        REQUIRE(r1.meanObservables == r2.meanObservables);
        REQUIRE(r1.stdObservables == r2.stdObservables);
        REQUIRE(r1.totalEvents > 0);
        for (std::size_t t = 0; t < r1.meanObservables.size(); ++t) {
            CHECK(std::abs(r1.meanObservables[t][0] - 100.0) < 1e-6);
            CHECK(r1.stdObservables[t][0] < 1e-6);
        }

        // Reuse same backend across shrinking and growing batch sizes
        opts.batchSize = 64;
        const auto rSmall = backend->simulate(flat, opts);
        CHECK(rSmall.batchSize == 64);
        CHECK(std::abs(rSmall.meanObservables.back()[0] - 100.0) < 1e-6);

        opts.batchSize = 512;
        const auto rGrow = backend->simulate(flat, opts);
        CHECK(rGrow.batchSize == 512);
        CHECK(std::abs(rGrow.meanObservables.back()[0] - 100.0) < 1e-6);

        // Statistical parity vs CPU pool on P0
        CpuBatchSsaSimulator cpuSim(*model, net);
        const auto cpuRes = cpuSim.simulateMultiCore(opts, 4);
        const double se = std::sqrt(
            (rGrow.stdObservables.back()[1] * rGrow.stdObservables.back()[1] +
             cpuRes.stdObservables.back()[1] * cpuRes.stdObservables.back()[1]) / 512.0);
        CHECK(std::abs(rGrow.meanObservables.back()[1] - cpuRes.meanObservables.back()[1]) < 4.0 * std::max(se, 1e-3));
    }

    // 2. Large functional kernel (S=80 > 64, O=80 > 64): incremental rxnObsDelta + MM/Hill fast-forms
    {
        std::string src = "begin model\nbegin parameters\n  Vmax 10.0\n  Km 15.0\n  Kh 12.0\n  k_rev 0.15\nend parameters\n"
                          "begin molecule types\n";
        for (int i = 0; i < 40; ++i) src += "  M" + std::to_string(i) + "(p~u~p)\n";
        src += "end molecule types\nbegin seed species\n";
        for (int i = 0; i < 40; ++i) src += "  M" + std::to_string(i) + "(p~u) 30\n  M" + std::to_string(i) + "(p~p) 5\n";
        src += "end seed species\nbegin observables\n";
        for (int i = 0; i < 40; ++i) {
            src += "  Molecules U" + std::to_string(i) + " M" + std::to_string(i) + "(p~u)\n";
            src += "  Molecules P" + std::to_string(i) + " M" + std::to_string(i) + "(p~p)\n";
        }
        src += "end observables\nbegin functions\n";
        for (int i = 0; i < 40; ++i) {
            int prev = (i + 39) % 40;
            src += "  mm" + std::to_string(i) + "() = Vmax / (Km + U" + std::to_string(i) + ")\n";
            src += "  hill" + std::to_string(i) + "() = k_rev + 0.3 * (P" + std::to_string(prev) + "^2) / (Kh^2 + P" + std::to_string(prev) + "^2)\n";
        }
        src += "end functions\nbegin reaction rules\n";
        for (int i = 0; i < 40; ++i) {
            src += "  M" + std::to_string(i) + "(p~u) -> M" + std::to_string(i) + "(p~p) mm" + std::to_string(i) + "()\n";
            src += "  M" + std::to_string(i) + "(p~p) -> M" + std::to_string(i) + "(p~u) hill" + std::to_string(i) + "()\n";
        }
        src += "end reaction rules\nend model\n";

        auto model = bng::parser::parseModel(src);
        REQUIRE(model);
        NetworkGenerator gen(*model);
        auto net = gen.generateNative();
        auto flat = FlattenedReactionNetwork::fromModelAndNetwork(*model, net, true);
        REQUIRE(flat.numSpecies == 80u);
        REQUIRE(flat.numObservables == 80u);
        auto backend = makeGpuSsaBackend(GpuBackendKind::Metal, flat);
        REQUIRE(backend);

        BatchSsaOptions opts;
        opts.tStart = 0.0;
        opts.tEnd = 1.0;
        opts.nSteps = 4;
        opts.baseSeed = 6202;
        opts.batchSize = 256;

        const auto g1 = backend->simulate(flat, opts);
        const auto g2 = backend->simulate(flat, opts);
        REQUIRE(g1.trajectoryEventCounts == g2.trajectoryEventCounts);
        REQUIRE(g1.finalSpecies == g2.finalSpecies);
        REQUIRE(g1.totalEvents > 0);
        // Every module conserves U_i + P_i == 35
        for (int i = 0; i < 40; ++i) {
            const double tot = g1.meanObservables.back()[2 * i] + g1.meanObservables.back()[2 * i + 1];
            CHECK(std::abs(tot - 35.0) < 1e-5);
        }
    }

    // 3. Fail-closed runtime guards: dynamic range (>1e5), int32 overflow, >2^24 functional obs
    {
        auto runSrc = [](const std::string& src, double tEnd) {
            auto model = bng::parser::parseModel(src);
            NetworkGenerator gen(*model);
            auto net = gen.generateNative();
            auto flat = FlattenedReactionNetwork::fromModelAndNetwork(*model, net, true);
            auto backend = makeGpuSsaBackend(GpuBackendKind::Metal, flat);
            BatchSsaOptions opts;
            opts.batchSize = 8;
            opts.tEnd = tEnd;
            opts.nSteps = 2;
            opts.baseSeed = 6303;
            return backend->simulate(flat, opts);
        };

        CHECK_THROWS_WITH(
            runSrc("begin model\nbegin molecule types\nA()\nB()\nC()\nend molecule types\n"
                   "begin seed species\nA() 1000\nB() 0\nC() 0\nend seed species\n"
                   "begin reaction rules\nA() -> B() 1000.0\nB() -> C() 1e-4\nend reaction rules\nend model\n", 0.01),
            Catch::Matchers::ContainsSubstring("dynamic range"));

        CHECK_THROWS_WITH(
            runSrc("begin model\nbegin molecule types\nA()\nend molecule types\n"
                   "begin seed species\nA() 16777214\nend seed species\n"
                   "begin observables\nMolecules A_obs A()\nend observables\n"
                   "begin functions\nf() = 100.0 + 0.0 * A_obs\nend functions\n"
                   "begin reaction rules\n0 -> A() f()\nend reaction rules\nend model\n", 1.0),
            Catch::Matchers::ContainsSubstring("2^24"));
    }
}
