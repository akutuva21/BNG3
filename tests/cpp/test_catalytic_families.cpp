#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <algorithm>
#include <cmath>
#include <random>

#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "parser/ParseBngl.hpp"

using namespace bng;

namespace {
const std::string rule = "cat: E() + S(p~u) -> E() + S(p~p) k";
std::string source(bool on, const std::string& rules, bool fixed = false) {
    std::string s = "begin model\n";
    if (on) s += "setOption(\"FactorCatalyticFamilies\",1)\n";
    s += R"(begin parameters
 k 0.1
 q 0.1
end parameters
begin molecule types
 E(tag~a~b)
 S(tag~a~b~c,p~u~p)
end molecule types
begin seed species
 E(tag~a) 1.25
 E(tag~b) 2.75
 S(tag~a,p~u) 2
 S(tag~b,p~u) 3
 S(tag~c,p~u) 5
end seed species
begin observables
 Molecules substrate S(p~u)
 Molecules product S(p~p)
end observables
begin reaction rules
)" + rules + "\nend reaction rules\nend model\n";
    if (fixed) s.insert(s.find(" E(tag~b) 2.75") + 1, "$");
    return s;
}
}

TEST_CASE("finite catalytic rectangles preserve full ODE and analytical Jv", "[CatalyticFamily]") {
    // The catalysts are not constant: a residual first-order reaction
    // consumes them. A pool cached across callbacks would be incorrect.
    const auto rules = rule + "\nloss: E() -> 0 q";
    auto m0 = parser::parseModel(source(false, rules)), m1 = parser::parseModel(source(true, rules));
    auto n0 = engine::NetworkGenerator(*m0).generateNative(), n1 = engine::NetworkGenerator(*m1).generateNative();
    engine::OdeIntegrator a(*m0, n0), b(*m1, n1);
    REQUIRE(a.factoredReactionCount() == 0);
    REQUIRE(b.factoredReactionCount() == 6);
    REQUIRE(n1.species.size() == 8);
    REQUIRE(n0.species.size() == n1.species.size());
    REQUIRE(a.getCompiledReactions().size() == b.getCompiledReactions().size());
    const auto n = n1.species.size();
    std::mt19937_64 gen(1729);
    std::uniform_real_distribution<double> positive(0, 10), direction(-4, 4);
    std::vector<double> y(n), v(n), f(n), g(n), h(n), j(n);
    for (int trial = 0; trial < 24; ++trial) {
        for (std::size_t i = 0; i < n; ++i) { y[i] = trial == 0 ? 0 : positive(gen); v[i] = direction(gen); }
        a.derivs(0, y.data(), f.data()); b.derivs(0, y.data(), g.data());
        a.cvodeJacTimesVec(v.data(), h.data(), 0, y.data());
        b.cvodeJacTimesVec(v.data(), j.data(), 0, y.data());
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_THAT(g[i], Catch::Matchers::WithinAbs(f[i], 1e-12));
            CHECK_THAT(j[i], Catch::Matchers::WithinAbs(h[i], 1e-12));
        }
    }
    engine::OdeOptions opts;
    opts.method = "cvode"; opts.nSteps = 16; opts.tEnd = 2; opts.rtol = 1e-10; opts.atol = 1e-12;
    for (int trial = 0; trial < 4; ++trial) {
        opts.sparse = (trial % 2 == 1);
        double enzyme = 0, substrate = 0, product = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto amount = trial ? positive(gen) : n1.species.get(i).getAmount();
            const auto name = n1.species.get(i).canonicalName();
            if (name.find("E(") != std::string::npos) enzyme += amount;
            else if (name.find("p~u") != std::string::npos) substrate += amount;
            else product += amount;
            n0.species.get(i).setAmount(amount); n1.species.get(i).setAmount(amount);
        }
        const auto ref = engine::OdeIntegrator(*m0, n0).integrate(opts);
        const auto got = engine::OdeIntegrator(*m1, n1).integrate(opts);
        REQUIRE(got.timePoints == ref.timePoints); REQUIRE(got.timePoints.back() == opts.tEnd);
        for (std::size_t t = 0; t < got.timePoints.size(); ++t) {
            const double remaining = substrate * std::exp(enzyme * std::expm1(-0.1 * got.timePoints[t]));
            REQUIRE(got.concentrations[t].size() == n);
            for (std::size_t i = 0; i < n; ++i)
                CHECK_THAT(got.concentrations[t][i], Catch::Matchers::WithinAbs(ref.concentrations[t][i], 8e-8));
            CHECK_THAT(got.observables[t][0], Catch::Matchers::WithinAbs(remaining, 8e-8));
            CHECK_THAT(got.observables[t][1], Catch::Matchers::WithinAbs(product + substrate - remaining, 8e-8));
        }
    }
}

TEST_CASE("finite catalytic rectangles reject unproven semantics", "[CatalyticFamily]") {
    const auto count = [](const std::string& rules, bool fixed = false) {
        auto model = parser::parseModel(source(true, rules, fixed));
        const auto net = engine::NetworkGenerator(*model).generateNative();
        return engine::OdeIntegrator(*model, net).factoredReactionCount();
    };
    CHECK(count("a: E(tag~a) + S(p~u) -> E(tag~a) + S(p~p) k\n"
                "b: E(tag~b) + S(p~u) -> E(tag~b) + S(p~p) q") == 0);
    CHECK(count("a: E(tag~a) + S(p~u) -> E(tag~b) + S(p~p) k\n"
                "b: E(tag~b) + S(p~u) -> E(tag~a) + S(p~p) k") == 0);
    CHECK(count("twice: E() + E() + S(p~u) -> E() + E() + S(p~p) k") == 0);
    CHECK(count("clock: E() + S(p~u) -> E() + S(p~p) k*(1+time())") == 0);
    CHECK(count(rule, true) == 0);
}
