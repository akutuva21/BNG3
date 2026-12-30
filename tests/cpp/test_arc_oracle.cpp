// Independent, dependency-light oracle for the production C++ continuation entry point.
// Build standalone with ArcContinuation.cpp and DenseLinAlg.cpp, or via CTest.
#include "analysis/BifurcationAnalyzer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace bng::analysis;
namespace {
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
}
int main() {
    ArcOptions o;
    o.startParameter = -2.0; o.initialStep = 0.08; o.maxStep = 0.12; o.maxSteps = 110;
    const auto cubic = BifurcationAnalyzer::traceBranchCustom(
        [](double p, const auto& x, auto& f) {
            f[0] = p + 3*x[0] - x[0]*x[0]*x[0];
            f[1] = -2*(x[1]-x[0]);
        }, {-2,-2}, o);
    check(cubic.termination == "step_budget" && cubic.points.size() == 111, "cubic trace incomplete");
    check(cubic.foldCandidates.size() == 2, "expected exactly two cubic turns");
    bool middle = false;
    double maxResidual = 0;
    for (const auto& pt : cubic.points) {
        const double x = pt.state[0];
        check(std::abs(pt.parameter-x*x*x+3*x) < 1.1e-9 && std::abs(x-pt.state[1]) <= 1e-9, "off exact branch");
        check(pt.residualNorm <= o.residualTol && pt.planeResidual <= o.residualTol, "loose residual");
        middle |= std::abs(x)<0.5; // exact eigenvalue 3-3x^2 is positive here
        maxResidual = std::max(maxResidual, pt.residualNorm);
    }
    check(middle && cubic.points.back().state[0]>1.1, "did not traverse unstable branch");
    for (std::size_t j = 0; j < 2; ++j) {
        const double exact = j == 0 ? -1.0 : 1.0;
        const auto [a,b] = cubic.foldCandidates[j];
        check(cubic.points[a].state[0] <= exact && cubic.points[b].state[0] >= exact, "missed exact fold");
        check(std::abs(cubic.points[b].parameter+2*exact)<0.03, "inaccurate cubic turning point");
        std::cout << "cubic turn: x=[" << cubic.points[a].state[0] << "," << cubic.points[b].state[0] << "]\n";
    }
    std::cout << cubic.points.size() << " equilibrium points; maximum residual " << maxResidual << "\n";

    o = ArcOptions{};
    const auto singular = [](double p,const auto& x,auto& f) { f[0]=x[0]*x[0]-p; };
    const auto singularSeed = BifurcationAnalyzer::traceBranchCustom(singular,{0},o);
    check(singularSeed.termination=="singular_seed" && singularSeed.points.empty(),"singular seed accepted");
    const auto invalid = [](double,const auto&,auto& f) { f[0]=std::numeric_limits<double>::quiet_NaN(); };
    const auto bad = BifurcationAnalyzer::traceBranchCustom(invalid,{0},o);
    check(bad.termination=="seed_failed" && bad.points.empty(),"NaN residual accepted");
    o.minStep=0.005; o.initialStep=0.2;
    const auto bounded = [](double p,const auto& x,auto& f) {
        f[0] = p<0.103 ? x[0]-p : std::numeric_limits<double>::quiet_NaN();
    };
    const auto partial = BifurcationAnalyzer::traceBranchCustom(bounded,{0},o);
    check(partial.termination=="minimum_step" && partial.rejectedSteps>1 && partial.points.size()>1,
          "expected retries and a partial branch");
    for (const auto& pt:partial.points) {
        check(pt.parameter<0.103 && std::abs(pt.state[0]-pt.parameter)<=o.residualTol,"invalid step emitted");
        check(pt.step==0.0 || pt.step>=o.minStep,"undersized step emitted");
    }
    std::cout << "bounded domain: " << partial.points.size() << " valid points, " << partial.rejectedSteps
              << " rejected steps; last p=" << partial.points.back().parameter << "\n";
    o.direction=-1; o.maxSteps=1;
    const auto reverse = BifurcationAnalyzer::traceBranchCustom(bounded,{0},o);
    check(reverse.points.size()==2 && reverse.points.back().parameter<0,"reverse orientation failed");
    o.initialStep=0;
    try { (void)BifurcationAnalyzer::traceBranchCustom(bounded,{0},o); }
    catch (const std::invalid_argument&) { return 0; }
    throw std::runtime_error("invalid step not rejected");
}
