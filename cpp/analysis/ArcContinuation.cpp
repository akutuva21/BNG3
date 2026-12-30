#include "analysis/ArcContinuation.hpp"
#include "analysis/DenseLinAlg.hpp"
#include "io/JsonUtils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace bng::analysis {
namespace {
using Vector = std::vector<double>;

double normInf(const Vector& v) {
    double norm = 0.0;
    for (double a : v) {
        if (!std::isfinite(a)) return std::numeric_limits<double>::infinity();
        norm = std::max(norm, std::abs(a));
    }
    return norm;
}

struct ArcSystem {
    const BifurcationAnalyzer::RhsFn& rhs;
    const ArcOptions& o;
    const detail::ArcCheck& fullResidual;
    std::size_t n;

    bool evaluate(const Vector& z, Vector& f) const {
        if (!std::isfinite(normInf(z))) return false;
        f.assign(n, std::numeric_limits<double>::quiet_NaN());
        rhs(z.back(), Vector(z.begin(), z.end()-1), f);
        if (f.size() != n) throw std::invalid_argument("Continuation RHS dimension changed");
        return std::isfinite(normInf(f));
    }

    // Border [F_x F_p] by the old tangent. The hyperplane row is exact.
    bool bordered(const Vector& z, const Vector& t, DenseMatrix& B) const {
        Vector plus = z, minus = z, fp, fm;
        for (std::size_t j = 0; j <= n; ++j) {
            const double h = o.differenceStep * std::max(1.0, std::abs(z[j]));
            plus[j] += h;
            minus[j] -= h;
            const double span = plus[j] - minus[j];
            if (!std::isfinite(span) || !(span > 0) || !evaluate(plus, fp) || !evaluate(minus, fm))
                return false;
            for (std::size_t i = 0; i < n; ++i) B(i,j) = (fp[i]-fm[i])/span;
            B(n,j) = t[j];
            plus[j] = minus[j] = z[j];
        }
        return std::isfinite(normInf(B.data));
    }

    bool tangent(const Vector& z, const Vector& previous, Vector& next) const {
        DenseMatrix B(n+1,n+1);
        Vector e(n+1,0.0);
        e.back() = 1.0; // previous.next = 1 chooses orientation before normalization
        if (!bordered(z, previous, B) || !DenseLinAlg::trySolveLU(B, e, next)) return false;
        double length = 0.0;
        for (double a : next) length = std::hypot(length, a);
        if (!std::isfinite(length) || length == 0.0) return false;
        for (double& a : next) a /= length;
        return true;
    }

    bool correct(const Vector& pred, const Vector& t, double step, Vector& z,
                 ArcPoint& pt, int& iterations) const {
        z = pred;
        auto augmented = [&](const Vector& v, Vector& g) {
            if (!evaluate(v, g)) return false;
            double plane = 0.0;
            for (std::size_t i = 0; i <= n; ++i) plane += t[i]*(v[i]-pred[i]);
            g.push_back(plane);
            return std::isfinite(plane);
        };
        Vector g;
        if (!augmented(z,g)) return false;
        const double ptol = step > 0 ? std::min(o.residualTol, 0.01*step) : o.residualTol;
        for (iterations = 0; ; ++iterations) {
            const double oldNorm = normInf(g);
            if (oldNorm <= o.residualTol && std::abs(g.back()) <= ptol) {
                pt.state.assign(z.begin(), z.end()-1);
                pt.parameter = z.back();
                pt.step = step;
                pt.planeResidual = std::abs(g.back());
                g.pop_back();
                pt.residualNorm = fullResidual ? fullResidual(z.back(), pt.state) : normInf(g);
                return std::isfinite(pt.residualNorm) && pt.residualNorm <= o.residualTol;
            }
            if (iterations >= o.maxNewtonIterations) return false;
            DenseMatrix B(n+1,n+1);
            if (!bordered(z, t, B)) return false;
            Vector delta, trial(n+1), next;
            for (double& a : g) a = -a;
            if (!DenseLinAlg::trySolveLU(B,g,delta) || !std::isfinite(normInf(delta))) return false;
            bool improved = false;
            for (double scale = 1.0; scale >= 1.0/1024; scale *= 0.5) {
                for (std::size_t i = 0; i <= n; ++i) trial[i] = z[i] + scale*delta[i];
                if (augmented(trial,next) && normInf(next) < oldNorm) {
                    z.swap(trial); g.swap(next);
                    improved = true;
                    break;
                }
            }
            if (!improved) return false;
        }
    }
};
} // namespace

ArcResult detail::runArcBranch(const BifurcationAnalyzer::RhsFn& rhs, const Vector& seed,
                               const ArcOptions& o, const ArcCheck& fullResidual) {
    const auto positive = [](double a) { return std::isfinite(a) && a > 0; };
    const auto n = seed.size();
    if (!rhs || !std::isfinite(normInf(seed)) || n == 0 || n > 128 || !std::isfinite(o.startParameter) ||
        (o.direction != 1 && o.direction != -1) || o.maxSteps > 4096 || !positive(o.minStep) ||
        !positive(o.initialStep) || !positive(o.maxStep) || o.minStep > o.initialStep ||
        o.initialStep > o.maxStep || !positive(o.residualTol) || !positive(o.differenceStep) ||
        o.maxNewtonIterations < 1 || o.maxNewtonIterations > 50)
        throw std::invalid_argument("Invalid continuation seed (1..128 coordinates), step, tolerance or budget");

    ArcSystem sys{rhs, o, fullResidual, n};
    ArcResult result;
    Vector pred = seed, t(n+1,0.0), z, next, nt;
    pred.push_back(o.startParameter);
    t.back() = o.direction; // fixed-parameter seed correction
    ArcPoint pt{};
    int iterations = 0;
    if (!sys.correct(pred,t,0.0,z,pt,iterations)) { result.termination = "seed_failed"; return result; }
    if (!sys.tangent(z,t,nt)) { result.termination = "singular_seed"; return result; }
    t.swap(nt);
    pt.parameterTangent = t.back();
    result.points.push_back(pt);
    std::size_t lastSigned = 0;
    double ds = o.initialStep;
    for (std::size_t s = 0; s < o.maxSteps;) {
        for (std::size_t i = 0; i <= n; ++i) pred[i] = z[i] + ds*t[i];
        bool accepted = sys.correct(pred,t,ds,next,pt,iterations);
        double correction = 0.0, projection = 0.0, alignment = 0.0;
        if (accepted) {
            for (std::size_t i = 0; i <= n; ++i) {
                correction = std::hypot(correction, next[i]-pred[i]);
                projection += t[i]*(next[i]-z[i]);
            }
            // Reject nonlocal roots and steps too small to move the represented state.
            accepted = correction <= 0.5*ds && std::abs(projection-ds) <= 0.02*ds &&
                       sys.tangent(next,t,nt);
        }
        if (accepted) {
            for (std::size_t i = 0; i <= n; ++i) alignment += t[i]*nt[i];
            accepted = alignment >= 0.5;
        }
        if (!accepted) {
            ++result.rejectedSteps;
            if (ds <= o.minStep) { result.termination = "minimum_step"; return result; }
            ds = std::max(o.minStep, 0.5*ds);
            continue;
        }
        z.swap(next); t.swap(nt); ++s;
        pt.parameterTangent = t.back();
        result.points.push_back(pt);
        if (t.back() != 0.0) {
            if (std::signbit(t.back()) != std::signbit(result.points[lastSigned].parameterTangent))
                result.foldCandidates.emplace_back(lastSigned,s);
            lastSigned = s;
        }
        if (iterations <= 3 && alignment > 0.9) ds = std::min(o.maxStep, 1.3*ds);
        else if (iterations > 6 || alignment < 0.8) ds = std::max(o.minStep, 0.7*ds);
    }
    result.termination = "step_budget";
    return result;
}

ArcResult BifurcationAnalyzer::traceBranchCustom(const RhsFn& rhs, const Vector& seed,
                                                const ArcOptions& o) {
    return detail::runArcBranch(rhs, seed, o);
}

std::string ArcResult::toJSON() const {
    std::ostringstream out;
    out << "{\"parameterName\":\"" << io::escapeJsonString(parameterName) << "\",\"speciesNames\":[";
    for (std::size_t i = 0; i < speciesNames.size(); ++i) {
        if (i) out << ',';
        out << '"' << io::escapeJsonString(speciesNames[i]) << '"';
    }
    out << "],\"termination\":\"" << io::escapeJsonString(termination)
        << "\",\"rejectedSteps\":" << rejectedSteps << ",\"points\":[";
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        if (i) out << ',';
        out << "{\"parameter\":" << io::formatJsonDouble(p.parameter)
            << ",\"parameterTangent\":" << io::formatJsonDouble(p.parameterTangent)
            << ",\"step\":" << io::formatJsonDouble(p.step)
            << ",\"residualNorm\":" << io::formatJsonDouble(p.residualNorm)
            << ",\"planeResidual\":" << io::formatJsonDouble(p.planeResidual) << ",\"state\":[";
        for (std::size_t j = 0; j < p.state.size(); ++j) {
            if (j) out << ',';
            out << io::formatJsonDouble(p.state[j]);
        }
        out << "]}";
    }
    out << "],\"foldCandidates\":[";
    for (std::size_t i = 0; i < foldCandidates.size(); ++i) {
        if (i) out << ',';
        out << '[' << foldCandidates[i].first << ',' << foldCandidates[i].second << ']';
    }
    out << "]}";
    return out.str();
}
} // namespace bng::analysis
