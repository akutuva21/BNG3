#include "ExpressionBuiltins.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace bng::ast::builtins {

const Builtin* find(std::string_view name) {
    const auto it = std::find_if(kBuiltins.begin(), kBuiltins.end(),
                                 [&](const Builtin& b) { return b.name == name; });
    return it == kBuiltins.end() ? nullptr : &*it;
}

bool isBuiltin(std::string_view name) { return find(name) != nullptr; }

bool isNfsimEvaluable(std::string_view name) {
    const Builtin* builtin = find(name);
    return builtin != nullptr && builtin->nfsim != NfsimBackend::Unavailable;
}

bool isSharedEvaluable(std::string_view name) {
    const Builtin* builtin = find(name);
    return builtin != nullptr && builtin->sharedEvaluator;
}

bool acceptsArgumentCount(std::string_view name, std::size_t count) {
    const Builtin* builtin = find(name);
    if (builtin == nullptr) return false;
    if (builtin->arity == kVariadic) return count >= 1;
    return static_cast<int>(count) == builtin->arity;
}

std::string rejectionHint(std::string_view name) {
    if (name == "log") {
        return "BNGL has no 'log'; use 'ln' (natural), 'log10', or 'log2'";
    }
    if (name == "Sat" || name == "MM" || name == "Hill" ||
        name == "Arrhenius" || name == "FunctionProduct") {
        return "rate-law constructs are lowered separately and cannot appear "
               "as a general function call here";
    }
    if (name == "TFUN" || name == "tfun") {
        return "table functions are lowered separately via the TFUN adapter";
    }
    return {};
}

double evaluateMratio(double a, double b, double z) {
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(z)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    constexpr double kEps = 1e-16;
    constexpr double kTiny = 1e-32;
    constexpr int kMaxIterations = 1000000;

    double fSave = kTiny;
    double cSave = fSave;
    double dSave = 0.0;
    double err = 1.0 + kEps;
    double f = fSave;
    int iOdd = 0;
    int iEven = 0;

    for (int j = 1; err > kEps && j <= kMaxIterations; ++j) {
        double p = 1.0;
        if (j > 1) {
            const double den = (b + static_cast<double>(j - 2)) *
                               (b + static_cast<double>(j - 1));
            if (den == 0.0) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            double num = 0.0;
            if ((j % 2) != 0) {
                ++iOdd;
                num = z * (a + static_cast<double>(iOdd));
            } else {
                ++iEven;
                num = z * (a - (b + static_cast<double>(iEven - 1)));
            }
            p = num / den;
        }

        constexpr double q = 1.0;
        double d = q + p * dSave;
        if (std::abs(d) < kTiny) d = kTiny;
        double c = q + p / cSave;
        if (std::abs(c) < kTiny) c = kTiny;
        d = 1.0 / d;

        const double delta = c * d;
        f = delta * fSave;
        if (!std::isfinite(f)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        err = std::abs(delta - 1.0);

        fSave = f;
        cSave = c;
        dSave = d;
    }

    return f;
}

double evaluateQuotient(double a, double b) {
    if (!std::isfinite(a) || std::isnan(b) || b == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (std::isinf(b) || a == 0.0) {
        return 0.0;
    }
    const double dividend = std::abs(a);
    const double divisor = std::abs(b);
    double q = std::trunc(dividend / divisor);
    if (std::isfinite(q) && q != 0.0) {
        constexpr int digits = std::numeric_limits<double>::digits;
        if (q <= std::ldexp(1.0, digits)) {
            // All integers in this range are representable. The only error
            // is rounding up across an integer; the exact remainder modulo
            // 2*b gives the parity of the true truncated quotient.
            const bool odd = std::fmod(dividend, 2.0 * divisor) >= divisor;
            if (odd != (std::fmod(q, 2.0) != 0.0)) q -= 1.0;
        } else {
            const int shift = std::ilogb(q) - (digits - 1);
            const double step = std::ldexp(1.0, shift);
            // A truncation of less than one can only change the rounding if
            // it lands on the lower midpoint of an odd rounded result. Odd
            // results have the same spacing to their predecessor. Reduce the
            // dividend modulo two steps and test [midpoint, midpoint + b).
            if (std::fmod(q / step, 2.0) != 0.0) {
                const double stride = std::ldexp(divisor, shift);
                const double offset = std::fmod(dividend, 2.0 * stride) - 0.5 * stride;
                if (offset >= 0.0 && offset < divisor) q -= step;
            }
        }
    }
    return (q == 0.0 || std::signbit(a) == std::signbit(b)) ? q : -q;
}

double evaluateRemainder(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b) || b == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::fmod(a, b);
}

double evaluateRintHalfUp(double x) {
    if (!std::isfinite(x)) {
        return x;
    }
    const double fl = std::floor(x);
    return (x - fl >= 0.5) ? (fl + 1.0) : fl;
}

double safeMultiply3(double a, double b, double c) {
    double t0 = a;
    double t1 = b;
    double t2 = c;
    if (std::abs(t0) > std::abs(t1)) std::swap(t0, t1);
    if (std::abs(t1) > std::abs(t2)) std::swap(t1, t2);
    if (std::abs(t0) > std::abs(t1)) std::swap(t0, t1);
    return (t0 * t2) * t1;
}

double evaluateSaturation(double Vmax, double Km, double S) {
    if (std::isnan(Vmax) || std::isnan(Km) || std::isnan(S)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (Km >= 0.0 && S <= 0.0) {
        return 0.0;
    }
    const double absK = std::abs(Km);
    const double absS = std::abs(S);
    const double scale = std::max(absK, absS);
    if (scale == 0.0) {
        return 0.0;
    }
    if (absS >= absK) {
        const double sHat = std::copysign(1.0, S);
        const double kHat = Km / scale;
        const double denom = kHat + sHat;
        return (denom != 0.0) ? (Vmax * (sHat / denom)) : 0.0;
    }
    const double kHat = std::copysign(1.0, Km);
    const double sHat = S / scale;
    const double denom = kHat + sHat;
    if (denom == 0.0) {
        return 0.0;
    }
    if (scale <= 1.0) {
        if (std::abs(Vmax) > 1.0) {
            return ((Vmax * S) / scale) / denom;
        }
        return (Vmax * sHat) / denom;
    }
    if (std::abs(Vmax) >= absS) {
        return ((Vmax / scale) * S) / denom;
    }
    return (Vmax * sHat) / denom;
}

double evaluateMichaelisMenten4(double kcat, double Km, double St, double Et) {
    if (std::isnan(kcat) || std::isnan(Km) || std::isnan(St) || std::isnan(Et)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (St <= 0.0 || Et <= 0.0) {
        return 0.0;
    }
    if (Km == 0.0) {
        return kcat * std::min(St, Et);
    }
    if (std::isinf(Km) && Km > 0.0) {
        return (std::isfinite(kcat) && std::isfinite(St) && std::isfinite(Et))
            ? 0.0
            : std::numeric_limits<double>::quiet_NaN();
    }
    if (Km > 0.0 && (std::isinf(St) || std::isinf(Et))) {
        return kcat * std::min(St, Et);
    }
    if (Km < 0.0) {
        const double b = St - Km - Et;
        const double disc = b * b + 4.0 * St * Km;
        if (disc < 0.0) return 0.0;
        const double q = std::sqrt(disc);
        const double S = (b >= 0.0)
            ? (0.5 * (b + q))
            : ((q - b) != 0.0 ? (2.0 * St * Km / (q - b)) : 0.0);
        return (Km + S != 0.0) ? (kcat * Et * S / (Km + S)) : 0.0;
    }
    const double M = std::max({Km, St, Et});
    if (M == 0.0) {
        return 0.0;
    }
    const double kHat = Km / M;
    const double sHat = St / M;
    const double eHat = Et / M;
    const double bHat = sHat - kHat - eHat;
    const double disc = bHat * bHat + 4.0 * sHat * kHat;
    const double qHat = (disc > 0.0) ? std::sqrt(disc) : 0.0;
    const double sigma = sHat + eHat + kHat + qHat;
    if (sigma == 0.0) {
        return 0.0;
    }
    const double lo = std::min(St, Et);
    const double hi = std::max(St, Et);
    if (hi == M) {
        return (2.0 / sigma) * (kcat * lo);
    }
    if (Km <= 1.0 || std::abs(kcat) < hi) {
        return (2.0 / sigma) * safeMultiply3(kcat, lo, hi / Km);
    }
    return (2.0 / sigma) * safeMultiply3(kcat / Km, lo, hi);
}

double evaluateHillRate(double vmax, double kh, double n, double s) {
    if (std::isnan(vmax) || std::isnan(kh) || std::isnan(n) || std::isnan(s)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (s <= 0.0) {
        return 0.0;
    }
    if (kh > 0.0) {
        if (n == 0.0) return 0.5 * vmax;
        const double logRatio = n * (std::log(s) - std::log(kh));
        if (std::isnan(logRatio)) return logRatio;
        if (logRatio >= 0.0) {
            return vmax / (1.0 + std::exp(-logRatio));
        }
        const double e = std::exp(logRatio);
        return vmax * (e / (1.0 + e));
    }
    if (kh == 0.0) {
        if (n > 0.0) return vmax;
        if (n == 0.0) return 0.5 * vmax;
        return 0.0;
    }
    // kh < 0: avoid S^n / Kh^n overflow or underflow for integer exponents by
    // working in log-ratio space; non-integer exponents yield NaN.
    if (!std::isfinite(n) || std::trunc(n) != n) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n == 0.0) {
        return 0.5 * vmax;
    }
    const double absKh = -kh;
    const double logRatio = n * (std::log(s) - std::log(absKh));
    if (std::isnan(logRatio)) {
        return logRatio;
    }
    const double absN = std::abs(n);
    const bool isEven = absN >= 9007199254740992.0 || std::fmod(absN, 2.0) == 0.0;
    if (isEven) {
        if (logRatio >= 0.0) {
            return vmax / (1.0 + std::exp(-logRatio));
        }
        const double e = std::exp(logRatio);
        return vmax * (e / (1.0 + e));
    }
    if (logRatio == 0.0) {
        return 0.0;
    }
    if (logRatio > 0.0) {
        return -vmax / std::expm1(-logRatio);
    }
    return vmax * (std::exp(logRatio) / std::expm1(logRatio));
}

} // namespace bng::ast::builtins
