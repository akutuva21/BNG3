#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace bng::engine {

// Every supplied edge is an existing, certified elementary mass-action
// E + S -> E + P channel (unit factor, constant coefficient).
struct CatalyticFamilyPlan {
    using Id = std::size_t;
    struct Edge {
        Id reaction, catalyst, substrate, product;
        std::string source;
        double k;
    };
    struct Family {
        double k;
        std::vector<Id> catalysts;
        std::vector<std::pair<Id, Id>> conversions;
    };

    static CatalyticFamilyPlan build(const std::vector<Edge>& edges,
                                     const std::vector<Id>& constantIndices, Id reactionCount);
    // Within the safe finite magnitude range three multiplications and even two
    // size_t-length sums cannot overflow just because of reassociation.
    // Refuse extreme/subnormal inputs before writing anything.
    static bool isSafeFactorMagnitude(double x) {
        const double a = std::abs(x);
        return a == 0.0 || (a >= 0x1p-220 && a <= 0x1p220);
    }

    template<bool Jv>
    bool accumulate(Id n, const double* y, const double* v, double* out) const {
        if (!count || !std::all_of(y, y + n, isSafeFactorMagnitude)) return false;
        if constexpr (Jv) {
            if (!std::all_of(v, v + n, isSafeFactorMagnitude)) return false;
        }
        for (const auto& family : families) {
            double pool = 0, tangent = 0;
            for (const auto i : family.catalysts) {
                pool += y[i];
                if constexpr (Jv) tangent += v[i];
            }
            for (const auto& [s, p] : family.conversions) {
                double flux;
                if constexpr (Jv) flux = family.k * (pool * v[s] + tangent * y[s]);
                else flux = family.k * (pool * y[s]);
                out[s] -= flux;
                out[p] += flux;
            }
        }
        return true;
    }

    std::vector<Family> families;
    std::vector<Id> remainder;
    Id count = 0;
};

} // namespace bng::engine
