#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace bng::engine::detail {

// P = [cj I, 0; g_x, diag(g_z)]. O(n + expanded constraint dependencies)
// storage/work per apply; no full Jacobian or n_alg squared allocation here.
// The exact IDA residual and JacTimes still include *all* differential couplings.
struct IdaConstraintBlock {
    struct Row {
        std::size_t target;
        double pivot = 0.0, norm = 0.0;
        std::vector<std::pair<std::size_t, double>> lower;
    };
    std::vector<Row> rows;
    std::vector<double> rhs;
    double cj = 0.0;
    bool valid = false;
    std::size_t setups = 0, identitySetups = 0, solves = 0;

    void initialize(const std::vector<std::size_t>& targets) {
        rows.clear();
        rows.reserve(targets.size());
        for (auto target : targets) rows.push_back({target, 0.0, 0.0, {}});
        rhs.resize(rows.size());
    }

    void finishSetup(double coefficient) {
        cj = coefficient;
        valid = std::isfinite(cj) && cj != 0.0 && std::isfinite(1.0 / cj);
        for (const auto& row : rows) {
            // Numerical acceptability relative to the row, not its physical units.
            valid = valid && std::isfinite(row.norm) &&
                    std::abs(row.pivot) > 64 * std::numeric_limits<double>::epsilon() * row.norm &&
                    std::isfinite(1.0 / row.pivot);
        }
        ++setups;
        if (!valid) ++identitySetups;
    }

    int solve(std::size_t n, const double* r, double* z) {
        ++solves;
        if (!valid) {
            if (r != z) std::copy_n(r, n, z);
            return 0;
        }
        // Preserve the algebraic RHS if the solve is in place.
        for (std::size_t k = 0; k < rows.size(); ++k) rhs[k] = r[rows[k].target];
        for (std::size_t i = 0; i < n; ++i) z[i] = r[i] / cj;
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const auto& row = rows[k];
            double sum = rhs[k];
            for (const auto& [col, value] : row.lower) sum -= value * z[col];
            z[row.target] = sum / row.pivot;
        }
        return std::all_of(z, z + n, [](double v) { return std::isfinite(v); }) ? 0 : 1;
    }
};

} // namespace bng::engine::detail
