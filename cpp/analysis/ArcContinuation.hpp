#pragma once
#include "analysis/BifurcationAnalyzer.hpp"

namespace bng::analysis::detail {
// Fixed-class BNGL may have a stronger physical residual/nonnegativity check
// than the independent-coordinate equations used by the Newton corrector.
using ArcCheck = std::function<double(double, const std::vector<double>&)>;
ArcResult runArcBranch(const BifurcationAnalyzer::RhsFn& rhs, const std::vector<double>& seed,
                       const ArcOptions& options, const ArcCheck& fullResidual = {});
}
