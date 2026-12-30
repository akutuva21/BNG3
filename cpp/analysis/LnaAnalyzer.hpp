#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "analysis/DenseLinAlg.hpp"

namespace bng::ast { class Model; }
namespace bng::engine {
struct GeneratedNetwork;
struct OdeResult;
}

namespace bng::analysis {

struct LnaOptions {
    double volume = 1.0;
    double jacobianStep = 1e-6;
    double conservationTol = 1e-10;
    double steadyStateEnd = 100.0;
    std::size_t steadyStateSteps = 200;
};

struct LnaResult {
    std::size_t fullDim = 0;
    std::size_t reducedDim = 0;
    std::vector<std::string> speciesNames;
    std::vector<double> steadyState;
    std::vector<double> variances;
    std::vector<double> stdDevs;
    std::vector<double> fanoFactors;
    std::vector<double> cv;
    DenseMatrix covarianceMatrix;        // fullDim x fullDim (L * Sigma_I * L^T)
    DenseMatrix correlationMatrix;
    DenseMatrix reducedJacobian;         // reducedDim x reducedDim (A_I)
    DenseMatrix reducedDiffusion;        // reducedDim x reducedDim (D_I)
    DenseMatrix reducedCovariance;       // reducedDim x reducedDim (Sigma_I)
    DenseMatrix conservationLaws;
    std::vector<std::size_t> independentSpeciesIndices;
    std::vector<std::size_t> fixedSpeciesIndices;
    bool isStable = false;               // all Re(eig(A_I)) < 0
    bool isCovariancePsd = false;        // minEig(Sigma) >= -1e-9
    double minCovarianceEigenvalue = 0.0;
    double lyapunovResidual = 0.0;       // ||A_I Sigma_I + Sigma_I A_I^T + D_I||_F

    std::string toJSON() const;
};

struct LnaTimeCourseResult {
    std::vector<double> timePoints;
    std::vector<std::vector<double>> means;     // [t][species]
    std::vector<std::vector<double>> variances; // [t][species]
    std::vector<std::vector<double>> fano;      // [t][species]
    std::size_t reducedDim = 0;
    std::size_t fullDim = 0;
};

struct SelectedLnaOptions {
    double volume = 1.0;
    double rtol = 1e-6; // local adjoint error, not mean-path error
    double atol = 1e-10;
    std::size_t maxAttempts = 1000000; // includes rejected steps
};

struct SelectedLnaResult {
    double time = 0.0;
    std::vector<std::string> observableNames;
    std::vector<double> means;
    DenseMatrix covariance; // in request order
};

class LnaAnalyzer {
public:
    static LnaResult analyzeAtState(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const std::vector<double>& state,
        double time = 0.0,
        const LnaOptions& options = {});

    static LnaResult analyzeSteadyState(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const LnaOptions& options = {});

    // Deterministic start, one endpoint, piecewise-linear deterministic mean path.
    static SelectedLnaResult analyzeSelectedEndpoint(
        const ast::Model& model, const engine::GeneratedNetwork& network,
        const engine::OdeResult& meanPath, const std::vector<std::string>& observableNames,
        const SelectedLnaOptions& options = {});

    static LnaTimeCourseResult analyzeTimeCourse(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const engine::OdeResult& odeResult,
        const LnaOptions& options = {});
};

} // namespace bng::analysis
