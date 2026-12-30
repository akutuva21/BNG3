#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "analysis/DenseLinAlg.hpp"
#include "engine/OdeIntegrator.hpp"

namespace bng::ast { class Model; }
namespace bng::engine { struct GeneratedNetwork; }

namespace bng::analysis {

struct FimOptions {
    std::vector<std::string> parameterNames;   // empty -> all model parameters
    std::vector<std::string> observableNames;  // empty -> all model observables (or species)
    engine::OdeOptions odeOptions;
    double relStep = 1e-4;
    double absStep = 1e-7;
    double rankTol = 1e-10;
    double regularization = 1e-10;
    double nullspaceTol = 1e-6;
    bool logParameters = false;
    bool scaleByObservableValues = false;
    bool useExactSensitivities = true; // forward variational equations; coefficient/seed partials use central differences
};

struct FimResult {
    std::string sensitivityMode = "finite_difference"; // legacy "exact_forward", "block_forward", or "finite_difference"
    std::vector<std::string> parameterNames;
    std::vector<std::string> observationLabels;
    DenseMatrix jacobian;                // N_obs x P
    DenseMatrix fisherMatrix;            // P x P (J^T J)
    DenseMatrix covarianceMatrix;        // P x P (inverse / regularized pseudo-inverse)
    DenseMatrix correlationMatrix;       // P x P
    std::vector<double> eigenvalues;     // descending
    DenseMatrix eigenvectors;            // columns are eigenvectors
    std::vector<double> paramStdErrors;
    std::vector<double> vif;
    std::size_t rank = 0;
    double conditionNumber = 0.0;
    double regularizedConditionNumber = 0.0;
    double determinant = 0.0;

    // Scale-invariant normalized Gram (J_norm^T J_norm) nullspace analysis
    std::vector<double> normalizedEigenvalues;
    std::vector<std::vector<double>> nullspaceVectors;
    std::vector<std::string> unidentifiableParameters;

    // Separate how parameter dependence was obtained from the solver route.
    std::string parameterDerivativeMethod = "supplied_jacobian";

    std::string toJSON() const;
};

class FimAnalyzer {
public:
    static FimResult analyze(
        ast::Model& model,
        const engine::GeneratedNetwork& network,
        const FimOptions& options = {});

    static FimResult analyzeJacobian(
        const DenseMatrix& jacobian,
        const std::vector<std::string>& parameterNames,
        const std::vector<std::string>& observationLabels = {},
        const FimOptions& options = {});
};

} // namespace bng::analysis
