#pragma once

#include <filesystem>
#include <string>
#include "ast/Model.hpp"

namespace bng::compile { class CompiledModel; }

namespace bng::engine { struct GeneratedNetwork; }

namespace bng::io {

/**
 * CppExportWriter - Export to standalone C++ CVODE header file
 *
 * Generates a self-contained C++ header that uses SUNDIALS/CVODE to
 * integrate the ODE system. Matches the Perl BNG2 writeCPPfile()
 * implementation in BNGOutput.pm.
 *
 * The generated file includes:
 * - SUNDIALS CVODE headers
 * - Parameter, expression, observable, ratelaw, and derivative functions
 * - A simulate() function returning species and observable time series
 * - A Result struct for output
 *
 * Reference: BNG2/bng2/Perl2/BNGOutput.pm::writeCPPfile()
 */
class CppExportWriter {
public:
    struct Options {
        double tStart = 0.0;
        double tEnd = 10.0;
        std::size_t nSteps = 20;
        double atol = 1e-6;
        double rtol = 1e-8;
        int maxNumSteps = 2000;
        int maxErrTestFails = 7;
        int maxConvFails = 10;
        double maxStep = 0.0;
        bool stiff = true;       // true = CV_BDF/CV_NEWTON, false = CV_ADAMS/CV_FUNCTIONAL
        bool sparse = false;
        std::filesystem::path tfunBaseDir;
    };

    static std::string write(
        const ast::Model& model,
        const engine::GeneratedNetwork& network
    );

    static std::string write(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const Options& options
    );

    static std::string write(
        const ast::Model& model,
        const compile::CompiledModel& compiledModel,
        const engine::GeneratedNetwork& network,
        const Options& options
    );
};

} // namespace bng::io
