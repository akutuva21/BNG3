#include "CppExportWriter.hpp"
#include "engine/NetworkGenerator.hpp"

#include "EnergyExportGuard.hpp"
#include "NetWriter.hpp"
#include "TfunReader.hpp"
#include "TfunStepKnotHelper.hpp"
#include "engine/DelayedSemanticsGuard.hpp"

#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include "ast/Model.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "engine/ObservableProjection.hpp"
#include "parser/ParseBngl.hpp"

namespace bng::io {

namespace {

using detail::expandTopLevelRateExpression;
using detail::inlineModelFunctions;
using detail::parseRateLawExpression;
using detail::toLowerAscii;

std::string sanitizeCBlockComment(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (c == '\r' || c == '\n') out += ' ';
        else out += c;
    }
    std::size_t pos = 0;
    while ((pos = out.find("*/", pos)) != std::string::npos) {
        out.replace(pos, 2, "* /");
        pos += 3;
    }
    return out;
}

bool isBalancedOuterParen(const std::string& s) {
    if (s.size() < 2 || s.front() != '(' || s.back() != ')') return false;
    int depth = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        else if (s[i] == ')') --depth;
        if (depth == 0 && i + 1 < s.size()) return false;
    }
    return depth == 0;
}

bool needsOuterParens(const std::string& s) {
    if (s.empty() || isBalancedOuterParen(s)) return false;
    int parenDepth = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(') { ++parenDepth; continue; }
        if (c == ')') { --parenDepth; continue; }
        if (parenDepth == 0) {
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.')) {
                return true;
            }
        }
    }
    return false;
}

std::string wrapIfNeeded(const std::string& s) {
    return needsOuterParens(s) ? ("(" + s + ")") : s;
}

struct CppAffineStepSpec {
    std::string slopeExpr;
    std::string offsetExpr;
    std::vector<double> jumpKnots;
};

struct CppStateStepRoot {
    std::string counterExpr;
    double knotValue = 0.0;
};

struct CppExportHelpers {
    bool needMratio = false;
    bool needHill = false;
    bool needSat = false;
    bool needMm4 = false;
    bool needRint = false;
    bool needMinMax = false;
    bool needTruthy = false;
    bool needQuotient = false;
    bool needRem = false;
    bool needArrhenius = false;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> tfunTables;
    std::vector<CppAffineStepSpec> tfunAffineStepSpecs;
    std::vector<CppStateStepRoot> tfunStateStepRoots;
    std::unordered_set<std::string> timeDependentParams;
    std::filesystem::path modelSourcePath;
    std::filesystem::path tfunBaseDir;
};

std::string renderExprToCVode(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    CppExportHelpers& helpers) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number: {
        std::ostringstream out;
        out << std::setprecision(17) << expr.numberValue();
        return out.str();
    }
    case Kind::Identifier: {
        const auto& name = expr.name();
        if (name.rfind("__bng_sp_", 0) == 0) {
            return "NV_Ith_S(species," + name.substr(9) + ")";
        }
        if (auto it = paramIndex.find(name); it != paramIndex.end()) {
            return "NV_Ith_S(expressions," + std::to_string(it->second) + ")";
        }
        if (auto it = obsIndex.find(name); it != obsIndex.end()) {
            return "NV_Ith_S(observables," + std::to_string(it->second) + ")";
        }
        if (name == "time" || name == "t") return "t";
        if (name == "_pi" || name == "pi" || name == "_PI") return "M_PI";
        if (name == "_e" || name == "e") return "M_E";
        throw std::runtime_error("C++ export: unresolved identifier '" + name + "'");
    }
    case Kind::Unary: {
        const auto arg = renderExprToCVode(expr.args().front(), paramIndex, obsIndex, helpers);
        if (expr.name() == "-" || expr.name() == "+") {
            return "(" + expr.name() + "(" + arg + "))";
        }
        if (expr.name() == "!" || expr.name() == "~") {
            helpers.needTruthy = true;
            return "(bng_truthy(" + arg + ") ? 0.0 : 1.0)";
        }
        return arg;
    }
    case Kind::Binary: {
        const auto lhs = renderExprToCVode(expr.args()[0], paramIndex, obsIndex, helpers);
        const auto rhs = renderExprToCVode(expr.args()[1], paramIndex, obsIndex, helpers);
        const auto& op = expr.name();
        if (op == "^" || op == "**") {
            return "pow(" + lhs + ", " + rhs + ")";
        }
        if (op == "%") {
            return "fmod(" + lhs + ", " + rhs + ")";
        }
        if (op == "~=") {
            return "((" + lhs + ") != (" + rhs + ") ? 1.0 : 0.0)";
        }
        if (op == "&&") {
            helpers.needTruthy = true;
            return "((bng_truthy(" + lhs + ") && bng_truthy(" + rhs + ")) ? 1.0 : 0.0)";
        }
        if (op == "||") {
            helpers.needTruthy = true;
            return "((bng_truthy(" + lhs + ") || bng_truthy(" + rhs + ")) ? 1.0 : 0.0)";
        }
        if (op == "^^") {
            helpers.needTruthy = true;
            return "((bng_truthy(" + lhs + ") != bng_truthy(" + rhs + ")) ? 1.0 : 0.0)";
        }
        return "(" + lhs + " " + op + " " + rhs + ")";
    }
    case Kind::Function:
    case Kind::ObservableRef: {
        const auto& name = expr.name();
        if (expr.args().empty()) {
            if (auto it = obsIndex.find(name); it != obsIndex.end()) {
                return "NV_Ith_S(observables," + std::to_string(it->second) + ")";
            }
            if (auto it = paramIndex.find(name); it != paramIndex.end()) {
                return "NV_Ith_S(expressions," + std::to_string(it->second) + ")";
            }
            if (name == "time" || name == "t") return "t";
            const std::string lowerZero = toLowerAscii(name);
            if (lowerZero == "_pi" || lowerZero == "pi") return "M_PI";
            if (lowerZero == "_e" || lowerZero == "e") return "M_E";
            if (lowerZero == "piecewise_undefined") return "NAN";
        }
        std::vector<std::string> rendered;
        rendered.reserve(expr.args().size());
        for (const auto& a : expr.args()) {
            rendered.push_back(renderExprToCVode(a, paramIndex, obsIndex, helpers));
        }
        const std::string lowerName = toLowerAscii(name);
        if ((lowerName == "sat" || lowerName == "mm") && rendered.size() == 3) {
            helpers.needSat = true;
            return "bng_sat(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if (lowerName == "mm" && rendered.size() == 4) {
            helpers.needMm4 = true;
            return "bng_mm4(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ", " + rendered[3] + ")";
        }
        if (lowerName == "hill" && rendered.size() == 4) {
            helpers.needHill = true;
            return "bng_hill(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ", " + rendered[3] + ")";
        }
        if (lowerName == "mratio" && rendered.size() == 3) {
            helpers.needMratio = true;
            return "bng_mratio(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if (lowerName == "quotient" && rendered.size() == 2) {
            helpers.needQuotient = true;
            return "bng_quotient(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "rem" && rendered.size() == 2) {
            helpers.needRem = true;
            return "bng_rem(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "arrhenius" && rendered.size() == 2) {
            helpers.needArrhenius = true;
            return "bng_arrhenius(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "functionproduct" && rendered.size() == 2) {
            return "((" + rendered[0] + ") * (" + rendered[1] + "))";
        }
        if (lowerName == "if" && rendered.size() == 3) {
            helpers.needTruthy = true;
            return "(bng_truthy(" + rendered[0] + ") ? (" + rendered[1] + ") : (" + rendered[2] + "))";
        }
        if ((lowerName == "ln" || lowerName == "log") && rendered.size() == 1) return "log(" + rendered[0] + ")";
        if (lowerName == "abs" && rendered.size() == 1) return "fabs(" + rendered[0] + ")";
        if (lowerName == "ceiling" && rendered.size() == 1) return "ceil(" + rendered[0] + ")";
        if (lowerName == "rint" && rendered.size() == 1) {
            helpers.needRint = true;
            return "bng_rint(" + rendered[0] + ")";
        }
        if (lowerName == "sign" && rendered.size() == 1) {
            return "(isnan(" + rendered[0] + ") ? (" + rendered[0] + ") : ((" + rendered[0] +
                   ") > 0.0 ? 1.0 : ((" + rendered[0] + ") < 0.0 ? -1.0 : 0.0)))";
        }
        if ((lowerName == "min" || lowerName == "max") && !rendered.empty()) {
            if (rendered.size() == 1) return rendered[0];
            helpers.needMinMax = true;
            const std::string fn = (lowerName == "min") ? "bng_min" : "bng_max";
            std::string acc = rendered[0];
            for (std::size_t i = 1; i < rendered.size(); ++i) {
                acc = fn + "(" + acc + ", " + rendered[i] + ")";
            }
            return acc;
        }
        if (lowerName == "sum") {
            if (rendered.empty()) return "0.0";
            std::string acc = "(" + rendered[0];
            for (std::size_t i = 1; i < rendered.size(); ++i) acc += " + " + rendered[i];
            return acc + ")";
        }
        if (lowerName == "avg" && !rendered.empty()) {
            std::string acc = "((" + rendered[0];
            for (std::size_t i = 1; i < rendered.size(); ++i) acc += " + " + rendered[i];
            return acc + ") / " + std::to_string(rendered.size()) + ".0)";
        }
        if (lowerName == "factorial" && rendered.size() == 1) {
            return "tgamma((" + rendered[0] + ") + 1.0)";
        }
        static const std::unordered_set<std::string> kCMathFuncs = {
            "exp", "log10", "log2", "sqrt",
            "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "floor", "ceil", "fabs"
        };
        if (kCMathFuncs.count(lowerName) > 0 && rendered.size() == 1) {
            return lowerName + "(" + rendered[0] + ")";
        }
        throw std::runtime_error(
            "C++ export: unsupported function '" + name + "' with " +
            std::to_string(rendered.size()) + " argument(s)");
    }
    case Kind::TableFunction: {
        std::vector<double> xs = expr.tableXValues();
        std::vector<double> ys = expr.tableYValues();
        if (xs.empty() && !expr.tableFilePath().empty()) {
            const auto table = TfunReader::readForModel(
                expr.tableFilePath(), helpers.modelSourcePath, helpers.tfunBaseDir);
            xs = table.times;
            ys = table.values;
        }
        if (xs.empty() || xs.size() != ys.size() || expr.args().size() != 1) {
            throw std::invalid_argument("C++ export cannot lower malformed table function");
        }
        const std::size_t tableId = helpers.tfunTables.size();
        const std::size_t tableSize = xs.size();
        const std::vector<double> stepJumps =
            (expr.tableMethod() == "step") ? detail::collectStepJumpKnots(xs, ys)
                                           : std::vector<double>{};
        helpers.tfunTables.emplace_back(std::move(xs), std::move(ys));
        const std::string counter = renderExprToCVode(expr.args().front(), paramIndex, obsIndex, helpers);
        if (!stepJumps.empty()) {
            if (auto affine = detail::tryExtractAffineTimeCounter(
                    expr.args().front(), paramIndex, obsIndex, helpers.timeDependentParams)) {
                CppAffineStepSpec spec;
                spec.slopeExpr = renderExprToCVode(affine->slope, paramIndex, obsIndex, helpers);
                spec.offsetExpr = renderExprToCVode(affine->offset, paramIndex, obsIndex, helpers);
                spec.jumpKnots = stepJumps;
                helpers.tfunAffineStepSpecs.push_back(std::move(spec));
            } else {
                for (double knotVal : stepJumps) {
                    helpers.tfunStateStepRoots.push_back({counter, knotVal});
                }
            }
        }
        return "bng_tfun(bng_tfun_x_" + std::to_string(tableId) + ", bng_tfun_y_" +
               std::to_string(tableId) + ", " + std::to_string(tableSize) + ", " +
               counter + ", " + (expr.tableMethod() == "step" ? "1" : "0") + ")";
    }
    }
    return expr.toString();
}

std::string rewritePowOperatorToCVode(std::string text) {
    while (true) {
        std::size_t opPos = std::string::npos;
        std::size_t opLen = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '^') {
                opPos = i;
                opLen = 1;
                break;
            }
            if (i + 1 < text.size() && text[i] == '*' && text[i + 1] == '*') {
                opPos = i;
                opLen = 2;
                break;
            }
        }
        if (opPos == std::string::npos) break;

        std::size_t lhsEnd = opPos;
        while (lhsEnd > 0 && std::isspace(static_cast<unsigned char>(text[lhsEnd - 1])) != 0) {
            --lhsEnd;
        }
        std::size_t lhsStart = lhsEnd;
        if (lhsStart > 0 && text[lhsStart - 1] == ')') {
            int depth = 0;
            do {
                --lhsStart;
                if (text[lhsStart] == ')') ++depth;
                else if (text[lhsStart] == '(') --depth;
            } while (lhsStart > 0 && depth > 0);
            while (lhsStart > 0 &&
                   (std::isalnum(static_cast<unsigned char>(text[lhsStart - 1])) != 0 ||
                    text[lhsStart - 1] == '_')) {
                --lhsStart;
            }
        } else {
            while (lhsStart > 0 &&
                   (std::isalnum(static_cast<unsigned char>(text[lhsStart - 1])) != 0 ||
                    text[lhsStart - 1] == '_' || text[lhsStart - 1] == '.')) {
                --lhsStart;
            }
        }

        std::size_t rhsStart = opPos + opLen;
        while (rhsStart < text.size() && std::isspace(static_cast<unsigned char>(text[rhsStart])) != 0) {
            ++rhsStart;
        }
        std::size_t rhsEnd = rhsStart;
        if (rhsEnd < text.size() && (text[rhsEnd] == '-' || text[rhsEnd] == '+')) {
            ++rhsEnd;
        }
        if (rhsEnd < text.size() && text[rhsEnd] == '(') {
            int depth = 0;
            do {
                if (text[rhsEnd] == '(') ++depth;
                else if (text[rhsEnd] == ')') --depth;
                ++rhsEnd;
            } while (rhsEnd < text.size() && depth > 0);
        } else {
            while (rhsEnd < text.size()) {
                const char c = text[rhsEnd];
                if (c == '(') {
                    int depth = 0;
                    do {
                        if (text[rhsEnd] == '(') ++depth;
                        else if (text[rhsEnd] == ')') --depth;
                        ++rhsEnd;
                    } while (rhsEnd < text.size() && depth > 0);
                    break;
                }
                if (std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.') {
                    ++rhsEnd;
                } else {
                    break;
                }
            }
        }

        if (lhsStart >= lhsEnd || rhsStart >= rhsEnd) break;
        const std::string lhs = text.substr(lhsStart, lhsEnd - lhsStart);
        const std::string rhs = text.substr(rhsStart, rhsEnd - rhsStart);
        text.replace(lhsStart, rhsEnd - lhsStart, "pow(" + lhs + ", " + rhs + ")");
    }
    return text;
}

} // namespace

std::string CppExportWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network) {
    Options opts;
    return write(model, network, opts);
}

std::string CppExportWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network, const Options& opts) {
    engine::requireNoDelayedSemantics(model, network, "C++ export");
    requireNoEnergySemantics(model, "C++ export");
    compile::requireNoNativeEvents(model, "C++ export");
    const compile::CompiledModel compiledModel(model);
    return write(model, compiledModel, network, opts);
}

std::string CppExportWriter::write(
    const ast::Model& model,
    const compile::CompiledModel& compiledModel,
    const engine::GeneratedNetwork& network,
    const Options& opts) {
    engine::requireNoDelayedSemantics(model, network, "C++ export");
    requireNoEnergySemantics(model, "C++ export");
    compile::requireNoNativeEvents(model, "C++ export");
    std::ostringstream out;

    const std::string modelName = model.getModelName();
    const std::size_t nSpecies = network.species.size();
    const std::size_t nRxns = network.reactions.size();

    // Compute observable groups and stoichiometry
    const engine::ObservableProjection projection(compiledModel);
    const auto groups = projection.project(network);
    const auto stoich = network.computeStoichiometry();

    // Collect parameter info
    std::vector<std::string> paramNames;
    std::vector<double> paramValues;
    for (const auto& param : model.getParameters().all()) {
        paramNames.push_back(param.getName());
        paramValues.push_back(param.getValue());
    }
    const std::size_t nParams = paramNames.size();

    // Detect fixed species
    std::vector<bool> fixedSpecies(nSpecies, false);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        fixedSpecies[i] = network.species.get(i).isConstant();
    }

    // CVODE solver settings
    std::string linearMultistep = opts.stiff ? "CV_BDF" : "CV_ADAMS";
    std::string solverSetup;
    if (!opts.stiff) {
        solverSetup =
            "    resources.nonlinear = SUNNonlinSol_FixedPoint(species, 0, resources.context);\n"
            "    if (!resources.nonlinear) return failure();\n"
            "    flag = CVodeSetNonlinearSolver(cvode_mem, resources.nonlinear);\n";
    } else if (opts.sparse) {
        solverSetup =
            "    resources.linear = SUNLinSol_SPGMR(species, SUN_PREC_NONE, 0, resources.context);\n"
            "    if (!resources.linear) return failure();\n"
            "    flag = CVodeSetLinearSolver(cvode_mem, resources.linear, nullptr);\n";
    } else {
        solverSetup =
            "    resources.matrix = SUNDenseMatrix(__N_SPECIES__, __N_SPECIES__, resources.context);\n"
            "    if (!resources.matrix) return failure();\n"
            "    resources.linear = SUNLinSol_Dense(species, resources.matrix, resources.context);\n"
            "    if (!resources.linear) return failure();\n"
            "    flag = CVodeSetLinearSolver(cvode_mem, resources.linear, resources.matrix);\n";
    }

    // ===== Header comment =====
    const std::string safeModelName = sanitizeCBlockComment(modelName);
    out << "/*\n";
    out << "**   " << safeModelName << "_cvode.h\n";
    out << "**\n";
    out << "**   Cvode-C++ implementation of BioNetGen model '" << safeModelName << "'.\n";
    out << "**\n";
    out << "**   Code Adapted from templates provided by Mathworks and Sundials.\n";
    out << "**\n";
    out << "**   Requires the CVODE libraries:  sundials_cvode and sundials_nvecserial.\n";
    out << "**   https://computation.llnl.gov/casc/sundials/main.html\n";
    out << "**\n";
    out << "**-----------------------------------------------------------------------------\n";
    out << "**\n";
    out << "**   Compilation notes:\n";
    out << "**\n";
    out << "**   include the model in your C++ file with\n";
    out << "**\n";
    out << "**   #include <" << safeModelName << ".h>\n";
    out << "**\n";
    out << "**   and compile with\n";
    out << "**\n";
    out << "**   g++ -I/path/to/" << safeModelName << ".h -c your_script.cpp\n";
    out << "**   g++  your_script.o -L/path/to/sundials/lib -lsundials_cvode -lsundials_nvecserial -o run_model\n";
    out << "**   ./run_model\n";
    out << "**\n";
    out << "**   note1: if cvode is in your library path, you can omit path specifications.\n";
    out << "**\n";
    out << "**-----------------------------------------------------------------------------\n";
    out << "**\n";
    out << "**   Usage in C++ :\n";
    out << "**\n";
    out << "**   Result result;\n";
    out << "**   vector<double> time_points;\n";
    out << "**   vector<double> species_initial_values;\n";
    out << "**   vector<double> parameters;\n";
    out << "**   result = simulate(timepoints, species_initial_values, parameters);\n";
    out << "**\n";
    out << "**   result.status: is the simulation status\n";
    out << "**   result.species: is the time series for each species, result.species[N][t]\n";
    out << "**      is the value of species N at time t\n";
    out << "**   result.observables: is the time series for each observable, result.observables[N][t]\n";
    out << "**      is the value of observable N at time t\n";
    out << "*/\n\n";

    // ===== Library headers =====
    out << "/* Library headers */\n";
    out << "#include <stdlib.h>\n";
    out << "#include <math.h>\n";
    out << "#include <algorithm>\n";
    out << "#include <cmath>\n";
    out << "#include <iostream>\n";
    out << "#include <vector>\n\n";
    out << R"(#include <cvode/cvode.h>             /* prototypes for CVODE  */
#include <nvector/nvector_serial.h>  /* serial N_Vector       */
#include <sundials/sundials_iterative.h>
#include <sundials/sundials_linearsolver.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunlinsol/sunlinsol_spgmr.h>

#include <sunnonlinsol/sunnonlinsol_fixedpoint.h>

using namespace std;

)";

    // ===== Problem dimensions =====
    out << "/* Problem Dimensions */\n";
    out << "#define __N_PARAMETERS__   " << nParams << "\n";
    out << "#define __N_EXPRESSIONS__  " << nParams << "\n";
    out << "#define __N_OBSERVABLES__  " << groups.size() << "\n";
    out << "#define __N_RATELAWS__     " << nRxns << "\n";
    out << "#define __N_SPECIES__      " << nSpecies << "\n\n";

    std::unordered_map<std::string, std::size_t> paramIndex;
    for (std::size_t i = 0; i < nParams; ++i) {
        paramIndex[paramNames[i]] = i;
    }
    std::unordered_map<std::string, std::size_t> obsIndex;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        obsIndex[groups[g].name] = g;
    }

    // ===== calc_expressions, calc_observables, calc_ratelaws =====
    const auto derivedRateParams = NetWriter::buildDerivedRateParams(model, network);
    CppExportHelpers helpers;
    helpers.modelSourcePath = model.getSourcePath();
    helpers.tfunBaseDir = opts.tfunBaseDir;
    for (const auto& param : model.getParameters().all()) {
        if (model.getParameters().isTimeDependent(param.getName())) {
            helpers.timeDependentParams.insert(param.getName());
        }
    }
    std::ostringstream funcsOut;

    funcsOut << "/* Calculate expressions */\n";
    funcsOut << "void\n";
    funcsOut << "calc_expressions ( N_Vector expressions, double * parameters, double t = 0.0 )\n";
    funcsOut << "{\n";
    bool hasTimeDependentParams = false;
    std::ostringstream timeExprOut;
    {
        const auto& allParams = model.getParameters().all();
        std::vector<ast::Expression> expandedParams;
        expandedParams.reserve(nParams);
        for (std::size_t i = 0; i < nParams; ++i) {
            expandedParams.push_back(inlineModelFunctions(
                allParams[i].getExpression(), model.getFunctions(), paramIndex, obsIndex));
        }
        std::vector<int> state(nParams, 0);
        std::vector<std::size_t> order;
        std::function<void(std::size_t)> visit = [&](std::size_t idx) {
            if (state[idx] != 0) return;
            state[idx] = 1;
            for (const auto& dep : expandedParams[idx].getDependencies()) {
                auto it = paramIndex.find(dep);
                if (it != paramIndex.end()) visit(it->second);
            }
            state[idx] = 2;
            order.push_back(idx);
        };
        for (std::size_t i = 0; i < nParams; ++i) visit(i);
        for (const std::size_t i : order) {
            const auto& expandedParam = expandedParams[i];
            const auto deps = expandedParam.getDependencies();
            const bool isTimeDep = model.getParameters().isTimeDependent(paramNames[i]);
            bool allKnown = !deps.empty() || isTimeDep;
            for (const auto& dep : deps) {
                if (paramIndex.find(dep) == paramIndex.end()) {
                    allKnown = false;
                    break;
                }
            }
            if (allKnown) {
                const std::string rendered =
                    renderExprToCVode(expandedParam, paramIndex, obsIndex, helpers);
                funcsOut << "    NV_Ith_S(expressions," << i << ") = " << rendered << ";";
                if (isTimeDep) {
                    hasTimeDependentParams = true;
                    timeExprOut << "    NV_Ith_S(expressions," << i << ") = " << rendered
                                << ";   /* " << sanitizeCBlockComment(paramNames[i]) << " */\n";
                }
            } else {
                funcsOut << "    NV_Ith_S(expressions," << i << ") = parameters[" << i << "];";
            }
            funcsOut << "   /* " << sanitizeCBlockComment(paramNames[i]) << " */\n";
        }
    }
    funcsOut << "}\n\n";
    if (hasTimeDependentParams) {
        funcsOut << "/* Update time-dependent expressions */\n";
        funcsOut << "void\n";
        funcsOut << "calc_time_expressions ( N_Vector expressions, double t )\n";
        funcsOut << "{\n";
        funcsOut << timeExprOut.str();
        funcsOut << "}\n\n";
    }

    // ===== calc_observables =====
    funcsOut << "/* Calculate observables */\n";
    funcsOut << "void\n";
    funcsOut << "calc_observables ( N_Vector observables, N_Vector species, N_Vector expressions )\n";
    funcsOut << "{\n";
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].entries.empty()) {
            funcsOut << "    NV_Ith_S(observables," << g << ") = 0;";
        } else {
            funcsOut << "    NV_Ith_S(observables," << g << ") = ";
            bool first = true;
            for (const auto& [specIdx, weight] : groups[g].entries) {
                if (!first) funcsOut << " + ";
                if (weight > 1) {
                    funcsOut << weight << "*";
                }
                funcsOut << "NV_Ith_S(species," << specIdx << ")";
                first = false;
            }
            funcsOut << ";";
        }
        funcsOut << "   /* " << sanitizeCBlockComment(groups[g].name) << " */\n";
    }
    funcsOut << "}\n\n";

    // ===== calc_ratelaws =====
    funcsOut << "/* Calculate ratelaws */\n";
    funcsOut << "void\n";
    funcsOut << "calc_ratelaws ( N_Vector ratelaws, N_Vector species, N_Vector expressions, N_Vector observables, double t = 0.0 )\n";
    funcsOut << "{\n";
    funcsOut << "    (void)t;\n";
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = network.reactions.all()[r];
        funcsOut << "    NV_Ith_S(ratelaws," << r << ") = ";

        const std::string& rateLaw = rxn.getRateLaw();
        std::string cleanRate = rateLaw;
        auto localPos = cleanRate.find("|local:");
        if (localPos != std::string::npos) {
            cleanRate = cleanRate.substr(0, localPos);
        }

        const bool absoluteFlux = compile::isAbsoluteFluxReaction(model, rxn);
        const bool totalRate =
            compile::isTotalRateReaction(model, rxn.getOriginRuleName()) ||
            absoluteFlux;
        double statFactor = totalRate ? 1.0 : rxn.getFactor();
        std::optional<ast::Expression> dynUnitExpr;
        if (!totalRate && !absoluteFlux) {
            dynUnitExpr = NetWriter::dynamicUnitConversionExpression(rxn, model, network);
            if (!dynUnitExpr.has_value()) {
                if (const auto unitFactor = NetWriter::computeUnitConversionFactor(rxn, model, network);
                    unitFactor.has_value()) {
                    statFactor *= *unitFactor;
                }
            }
        }
        std::string dynUnitRef;
        if (dynUnitExpr.has_value()) {
            const auto expandedUnit = ast::partialEvaluate(
                inlineModelFunctions(*dynUnitExpr, model.getFunctions(), paramIndex, obsIndex),
                model.getFunctions());
            dynUnitRef = wrapIfNeeded(
                renderExprToCVode(expandedUnit, paramIndex, obsIndex, helpers));
        }

        bool consumedReactants = false;
        std::optional<ast::Expression> parsedRate;
        if (const auto dIt = derivedRateParams.find(rxn.getOriginRuleName());
            dIt != derivedRateParams.end() &&
            (dIt->second.isLocalFunction || dIt->second.isPerReactionLocalFunction)) {
            if (const auto fnIt = dIt->second.perReactionRateFunctions.find(r);
                fnIt != dIt->second.perReactionRateFunctions.end()) {
                parsedRate = fnIt->second.second;
            } else if (const auto rxnIt = dIt->second.perReactionRates.find(r);
                       rxnIt != dIt->second.perReactionRates.end()) {
                parsedRate = ast::Expression::number(rxnIt->second.second);
            } else if (!rxn.getReactants().empty()) {
                if (const auto spIt = dIt->second.perSpeciesRates.find(rxn.getReactants()[0]);
                    spIt != dIt->second.perSpeciesRates.end()) {
                    parsedRate = ast::Expression::number(spIt->second.second);
                }
            }
        }
        if (!parsedRate.has_value()) {
            parsedRate = rxn.getRateExpression();
        }
        if (!parsedRate.has_value()) {
            double leadingFactor = 1.0;
            parsedRate = parseRateLawExpression(cleanRate, leadingFactor);
            statFactor *= leadingFactor;
        }

        if (parsedRate.has_value()) {
            const auto expanded = ast::partialEvaluate(
                expandTopLevelRateExpression(
                    *parsedRate, rxn, model.getFunctions(), paramIndex, obsIndex, consumedReactants),
                model.getFunctions());
            if (expanded.kind() == ast::ExpressionKind::Number) {
                funcsOut << std::setprecision(17) << (statFactor * expanded.numberValue());
            } else {
                const std::string rateRef = renderExprToCVode(expanded, paramIndex, obsIndex, helpers);
                const bool willMultiply =
                    (std::abs(statFactor - 1.0) > 1e-12) ||
                    !dynUnitRef.empty() ||
                    (!absoluteFlux && !consumedReactants && !rxn.getReactants().empty());
                const std::string safeRef = willMultiply ? wrapIfNeeded(rateRef) : rateRef;
                if (std::abs(statFactor - 1.0) > 1e-12) {
                    funcsOut << std::setprecision(17) << statFactor << "*" << safeRef;
                } else {
                    funcsOut << safeRef;
                }
            }
        } else {
            bool isNumeric = false;
            double rateVal = 0.0;
            try {
                std::size_t pos = 0;
                rateVal = std::stod(cleanRate, &pos);
                if (pos == cleanRate.size()) isNumeric = true;
            } catch (...) {}

            if (isNumeric) {
                double combined = statFactor * rateVal;
                funcsOut << std::setprecision(17) << combined;
            } else {
                const auto paramIt = paramIndex.find(cleanRate);
                if (paramIt == paramIndex.end()) {
                    throw std::runtime_error(
                        "C++ export: unresolved reaction rate expression '" + cleanRate + "'");
                }
                const std::string rateRef = "NV_Ith_S(expressions," + std::to_string(paramIt->second) + ")";
                const bool willMultiply =
                    (std::abs(statFactor - 1.0) > 1e-12) ||
                    !dynUnitRef.empty() ||
                    (!absoluteFlux && !consumedReactants && !rxn.getReactants().empty());
                const std::string safeRef = willMultiply ? wrapIfNeeded(rateRef) : rateRef;
                if (std::abs(statFactor - 1.0) > 1e-12) {
                    funcsOut << std::setprecision(17) << statFactor << "*" << safeRef;
                } else {
                    funcsOut << safeRef;
                }
            }
        }

        if (!dynUnitRef.empty()) {
            funcsOut << "*" << dynUnitRef;
        }

        // Multiply by reactant concentrations (unless absoluteFlux or special rate law already includes them)
        if (!absoluteFlux && !consumedReactants) {
            for (const auto idx : rxn.getReactants()) {
                funcsOut << "*NV_Ith_S(species," << idx << ")";
            }
        }

        funcsOut << ";\n";
    }
    funcsOut << "}\n\n\n";

    if (helpers.needTruthy) {
        out << "static inline int bng_truthy(double v) {\n"
            << "    return (v != 0.0 && !isnan(v)) ? 1 : 0;\n"
            << "}\n\n";
    }
    if (helpers.needSat) {
        out << "static inline double bng_sat(double vmax, double km, double s) {\n"
            << "    if (isnan(vmax) || isnan(km) || isnan(s)) return NAN;\n"
            << "    if (km >= 0.0 && s <= 0.0) return 0.0;\n"
            << "    double abs_k = fabs(km), abs_s = fabs(s);\n"
            << "    double scale = (abs_k >= abs_s) ? abs_k : abs_s;\n"
            << "    if (scale == 0.0) return 0.0;\n"
            << "    if (abs_s >= abs_k) {\n"
            << "        double s_hat = copysign(1.0, s), k_hat = km / scale, denom = k_hat + s_hat;\n"
            << "        return (denom != 0.0) ? (vmax * (s_hat / denom)) : 0.0;\n"
            << "    }\n"
            << "    double k_hat = copysign(1.0, km), s_hat = s / scale, denom = k_hat + s_hat;\n"
            << "    if (denom == 0.0) return 0.0;\n"
            << "    if (scale <= 1.0) {\n"
            << "        if (fabs(vmax) > 1.0) return ((vmax * s) / scale) / denom;\n"
            << "        return (vmax * s_hat) / denom;\n"
            << "    }\n"
            << "    if (fabs(vmax) >= abs_s) return ((vmax / scale) * s) / denom;\n"
            << "    return (vmax * s_hat) / denom;\n"
            << "}\n\n";
    }
    if (helpers.needMm4) {
        out << "static inline double bng_mm4(double kcat, double km, double st, double et) {\n"
            << "    if (isnan(kcat) || isnan(km) || isnan(st) || isnan(et)) return NAN;\n"
            << "    if (st <= 0.0 || et <= 0.0) return 0.0;\n"
            << "    if (km == 0.0) return kcat * (st < et ? st : et);\n"
            << "    if (isinf(km) && km > 0.0) return (isfinite(kcat) && isfinite(st) && isfinite(et)) ? 0.0 : NAN;\n"
            << "    if (km > 0.0 && (isinf(st) || isinf(et))) return kcat * (st < et ? st : et);\n"
            << "    if (km < 0.0) {\n"
            << "        double b = st - km - et, disc = b * b + 4.0 * st * km;\n"
            << "        if (disc < 0.0) return 0.0;\n"
            << "        double q = sqrt(disc);\n"
            << "        double s = (b >= 0.0) ? (0.5 * (b + q)) : ((q - b) != 0.0 ? (2.0 * st * km / (q - b)) : 0.0);\n"
            << "        return (km + s != 0.0) ? (kcat * et * s / (km + s)) : 0.0;\n"
            << "    }\n"
            << "    double m = km; if (st > m) m = st; if (et > m) m = et;\n"
            << "    if (m == 0.0) return 0.0;\n"
            << "    double k_hat = km / m, s_hat = st / m, e_hat = et / m;\n"
            << "    double b_hat = s_hat - k_hat - e_hat;\n"
            << "    double disc = b_hat * b_hat + 4.0 * s_hat * k_hat;\n"
            << "    double q_hat = (disc > 0.0) ? sqrt(disc) : 0.0;\n"
            << "    double sigma = s_hat + e_hat + k_hat + q_hat;\n"
            << "    if (sigma == 0.0) return 0.0;\n"
            << "    double lo = (st < et) ? st : et, hi = (st > et) ? st : et;\n"
            << "    if (hi == m) return (2.0 / sigma) * (kcat * lo);\n"
            << "    double t0 = (km <= 1.0 || fabs(kcat) < hi) ? kcat : (kcat / km);\n"
            << "    double t1 = lo;\n"
            << "    double t2 = (km <= 1.0 || fabs(kcat) < hi) ? (hi / km) : hi;\n"
            << "    double tmp;\n"
            << "    if (fabs(t0) > fabs(t1)) { tmp = t0; t0 = t1; t1 = tmp; }\n"
            << "    if (fabs(t1) > fabs(t2)) { tmp = t1; t1 = t2; t2 = tmp; }\n"
            << "    if (fabs(t0) > fabs(t1)) { tmp = t0; t0 = t1; t1 = tmp; }\n"
            << "    return (2.0 / sigma) * ((t0 * t2) * t1);\n"
            << "}\n\n";
    }
    if (helpers.needRint) {
        out << "static inline double bng_rint(double x) {\n"
            << "    if (!isfinite(x)) return x;\n"
            << "    double fl = floor(x);\n"
            << "    return (x - fl >= 0.5) ? (fl + 1.0) : fl;\n"
            << "}\n\n";
    }
    if (helpers.needMinMax) {
        out << "static inline double bng_min(double a, double b) {\n"
            << "    return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);\n"
            << "}\n"
            << "static inline double bng_max(double a, double b) {\n"
            << "    return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);\n"
            << "}\n\n";
    }
    if (helpers.needHill) {
        out << "static inline double bng_hill(double vmax, double kh, double n, double s) {\n"
            << "    if (isnan(vmax) || isnan(kh) || isnan(n) || isnan(s)) return NAN;\n"
            << "    if (s <= 0.0) {\n"
            << "        if (kh > 0.0) {\n"
            << "            if (n < 0.0) return vmax;\n"
            << "            if (n == 0.0) return 0.5 * vmax;\n"
            << "        }\n"
            << "        return 0.0;\n"
            << "    }\n"
            << "    if (kh > 0.0) {\n"
            << "        if (n == 0.0) return 0.5 * vmax;\n"
            << "        double u = n * (log(s) - log(kh));\n"
            << "        if (isnan(u)) return u;\n"
            << "        if (u >= 0.0) return vmax / (1.0 + exp(-u));\n"
            << "        double e = exp(u);\n"
            << "        return vmax * (e / (1.0 + e));\n"
            << "    }\n"
            << "    if (kh == 0.0) {\n"
            << "        if (n > 0.0) return vmax;\n"
            << "        if (n == 0.0) return 0.5 * vmax;\n"
            << "        return 0.0;\n"
            << "    }\n"
            << "    double sn = pow(s, n);\n"
            << "    double den = pow(kh, n) + sn;\n"
            << "    return (den != 0.0) ? (vmax * sn / den) : 0.0;\n"
            << "}\n\n";
    }
    if (helpers.needQuotient) {
        out << "static inline double bng_quotient(double a, double b) {\n"
            << "    if (!isfinite(a) || isnan(b) || b == 0.0) return NAN;\n"
            << "    if (isinf(b) || a == 0.0) return 0.0;\n"
            << "    double dividend = fabs(a);\n"
            << "    double divisor = fabs(b);\n"
            << "    double q = trunc(dividend / divisor);\n"
            << "    if (isfinite(q) && q != 0.0) {\n"
            << "        if (q <= ldexp(1.0, 53)) {\n"
            << "            int odd = (fmod(dividend, 2.0 * divisor) >= divisor) ? 1 : 0;\n"
            << "            if (odd != (fmod(q, 2.0) != 0.0 ? 1 : 0)) q -= 1.0;\n"
            << "        } else {\n"
            << "            int shift = ilogb(q) - 52;\n"
            << "            double step = ldexp(1.0, shift);\n"
            << "            if (fmod(q / step, 2.0) != 0.0) {\n"
            << "                double stride = ldexp(divisor, shift);\n"
            << "                double offset = fmod(dividend, 2.0 * stride) - 0.5 * stride;\n"
            << "                if (offset >= 0.0 && offset < divisor) q -= step;\n"
            << "            }\n"
            << "        }\n"
            << "    }\n"
            << "    return (q == 0.0 || signbit(a) == signbit(b)) ? q : -q;\n"
            << "}\n\n";
    }
    if (helpers.needRem) {
        out << "static inline double bng_rem(double a, double b) {\n"
            << "    if (!isfinite(a) || !isfinite(b) || b == 0.0) return NAN;\n"
            << "    return fmod(a, b);\n"
            << "}\n\n";
    }
    if (helpers.needArrhenius) {
        out << "static inline double bng_arrhenius(double phi, double ea) {\n"
            << "    if (isnan(phi)) return NAN;\n"
            << "    return exp(-ea);\n"
            << "}\n\n";
    }
    if (helpers.needMratio) {
        out << "static inline double bng_mratio(double a, double b, double z) {\n"
            << "    if (!isfinite(a) || !isfinite(b) || !isfinite(z)) return NAN;\n"
            << "    const double eps = 1e-16, tiny = 1e-32;\n"
            << "    double f_save = tiny, c_save = tiny, d_save = 0.0, err = 1.0 + eps, f = tiny;\n"
            << "    int i_odd = 0, i_even = 0;\n"
            << "    for (int j = 1; err > eps && j <= 1000000; ++j) {\n"
            << "        double p = 1.0;\n"
            << "        if (j > 1) {\n"
            << "            double den = (b + (double)(j - 2)) * (b + (double)(j - 1));\n"
            << "            if (den == 0.0) return NAN;\n"
            << "            double num = ((j % 2) != 0) ? (z * (a + (double)(++i_odd)))\n"
            << "                                        : (z * (a - (b + (double)((++i_even) - 1))));\n"
            << "            p = num / den;\n"
            << "        }\n"
            << "        double d = 1.0 + p * d_save; if (fabs(d) < tiny) d = tiny;\n"
            << "        double c = 1.0 + p / c_save; if (fabs(c) < tiny) c = tiny;\n"
            << "        d = 1.0 / d;\n"
            << "        double delta = c * d;\n"
            << "        f = delta * f_save;\n"
            << "        if (!isfinite(f)) return NAN;\n"
            << "        err = fabs(delta - 1.0);\n"
            << "        f_save = f; c_save = c; d_save = d;\n"
            << "    }\n"
            << "    return f;\n"
            << "}\n\n";
    }
    if (!helpers.tfunTables.empty()) {
        for (std::size_t ti = 0; ti < helpers.tfunTables.size(); ++ti) {
            const auto& [xs, ys] = helpers.tfunTables[ti];
            out << std::setprecision(17) << "static const double bng_tfun_x_" << ti << "[] = {";
            for (std::size_t i = 0; i < xs.size(); ++i) {
                if (i > 0) out << ", ";
                out << xs[i];
            }
            out << "};\n";
            out << std::setprecision(17) << "static const double bng_tfun_y_" << ti << "[] = {";
            for (std::size_t i = 0; i < ys.size(); ++i) {
                if (i > 0) out << ", ";
                out << ys[i];
            }
            out << "};\n";
        }
        out << "static inline double bng_tfun(const double *xs, const double *ys, int n, double x, int is_step) {\n"
            << "    if (n <= 0) return 0.0;\n"
            << "    if (isnan(x)) return NAN;\n"
            << "    if (n == 1 || x < xs[0]) return ys[0];\n"
            << "    if (x >= xs[n - 1]) return ys[n - 1];\n"
            << "    int lo = 0, hi = n;\n"
            << "    while (lo < hi) {\n"
            << "        int mid = lo + (hi - lo) / 2;\n"
            << "        if (xs[mid] <= x) lo = mid + 1;\n"
            << "        else hi = mid;\n"
            << "    }\n"
            << "    if (lo <= 0) return ys[0];\n"
            << "    if (lo >= n) return ys[n - 1];\n"
            << "    int i = lo - 1;\n"
            << "    if (is_step || xs[lo] == xs[i] || x == xs[i] || ys[i] == ys[lo]) return ys[i];\n"
            << "    double dx = xs[lo] - xs[i];\n"
            << "    double alpha = isfinite(dx)\n"
            << "        ? ((x - xs[i]) / dx)\n"
            << "        : ((0.5 * x - 0.5 * xs[i]) / (0.5 * xs[lo] - 0.5 * xs[i]));\n"
            << "    return (1.0 - alpha) * ys[i] + alpha * ys[lo];\n"
            << "}\n\n";
    }
    out << funcsOut.str();

    const bool hasAffineStepKnots = !helpers.tfunAffineStepSpecs.empty();
    const bool hasStateStepRoots = !helpers.tfunStateStepRoots.empty();
    const bool hasStepDiscontinuities = hasAffineStepKnots || hasStateStepRoots;

    if (hasStepDiscontinuities) {
        out << "struct BngCvodeData {\n";
        out << "    N_Vector expressions;\n";
        out << "    N_Vector observables;\n";
        out << "    N_Vector ratelaws;\n";
        out << "    double seg_a;\n";
        out << "    double seg_b;\n";
        out << "    bool use_seg_bounds;\n";
        out << "};\n\n";
    }

    if (hasAffineStepKnots) {
        out << "static inline vector<double> calc_step_tfun_knots(N_Vector expressions, double t_start, double t_end) {\n";
        out << "    vector<double> raw;\n";
        for (std::size_t si = 0; si < helpers.tfunAffineStepSpecs.size(); ++si) {
            const auto& spec = helpers.tfunAffineStepSpecs[si];
            out << "    {\n";
            out << "        const double slope = (" << spec.slopeExpr << ");\n";
            out << "        const double offset = (" << spec.offsetExpr << ");\n";
            out << std::setprecision(17) << "        static const double xs[] = {";
            for (std::size_t k = 0; k < spec.jumpKnots.size(); ++k) {
                if (k > 0) out << ", ";
                out << spec.jumpKnots[k];
            }
            out << "};\n";
            out << "        if (std::isfinite(slope) && slope != 0.0 && std::isfinite(offset)) {\n";
            out << "            for (double xk : xs) {\n";
            out << "                const double tk = (xk - offset) / slope;\n";
            out << "                if (std::isfinite(tk) && tk > t_start && tk < t_end) raw.push_back(tk);\n";
            out << "            }\n";
            out << "        }\n";
            out << "    }\n";
        }
        out << "    std::sort(raw.begin(), raw.end());\n";
        out << "    vector<double> uniq;\n";
        out << "    const double tol = 1e-12 * std::max(1.0, std::max(std::fabs(t_start), std::fabs(t_end)));\n";
        out << "    for (double tk : raw) {\n";
        out << "        if (uniq.empty() || tk - uniq.back() > tol) uniq.push_back(tk);\n";
        out << "    }\n";
        out << "    return uniq;\n";
        out << "}\n\n";
    }

    if (hasStateStepRoots) {
        out << "#define __N_STEP_TFUN_ROOTS__ " << helpers.tfunStateStepRoots.size() << "\n";
        out << std::setprecision(17) << "static const double bng_step_tfun_root_knots[] = {";
        for (std::size_t ri = 0; ri < helpers.tfunStateStepRoots.size(); ++ri) {
            if (ri > 0) out << ", ";
            out << helpers.tfunStateStepRoots[ri].knotValue;
        }
        out << "};\n";
        out << "int calc_step_tfun_roots(sunrealtype t, N_Vector species, sunrealtype *gout, void *user_data) {\n";
        out << "    BngCvodeData *data = static_cast<BngCvodeData *>(user_data);\n";
        out << "    N_Vector expressions = data->expressions;\n";
        out << "    N_Vector observables = data->observables;\n";
        if (hasTimeDependentParams) {
            out << "    calc_time_expressions(expressions, t);\n";
        }
        out << "    calc_observables(observables, species, expressions);\n";
        for (std::size_t ri = 0; ri < helpers.tfunStateStepRoots.size(); ++ri) {
            out << std::setprecision(17) << "    gout[" << ri << "] = ("
                << helpers.tfunStateStepRoots[ri].counterExpr << ") - ("
                << helpers.tfunStateStepRoots[ri].knotValue << ");\n";
        }
        out << "    return 0;\n";
        out << "}\n\n";
    }

    // ===== calc_species_deriv =====
    out << "/* Calculate species derivatives */\n";
    out << "int\n";
    out << "calc_species_deriv ( sunrealtype time, N_Vector species, N_Vector Dspecies, void * f_data )\n";
    out << "{\n";
    out << "    int         return_val;\n";
    if (hasStepDiscontinuities) {
        out << "    BngCvodeData *data = static_cast<BngCvodeData *>(f_data);\n";
        out << "    N_Vector expressions = data->expressions;\n";
        out << "    N_Vector observables = data->observables;\n";
        out << "    N_Vector ratelaws    = data->ratelaws;\n";
        out << "    sunrealtype eval_time = time;\n";
        out << "    if (data->use_seg_bounds && data->seg_b > data->seg_a) {\n";
        out << "        if (eval_time <= data->seg_a) eval_time = std::nextafter(data->seg_a, data->seg_b);\n";
        out << "        else if (eval_time >= data->seg_b) eval_time = std::nextafter(data->seg_b, data->seg_a);\n";
        out << "    }\n\n";
        if (hasTimeDependentParams) {
            out << "    /* update time-dependent expressions */\n";
            out << "    calc_time_expressions( expressions, eval_time );\n\n";
        }
        out << "    /* calculate observables */\n";
        out << "    calc_observables( observables, species, expressions );\n\n";
        out << "    /* calculate ratelaws */\n";
        out << "    calc_ratelaws( ratelaws, species, expressions, observables, eval_time );\n\n";
    } else {
        out << "    N_Vector *  temp_data;\n";
        out << "\n";
        out << "    N_Vector    expressions;\n";
        out << "    N_Vector    observables;\n";
        out << "    N_Vector    ratelaws;\n";
        out << "\n";
        out << "    /* cast temp_data */\n";
        out << "    temp_data = (N_Vector*)f_data;\n";
        out << "\n";
        out << "    /* sget ratelaws Vector */\n";
        out << "    expressions = temp_data[0];\n";
        out << "    observables = temp_data[1];\n";
        out << "    ratelaws    = temp_data[2];\n";
        out << "\n";
        if (hasTimeDependentParams) {
            out << "    /* update time-dependent expressions */\n";
            out << "    calc_time_expressions( expressions, time );\n";
            out << "\n";
        }
        out << "    /* calculate observables */\n";
        out << "    calc_observables( observables, species, expressions );\n";
        out << "\n";
        out << "    /* calculate ratelaws */\n";
        out << "    calc_ratelaws( ratelaws, species, expressions, observables, time );\n";
        out << "\n";
    }
    out << "    /* calculate derivatives */\n";

    // Build derivative expressions from stoichiometry
    // First initialize all to zero
    for (std::size_t i = 0; i < nSpecies; ++i) {
        out << "    NV_Ith_S(Dspecies," << i << ") = ";
        if (fixedSpecies[i]) {
            out << "0; /* fixed species */\n";
            continue;
        }

        // Find stoich entry for this species
        bool found = false;
        for (const auto& entry : stoich) {
            if (entry.speciesIndex == i) {
                found = true;
                bool first = true;
                for (const auto& [rxnIdx, coeff] : entry.rxnCoeffs) {
                    if (first) {
                        if (coeff == 1) {
                            out << "NV_Ith_S(ratelaws," << rxnIdx << ")";
                        } else if (coeff == -1) {
                            out << "-NV_Ith_S(ratelaws," << rxnIdx << ")";
                        } else {
                            out << coeff << "*NV_Ith_S(ratelaws," << rxnIdx << ")";
                        }
                    } else {
                        if (coeff == 1) {
                            out << " + NV_Ith_S(ratelaws," << rxnIdx << ")";
                        } else if (coeff == -1) {
                            out << " - NV_Ith_S(ratelaws," << rxnIdx << ")";
                        } else if (coeff > 0) {
                            out << " + " << coeff << "*NV_Ith_S(ratelaws," << rxnIdx << ")";
                        } else {
                            out << " - " << (-coeff) << "*NV_Ith_S(ratelaws," << rxnIdx << ")";
                        }
                    }
                    first = false;
                }
                break;
            }
        }
        if (!found) {
            out << "0";
        }
        out << ";\n";
    }

    out << "\n";
    out << "    return(0);\n";
    out << "}\n\n";

    // ===== check_flag =====
    out << "/*  Check function return value...\n";
    out << " *   opt == 0 means SUNDIALS function allocates memory so check if\n";
    out << " *            returned NULL pointer\n";
    out << " *   opt == 1 means SUNDIALS function returns a flag so check if\n";
    out << " *            flag >= 0\n";
    out << " *   opt == 2 means function allocates memory so check if returned\n";
    out << " *            NULL pointer\n";
    out << " */\n";
    out << "int check_flag(void *flagvalue, const char *funcname, int opt)\n";
    out << "{\n";
    out << "    int *errflag;\n";
    out << "\n";
    out << "    /* Check if SUNDIALS function returned NULL pointer - no memory allocated */\n";
    out << "    if (opt == 0 && flagvalue == NULL)\n";
    out << "    {\n";
    out << "        cout << \"\\nSUNDIALS_ERROR: \" << funcname << \"() failed - returned NULL pointer\" << endl;\n";
    out << "        return(1);\n";
    out << "    }\n";
    out << "\n";
    out << "    /* Check if flag < 0 */\n";
    out << "    else if (opt == 1)\n";
    out << "    {\n";
    out << "        errflag = (int *) flagvalue;\n";
    out << "        if (*errflag < 0)\n";
    out << "        {\n";
    out << "            cout << \"\\nSUNDIALS_ERROR: \" << funcname << \"() failed with flag = \" << *errflag << endl;\n";
    out << "            return(1);\n";
    out << "        }\n";
    out << "    }\n";
    out << "\n";
    out << "    /* Check if function returned NULL pointer - no memory allocated */\n";
    out << "    else if (opt == 2 && flagvalue == NULL)\n";
    out << "    {\n";
    out << "        cout << \"\\nMEMORY_ERROR: \" << funcname << \"() failed - returned NULL pointer\" << endl;\n";
    out << "        return(1);\n";
    out << "    }\n";
    out << "\n";
    out << "    return(0);\n";
    out << "}\n\n";

    // ===== Result struct =====
    out << "/*\n";
    out << "**   ========\n";
    out << "**   result structure\n";
    out << "**   ========\n";
    out << "*/\n\n";
    out << "struct Result {\n";
    out << "    int status;\n";
    out << "    vector< vector<double> > species;\n";
    out << "    vector< vector<double> > observables;\n";
    out << "};\n\n";

    // ===== simulate function =====
    out << "/*\n";
    out << "**   ========\n";
    out << "**   main simulate command\n";
    out << "**   ========\n";
    out << "*/\n";
    out << "Result simulate( vector<double> timepoints, vector<double> species_init, vector<double> parameters)\n";
    out << "{\n";
    out << "    int       n_timepoints;\n";
    out << "    size_t    i;\n";
    out << "    size_t    j;\n";
    out << "\n";
    out << R"(    struct SolverResources {
        SUNContext context = nullptr;
        SUNMatrix matrix = nullptr;
        SUNLinearSolver linear = nullptr;
        SUNNonlinearSolver nonlinear = nullptr;
        void* cvode = nullptr;
        N_Vector expressions = nullptr;
        N_Vector observables = nullptr;
        N_Vector ratelaws = nullptr;
        N_Vector species = nullptr;
        N_Vector dspecies = nullptr;
        N_Vector species_probe = nullptr;

        ~SolverResources() {
            if (cvode) CVodeFree(&cvode);
            if (nonlinear) SUNNonlinSolFree(nonlinear);
            if (linear) SUNLinSolFree(linear);
            if (matrix) SUNMatDestroy(matrix);
            if (species_probe) N_VDestroy(species_probe);
            if (dspecies) N_VDestroy(dspecies);
            if (species) N_VDestroy(species);
            if (ratelaws) N_VDestroy(ratelaws);
            if (observables) N_VDestroy(observables);
            if (expressions) N_VDestroy(expressions);
            if (context) SUNContext_Free(&context);
        }
    } resources;
    auto& expressions = resources.expressions;
    auto& observables = resources.observables;
    auto& ratelaws = resources.ratelaws;
    auto& species = resources.species;
    auto& cvode_mem = resources.cvode;
    N_Vector temp_data[3];
    sunrealtype reltol, abstol, time;
    int flag;

)";

    out << "    /* make sure timepoints has correct dimensions */\n";
    out << "    if ( (timepoints.size() < 2) )\n";
    out << "    {  cout << \"TIMEPOINTS must be a vector with 2 or more elements.\" << endl;  return Result {1, {}, {}};  }\n";
    out << "\n";
    out << "    /* make sure species_init has correct dimensions */\n";
    out << "    if ( (species_init.size() != __N_SPECIES__) )\n";
    out << "    {  cout << \"SPECIES_INIT must be a vector with " << nSpecies << " elements.\" << endl;  return Result {1, {}, {}};  }\n";
    out << "\n";
    out << "    /* make sure params has correct dimensions */\n";
    out << "    if ( (parameters.size() != __N_PARAMETERS__) )\n";
    out << "    {  cout << \"PARAMS must be a column vector with " << nParams << " elements.\" << endl;  return Result {1, {}, {}};  }\n";
    out << "\n";
    out << "    /* get number of timepoints */\n";
    out << "    n_timepoints = timepoints.size();\n";
    out << "\n";
    out << "    /* Create output arrays */\n";
    out << "    vector< vector<double> > species_out( __N_SPECIES__ , vector<double> (n_timepoints, 0));\n";
    out << "    vector< vector<double> > observables_out( __N_OBSERVABLES__ , vector<double> (n_timepoints, 0));\n";
    out << "\n";
    out << "    double * ptr_parameters = parameters.data();\n";
    out << "\n";

    out << R"(    const auto failure = [&] {
        return Result {1, species_out, observables_out};
    };
    flag = SUNContext_Create(SUN_COMM_NULL, &resources.context);
    if (flag != SUN_SUCCESS) return failure();

    expressions = N_VNew_Serial(__N_EXPRESSIONS__, resources.context);
    observables = N_VNew_Serial(__N_OBSERVABLES__, resources.context);
    ratelaws = N_VNew_Serial(__N_RATELAWS__, resources.context);
    species = N_VNew_Serial(__N_SPECIES__, resources.context);
    if (!expressions || !observables || !ratelaws || !species) return failure();

)";
    out << "    temp_data[0] = expressions;\n";
    out << "    temp_data[1] = observables;\n";
    out << "    temp_data[2] = ratelaws;\n";
    out << "\n";
    out << "    /* calculate initial expressions */\n";
    out << "    calc_expressions( expressions, ptr_parameters, timepoints[0] );\n";
    out << "\n";
    out << "    /* SOLVE model equations! */\n";
    out << "\n";
    out << "    /* Set the scalar relative tolerance */\n";
    out << "    reltol = " << std::scientific << opts.rtol << ";\n";
    out << "    abstol = " << std::scientific << opts.atol << ";\n";
    out << std::defaultfloat;
    out << "\n";
    out << "    /* Initialize the species vector */\n";
    out << "    for ( i = 0; i < __N_SPECIES__; i++ )\n";
    out << "    {   NV_Ith_S(species,i) = species_init[i];   }\n";
    out << "\n";
    out << "    /* write initial species populations into species_out */\n";
    out << "    for ( i = 0; i < __N_SPECIES__; i++ )\n";
    out << "    {   species_out[i][0] = species_init[i];   }\n";
    out << "\n";
    out << "    /* write initial observables populations into species_out */\n";
    out << "    calc_observables( observables, species, expressions );\n";
    out << "    for ( i = 0; i < __N_OBSERVABLES__; i++ )\n";
    out << "    {   observables_out[i][0] = NV_Ith_S(observables,i);   }\n";
    out << "\n";

    // CVodeCreate
    out << "    /*   Call CVodeCreate to create the solver memory:\n";
    out << "     *   CV_ADAMS or CV_BDF is the linear multistep method\n";
    out << "     *   A pointer to the integrator problem memory is returned and stored in cvode_mem.\n";
    out << "     */\n";
    out << "    cvode_mem = CVodeCreate(" << linearMultistep << ", resources.context);\n";
    out << "    if (check_flag((void *)cvode_mem, \"CVodeCreate\", 0))\n";
    out << "        return failure();\n\n";

    // CVodeInit
    out << "    /*   Call CVodeInit to initialize the integrator memory:\n";
    out << "     *   cvode_mem is the pointer to the integrator memory returned by CVodeCreate\n";
    out << "     *   rhs_func  is the user's right hand side function in y'=f(t,y)\n";
    out << "     *   T0        is the initial time\n";
    out << "     *   y         is the initial dependent variable vector\n";
    out << "     */\n";
    out << "    flag = CVodeInit(cvode_mem, calc_species_deriv, timepoints[0], species);\n";
    out << "    if (check_flag(&flag, \"CVodeInit\", 1))\n";
    out << "        return failure();\n\n";

    // Tolerances
    out << "    /* Set scalar relative and absolute tolerances */\n";
    out << "    flag = CVodeSStolerances(cvode_mem, reltol, abstol);\n";
    out << "    if (check_flag(&flag, \"CVodeSStolerances\", 1))\n";
    out << "        return failure();\n\n";

    // User data
    if (hasStepDiscontinuities) {
        out << "    BngCvodeData cv_data{expressions, observables, ratelaws, timepoints[0], timepoints.back(), false};\n";
        out << "    flag = CVodeSetUserData(cvode_mem, &cv_data);\n";
        out << "    if (check_flag(&flag, \"CVodeSetUserData\", 1))\n";
        out << "        return failure();\n\n";
        if (hasStateStepRoots) {
            out << "    resources.dspecies = N_VNew_Serial(__N_SPECIES__, resources.context);\n";
            out << "    resources.species_probe = N_VNew_Serial(__N_SPECIES__, resources.context);\n";
            out << "    if (!resources.dspecies || !resources.species_probe) return failure();\n";
            out << "    flag = CVodeRootInit(cvode_mem, __N_STEP_TFUN_ROOTS__, calc_step_tfun_roots);\n";
            out << "    if (check_flag(&flag, \"CVodeRootInit\", 1))\n";
            out << "        return failure();\n\n";
        }
    } else {
        out << "    /* pass params to rhs_func */\n";
        out << "    flag = CVodeSetUserData(cvode_mem, &temp_data);\n";
        out << "    if (check_flag(&flag, \"CVodeSetFdata\", 1))\n";
        out << "        return failure();\n\n";
    }

    // CVODE v7 uses explicit solver objects. Adams uses fixed-point
    // iteration and sparse BDF uses matrix-free SPGMR.
    out << solverSetup;
    out << "    if (check_flag(&flag, \"CVODE solver setup\", 1))\n";
    out << "        return failure();\n\n";

    // Solver options
    out << "    flag = CVodeSetMaxNumSteps(cvode_mem, " << opts.maxNumSteps << ");\n";
    out << "    if (check_flag(&flag, \"CVodeSetMaxNumSteps\", 1))\n";
    out << "        return failure();\n\n";

    out << "    flag = CVodeSetMaxErrTestFails(cvode_mem, " << opts.maxErrTestFails << ");\n";
    out << "    if (check_flag(&flag, \"CVodeSetMaxErrTestFails\", 1))\n";
    out << "        return failure();\n\n";

    out << "    flag = CVodeSetMaxConvFails(cvode_mem, " << opts.maxConvFails << ");\n";
    out << "    if (check_flag(&flag, \"CVodeSetMaxConvFails\", 1))\n";
    out << "        return failure();\n\n";

    out << "    flag = CVodeSetMaxStep(cvode_mem, " << opts.maxStep << ");\n";
    out << "    if (check_flag(&flag, \"CVodeSetMaxStep\", 1))\n";
    out << "        return failure();\n\n";

    // Integration loop
    if (hasStepDiscontinuities) {
        out << "    /* integrate across step-TFUN segments and root crossings */\n";
        out << "    vector<double> seg_knots;\n";
        out << "    seg_knots.push_back(timepoints[0]);\n";
        if (hasAffineStepKnots) {
            out << "    for (double tk : calc_step_tfun_knots(expressions, timepoints[0], timepoints.back())) {\n";
            out << "        seg_knots.push_back(tk);\n";
            out << "    }\n";
        }
        out << "    if (timepoints.back() > timepoints[0]) seg_knots.push_back(timepoints.back());\n";
        out << "    size_t out_idx = 1;\n";
        out << "    time = timepoints[0];\n";
        out << "    for (size_t seg_i = 0; seg_i + 1 < seg_knots.size(); ++seg_i) {\n";
        out << "        const double seg_a = seg_knots[seg_i];\n";
        out << "        const double seg_b = seg_knots[seg_i + 1];\n";
        out << "        cv_data.seg_a = seg_a;\n";
        out << "        cv_data.seg_b = seg_b;\n";
        out << "        cv_data.use_seg_bounds = " << (hasAffineStepKnots ? "true" : "false") << ";\n";
        out << "        flag = CVodeSetStopTime(cvode_mem, seg_b);\n";
        out << "        if (check_flag(&flag, \"CVodeSetStopTime\", 1)) return failure();\n";
        out << "        vector<pair<double, int>> targets;\n";
        out << "        while (out_idx < static_cast<size_t>(n_timepoints) && timepoints[out_idx] <= seg_b) {\n";
        out << "            targets.push_back({timepoints[out_idx], static_cast<int>(out_idx)});\n";
        out << "            ++out_idx;\n";
        out << "        }\n";
        out << "        if (targets.empty() || targets.back().first < seg_b) {\n";
        out << "            targets.push_back({seg_b, -1});\n";
        out << "        }\n";
        out << "        for (const auto& [t_goal, record_idx] : targets) {\n";
        out << "            while (time < t_goal) {\n";
        out << "                flag = CVode(cvode_mem, t_goal, species, &time, CV_NORMAL);\n";
        if (hasStateStepRoots) {
            out << "                if (flag == CV_ROOT_RETURN) {\n";
            out << "                    int rootsfound[__N_STEP_TFUN_ROOTS__];\n";
            out << "                    flag = CVodeGetRootInfo(cvode_mem, rootsfound);\n";
            out << "                    if (check_flag(&flag, \"CVodeGetRootInfo\", 1)) return failure();\n";
            out << "                    const double t_rem = t_goal - time;\n";
            out << "                    if (t_rem <= 0.0) break;\n";
            out << "                    calc_species_deriv(time, species, resources.dspecies, &cv_data);\n";
            out << "                    sunrealtype g0[__N_STEP_TFUN_ROOTS__];\n";
            out << "                    sunrealtype g1[__N_STEP_TFUN_ROOTS__];\n";
            out << "                    calc_step_tfun_roots(time, species, g0, &cv_data);\n";
            out << "                    const double h_probe = std::min(1e-8 * std::max(1.0, std::fabs(time)), 0.25 * t_rem);\n";
            out << "                    for (j = 0; j < __N_SPECIES__; ++j) {\n";
            out << "                        NV_Ith_S(resources.species_probe, j) = NV_Ith_S(species, j) + h_probe * NV_Ith_S(resources.dspecies, j);\n";
            out << "                    }\n";
            out << "                    calc_step_tfun_roots(time + h_probe, resources.species_probe, g1, &cv_data);\n";
            out << "                    double dt_nudge = 1e-12 * std::max(1.0, std::fabs(time));\n";
            out << "                    if (h_probe > 0.0) {\n";
            out << "                        for (int ri = 0; ri < __N_STEP_TFUN_ROOTS__; ++ri) {\n";
            out << "                            if (rootsfound[ri] == 0) continue;\n";
            out << "                            const double dg_dt = (g1[ri] - g0[ri]) / h_probe;\n";
            out << "                            if (std::isfinite(dg_dt) && std::fabs(dg_dt) > 1e-15) {\n";
            out << "                                const double need = (std::fabs(g0[ri]) + 1e-10 * std::max(1.0, std::fabs(bng_step_tfun_root_knots[ri]))) / std::fabs(dg_dt);\n";
            out << "                                if (std::isfinite(need) && need > dt_nudge) dt_nudge = need;\n";
            out << "                            }\n";
            out << "                        }\n";
            out << "                    }\n";
            out << "                    dt_nudge = std::min(dt_nudge, std::min(1e-7 * std::max(1.0, std::fabs(time)), t_rem));\n";
            out << "                    for (j = 0; j < __N_SPECIES__; ++j) {\n";
            out << "                        NV_Ith_S(species, j) += dt_nudge * NV_Ith_S(resources.dspecies, j);\n";
            out << "                    }\n";
            out << "                    time += dt_nudge;\n";
            out << "                    flag = CVodeReInit(cvode_mem, time, species);\n";
            out << "                    if (check_flag(&flag, \"CVodeReInit\", 1)) return failure();\n";
            out << "                    flag = CVodeSetStopTime(cvode_mem, seg_b);\n";
            out << "                    if (check_flag(&flag, \"CVodeSetStopTime\", 1)) return failure();\n";
            out << "                    continue;\n";
            out << "                }\n";
        }
        out << "                if (check_flag(&flag, \"CVode\", 1)) return failure();\n";
        out << "                break;\n";
        out << "            }\n";
        out << "            if (record_idx >= 0) {\n";
        out << "                for (j = 0; j < __N_SPECIES__; ++j) species_out[j][record_idx] = NV_Ith_S(species, j);\n";
        if (hasTimeDependentParams) {
            out << "                calc_time_expressions(expressions, time);\n";
        }
        out << "                calc_observables(observables, species, expressions);\n";
        out << "                for (j = 0; j < __N_OBSERVABLES__; ++j) observables_out[j][record_idx] = NV_Ith_S(observables, j);\n";
        out << "            }\n";
        out << "        }\n";
        out << "        if (seg_i + 2 < seg_knots.size()) {\n";
        out << "            flag = CVodeReInit(cvode_mem, seg_b, species);\n";
        out << "            if (check_flag(&flag, \"CVodeReInit\", 1)) return failure();\n";
        out << "        }\n";
        out << "    }\n\n";
    } else {
        out << "    /* integrate to each timepoint */\n";
        out << "    for ( i=1;  i < n_timepoints;  i++ )\n";
        out << "    {\n";
        out << "        flag = CVode(cvode_mem, timepoints[i], species, &time, CV_NORMAL);\n";
        out << "        if (check_flag(&flag, \"CVode\", 1)) return failure();\n";
        out << "        for ( j = 0; j < __N_SPECIES__; j++ )\n";
        out << "        {   species_out[j][i] = NV_Ith_S(species,j);   }\n";
        out << "\n";
        out << "        /* copy observables output from nvector to output array */\n";
        out << "        calc_observables( observables, species, expressions );\n";
        out << "        for ( j = 0; j < __N_OBSERVABLES__; j++ )\n";
        out << "        {   observables_out[j][i] = NV_Ith_S(observables,j);   }\n";
        out << "    }\n\n";
    }

    out << "    return Result {0, species_out, observables_out};\n";
    out << "}\n";

    return out.str();
}

std::string CppExportWriter::convertRateToCVode(const std::string& rate, const std::vector<std::string>& paramNames) {
    std::string result = rate;

    // Replace parameter names with NV_Ith_S(expressions,i) - longer names first
    std::vector<std::pair<std::size_t, std::string>> sorted;
    for (std::size_t i = 0; i < paramNames.size(); ++i) {
        sorted.push_back({i, paramNames[i]});
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second.size() > b.second.size();
    });

    for (const auto& [idx, name] : sorted) {
        std::string paramRef = "NV_Ith_S(expressions," + std::to_string(idx) + ")";
        std::size_t pos = 0;
        while ((pos = result.find(name, pos)) != std::string::npos) {
            bool validStart = (pos == 0 || (!std::isalnum(static_cast<unsigned char>(result[pos - 1])) && result[pos - 1] != '_'));
            bool validEnd = (pos + name.length() >= result.length() ||
                           (!std::isalnum(static_cast<unsigned char>(result[pos + name.length()])) && result[pos + name.length()] != '_'));
            if (validStart && validEnd) {
                result.replace(pos, name.length(), paramRef);
                pos += paramRef.length();
            } else {
                pos += name.length();
            }
        }
    }

    // Translate BNGL math syntax (`^`/`**`, `ln`, `abs`) to C/C++ `<math.h>`
    {
        std::size_t pos = 0;
        while ((pos = result.find("ln(", pos)) != std::string::npos) {
            const bool validStart = (pos == 0 || (!std::isalnum(static_cast<unsigned char>(result[pos - 1])) && result[pos - 1] != '_'));
            if (validStart) {
                result.replace(pos, 2, "log");
                pos += 4;
            } else {
                pos += 3;
            }
        }
    }
    {
        std::size_t pos = 0;
        while ((pos = result.find("abs(", pos)) != std::string::npos) {
            const bool validStart = (pos == 0 || (!std::isalnum(static_cast<unsigned char>(result[pos - 1])) && result[pos - 1] != '_'));
            if (validStart) {
                result.replace(pos, 3, "fabs");
                pos += 5;
            } else {
                pos += 4;
            }
        }
    }
    result = rewritePowOperatorToCVode(std::move(result));

    return result;
}

} // namespace bng::io
