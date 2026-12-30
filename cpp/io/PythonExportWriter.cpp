#include "compile/CompiledModel.hpp"
#include "compile/LegacyAstLowering.hpp"
#include "compile/PatternLowering.hpp"
#include "compile/TotalRate.hpp"
#include "PythonExportWriter.hpp"

#include "EnergyExportGuard.hpp"
#include "NetWriter.hpp"
#include "TfunReader.hpp"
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
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "engine/ObservableProjection.hpp"
#include "parser/ParseBngl.hpp"

namespace bng::io {

namespace {

using detail::expandTopLevelRateExpression;
using detail::inlineModelFunctions;
using detail::parseRateLawExpression;
using detail::toLowerAscii;

std::string sanitizePyComment(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (c == '\r' || c == '\n') out += ' ';
        else out += c;
    }
    return out;
}

std::string escapePyString(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\'': out += "\\'"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            default: out += c; break;
        }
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
    int bracketDepth = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(') { ++parenDepth; continue; }
        if (c == ')') { --parenDepth; continue; }
        if (c == '[') { ++bracketDepth; continue; }
        if (c == ']') { --bracketDepth; continue; }
        if (parenDepth == 0 && bracketDepth == 0) {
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

std::string sanitizeOutputStem(const std::string& rawName) {
    if (rawName.empty()) return {};
    const std::size_t sep = rawName.find_last_of("/\\");
    std::string base = (sep == std::string::npos) ? rawName : rawName.substr(sep + 1);
    std::string clean;
    clean.reserve(base.size());
    for (unsigned char c : base) {
        if (std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.') {
            clean.push_back(static_cast<char>(c));
        } else {
            clean.push_back('_');
        }
    }
    while (!clean.empty() && clean.front() == '.') {
        clean.erase(clean.begin());
    }
    if (clean.empty() || clean == "." || clean == ".." ||
        clean.find("..") != std::string::npos) {
        return {};
    }
    return clean;
}

struct PyAffineStepSpec {
    std::string slopeExpr;
    std::string offsetExpr;
    std::vector<double> jumpKnots;
};

struct PyStateStepRoot {
    std::string counterExpr;
    double knotValue = 0.0;
};

struct PythonExportHelpers {
    bool needMratio = false;
    bool needTfun = false;
    bool needHill = false;
    bool needSat = false;
    bool needMm4 = false;
    bool needRint = false;
    bool needMinMax = false;
    bool needTruthy = false;
    bool needQuotient = false;
    bool needRem = false;
    bool needArrhenius = false;
    std::vector<std::size_t> hillSubstrateSpecies;
    std::vector<PyAffineStepSpec> tfunAffineStepSpecs;
    std::vector<PyStateStepRoot> tfunStateStepRoots;
    std::unordered_set<std::string> timeDependentParams;
    std::filesystem::path modelSourcePath;
    std::filesystem::path tfunBaseDir;
};

std::string renderExprToPython(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    PythonExportHelpers& helpers) {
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
            return "species[" + name.substr(9) + "]";
        }
        if (auto it = paramIndex.find(name); it != paramIndex.end()) {
            return "expressions[" + std::to_string(it->second) + "]";
        }
        if (auto it = obsIndex.find(name); it != obsIndex.end()) {
            return "observables[" + std::to_string(it->second) + "]";
        }
        if (name == "time" || name == "t") return "t";
        if (name == "_pi" || name == "pi" || name == "_PI") return "math.pi";
        if (name == "_e" || name == "e") return "math.e";
        throw std::runtime_error("Python export: unresolved identifier '" + name + "'");
    }
    case Kind::Unary: {
        const auto arg = renderExprToPython(expr.args().front(), paramIndex, obsIndex, helpers);
        if (expr.name() == "-" || expr.name() == "+") {
            return "(" + expr.name() + "(" + arg + "))";
        }
        if (expr.name() == "!" || expr.name() == "~") {
            helpers.needTruthy = true;
            return "(0.0 if _bng_truthy(" + arg + ") else 1.0)";
        }
        return arg;
    }
    case Kind::Binary: {
        const auto lhs = renderExprToPython(expr.args()[0], paramIndex, obsIndex, helpers);
        const auto rhs = renderExprToPython(expr.args()[1], paramIndex, obsIndex, helpers);
        const auto& op = expr.name();
        if (op == "^" || op == "**") {
            return "((" + lhs + ") ** (" + rhs + "))";
        }
        if (op == "%") {
            return "math.fmod(" + lhs + ", " + rhs + ")";
        }
        if (op == "~=") {
            return "(1.0 if (" + lhs + ") != (" + rhs + ") else 0.0)";
        }
        if (op == "&&") {
            helpers.needTruthy = true;
            return "(1.0 if (_bng_truthy(" + lhs + ") and _bng_truthy(" + rhs + ")) else 0.0)";
        }
        if (op == "||") {
            helpers.needTruthy = true;
            return "(1.0 if (_bng_truthy(" + lhs + ") or _bng_truthy(" + rhs + ")) else 0.0)";
        }
        if (op == "^^") {
            helpers.needTruthy = true;
            return "(1.0 if (_bng_truthy(" + lhs + ") != _bng_truthy(" + rhs + ")) else 0.0)";
        }
        if (op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=") {
            return "(1.0 if ((" + lhs + ") " + op + " (" + rhs + ")) else 0.0)";
        }
        return "(" + lhs + " " + op + " " + rhs + ")";
    }
    case Kind::Function:
    case Kind::ObservableRef: {
        const auto& name = expr.name();
        if (expr.args().empty()) {
            if (auto it = obsIndex.find(name); it != obsIndex.end()) {
                return "observables[" + std::to_string(it->second) + "]";
            }
            if (auto it = paramIndex.find(name); it != paramIndex.end()) {
                return "expressions[" + std::to_string(it->second) + "]";
            }
            if (name == "time" || name == "t") return "t";
            const std::string lowerZero = toLowerAscii(name);
            if (lowerZero == "_pi" || lowerZero == "pi") return "math.pi";
            if (lowerZero == "_e" || lowerZero == "e") return "math.e";
            if (lowerZero == "piecewise_undefined") return "float('nan')";
        }
        if (name == "if" && expr.args().size() == 3) {
            const auto& cond = expr.args()[0];
            const auto& thenExpr = expr.args()[1];
            const auto& elseExpr = expr.args()[2];
            if (cond.kind() == Kind::Binary && cond.name() == ">" &&
                cond.args().size() == 2 &&
                cond.args()[0].kind() == Kind::Identifier &&
                cond.args()[0].name().rfind("__bng_sp_", 0) == 0 &&
                cond.args()[1].kind() == Kind::Number &&
                cond.args()[1].numberValue() == 0.0 &&
                elseExpr.kind() == Kind::Number &&
                elseExpr.numberValue() == 0.0 &&
                (thenExpr.kind() == Kind::Function || thenExpr.kind() == Kind::ObservableRef) &&
                toLowerAscii(thenExpr.name()) == "hill" &&
                thenExpr.args().size() == 4 &&
                thenExpr.args()[3].kind() == Kind::Identifier &&
                thenExpr.args()[3].name() == cond.args()[0].name()) {
                const std::string spStr = cond.args()[0].name().substr(9);
                const std::size_t spIdx = static_cast<std::size_t>(std::stoul(spStr));
                if (std::find(helpers.hillSubstrateSpecies.begin(),
                              helpers.hillSubstrateSpecies.end(),
                              spIdx) == helpers.hillSubstrateSpecies.end()) {
                    helpers.hillSubstrateSpecies.push_back(spIdx);
                }
                helpers.needHill = true;
                const auto vmax = renderExprToPython(thenExpr.args()[0], paramIndex, obsIndex, helpers);
                const auto kh = renderExprToPython(thenExpr.args()[1], paramIndex, obsIndex, helpers);
                const auto n = renderExprToPython(thenExpr.args()[2], paramIndex, obsIndex, helpers);
                const auto s = renderExprToPython(thenExpr.args()[3], paramIndex, obsIndex, helpers);
                return "_bng_hill(" + vmax + ", " + kh + ", " + n + ", " + s + ", " + spStr + ")";
            }
        }
        std::vector<std::string> rendered;
        rendered.reserve(expr.args().size());
        for (const auto& a : expr.args()) {
            rendered.push_back(renderExprToPython(a, paramIndex, obsIndex, helpers));
        }
        const std::string lowerName = toLowerAscii(name);
        if ((lowerName == "sat" || lowerName == "mm") && rendered.size() == 3) {
            helpers.needSat = true;
            return "_bng_sat(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if (lowerName == "mm" && rendered.size() == 4) {
            helpers.needMm4 = true;
            return "_bng_mm4(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ", " + rendered[3] + ")";
        }
        if (lowerName == "hill" && rendered.size() == 4) {
            helpers.needHill = true;
            const auto& vmax = rendered[0];
            const auto& kh = rendered[1];
            const auto& n = rendered[2];
            const auto& s = rendered[3];
            return "_bng_hill(" + vmax + ", " + kh + ", " + n + ", " + s + ")";
        }
        if (lowerName == "mratio" && rendered.size() == 3) {
            helpers.needMratio = true;
            return "_bng_mratio(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if (lowerName == "quotient" && rendered.size() == 2) {
            helpers.needQuotient = true;
            return "_bng_quotient(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "rem" && rendered.size() == 2) {
            helpers.needRem = true;
            return "_bng_rem(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "arrhenius" && rendered.size() == 2) {
            helpers.needArrhenius = true;
            return "_bng_arrhenius(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "functionproduct" && rendered.size() == 2) {
            return "((" + rendered[0] + ") * (" + rendered[1] + "))";
        }
        auto joinArgs = [&]() {
            std::ostringstream oss;
            for (std::size_t i = 0; i < rendered.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << rendered[i];
            }
            return oss.str();
        };
        if (lowerName == "if" && rendered.size() == 3) {
            helpers.needTruthy = true;
            return "((" + rendered[1] + ") if _bng_truthy(" + rendered[0] + ") else (" + rendered[2] + "))";
        }
        if ((lowerName == "ln" || lowerName == "log") && rendered.size() == 1) {
            return "math.log(" + rendered[0] + ")";
        }
        if (lowerName == "ceiling" && rendered.size() == 1) {
            return "math.ceil(" + rendered[0] + ")";
        }
        if (lowerName == "abs" && rendered.size() == 1) {
            return "abs(" + rendered[0] + ")";
        }
        if (lowerName == "rint" && rendered.size() == 1) {
            helpers.needRint = true;
            return "_bng_rint(" + rendered[0] + ")";
        }
        if (lowerName == "sign" && rendered.size() == 1) {
            return "(float('nan') if math.isnan(" + rendered[0] + ") else (1.0 if (" + rendered[0] +
                   ") > 0.0 else (-1.0 if (" + rendered[0] + ") < 0.0 else 0.0)))";
        }
        if ((lowerName == "min" || lowerName == "max") && !rendered.empty()) {
            if (rendered.size() == 1) return rendered[0];
            helpers.needMinMax = true;
            return "_bng_" + lowerName + "(" + joinArgs() + ")";
        }
        if (lowerName == "sum") {
            if (rendered.empty()) return "0.0";
            return "sum([" + joinArgs() + "])";
        }
        if (lowerName == "avg" && !rendered.empty()) {
            return "(sum([" + joinArgs() + "]) / " + std::to_string(rendered.size()) + ".0)";
        }
        if (lowerName == "factorial" && rendered.size() == 1) {
            return "math.gamma((" + rendered[0] + ") + 1.0)";
        }
        static const std::set<std::string> kMathFuncs = {
            "exp", "log10", "log2", "sqrt",
            "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "floor", "ceil", "fabs"
        };
        if (kMathFuncs.count(lowerName) > 0 && rendered.size() == 1) {
            return "math." + lowerName + "(" + rendered[0] + ")";
        }
        throw std::runtime_error(
            "Python export: unsupported function '" + name + "' with " +
            std::to_string(rendered.size()) + " argument(s)");
    }
    case Kind::TableFunction: {
        std::vector<double> loadedX;
        std::vector<double> loadedY;
        if (expr.tableXValues().empty() && !expr.tableFilePath().empty()) {
            const auto table = TfunReader::readForModel(
                expr.tableFilePath(), helpers.modelSourcePath, helpers.tfunBaseDir);
            loadedX = table.times;
            loadedY = table.values;
        }
        const auto& xs = loadedX.empty() ? expr.tableXValues() : loadedX;
        const auto& ys = loadedY.empty() ? expr.tableYValues() : loadedY;
        if (xs.empty() || xs.size() != ys.size() || expr.args().size() != 1) {
            throw std::invalid_argument("Python export cannot lower malformed table function");
        }
        helpers.needTfun = true;
        const std::string counter = renderExprToPython(expr.args().front(), paramIndex, obsIndex, helpers);
        if (expr.tableMethod() == "step") {
            const auto stepJumps = detail::collectStepJumpKnots(xs, ys);
            if (!stepJumps.empty()) {
                if (auto affine = detail::tryExtractAffineTimeCounter(
                        expr.args().front(), paramIndex, obsIndex, helpers.timeDependentParams)) {
                    PyAffineStepSpec spec;
                    spec.slopeExpr = renderExprToPython(affine->slope, paramIndex, obsIndex, helpers);
                    spec.offsetExpr = renderExprToPython(affine->offset, paramIndex, obsIndex, helpers);
                    spec.jumpKnots = stepJumps;
                    helpers.tfunAffineStepSpecs.push_back(std::move(spec));
                } else {
                    for (double knotVal : stepJumps) {
                        helpers.tfunStateStepRoots.push_back({counter, knotVal});
                    }
                }
            }
        }
        std::ostringstream out;
        out << std::setprecision(17) << "_bng_tfun([";
        for (std::size_t i = 0; i < xs.size(); ++i) {
            if (i > 0) out << ", ";
            out << xs[i];
        }
        out << "], [";
        for (std::size_t i = 0; i < ys.size(); ++i) {
            if (i > 0) out << ", ";
            out << ys[i];
        }
        out << "], " << counter << ", " << (expr.tableMethod() == "step" ? "True" : "False") << ")";
        return out.str();
    }
    }
    return expr.toString();
}

} // namespace

std::string PythonExportWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network) {
    Options opts;
    return write(model, network, opts);
}

std::string PythonExportWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network, const Options& opts) {
    const compile::CompiledModel compiledModel(model);
    return write(model, compiledModel, network, opts);
}

std::string PythonExportWriter::write(
    const ast::Model& model,
    const compile::CompiledModel& compiledModel,
    const engine::GeneratedNetwork& network,
    const Options& opts) {
    const auto rxnDelays = engine::collectConstantReactionDelays(model, network, "Python export");
    std::vector<bool> rxnHasDelaySlot(network.reactions.size(), false);
    for (std::size_t r = 0; r < network.reactions.size(); ++r) {
        if (rxnDelays[r] > 0.0) {
            rxnHasDelaySlot[r] = true;
        } else if (network.reactions.all()[r].getDelayExpression()) {
            const auto expandedDelay = ast::partialEvaluate(
                *network.reactions.all()[r].getDelayExpression(), model.getFunctions());
            if (!expandedDelay.getDependencies().empty()) {
                rxnHasDelaySlot[r] = true;
            }
        }
    }
    const bool hasDelayedRxns = std::any_of(
        rxnHasDelaySlot.begin(), rxnHasDelaySlot.end(), [](bool v) { return v; });
    requireNoEnergySemantics(model, "Python export");
    compile::requireNoNativeEvents(model, "Python export");
    std::ostringstream py;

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

    // ===== Header =====
    const std::string safeCommentName = sanitizePyComment(modelName);
    py << "# " << safeCommentName << "_pyode.py\n";
    py << "#\n";
    py << "# Python " << (hasDelayedRxns ? "DDE" : "ODE") << " simulation of BioNetGen model '" << safeCommentName << "'.\n";
    py << "# Generated by BioNetGen C++\n";
    py << "#\n";
    py << "# Requires: numpy, scipy\n";
    py << "#   pip install numpy scipy\n";
    py << "#\n";
    py << "# Usage:\n";
    py << "#   python " << safeCommentName << "_pyode.py\n";
    py << "#\n\n";

    // ===== Imports =====
    py << "import math\n";
    py << "import numpy as np\n";
    if (hasDelayedRxns || !opts.stiff) {
        py << "from scipy.integrate import solve_ivp\n";
    } else {
        py << "from scipy.integrate import odeint\n";
    }
    py << "import sys\n";
    py << "import os\n\n";

    // ===== Parameters =====
    py << "# Model dimensions\n";
    py << "N_SPECIES = " << nSpecies << "\n";
    py << "N_OBSERVABLES = " << groups.size() << "\n";
    py << "N_REACTIONS = " << nRxns << "\n";
    py << "N_PARAMETERS = " << nParams << "\n\n";

    py << "# Parameter names\n";
    py << "param_names = [\n";
    for (std::size_t i = 0; i < nParams; ++i) {
        py << "    '" << escapePyString(paramNames[i]) << "',\n";
    }
    py << "]\n\n";

    py << "# Default parameters\n";
    py << "default_parameters = np.array([\n";
    for (std::size_t i = 0; i < nParams; ++i) {
        py << "    " << std::setprecision(17) << paramValues[i] << ",";
        py << "  # " << sanitizePyComment(paramNames[i]) << "\n";
    }
    py << "], dtype=float)\n\n";

    // ===== Species names and initial conditions =====
    py << "# Species names\n";
    py << "species_names = [\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const auto& sp = network.species.get(i);
        py << "    '" << escapePyString(sp.getSpeciesGraph().toString()) << "',\n";
    }
    py << "]\n\n";

    py << "# Default initial species concentrations\n";
    py << "default_y0 = np.array([\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const auto& sp = network.species.get(i);
        py << "    " << std::setprecision(17) << sp.getAmount() << ",";
        py << "  # " << sanitizePyComment(sp.getSpeciesGraph().toString()) << "\n";
    }
    py << "], dtype=float)\n\n";

    // ===== Observable names =====
    py << "# Observable names\n";
    py << "observable_names = [\n";
    for (std::size_t g = 0; g < groups.size(); ++g) {
        py << "    '" << escapePyString(groups[g].name) << "',\n";
    }
    py << "]\n\n";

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
    PythonExportHelpers helpers;
    helpers.modelSourcePath = model.getSourcePath();
    helpers.tfunBaseDir = opts.tfunBaseDir;
    for (const auto& param : model.getParameters().all()) {
        if (model.getParameters().isTimeDependent(param.getName())) {
            helpers.timeDependentParams.insert(param.getName());
        }
    }
    std::ostringstream pyFuncs;

    pyFuncs << "def calc_expressions(parameters, t=0.0):\n";
    pyFuncs << "    \"\"\"Calculate expressions from parameters (and simulation time t).\"\"\"\n";
    pyFuncs << "    expressions = np.zeros(" << nParams << ")\n";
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
                pyFuncs << "    expressions[" << i << "] = "
                        << renderExprToPython(expandedParam, paramIndex, obsIndex, helpers);
            } else {
                pyFuncs << "    expressions[" << i << "] = parameters[" << i << "]";
            }
            pyFuncs << "  # " << sanitizePyComment(paramNames[i]) << "\n";
        }
    }
    pyFuncs << "    return expressions\n\n";

    // ===== calc_species_init =====
    // Recompute parameter-dependent seed species initial populations when the
    // caller supplies custom parameters without an explicit species_init vector.
    pyFuncs << "def calc_species_init(expressions):\n";
    pyFuncs << "    \"\"\"Calculate initial species populations from expressions.\"\"\"\n";
    pyFuncs << "    y0 = np.array(default_y0, dtype=float, copy=True)\n";
    {
        std::shared_ptr<compile::BNGcoreLoweringContext> ownedLoweringContext;
        compile::BNGcoreLoweringContext* loweringContextPtr = network.loweringContext.get();
        if (!loweringContextPtr) {
            ownedLoweringContext = std::make_shared<compile::BNGcoreLoweringContext>(compiledModel);
            loweringContextPtr = ownedLoweringContext.get();
        }
        std::vector<ast::SpeciesGraph> normalizedSeedGraphs;
        std::vector<std::string> normalizedSeedLabels;
        normalizedSeedGraphs.reserve(compiledModel.seeds().size());
        normalizedSeedLabels.reserve(compiledModel.seeds().size());
        for (const auto& compiledSeed : compiledModel.seeds()) {
            auto seedGraph = compile::lowerPatternToSpeciesGraph(
                compiledSeed.pattern, *loweringContextPtr);
            if (!compiledSeed.compartment.empty()) {
                for (auto it = seedGraph.getGraph().begin(); it != seedGraph.getGraph().end(); ++it) {
                    if ((*it)->in_degree() == 0 && (*it)->get_compartment().empty()) {
                        (*it)->set_compartment(compiledSeed.compartment);
                    }
                }
            }
            normalizedSeedLabels.push_back(seedGraph.canonicalLabel());
            normalizedSeedGraphs.push_back(std::move(seedGraph));
        }

        for (std::size_t i = 0; i < nSpecies; ++i) {
            const auto& sp = network.species.get(i);
            const auto speciesLabel = sp.getSpeciesGraph().canonicalLabel();
            std::vector<std::string> renderedTerms;
            double matchedNormalizedSum = 0.0;
            bool hasParamDep = false;
            bool allRenderable = true;
            for (std::size_t sIdx = 0; sIdx < model.getSeedSpecies().size(); ++sIdx) {
                const auto& seed = model.getSeedSpecies()[sIdx];
                const auto& compiledSeed = compiledModel.seeds().at(sIdx);
                if (normalizedSeedLabels[sIdx] == speciesLabel &&
                    compiledSeed.constant == sp.isConstant() &&
                    compiledSeed.compartment == sp.getCompartment() &&
                    sp.getSpeciesGraph().graphIsomorphicTo(
                        normalizedSeedGraphs[sIdx].getGraph())) {
                    try {
                        const double normalized = engine::NetworkGenerator::normalizeSeedAmount(
                            compiledModel, compiledSeed);
                        matchedNormalizedSum += normalized;
                        const auto expanded = inlineModelFunctions(
                            seed.getAmount(), model.getFunctions(), paramIndex, obsIndex);
                        const auto deps = expanded.getDependencies();
                        bool depsKnown = true;
                        for (const auto& dep : deps) {
                            if (paramIndex.find(dep) == paramIndex.end()) {
                                depsKnown = false;
                                break;
                            }
                        }
                        if (!depsKnown) {
                            allRenderable = false;
                            break;
                        }
                        if (!deps.empty()) {
                            hasParamDep = true;
                        }
                        std::string term = renderExprToPython(expanded, paramIndex, obsIndex, helpers);
                        if (compiledSeed.declaredUnit.has_value()) {
                            auto unitSeed = compiledSeed;
                            unitSeed.evaluatedAmount = 1.0;
                            const double unitScale = engine::NetworkGenerator::normalizeSeedAmount(
                                compiledModel, unitSeed);
                            std::string scaleExpr;
                            const auto& unit = *compiledSeed.declaredUnit;
                            if (unit.dimension.length < 0 && unit.dimension.length >= -3 &&
                                unit.dimension.substance == 1 && unit.dimension.time == 0 &&
                                compiledSeed.compartmentId.has_value()) {
                                const auto compIdx = compiledSeed.compartmentId->value();
                                const auto& comp = compiledModel.compartments()[compIdx];
                                if (comp.volume != 0.0 && compIdx < model.getCompartments().size()) {
                                    const auto& astComp = model.getCompartments()[compIdx];
                                    if (astComp.getVolumeExpression().has_value()) {
                                        const auto expandedVol = inlineModelFunctions(
                                            *astComp.getVolumeExpression(),
                                            model.getFunctions(),
                                            paramIndex,
                                            obsIndex);
                                        const auto volDeps = expandedVol.getDependencies();
                                        bool volDepsKnown = true;
                                        for (const auto& dep : volDeps) {
                                            if (paramIndex.find(dep) == paramIndex.end()) {
                                                volDepsKnown = false;
                                                break;
                                            }
                                        }
                                        if (volDepsKnown && !volDeps.empty()) {
                                            hasParamDep = true;
                                            const double perUnitVol = unitScale / comp.volume;
                                            const std::string volPy = renderExprToPython(
                                                expandedVol, paramIndex, obsIndex, helpers);
                                            if (std::abs(perUnitVol - 1.0) > 1e-12) {
                                                std::ostringstream perVolSs;
                                                perVolSs << std::setprecision(17) << perUnitVol;
                                                scaleExpr = "(" + volPy + " * " + perVolSs.str() + ")";
                                            } else {
                                                scaleExpr = "(" + volPy + ")";
                                            }
                                        }
                                    }
                                }
                            }
                            if (scaleExpr.empty() && std::abs(unitScale - 1.0) > 1e-12) {
                                std::ostringstream scaleSs;
                                scaleSs << std::setprecision(17) << unitScale;
                                scaleExpr = scaleSs.str();
                            }
                            if (!scaleExpr.empty()) {
                                term = "(" + term + " * " + scaleExpr + ")";
                            }
                        }
                        renderedTerms.push_back(std::move(term));
                    } catch (const std::exception&) {
                        allRenderable = false;
                        break;
                    }
                }
            }
            if (allRenderable && hasParamDep && !renderedTerms.empty() &&
                std::abs(sp.getAmount() - matchedNormalizedSum) <=
                    1e-12 * std::max(1.0, std::abs(sp.getAmount()))) {
                pyFuncs << "    y0[" << i << "] = ";
                for (std::size_t tIdx = 0; tIdx < renderedTerms.size(); ++tIdx) {
                    if (tIdx > 0) pyFuncs << " + ";
                    pyFuncs << renderedTerms[tIdx];
                }
                pyFuncs << "  # " << sanitizePyComment(sp.getSpeciesGraph().toString()) << "\n";
            }
        }
    }
    pyFuncs << "    return y0\n\n";

    // ===== calc_observables =====
    pyFuncs << "def calc_observables(species, expressions):\n";
    pyFuncs << "    \"\"\"Calculate observables from species concentrations.\"\"\"\n";
    pyFuncs << "    observables = np.zeros(" << groups.size() << ")\n";
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].entries.empty()) {
            pyFuncs << "    observables[" << g << "] = 0";
        } else {
            pyFuncs << "    observables[" << g << "] = ";
            bool first = true;
            for (const auto& [specIdx, weight] : groups[g].entries) {
                if (!first) pyFuncs << " + ";
                if (weight > 1) {
                    pyFuncs << weight << "*";
                }
                pyFuncs << "species[" << specIdx << "]";
                first = false;
            }
        }
        pyFuncs << "  # " << sanitizePyComment(groups[g].name) << "\n";
    }
    pyFuncs << "    return observables\n\n";

    // ===== calc_ratelaws =====
    pyFuncs << "def calc_ratelaws(species, expressions, observables, t=0.0):\n";
    pyFuncs << "    \"\"\"Calculate rate laws.\"\"\"\n";
    pyFuncs << "    ratelaws = np.zeros(" << nRxns << ")\n";
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = network.reactions.all()[r];
        pyFuncs << "    ratelaws[" << r << "] = ";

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
                renderExprToPython(expandedUnit, paramIndex, obsIndex, helpers));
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
                pyFuncs << std::setprecision(17) << (statFactor * expanded.numberValue());
            } else {
                const std::string rateRef = renderExprToPython(expanded, paramIndex, obsIndex, helpers);
                const bool willMultiply =
                    (std::abs(statFactor - 1.0) > 1e-12) ||
                    !dynUnitRef.empty() ||
                    (!absoluteFlux && !consumedReactants && !rxn.getReactants().empty());
                const std::string safeRef = willMultiply ? wrapIfNeeded(rateRef) : rateRef;
                if (std::abs(statFactor - 1.0) > 1e-12) {
                    pyFuncs << std::setprecision(17) << statFactor << "*" << safeRef;
                } else {
                    pyFuncs << safeRef;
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
                pyFuncs << std::setprecision(17) << combined;
            } else {
                const auto paramIt = paramIndex.find(cleanRate);
                if (paramIt == paramIndex.end()) {
                    throw std::runtime_error(
                        "Python export: unresolved reaction rate expression '" + cleanRate + "'");
                }
                const std::string rateRef = "expressions[" + std::to_string(paramIt->second) + "]";
                const bool willMultiply =
                    (std::abs(statFactor - 1.0) > 1e-12) ||
                    !dynUnitRef.empty() ||
                    (!absoluteFlux && !consumedReactants && !rxn.getReactants().empty());
                const std::string safeRef = willMultiply ? wrapIfNeeded(rateRef) : rateRef;
                if (std::abs(statFactor - 1.0) > 1e-12) {
                    pyFuncs << std::setprecision(17) << statFactor << "*" << safeRef;
                } else {
                    pyFuncs << safeRef;
                }
            }
        }

        if (!dynUnitRef.empty()) {
            pyFuncs << "*" << dynUnitRef;
        }

        // Multiply by reactant concentrations (unless absoluteFlux or special rate law already includes them)
        if (!absoluteFlux && !consumedReactants) {
            for (const auto idx : rxn.getReactants()) {
                pyFuncs << "*species[" << idx << "]";
            }
        }

        pyFuncs << "\n";
    }
    pyFuncs << "    return ratelaws\n\n";

    // Render reaction delay expressions before emitting helper definitions so
    // any helper functions referenced in delay= expressions are included.
    std::vector<std::string> lagExprs;
    std::vector<int> rxnLagIdx(nRxns, -1);
    if (hasDelayedRxns) {
        std::map<std::string, int> lagExprMap;
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (rxnHasDelaySlot[r]) {
                const auto& rxn = network.reactions.all()[r];
                std::string exprPy;
                if (rxn.getDelayExpression()) {
                    const auto expandedDelay = ast::partialEvaluate(*rxn.getDelayExpression(), model.getFunctions());
                    exprPy = renderExprToPython(expandedDelay, paramIndex, {}, helpers);
                } else {
                    std::ostringstream ds;
                    ds << std::setprecision(17) << rxnDelays[r];
                    exprPy = ds.str();
                }
                auto it = lagExprMap.find(exprPy);
                if (it == lagExprMap.end()) {
                    const int idx = static_cast<int>(lagExprs.size());
                    lagExprMap.emplace(exprPy, idx);
                    lagExprs.push_back(exprPy);
                    rxnLagIdx[r] = idx;
                } else {
                    rxnLagIdx[r] = it->second;
                }
            }
        }
    }

    const bool hasAffineStepKnots = !helpers.tfunAffineStepSpecs.empty();
    const bool hasStateStepRoots = !helpers.tfunStateStepRoots.empty();

    bool emittedSolveIvpImport = hasDelayedRxns || !opts.stiff;
    if (helpers.needHill) {
        if (!emittedSolveIvpImport && !helpers.hillSubstrateSpecies.empty()) {
            py << "from scipy.integrate import solve_ivp\n\n";
            emittedSolveIvpImport = true;
        }
        py << "_HILL_SUBSTRATE_SPECIES = (";
        for (std::size_t i = 0; i < helpers.hillSubstrateSpecies.size(); ++i) {
            py << helpers.hillSubstrateSpecies[i] << ",";
        }
        py << ")\n"
           << "_hill_mode_active = False\n"
           << "_hill_exhausted = set()\n\n"
           << "def _bng_hill(vmax, kh, n, s, sp_idx=-1):\n"
           << "    if math.isnan(vmax) or math.isnan(kh) or math.isnan(n) or math.isnan(s):\n"
           << "        return float('nan')\n"
           << "    if sp_idx >= 0 and _hill_mode_active:\n"
           << "        if sp_idx in _hill_exhausted:\n"
           << "            return 0.0\n"
           << "        if s <= 0.0:\n"
           << "            if n < 0.0:\n"
           << "                return vmax\n"
           << "            if n == 0.0:\n"
           << "                return 0.5 * vmax\n"
           << "            return 0.0\n"
           << "    elif s <= 0.0:\n"
           << "        return 0.0\n"
           << "    if kh > 0.0:\n"
           << "        if n == 0.0:\n"
           << "            return 0.5 * vmax\n"
           << "        u = n * (math.log(s) - math.log(kh))\n"
           << "        if u >= 0.0:\n"
           << "            return vmax / (1.0 + math.exp(-u))\n"
           << "        e = math.exp(u)\n"
           << "        return vmax * (e / (1.0 + e))\n"
           << "    if kh == 0.0:\n"
           << "        if n > 0.0:\n"
           << "            return vmax\n"
           << "        if n == 0.0:\n"
           << "            return 0.5 * vmax\n"
           << "        return 0.0\n"
           << "    if not math.isfinite(n) or n != math.floor(n):\n"
           << "        return float('nan')\n"
           << "    try:\n"
           << "        sn = math.pow(s, n)\n"
           << "        khn = math.pow(kh, n)\n"
           << "    except OverflowError:\n"
           << "        if abs(s) > abs(kh):\n"
           << "            return vmax if n > 0.0 else 0.0\n"
           << "        if abs(s) < abs(kh):\n"
           << "            return 0.0 if n > 0.0 else vmax\n"
           << "        return float('nan')\n"
           << "    den = khn + sn\n"
           << "    return (vmax * sn / den) if den != 0.0 else 0.0\n\n";
    }

    if (helpers.needTruthy) {
        py << "def _bng_truthy(v):\n"
           << "    return (v != 0.0) and (not math.isnan(v))\n\n";
    }
    if (helpers.needSat) {
        py << "def _bng_sat(vmax, km, s):\n"
           << "    if math.isnan(vmax) or math.isnan(km) or math.isnan(s):\n"
           << "        return float('nan')\n"
           << "    if km >= 0.0 and s <= 0.0:\n"
           << "        return 0.0\n"
           << "    abs_k = abs(km)\n"
           << "    abs_s = abs(s)\n"
           << "    scale = abs_k if abs_k >= abs_s else abs_s\n"
           << "    if scale == 0.0:\n"
           << "        return 0.0\n"
           << "    if abs_s >= abs_k:\n"
           << "        s_hat = math.copysign(1.0, s)\n"
           << "        denom = (km / scale) + s_hat\n"
           << "        return (vmax * (s_hat / denom)) if denom != 0.0 else 0.0\n"
           << "    k_hat = math.copysign(1.0, km)\n"
           << "    s_hat = s / scale\n"
           << "    denom = k_hat + s_hat\n"
           << "    if denom == 0.0:\n"
           << "        return 0.0\n"
           << "    if scale <= 1.0:\n"
           << "        if abs(vmax) > 1.0:\n"
           << "            return ((vmax * s) / scale) / denom\n"
           << "        return (vmax * s_hat) / denom\n"
           << "    if abs(vmax) >= abs_s:\n"
           << "        return ((vmax / scale) * s) / denom\n"
           << "    return (vmax * s_hat) / denom\n\n";
    }
    if (helpers.needMm4) {
        py << "def _bng_mm4(kcat, km, st, et):\n"
           << "    if math.isnan(kcat) or math.isnan(km) or math.isnan(st) or math.isnan(et):\n"
           << "        return float('nan')\n"
           << "    if st <= 0.0 or et <= 0.0:\n"
           << "        return 0.0\n"
           << "    if km == 0.0:\n"
           << "        return kcat * min(st, et)\n"
           << "    if math.isinf(km) and km > 0.0:\n"
           << "        return 0.0 if (math.isfinite(kcat) and math.isfinite(st) and math.isfinite(et)) else float('nan')\n"
           << "    if km > 0.0 and (math.isinf(st) or math.isinf(et)):\n"
           << "        return kcat * min(st, et)\n"
           << "    if km < 0.0:\n"
           << "        b = st - km - et\n"
           << "        disc = b * b + 4.0 * st * km\n"
           << "        if disc < 0.0:\n"
           << "            return 0.0\n"
           << "        q = math.sqrt(disc)\n"
           << "        s = (0.5 * (b + q)) if b >= 0.0 else ((2.0 * st * km / (q - b)) if (q - b) != 0.0 else 0.0)\n"
           << "        return (kcat * et * s / (km + s)) if (km + s) != 0.0 else 0.0\n"
           << "    m = max(km, st, et)\n"
           << "    if m == 0.0:\n"
           << "        return 0.0\n"
           << "    k_hat, s_hat, e_hat = km / m, st / m, et / m\n"
           << "    b_hat = s_hat - k_hat - e_hat\n"
           << "    disc = b_hat * b_hat + 4.0 * s_hat * k_hat\n"
           << "    q_hat = math.sqrt(disc) if disc > 0.0 else 0.0\n"
           << "    sigma = s_hat + e_hat + k_hat + q_hat\n"
           << "    if sigma == 0.0:\n"
           << "        return 0.0\n"
           << "    lo, hi = (st, et) if st <= et else (et, st)\n"
           << "    if hi == m:\n"
           << "        return (2.0 / sigma) * (kcat * lo)\n"
           << "    t = sorted(\n"
           << "        [kcat, lo, hi / km] if (km <= 1.0 or abs(kcat) < hi) else [kcat / km, lo, hi],\n"
           << "        key=abs,\n"
           << "    )\n"
           << "    return (2.0 / sigma) * ((t[0] * t[2]) * t[1])\n\n";
    }
    if (helpers.needRint) {
        py << "def _bng_rint(x):\n"
           << "    if not math.isfinite(x):\n"
           << "        return x\n"
           << "    fl = float(math.floor(x))\n"
           << "    return (fl + 1.0) if (x - fl) >= 0.5 else fl\n\n";
    }
    if (helpers.needMinMax) {
        py << "def _bng_min(*args):\n"
           << "    if any(math.isnan(v) for v in args):\n"
           << "        return float('nan')\n"
           << "    return min(args)\n\n"
           << "def _bng_max(*args):\n"
           << "    if any(math.isnan(v) for v in args):\n"
           << "        return float('nan')\n"
           << "    return max(args)\n\n";
    }
    if (helpers.needQuotient) {
        py << "def _bng_quotient(a, b):\n"
           << "    if not math.isfinite(a) or math.isnan(b) or b == 0.0:\n"
           << "        return float('nan')\n"
           << "    if math.isinf(b) or a == 0.0:\n"
           << "        return 0.0\n"
           << "    dividend = abs(a)\n"
           << "    divisor = abs(b)\n"
           << "    raw = dividend / divisor\n"
           << "    q = float(math.trunc(raw)) if math.isfinite(raw) else raw\n"
           << "    if math.isfinite(q) and q != 0.0:\n"
           << "        if q <= float(1 << 53):\n"
           << "            odd = math.fmod(dividend, 2.0 * divisor) >= divisor\n"
           << "            if odd != (math.fmod(q, 2.0) != 0.0):\n"
           << "                q -= 1.0\n"
           << "        else:\n"
           << "            _, exp_q = math.frexp(q)\n"
           << "            shift = exp_q - 53\n"
           << "            step = math.ldexp(1.0, shift)\n"
           << "            if math.fmod(q / step, 2.0) != 0.0:\n"
           << "                stride = math.ldexp(divisor, shift)\n"
           << "                offset = math.fmod(dividend, 2.0 * stride) - 0.5 * stride\n"
           << "                if 0.0 <= offset < divisor:\n"
           << "                    q -= step\n"
           << "    same_sign = (math.copysign(1.0, a) == math.copysign(1.0, b))\n"
           << "    return q if (q == 0.0 or same_sign) else -q\n\n";
    }
    if (helpers.needRem) {
        py << "def _bng_rem(a, b):\n"
           << "    if not math.isfinite(a) or not math.isfinite(b) or b == 0.0:\n"
           << "        return float('nan')\n"
           << "    return math.fmod(a, b)\n\n";
    }
    if (helpers.needArrhenius) {
        py << "def _bng_arrhenius(phi, ea):\n"
           << "    if math.isnan(phi):\n"
           << "        return float('nan')\n"
           << "    return math.exp(-ea)\n\n";
    }
    if (helpers.needMratio) {
        py << "def _bng_mratio(a, b, z):\n"
           << "    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(z)):\n"
           << "        return float('nan')\n"
           << "    eps, tiny = 1e-16, 1e-32\n"
           << "    f_save = c_save = f = tiny\n"
           << "    d_save = 0.0\n"
           << "    err = 1.0 + eps\n"
           << "    i_odd = i_even = 0\n"
           << "    for j in range(1, 1000001):\n"
           << "        if err <= eps:\n"
           << "            break\n"
           << "        p = 1.0\n"
           << "        if j > 1:\n"
           << "            den = (b + (j - 2)) * (b + (j - 1))\n"
           << "            if den == 0.0:\n"
           << "                return float('nan')\n"
           << "            if (j % 2) != 0:\n"
           << "                i_odd += 1\n"
           << "                num = z * (a + i_odd)\n"
           << "            else:\n"
           << "                i_even += 1\n"
           << "                num = z * (a - (b + (i_even - 1)))\n"
           << "            p = num / den\n"
           << "        d = 1.0 + p * d_save\n"
           << "        if abs(d) < tiny: d = tiny\n"
           << "        c = 1.0 + p / c_save\n"
           << "        if abs(c) < tiny: c = tiny\n"
           << "        d = 1.0 / d\n"
           << "        delta = c * d\n"
           << "        f = delta * f_save\n"
           << "        if not math.isfinite(f):\n"
           << "            return float('nan')\n"
           << "        err = abs(delta - 1.0)\n"
           << "        f_save, c_save, d_save = f, c, d\n"
           << "    return f\n\n";
    }
    if (helpers.needTfun) {
        py << "def _bng_tfun(xs, ys, x, is_step):\n"
           << "    n = len(xs)\n"
           << "    if n == 0:\n"
           << "        return 0.0\n"
           << "    if math.isnan(x):\n"
           << "        return float('nan')\n"
           << "    if n == 1 or x < xs[0]:\n"
           << "        return ys[0]\n"
           << "    if x >= xs[-1]:\n"
           << "        return ys[-1]\n"
           << "    lo, hi = 0, n\n"
           << "    while lo < hi:\n"
           << "        mid = (lo + hi) // 2\n"
           << "        if xs[mid] <= x:\n"
           << "            lo = mid + 1\n"
           << "        else:\n"
           << "            hi = mid\n"
           << "    if lo <= 0:\n"
           << "        return ys[0]\n"
           << "    if lo >= n:\n"
           << "        return ys[-1]\n"
           << "    i = lo - 1\n"
           << "    if is_step or xs[lo] == xs[i] or x == xs[i] or ys[i] == ys[lo]:\n"
           << "        return ys[i]\n"
           << "    dx = xs[lo] - xs[i]\n"
           << "    if math.isfinite(dx):\n"
           << "        alpha = (x - xs[i]) / dx\n"
           << "    else:\n"
           << "        half_lo = 0.5 * xs[i]\n"
           << "        half_hi = 0.5 * xs[lo]\n"
           << "        alpha = (0.5 * x - half_lo) / (half_hi - half_lo)\n"
           << "    return (1.0 - alpha) * ys[i] + alpha * ys[lo]\n\n";
    }
    if (hasAffineStepKnots || hasStateStepRoots) {
        if (!emittedSolveIvpImport) {
            py << "from scipy.integrate import solve_ivp\n\n";
            emittedSolveIvpImport = true;
        }
    }
    if (hasAffineStepKnots) {
        py << "def _calc_tfun_step_knots(expressions, t_start, t_end):\n";
        py << "    raw = []\n";
        for (const auto& spec : helpers.tfunAffineStepSpecs) {
            py << "    _slope = float(" << spec.slopeExpr << ")\n";
            py << "    _offset = float(" << spec.offsetExpr << ")\n";
            py << "    if math.isfinite(_slope) and _slope != 0.0 and math.isfinite(_offset):\n";
            py << std::setprecision(17) << "        for _xk in (";
            for (std::size_t k = 0; k < spec.jumpKnots.size(); ++k) {
                py << spec.jumpKnots[k] << ",";
            }
            py << "):\n";
            py << "            _tk = (_xk - _offset) / _slope\n";
            py << "            if math.isfinite(_tk) and t_start < _tk < t_end:\n";
            py << "                raw.append(_tk)\n";
        }
        py << "    raw.sort()\n";
        py << "    uniq = []\n";
        py << "    tol = 1e-12 * max(1.0, abs(t_start), abs(t_end))\n";
        py << "    for _tk in raw:\n";
        py << "        if not uniq or _tk - uniq[-1] > tol:\n";
        py << "            uniq.append(_tk)\n";
        py << "    return uniq\n\n";
    }
    py << pyFuncs.str();
    if (hasStateStepRoots) {
        py << std::setprecision(17) << "_STEP_TFUN_ROOT_KNOTS = (";
        for (const auto& root : helpers.tfunStateStepRoots) {
            py << root.knotValue << ",";
        }
        py << ")\n\n";
        py << "def _calc_step_tfun_roots(t, species, parameters):\n";
        py << "    expressions = calc_expressions(parameters, t)\n";
        py << "    observables = calc_observables(species, expressions)\n";
        py << "    return (\n";
        for (const auto& root : helpers.tfunStateStepRoots) {
            py << std::setprecision(17) << "        float((" << root.counterExpr << ") - (" << root.knotValue << ")),\n";
        }
        py << "    )\n\n";
    }

    // ===== dydt / DDE RHS and simulation =====
    if (hasDelayedRxns) {
        // Split stoichiometry into immediate (current state) and delayed (lag k) terms.
        // Ordinary (delay==0): both reactants (-) and products (+) are immediate.
        // Consuming delayed: reactants (-) are immediate; products (+) are delayed at lag k.
        // NonConsuming delayed: both reactants (-) and products (+) are delayed at lag k.
        const auto ddeStoich = network.computeDelayedStoichiometry(rxnLagIdx, lagExprs.size());

        py << "def calc_lags(expressions):\n";
        py << "    \"\"\"Calculate constant reaction delay lags from parameters.\"\"\"\n";
        py << "    return np.array([\n";
        for (std::size_t k = 0; k < lagExprs.size(); ++k) {
            py << "        float(" << lagExprs[k] << "),\n";
        }
        py << "    ], dtype=float)\n\n";

        py << "def dydt_dde(t, species, history_fn, parameters, lags, active_lags):\n";
        py << "    \"\"\"DDE right-hand side: species derivatives with constant reaction delays.\"\"\"\n";
        py << "    expressions = calc_expressions(parameters, t)\n";
        py << "    observables = calc_observables(species, expressions)\n";
        py << "    ratelaws = calc_ratelaws(species, expressions, observables, t)\n";
        py << "    delayed_ratelaws = []\n";
        py << "    for lag, is_active in zip(lags, active_lags):\n";
        py << "        if is_active:\n";
        py << "            if lag <= 0.0:\n";
        py << "                delayed_ratelaws.append(ratelaws)\n";
        py << "            else:\n";
        py << "                t_del = t - lag\n";
        py << "                expr_del = calc_expressions(parameters, t_del)\n";
        py << "                y_del = history_fn(t_del)\n";
        py << "                obs_del = calc_observables(y_del, expr_del)\n";
        py << "                delayed_ratelaws.append(calc_ratelaws(y_del, expr_del, obs_del, t_del))\n";
        py << "        else:\n";
        py << "            delayed_ratelaws.append(np.zeros(N_REACTIONS))\n";
        py << "\n";
        py << "    Dspecies = np.zeros(" << nSpecies << ")\n";
        for (std::size_t i = 0; i < nSpecies; ++i) {
            py << "    Dspecies[" << i << "] = ";
            if (fixedSpecies[i]) {
                py << "0  # fixed species\n";
                continue;
            }
            bool first = true;
            auto emitTerm = [&](const std::string& arrExpr, int coeff) {
                if (coeff == 0) return;
                if (first) {
                    if (coeff == 1) py << arrExpr;
                    else if (coeff == -1) py << "-" << arrExpr;
                    else py << coeff << "*" << arrExpr;
                } else {
                    if (coeff == 1) py << " + " << arrExpr;
                    else if (coeff == -1) py << " - " << arrExpr;
                    else if (coeff > 0) py << " + " << coeff << "*" << arrExpr;
                    else py << " - " << (-coeff) << "*" << arrExpr;
                }
                first = false;
            };
            for (const auto& [rxnIdx, coeff] : ddeStoich.immediate[i]) {
                emitTerm("ratelaws[" + std::to_string(rxnIdx) + "]", coeff);
            }
            for (std::size_t k = 0; k < lagExprs.size(); ++k) {
                for (const auto& [rxnIdx, coeff] : ddeStoich.delayed[i][k]) {
                    emitTerm("delayed_ratelaws[" + std::to_string(k) + "][" + std::to_string(rxnIdx) + "]", coeff);
                }
            }
            if (first) py << "0";
            py << "\n";
        }
        py << "\n";
        py << "    return Dspecies\n\n";

        py << "def _dde_breakpoints(t0, t_end, lags" << (hasAffineStepKnots ? ", step_knots=()" : "") << "):\n";
        py << "    \"\"\"Collect exact method-of-steps discontinuity breakpoints and sub-intervals <= min(lags).\"\"\"\n";
        py << "    pos_lags = sorted(set(float(d) for d in lags if d > 0.0))\n";
        py << "    if not pos_lags:\n";
        py << "        return [t0, t_end]\n";
        py << "    min_lag = pos_lags[0]\n";
        py << "    pts = {t0, t_end}\n";
        py << "    frontier = [t0]\n";
        if (hasAffineStepKnots) {
            py << "    for _k in step_knots:\n";
            py << "        if t0 + 1e-12 < _k < t_end - 1e-12:\n";
            py << "            if all(abs(_k - existing) > 1e-12 for existing in pts):\n";
            py << "                pts.add(_k)\n";
            py << "                frontier.append(_k)\n";
        }
        py << "    while frontier and len(pts) < 4096:\n";
        py << "        cur = frontier.pop(0)\n";
        py << "        for lag in pos_lags:\n";
        py << "            nxt = cur + lag\n";
        py << "            if nxt < t_end - 1e-12:\n";
        py << "                if all(abs(nxt - existing) > 1e-12 for existing in pts):\n";
        py << "                    pts.add(nxt)\n";
        py << "                    frontier.append(nxt)\n";
        py << "    ordered = sorted(pts)\n";
        py << "    refined = [ordered[0]]\n";
        py << "    for nxt in ordered[1:]:\n";
        py << "        cur = refined[-1]\n";
        py << "        while nxt - cur > min_lag + 1e-12:\n";
        py << "            cur = min(cur + min_lag, nxt)\n";
        py << "            refined.append(cur)\n";
        py << "        if nxt > refined[-1] + 1e-15:\n";
        py << "            refined.append(nxt)\n";
        py << "    return refined\n\n";

        py << "def simulate(timepoints=None, species_init=None, parameters=None):\n";
        py << "    \"\"\"Run method-of-steps DDE simulation and return (timepoints, species_out, observables_out).\"\"\"\n";
        py << "    if timepoints is None:\n";
        py << "        timepoints = np.linspace(" << opts.tStart << ", " << opts.tEnd << ", " << (opts.nSteps + 1) << ")\n";
        py << "    timepoints = np.asarray(timepoints, dtype=float)\n";
        py << "    if parameters is None:\n";
        py << "        parameters = default_parameters.copy()\n";
        py << "    else:\n";
        py << "        parameters = np.asarray(parameters, dtype=float).copy()\n";
        py << "    expressions = calc_expressions(parameters, float(timepoints[0]))\n";
        py << "    if species_init is None:\n";
        py << "        species_init = calc_species_init(expressions)\n";
        py << "    else:\n";
        py << "        species_init = np.asarray(species_init, dtype=float).copy()\n\n";
        py << "    lags = calc_lags(expressions)\n";
        py << "    if not np.all(np.isfinite(lags)) or np.any(lags < 0.0):\n";
        py << "        raise ValueError('Delayed reaction times must be finite and nonnegative')\n\n";
        py << "    t0 = float(timepoints[0])\n";
        py << "    t_end = float(timepoints[-1])\n";
        py << "    segments = []  # (t_a, t_b, OdeSolution)\n";
        py << "    y_curr = species_init.copy()\n\n";
        py << "    def history_fn(t_query):\n";
        py << "        if t_query <= t0 or not segments:\n";
        py << "            return species_init\n";
        py << "        for seg_a, seg_b, seg_sol in segments:\n";
        py << "            if t_query <= seg_b + 1e-12:\n";
        py << "                return seg_sol(min(max(t_query, seg_a), seg_b))\n";
        py << "        return segments[-1][2](segments[-1][1])\n\n";
        py << "    if t_end > t0:\n";
        if (hasAffineStepKnots) {
            py << "        step_knots = _calc_tfun_step_knots(expressions, t0, t_end)\n";
            py << "        knots = _dde_breakpoints(t0, t_end, lags, step_knots)\n";
        } else {
            py << "        knots = _dde_breakpoints(t0, t_end, lags)\n";
        }
        py << "        for seg_a, seg_b in zip(knots[:-1], knots[1:]):\n";
        py << "            seg_mid = 0.5 * (seg_a + seg_b)\n";
        py << "            active_lags = [seg_mid >= t0 + float(lag) for lag in lags]\n";
        py << "            sol = solve_ivp(\n";
        if (hasAffineStepKnots) {
            py << "                lambda t, y, _al=active_lags, _sa=seg_a, _sb=seg_b: dydt_dde(math.nextafter(_sa, _sb) if t <= _sa else (math.nextafter(_sb, _sa) if t >= _sb else t), y, history_fn, parameters, lags, _al),\n";
        } else {
            py << "                lambda t, y, _al=active_lags: dydt_dde(t, y, history_fn, parameters, lags, _al),\n";
        }
        py << "                (seg_a, seg_b),\n";
        py << "                y_curr,\n";
        py << "                method='RK45',\n";
        py << "                dense_output=True,\n";
        py << "                atol=" << std::scientific << opts.atol << ",\n";
        py << "                rtol=" << opts.rtol << ",\n";
        if (opts.maxStep > 0.0) {
            py << "                max_step=" << opts.maxStep << ",\n";
        }
        py << std::defaultfloat;
        py << "            )\n";
        py << "            if not sol.success:\n";
        py << "                raise RuntimeError(f'DDE integration failed on [{seg_a}, {seg_b}]: {sol.message}')\n";
        py << "            segments.append((seg_a, seg_b, sol.sol))\n";
        py << "            y_curr = sol.y[:, -1].copy()\n\n";
        py << "    species_out = np.zeros((len(timepoints), N_SPECIES))\n";
        py << "    for i, tp in enumerate(timepoints):\n";
        py << "        species_out[i, :] = history_fn(float(tp))\n\n";
        py << "    observables_out = np.zeros((len(timepoints), N_OBSERVABLES))\n";
        py << "    for i in range(len(timepoints)):\n";
        py << "        observables_out[i, :] = calc_observables(species_out[i, :], expressions)\n\n";
        py << "    return timepoints, species_out, observables_out\n\n";
    } else {
        // ===== dydt =====
        py << "def dydt(species, t, parameters):\n";
        py << "    \"\"\"ODE right-hand side: species derivatives.\"\"\"\n";
        py << "    expressions = calc_expressions(parameters, t)\n";
        py << "    observables = calc_observables(species, expressions)\n";
        py << "    ratelaws = calc_ratelaws(species, expressions, observables, t)\n";
        py << "\n";
        py << "    Dspecies = np.zeros(" << nSpecies << ")\n";

        for (std::size_t i = 0; i < nSpecies; ++i) {
            py << "    Dspecies[" << i << "] = ";
            if (fixedSpecies[i]) {
                py << "0  # fixed species\n";
                continue;
            }

            bool found = false;
            for (const auto& entry : stoich) {
                if (entry.speciesIndex == i) {
                    found = true;
                    bool first = true;
                    for (const auto& [rxnIdx, coeff] : entry.rxnCoeffs) {
                        if (first) {
                            if (coeff == 1) {
                                py << "ratelaws[" << rxnIdx << "]";
                            } else if (coeff == -1) {
                                py << "-ratelaws[" << rxnIdx << "]";
                            } else {
                                py << coeff << "*ratelaws[" << rxnIdx << "]";
                            }
                        } else {
                            if (coeff == 1) {
                                py << " + ratelaws[" << rxnIdx << "]";
                            } else if (coeff == -1) {
                                py << " - ratelaws[" << rxnIdx << "]";
                            } else if (coeff > 0) {
                                py << " + " << coeff << "*ratelaws[" << rxnIdx << "]";
                            } else {
                                py << " - " << (-coeff) << "*ratelaws[" << rxnIdx << "]";
                            }
                        }
                        first = false;
                    }
                    break;
                }
            }
            if (!found) {
                py << "0";
            }
            py << "\n";
        }

        py << "\n";
        py << "    return Dspecies\n\n";

        // ===== Main simulation =====
        py << "def simulate(timepoints=None, species_init=None, parameters=None):\n";
        py << "    \"\"\"Run ODE simulation and return (timepoints, species_out, observables_out).\"\"\"\n";
        py << "    if timepoints is None:\n";
        py << "        timepoints = np.linspace(" << opts.tStart << ", " << opts.tEnd << ", " << (opts.nSteps + 1) << ")\n";
        py << "    timepoints = np.asarray(timepoints, dtype=float)\n";
        py << "    if parameters is None:\n";
        py << "        parameters = default_parameters.copy()\n";
        py << "    else:\n";
        py << "        parameters = np.asarray(parameters, dtype=float).copy()\n";
        py << "    if species_init is None:\n";
        py << "        species_init = calc_species_init(calc_expressions(parameters, float(timepoints[0])))\n";
        py << "    else:\n";
        py << "        species_init = np.asarray(species_init, dtype=float).copy()\n";
        py << "\n";
        py << "    # Integrate ODEs\n";
        const bool hasHillEvents = !helpers.hillSubstrateSpecies.empty();
        if (hasHillEvents || hasStateStepRoots) {
            const std::string ivpMethod = opts.stiff ? "BDF" : "RK45";
            if (hasHillEvents) {
                py << "    global _hill_mode_active, _hill_exhausted\n";
            }
            py << "    species_out = np.zeros((len(timepoints), N_SPECIES))\n";
            py << "    if len(timepoints) > 0:\n";
            py << "        species_out[0, :] = species_init\n";
            py << "    t_curr = float(timepoints[0]) if len(timepoints) > 0 else 0.0\n";
            py << "    t_final = float(timepoints[-1]) if len(timepoints) > 0 else t_curr\n";
            py << "    y_curr = species_init.copy()\n";
            if (hasHillEvents) {
                py << "    _hill_exhausted = {sp for sp in _HILL_SUBSTRATE_SPECIES if y_curr[sp] <= 0.0}\n";
                py << "    _hill_react_tol = max(1e-12, 10.0 * " << std::scientific << opts.atol << std::defaultfloat << ")\n";
                py << "    _hill_mode_active = True\n";
                py << "    def _refresh_hill_exhausted(t_val, y_val):\n";
                py << "        changed = True\n";
                py << "        while changed:\n";
                py << "            changed = False\n";
                py << "            for sp in list(_hill_exhausted):\n";
                py << "                if y_val[sp] > 0.0:\n";
                py << "                    _hill_exhausted.discard(sp)\n";
                py << "                    changed = True\n";
                py << "                    continue\n";
                py << "                _hill_exhausted.discard(sp)\n";
                py << "                if dydt(y_val, t_val, parameters)[sp] > 0.0:\n";
                py << "                    changed = True\n";
                py << "                else:\n";
                py << "                    _hill_exhausted.add(sp)\n";
            }
            py << "    try:\n";
            if (hasAffineStepKnots) {
                py << "        _init_exprs = calc_expressions(parameters, t_curr)\n";
                py << "        seg_knots = [t_curr] + _calc_tfun_step_knots(_init_exprs, t_curr, t_final) + ([t_final] if t_final > t_curr else [])\n";
            } else {
                py << "        seg_knots = [t_curr, t_final] if t_final > t_curr else [t_curr]\n";
            }
            py << "        idx = 1\n";
            py << "        n_times = len(timepoints)\n";
            py << "        for seg_a, seg_b in zip(seg_knots[:-1], seg_knots[1:]):\n";
            py << "            seg_eval = []\n";
            py << "            seg_indices = []\n";
            py << "            while idx < n_times and float(timepoints[idx]) <= seg_b:\n";
            py << "                seg_eval.append(float(timepoints[idx]))\n";
            py << "                seg_indices.append(idx)\n";
            py << "                idx += 1\n";
            py << "            seg_pos = 0\n";
            py << "            t_curr = seg_a\n";
            py << "            while t_curr < seg_b:\n";
            if (hasHillEvents) {
                py << "                _t_check = math.nextafter(seg_a, seg_b) if (t_curr <= seg_a and seg_b > seg_a) else t_curr\n";
                py << "                _refresh_hill_exhausted(_t_check, y_curr)\n";
            }
            py << "                active_events = []\n";
            py << "                active_tag = []\n";
            if (hasHillEvents) {
                py << "                for sp in _HILL_SUBSTRATE_SPECIES:\n";
                py << "                    if sp not in _hill_exhausted:\n";
                py << "                        def _ev(t, y, _sp=sp):\n";
                py << "                            return y[_sp]\n";
                py << "                        _ev.terminal = True\n";
                py << "                        _ev.direction = -1\n";
                py << "                        active_events.append(_ev)\n";
                py << "                        active_tag.append(('hill', sp, -1))\n";
                py << "                    else:\n";
                py << "                        def _ev_pos(t, y, _sp=sp, _tol=_hill_react_tol):\n";
                py << "                            return y[_sp] - _tol\n";
                py << "                        _ev_pos.terminal = True\n";
                py << "                        _ev_pos.direction = 1\n";
                py << "                        active_events.append(_ev_pos)\n";
                py << "                        active_tag.append(('hill', sp, 1))\n";
            }
            if (hasStateStepRoots) {
                py << "                for _ri in range(len(_STEP_TFUN_ROOT_KNOTS)):\n";
                py << "                    def _ev_tfun(t, y, _idx=_ri):\n";
                py << "                        return _calc_step_tfun_roots(t, y, parameters)[_idx]\n";
                py << "                    _ev_tfun.terminal = True\n";
                py << "                    _ev_tfun.direction = 0\n";
                py << "                    active_events.append(_ev_tfun)\n";
                py << "                    active_tag.append(('tfun', _ri, 0))\n";
            }
            py << "                rem_eval = seg_eval[seg_pos:]\n";
            py << "                rem_indices = seg_indices[seg_pos:]\n";
            py << "                t_eval_arg = rem_eval + ([seg_b] if (not rem_eval or rem_eval[-1] < seg_b) else [])\n";
            py << "                sol = solve_ivp(\n";
            if (hasAffineStepKnots) {
                py << "                    lambda t, y, _sa=seg_a, _sb=seg_b: dydt(y, math.nextafter(_sa, _sb) if t <= _sa else (math.nextafter(_sb, _sa) if t >= _sb else t), parameters),\n";
            } else {
                py << "                    lambda t, y: dydt(y, t, parameters),\n";
            }
            py << "                    (t_curr, seg_b),\n";
            py << "                    y_curr,\n";
            py << "                    method='" << ivpMethod << "',\n";
            py << "                    t_eval=t_eval_arg,\n";
            py << "                    events=active_events if active_events else None,\n";
            py << "                    atol=" << std::scientific << opts.atol << ",\n";
            py << "                    rtol=" << opts.rtol << ",\n";
            if (opts.maxStep > 0.0) {
                py << "                    max_step=" << opts.maxStep << ",\n";
            }
            py << std::defaultfloat;
            py << "                )\n";
            py << "                if not sol.success:\n";
            py << "                    raise RuntimeError(f'ODE integration failed: {sol.message}')\n";
            py << "                sol_y = np.asarray(sol.y)\n";
            py << "                n_got = sol_y.shape[1] if sol_y.ndim == 2 else 0\n";
            py << "                n_fill = min(n_got, len(rem_indices))\n";
            py << "                for k_i in range(n_fill):\n";
            py << "                    species_out[rem_indices[k_i], :] = sol_y[:, k_i]\n";
            py << "                seg_pos += n_fill\n";
            py << "                if sol.status == 1:\n";
            py << "                    t_ev = None\n";
            py << "                    y_ev = None\n";
            py << "                    for ev_i in range(len(active_tag)):\n";
            py << "                        if len(sol.t_events[ev_i]) > 0:\n";
            py << "                            t_cand = float(sol.t_events[ev_i][0])\n";
            py << "                            if t_ev is None or t_cand < t_ev:\n";
            py << "                                t_ev = t_cand\n";
            py << "                                y_ev = sol.y_events[ev_i][0].copy()\n";
            py << "                    if t_ev is None or y_ev is None:\n";
            py << "                        raise RuntimeError('ODE integration failed: unexpected terminal event')\n";
            py << "                    ev_tol = 1e-12 * max(1.0, abs(t_ev))\n";
            py << "                    hit_tfun_indices = []\n";
            py << "                    for ev_i, (ev_kind, ev_target, ev_dir) in enumerate(active_tag):\n";
            py << "                        hit = len(sol.t_events[ev_i]) > 0 and abs(float(sol.t_events[ev_i][0]) - t_ev) <= ev_tol\n";
            if (hasHillEvents) {
                py << "                        if ev_kind == 'hill':\n";
                py << "                            if ev_dir < 0 and (hit or y_ev[ev_target] <= 0.0):\n";
                py << "                                y_ev[ev_target] = 0.0\n";
                py << "                                _hill_exhausted.add(ev_target)\n";
                py << "                            elif ev_dir > 0 and hit:\n";
                py << "                                _hill_exhausted.discard(ev_target)\n";
            }
            if (hasStateStepRoots) {
                py << "                        if ev_kind == 'tfun' and hit:\n";
                py << "                            hit_tfun_indices.append(ev_target)\n";
            }
            py << "                    t_curr = t_ev\n";
            py << "                    y_curr = y_ev\n";
            if (hasStateStepRoots) {
                py << "                    if hit_tfun_indices and t_curr < seg_b:\n";
                py << "                        _t_rem = seg_b - t_curr\n";
                py << "                        _dy = dydt(y_curr, t_curr, parameters)\n";
                py << "                        _g0 = _calc_step_tfun_roots(t_curr, y_curr, parameters)\n";
                py << "                        _h_probe = min(1e-8 * max(1.0, abs(t_curr)), 0.25 * _t_rem)\n";
                py << "                        _g1 = _calc_step_tfun_roots(t_curr + _h_probe, y_curr + _h_probe * _dy, parameters)\n";
                py << "                        _dt_nudge = 1e-12 * max(1.0, abs(t_curr))\n";
                py << "                        if _h_probe > 0.0:\n";
                py << "                            for _ri in hit_tfun_indices:\n";
                py << "                                _dg_dt = (_g1[_ri] - _g0[_ri]) / _h_probe\n";
                py << "                                if math.isfinite(_dg_dt) and abs(_dg_dt) > 1e-15:\n";
                py << "                                    _need = (abs(_g0[_ri]) + 1e-10 * max(1.0, abs(_STEP_TFUN_ROOT_KNOTS[_ri]))) / abs(_dg_dt)\n";
                py << "                                    if math.isfinite(_need) and _need > _dt_nudge:\n";
                py << "                                        _dt_nudge = _need\n";
                py << "                        _dt_nudge = min(_dt_nudge, 1e-7 * max(1.0, abs(t_curr)), _t_rem)\n";
                py << "                        y_curr = y_curr + _dt_nudge * _dy\n";
                if (hasHillEvents) {
                    py << "                        for _sp in _hill_exhausted:\n";
                    py << "                            if y_curr[_sp] < 0.0:\n";
                    py << "                                y_curr[_sp] = 0.0\n";
                }
                py << "                        t_curr = t_curr + _dt_nudge\n";
            }
            py << "                    while seg_pos < len(seg_indices) and seg_eval[seg_pos] <= t_curr:\n";
            py << "                        species_out[seg_indices[seg_pos], :] = y_curr\n";
            py << "                        seg_pos += 1\n";
            py << "                else:\n";
            py << "                    if n_got > 0:\n";
            py << "                        y_curr = sol_y[:, -1].copy()\n";
            py << "                    t_curr = seg_b\n";
            py << "                    break\n";
            py << "    finally:\n";
            if (hasHillEvents) {
                py << "        _hill_mode_active = False\n";
                py << "        _hill_exhausted = set()\n";
            } else {
                py << "        pass\n";
            }
        } else if (hasAffineStepKnots) {
            const std::string ivpMethod = opts.stiff ? "BDF" : "RK45";
            py << "    species_out = np.zeros((len(timepoints), N_SPECIES))\n";
            py << "    if len(timepoints) > 0:\n";
            py << "        species_out[0, :] = species_init\n";
            py << "    t_curr = float(timepoints[0]) if len(timepoints) > 0 else 0.0\n";
            py << "    t_final = float(timepoints[-1]) if len(timepoints) > 0 else t_curr\n";
            py << "    y_curr = species_init.copy()\n";
            py << "    _init_exprs = calc_expressions(parameters, t_curr)\n";
            py << "    seg_knots = [t_curr] + _calc_tfun_step_knots(_init_exprs, t_curr, t_final) + ([t_final] if t_final > t_curr else [])\n";
            py << "    idx = 1\n";
            py << "    n_times = len(timepoints)\n";
            py << "    for seg_a, seg_b in zip(seg_knots[:-1], seg_knots[1:]):\n";
            py << "        seg_eval = []\n";
            py << "        seg_indices = []\n";
            py << "        while idx < n_times and float(timepoints[idx]) <= seg_b:\n";
            py << "            seg_eval.append(float(timepoints[idx]))\n";
            py << "            seg_indices.append(idx)\n";
            py << "            idx += 1\n";
            py << "        t_eval_arg = seg_eval + ([seg_b] if (not seg_eval or seg_eval[-1] < seg_b) else [])\n";
            py << "        sol = solve_ivp(\n";
            py << "            lambda t, y, _sa=seg_a, _sb=seg_b: dydt(y, math.nextafter(_sa, _sb) if t <= _sa else (math.nextafter(_sb, _sa) if t >= _sb else t), parameters),\n";
            py << "            (seg_a, seg_b),\n";
            py << "            y_curr,\n";
            py << "            method='" << ivpMethod << "',\n";
            py << "            t_eval=t_eval_arg,\n";
            py << "            atol=" << std::scientific << opts.atol << ",\n";
            py << "            rtol=" << opts.rtol << ",\n";
            if (opts.maxStep > 0.0) {
                py << "            max_step=" << opts.maxStep << ",\n";
            }
            py << std::defaultfloat;
            py << "        )\n";
            py << "        if not sol.success:\n";
            py << "            raise RuntimeError(f'ODE integration failed: {sol.message}')\n";
            py << "        for k_i, out_i in enumerate(seg_indices):\n";
            py << "            species_out[out_i, :] = sol.y[:, k_i]\n";
            py << "        y_curr = sol.y[:, -1].copy()\n";
        } else if (!opts.stiff) {
            py << "    sol = solve_ivp(\n";
            py << "        lambda t, y: dydt(y, t, parameters),\n";
            py << "        (float(timepoints[0]), float(timepoints[-1])),\n";
            py << "        species_init,\n";
            py << "        method='RK45',\n";
            py << "        t_eval=timepoints,\n";
            py << "        atol=" << std::scientific << opts.atol << ",\n";
            py << "        rtol=" << opts.rtol << ",\n";
            if (opts.maxStep > 0.0) {
                py << "        max_step=" << opts.maxStep << ",\n";
            }
            py << std::defaultfloat;
            py << "    )\n";
            py << "    if not sol.success:\n";
            py << "        raise RuntimeError(f'ODE integration failed: {sol.message}')\n";
            py << "    species_out = sol.y.T\n";
        } else {
            py << "    species_out, infodict = odeint(dydt, species_init, timepoints, args=(parameters,),\n";
            py << "                        atol=" << std::scientific << opts.atol << ", rtol=" << opts.rtol;
            if (opts.maxStep > 0.0) {
                py << ", hmax=" << opts.maxStep;
            }
            if (opts.maxNumSteps > 0) {
                py << ", mxstep=" << opts.maxNumSteps;
            }
            py << ", full_output=True)\n";
            py << std::defaultfloat;
            py << "    if infodict.get('message', '') != 'Integration successful.':\n";
            py << "        raise RuntimeError(f\"ODE integration failed: {infodict.get('message', 'unknown error')}\")\n";
        }
        py << "\n";
        py << "    # Calculate observables at each timepoint\n";
        py << "    observables_out = np.zeros((len(timepoints), N_OBSERVABLES))\n";
        py << "    for i in range(len(timepoints)):\n";
        py << "        expressions = calc_expressions(parameters, float(timepoints[i]))\n";
        py << "        observables_out[i, :] = calc_observables(species_out[i, :], expressions)\n";
        py << "\n";
        py << "    return timepoints, species_out, observables_out\n\n";
    }

    // ===== Main block =====
    py << "if __name__ == '__main__':\n";
    py << "    # Parse optional command-line arguments: t_end n_steps\n";
    py << "    t_end = " << opts.tEnd << "\n";
    py << "    n_steps = " << opts.nSteps << "\n";
    py << "    if len(sys.argv) > 1:\n";
    py << "        t_end = float(sys.argv[1])\n";
    py << "    if len(sys.argv) > 2:\n";
    py << "        n_steps = int(sys.argv[2])\n";
    py << "\n";
    py << "    timepoints = np.linspace(" << opts.tStart << ", t_end, n_steps + 1)\n";
    py << "    timepoints_sim, species_out, observables_out = simulate(timepoints)\n";
    py << "\n";
    py << "    # Write .cdat file (time + species concentrations)\n";
    const std::string safeModelStem = sanitizeOutputStem(modelName);
    if (safeModelStem.empty()) {
        py << "    model_name = os.path.splitext(os.path.basename(__file__))[0]\n";
        py << "    if model_name.endswith('_pyode'):\n";
        py << "        model_name = model_name[:-len('_pyode')]\n";
    } else {
        py << "    model_name = '" << escapePyString(safeModelStem) << "'\n";
    }
    py << "    cdat_path = model_name + '.cdat'\n";
    py << "    with open(cdat_path, 'w') as f:\n";
    py << "        # Header\n";
    py << "        header = '{:<18s}'.format('#') + '  '.join('{:<18s}'.format('time') if i == 0 else '{:<18s}'.format(species_names[i-1]) for i in range(N_SPECIES + 1))\n";
    py << "        f.write(header + '\\n')\n";
    py << "        # Actually write: first column is time\n";
    py << "        for i in range(len(timepoints_sim)):\n";
    py << "            line = '{:<18.12e}'.format(timepoints_sim[i])\n";
    py << "            for j in range(N_SPECIES):\n";
    py << "                line += '  {:<18.12e}'.format(species_out[i, j])\n";
    py << "            f.write(line + '\\n')\n";
    py << "    print(f'Wrote species output to {cdat_path}')\n";
    py << "\n";
    py << "    # Write .gdat file (time + observables)\n";
    py << "    gdat_path = model_name + '.gdat'\n";
    py << "    with open(gdat_path, 'w') as f:\n";
    py << "        # Header\n";
    py << "        header = '{:<18s}'.format('#          time')\n";
    py << "        for name in observable_names:\n";
    py << "            header += '  {:<18s}'.format(name)\n";
    py << "        f.write(header + '\\n')\n";
    py << "        for i in range(len(timepoints_sim)):\n";
    py << "            line = '{:<18.12e}'.format(timepoints_sim[i])\n";
    py << "            for j in range(N_OBSERVABLES):\n";
    py << "                line += '  {:<18.12e}'.format(observables_out[i, j])\n";
    py << "            f.write(line + '\\n')\n";
    py << "    print(f'Wrote observables output to {gdat_path}')\n";

    return py.str();
}

std::string PythonExportWriter::convertRateToPython(const std::string& rate, const std::vector<std::string>& paramNames) {
    std::string result = rate;

    // Replace parameter names with expressions[i] - longer names first
    std::vector<std::pair<std::size_t, std::string>> sorted;
    for (std::size_t i = 0; i < paramNames.size(); ++i) {
        sorted.push_back({i, paramNames[i]});
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second.size() > b.second.size();
    });

    for (const auto& [idx, name] : sorted) {
        std::string paramRef = "expressions[" + std::to_string(idx) + "]";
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

    // Replace ^ with ** for Python exponentiation
    std::size_t pos = 0;
    while ((pos = result.find('^', pos)) != std::string::npos) {
        result.replace(pos, 1, "**");
        pos += 2;
    }

    // Prefix bare math function calls with math. so exported Python never throws NameError
    static const std::vector<std::pair<std::string, std::string>> kMathCalls = {
        {"ceiling", "math.ceil"},
        {"asinh", "math.asinh"},
        {"acosh", "math.acosh"},
        {"atanh", "math.atanh"},
        {"log10", "math.log10"},
        {"floor", "math.floor"},
        {"sinh", "math.sinh"},
        {"cosh", "math.cosh"},
        {"tanh", "math.tanh"},
        {"asin", "math.asin"},
        {"acos", "math.acos"},
        {"atan", "math.atan"},
        {"sqrt", "math.sqrt"},
        {"log2", "math.log2"},
        {"ceil", "math.ceil"},
        {"fabs", "math.fabs"},
        {"exp", "math.exp"},
        {"log", "math.log"},
        {"sin", "math.sin"},
        {"cos", "math.cos"},
        {"tan", "math.tan"},
        {"ln", "math.log"},
    };
    for (const auto& [fn, replacement] : kMathCalls) {
        std::size_t fpos = 0;
        while ((fpos = result.find(fn, fpos)) != std::string::npos) {
            const bool validStart = (fpos == 0 ||
                (!std::isalnum(static_cast<unsigned char>(result[fpos - 1])) &&
                 result[fpos - 1] != '_' && result[fpos - 1] != '.'));
            std::size_t after = fpos + fn.size();
            const bool validEnd = (after >= result.size() ||
                (!std::isalnum(static_cast<unsigned char>(result[after])) &&
                 result[after] != '_'));
            std::size_t parenPos = after;
            while (parenPos < result.size() &&
                   std::isspace(static_cast<unsigned char>(result[parenPos])) != 0) {
                ++parenPos;
            }
            const bool isCall = (parenPos < result.size() && result[parenPos] == '(');
            if (validStart && validEnd && isCall) {
                result.replace(fpos, fn.size(), replacement);
                fpos += replacement.size();
            } else {
                fpos += fn.size();
            }
        }
    }

    return result;
}

} // namespace bng::io
