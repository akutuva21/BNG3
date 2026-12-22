#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "MexWriter.hpp"
#include "ast/Model.hpp"
#include "engine/NetworkGenerator.hpp"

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

struct MexExportHelpers {
    bool needMratio = false;
    bool needHill = false;
    bool needSat = false;
    bool needMm4 = false;
    bool needRint = false;
    bool needSign = false;
    bool needMinMax = false;
    bool needTruthy = false;
    bool needQuotient = false;
    bool needRem = false;
    bool needArrhenius = false;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> tfunTables;
    std::filesystem::path modelSourcePath;
    std::filesystem::path tfunBaseDir;
};

std::string renderExprToC(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    MexExportHelpers& helpers) {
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
        if (name == "_pi" || name == "pi" || name == "_PI") return "M_PI";
        if (name == "_e" || name == "e") return "M_E";
        throw std::runtime_error("MEX export: unresolved identifier '" + name + "'");
    }
    case Kind::Unary: {
        const auto arg = renderExprToC(expr.args().front(), paramIndex, obsIndex, helpers);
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
        const auto lhs = renderExprToC(expr.args()[0], paramIndex, obsIndex, helpers);
        const auto rhs = renderExprToC(expr.args()[1], paramIndex, obsIndex, helpers);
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
                return "observables[" + std::to_string(it->second) + "]";
            }
            if (auto it = paramIndex.find(name); it != paramIndex.end()) {
                return "expressions[" + std::to_string(it->second) + "]";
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
            rendered.push_back(renderExprToC(a, paramIndex, obsIndex, helpers));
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
            helpers.needSign = true;
            return "bng_sign(" + rendered[0] + ")";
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
            "MEX export: unsupported function '" + name + "' with " +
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
            throw std::invalid_argument("MEX export cannot lower malformed table function");
        }
        const std::size_t tableId = helpers.tfunTables.size();
        const std::size_t tableSize = xs.size();
        helpers.tfunTables.emplace_back(std::move(xs), std::move(ys));
        const std::string counter = renderExprToC(expr.args().front(), paramIndex, obsIndex, helpers);
        return "bng_tfun(bng_tfun_x_" + std::to_string(tableId) + ", bng_tfun_y_" +
               std::to_string(tableId) + ", " + std::to_string(tableSize) + ", " +
               counter + ", " + (expr.tableMethod() == "step" ? "1" : "0") + ")";
    }
    }
    return expr.toString();
}

// Rewrite infix `a ^ b` / `a ** b` in C string fallback to `pow(a, b)`
std::string rewritePowOperatorToC(std::string text) {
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

        // Scan left operand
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
            int bracketDepth = 0;
            while (lhsStart > 0) {
                const char c = text[lhsStart - 1];
                if (c == ']') { ++bracketDepth; --lhsStart; continue; }
                if (c == '[') { --bracketDepth; --lhsStart; continue; }
                if (bracketDepth > 0 ||
                    std::isalnum(static_cast<unsigned char>(c)) != 0 ||
                    c == '_' || c == '.') {
                    --lhsStart;
                } else {
                    break;
                }
            }
        }

        // Scan right operand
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
            int bracketDepth = 0;
            while (rhsEnd < text.size()) {
                const char c = text[rhsEnd];
                if (c == '[') { ++bracketDepth; ++rhsEnd; continue; }
                if (c == ']') { --bracketDepth; ++rhsEnd; continue; }
                if (c == '(') {
                    int depth = 0;
                    do {
                        if (text[rhsEnd] == '(') ++depth;
                        else if (text[rhsEnd] == ')') --depth;
                        ++rhsEnd;
                    } while (rhsEnd < text.size() && depth > 0);
                    break;
                }
                if (bracketDepth > 0 ||
                    std::isalnum(static_cast<unsigned char>(c)) != 0 ||
                    c == '_' || c == '.') {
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

std::string MexWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network) {
    Options opts;
    return write(model, network, opts);
}

std::string MexWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network, const Options& opts) {
    engine::requireNoDelayedSemantics(model, network, "MEX export");
    requireNoEnergySemantics(model, "MEX");
    compile::requireNoNativeEvents(model, "MEX export");
    const compile::CompiledModel compiledModel(model);
    return write(model, compiledModel, network, opts);
}

std::string MexWriter::write(
    const ast::Model& model,
    const compile::CompiledModel& compiledModel,
    const engine::GeneratedNetwork& network,
    const Options& opts) {
    engine::requireNoDelayedSemantics(model, network, "MEX export");
    requireNoEnergySemantics(model, "MEX");
    compile::requireNoNativeEvents(model, "MEX export");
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

    // ===== Header comment =====
    const std::string safeModelName = sanitizeCBlockComment(modelName);
    out << "/*\n";
    out << "**   " << safeModelName << "_mex.c\n";
    out << "**\n";
    out << "**   MATLAB MEX implementation of BioNetGen model '" << safeModelName << "'.\n";
    out << "**\n";
    out << "**   Compile in MATLAB with:\n";
    out << "**     mex " << safeModelName << "_mex.c\n";
    out << "**\n";
    out << "**   Usage in MATLAB:\n";
    out << "**     [species_out, observables_out] = " << safeModelName << "_mex(timepoints, species_init, parameters)\n";
    out << "**\n";
    out << "**   Uses a built-in RK4 integrator (no external solver dependencies).\n";
    out << "*/\n\n";

    // ===== Includes =====
    out << "#include \"mex.h\"\n";
    out << "#include <math.h>\n";
    out << "#include <string.h>\n";
    out << "#include <stdlib.h>\n\n";

    // ===== Problem dimensions =====
    out << "/* Problem Dimensions */\n";
    out << "#define N_PARAMETERS   " << nParams << "\n";
    out << "#define N_EXPRESSIONS  " << nParams << "\n";
    out << "#define N_OBSERVABLES  " << groups.size() << "\n";
    out << "#define N_RATELAWS     " << nRxns << "\n";
    out << "#define N_SPECIES      " << nSpecies << "\n\n";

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
    MexExportHelpers helpers;
    helpers.modelSourcePath = model.getSourcePath();
    helpers.tfunBaseDir = opts.tfunBaseDir;
    std::ostringstream funcsOut;

    funcsOut << "/* Calculate expressions */\n";
    funcsOut << "static void calc_expressions(double *expressions, const double *parameters, double t)\n";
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
                    renderExprToC(expandedParam, paramIndex, obsIndex, helpers);
                funcsOut << "    expressions[" << i << "] = " << rendered << ";";
                if (isTimeDep) {
                    hasTimeDependentParams = true;
                    timeExprOut << "    expressions[" << i << "] = " << rendered
                                << ";   /* " << sanitizeCBlockComment(paramNames[i]) << " */\n";
                }
            } else {
                funcsOut << "    expressions[" << i << "] = parameters[" << i << "];";
            }
            funcsOut << "   /* " << sanitizeCBlockComment(paramNames[i]) << " */\n";
        }
    }
    funcsOut << "}\n\n";
    if (hasTimeDependentParams) {
        funcsOut << "/* Update time-dependent expressions */\n";
        funcsOut << "static void calc_time_expressions(double *expressions, double t)\n";
        funcsOut << "{\n";
        funcsOut << timeExprOut.str();
        funcsOut << "}\n\n";
    }

    // ===== calc_observables =====
    funcsOut << "/* Calculate observables */\n";
    funcsOut << "static void calc_observables(double *observables, const double *species, const double *expressions)\n";
    funcsOut << "{\n";
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].entries.empty()) {
            funcsOut << "    observables[" << g << "] = 0;";
        } else {
            funcsOut << "    observables[" << g << "] = ";
            bool first = true;
            for (const auto& [specIdx, weight] : groups[g].entries) {
                if (!first) funcsOut << " + ";
                if (weight > 1) {
                    funcsOut << weight << "*";
                }
                funcsOut << "species[" << specIdx << "]";
                first = false;
            }
            funcsOut << ";";
        }
        funcsOut << "   /* " << sanitizeCBlockComment(groups[g].name) << " */\n";
    }
    funcsOut << "}\n\n";

    // ===== calc_ratelaws =====
    funcsOut << "/* Calculate ratelaws */\n";
    funcsOut << "static void calc_ratelaws(double *ratelaws, const double *species, const double *expressions, const double *observables, double t)\n";
    funcsOut << "{\n";
    funcsOut << "    (void)t;\n";
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = network.reactions.all()[r];
        funcsOut << "    ratelaws[" << r << "] = ";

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
                renderExprToC(expandedUnit, paramIndex, obsIndex, helpers));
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
                const std::string rateRef = renderExprToC(expanded, paramIndex, obsIndex, helpers);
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
                        "MEX export: unresolved reaction rate expression '" + cleanRate + "'");
                }
                const std::string rateRef = "expressions[" + std::to_string(paramIt->second) + "]";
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
                funcsOut << "*species[" << idx << "]";
            }
        }

        funcsOut << ";\n";
    }
    funcsOut << "}\n\n";

    if (helpers.needTruthy) {
        out << "static int bng_truthy(double v) {\n"
            << "    return (v != 0.0 && !isnan(v)) ? 1 : 0;\n"
            << "}\n\n";
    }
    if (helpers.needSat) {
        out << "static double bng_sat(double vmax, double km, double s) {\n"
            << "    double abs_k, abs_s, scale, s_hat, k_hat, denom;\n"
            << "    if (isnan(vmax) || isnan(km) || isnan(s)) return NAN;\n"
            << "    if (km >= 0.0 && s <= 0.0) return 0.0;\n"
            << "    abs_k = fabs(km); abs_s = fabs(s);\n"
            << "    scale = (abs_k >= abs_s) ? abs_k : abs_s;\n"
            << "    if (scale == 0.0) return 0.0;\n"
            << "    if (abs_s >= abs_k) {\n"
            << "        s_hat = copysign(1.0, s); k_hat = km / scale; denom = k_hat + s_hat;\n"
            << "        return (denom != 0.0) ? (vmax * (s_hat / denom)) : 0.0;\n"
            << "    }\n"
            << "    k_hat = copysign(1.0, km); s_hat = s / scale; denom = k_hat + s_hat;\n"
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
        out << "static double bng_mm4(double kcat, double km, double st, double et) {\n"
            << "    double m, k_hat, s_hat, e_hat, b_hat, disc, q_hat, sigma, lo, hi, t0, t1, t2, tmp;\n"
            << "    if (isnan(kcat) || isnan(km) || isnan(st) || isnan(et)) return NAN;\n"
            << "    if (st <= 0.0 || et <= 0.0) return 0.0;\n"
            << "    if (km == 0.0) return kcat * (st < et ? st : et);\n"
            << "    if (isinf(km) && km > 0.0) return (isfinite(kcat) && isfinite(st) && isfinite(et)) ? 0.0 : NAN;\n"
            << "    if (km > 0.0 && (isinf(st) || isinf(et))) return kcat * (st < et ? st : et);\n"
            << "    if (km < 0.0) {\n"
            << "        double b = st - km - et, d = b * b + 4.0 * st * km;\n"
            << "        if (d < 0.0) return 0.0;\n"
            << "        { double q = sqrt(d); double s = (b >= 0.0) ? (0.5 * (b + q)) : ((q - b) != 0.0 ? (2.0 * st * km / (q - b)) : 0.0);\n"
            << "          return (km + s != 0.0) ? (kcat * et * s / (km + s)) : 0.0; }\n"
            << "    }\n"
            << "    m = km; if (st > m) m = st; if (et > m) m = et;\n"
            << "    if (m == 0.0) return 0.0;\n"
            << "    k_hat = km / m; s_hat = st / m; e_hat = et / m;\n"
            << "    b_hat = s_hat - k_hat - e_hat;\n"
            << "    disc = b_hat * b_hat + 4.0 * s_hat * k_hat;\n"
            << "    q_hat = (disc > 0.0) ? sqrt(disc) : 0.0;\n"
            << "    sigma = s_hat + e_hat + k_hat + q_hat;\n"
            << "    if (sigma == 0.0) return 0.0;\n"
            << "    lo = (st < et) ? st : et; hi = (st > et) ? st : et;\n"
            << "    if (hi == m) return (2.0 / sigma) * (kcat * lo);\n"
            << "    t0 = (km <= 1.0 || fabs(kcat) < hi) ? kcat : (kcat / km);\n"
            << "    t1 = lo;\n"
            << "    t2 = (km <= 1.0 || fabs(kcat) < hi) ? (hi / km) : hi;\n"
            << "    if (fabs(t0) > fabs(t1)) { tmp = t0; t0 = t1; t1 = tmp; }\n"
            << "    if (fabs(t1) > fabs(t2)) { tmp = t1; t1 = t2; t2 = tmp; }\n"
            << "    if (fabs(t0) > fabs(t1)) { tmp = t0; t0 = t1; t1 = tmp; }\n"
            << "    return (2.0 / sigma) * ((t0 * t2) * t1);\n"
            << "}\n\n";
    }
    if (helpers.needRint) {
        out << "static double bng_rint(double x) {\n"
            << "    double fl;\n"
            << "    if (!isfinite(x)) return x;\n"
            << "    fl = floor(x);\n"
            << "    return (x - fl >= 0.5) ? (fl + 1.0) : fl;\n"
            << "}\n\n";
    }
    if (helpers.needSign) {
        out << "static double bng_sign(double x) {\n"
            << "    if (isnan(x)) return x;\n"
            << "    return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);\n"
            << "}\n\n";
    }
    if (helpers.needMinMax) {
        out << "static double bng_min(double a, double b) {\n"
            << "    return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);\n"
            << "}\n"
            << "static double bng_max(double a, double b) {\n"
            << "    return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);\n"
            << "}\n\n";
    }
    if (helpers.needHill) {
        out << "static double bng_hill(double vmax, double kh, double n, double s) {\n"
            << "    if (isnan(vmax) || isnan(kh) || isnan(n) || isnan(s)) return NAN;\n"
            << "    if (s <= 0.0) {\n"
            << "        if (kh > 0.0) {\n"
            << "            if (n < 0.0) return vmax;\n"
            << "            if (n == 0.0) return 0.5 * vmax;\n"
            << "        }\n"
            << "        return 0.0;\n"
            << "    }\n"
            << "    if (kh > 0.0) {\n"
            << "        double u, e;\n"
            << "        if (n == 0.0) return 0.5 * vmax;\n"
            << "        u = n * (log(s) - log(kh));\n"
            << "        if (isnan(u)) return u;\n"
            << "        if (u >= 0.0) return vmax / (1.0 + exp(-u));\n"
            << "        e = exp(u);\n"
            << "        return vmax * (e / (1.0 + e));\n"
            << "    }\n"
            << "    if (kh == 0.0) {\n"
            << "        if (n > 0.0) return vmax;\n"
            << "        if (n == 0.0) return 0.5 * vmax;\n"
            << "        return 0.0;\n"
            << "    }\n"
            << "    { double sn = pow(s, n); double den = pow(kh, n) + sn;\n"
            << "      return (den != 0.0) ? (vmax * sn / den) : 0.0; }\n"
            << "}\n\n";
    }
    if (helpers.needQuotient) {
        out << "static double bng_quotient(double a, double b) {\n"
            << "    double dividend, divisor, q;\n"
            << "    if (!isfinite(a) || isnan(b) || b == 0.0) return NAN;\n"
            << "    if (isinf(b) || a == 0.0) return 0.0;\n"
            << "    dividend = fabs(a);\n"
            << "    divisor = fabs(b);\n"
            << "    q = trunc(dividend / divisor);\n"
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
        out << "static double bng_rem(double a, double b) {\n"
            << "    if (!isfinite(a) || !isfinite(b) || b == 0.0) return NAN;\n"
            << "    return fmod(a, b);\n"
            << "}\n\n";
    }
    if (helpers.needArrhenius) {
        out << "static double bng_arrhenius(double phi, double ea) {\n"
            << "    if (isnan(phi)) return NAN;\n"
            << "    return exp(-ea);\n"
            << "}\n\n";
    }
    if (helpers.needMratio) {
        out << "static double bng_mratio(double a, double b, double z) {\n"
            << "    const double eps = 1e-16;\n"
            << "    const double tiny = 1e-32;\n"
            << "    double f_save = tiny, c_save = tiny, d_save = 0.0, err = 1.0 + eps, f = tiny;\n"
            << "    int i_odd = 0, i_even = 0, j;\n"
            << "    if (!isfinite(a) || !isfinite(b) || !isfinite(z)) return NAN;\n"
            << "    for (j = 1; err > eps && j <= 1000000; ++j) {\n"
            << "        double p = 1.0, d, c, delta;\n"
            << "        if (j > 1) {\n"
            << "            double den = (b + (double)(j - 2)) * (b + (double)(j - 1));\n"
            << "            double num = 0.0;\n"
            << "            if (den == 0.0) return NAN;\n"
            << "            if ((j % 2) != 0) { ++i_odd; num = z * (a + (double)i_odd); }\n"
            << "            else { ++i_even; num = z * (a - (b + (double)(i_even - 1))); }\n"
            << "            p = num / den;\n"
            << "        }\n"
            << "        d = 1.0 + p * d_save; if (fabs(d) < tiny) d = tiny;\n"
            << "        c = 1.0 + p / c_save; if (fabs(c) < tiny) c = tiny;\n"
            << "        d = 1.0 / d;\n"
            << "        delta = c * d;\n"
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
        out << "static double bng_tfun(const double *xs, const double *ys, int n, double x, int is_step) {\n"
            << "    int lo, hi, i;\n"
            << "    if (n <= 0) return 0.0;\n"
            << "    if (isnan(x)) return NAN;\n"
            << "    if (n == 1 || x < xs[0]) return ys[0];\n"
            << "    if (x >= xs[n - 1]) return ys[n - 1];\n"
            << "    lo = 0; hi = n;\n"
            << "    while (lo < hi) {\n"
            << "        int mid = lo + (hi - lo) / 2;\n"
            << "        if (xs[mid] <= x) lo = mid + 1;\n"
            << "        else hi = mid;\n"
            << "    }\n"
            << "    if (lo <= 0) return ys[0];\n"
            << "    if (lo >= n) return ys[n - 1];\n"
            << "    i = lo - 1;\n"
            << "    if (is_step || xs[lo] == xs[i] || x == xs[i] || ys[i] == ys[lo]) return ys[i];\n"
            << "    {\n"
            << "        double dx = xs[lo] - xs[i];\n"
            << "        double alpha = isfinite(dx)\n"
            << "            ? ((x - xs[i]) / dx)\n"
            << "            : ((0.5 * x - 0.5 * xs[i]) / (0.5 * xs[lo] - 0.5 * xs[i]));\n"
            << "        return (1.0 - alpha) * ys[i] + alpha * ys[lo];\n"
            << "    }\n"
            << "}\n\n";
    }
    out << funcsOut.str();

    // ===== calc_species_deriv =====
    out << "/* Calculate species derivatives */\n";
    out << "static void calc_species_deriv(double t, const double *species, double *dydt,\n";
    out << "                               const double *expressions)\n";
    out << "{\n";
    out << "    double observables[N_OBSERVABLES > 0 ? N_OBSERVABLES : 1];\n";
    out << "    double ratelaws[N_RATELAWS > 0 ? N_RATELAWS : 1];\n";
    if (hasTimeDependentParams) {
        out << "    double local_expressions[N_EXPRESSIONS > 0 ? N_EXPRESSIONS : 1];\n";
        out << "    int expr_i;\n";
        out << "    for (expr_i = 0; expr_i < N_EXPRESSIONS; expr_i++) local_expressions[expr_i] = expressions[expr_i];\n";
        out << "    calc_time_expressions(local_expressions, t);\n\n";
        out << "    /* calculate observables */\n";
        out << "    calc_observables(observables, species, local_expressions);\n\n";
        out << "    /* calculate ratelaws */\n";
        out << "    calc_ratelaws(ratelaws, species, local_expressions, observables, t);\n\n";
    } else {
        out << "\n";
        out << "    /* calculate observables */\n";
        out << "    calc_observables(observables, species, expressions);\n\n";
        out << "    /* calculate ratelaws */\n";
        out << "    calc_ratelaws(ratelaws, species, expressions, observables, t);\n\n";
    }
    out << "    /* calculate derivatives */\n";

    for (std::size_t i = 0; i < nSpecies; ++i) {
        out << "    dydt[" << i << "] = ";
        if (fixedSpecies[i]) {
            out << "0; /* fixed species */\n";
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
                            out << "ratelaws[" << rxnIdx << "]";
                        } else if (coeff == -1) {
                            out << "-ratelaws[" << rxnIdx << "]";
                        } else {
                            out << coeff << "*ratelaws[" << rxnIdx << "]";
                        }
                    } else {
                        if (coeff == 1) {
                            out << " + ratelaws[" << rxnIdx << "]";
                        } else if (coeff == -1) {
                            out << " - ratelaws[" << rxnIdx << "]";
                        } else if (coeff > 0) {
                            out << " + " << coeff << "*ratelaws[" << rxnIdx << "]";
                        } else {
                            out << " - " << (-coeff) << "*ratelaws[" << rxnIdx << "]";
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

    out << "}\n\n";

    // ===== Built-in adaptive ODE integrators (L-stable ROS2 for stiff, adaptive RK4 for non-stiff) =====
    out << "/* Dense linear solve A * x = b with partial pivoting (in-place on A and b) */\n";
    out << "static int bng_solve_linear(int n, double *A, double *b) {\n";
    out << "    int i, j, k, piv;\n";
    out << "    for (k = 0; k < n; ++k) {\n";
    out << "        double max_val = fabs(A[k * n + k]);\n";
    out << "        piv = k;\n";
    out << "        for (i = k + 1; i < n; ++i) {\n";
    out << "            double v = fabs(A[i * n + k]);\n";
    out << "            if (v > max_val) { max_val = v; piv = i; }\n";
    out << "        }\n";
    out << "        if (!(max_val > 0.0) || !isfinite(max_val)) return -1;\n";
    out << "        if (piv != k) {\n";
    out << "            double tmp;\n";
    out << "            for (j = k; j < n; ++j) {\n";
    out << "                tmp = A[k * n + j]; A[k * n + j] = A[piv * n + j]; A[piv * n + j] = tmp;\n";
    out << "            }\n";
    out << "            tmp = b[k]; b[k] = b[piv]; b[piv] = tmp;\n";
    out << "        }\n";
    out << "        for (i = k + 1; i < n; ++i) {\n";
    out << "            double factor = A[i * n + k] / A[k * n + k];\n";
    out << "            A[i * n + k] = 0.0;\n";
    out << "            for (j = k + 1; j < n; ++j) A[i * n + j] -= factor * A[k * n + j];\n";
    out << "            b[i] -= factor * b[k];\n";
    out << "        }\n";
    out << "    }\n";
    out << "    for (i = n - 1; i >= 0; --i) {\n";
    out << "        double sum = b[i];\n";
    out << "        for (j = i + 1; j < n; ++j) sum -= A[i * n + j] * b[j];\n";
    out << "        b[i] = sum / A[i * n + i];\n";
    out << "        if (!isfinite(b[i])) return -1;\n";
    out << "    }\n";
    out << "    return 0;\n";
    out << "}\n\n";

    out << "/* L-stable 2-stage adaptive Rosenbrock-2(1) integrator for stiff ODEs */\n";
    out << "static void integrate_ros2(double t0, double tf, double *y, int n,\n";
    out << "                           const double *expressions, double atol, double rtol,\n";
    out << "                           double max_step, int max_steps)\n";
    out << "{\n";
    out << "    const double gamma = 0.29289321881345248; /* 1 - 1/sqrt(2) */\n";
    out << "    double t = t0;\n";
    out << "    double span = tf - t0;\n";
    out << "    double h;\n";
    out << "    int step = 0, i, j;\n";
    out << "    double *f0, *f1, *ft, *J, *W, *W2, *k1, *k2, *y1, *y2, *ytmp;\n";
    out << "    if (n <= 0 || span <= 0.0) return;\n";
    out << "    f0   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    f1   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    ft   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    J    = (double *)mxMalloc((size_t)n * (size_t)n * sizeof(double));\n";
    out << "    W    = (double *)mxMalloc((size_t)n * (size_t)n * sizeof(double));\n";
    out << "    W2   = (double *)mxMalloc((size_t)n * (size_t)n * sizeof(double));\n";
    out << "    k1   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    k2   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    y1   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    y2   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    ytmp = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    h = span * 1e-3;\n";
    out << "    if (max_step > 0.0 && h > max_step) h = max_step;\n";
    out << "    if (h < 1e-12 * span) h = 1e-12 * span;\n";
    out << "    while (t < tf - 1e-15 * fmax(1.0, fabs(tf))) {\n";
    out << "        double h_eff, err, err_sum;\n";
    out << "        int ok;\n";
    out << "        if (max_steps > 0 && step >= max_steps * 50) {\n";
    out << "            mexErrMsgTxt(\"Stiff ODE integrator exceeded maximum step budget.\");\n";
    out << "        }\n";
    out << "        h_eff = h;\n";
    out << "        if (max_step > 0.0 && h_eff > max_step) h_eff = max_step;\n";
    out << "        if (t + h_eff > tf) h_eff = tf - t;\n";
    out << "        calc_species_deriv(t, y, f0, expressions);\n";
    out << "        /* Finite-difference time derivative */\n";
    out << "        { double dt_t = 1e-7 * fmax(1.0, fabs(t));\n";
    out << "          calc_species_deriv(t + dt_t, y, f1, expressions);\n";
    out << "          for (i = 0; i < n; ++i) ft[i] = (f1[i] - f0[i]) / dt_t; }\n";
    out << "        /* Finite-difference Jacobian J[i, j] = df_i / dy_j */\n";
    out << "        memcpy(ytmp, y, n * sizeof(double));\n";
    out << "        for (j = 0; j < n; ++j) {\n";
    out << "            double eps_j = 1e-7 * fmax(1.0, fabs(y[j]));\n";
    out << "            ytmp[j] = y[j] + eps_j;\n";
    out << "            calc_species_deriv(t, ytmp, f1, expressions);\n";
    out << "            ytmp[j] = y[j];\n";
    out << "            for (i = 0; i < n; ++i) J[i * n + j] = (f1[i] - f0[i]) / eps_j;\n";
    out << "        }\n";
    out << "        /* Form W = I - gamma * h * J */\n";
    out << "        for (i = 0; i < n; ++i) {\n";
    out << "            for (j = 0; j < n; ++j) {\n";
    out << "                W[i * n + j] = (i == j ? 1.0 : 0.0) - gamma * h_eff * J[i * n + j];\n";
    out << "            }\n";
    out << "        }\n";
    out << "        memcpy(W2, W, (size_t)n * (size_t)n * sizeof(double));\n";
    out << "        for (i = 0; i < n; ++i) k1[i] = f0[i] + gamma * h_eff * ft[i];\n";
    out << "        ok = (bng_solve_linear(n, W, k1) == 0);\n";
    out << "        if (ok) {\n";
    out << "            for (i = 0; i < n; ++i) y1[i] = y[i] + h_eff * k1[i];\n";
    out << "            calc_species_deriv(t + h_eff, y1, f1, expressions);\n";
    out << "            for (i = 0; i < n; ++i) k2[i] = f1[i] - 2.0 * k1[i] - gamma * h_eff * ft[i];\n";
    out << "            ok = (bng_solve_linear(n, W2, k2) == 0);\n";
    out << "        }\n";
    out << "        if (!ok) {\n";
    out << "            h = h_eff * 0.25;\n";
    out << "            if (h <= 1e-16 * fmax(1.0, fabs(tf))) mexErrMsgTxt(\"Stiff ODE step size underflow.\");\n";
    out << "            continue;\n";
    out << "        }\n";
    out << "        err_sum = 0.0;\n";
    out << "        for (i = 0; i < n; ++i) {\n";
    out << "            double sc, diff;\n";
    out << "            y2[i] = y[i] + 1.5 * h_eff * k1[i] + 0.5 * h_eff * k2[i];\n";
    out << "            if (!isfinite(y2[i])) { ok = 0; break; }\n";
    out << "            sc = atol + rtol * fmax(fabs(y[i]), fabs(y2[i]));\n";
    out << "            diff = (y2[i] - y1[i]) / sc;\n";
    out << "            err_sum += diff * diff;\n";
    out << "        }\n";
    out << "        if (!ok) {\n";
    out << "            h = h_eff * 0.25;\n";
    out << "            continue;\n";
    out << "        }\n";
    out << "        err = sqrt(err_sum / (double)n);\n";
    out << "        if (err <= 1.0 || h_eff <= 1e-15 * fmax(1.0, fabs(tf))) {\n";
    out << "            double fac;\n";
    out << "            memcpy(y, y2, n * sizeof(double));\n";
    out << "            t += h_eff;\n";
    out << "            ++step;\n";
    out << "            fac = (err > 1e-16) ? (0.9 / sqrt(err)) : 5.0;\n";
    out << "            if (fac > 5.0) fac = 5.0;\n";
    out << "            if (fac < 0.2) fac = 0.2;\n";
    out << "            h = h_eff * fac;\n";
    out << "            if (max_step > 0.0 && h > max_step) h = max_step;\n";
    out << "        } else {\n";
    out << "            double fac = 0.9 / sqrt(err);\n";
    out << "            if (fac < 0.1) fac = 0.1;\n";
    out << "            if (fac > 0.5) fac = 0.5;\n";
    out << "            h = h_eff * fac;\n";
    out << "        }\n";
    out << "    }\n";
    out << "    mxFree(f0); mxFree(f1); mxFree(ft); mxFree(J); mxFree(W); mxFree(W2);\n";
    out << "    mxFree(k1); mxFree(k2); mxFree(y1); mxFree(y2); mxFree(ytmp);\n";
    out << "}\n\n";

    out << "/* Built-in RK4 step */\n";
    out << "static void rk4_step(double t, double dt, double *y, double *y_out,\n";
    out << "                     int n, const double *expressions)\n";
    out << "{\n";
    out << "    int i;\n";
    out << "    double *k1, *k2, *k3, *k4, *ytmp;\n\n";
    out << "    k1   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    k2   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    k3   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    k4   = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    ytmp = (double *)mxMalloc(n * sizeof(double));\n\n";
    out << "    calc_species_deriv(t, y, k1, expressions);\n";
    out << "    for (i = 0; i < n; i++) ytmp[i] = y[i] + 0.5 * dt * k1[i];\n";
    out << "    calc_species_deriv(t + 0.5 * dt, ytmp, k2, expressions);\n";
    out << "    for (i = 0; i < n; i++) ytmp[i] = y[i] + 0.5 * dt * k2[i];\n";
    out << "    calc_species_deriv(t + 0.5 * dt, ytmp, k3, expressions);\n";
    out << "    for (i = 0; i < n; i++) ytmp[i] = y[i] + dt * k3[i];\n";
    out << "    calc_species_deriv(t + dt, ytmp, k4, expressions);\n";
    out << "    for (i = 0; i < n; i++)\n";
    out << "        y_out[i] = y[i] + (dt / 6.0) * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);\n\n";
    out << "    mxFree(k1); mxFree(k2); mxFree(k3); mxFree(k4); mxFree(ytmp);\n";
    out << "}\n\n";

    out << "/* Adaptive RK4 driver with step-doubling error control */\n";
    out << "static void integrate_rk4(double t0, double tf, double *y, int n,\n";
    out << "                          const double *expressions, double atol, double rtol,\n";
    out << "                          double max_step, int max_steps)\n";
    out << "{\n";
    out << "    double t = t0, span = tf - t0, h;\n";
    out << "    double *y_full, *y_half, *y_two;\n";
    out << "    int step = 0, i;\n";
    out << "    if (n <= 0 || span <= 0.0) return;\n";
    out << "    y_full = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    y_half = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    y_two  = (double *)mxMalloc(n * sizeof(double));\n";
    out << "    h = span / (double)(max_steps > 0 ? max_steps : 200);\n";
    out << "    if (max_step > 0.0 && h > max_step) h = max_step;\n";
    out << "    while (t < tf - 1e-15 * fmax(1.0, fabs(tf))) {\n";
    out << "        double h_eff = h, err_sum = 0.0, err;\n";
    out << "        int ok = 1;\n";
    out << "        if (max_steps > 0 && step >= max_steps * 50) {\n";
    out << "            mexErrMsgTxt(\"RK4 integrator exceeded maximum step budget.\");\n";
    out << "        }\n";
    out << "        if (max_step > 0.0 && h_eff > max_step) h_eff = max_step;\n";
    out << "        if (t + h_eff > tf) h_eff = tf - t;\n";
    out << "        rk4_step(t, h_eff, y, y_full, n, expressions);\n";
    out << "        rk4_step(t, 0.5 * h_eff, y, y_half, n, expressions);\n";
    out << "        rk4_step(t + 0.5 * h_eff, 0.5 * h_eff, y_half, y_two, n, expressions);\n";
    out << "        for (i = 0; i < n; ++i) {\n";
    out << "            double sc, diff;\n";
    out << "            if (!isfinite(y_two[i]) || !isfinite(y_full[i])) { ok = 0; break; }\n";
    out << "            sc = atol + rtol * fmax(fabs(y[i]), fabs(y_two[i]));\n";
    out << "            diff = (y_two[i] - y_full[i]) / (15.0 * sc);\n";
    out << "            err_sum += diff * diff;\n";
    out << "        }\n";
    out << "        if (!ok) { h = h_eff * 0.25; continue; }\n";
    out << "        err = sqrt(err_sum / (double)n);\n";
    out << "        if (err <= 1.0 || h_eff <= 1e-15 * fmax(1.0, fabs(tf))) {\n";
    out << "            double fac = (err > 1e-16) ? (0.9 * pow(err, -0.2)) : 5.0;\n";
    out << "            for (i = 0; i < n; ++i) y[i] = y_two[i] + (y_two[i] - y_full[i]) / 15.0;\n";
    out << "            t += h_eff; ++step;\n";
    out << "            if (fac > 5.0) fac = 5.0;\n";
    out << "            if (fac < 0.2) fac = 0.2;\n";
    out << "            h = h_eff * fac;\n";
    out << "            if (max_step > 0.0 && h > max_step) h = max_step;\n";
    out << "        } else {\n";
    out << "            double fac = 0.9 * pow(err, -0.25);\n";
    out << "            if (fac < 0.1) fac = 0.1;\n";
    out << "            if (fac > 0.5) fac = 0.5;\n";
    out << "            h = h_eff * fac;\n";
    out << "        }\n";
    out << "    }\n";
    out << "    mxFree(y_full); mxFree(y_half); mxFree(y_two);\n";
    out << "}\n\n";

    // ===== mexFunction gateway =====
    out << "/*\n";
    out << "** Gateway function\n";
    out << "**   [species_out, observables_out] = " << safeModelName << "_mex(timepoints, species_init, parameters)\n";
    out << "**\n";
    out << "**   timepoints   : 1 x T or T x 1 double array\n";
    out << "**   species_init : 1 x " << nSpecies << " or " << nSpecies << " x 1 double array\n";
    out << "**   parameters   : 1 x " << nParams << " or " << nParams << " x 1 double array\n";
    out << "**\n";
    out << "**   species_out     : " << nSpecies << " x T double array\n";
    out << "**   observables_out : " << groups.size() << " x T double array\n";
    out << "*/\n";
    out << "void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])\n";
    out << "{\n";
    out << "    int i, j, n_timepoints, n_substeps;\n";
    out << "    double *timepoints, *species_init, *parameters;\n";
    out << "    double *species_out, *observables_out;\n";
    out << "    double *y;\n";
    out << "    double expressions[N_EXPRESSIONS > 0 ? N_EXPRESSIONS : 1];\n";
    out << "    double observables[N_OBSERVABLES > 0 ? N_OBSERVABLES : 1];\n\n";

    // Input validation
    out << "    /* Validate inputs */\n";
    out << "    if (nrhs < 3)\n";
    out << "        mexErrMsgTxt(\"Three inputs required: timepoints, species_init, parameters.\");\n";
    out << "    if (nlhs > 2)\n";
    out << "        mexErrMsgTxt(\"Too many output arguments (max 2).\");\n\n";

    out << "    /* Get input pointers */\n";
    out << "    timepoints   = mxGetPr(prhs[0]);\n";
    out << "    species_init = mxGetPr(prhs[1]);\n";
    out << "    parameters   = mxGetPr(prhs[2]);\n\n";

    out << "    n_timepoints = (int)mxGetNumberOfElements(prhs[0]);\n\n";

    out << "    /* Validate dimensions */\n";
    out << "    if (mxGetNumberOfElements(prhs[1]) != N_SPECIES)\n";
    out << "        mexErrMsgTxt(\"species_init must have " << nSpecies << " elements.\");\n";
    out << "    if (mxGetNumberOfElements(prhs[2]) != N_PARAMETERS)\n";
    out << "        mexErrMsgTxt(\"parameters must have " << nParams << " elements.\");\n";
    out << "    if (n_timepoints < 2)\n";
    out << "        mexErrMsgTxt(\"timepoints must have at least 2 elements.\");\n\n";

    // Create output arrays
    out << "    /* Create output arrays */\n";
    out << "    plhs[0] = mxCreateDoubleMatrix(N_SPECIES, n_timepoints, mxREAL);\n";
    out << "    species_out = mxGetPr(plhs[0]);\n";
    out << "    if (nlhs > 1) {\n";
    out << "        plhs[1] = mxCreateDoubleMatrix(N_OBSERVABLES, n_timepoints, mxREAL);\n";
    out << "        observables_out = mxGetPr(plhs[1]);\n";
    out << "    } else {\n";
    out << "        observables_out = NULL;\n";
    out << "    }\n\n";

    // Initialize
    out << "    /* Calculate initial expressions */\n";
    out << "    calc_expressions(expressions, parameters, timepoints[0]);\n\n";

    out << "    /* Copy initial conditions */\n";
    out << "    y = (double *)mxMalloc(N_SPECIES * sizeof(double));\n";
    out << "    for (i = 0; i < N_SPECIES; i++) y[i] = species_init[i];\n\n";

    out << "    /* Store initial state */\n";
    out << "    for (i = 0; i < N_SPECIES; i++)\n";
    out << "        species_out[i] = y[i];  /* column 0 */\n";
    out << "    if (observables_out) {\n";
    out << "        calc_observables(observables, y, expressions);\n";
    out << "        for (i = 0; i < N_OBSERVABLES; i++)\n";
    out << "            observables_out[i] = observables[i];\n";
    out << "    }\n\n";

    // Integration loop
    out << "    /* Solver options */\n";
    out << "    n_substeps = " << opts.maxNumSteps << ";\n";
    out << "    /* Integrate to each timepoint */\n";
    out << "    for (j = 1; j < n_timepoints; j++) {\n";
    if (opts.stiff) {
        out << std::scientific << std::setprecision(15)
            << "        integrate_ros2(timepoints[j-1], timepoints[j], y, N_SPECIES,\n"
            << "                       expressions, " << opts.atol << ", " << opts.rtol
            << ", " << opts.maxStep << ", n_substeps);\n\n"
            << std::defaultfloat;
    } else {
        out << std::scientific << std::setprecision(15)
            << "        integrate_rk4(timepoints[j-1], timepoints[j], y, N_SPECIES,\n"
            << "                      expressions, " << opts.atol << ", " << opts.rtol
            << ", " << opts.maxStep << ", n_substeps);\n\n"
            << std::defaultfloat;
    }
    out << "        /* Store species (column-major: row i, col j -> index j*N_SPECIES + i) */\n";
    out << "        for (i = 0; i < N_SPECIES; i++)\n";
    out << "            species_out[j * N_SPECIES + i] = y[i];\n\n";
    out << "        /* Store observables */\n";
    out << "        if (observables_out) {\n";
    out << "            calc_observables(observables, y, expressions);\n";
    out << "            for (i = 0; i < N_OBSERVABLES; i++)\n";
    out << "                observables_out[j * N_OBSERVABLES + i] = observables[i];\n";
    out << "        }\n";
    out << "    }\n\n";

    out << "    mxFree(y);\n";
    out << "}\n";

    return out.str();
}

std::string MexWriter::convertRateToC(const std::string& rate, const std::vector<std::string>& paramNames) {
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

    // Translate BNGL math syntax (`^`/`**`, `ln`, `abs`) to C99 `<math.h>`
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
    result = rewritePowOperatorToC(std::move(result));

    return result;
}

} // namespace bng::io
