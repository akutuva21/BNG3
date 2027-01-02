#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "MatlabWriter.hpp"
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

std::string sanitizeMatlabComment(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (c == '\r' || c == '\n') out += ' ';
        else out += c;
    }
    return out;
}

std::string escapeMatlabString(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        if (c == '\'') out += "''";
        else if (c == '\r' || c == '\n') out += ' ';
        else out += c;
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

std::string renderExprToMatlab(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::filesystem::path& modelSourcePath = {},
    const std::filesystem::path& tfunBaseDir = {}) {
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
            const std::size_t idx = std::stoull(name.substr(9));
            return "species(" + std::to_string(idx + 1) + ")";
        }
        if (auto it = paramIndex.find(name); it != paramIndex.end()) {
            return "expressions(" + std::to_string(it->second + 1) + ")";
        }
        if (auto it = obsIndex.find(name); it != obsIndex.end()) {
            return "observables(" + std::to_string(it->second + 1) + ")";
        }
        if (name == "time" || name == "t") return "t";
        if (name == "_pi" || name == "pi" || name == "_PI") return "pi";
        if (name == "_e" || name == "e") return "exp(1)";
        throw std::runtime_error("MATLAB export: unresolved identifier '" + name + "'");
    }
    case Kind::Unary: {
        auto arg = renderExprToMatlab(expr.args().front(), paramIndex, obsIndex, modelSourcePath, tfunBaseDir);
        if (expr.name() == "-" || expr.name() == "+") {
            return "(" + expr.name() + "(" + arg + "))";
        }
        if (expr.name() == "!" || expr.name() == "~") {
            return "double(~bng_truthy(" + arg + "))";
        }
        return arg;
    }
    case Kind::Binary: {
        const auto lhs = renderExprToMatlab(expr.args()[0], paramIndex, obsIndex, modelSourcePath, tfunBaseDir);
        const auto rhs = renderExprToMatlab(expr.args()[1], paramIndex, obsIndex, modelSourcePath, tfunBaseDir);
        const auto& op = expr.name();
        if (op == "^" || op == "**") {
            return "((" + lhs + ") ^ (" + rhs + "))";
        }
        if (op == "%") {
            return "rem(" + lhs + ", " + rhs + ")";
        }
        if (op == "!=" || op == "~=") {
            return "double((" + lhs + ") ~= (" + rhs + "))";
        }
        if (op == "&&") {
            return "double(bng_truthy(" + lhs + ") && bng_truthy(" + rhs + "))";
        }
        if (op == "||") {
            return "double(bng_truthy(" + lhs + ") || bng_truthy(" + rhs + "))";
        }
        if (op == "^^") {
            return "double(xor(bng_truthy(" + lhs + "), bng_truthy(" + rhs + ")))";
        }
        if (op == "==" || op == "<" || op == "<=" || op == ">" || op == ">=") {
            return "double((" + lhs + ") " + op + " (" + rhs + "))";
        }
        return "(" + lhs + " " + op + " " + rhs + ")";
    }
    case Kind::Function:
    case Kind::ObservableRef: {
        const auto& name = expr.name();
        if (expr.args().empty()) {
            if (auto it = obsIndex.find(name); it != obsIndex.end()) {
                return "observables(" + std::to_string(it->second + 1) + ")";
            }
            if (auto it = paramIndex.find(name); it != paramIndex.end()) {
                return "expressions(" + std::to_string(it->second + 1) + ")";
            }
            if (name == "time" || name == "t") return "t";
            const std::string lowerZero = toLowerAscii(name);
            if (lowerZero == "_pi" || lowerZero == "pi") return "pi";
            if (lowerZero == "_e" || lowerZero == "e") return "exp(1)";
            if (lowerZero == "piecewise_undefined") return "NaN";
        }
        std::vector<std::string> rendered;
        rendered.reserve(expr.args().size());
        for (const auto& a : expr.args()) {
            rendered.push_back(renderExprToMatlab(a, paramIndex, obsIndex, modelSourcePath, tfunBaseDir));
        }
        const std::string lowerName = toLowerAscii(name);
        if ((lowerName == "sat" || lowerName == "mm") && rendered.size() == 3) {
            return "bng_sat(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if (lowerName == "mm" && rendered.size() == 4) {
            return "bng_mm4(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ", " + rendered[3] + ")";
        }
        if (lowerName == "hill" && rendered.size() == 4) {
            return "bng_hill(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ", " + rendered[3] + ")";
        }
        if (lowerName == "mratio" && rendered.size() == 3) {
            return "bng_mratio(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if (lowerName == "quotient" && rendered.size() == 2) {
            return "bng_quotient(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "rem" && rendered.size() == 2) {
            return "bng_rem(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "arrhenius" && rendered.size() == 2) {
            return "bng_arrhenius(" + rendered[0] + ", " + rendered[1] + ")";
        }
        if (lowerName == "functionproduct" && rendered.size() == 2) {
            return "((" + rendered[0] + ") * (" + rendered[1] + "))";
        }
        if (lowerName == "if" && rendered.size() == 3) {
            return "bng_if(" + rendered[0] + ", " + rendered[1] + ", " + rendered[2] + ")";
        }
        if ((lowerName == "ln" || lowerName == "log") && rendered.size() == 1) return "log(" + rendered[0] + ")";
        if (lowerName == "ceiling" && rendered.size() == 1) return "ceil(" + rendered[0] + ")";
        if (lowerName == "fabs" && rendered.size() == 1) return "abs(" + rendered[0] + ")";
        if (lowerName == "rint" && rendered.size() == 1) return "floor((" + rendered[0] + ") + 0.5)";
        if (lowerName == "factorial" && rendered.size() == 1) {
            return "gamma((" + rendered[0] + ") + 1.0)";
        }
        if (lowerName == "sum") {
            if (rendered.empty()) return "0";
            std::string acc = "(" + rendered[0];
            for (std::size_t i = 1; i < rendered.size(); ++i) acc += " + " + rendered[i];
            return acc + ")";
        }
        if (lowerName == "avg" && !rendered.empty()) {
            std::string acc = "((" + rendered[0];
            for (std::size_t i = 1; i < rendered.size(); ++i) acc += " + " + rendered[i];
            return acc + ") / " + std::to_string(rendered.size()) + ")";
        }
        if ((lowerName == "min" || lowerName == "max") && !rendered.empty()) {
            if (rendered.size() == 1) return rendered[0];
            std::string acc = lowerName + "(" + rendered[0] + ", " + rendered[1] + ")";
            for (std::size_t i = 2; i < rendered.size(); ++i) {
                acc = lowerName + "(" + acc + ", " + rendered[i] + ")";
            }
            return acc;
        }
        static const std::unordered_set<std::string> kMatlabMathFuncs = {
            "exp", "log10", "log2", "sqrt", "abs",
            "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "floor", "ceil", "sign"
        };
        if (kMatlabMathFuncs.count(lowerName) > 0 && rendered.size() == 1) {
            return lowerName + "(" + rendered[0] + ")";
        }
        throw std::runtime_error(
            "MATLAB export: unsupported function '" + name + "' with " +
            std::to_string(rendered.size()) + " argument(s)");
    }
    case Kind::TableFunction: {
        std::vector<double> loadedX;
        std::vector<double> loadedY;
        if (expr.tableXValues().empty() && !expr.tableFilePath().empty()) {
            const auto table = TfunReader::readForModel(
                expr.tableFilePath(), modelSourcePath, tfunBaseDir);
            loadedX = table.times;
            loadedY = table.values;
        }
        const auto& xs = loadedX.empty() ? expr.tableXValues() : loadedX;
        const auto& ys = loadedY.empty() ? expr.tableYValues() : loadedY;
        if (xs.empty() || xs.size() != ys.size() || expr.args().size() != 1) {
            throw std::invalid_argument("MATLAB export cannot lower malformed table function");
        }
        const std::string counter = renderExprToMatlab(
            expr.args().front(), paramIndex, obsIndex, modelSourcePath, tfunBaseDir);
        std::ostringstream out;
        out << std::setprecision(17) << "bng_tfun([";
        for (std::size_t i = 0; i < xs.size(); ++i) {
            if (i > 0) out << ", ";
            out << xs[i];
        }
        out << "], [";
        for (std::size_t i = 0; i < ys.size(); ++i) {
            if (i > 0) out << ", ";
            out << ys[i];
        }
        out << "], " << counter << ", " << (expr.tableMethod() == "step" ? "true" : "false") << ")";
        return out.str();
    }
    }
    return expr.toString();
}

} // namespace

std::string MatlabWriter::makeMatlabFunctionName(const std::string& modelName) {
    std::string name = modelName;
    std::transform(name.begin(), name.end(), name.begin(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
    });
    if (!name.empty() && std::isdigit(static_cast<unsigned char>(name[0]))) {
        name = "model_" + name;
    }
    return name.empty() ? "bng_model" : name;
}

std::string MatlabWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network) {
    Options opts;
    return write(model, network, opts);
}

std::string MatlabWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network, const Options& opts) {
    const compile::CompiledModel compiledModel(model);
    return write(model, compiledModel, network, opts);
}

std::string MatlabWriter::write(
    const ast::Model& model,
    const compile::CompiledModel& compiledModel,
    const engine::GeneratedNetwork& network,
    const Options& opts) {
    const auto rxnDelays = engine::collectConstantReactionDelays(model, network, "MATLAB export");
    const bool hasDelayedRxns = std::any_of(
        rxnDelays.begin(), rxnDelays.end(), [](double d) { return d > 0.0; });
    requireNoEnergySemantics(model, "MATLAB M-file");
    compile::requireNoNativeEvents(model, "MATLAB export");
    std::ostringstream m;

    std::string funcName = makeMatlabFunctionName(model.getModelName());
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
    std::unordered_map<std::string, std::size_t> paramIndex;
    for (std::size_t i = 0; i < paramNames.size(); ++i) {
        paramIndex[paramNames[i]] = i;
    }
    std::unordered_map<std::string, std::size_t> obsIndex;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        obsIndex[groups[g].name] = g;
    }

    // Detect fixed species ($ prefix)
    std::vector<bool> fixedSpecies(nSpecies, false);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        fixedSpecies[i] = network.species.get(i).isConstant();
    }

    // Function header (Perl parity: 4 outputs, 4 inputs)
    m << "function [err, timepoints, species_out, observables_out] = " << funcName
      << "(timepoints, species_init, parameters, suppress_plot)\n";
    m << "%% " << funcName << " - MATLAB " << (hasDelayedRxns ? "DDE" : "ODE") << " model\n";
    m << "%% Generated by BioNetGen C++\n";
    m << "%%\n";
    m << "%% Usage:\n";
    m << "%%   [err, timepoints, species_out, observables_out] = " << funcName << "()\n";
    m << "%%   [err, timepoints, species_out, observables_out] = " << funcName << "(timepoints, species_init, parameters)\n\n";

    // Default input handling
    m << "%% Default parameters, initial conditions, and calculation handlers\n";
    m << "if (nargin < 1) || isempty(timepoints)\n";
    m << "    timepoints = linspace(" << opts.tStart << ", " << opts.tEnd << ", " << (opts.nSteps + 1) << ")';\n";
    m << "end\n";
    m << "if (nargin < 3) || isempty(parameters)\n";
    m << "    parameters = getDefaultParameters();\n";
    m << "end\n";
    m << "if (nargin < 2) || isempty(species_init)\n";
    m << "    species_init = getInitialSpecies(calc_expressions(parameters, timepoints(1)));\n";
    m << "end\n";
    m << "if (nargin < 4)\n";
    m << "    suppress_plot = 0;\n";
    m << "end\n\n";

    // Validate dimensions
    m << "%% Validate input dimensions\n";
    m << "if (length(parameters) ~= " << paramNames.size() << ")\n";
    m << "    error('parameters must have " << paramNames.size() << " elements');\n";
    m << "end\n";
    m << "if (length(species_init) ~= " << nSpecies << ")\n";
    m << "    error('species_init must have " << nSpecies << " elements');\n";
    m << "end\n\n";

    // Number of observables and species
    m << "%% Model dimensions\n";
    m << "n_species = " << nSpecies << ";\n";
    m << "n_observables = " << groups.size() << ";\n";
    m << "n_ratelaws = " << nRxns << ";\n\n";

    // Collect distinct positive delay lag expressions when DDE mode is active.
    std::vector<std::string> lagExprs;
    std::vector<int> rxnLagIdx(nRxns, -1);
    if (hasDelayedRxns) {
        std::map<std::string, int> lagExprMap;
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (rxnDelays[r] > 0.0) {
                const auto& rxn = network.reactions.all()[r];
                std::string exprMat;
                if (rxn.getDelayExpression()) {
                    exprMat = convertRateToMatlab(rxn.getDelayExpression()->toString(), paramNames);
                } else {
                    std::ostringstream ds;
                    ds << std::setprecision(15) << rxnDelays[r];
                    exprMat = ds.str();
                }
                auto it = lagExprMap.find(exprMat);
                if (it == lagExprMap.end()) {
                    const int idx = static_cast<int>(lagExprs.size());
                    lagExprMap.emplace(exprMat, idx);
                    lagExprs.push_back(exprMat);
                    rxnLagIdx[r] = idx;
                } else {
                    rxnLagIdx[r] = it->second;
                }
            }
        }
    }

    if (hasDelayedRxns) {
        // DDE solver options (constant delays via dde23)
        m << "%% DDE solver options\n";
        m << "expressions = calc_expressions(parameters);\n";
        m << "lags = [";
        for (std::size_t k = 0; k < lagExprs.size(); ++k) {
            if (k > 0) m << ", ";
            m << lagExprs[k];
        }
        m << "];\n";
        m << "if any(~isfinite(lags)) || any(lags <= 0)\n";
        m << "    error('Delayed reaction times must be finite and positive');\n";
        m << "end\n";
        m << "t0 = timepoints(1);\n";
        m << "dde_jumps = unique([t0 + lags, t0 + 2*lags]);\n";
        m << "dde_jumps = dde_jumps(dde_jumps > t0 & dde_jumps < timepoints(end));\n";
        m << "ddeopts = ddeset(";
        m << "'RelTol', " << opts.rtol;
        m << ", 'AbsTol', " << opts.atol;
        m << ", 'Stats', '" << (opts.stats ? "on" : "off") << "'";
        m << ", 'Jumps', dde_jumps";
        if (opts.maxStep > 0.0) {
            m << ", 'MaxStep', " << opts.maxStep;
        }
        m << ");\n\n";

        // Solve DDE
        m << "%% Solve DDE\n";
        m << "try\n";
        m << "    sol = dde23(@(t, y, Z) calc_species_deriv_dde(t, y, Z, parameters, t0, lags), "
          << "lags, @(t) species_init(:), [timepoints(1), timepoints(end)], ddeopts);\n";
        m << "    species_out = deval(sol, timepoints)';\n";
        m << "catch e\n";
        m << "    err = 1;\n";
        m << "    fprintf('Integration error: %s\\n', e.message);\n";
        m << "    timepoints = [];\n";
        m << "    species_out = [];\n";
        m << "    observables_out = [];\n";
        m << "    return;\n";
        m << "end\n\n";
    } else {
        // ODE solver options
        m << "%% ODE solver options\n";
        m << "odeopts = odeset(";
        m << "'RelTol', " << opts.rtol;
        m << ", 'AbsTol', " << opts.atol;
        m << ", 'Stats', '" << (opts.stats ? "on" : "off") << "'";
        m << ", 'BDF', '" << (opts.bdf ? "on" : "off") << "'";
        m << ", 'MaxOrder', " << opts.maxOrder;
        if (opts.maxStep > 0.0) {
            m << ", 'MaxStep', " << opts.maxStep;
        }
        m << ");\n\n";

        // Solve
        m << "%% Solve ODE\n";
        m << "try\n";
        m << "    [~, species_out] = ode15s(@(t,y) calc_species_deriv(t, y, parameters), timepoints, species_init, odeopts);\n";
        m << "catch e\n";
        m << "    err = 1;\n";
        m << "    fprintf('Integration error: %s\\n', e.message);\n";
        m << "    timepoints = [];\n";
        m << "    species_out = [];\n";
        m << "    observables_out = [];\n";
        m << "    return;\n";
        m << "end\n\n";
    }

    // Compute observables at each time point
    m << "%% Compute observables at each time point\n";
    m << "observables_out = zeros(length(timepoints), n_observables);\n";
    m << "for t_idx = 1:length(timepoints)\n";
    m << "    observables_out(t_idx, :) = calc_observables(species_out(t_idx, :)', parameters);\n";
    m << "end\n\n";

    // Plot
    m << "%% Plot results\n";
    m << "if (~suppress_plot)\n";
    m << "    figure;\n";
    if (!groups.empty()) {
        m << "    plot(timepoints, observables_out);\n";
        m << "    legend(";
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (i > 0) m << ", ";
            m << "'" << escapeMatlabString(groups[i].name) << "'";
        }
        m << ", 'Location', 'best');\n";
        m << "    ylabel('Number', 'FontSize', 12);\n";
    } else {
        m << "    plot(timepoints, species_out);\n";
        m << "    ylabel('Species Count', 'FontSize', 12);\n";
    }
    m << "    xlabel('Time', 'FontSize', 12);\n";
    m << "    title('" << escapeMatlabString(model.getModelName()) << "', 'FontSize', 14);\n";
    m << "end\n\n";

    m << "err = 0;\n";
    m << "return;\n\n";

    // ===== Nested function: getDefaultParameters =====
    m << "%% Default parameters\n";
    m << "function p = getDefaultParameters()\n";
    m << "    p = zeros(" << paramNames.size() << ", 1);\n";
    for (std::size_t i = 0; i < paramNames.size(); ++i) {
        m << "    p(" << (i + 1) << ") = " << std::setprecision(15) << paramValues[i]
          << "; % " << sanitizeMatlabComment(paramNames[i]) << "\n";
    }
    m << "end\n\n";

    // ===== Nested function: getInitialSpecies =====
    m << "%% Default initial species concentrations\n";
    m << "function y0 = getInitialSpecies(expressions)\n";
    m << "    if nargin < 1\n";
    m << "        expressions = calc_expressions(getDefaultParameters(), 0);\n";
    m << "    end\n";
    m << "    y0 = zeros(" << nSpecies << ", 1);\n";
    {
        for (std::size_t i = 0; i < nSpecies; ++i) {
            const auto& sp = network.species.get(i);
            const auto speciesLabel = sp.getSpeciesGraph().canonicalLabel();
            std::vector<std::string> renderedTerms;
            double matchedNormalizedSum = 0.0;
            bool hasParamDep = false;
            bool allRenderable = true;
            for (std::size_t sIdx = 0; sIdx < model.getSeedSpecies().size(); ++sIdx) {
                const auto& seed = model.getSeedSpecies()[sIdx];
                if (seed.getCanonicalLabel() == speciesLabel &&
                    seed.isConstant() == sp.isConstant() &&
                    seed.getCompartment() == sp.getCompartment() &&
                    sp.getSpeciesGraph().graphIsomorphicTo(seed.getGraph())) {
                    try {
                        const auto& compiledSeed = compiledModel.seeds().at(sIdx);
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
                        std::string term = renderExprToMatlab(
                            expanded, paramIndex, obsIndex, model.getSourcePath(), opts.tfunBaseDir);
                        if (compiledSeed.evaluatedAmount.has_value() &&
                            std::abs(*compiledSeed.evaluatedAmount) > 0.0 &&
                            std::abs(normalized - *compiledSeed.evaluatedAmount) >
                                1e-12 * std::max(1.0, std::abs(normalized))) {
                            const double unitScale = normalized / *compiledSeed.evaluatedAmount;
                            std::ostringstream scaleSs;
                            scaleSs << std::setprecision(17) << unitScale;
                            term = "(" + term + " * " + scaleSs.str() + ")";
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
                m << "    y0(" << (i + 1) << ") = ";
                for (std::size_t tIdx = 0; tIdx < renderedTerms.size(); ++tIdx) {
                    if (tIdx > 0) m << " + ";
                    m << renderedTerms[tIdx];
                }
                m << "; % " << sanitizeMatlabComment(sp.getSpeciesGraph().toString()) << "\n";
            } else {
                m << "    y0(" << (i + 1) << ") = " << sp.getAmount()
                  << "; % " << sanitizeMatlabComment(sp.getSpeciesGraph().toString()) << "\n";
            }
        }
    }
    m << "end\n\n";

    // ===== Nested function: calc_expressions =====
    m << "%% Calculate expressions from parameters\n";
    m << "function expressions = calc_expressions(parameters, t)\n";
    m << "    if nargin < 2\n";
    m << "        t = 0;\n";
    m << "    end\n";
    m << "    expressions = zeros(" << paramNames.size() << ", 1);\n";
    {
        const auto& allParams = model.getParameters().all();
        std::vector<ast::Expression> expandedParams;
        expandedParams.reserve(paramNames.size());
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            expandedParams.push_back(inlineModelFunctions(
                allParams[i].getExpression(), model.getFunctions(), paramIndex, obsIndex));
        }
        // Topological order so derived parameters evaluate after their dependencies
        std::vector<int> state(paramNames.size(), 0);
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
        for (std::size_t i = 0; i < paramNames.size(); ++i) visit(i);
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
                m << "    expressions(" << (i + 1) << ") = "
                  << renderExprToMatlab(expandedParam, paramIndex, obsIndex, model.getSourcePath(), opts.tfunBaseDir)
                  << "; % " << sanitizeMatlabComment(paramNames[i]) << "\n";
            } else {
                m << "    expressions(" << (i + 1) << ") = parameters(" << (i + 1)
                  << "); % " << sanitizeMatlabComment(paramNames[i]) << "\n";
            }
        }
    }
    m << "end\n\n";

    // ===== Nested function: calc_observables =====
    m << "%% Calculate observables from species\n";
    m << "function observables = calc_observables(species, parameters)\n";
    m << "    observables = zeros(" << groups.size() << ", 1);\n";
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].entries.empty()) {
            m << "    observables(" << (g + 1) << ") = 0; % " << sanitizeMatlabComment(groups[g].name) << "\n";
        } else {
            m << "    observables(" << (g + 1) << ") = ";
            bool first = true;
            for (const auto& [specIdx, weight] : groups[g].entries) {
                if (!first) m << " + ";
                if (weight > 1) {
                    m << weight << "*";
                }
                m << "species(" << (specIdx + 1) << ")";
                first = false;
            }
            m << "; % " << sanitizeMatlabComment(groups[g].name) << "\n";
        }
    }
    m << "end\n\n";

    // ===== Nested function: calc_ratelaws =====
    const auto derivedRateParams = NetWriter::buildDerivedRateParams(model, network);
    m << "%% Calculate rate laws\n";
    m << "function ratelaws = calc_ratelaws(species, expressions, observables, t)\n";
    m << "    if (nargin < 4)\n";
    m << "        t = 0;\n";
    m << "    end\n";
    m << "    ratelaws = zeros(" << nRxns << ", 1);\n";
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = network.reactions.all()[r];
        m << "    ratelaws(" << (r + 1) << ") = ";

        // Rate constant
        const std::string& rateLaw = rxn.getRateLaw();
        // Strip |local: suffix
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
                renderExprToMatlab(expandedUnit, paramIndex, obsIndex, model.getSourcePath(), opts.tfunBaseDir));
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
                m << std::setprecision(17) << (statFactor * expanded.numberValue());
            } else {
                const std::string rateRef = renderExprToMatlab(
                    expanded, paramIndex, obsIndex, model.getSourcePath(), opts.tfunBaseDir);
                const bool willMultiply =
                    (std::abs(statFactor - 1.0) > 1e-12) ||
                    !dynUnitRef.empty() ||
                    (!absoluteFlux && !consumedReactants && !rxn.getReactants().empty());
                const std::string safeRef = willMultiply ? wrapIfNeeded(rateRef) : rateRef;
                if (std::abs(statFactor - 1.0) > 1e-12) {
                    m << std::setprecision(17) << statFactor << "*" << safeRef;
                } else {
                    m << safeRef;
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
                m << std::setprecision(17) << combined;
            } else {
                const auto paramIt = paramIndex.find(cleanRate);
                if (paramIt == paramIndex.end()) {
                    throw std::runtime_error(
                        "MATLAB export: unresolved reaction rate expression '" + cleanRate + "'");
                }
                const std::string rateRef = "expressions(" + std::to_string(paramIt->second + 1) + ")";
                const bool willMultiply =
                    (std::abs(statFactor - 1.0) > 1e-12) ||
                    !dynUnitRef.empty() ||
                    (!absoluteFlux && !consumedReactants && !rxn.getReactants().empty());
                const std::string safeRef = willMultiply ? wrapIfNeeded(rateRef) : rateRef;
                if (std::abs(statFactor - 1.0) > 1e-12) {
                    m << std::setprecision(17) << statFactor << "*" << safeRef;
                } else {
                    m << safeRef;
                }
            }
        }

        if (!dynUnitRef.empty()) {
            m << "*" << dynUnitRef;
        }

        // Multiply by reactant concentrations (unless absoluteFlux or special rate law already includes them)
        if (!absoluteFlux && !consumedReactants) {
            for (const auto idx : rxn.getReactants()) {
                m << "*species(" << (idx + 1) << ")";
            }
        }

        m << ";\n";
    }
    m << "end\n\n";

    if (hasDelayedRxns) {
        const auto ddeStoich = network.computeDelayedStoichiometry(rxnLagIdx, lagExprs.size());

        // ===== Nested function: calc_species_deriv_dde =====
        m << "%% Species derivative function with constant reaction delays\n";
        m << "function Dspecies = calc_species_deriv_dde(t, species, Z, parameters, t0, lags)\n";
        m << "    expressions = calc_expressions(parameters, t);\n";
        m << "    observables = calc_observables(species, parameters);\n";
        m << "    ratelaws = calc_ratelaws(species, expressions, observables, t);\n";
        m << "    delayed_ratelaws = zeros(" << nRxns << ", " << lagExprs.size() << ");\n";
        m << "    for lag_i = 1:" << lagExprs.size() << "\n";
        m << "        if (t >= t0 + lags(lag_i))\n";
        m << "            t_del = t - lags(lag_i);\n";
        m << "            expr_del = calc_expressions(parameters, t_del);\n";
        m << "            y_del = Z(:, lag_i);\n";
        m << "            obs_del = calc_observables(y_del, parameters);\n";
        m << "            delayed_ratelaws(:, lag_i) = calc_ratelaws(y_del, expr_del, obs_del, t_del);\n";
        m << "        end\n";
        m << "    end\n\n";
        m << "    Dspecies = zeros(" << nSpecies << ", 1);\n\n";

        for (std::size_t i = 0; i < nSpecies; ++i) {
            if (fixedSpecies[i]) {
                m << "    Dspecies(" << (i + 1) << ") = 0; % fixed species\n";
                continue;
            }
            bool anyTerm = !ddeStoich.immediate[i].empty();
            for (std::size_t k = 0; k < lagExprs.size() && !anyTerm; ++k) {
                if (!ddeStoich.delayed[i][k].empty()) anyTerm = true;
            }
            if (!anyTerm) continue;

            m << "    Dspecies(" << (i + 1) << ") = ";
            bool first = true;
            auto emitTerm = [&](const std::string& arrExpr, int coeff) {
                if (coeff == 0) return;
                if (first) {
                    if (coeff == 1) m << arrExpr;
                    else if (coeff == -1) m << "-" << arrExpr;
                    else m << coeff << "*" << arrExpr;
                } else {
                    if (coeff == 1) m << " + " << arrExpr;
                    else if (coeff == -1) m << " - " << arrExpr;
                    else if (coeff > 0) m << " + " << coeff << "*" << arrExpr;
                    else m << " - " << (-coeff) << "*" << arrExpr;
                }
                first = false;
            };
            for (const auto& [rxnIdx, coeff] : ddeStoich.immediate[i]) {
                emitTerm("ratelaws(" + std::to_string(rxnIdx + 1) + ")", coeff);
            }
            for (std::size_t k = 0; k < lagExprs.size(); ++k) {
                for (const auto& [rxnIdx, coeff] : ddeStoich.delayed[i][k]) {
                    emitTerm("delayed_ratelaws(" + std::to_string(rxnIdx + 1) + ", " +
                             std::to_string(k + 1) + ")", coeff);
                }
            }
            if (first) m << "0";
            m << ";\n";
        }
        m << "end\n\n";
    } else {
        // ===== Nested function: calc_species_deriv =====
        m << "%% Species derivative function\n";
        m << "function Dspecies = calc_species_deriv(t, species, parameters)\n";
        m << "    expressions = calc_expressions(parameters, t);\n";
        m << "    observables = calc_observables(species, parameters);\n";
        m << "    ratelaws = calc_ratelaws(species, expressions, observables, t);\n\n";
        m << "    Dspecies = zeros(" << nSpecies << ", 1);\n\n";

        // Use stoichiometry to build derivatives
        for (const auto& entry : stoich) {
            if (fixedSpecies[entry.speciesIndex]) {
                m << "    Dspecies(" << (entry.speciesIndex + 1) << ") = 0; % fixed species\n";
            } else if (entry.rxnCoeffs.empty()) {
                // No reactions affect this species - derivative is 0
                continue;
            } else {
                m << "    Dspecies(" << (entry.speciesIndex + 1) << ") = ";
                bool first = true;
                for (const auto& [rxnIdx, coeff] : entry.rxnCoeffs) {
                    if (first) {
                        if (coeff == 1) {
                            m << "ratelaws(" << (rxnIdx + 1) << ")";
                        } else if (coeff == -1) {
                            m << "-ratelaws(" << (rxnIdx + 1) << ")";
                        } else {
                            m << coeff << "*ratelaws(" << (rxnIdx + 1) << ")";
                        }
                    } else {
                        if (coeff == 1) {
                            m << " + ratelaws(" << (rxnIdx + 1) << ")";
                        } else if (coeff == -1) {
                            m << " - ratelaws(" << (rxnIdx + 1) << ")";
                        } else if (coeff > 0) {
                            m << " + " << coeff << "*ratelaws(" << (rxnIdx + 1) << ")";
                        } else {
                            m << " - " << (-coeff) << "*ratelaws(" << (rxnIdx + 1) << ")";
                        }
                    }
                    first = false;
                }
                m << ";\n";
            }
        }

        m << "end\n\n";
    }

    const std::string bodySoFar = m.str();
    if (bodySoFar.find("bng_truthy(") != std::string::npos) {
        m << "%% NaN-falsy truthiness helper matching BNG3 Expression.cpp\n";
        m << "function val = bng_truthy(v)\n";
        m << "    val = (~isnan(v)) && (v ~= 0);\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_if(") != std::string::npos) {
        m << "%% Conditional helper for BNGL if(cond, a, b)\n";
        m << "function val = bng_if(cond, a, b)\n";
        m << "    if (~isnan(cond) && (cond ~= 0))\n";
        m << "        val = a;\n";
        m << "    else\n";
        m << "        val = b;\n";
        m << "    end\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_sat(") != std::string::npos) {
        m << "%% Scale-invariant saturation helper\n";
        m << "function val = bng_sat(vmax, km, s)\n";
        m << "    if (isnan(vmax) || isnan(km) || isnan(s))\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    if (km >= 0 && s <= 0)\n";
        m << "        val = 0; return;\n";
        m << "    end\n";
        m << "    abs_k = abs(km); abs_s = abs(s);\n";
        m << "    scale = max(abs_k, abs_s);\n";
        m << "    if (scale == 0)\n";
        m << "        val = 0; return;\n";
        m << "    end\n";
        m << "    if (abs_s >= abs_k)\n";
        m << "        if (s < 0); s_hat = -1; else; s_hat = 1; end\n";
        m << "        denom = (km / scale) + s_hat;\n";
        m << "        if (denom == 0); val = 0; else; val = vmax * (s_hat / denom); end\n";
        m << "        return;\n";
        m << "    end\n";
        m << "    if (km < 0); k_hat = -1; else; k_hat = 1; end\n";
        m << "    s_hat = s / scale; denom = k_hat + s_hat;\n";
        m << "    if (denom == 0)\n";
        m << "        val = 0;\n";
        m << "    elseif (scale <= 1)\n";
        m << "        if (abs(vmax) > 1); val = ((vmax * s) / scale) / denom;\n";
        m << "        else; val = (vmax * s_hat) / denom; end\n";
        m << "    elseif (abs(vmax) >= abs_s)\n";
        m << "        val = ((vmax / scale) * s) / denom;\n";
        m << "    else\n";
        m << "        val = (vmax * s_hat) / denom;\n";
        m << "    end\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_mm4(") != std::string::npos) {
        m << "%% Scale-invariant 4-argument Michaelis-Menten helper\n";
        m << "function val = bng_mm4(kcat, km, st, et)\n";
        m << "    if (isnan(kcat) || isnan(km) || isnan(st) || isnan(et))\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    if (st <= 0 || et <= 0)\n";
        m << "        val = 0; return;\n";
        m << "    end\n";
        m << "    if (km == 0)\n";
        m << "        val = kcat * min(st, et); return;\n";
        m << "    end\n";
        m << "    if (isinf(km) && km > 0)\n";
        m << "        if (isfinite(kcat) && isfinite(st) && isfinite(et)); val = 0; else; val = NaN; end\n";
        m << "        return;\n";
        m << "    end\n";
        m << "    if (km > 0 && (isinf(st) || isinf(et)))\n";
        m << "        val = kcat * min(st, et); return;\n";
        m << "    end\n";
        m << "    if (km < 0)\n";
        m << "        b = st - km - et; disc = b * b + 4 * st * km;\n";
        m << "        if (disc < 0); val = 0; return; end\n";
        m << "        q = sqrt(disc);\n";
        m << "        if (b >= 0); s = 0.5 * (b + q); elseif (q - b ~= 0); s = 2 * st * km / (q - b); else; s = 0; end\n";
        m << "        if (km + s ~= 0); val = kcat * et * s / (km + s); else; val = 0; end\n";
        m << "        return;\n";
        m << "    end\n";
        m << "    m_scale = max([km, st, et]);\n";
        m << "    if (m_scale == 0); val = 0; return; end\n";
        m << "    k_hat = km / m_scale; s_hat = st / m_scale; e_hat = et / m_scale;\n";
        m << "    b_hat = s_hat - k_hat - e_hat;\n";
        m << "    disc = b_hat * b_hat + 4 * s_hat * k_hat;\n";
        m << "    if (disc > 0); q_hat = sqrt(disc); else; q_hat = 0; end\n";
        m << "    sigma = s_hat + e_hat + k_hat + q_hat;\n";
        m << "    if (sigma == 0); val = 0; return; end\n";
        m << "    lo = min(st, et); hi = max(st, et);\n";
        m << "    if (hi == m_scale)\n";
        m << "        val = (2 / sigma) * (kcat * lo); return;\n";
        m << "    end\n";
        m << "    if (km <= 1 || abs(kcat) < hi)\n";
        m << "        terms = [kcat, lo, hi / km];\n";
        m << "    else\n";
        m << "        terms = [kcat / km, lo, hi];\n";
        m << "    end\n";
        m << "    [~, idx] = sort(abs(terms));\n";
        m << "    val = (2 / sigma) * ((terms(idx(1)) * terms(idx(3))) * terms(idx(2)));\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_hill(") != std::string::npos) {
        m << "%% Overflow-safe Hill helper\n";
        m << "function val = bng_hill(vmax, kh, n, s)\n";
        m << "    if (isnan(vmax) || isnan(kh) || isnan(n) || isnan(s))\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    if (s <= 0)\n";
        m << "        if (kh > 0)\n";
        m << "            if (n < 0)\n";
        m << "                val = vmax; return;\n";
        m << "            end\n";
        m << "            if (n == 0)\n";
        m << "                val = 0.5 * vmax; return;\n";
        m << "            end\n";
        m << "        end\n";
        m << "        val = 0; return;\n";
        m << "    end\n";
        m << "    if (kh > 0)\n";
        m << "        if (n == 0)\n";
        m << "            val = 0.5 * vmax; return;\n";
        m << "        end\n";
        m << "        u = n * (log(s) - log(kh));\n";
        m << "        if (isnan(u))\n";
        m << "            val = NaN; return;\n";
        m << "        end\n";
        m << "        if (u >= 0)\n";
        m << "            val = vmax / (1 + exp(-u)); return;\n";
        m << "        end\n";
        m << "        e = exp(u); val = vmax * (e / (1 + e)); return;\n";
        m << "    end\n";
        m << "    if (kh == 0)\n";
        m << "        if (n > 0)\n";
        m << "            val = vmax; return;\n";
        m << "        end\n";
        m << "        if (n == 0)\n";
        m << "            val = 0.5 * vmax; return;\n";
        m << "        end\n";
        m << "        val = 0; return;\n";
        m << "    end\n";
        m << "    sn = s ^ n; den = (kh ^ n) + sn;\n";
        m << "    if (den == 0)\n";
        m << "        val = 0;\n";
        m << "    else\n";
        m << "        val = (vmax * sn) / den;\n";
        m << "    end\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_quotient(") != std::string::npos) {
        m << "%% Truncating quotient helper matching BNG3 evaluateQuotient\n";
        m << "function val = bng_quotient(a, b)\n";
        m << "    if (~isfinite(a) || isnan(b) || b == 0)\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    if (isinf(b) || a == 0)\n";
        m << "        val = 0; return;\n";
        m << "    end\n";
        m << "    dividend = abs(a); divisor = abs(b);\n";
        m << "    q = fix(dividend / divisor);\n";
        m << "    if (isfinite(q) && q ~= 0)\n";
        m << "        if (q <= 9007199254740992)\n";
        m << "            odd = (rem(dividend, 2 * divisor) >= divisor);\n";
        m << "            rem_q = rem(q, 2);\n";
        m << "            if (odd ~= (rem_q ~= 0))\n";
        m << "                q = q - 1;\n";
        m << "            end\n";
        m << "        else\n";
        m << "            [~, exp_q] = log2(q);\n";
        m << "            shift = exp_q - 53;\n";
        m << "            step = pow2(1, shift);\n";
        m << "            if (rem(q / step, 2) ~= 0)\n";
        m << "                stride = pow2(divisor, shift);\n";
        m << "                offset = rem(dividend, 2 * stride) - 0.5 * stride;\n";
        m << "                if (offset >= 0 && offset < divisor)\n";
        m << "                    q = q - step;\n";
        m << "                end\n";
        m << "            end\n";
        m << "        end\n";
        m << "    end\n";
        m << "    if (q == 0 || ((a < 0) == (b < 0)))\n";
        m << "        val = q;\n";
        m << "    else\n";
        m << "        val = -q;\n";
        m << "    end\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_rem(") != std::string::npos) {
        m << "%% Truncating remainder helper\n";
        m << "function val = bng_rem(a, b)\n";
        m << "    if (~isfinite(a) || ~isfinite(b) || b == 0)\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    val = rem(a, b);\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_arrhenius(") != std::string::npos) {
        m << "%% Non-energy-coupled Arrhenius helper\n";
        m << "function val = bng_arrhenius(phi, ea)\n";
        m << "    if (isnan(phi))\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    val = exp(-ea);\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_mratio(") != std::string::npos) {
        m << "%% Kummer confluent hypergeometric ratio M(a+1, b+1, z) / M(a, b, z)\n";
        m << "function val = bng_mratio(a, b, z)\n";
        m << "    if (~isfinite(a) || ~isfinite(b) || ~isfinite(z))\n";
        m << "        val = NaN; return;\n";
        m << "    end\n";
        m << "    eps_tol = 1e-16; tiny = 1e-32;\n";
        m << "    f_save = tiny; c_save = tiny; d_save = 0.0; err = 1.0 + eps_tol; f = tiny;\n";
        m << "    i_odd = 0; i_even = 0;\n";
        m << "    for j = 1:1000000\n";
        m << "        if (err <= eps_tol), break; end\n";
        m << "        p = 1.0;\n";
        m << "        if (j > 1)\n";
        m << "            den = (b + (j - 2)) * (b + (j - 1));\n";
        m << "            if (den == 0.0), val = NaN; return; end\n";
        m << "            if (mod(j, 2) ~= 0)\n";
        m << "                i_odd = i_odd + 1; num = z * (a + i_odd);\n";
        m << "            else\n";
        m << "                i_even = i_even + 1; num = z * (a - (b + (i_even - 1)));\n";
        m << "            end\n";
        m << "            p = num / den;\n";
        m << "        end\n";
        m << "        d = 1.0 + p * d_save; if (abs(d) < tiny), d = tiny; end\n";
        m << "        c = 1.0 + p / c_save; if (abs(c) < tiny), c = tiny; end\n";
        m << "        d = 1.0 / d; delta = c * d; f = delta * f_save;\n";
        m << "        if (~isfinite(f)), val = NaN; return; end\n";
        m << "        err = abs(delta - 1.0);\n";
        m << "        f_save = f; c_save = c; d_save = d;\n";
        m << "    end\n";
        m << "    val = f;\n";
        m << "end\n\n";
    }
    if (bodySoFar.find("bng_tfun(") != std::string::npos) {
        m << "%% Table function interpolation helper\n";
        m << "function val = bng_tfun(xs, ys, x, is_step)\n";
        m << "    n = numel(xs);\n";
        m << "    if (n == 0), val = 0.0; return; end\n";
        m << "    if (isnan(x)), val = NaN; return; end\n";
        m << "    if (n == 1 || x < xs(1)), val = ys(1); return; end\n";
        m << "    if (x >= xs(n)), val = ys(n); return; end\n";
        m << "    idx = find(xs <= x, 1, 'last');\n";
        m << "    if (isempty(idx)), val = ys(1); return; end\n";
        m << "    if (idx >= n), val = ys(n); return; end\n";
        m << "    if (is_step || xs(idx + 1) == xs(idx) || x == xs(idx) || ys(idx) == ys(idx + 1))\n";
        m << "        val = ys(idx);\n";
        m << "    else\n";
        m << "        dx = xs(idx + 1) - xs(idx);\n";
        m << "        if isfinite(dx)\n";
        m << "            alpha = (x - xs(idx)) / dx;\n";
        m << "        else\n";
        m << "            alpha = (0.5 * x - 0.5 * xs(idx)) / (0.5 * xs(idx + 1) - 0.5 * xs(idx));\n";
        m << "        end\n";
        m << "        val = (1.0 - alpha) * ys(idx) + alpha * ys(idx + 1);\n";
        m << "    end\n";
        m << "end\n\n";
    }

    m << "end % main function\n";

    return m.str();
}

std::string MatlabWriter::convertRateToMatlab(const std::string& rate, const std::vector<std::string>& paramNames) {
    std::string result = rate;

    // Replace parameter names with expressions(i) - longer names first to avoid partial matches
    std::vector<std::pair<std::size_t, std::string>> sorted;
    for (std::size_t i = 0; i < paramNames.size(); ++i) {
        sorted.push_back({i, paramNames[i]});
    }
    // Sort by name length descending to prevent partial matches
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second.size() > b.second.size();
    });

    for (const auto& [idx, name] : sorted) {
        std::string paramRef = "expressions(" + std::to_string(idx + 1) + ")";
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

    // MATLAB uses `log` for natural logarithm and `^` for exponentiation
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
        while ((pos = result.find("**", pos)) != std::string::npos) {
            result.replace(pos, 2, "^");
            pos += 1;
        }
    }

    return result;
}

std::string MatlabWriter::writeInitSpecies(
    const ast::Model& model,
    const engine::GeneratedNetwork& network
) {
    (void)engine::collectConstantReactionDelays(model, network, "MATLAB export");
    requireNoEnergySemantics(model, "MATLAB M-file");
    compile::requireNoNativeEvents(model, "MATLAB export");
    const std::size_t nSpecies = network.species.size();
    std::ostringstream m;
    m << "function [species_init] = initialize_species( params )\n\n";
    m << "    species_init = zeros(1," << nSpecies << ");\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const auto& sp = network.species.get(i);
        m << "    species_init(" << (i + 1) << ") = " << std::setprecision(15)
          << sp.getAmount() << "; % " << sp.getSpeciesGraph().toString() << "\n";
    }
    m << "end\n";
    return m.str();
}

std::string MatlabWriter::writeBngModel(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::string& filebase
) {
    (void)engine::collectConstantReactionDelays(model, network, "MATLAB export");
    requireNoEnergySemantics(model, "MATLAB M-file");
    compile::requireNoNativeEvents(model, "MATLAB export");
    const std::string safeBase = makeMatlabFunctionName(filebase);
    const std::string className = "bngModel_" + safeBase;
    std::ostringstream m;
    m << "classdef " << className << " < bngModel\n\n";
    m << "    properties\n";
    m << "    end\n\n";
    m << "    methods\n\n";
    m << "    function obj = " << className << "\n";
    m << "        obj = obj@bngModel;\n\n";

    m << "        species_labels = { ";
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        if (i > 0) m << ", ";
        m << "'" << escapeMatlabString(network.species.get(i).getSpeciesGraph().toString()) << "'";
    }
    m << " };\n";

    const auto& params = model.getParameters().all();
    m << "        param_labels = { ";
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (i > 0) m << ", ";
        m << "'" << escapeMatlabString(params[i].getName()) << "'";
    }
    m << " };\n";

    m << "        param_defaults = [ ";
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (i > 0) m << ", ";
        m << std::setprecision(15) << params[i].getValue();
    }
    m << " ];\n";

    const auto& obs = model.getObservables();
    m << "        obs_labels = { ";
    for (std::size_t i = 0; i < obs.size(); ++i) {
        if (i > 0) m << ", ";
        m << "'" << escapeMatlabString(obs[i].getName()) << "'";
    }
    m << " };\n";

    m << "        simulators = { '" << safeBase << "' };\n\n";
    m << "        obj.Param = bngParam(param_labels,param_defaults);\n";
    m << "        obj.Obs = bngObs(obs_labels);\n";
    m << "        obj.Species = bngSpecies(species_labels,'initSpecies_" << safeBase << "');\n";
    m << "        obj.simulators = simulators;\n";
    m << "    end\n\n";
    m << "    end\n\n";
    m << "end\n";
    return m.str();
}

} // namespace bng::io
