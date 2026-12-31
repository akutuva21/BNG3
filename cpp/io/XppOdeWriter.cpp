#include "io/XppOdeWriter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ast/Expression.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/ObservableProjection.hpp"
#include "io/EnergyExportGuard.hpp"
#include "io/NetWriter.hpp"
#ifndef BNG3_HOSTED_PROFILE
#include "io/TfunReader.hpp"
#endif

namespace bng::io {

namespace {

std::string fmtNum(double v) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::setprecision(15) << v;
    return oss.str();
}

std::string speciesVar(std::size_t idx) {
    return "S" + std::to_string(idx + 1);
}

std::string renderTruncToXpp(const std::string& exprStr) {
    return "(if((" + exprStr + ")>=0)then(flr(" + exprStr + "))else(-flr(-(" + exprStr + "))))";
}

std::string renderQuotientToXpp(const std::string& a, const std::string& b) {
    return renderTruncToXpp("((" + a + ")/(" + b + "))");
}

std::string renderRemToXpp(const std::string& a, const std::string& b) {
    return "((" + a + ")-(" + b + ")*" + renderQuotientToXpp(a, b) + ")";
}

std::string renderSatToXpp(
    const std::string& vmax,
    const std::string& km,
    const std::string& s) {
    return "(if((((" + km + ")+(" + s + "))==0)|(((" + km + ")>=0)&((" + s + ")<=0)))then(0)else(((" +
           vmax + ")*(" + s + "))/((" + km + ")+(" + s + "))))";
}

std::string renderMM4ToXpp(
    const std::string& kcat,
    const std::string& km,
    const std::string& st,
    const std::string& et) {
    const std::string b = "((" + st + ")-(" + km + ")-(" + et + "))";
    const std::string disc = "((" + b + "^2)+(4*(" + st + ")*(" + km + ")))";
    const std::string q = "sqrt(max(" + disc + ",0))";
    const std::string denomPos = "((" + st + ")+(" + et + ")+(" + km + ")+" + q + ")";
    const std::string posKmRate =
        "(if(" + denomPos + "==0)then(0)else((2*(" + kcat + ")*(" + st + ")*(" + et + "))/" + denomPos + "))";
    const std::string qMinusB = "(" + q + "-" + b + ")";
    const std::string sFree =
        "(if(" + b + ">=0)then(0.5*(" + b + "+" + q + "))else("
        "if(" + qMinusB + "~=0)then((2*(" + st + ")*(" + km + "))/" + qMinusB + ")else(0)))";
    const std::string kmPlusS = "((" + km + ")+" + sFree + ")";
    const std::string negKmRate =
        "(if((" + disc + "<0)|(" + kmPlusS + "==0))then(0)else(((" + kcat + ")*(" + et + ")*" + sFree + ")/" + kmPlusS + "))";
    return "(if(((" + st + ")<=0)|((" + et + ")<=0))then(0)else("
           "if((" + km + ")>=0)then(" + posKmRate + ")else(" + negKmRate + ")))";
}

std::string renderHillToXpp(
    const std::string& vmax,
    const std::string& kh,
    const std::string& n,
    const std::string& s) {
    const std::string posKh =
        "(if((" + n + ")==0)then(0.5*(" + vmax + "))else((" + vmax + ")/(1+exp(-((" + n +
        ")*(log(" + s + ")-log(" + kh + ")))))))";
    const std::string zeroKh =
        "(if((" + n + ")>0)then(" + vmax + ")else(if((" + n + ")==0)then(0.5*(" + vmax + "))else(0)))";
    const std::string negKh =
        "(((" + vmax + ")*((" + s + ")^(" + n + ")))/(((" + kh + ")^(" + n + "))+((" + s + ")^(" + n + "))))";
    return "(if((" + s + ")<=0)then(0)else(if((" + kh + ")>0)then(" + posKh + ")else(if((" +
           kh + ")==0)then(" + zeroKh + ")else(" + negKh + "))))";
}

std::string renderTfunToXpp(
    const std::string& argStr,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::string& method) {
    if (x.size() == 1) {
        return fmtNum(y.front());
    }
    const bool isStep = (method == "step");
    std::string acc = fmtNum(y.back());
    for (std::size_t idx = x.size() - 1; idx > 0; --idx) {
        const std::size_t left = idx - 1;
        const std::size_t right = idx;
        if (x[right] <= x[left]) {
            // Duplicate x-knot: skip zero-width interval to preserve right-continuity
            // matching Expression::interpolateTable (std::upper_bound).
            continue;
        }
        std::string segment;
        if (isStep || y[left] == y[right]) {
            segment = fmtNum(y[left]);
        } else {
            const double dy = y[right] - y[left];
            const double dx = x[right] - x[left];
            segment = "(" + fmtNum(y[left]) + "+(" + fmtNum(dy) + ")*((" + argStr +
                      "-(" + fmtNum(x[left]) + "))/" + fmtNum(dx) + "))";
        }
        acc = "(if(" + argStr + "<" + fmtNum(x[right]) + ")then(" + segment +
              ")else(" + acc + "))";
    }
    return "(if(" + argStr + "<" + fmtNum(x.front()) + ")then(" + fmtNum(y.front()) +
           ")else(" + acc + "))";
}

std::string renderExprToXpp(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::unordered_map<std::string, const ast::Function*>& funcMap,
    const std::unordered_set<std::string>& localArgs,
    const std::filesystem::path& modelSourcePath,
    std::set<std::string>& usedObservables,
    std::set<std::string>& usedFunctions,
    bool& timeDependent,
    int depth = 0) {
    using Kind = ast::ExpressionKind;
    auto recurse = [&](const ast::Expression& sub,
                       const std::unordered_set<std::string>& args,
                       int nextDepth) {
        return renderExprToXpp(
            sub, paramIndex, obsIndex, funcMap, args, modelSourcePath,
            usedObservables, usedFunctions, timeDependent, nextDepth);
    };
    switch (expr.kind()) {
        case Kind::Number:
            return fmtNum(expr.numberValue());
        case Kind::Identifier: {
            const auto& name = expr.name();
            if (name.rfind("__bng_sp_", 0) == 0) {
                const std::size_t idx = std::stoull(name.substr(9));
                return speciesVar(idx);
            }
            if (localArgs.count(name) != 0) {
                return name;
            }
            if (obsIndex.count(name) != 0) {
                usedObservables.insert(name);
                return name;
            }
            if (paramIndex.count(name) != 0) {
                return name;
            }
            if (auto it = funcMap.find(name); it != funcMap.end() &&
                it->second->getArgs().empty() && depth < 32) {
                return "(" + recurse(it->second->getExpression(), {}, depth + 1) + ")";
            }
            if (name == "time" || name == "t") {
                timeDependent = true;
                return "t";
            }
            if (name == "_pi" || name == "pi" || name == "_PI") return "pi";
            if (name == "_e" || name == "e") return "exp(1)";
            return name;
        }
        case Kind::Unary: {
            const auto arg = recurse(expr.args().front(), localArgs, depth);
            if (expr.name() == "-" || expr.name() == "+") {
                return "(" + expr.name() + arg + ")";
            }
            if (expr.name() == "!" || expr.name() == "~") {
                return "(if(" + arg + "==0)then(1)else(0))";
            }
            return arg;
        }
        case Kind::Binary: {
            const auto lhs = recurse(expr.args()[0], localArgs, depth);
            const auto rhs = recurse(expr.args()[1], localArgs, depth);
            const auto& op = expr.name();
            if (op == "^" || op == "**") {
                return "(" + lhs + "^" + rhs + ")";
            }
            if (op == "%") {
                return renderRemToXpp(lhs, rhs);
            }
            if (op == "!=" || op == "~=") {
                return "(if(" + lhs + "~=" + rhs + ")then(1)else(0))";
            }
            if (op == "&&") {
                return "(if((" + lhs + "~=0)&(" + rhs + "~=0))then(1)else(0))";
            }
            if (op == "||") {
                return "(if((" + lhs + "~=0)|(" + rhs + "~=0))then(1)else(0))";
            }
            if (op == "^^") {
                return "(if(((" + lhs + "~=0)&(" + rhs + "==0))|((" + lhs +
                       "==0)&(" + rhs + "~=0)))then(1)else(0))";
            }
            if (op == "==" || op == "<" || op == "<=" || op == ">" || op == ">=") {
                return "(if(" + lhs + op + rhs + ")then(1)else(0))";
            }
            return "(" + lhs + op + rhs + ")";
        }
        case Kind::Function: {
            const auto& fname = expr.name();
            const std::string lower = detail::toLowerAscii(fname);
            std::vector<std::string> renderedArgs;
            renderedArgs.reserve(expr.args().size());
            for (const auto& a : expr.args()) {
                renderedArgs.push_back(recurse(a, localArgs, depth));
            }
            auto joinArgs = [&]() {
                std::string s;
                for (std::size_t i = 0; i < renderedArgs.size(); ++i) {
                    if (i > 0) s += ",";
                    s += renderedArgs[i];
                }
                return s;
            };
            if (lower == "ln") return "log(" + joinArgs() + ")";
            if (lower == "log2" && renderedArgs.size() == 1) {
                return "(log(" + renderedArgs[0] + ")/log(2))";
            }
            if (lower == "log10" && renderedArgs.size() == 1) {
                return "log10(" + renderedArgs[0] + ")";
            }
            if (lower == "floor" && renderedArgs.size() == 1) {
                return "flr(" + renderedArgs[0] + ")";
            }
            if ((lower == "ceil" || lower == "ceiling") && renderedArgs.size() == 1) {
                return "(-flr(-(" + renderedArgs[0] + ")))";
            }
            if (lower == "fabs" && renderedArgs.size() == 1) {
                return "abs(" + renderedArgs[0] + ")";
            }
            if (lower == "rint" && renderedArgs.size() == 1) {
                return "flr((" + renderedArgs[0] + ")+0.5)";
            }
            if (lower == "pow" && renderedArgs.size() == 2) {
                return "((" + renderedArgs[0] + ")^(" + renderedArgs[1] + "))";
            }
            if (lower == "if" && renderedArgs.size() == 3) {
                return "(if(" + renderedArgs[0] + "~=0)then(" + renderedArgs[1] +
                       ")else(" + renderedArgs[2] + "))";
            }
            if ((lower == "min" || lower == "max") && !renderedArgs.empty()) {
                std::string acc = renderedArgs[0];
                for (std::size_t i = 1; i < renderedArgs.size(); ++i) {
                    acc = lower + "(" + acc + "," + renderedArgs[i] + ")";
                }
                return acc;
            }
            if (lower == "sum") {
                if (renderedArgs.empty()) return "0";
                std::string acc = "(" + renderedArgs[0];
                for (std::size_t i = 1; i < renderedArgs.size(); ++i) {
                    acc += "+" + renderedArgs[i];
                }
                return acc + ")";
            }
            if (lower == "avg" && !renderedArgs.empty()) {
                if (renderedArgs.size() == 1) return renderedArgs[0];
                std::string acc = "((" + renderedArgs[0];
                for (std::size_t i = 1; i < renderedArgs.size(); ++i) {
                    acc += "+" + renderedArgs[i];
                }
                return acc + ")/" + std::to_string(renderedArgs.size()) + ")";
            }
            if (lower == "quotient" && renderedArgs.size() == 2) {
                return renderQuotientToXpp(renderedArgs[0], renderedArgs[1]);
            }
            if (lower == "rem" && renderedArgs.size() == 2) {
                return renderRemToXpp(renderedArgs[0], renderedArgs[1]);
            }
            if (lower == "asinh" && renderedArgs.size() == 1) {
                return "(sign(" + renderedArgs[0] + ")*log(abs(" + renderedArgs[0] +
                       ")+sqrt(((" + renderedArgs[0] + ")^2)+1)))";
            }
            if (lower == "acosh" && renderedArgs.size() == 1) {
                return "log((" + renderedArgs[0] + ")+sqrt(((" + renderedArgs[0] + ")^2)-1))";
            }
            if (lower == "atanh" && renderedArgs.size() == 1) {
                return "(0.5*log((1+(" + renderedArgs[0] + "))/(1-(" + renderedArgs[0] + "))))";
            }
            if ((lower == "sat" || lower == "mm") && renderedArgs.size() == 3) {
                return renderSatToXpp(renderedArgs[0], renderedArgs[1], renderedArgs[2]);
            }
            if (lower == "mm" && renderedArgs.size() == 4) {
                return renderMM4ToXpp(renderedArgs[0], renderedArgs[1], renderedArgs[2], renderedArgs[3]);
            }
            if (lower == "hill" && renderedArgs.size() == 4) {
                return renderHillToXpp(renderedArgs[0], renderedArgs[1], renderedArgs[2], renderedArgs[3]);
            }
            if (lower == "delay") {
                throw std::runtime_error("XPP ODE export does not support delay() expressions");
            }
            if (lower == "rateof") {
                throw std::runtime_error("XPP ODE export does not support rateOf() expressions");
            }
            if (lower == "functionproduct" && renderedArgs.size() == 2) {
                return "((" + renderedArgs[0] + ")*(" + renderedArgs[1] + "))";
            }
            if (lower == "arrhenius" && renderedArgs.size() == 2) {
                return "exp(-(" + renderedArgs[1] + "))";
            }
            if (lower == "sin" || lower == "cos" || lower == "tan" ||
                lower == "asin" || lower == "acos" || lower == "atan" ||
                lower == "atan2" || lower == "sinh" || lower == "cosh" ||
                lower == "tanh" || lower == "exp" || lower == "log" ||
                lower == "sqrt" || lower == "abs" ||
                lower == "heav" || lower == "sign" ||
                lower == "erf" || lower == "erfc") {
                return lower + "(" + joinArgs() + ")";
            }
            if (auto it = funcMap.find(fname); it != funcMap.end()) {
                const auto* fn = it->second;
                if (fn->getArgs().empty() && depth < 32) {
                    // Inline nullary functions directly since XPP has no 0-arg user functions
                    return "(" + recurse(fn->getExpression(), {}, depth + 1) + ")";
                }
                usedFunctions.insert(fname);
                return fname + "(" + joinArgs() + ")";
            }
            if (renderedArgs.empty() && obsIndex.count(fname) != 0) {
                usedObservables.insert(fname);
                return fname;
            }
            throw std::runtime_error("XPP ODE export does not support function '" + fname + "'");
        }
        case Kind::ObservableRef: {
            const auto& name = expr.name();
            const bool shadowedByObs = expr.args().empty() && obsIndex.count(name) != 0;
            if (!shadowedByObs) {
                if (auto it = funcMap.find(name); it != funcMap.end()) {
                    const auto* fn = it->second;
                    if (fn->getArgs().empty() && expr.args().empty() && depth < 32) {
                        return "(" + recurse(fn->getExpression(), {}, depth + 1) + ")";
                    }
                    if (!fn->getArgs().empty()) {
                        std::string joined;
                        for (std::size_t i = 0; i < expr.args().size(); ++i) {
                            if (i > 0) joined += ",";
                            joined += recurse(expr.args()[i], localArgs, depth);
                        }
                        usedFunctions.insert(name);
                        return name + "(" + joined + ")";
                    }
                }
            }
            usedObservables.insert(name);
            return name;
        }
        case Kind::TableFunction: {
#ifdef BNG3_HOSTED_PROFILE
            if (expr.tableXValues().empty() && !expr.tableFilePath().empty()) {
                throw std::runtime_error(
                    "HOST_FS_UNSUPPORTED: XppOdeWriter cannot load file-backed tfun('" +
                    expr.tableFilePath() + "') in hosted profile");
            }
            const auto& x = expr.tableXValues();
            const auto& y = expr.tableYValues();
#else
            std::vector<double> x = expr.tableXValues();
            std::vector<double> y = expr.tableYValues();
            if (x.empty() && !expr.tableFilePath().empty()) {
                const auto table = TfunReader::readForModel(
                    expr.tableFilePath(), modelSourcePath);
                x = table.times;
                y = table.values;
            }
#endif
            if (x.empty() || x.size() != y.size() || expr.args().empty()) {
                return "0";
            }
            const std::string argStr = recurse(expr.args().front(), localArgs, depth);
            return renderTfunToXpp(argStr, x, y, expr.tableMethod());
        }
    }
    return "0";
}

} // namespace

std::string XppOdeWriter::write(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const XppOdeOptions& options) {
    requireNoEnergySemantics(model, "XPP ODE export");
    compile::requireNoNativeEvents(model, "XPP ODE export");
    const compile::CompiledModel compiled(model);
    const engine::ObservableProjection projection(compiled);

    const std::string modelName = !options.modelName.empty()
        ? options.modelName
        : (!model.getModelName().empty() ? model.getModelName() : "model");

    const std::size_t nSpecies = network.species.size();
    std::unordered_map<std::string, std::size_t> paramIndex;
    const auto& params = model.getParameters().all();
    for (std::size_t i = 0; i < params.size(); ++i) {
        paramIndex[params[i].getName()] = i;
    }

    std::unordered_map<std::string, std::size_t> obsIndex;
    for (std::size_t i = 0; i < projection.size(); ++i) {
        obsIndex[projection.name(i)] = i;
    }

    std::unordered_map<std::string, const ast::Function*> funcMap;
    for (const auto& fn : model.getFunctions()) {
        funcMap[fn.getName()] = &fn;
    }

    std::set<std::string> usedObservables;
    std::set<std::string> usedFunctions;
    bool timeDependent = false;
    const std::filesystem::path& modelSourcePath = model.getSourcePath();

    struct RhsTerm {
        double coeff = 0.0;
        std::string velocity;
    };
    std::vector<std::vector<RhsTerm>> rhsTerms(nSpecies);

    for (const auto& rxn : network.reactions.all()) {
        if (rxn.getDelayExpression().has_value()) {
            throw std::runtime_error("XPP ODE export does not support delayed reactions");
        }
        const bool absoluteFlux = compile::isAbsoluteFluxReaction(model, rxn);
        const bool totalRate =
            rxn.isTotalRate() ||
            compile::isTotalRateReaction(model, rxn.getOriginRuleName()) ||
            absoluteFlux;
        double factor = totalRate ? 1.0 : rxn.getFactor();
        std::optional<ast::Expression> dynUnitExpr;
        if (!totalRate && !network.ratesIncludeUnitConversion) {
            dynUnitExpr = NetWriter::dynamicUnitConversionExpression(rxn, model, network);
            if (!dynUnitExpr.has_value()) {
                if (auto unitFactor = NetWriter::computeUnitConversionFactor(rxn, model, network);
                    unitFactor.has_value()) {
                    factor *= *unitFactor;
                }
            }
        }

        // Net stoichiometry map
        std::map<std::size_t, double> netStoich;
        for (const auto idx : rxn.getReactants()) {
            netStoich[idx] -= 1.0;
        }
        for (const auto idx : rxn.getProducts()) {
            netStoich[idx] += 1.0;
        }

        std::string rateStr;
        if (rxn.getRateExpression().has_value()) {
            bool consumedReactants = false;
            const ast::Expression expanded = detail::expandTopLevelRateExpression(
                *rxn.getRateExpression(), rxn, model.getFunctions(),
                paramIndex, obsIndex, consumedReactants);
            rateStr = renderExprToXpp(
                expanded, paramIndex, obsIndex, funcMap, {}, modelSourcePath,
                usedObservables, usedFunctions, timeDependent);
            if (!consumedReactants && !absoluteFlux && !rxn.getReactants().empty()) {
                std::ostringstream vel;
                vel << "(" << rateStr << ")";
                for (const auto rIdx : rxn.getReactants()) {
                    vel << "*" << speciesVar(rIdx);
                }
                rateStr = vel.str();
            }
        } else {
            std::string cleanRate = rxn.getRateLaw();
            if (const auto localPos = cleanRate.find("|local:"); localPos != std::string::npos) {
                cleanRate = cleanRate.substr(0, localPos);
            }
            double leading = 1.0;
            if (auto parsed = detail::parseRateLawExpression(cleanRate, leading);
                parsed.has_value()) {
                bool consumedReactants = false;
                const ast::Expression expanded = detail::expandTopLevelRateExpression(
                    *parsed, rxn, model.getFunctions(),
                    paramIndex, obsIndex, consumedReactants);
                rateStr = renderExprToXpp(
                    expanded, paramIndex, obsIndex, funcMap, {}, modelSourcePath,
                    usedObservables, usedFunctions, timeDependent);
                factor *= leading;
                if (!consumedReactants && !absoluteFlux && !rxn.getReactants().empty()) {
                    std::ostringstream vel;
                    vel << "(" << rateStr << ")";
                    for (const auto rIdx : rxn.getReactants()) {
                        vel << "*" << speciesVar(rIdx);
                    }
                    rateStr = vel.str();
                }
            } else {
                rateStr = cleanRate;
                if (!absoluteFlux && !rxn.getReactants().empty()) {
                    std::ostringstream vel;
                    vel << "(" << rateStr << ")";
                    for (const auto rIdx : rxn.getReactants()) {
                        vel << "*" << speciesVar(rIdx);
                    }
                    rateStr = vel.str();
                }
            }
        }

        if (dynUnitExpr.has_value()) {
            const std::string dynUnitStr = renderExprToXpp(
                *dynUnitExpr, paramIndex, obsIndex, funcMap, {}, modelSourcePath,
                usedObservables, usedFunctions, timeDependent);
            rateStr = "(" + rateStr + ")*(" + dynUnitStr + ")";
        }

        for (const auto& [spIdx, stoich] : netStoich) {
            if (spIdx >= nSpecies) continue;
            if (network.species.get(spIdx).isConstant()) continue; // fixed ($) species: dS/dt = 0
            const double coeff = stoich * factor;
            if (coeff != 0.0) {
                rhsTerms[spIdx].push_back(RhsTerm{coeff, rateStr});
            }
        }
    }

    // Separate constant parameters from time-dependent parameters before collecting
    // functions/observables so dynamic parameter expressions are preserved rather than
    // frozen at t = 0.
    std::vector<const ast::Parameter*> staticParams;
    std::vector<std::pair<std::string, std::string>> dynamicParamDefs;
    for (const auto& param : params) {
        if (model.getParameters().isTimeDependent(param.getName())) {
            const std::string rhs = renderExprToXpp(
                param.getExpression(), paramIndex, obsIndex, funcMap, {},
                modelSourcePath, usedObservables, usedFunctions, timeDependent);
            dynamicParamDefs.emplace_back(param.getName(), rhs);
        } else {
            staticParams.push_back(&param);
        }
    }

    // Transitively collect functions/observables referenced inside multi-arg functions
    // and emit definitions in topological order (callees before callers).
    std::set<std::string> visitedFns;
    std::vector<std::string> fnQueue(usedFunctions.begin(), usedFunctions.end());
    std::map<std::string, std::string> renderedFunctionBodies;
    std::map<std::string, std::set<std::string>> fnDeps;
    while (!fnQueue.empty()) {
        const std::string fname = fnQueue.back();
        fnQueue.pop_back();
        if (!visitedFns.insert(fname).second) continue;
        auto it = funcMap.find(fname);
        if (it == funcMap.end() || it->second->getArgs().empty()) continue;
        std::unordered_set<std::string> localArgs(it->second->getArgs().begin(), it->second->getArgs().end());
        std::set<std::string> nestedFns;
        const std::string body = renderExprToXpp(
            it->second->getExpression(), paramIndex, obsIndex, funcMap, localArgs,
            modelSourcePath, usedObservables, nestedFns, timeDependent);
        renderedFunctionBodies[fname] = body;
        fnDeps[fname] = nestedFns;
        for (const auto& nf : nestedFns) {
            if (visitedFns.count(nf) == 0) fnQueue.push_back(nf);
        }
    }
    std::vector<std::string> emittedFunctions;
    std::set<std::string> topoDone;
    std::set<std::string> topoVisiting;
    auto visitTopo = [&](auto& self, const std::string& fname) -> void {
        if (topoDone.count(fname) != 0 || topoVisiting.count(fname) != 0) return;
        topoVisiting.insert(fname);
        if (auto depIt = fnDeps.find(fname); depIt != fnDeps.end()) {
            for (const auto& dep : depIt->second) {
                if (renderedFunctionBodies.count(dep) != 0) {
                    self(self, dep);
                }
            }
        }
        topoVisiting.erase(fname);
        topoDone.insert(fname);
        emittedFunctions.push_back(fname);
    };
    for (const auto& [fname, _] : renderedFunctionBodies) {
        visitTopo(visitTopo, fname);
    }

    // Build observable definitions for any referenced observable
    std::vector<std::string> obsDefs;
    if (!usedObservables.empty()) {
        std::vector<std::map<std::size_t, int>> obsWeights(projection.size());
        for (std::size_t s = 0; s < nSpecies; ++s) {
            const auto& sp = network.species.get(s);
            const auto weights = projection.weights(sp.getSpeciesGraph().getGraph(), sp.getCompartment());
            for (std::size_t o = 0; o < weights.size(); ++o) {
                if (weights[o] != 0) obsWeights[o][s] = weights[o];
            }
        }
        for (const auto& obsName : usedObservables) {
            auto it = obsIndex.find(obsName);
            if (it == obsIndex.end()) continue;
            const auto& wmap = obsWeights[it->second];
            std::ostringstream rhs;
            if (wmap.empty()) {
                rhs << "0";
            } else {
                bool first = true;
                for (const auto& [spIdx, w] : wmap) {
                    if (!first) rhs << "+";
                    first = false;
                    if (w == 1) rhs << speciesVar(spIdx);
                    else rhs << w << "*" << speciesVar(spIdx);
                }
            }
            obsDefs.push_back(obsName + "=" + rhs.str());
        }
    }

    std::ostringstream ode;
    ode << "# " << modelName << ".ode\n";
    ode << "# ODE system exported by BioNetGen 3 (XPPAUT format)\n";
    if (timeDependent) {
        ode << "# Note: time-dependent expressions reference XPP independent variable t.\n";
    }
    ode << "#\n";
    ode << "# ---- Species legend ----\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const auto& sp = network.species.get(i);
        ode << "#   " << speciesVar(i) << " = " << sp.canonicalName();
        if (sp.isConstant()) ode << " (fixed)";
        ode << "\n";
    }
    ode << "\n";

    ode << "# ---- Parameters ----\n";
    if (staticParams.empty()) {
        ode << "# (no named parameters)\n";
    } else {
        for (const auto* param : staticParams) {
            double val = 0.0;
            try {
                val = model.getParameters().evaluate(param->getName(), 0.0);
            } catch (...) {
                val = param->getValue();
            }
            ode << "par " << param->getName() << "=" << fmtNum(val) << "\n";
        }
    }
    ode << "\n";

    if (!obsDefs.empty()) {
        ode << "# ---- Observables ----\n";
        for (const auto& def : obsDefs) {
            ode << def << "\n";
        }
        ode << "\n";
    }

    if (!emittedFunctions.empty()) {
        ode << "# ---- Functions ----\n";
        for (const auto& fname : emittedFunctions) {
            const auto* fn = funcMap.at(fname);
            ode << fname << "(";
            for (std::size_t i = 0; i < fn->getArgs().size(); ++i) {
                if (i > 0) ode << ",";
                ode << fn->getArgs()[i];
            }
            ode << ")=" << renderedFunctionBodies.at(fname) << "\n";
        }
        ode << "\n";
    }

    if (!dynamicParamDefs.empty()) {
        ode << "# ---- Dynamic parameters ----\n";
        for (const auto& [name, rhs] : dynamicParamDefs) {
            ode << name << "=" << rhs << "\n";
        }
        ode << "\n";
    }

    ode << "# ---- Initial conditions ----\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        ode << "init " << speciesVar(i) << "=" << fmtNum(network.species.get(i).getAmount()) << "\n";
    }
    ode << "\n";

    ode << "# ---- ODEs ----\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        ode << "d" << speciesVar(i) << "/dt=";
        const auto& terms = rhsTerms[i];
        if (terms.empty()) {
            ode << "0\n";
            continue;
        }
        std::string line;
        for (const auto& term : terms) {
            const double mag = std::abs(term.coeff);
            const char sign = term.coeff < 0.0 ? '-' : '+';
            line.push_back(sign);
            if (std::abs(mag - 1.0) > 1e-12) {
                line += fmtNum(mag) + "*";
            }
            line += "(" + term.velocity + ")";
        }
        if (!line.empty() && line.front() == '+') {
            line.erase(line.begin());
        }
        ode << line << "\n";
    }
    ode << "\n";
    ode << "done\n";

    return ode.str();
}

} // namespace bng::io
