#include "PlaSimulator.hpp"
#include "DelayedSemanticsGuard.hpp"
#include "NetworkGenerator.hpp"
#include "ObservableProjection.hpp"
#include "OdeIntegrator.hpp"
#include "ast/Model.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "ast/ModelFunctionEvaluator.hpp"
#include "parser/ParseBngl.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/CompiledRateLaw.hpp"
#include "compile/TotalRate.hpp"
#include "compile/UnitAnalysis.hpp"
#include "io/NetWriter.hpp"
#include "io/TfunReader.hpp"

namespace bng::engine {

namespace {

bool isResultFunction(const std::string& name) {
    return !name.empty() && name.front() != '_' &&
           name.rfind("__assign_rule__", 0) != 0 &&
           name.rfind("__rate_rule_in_", 0) != 0 &&
           name.rfind("__rate_rule_out_", 0) != 0 &&
           name.rfind("__rate_rule__", 0) != 0 &&
           name.rfind("__rate_rule_pos__", 0) != 0 &&
           name.rfind("__rate_rule_neg__", 0) != 0;
}

double evaluateRateString(const std::string& rateStr,
                          const std::function<double(const std::string&)>& resolve) {
    return bng::compile::evaluateRateString(rateStr, resolve);
}

std::string stripPlaLocalTag(std::string rateLaw) {
    const auto localPos = rateLaw.find("|local:");
    if (localPos != std::string::npos) {
        rateLaw.erase(localPos);
    }
    return rateLaw;
}

bool exprContainsUnsupportedPlaTypedRateLaw(const ast::Expression& expr) {
    if (expr.kind() == ast::ExpressionKind::Function) {
        std::string lo = expr.name();
        std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        if (lo == "sat" || lo == "mm" || lo == "hill") {
            return true;
        }
    }
    for (const auto& arg : expr.args()) {
        if (exprContainsUnsupportedPlaTypedRateLaw(arg)) {
            return true;
        }
    }
    return false;
}

std::filesystem::path resolveConfinedPlaTfunPath(
    const std::string& rawPathStr,
    const std::filesystem::path& sourceDir) {
    if (rawPathStr.empty()) {
        throw std::runtime_error("PLA tfun: input path must not be empty");
    }
    const std::filesystem::path rawPath(rawPathStr);
    if (sourceDir.empty()) {
        return rawPath;
    }
    std::error_code baseEc;
    auto canonicalBase = std::filesystem::weakly_canonical(sourceDir, baseEc);
    if (baseEc || canonicalBase.empty()) {
        canonicalBase = std::filesystem::absolute(sourceDir, baseEc).lexically_normal();
    }
    const std::filesystem::path combined = rawPath.is_absolute()
        ? rawPath.lexically_normal()
        : (canonicalBase / rawPath).lexically_normal();
    const auto isValidRel = [](const std::filesystem::path& rel) {
        if (rel.empty() || rel.is_absolute()) return false;
        const auto first = *rel.begin();
        return first != ".." && first != ".";
    };
    const auto lexRel = combined.lexically_relative(canonicalBase);
    if (!isValidRel(lexRel)) {
        throw std::runtime_error(
            "PLA tfun: input path '" + rawPathStr +
            "' escapes model directory '" + sourceDir.string() + "'");
    }
    std::filesystem::path probe = canonicalBase;
    for (const auto& part : lexRel) {
        probe /= part;
        int hops = 0;
        for (; hops < 16; ++hops) {
            std::error_code symEc;
            const auto st = std::filesystem::symlink_status(probe, symEc);
            if (symEc || !std::filesystem::is_symlink(st)) break;
            auto linkTarget = std::filesystem::read_symlink(probe, symEc);
            if (symEc) {
                throw std::runtime_error(
                    "PLA tfun: input path '" + rawPathStr +
                    "' contains unreadable symlink inside '" + sourceDir.string() + "'");
            }
            if (!linkTarget.is_absolute()) {
                linkTarget = probe.parent_path() / linkTarget;
            }
            std::error_code targetEc;
            auto resolvedLink = std::filesystem::weakly_canonical(linkTarget, targetEc);
            if (targetEc || resolvedLink.empty()) {
                resolvedLink = linkTarget.lexically_normal();
            }
            const auto linkRel = resolvedLink.lexically_relative(canonicalBase);
            if (linkRel.empty() || linkRel.is_absolute() || *linkRel.begin() == "..") {
                throw std::runtime_error(
                    "PLA tfun: input path '" + rawPathStr +
                    "' escapes model directory '" + sourceDir.string() + "' via symlink");
            }
            probe = resolvedLink;
        }
        if (hops == 16) {
            throw std::runtime_error(
                "PLA tfun: input path '" + rawPathStr + "' exceeds symlink depth limit");
        }
    }
    std::error_code targetEc;
    auto canonicalTarget = std::filesystem::weakly_canonical(combined, targetEc);
    if (!targetEc && !canonicalTarget.empty()) {
        const auto canonRel = canonicalTarget.lexically_relative(canonicalBase);
        if (!isValidRel(canonRel)) {
            throw std::runtime_error(
                "PLA tfun: input path '" + rawPathStr +
                "' escapes model directory '" + sourceDir.string() + "' via symlink");
        }
    }
    return combined;
}

bool isUnsupportedPlaTypedRateLaw(const std::string& rawRateLaw) {
    std::string work = rawRateLaw;
    const auto first = work.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    work = work.substr(first);
    while (true) {
        char* endPtr = nullptr;
        const double val = std::strtod(work.c_str(), &endPtr);
        if (endPtr == work.c_str() || !std::isfinite(val)) break;
        const char* p = endPtr;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p != '*') break;
        ++p;
        while (*p == ' ' || *p == '\t') ++p;
        work = std::string(p);
    }
    std::string lower = std::move(work);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    auto hasWordPrefix = [&](const std::string& kw) {
        if (lower.rfind(kw, 0) != 0) return false;
        if (lower.size() == kw.size()) return true;
        const char nextC = lower[kw.size()];
        return nextC == ' ' || nextC == '\t' || nextC == '\r' || nextC == '\n' || nextC == '(';
    };
    return hasWordPrefix("sat") || hasWordPrefix("mm") || hasWordPrefix("hill");
}

bool plaExprDependsOnTimeImpl(const ast::Expression& expression,
                              const ast::Model& model,
                              bool tIsUserSymbol) {
    switch (expression.kind()) {
        case ast::ExpressionKind::Number:
            return false;
        case ast::ExpressionKind::Identifier: {
            const auto& name = expression.name();
            if (model.getParameters().contains(name)) {
                return model.getParameters().isTimeDependent(name);
            }
            if (name == "t" && tIsUserSymbol) {
                return false;
            }
            return name == "time" || name == "t";
        }
        case ast::ExpressionKind::Function: {
            const auto& name = expression.name();
            if ((name == "time" || (name == "t" && !tIsUserSymbol)) &&
                expression.args().empty()) {
                return true;
            }
            if ((name == "TFUN" || name == "tfun") && expression.args().size() == 1) {
                return true;
            }
            [[fallthrough]];
        }
        case ast::ExpressionKind::Unary:
        case ast::ExpressionKind::Binary:
        case ast::ExpressionKind::ObservableRef:
        case ast::ExpressionKind::TableFunction:
            return std::any_of(
                expression.args().begin(), expression.args().end(),
                [&](const auto& child) {
                    return plaExprDependsOnTimeImpl(child, model, tIsUserSymbol);
                });
    }
    return false;
}

bool plaExprDependsOnTime(const ast::Expression& expression,
                          const ast::Model& model,
                          const ast::ModelFunctionEvaluator& fnEval,
                          bool tIsUserSymbol) {
    try {
        return plaExprDependsOnTimeImpl(fnEval.expandFunctions(expression), model, tIsUserSymbol);
    } catch (const std::exception&) {
        return plaExprDependsOnTimeImpl(expression, model, tIsUserSymbol);
    }
}

bool plaExprUsesObservableImpl(const ast::Expression& expression,
                               const std::unordered_set<std::string>& obsNames) {
    switch (expression.kind()) {
        case ast::ExpressionKind::Number:
            return false;
        case ast::ExpressionKind::Identifier:
        case ast::ExpressionKind::ObservableRef:
            if (obsNames.find(expression.name()) != obsNames.end()) {
                return true;
            }
            return std::any_of(
                expression.args().begin(), expression.args().end(),
                [&](const auto& child) {
                    return plaExprUsesObservableImpl(child, obsNames);
                });
        case ast::ExpressionKind::Function:
            if (expression.args().empty() &&
                obsNames.find(expression.name()) != obsNames.end()) {
                return true;
            }
            [[fallthrough]];
        case ast::ExpressionKind::Unary:
        case ast::ExpressionKind::Binary:
        case ast::ExpressionKind::TableFunction:
            return std::any_of(
                expression.args().begin(), expression.args().end(),
                [&](const auto& child) {
                    return plaExprUsesObservableImpl(child, obsNames);
                });
    }
    return false;
}

ast::Expression materializePlaTfunExpression(const ast::Expression& expr,
                                             const std::filesystem::path& sourceDir) {
    switch (expr.kind()) {
        case ast::ExpressionKind::Number:
        case ast::ExpressionKind::Identifier:
            return expr;
        case ast::ExpressionKind::Unary:
            return ast::Expression::unary(
                expr.name(), materializePlaTfunExpression(expr.args().front(), sourceDir));
        case ast::ExpressionKind::Binary:
            return ast::Expression::binary(
                expr.name(),
                materializePlaTfunExpression(expr.args()[0], sourceDir),
                materializePlaTfunExpression(expr.args()[1], sourceDir));
        case ast::ExpressionKind::Function: {
            std::vector<ast::Expression> args;
            args.reserve(expr.args().size());
            for (const auto& arg : expr.args()) {
                args.push_back(materializePlaTfunExpression(arg, sourceDir));
            }
            return ast::Expression::function(expr.name(), std::move(args));
        }
        case ast::ExpressionKind::ObservableRef: {
            std::vector<ast::Expression> args;
            args.reserve(expr.args().size());
            for (const auto& arg : expr.args()) {
                args.push_back(materializePlaTfunExpression(arg, sourceDir));
            }
            return ast::Expression::observableRef(expr.name(), std::move(args));
        }
        case ast::ExpressionKind::TableFunction: {
            if (expr.args().size() != 1) {
                throw std::runtime_error("TFUN expression must have one counter expression");
            }
            auto counter = materializePlaTfunExpression(expr.args().front(), sourceDir);
            if (!expr.tableFilePath().empty()) {
                const std::filesystem::path resolvedPath =
                    resolveConfinedPlaTfunPath(expr.tableFilePath(), sourceDir);
                auto table = bng::io::TfunReader::read(resolvedPath.string());
                return ast::Expression::tableFunction(
                    std::move(table.times),
                    std::move(table.values),
                    std::string(),
                    std::move(counter),
                    expr.tableMethod());
            }
            return ast::Expression::tableFunction(
                expr.tableXValues(),
                expr.tableYValues(),
                std::string(),
                std::move(counter),
                expr.tableMethod());
        }
    }
    return expr;
}

std::vector<RxnClass> classifyReactionsForTau(const std::vector<double>& a,
                                              double tau,
                                              const PlaConfig& config) {
    std::vector<RxnClass> classes(a.size(), RxnClass::ExactStochastic);
    for (std::size_t r = 0; r < a.size(); ++r) {
        const double expectedFirings = a[r] * tau;
        if (std::isinf(expectedFirings) && expectedFirings > 0.0) {
            classes[r] = RxnClass::Deterministic;
        } else if (!std::isfinite(expectedFirings) || expectedFirings <= 0.0) {
            classes[r] = RxnClass::ExactStochastic;
        } else if (std::sqrt(expectedFirings) > config.gg1) {
            classes[r] = RxnClass::Deterministic;
        } else if (expectedFirings > config.gg1) {
            classes[r] = RxnClass::Langevin;
        } else if (expectedFirings > config.apx1) {
            classes[r] = RxnClass::Poisson;
        } else {
            classes[r] = RxnClass::ExactStochastic;
        }
    }
    return classes;
}

std::vector<double> plaOutputTimes(const OdeOptions& opts) {
    if (!std::isfinite(opts.tStart) || !std::isfinite(opts.tEnd)) {
        throw std::runtime_error("t_start and t_end must be finite");
    }
    if (opts.tEnd < opts.tStart) {
        throw std::runtime_error("t_end must be greater than or equal to t_start");
    }
    if (!opts.sampleTimes.empty()) {
        std::vector<double> times = opts.sampleTimes;
        for (std::size_t i = 0; i < times.size(); ++i) {
            if (!std::isfinite(times[i])) {
                throw std::runtime_error("sample_times must contain only finite values");
            }
            if (times[i] < opts.tStart || times[i] > opts.tEnd) {
                throw std::runtime_error("sample_times must lie between t_start and t_end");
            }
            if (i > 0 && times[i] <= times[i - 1]) {
                throw std::runtime_error("sample_times must be strictly increasing");
            }
        }
        return times;
    }
    if (opts.nSteps == 0) {
        throw std::runtime_error("n_steps must be positive");
    }
    if (opts.tEnd == opts.tStart) {
        return {opts.tStart};
    }
    const double dt = (opts.tEnd - opts.tStart) / static_cast<double>(opts.nSteps);
    std::vector<double> times;
    times.reserve(opts.nSteps + 1);
    for (std::size_t step = 0; step <= opts.nSteps; ++step) {
        times.push_back(step == opts.nSteps
                            ? opts.tEnd
                            : (opts.tStart + static_cast<double>(step) * dt));
    }
    return times;
}

} // anonymous namespace

// ===== PlaConfig =====

PlaConfig PlaConfig::parse(const std::string& configStr) {
    PlaConfig config;

    auto trimCopy = [](const std::string& s) -> std::string {
        const auto first = s.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return {};
        const auto last = s.find_last_not_of(" \t\r\n");
        return s.substr(first, last - first + 1);
    };

    // Split by '|' preserving empty trailing parts (e.g. "fEuler||")
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const auto barPos = configStr.find('|', start);
        if (barPos == std::string::npos) {
            parts.push_back(configStr.substr(start));
            break;
        }
        parts.push_back(configStr.substr(start, barPos - start));
        start = barPos + 1;
    }
    if (parts.size() > 3) {
        throw std::runtime_error(
            "Invalid pla_config '" + configStr + "': expected at most 3 '|'-separated sections");
    }

    // Part 1: Method
    if (!parts.empty()) {
        const std::string m = trimCopy(parts[0]);
        if (!m.empty()) {
            if (m == "fEuler" || m == "feuler") config.method = Method::fEuler;
            else if (m == "midpt" || m == "midpoint") config.method = Method::Midpoint;
            else if (m == "rk4" || m == "RK4") config.method = Method::RK4;
            else {
                throw std::runtime_error("Invalid PLA method '" + m + "' in pla_config");
            }
        }
    }

    // Part 2: Check type + basis
    if (parts.size() > 1) {
        const std::string checkPart = trimCopy(parts[1]);
        if (!checkPart.empty()) {
            const auto colonPos = checkPart.find(':');
            if (colonPos != std::string::npos &&
                checkPart.find(':', colonPos + 1) != std::string::npos) {
                throw std::runtime_error(
                    "Invalid PLA check/basis specification '" + checkPart + "' in pla_config");
            }
            const std::string checkTok = trimCopy(
                colonPos == std::string::npos ? checkPart : checkPart.substr(0, colonPos));
            if (!checkTok.empty()) {
                if (checkTok == "pre-neg") config.checkType = CheckType::PreNeg;
                else if (checkTok == "pre-eps") config.checkType = CheckType::PreEps;
                else if (checkTok == "post-neg") config.checkType = CheckType::PostNeg;
                else if (checkTok == "post-eps") config.checkType = CheckType::PostEps;
                else if (checkTok == "fixed") config.checkType = CheckType::Fixed;
                else {
                    throw std::runtime_error(
                        "Invalid PLA check type '" + checkTok + "' in pla_config");
                }
            }
            if (colonPos != std::string::npos) {
                const std::string basisTok = trimCopy(checkPart.substr(colonPos + 1));
                if (basisTok == "sb") config.basis = Basis::SpeciesBased;
                else if (basisTok == "rb") config.basis = Basis::ReactionBased;
                else {
                    throw std::runtime_error(
                        "Invalid PLA basis '" + basisTok + "' in pla_config");
                }
            }
        }
    }

    // Part 3: Parameters
    if (parts.size() > 2) {
        const std::string paramPart = trimCopy(parts[2]);
        if (!paramPart.empty()) {
            std::size_t pStart = 0;
            while (true) {
                const auto commaPos = paramPart.find(',', pStart);
                const std::string rawParam = (commaPos == std::string::npos)
                    ? paramPart.substr(pStart)
                    : paramPart.substr(pStart, commaPos - pStart);
                const std::string param = trimCopy(rawParam);
                if (param.empty()) {
                    throw std::runtime_error(
                        "Empty parameter entry in pla_config '" + configStr + "'");
                }
                const auto eqPos = param.find('=');
                if (eqPos == std::string::npos) {
                    throw std::runtime_error(
                        "Malformed PLA parameter '" + param + "' (expected key=value)");
                }
                const std::string key = trimCopy(param.substr(0, eqPos));
                const std::string val = trimCopy(param.substr(eqPos + 1));
                if (key.empty() || val.empty()) {
                    throw std::runtime_error(
                        "Malformed PLA parameter '" + param + "' (empty key or value)");
                }
                std::size_t parsedLen = 0;
                double numVal = 0.0;
                try {
                    numVal = std::stod(val, &parsedLen);
                } catch (const std::exception&) {
                    throw std::runtime_error(
                        "Non-numeric value '" + val + "' for PLA parameter '" + key + "'");
                }
                if (parsedLen != val.size() || !std::isfinite(numVal)) {
                    throw std::runtime_error(
                        "Invalid numeric value '" + val + "' for PLA parameter '" + key + "'");
                }
                if (key == "eps") config.eps = numVal;
                else if (key == "p") config.p = numVal;
                else if (key == "q") config.q = numVal;
                else if (key == "w") config.w = numVal;
                else if (key == "tau") config.fixedTau = numVal;
                else if (key == "apx1") config.apx1 = numVal;
                else if (key == "gg1") config.gg1 = numVal;
                else {
                    throw std::runtime_error(
                        "Unknown PLA parameter '" + key + "' in pla_config");
                }
                if (commaPos == std::string::npos) break;
                pStart = commaPos + 1;
            }
        }
    }

    return config;
}

// ===== PlaSimulator =====

PlaSimulator::PlaSimulator(const ast::Model& model, const GeneratedNetwork& network,
                           std::filesystem::path sourceDir)
    : model_(model), network_(network), sourceDir_(std::move(sourceDir)) {
    requireNoExpressionDelaySemantics(model_, network_, "PLA");
    if (model_.getEventFormatVersion().has_value()) {
        throw std::runtime_error(ast::kUnsupportedEventExecutionMessage);
    }
    if (bng::compile::unitMode(model_) != bng::compile::UnitMode::Off) {
        const double scale = bng::compile::timeUnitToSeconds(model_);
        if (std::isfinite(scale) && scale > 0.0) {
            modelTimeScale_ = scale;
        }
    }
    compile();
    compileGroups();
}

void PlaSimulator::compile() {
    nSpecies_ = network_.species.size();
    fixedSpecies_.resize(nSpecies_, false);
    speciesG_.assign(nSpecies_, 1.0);

    tIsUserSymbol_ = model_.getParameters().contains("t");
    if (!tIsUserSymbol_) {
        for (const auto& obs : model_.getObservables()) {
            if (obs.getName() == "t") {
                tIsUserSymbol_ = true;
                break;
            }
        }
    }
    if (!tIsUserSymbol_) {
        for (const auto& fn : model_.getFunctions()) {
            if (fn.getName() == "t") {
                tIsUserSymbol_ = true;
                break;
            }
        }
    }

    for (std::size_t i = 0; i < nSpecies_; ++i) {
        fixedSpecies_[i] = network_.species.get(i).isConstant();
    }

    const auto resolver = [&](const std::string& name) -> double {
        return model_.getParameters().evaluate(name);
    };

    ast::ModelFunctionEvaluator fnEval(model_);
    std::unordered_set<std::string> obsNames;
    obsNames.reserve(model_.getObservables().size());
    for (const auto& obs : model_.getObservables()) {
        obsNames.insert(obs.getName());
    }

    for (const auto& comp : model_.getCompartments()) {
        bool isDynamic = comp.isVolumeTimeDependent();
        if (!isDynamic && comp.getVolumeExpression().has_value()) {
            const auto& volExpr = *comp.getVolumeExpression();
            if (plaExprDependsOnTime(volExpr, model_, fnEval, tIsUserSymbol_)) {
                isDynamic = true;
            } else {
                try {
                    const auto expanded = fnEval.expandFunctions(volExpr);
                    if (plaExprUsesObservableImpl(expanded, obsNames)) {
                        isDynamic = true;
                    }
                } catch (const std::exception&) {
                    if (plaExprUsesObservableImpl(volExpr, obsNames)) {
                        isDynamic = true;
                    }
                }
            }
        }
        if (isDynamic) {
            throw std::runtime_error(
                "PLA does not support dynamic (time- or state-dependent) compartment volumes ('" +
                comp.getName() + "'); failing closed.");
        }
    }

    // Build per-reaction derived rate maps from NetWriter (Arrhenius, scoped
    // rates, FunctionProduct, barrier patterns, driven reservoirs).
    std::unordered_map<std::size_t, std::pair<std::string, double>> perRxnDerivedRates;
    std::unordered_map<std::size_t, ast::Expression> perRxnDerivedRateFunctions;
    std::unordered_map<std::size_t, double> perRxnDerivedRuntimeRateConstants;
    {
        auto derived = bng::io::NetWriter::buildDerivedRateParams(model_, network_);
        for (const auto& [ruleName, info] : derived) {
            if (info.isPerReactionArrhenius || info.isPerReactionLocalFunction || info.isLocalFunction) {
                for (const auto& [rxnIdx, functionPair] : info.perReactionRateFunctions) {
                    perRxnDerivedRateFunctions[rxnIdx] = functionPair.second;
                }
                for (const auto& [rxnIdx, rate] : info.perReactionRuntimeRateConstants) {
                    perRxnDerivedRuntimeRateConstants[rxnIdx] = rate;
                }
                for (const auto& [rxnIdx, paramPair] : info.perReactionRates) {
                    perRxnDerivedRates[rxnIdx] = paramPair;
                }
                if (!info.perReactionRates.empty() ||
                    !info.perReactionRateFunctions.empty() ||
                    !info.perReactionRuntimeRateConstants.empty()) {
                    continue;
                }
                std::size_t rxnIdx = 0;
                for (const auto& rxn2 : network_.reactions.all()) {
                    if (rxn2.getOriginRuleName() == ruleName && !rxn2.getReactants().empty()) {
                        const auto specIdx = rxn2.getReactants()[0];
                        const auto it = info.perSpeciesRates.find(specIdx);
                        if (it != info.perSpeciesRates.end()) {
                            perRxnDerivedRates[rxnIdx] = it->second;
                        }
                    }
                    ++rxnIdx;
                }
            }
        }
    }

    compiledRxns_.clear();
    std::size_t rxnIndex = 0;
    for (const auto& rxn : network_.reactions.all()) {
        if (bng::compile::isTotalRateReaction(model_, rxn.getOriginRuleName()) ||
            bng::compile::isAbsoluteFluxReaction(model_, rxn)) {
            throw std::runtime_error(
                "PLA does not support TotalRate or absolute-flux reactions; "
                "failing closed.");
        }
        CompiledReaction crxn;
        crxn.reactantIndices = rxn.getReactants();
        crxn.productIndices = rxn.getProducts();
        if (rxn.getDelayExpression()) {
            crxn.delay = delayedTime(*rxn.getDelayExpression(), model_);
        }
        crxn.nonConsuming = rxn.isNonConsuming();

        // Apply compartment volume unit_conversion scaling (matching OdeIntegrator / BNG2)
        double unitScale = 1.0;
        const auto unitFactor =
            bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_);
        if (unitFactor.has_value()) {
            unitScale = *unitFactor;
        }
        crxn.statFactor = rxn.getFactor() * unitScale;

        // Fast path: per-reaction derived rates (Arrhenius, scoped rates, FunctionProduct)
        bool resolvedDerived = false;
        if (const auto rtIt = perRxnDerivedRuntimeRateConstants.find(rxnIndex);
            rtIt != perRxnDerivedRuntimeRateConstants.end()) {
            if (!std::isfinite(rtIt->second)) {
                throw std::runtime_error(
                    "PLA encountered a non-finite derived reaction rate constant");
            }
            crxn.rateConstant = rtIt->second;
            resolvedDerived = true;
        } else if (const auto fnIt = perRxnDerivedRateFunctions.find(rxnIndex);
                   fnIt != perRxnDerivedRateFunctions.end()) {
            if (plaExprDependsOnTime(fnIt->second, model_, fnEval, tIsUserSymbol_)) {
                throw std::runtime_error(
                    "PLA does not support explicitly time-dependent rate laws");
            }
            const auto expanded = materializePlaTfunExpression(
                fnEval.expandFunctions(fnIt->second), sourceDir_);
            if (plaExprUsesObservableImpl(expanded, obsNames)) {
                crxn.usesObservables = true;
                crxn.functionalExpr = expanded;
                crxn.rateConstant = std::numeric_limits<double>::quiet_NaN();
            } else {
                const double val = fnEval.evaluate(expanded, resolver);
                if (!std::isfinite(val)) {
                    throw std::runtime_error(
                        "PLA encountered a non-finite derived reaction rate constant");
                }
                crxn.rateConstant = val;
            }
            resolvedDerived = true;
        } else if (const auto drIt = perRxnDerivedRates.find(rxnIndex);
                   drIt != perRxnDerivedRates.end()) {
            if (!std::isfinite(drIt->second.second)) {
                throw std::runtime_error(
                    "PLA encountered a non-finite derived reaction rate constant");
            }
            crxn.rateConstant = drIt->second.second;
            resolvedDerived = true;
        }

        if (!resolvedDerived) {
            const std::string baseRateStr = stripPlaLocalTag(rxn.getRateLaw());
            if (isUnsupportedPlaTypedRateLaw(baseRateStr)) {
                throw std::runtime_error(
                    "PLA does not support Sat/MM/Hill rate laws; failing closed.");
            }

            std::optional<ast::Expression> parsedRate;
            try {
                parsedRate = parser::parseExpression(baseRateStr);
            } catch (const std::exception&) {
            }

            if (parsedRate.has_value()) {
                if (exprContainsUnsupportedPlaTypedRateLaw(*parsedRate)) {
                    throw std::runtime_error(
                        "PLA does not support Sat/MM/Hill rate laws; failing closed.");
                }
                if (plaExprDependsOnTime(*parsedRate, model_, fnEval, tIsUserSymbol_)) {
                    throw std::runtime_error(
                        "PLA does not support explicitly time-dependent rate laws");
                }
                const auto expanded = materializePlaTfunExpression(
                    fnEval.expandFunctions(*parsedRate), sourceDir_);
                if (exprContainsUnsupportedPlaTypedRateLaw(expanded)) {
                    throw std::runtime_error(
                        "PLA does not support Sat/MM/Hill rate laws; failing closed.");
                }
                if (plaExprUsesObservableImpl(expanded, obsNames)) {
                    crxn.usesObservables = true;
                    crxn.functionalExpr = expanded;
                    crxn.rateConstant = std::numeric_limits<double>::quiet_NaN();
                } else {
                    const double val = fnEval.evaluate(expanded, resolver);
                    if (!std::isfinite(val)) {
                        throw std::runtime_error(
                            "PLA encountered a non-finite reaction rate constant");
                    }
                    crxn.rateConstant = val;
                }
            } else {
                const double val = evaluateRateString(baseRateStr, resolver);
                if (!std::isfinite(val)) {
                    throw std::runtime_error(
                        "PLA encountered a non-finite reaction rate constant");
                }
                crxn.rateConstant = val;
            }
        }

        // Compute stoichiometry
        std::map<std::size_t, int> stoichMap;
        for (auto idx : crxn.reactantIndices) stoichMap[idx] -= 1;
        for (auto idx : crxn.productIndices) stoichMap[idx] += 1;
        for (auto& [idx, coeff] : stoichMap) {
            if (coeff != 0) crxn.stoich.push_back({idx, coeff});
        }

        // Update Cao et al. (2006) highest-order reaction factor g_i per reactant species
        const std::size_t totalReactants = crxn.reactantIndices.size();
        for (std::size_t ri = 0; ri < totalReactants; ++ri) {
            const std::size_t specIdx = crxn.reactantIndices[ri];
            if (specIdx >= nSpecies_) continue;
            const std::size_t mult = static_cast<std::size_t>(
                std::count(crxn.reactantIndices.begin(), crxn.reactantIndices.end(), specIdx));
            double gVal = 1.0;
            if (totalReactants == 1) {
                gVal = 1.0;
            } else if (totalReactants == 2) {
                gVal = (mult == 2) ? 3.0 : 2.0;
            } else if (totalReactants == 3) {
                gVal = (mult == 3) ? 5.5 : ((mult == 2) ? 4.5 : 3.0);
            } else if (totalReactants > 3) {
                gVal = static_cast<double>(totalReactants) +
                       0.5 * static_cast<double>(mult > 0 ? mult - 1 : 0);
            }
            if (gVal > speciesG_[specIdx]) {
                speciesG_[specIdx] = gVal;
            }
        }

        compiledRxns_.push_back(std::move(crxn));
        ++rxnIndex;
    }
}

void PlaSimulator::compileGroups() {
    compiledGroups_.clear();

    std::unique_ptr<compile::CompiledModel> compiledModel;
    std::unique_ptr<ObservableProjection> projection;
    const auto ensureProjection = [&]() {
        if (!projection) {
            compiledModel = std::make_unique<compile::CompiledModel>(model_);
            projection = std::make_unique<ObservableProjection>(*compiledModel);
        }
    };

    const auto& observables = model_.getObservables();
    compiledGroups_.reserve(observables.size());
    for (std::size_t observableIndex = 0; observableIndex < observables.size(); ++observableIndex) {
        const auto& observable = observables[observableIndex];
        CompiledGroup group;
        group.name = observable.getName();

        if (const auto& indexedWeights = observable.getIndexedSpeciesWeights();
            indexedWeights.has_value()) {
            std::unordered_map<std::size_t, std::size_t> entryPositions;
            for (const auto& [speciesIndex, weight] : *indexedWeights) {
                if (speciesIndex >= network_.species.size()) {
                    throw std::runtime_error(
                        "Indexed observable " + observable.getName() +
                        " references species index " + std::to_string(speciesIndex) +
                        " outside the generated network");
                }
                if (!std::isfinite(weight)) {
                    throw std::runtime_error(
                        "Indexed observable " + observable.getName() +
                        " has a non-finite species weight");
                }
                const auto [position, inserted] = entryPositions.emplace(
                    speciesIndex, group.entries.size());
                if (inserted) {
                    group.entries.emplace_back(speciesIndex, weight);
                } else {
                    auto& combinedWeight = group.entries[position->second].second;
                    combinedWeight += weight;
                    if (!std::isfinite(combinedWeight)) {
                        throw std::runtime_error(
                            "Indexed observable " + observable.getName() +
                            " has a non-finite combined species weight");
                    }
                }
            }
            compiledGroups_.push_back(std::move(group));
            continue;
        }

        ensureProjection();
        for (std::size_t speciesIndex = 0; speciesIndex < network_.species.size(); ++speciesIndex) {
            const auto& speciesObj = network_.species.get(speciesIndex);
            const int weight = projection->weight(
                observableIndex,
                speciesObj.getSpeciesGraph().getGraph(),
                speciesObj.getCompartment());
            if (weight > 0) {
                group.entries.emplace_back(speciesIndex, static_cast<double>(weight));
            }
        }
        compiledGroups_.push_back(std::move(group));
    }
}

double PlaSimulator::computePropensity(const CompiledReaction& rxn, const std::vector<double>& state) const {
    // Discrete reactant combinatorics: count ALL preceding occurrences of
    // reactantIndices[i] (not only adjacent elements, handling A + B + A -> C).
    double prop = rxn.statFactor * rxn.rateConstant;

    for (std::size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
        const std::size_t idx = rxn.reactantIndices[i];
        if (idx >= state.size()) {
            return 0.0;
        }
        const double offset = static_cast<double>(
            std::count(rxn.reactantIndices.begin(),
                       rxn.reactantIndices.begin() + static_cast<std::ptrdiff_t>(i),
                       idx));
        const double eff = state[idx] - offset;
        if (!std::isfinite(eff)) {
            throw std::runtime_error("PLA produced a non-finite reaction propensity");
        }
        prop *= (eff < 0.0) ? 0.0 : eff;
    }

    if (!std::isfinite(prop)) {
        throw std::runtime_error("PLA produced a non-finite reaction propensity");
    }
    return (prop < 0.0) ? 0.0 : prop;
}

void PlaSimulator::computeAllPropensities(const std::vector<double>& state, std::vector<double>& a) const {
    a.resize(compiledRxns_.size());
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        a[r] = computePropensity(compiledRxns_[r], state);
    }
}

double PlaSimulator::computeTotalPropensity(const std::vector<double>& a) const {
    return std::accumulate(a.begin(), a.end(), 0.0);
}

double PlaSimulator::computeTau(const std::vector<double>& state, const std::vector<double>& a,
                                 const PlaConfig& config) const {
    if (config.fixedTau > 0.0) return config.fixedTau;

    double a0 = computeTotalPropensity(a);
    if (!std::isfinite(a0)) {
        throw std::runtime_error("PLA produced non-finite total propensity");
    }
    if (a0 <= 0.0) return std::numeric_limits<double>::infinity();

    // Adaptive tau calculation (Cao et al. 2006) in O(R + S) via scatter-accumulation
    // over reaction stoichiometry entries with species highest-order g_i factors.
    std::vector<double> mu(nSpecies_, 0.0);
    std::vector<double> sigma2(nSpecies_, 0.0);

    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        const double ar = a[r];
        if (ar <= 0.0) continue;
        for (const auto& [idx, coeff] : compiledRxns_[r].stoich) {
            if (idx < nSpecies_ && !fixedSpecies_[idx]) {
                const double c = static_cast<double>(coeff);
                mu[idx] += c * ar;
                sigma2[idx] += c * c * ar;
                if (!std::isfinite(mu[idx]) || !std::isfinite(sigma2[idx])) {
                    throw std::runtime_error("PLA produced non-finite tau-leaping drift or variance");
                }
            }
        }
    }

    double tauMin = std::numeric_limits<double>::infinity();
    const double eps = config.eps;

    // Do NOT skip species with state[s] <= 0.0: zero-order synthesis (0 -> A)
    // and buffered sources ($A -> B) produce into initially empty species.
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (fixedSpecies_[s]) continue;
        const double absMu = std::abs(mu[s]);
        if (absMu < 1e-30 && sigma2[s] < 1e-30) continue;

        const double g = (s < speciesG_.size() && speciesG_[s] > 0.0) ? speciesG_[s] : 1.0;
        const double bound = std::max(eps * std::max(state[s], 0.0) / g, 1.0);
        const double bound_mu = (absMu > 0.0)
            ? (bound / absMu)
            : std::numeric_limits<double>::infinity();
        const double bound_sigma = (sigma2[s] > 0.0)
            ? [&]() {
                  const double ratio = bound / std::sqrt(sigma2[s]);
                  return ratio * ratio;
              }()
            : std::numeric_limits<double>::infinity();

        const double tau_s = std::min(bound_mu, bound_sigma);
        tauMin = std::min(tauMin, tau_s);
    }

    // Only fall back to 1/a0 when no species has non-zero drift or variance
    // (e.g. catalyst-only reactions); do NOT clamp small tau up to 1/a0, so
    // exact-stochastic regimes take true Gillespie SSA steps.
    if (!std::isfinite(tauMin)) {
        tauMin = 1.0 / a0;
    }

    return tauMin;
}

std::vector<RxnClass> PlaSimulator::classifyReactions(const std::vector<double>& a,
                                                       const PlaConfig& config) const {
    return classifyReactionsForTau(a, 1.0, config);
}

void PlaSimulator::fireReactionsEuler(std::vector<double>& state, const std::vector<double>& a,
                                       const std::vector<RxnClass>& classes, double tau,
                                       std::mt19937_64& rng) const {
    std::normal_distribution<double> normal01(0.0, 1.0);
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        if (a[r] <= 0.0 || classes[r] == RxnClass::ExactStochastic) continue;

        const double mean = a[r] * tau;
        if (!std::isfinite(mean)) {
            throw std::runtime_error("PLA produced non-finite expected reaction firings");
        }
        if (mean <= 0.0) continue;

        double firings = 0.0;

        switch (classes[r]) {
            case RxnClass::ExactStochastic:
                break;
            case RxnClass::Poisson: {
                if (mean < 1e9) {
                    std::poisson_distribution<std::int64_t> poisson(mean);
                    firings = static_cast<double>(poisson(rng));
                } else {
                    const double draw = std::round(mean + std::sqrt(mean) * normal01(rng));
                    firings = (std::isfinite(draw) && draw > 0.0) ? draw : 0.0;
                }
                break;
            }
            case RxnClass::Langevin: {
                const double draw = mean + std::sqrt(mean) * normal01(rng);
                firings = (std::isfinite(draw) && draw > 0.0) ? draw : 0.0;
                break;
            }
            case RxnClass::Deterministic: {
                firings = mean;
                break;
            }
        }

        if (firings > 0.0) {
            for (const auto& [idx, coeff] : compiledRxns_[r].stoich) {
                if (!fixedSpecies_[idx]) {
                    state[idx] += static_cast<double>(coeff) * firings;
                }
            }
        }
    }
}

bool PlaSimulator::checkNegativePopulations(const std::vector<double>& state) const {
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (!fixedSpecies_[s] && state[s] < -1e-9) return true;
    }
    return false;
}

bool PlaSimulator::checkSpeciesEps(const std::vector<double>& savedState,
                                   const std::vector<double>& newState,
                                   double eps, double wFactor) const {
    constexpr double kTol = 1e-9;
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (fixedSpecies_[s]) continue;
        const double dX = std::abs(newState[s] - savedState[s]);
        const double g = (s < speciesG_.size() && speciesG_[s] > 0.0) ? speciesG_[s] : 1.0;
        const double bound = wFactor * eps * std::max(savedState[s], 0.0) / g;
        if (dX > bound && dX > (1.0 + kTol)) {
            return false;
        }
    }
    return true;
}

void PlaSimulator::clampNegatives(std::vector<double>& state) const {
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (state[s] < 0.0) state[s] = 0.0;
    }
}

void PlaSimulator::updateObservables(const std::vector<double>& state,
                                      std::vector<double>& obsValues) const {
    obsValues.resize(compiledGroups_.size(), 0.0);
    for (std::size_t g = 0; g < compiledGroups_.size(); ++g) {
        double val = 0.0;
        for (const auto& [idx, weight] : compiledGroups_[g].entries) {
            val += weight * state[idx];
        }
        obsValues[g] = val;
    }
}

OdeResult PlaSimulator::simulate(const OdeOptions& opts, const PlaConfig& config) {
    if (config.method != PlaConfig::Method::fEuler) {
        throw std::runtime_error(
            "PLA currently supports only fEuler integration method (midpt and rk4 are not implemented); failing closed.");
    }
    if (config.basis != PlaConfig::Basis::SpeciesBased) {
        throw std::runtime_error(
            "PLA currently supports only species-based (:sb) leaping (reaction-based :rb is not implemented); failing closed.");
    }
    if (!std::isfinite(config.eps) || config.eps <= 0.0 || config.eps > 1.0) {
        throw std::runtime_error("PLA eps must be finite and in (0, 1]");
    }
    if (!std::isfinite(config.fixedTau) || config.fixedTau < 0.0) {
        throw std::runtime_error("PLA tau must be finite and non-negative");
    }
    if (config.checkType == PlaConfig::CheckType::Fixed && config.fixedTau <= 0.0) {
        throw std::runtime_error("PLA fixed check mode requires a positive tau");
    }
    if (!std::isfinite(config.p) || config.p <= 0.0 || config.p >= 1.0) {
        throw std::runtime_error("PLA p must be finite and in (0, 1)");
    }
    if (!std::isfinite(config.q) || config.q < 1.0) {
        throw std::runtime_error("PLA q must be finite and >= 1");
    }
    if (!std::isfinite(config.w) || config.w <= 0.0 || config.w >= 1.0) {
        throw std::runtime_error("PLA w must be finite and in (0, 1)");
    }
    if (!std::isfinite(config.apx1) || config.apx1 < 0.0 ||
        !std::isfinite(config.gg1) || config.gg1 < 0.0) {
        throw std::runtime_error("PLA apx1 and gg1 must be finite and non-negative");
    }

    const std::vector<double> targetTimes = plaOutputTimes(opts);
    const double tStart = opts.tStart;
    const double tEnd = opts.tEnd;
    const double totalSpan = tEnd - tStart;
    std::vector<double> targetElapsed;
    targetElapsed.reserve(targetTimes.size());
    if (!opts.sampleTimes.empty()) {
        for (const double sampleTime : targetTimes) {
            targetElapsed.push_back(sampleTime - tStart);
        }
    } else if (totalSpan == 0.0) {
        targetElapsed.push_back(0.0);
    } else {
        for (std::size_t step = 0; step <= opts.nSteps; ++step) {
            targetElapsed.push_back(
                step == opts.nSteps
                    ? totalSpan
                    : totalSpan * (static_cast<double>(step) /
                                   static_cast<double>(opts.nSteps)));
        }
    }
    const double minTauFloor = 1e-15 * std::max(1.0, std::abs(totalSpan));
    const double maxPostTau = std::max(std::abs(totalSpan), 1.0);
    const bool useEpsPostcheck =
        config.checkType == PlaConfig::CheckType::PreEps ||
        config.checkType == PlaConfig::CheckType::PostEps;
    const bool usePostAdaptiveTau =
        config.fixedTau <= 0.0 &&
        (config.checkType == PlaConfig::CheckType::PostNeg ||
         config.checkType == PlaConfig::CheckType::PostEps);

    ast::ModelFunctionEvaluator fnEval(model_);

    // Parse optional stop_if condition
    std::optional<ast::Expression> stopIfExpr;
    if (!opts.stopIf.empty()) {
        try {
            stopIfExpr = materializePlaTfunExpression(
                fnEval.expandFunctions(parser::parseExpression(opts.stopIf)),
                sourceDir_);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "Failed to parse stop_if expression: " + std::string(error.what()));
        }
    }

    std::vector<std::optional<ast::Expression>> resultFunctions;
    for (const auto& fn : model_.getFunctions()) {
        if (fn.getArgs().empty() && isResultFunction(fn.getName())) {
            try {
                resultFunctions.push_back(materializePlaTfunExpression(
                    fnEval.expandFunctions(fn.getExpression()), sourceDir_));
            } catch (const std::exception&) {
                resultFunctions.push_back(std::nullopt);
            }
        }
    }

    bool hasFunctional = false;
    for (const auto& crxn : compiledRxns_) {
        if (crxn.usesObservables) {
            hasFunctional = true;
            break;
        }
    }

    std::unordered_map<std::string, std::size_t> obsNameToIndex;
    std::vector<double> currentObs(compiledGroups_.size(), 0.0);
    if (hasFunctional || stopIfExpr.has_value() || !resultFunctions.empty()) {
        obsNameToIndex.reserve(compiledGroups_.size());
        for (std::size_t g = 0; g < compiledGroups_.size(); ++g) {
            obsNameToIndex.emplace(compiledGroups_[g].name, g);
        }
    }

    double evalTime = tStart / modelTimeScale_;
    const auto dynResolver = [&](const std::string& name) -> double {
        if (name == "time" || (name == "t" && !tIsUserSymbol_)) {
            return evalTime;
        }
        const auto obsIt = obsNameToIndex.find(name);
        if (obsIt != obsNameToIndex.end()) {
            return currentObs[obsIt->second];
        }
        return model_.getParameters().evaluate(name, evalTime);
    };

    auto populateResultFunctions = [&](OdeResult& out) {
        out.functions.resize(out.timePoints.size());
        if (resultFunctions.empty()) return;
        for (std::size_t step = 0; step < out.timePoints.size(); ++step) {
            currentObs = out.observables[step];
            evalTime = out.timePoints[step] / modelTimeScale_;
            auto& fnValues = out.functions[step];
            fnValues.clear();
            fnValues.reserve(resultFunctions.size());
            for (const auto& fnExpr : resultFunctions) {
                if (!fnExpr.has_value()) {
                    fnValues.push_back(0.0);
                    continue;
                }
                try {
                    fnValues.push_back(fnEval.evaluate(*fnExpr, dynResolver, evalTime));
                } catch (const std::exception&) {
                    fnValues.push_back(0.0);
                }
            }
        }
    };

    auto stopConditionMet = [&](double checkTime, const std::vector<double>& currentState) -> bool {
        if (!stopIfExpr.has_value()) return false;
        updateObservables(currentState, currentObs);
        evalTime = checkTime / modelTimeScale_;
        try {
            const double value = fnEval.evaluate(*stopIfExpr, dynResolver, evalTime);
            return value != 0.0 && !std::isnan(value);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "Failed to evaluate stop_if expression '" +
                opts.stopIf + "': " + error.what());
        }
    };

    auto computeStepPropensities = [&](const std::vector<double>& currentState,
                                       std::vector<double>& aOut) {
        if (!hasFunctional) {
            computeAllPropensities(currentState, aOut);
            return;
        }
        updateObservables(currentState, currentObs);
        aOut.resize(compiledRxns_.size());
        for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
            const auto& rxn = compiledRxns_[r];
            if (!rxn.usesObservables || !rxn.functionalExpr.has_value()) {
                aOut[r] = computePropensity(rxn, currentState);
                continue;
            }
            const double baseVal = fnEval.evaluate(*rxn.functionalExpr, dynResolver);
            if (!std::isfinite(baseVal)) {
                throw std::runtime_error(
                    "PLA produced a non-finite functional rate coefficient for reaction " +
                    std::to_string(r + 1));
            }
            double prop = rxn.statFactor * baseVal;
            for (std::size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
                const std::size_t idx = rxn.reactantIndices[i];
                if (idx >= currentState.size()) {
                    prop = 0.0;
                    break;
                }
                const double offset = static_cast<double>(
                    std::count(rxn.reactantIndices.begin(),
                               rxn.reactantIndices.begin() + static_cast<std::ptrdiff_t>(i),
                               idx));
                const double eff = currentState[idx] - offset;
                if (!std::isfinite(eff)) {
                    throw std::runtime_error("PLA produced a non-finite reaction propensity");
                }
                prop *= (eff < 0.0) ? 0.0 : eff;
            }
            if (!std::isfinite(prop)) {
                throw std::runtime_error("PLA produced a non-finite reaction propensity");
            }
            aOut[r] = (prop < 0.0) ? 0.0 : prop;
        }
    };

    // Initialize state preserving exact (possibly fractional) species amounts
    // for hybrid Langevin/Deterministic leaps and ODE->PLA continuations.
    std::vector<double> state(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        state[i] = network_.species.get(i).getAmount();
    }

    // Random number generator: persist and resume via SimulationSession across
    // continue=>1 phases when no explicit new seed is supplied.
    auto session = network_.snapshotSimulationSession();
    std::mt19937_64 rng;
    if (opts.continueSimulation && opts.seed == 0 && session.rngInitialized) {
        rng = session.rng;
    } else if (opts.seed > 0) {
        rng.seed(static_cast<std::mt19937_64::result_type>(opts.seed));
    } else {
        rng.seed(static_cast<std::mt19937_64::result_type>(std::random_device{}()));
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> normal01(0.0, 1.0);

    auto drawOpenUnit = [&]() -> double {
        double u = u01(rng);
        while (u <= 0.0 || u >= 1.0) {
            u = u01(rng);
        }
        return u;
    };

    struct PendingDelay {
        double completionElapsed = 0.0;
        std::size_t rxnIdx = 0;
        double count = 0.0;
        bool operator>(const PendingDelay& other) const {
            return completionElapsed > other.completionElapsed;
        }
    };
    std::priority_queue<PendingDelay, std::vector<PendingDelay>, std::greater<PendingDelay>> pendingCompletions;
    if (opts.continueSimulation) {
        for (const auto& pending : session.pendingCompletions) {
            if (pending.reaction < compiledRxns_.size() && pending.count > 0.0) {
                pendingCompletions.push({pending.localOffset(tStart), pending.reaction, pending.count});
            }
        }
    }
    session.pendingCompletions.clear();

    auto saveSessionState = [&]() {
        session.pendingCompletions.clear();
        while (!pendingCompletions.empty()) {
            const PendingDelay item = pendingCompletions.top();
            pendingCompletions.pop();
            session.pendingCompletions.push_back({
                tStart + item.completionElapsed,
                tStart,
                item.completionElapsed,
                item.rxnIdx,
                session.nextCompletionOrder++,
                item.count,
            });
        }
        session.rng = rng;
        session.rngInitialized = true;
        network_.replaceSimulationSession(std::move(session));
    };

    auto applyDelayedCompletion = [&](std::vector<double>& st, const PendingDelay& item) {
        const auto& rxn = compiledRxns_[item.rxnIdx];
        if (rxn.nonConsuming) {
            for (const auto idx : rxn.reactantIndices) {
                if (!fixedSpecies_[idx]) {
                    st[idx] -= item.count;
                    if (st[idx] < 0.0) st[idx] = 0.0;
                }
            }
        }
        for (const auto idx : rxn.productIndices) {
            if (!fixedSpecies_[idx]) {
                st[idx] += item.count;
            }
        }
    };

    auto flushDueCompletions = [&](std::vector<double>& st, double curElapsed) -> bool {
        bool applied = false;
        const double tol = 1e-14 * std::max(1.0, std::abs(curElapsed));
        while (!pendingCompletions.empty() &&
               pendingCompletions.top().completionElapsed <= curElapsed + tol) {
            const PendingDelay item = pendingCompletions.top();
            pendingCompletions.pop();
            applyDelayedCompletion(st, item);
            applied = true;
        }
        return applied;
    };

    auto applySingleReaction = [&](std::vector<double>& st, std::size_t rxnIdx,
                                   double firingElapsed) {
        if (rxnIdx >= compiledRxns_.size()) return;
        const auto& rxn = compiledRxns_[rxnIdx];
        constexpr double kMaxExactFloat64Int = 9007199254740992.0;  // 2^53
        if (rxn.delay > 0.0) {
            double extent = 1.0;
            if (!rxn.nonConsuming) {
                std::unordered_map<std::size_t, int> reactCounts;
                for (const auto idx : rxn.reactantIndices) reactCounts[idx] += 1;
                for (const auto& [idx, needCount] : reactCounts) {
                    if (!fixedSpecies_[idx]) {
                        const double avail = std::max(0.0, st[idx]);
                        const double need = static_cast<double>(needCount);
                        if (avail < need) extent = std::min(extent, avail / need);
                    }
                }
                if (extent <= 0.0) return;
                for (const auto idx : rxn.reactantIndices) {
                    if (!fixedSpecies_[idx]) {
                        st[idx] -= extent;
                        if (st[idx] < 0.0 && st[idx] > -1e-12) st[idx] = 0.0;
                    }
                }
            }
            pendingCompletions.push({firingElapsed + rxn.delay, rxnIdx, extent});
            return;
        }
        double extent = 1.0;
        for (const auto& [idx, coeff] : rxn.stoich) {
            if (!fixedSpecies_[idx] && coeff < 0) {
                const double avail = std::max(0.0, st[idx]);
                const double need = static_cast<double>(-coeff);
                if (avail < need) {
                    extent = std::min(extent, avail / need);
                }
            }
        }
        if (extent <= 0.0) return;
        for (const auto& [idx, coeff] : rxn.stoich) {
            if (!fixedSpecies_[idx]) {
                if (std::abs(st[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "PLA exact-stochastic population exceeds exact float64 integer "
                        "precision (2^53); cannot apply unit firing without stagnation");
                }
                st[idx] += static_cast<double>(coeff) * extent;
                if (st[idx] < 0.0 && st[idx] > -1e-12) {
                    st[idx] = 0.0;
                }
            }
        }
    };

    auto applyFirings = [&](const std::vector<double>& baseState,
                            const std::vector<double>& firings,
                            std::vector<double>& outState) {
        outState = baseState;
        for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
            const double k = firings[r];
            if (k <= 0.0) continue;
            const auto& rxn = compiledRxns_[r];
            if (rxn.delay > 0.0) {
                if (!rxn.nonConsuming) {
                    for (const auto idx : rxn.reactantIndices) {
                        if (!fixedSpecies_[idx]) {
                            outState[idx] -= k;
                        }
                    }
                }
                continue;
            }
            for (const auto& [idx, coeff] : rxn.stoich) {
                if (!fixedSpecies_[idx]) {
                    outState[idx] += static_cast<double>(coeff) * k;
                }
            }
        }
    };

    // Anderson (2008) per-reaction internal-time bridge queue so rejected leaps
    // and ES waiting times preserve all realized future increments without bias.
    struct BridgeSegment {
        double dT = 0.0;
        double dK = 0.0;
        bool isContinuous = false;
    };
    std::vector<std::deque<BridgeSegment>> bridgeQueue(compiledRxns_.size());
    std::vector<std::size_t> consumedSegments(compiledRxns_.size(), 0);
    std::size_t nonEmptyQueueCount = 0;

    auto pushBackSegment = [&](std::size_t r, const BridgeSegment& seg) {
        auto& q = bridgeQueue[r];
        if (q.empty()) {
            ++nonEmptyQueueCount;
        }
        q.push_back(seg);
    };

    auto popFrontSegment = [&](std::size_t r) {
        auto& q = bridgeQueue[r];
        if (q.empty()) return;
        q.pop_front();
        if (q.empty()) {
            --nonEmptyQueueCount;
        }
    };

    auto drawPoisson = [&](double mean) -> double {
        if (mean <= 0.0) return 0.0;
        if (mean < 1e9) {
            std::poisson_distribution<std::int64_t> poisson(mean);
            return static_cast<double>(poisson(rng));
        }
        const double draw = std::round(mean + std::sqrt(mean) * normal01(rng));
        return (std::isfinite(draw) && draw > 0.0) ? draw : 0.0;
    };

    auto drawBinomial = [&](double nTotal, double pFrac) -> double {
        if (nTotal <= 0.0 || pFrac <= 0.0) return 0.0;
        if (pFrac >= 1.0) return nTotal;
        if (nTotal < 1e9) {
            const auto nInt = static_cast<std::int64_t>(std::llround(nTotal));
            if (nInt <= 0) return 0.0;
            std::binomial_distribution<std::int64_t> binom(nInt, pFrac);
            return static_cast<double>(binom(rng));
        }
        const double stdBridge = std::sqrt(std::max(0.0, nTotal * pFrac * (1.0 - pFrac)));
        const double draw = std::round(pFrac * nTotal + stdBridge * normal01(rng));
        return std::clamp(std::isfinite(draw) ? draw : 0.0, 0.0, nTotal);
    };

    auto sampleToInternalTime = [&](std::size_t r,
                                    double targetDT,
                                    RxnClass cls,
                                    std::size_t& outConsumed) -> double {
        outConsumed = 0;
        if (targetDT <= 0.0) return 0.0;
        auto& q = bridgeQueue[r];
        if (cls == RxnClass::Deterministic && q.empty()) {
            return targetDT;
        }

        double accT = 0.0;
        double accK = 0.0;
        for (std::size_t j = 0; j < q.size(); ++j) {
            const BridgeSegment seg = q[j];
            if (seg.dT <= 0.0) {
                accK += seg.dK;
                continue;
            }
            const double nextT = accT + seg.dT;
            const double tol = 1e-14 * std::max(1.0, nextT);
            if (targetDT >= nextT - tol) {
                accT = nextT;
                accK += seg.dK;
                if (targetDT <= nextT + tol) {
                    while (j + 1 < q.size() && q[j + 1].dT <= 0.0) {
                        ++j;
                        accK += q[j].dK;
                    }
                    outConsumed = j + 1;
                    return accK;
                }
                continue;
            }

            const double leftDT = std::max(0.0, targetDT - accT);
            const double rightDT = std::max(0.0, nextT - targetDT);
            const double pFrac = std::clamp(leftDT / seg.dT, 0.0, 1.0);
            double kLeft = 0.0;
            if (seg.dK > 0.0) {
                if (!seg.isContinuous) {
                    kLeft = drawBinomial(seg.dK, pFrac);
                } else if (cls == RxnClass::Deterministic) {
                    kLeft = pFrac * seg.dK;
                } else {
                    const double stdBridge =
                        std::sqrt(std::max(0.0, seg.dT * pFrac * (1.0 - pFrac)));
                    const double raw = pFrac * seg.dK + stdBridge * normal01(rng);
                    kLeft = std::clamp(std::isfinite(raw) ? raw : 0.0, 0.0, seg.dK);
                }
            }
            const double kRight = std::max(0.0, seg.dK - kLeft);
            q[j] = BridgeSegment{leftDT, kLeft, seg.isContinuous};
            q.insert(q.begin() + static_cast<std::ptrdiff_t>(j + 1),
                     BridgeSegment{rightDT, kRight, seg.isContinuous});
            outConsumed = j + 1;
            return accK + kLeft;
        }

        const double freshDT = targetDT - accT;
        if (freshDT > 0.0) {
            if (cls == RxnClass::Deterministic) {
                pushBackSegment(r, BridgeSegment{freshDT, freshDT, true});
                outConsumed = q.size();
                return accK + freshDT;
            }
            if (cls == RxnClass::Langevin) {
                const double raw = freshDT + std::sqrt(freshDT) * normal01(rng);
                const double kFresh = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
                pushBackSegment(r, BridgeSegment{freshDT, kFresh, true});
                outConsumed = q.size();
                return accK + kFresh;
            }
            const double kFresh = drawPoisson(freshDT);
            pushBackSegment(r, BridgeSegment{freshDT, kFresh, false});
            outConsumed = q.size();
            return accK + kFresh;
        }
        outConsumed = q.size();
        return accK;
    };

    auto getNextFiringInternalTime = [&](std::size_t r) -> double {
        auto& q = bridgeQueue[r];
        double accT = 0.0;
        for (std::size_t j = 0; j < q.size(); ++j) {
            const BridgeSegment seg = q[j];
            if (seg.dK <= 0.0) {
                accT += seg.dT;
                continue;
            }
            if (seg.dT <= 0.0) {
                return accT;
            }
            if (seg.dK < 1.0) {
                if (u01(rng) < seg.dK) {
                    const double u1 = seg.dT * drawOpenUnit();
                    const double remDT = std::max(0.0, seg.dT - u1);
                    q[j] = BridgeSegment{u1, 0.0, false};
                    q.insert(q.begin() + static_cast<std::ptrdiff_t>(j + 1),
                             BridgeSegment{0.0, 1.0, false});
                    if (remDT > 0.0) {
                        q.insert(q.begin() + static_cast<std::ptrdiff_t>(j + 2),
                                 BridgeSegment{remDT, 0.0, false});
                    }
                    return accT + u1;
                }
                q[j].dK = 0.0;
                q[j].isContinuous = false;
                accT += seg.dT;
                continue;
            }
            const double u1 = seg.dT * (-std::expm1(std::log(drawOpenUnit()) / seg.dK));
            const double remDT = std::max(0.0, seg.dT - u1);
            const double remDK = std::max(0.0, seg.dK - 1.0);
            q[j] = BridgeSegment{u1, 0.0, false};
            q.insert(q.begin() + static_cast<std::ptrdiff_t>(j + 1),
                     BridgeSegment{0.0, 1.0, false});
            if (remDT > 0.0 || remDK > 0.0) {
                q.insert(q.begin() + static_cast<std::ptrdiff_t>(j + 2),
                         BridgeSegment{remDT, remDK, seg.isContinuous});
            }
            return accT + u1;
        }
        const double waitDT = -std::log(drawOpenUnit());
        pushBackSegment(r, BridgeSegment{waitDT, 0.0, false});
        pushBackSegment(r, BridgeSegment{0.0, 1.0, false});
        return accT + waitDT;
    };

    auto consumeNoFiringInterval = [&](std::size_t r, double dt) {
        if (dt <= 0.0) return;
        auto& q = bridgeQueue[r];
        double rem = dt;
        while (!q.empty() && rem > 0.0) {
            if (q.front().dK > 0.0) {
                break;
            }
            if (rem >= q.front().dT) {
                rem -= q.front().dT;
                popFrontSegment(r);
            } else {
                q.front().dT -= rem;
                rem = 0.0;
            }
        }
    };

    auto consumeWinningEsFiring = [&](std::size_t r) {
        auto& q = bridgeQueue[r];
        while (!q.empty() && q.front().dK <= 0.0) {
            popFrontSegment(r);
        }
        if (!q.empty() && q.front().dT <= 0.0 && q.front().dK >= 1.0) {
            q.front().dK -= 1.0;
            if (q.front().dK <= 0.0) {
                popFrontSegment(r);
            }
        }
    };

    auto stepExactMnrm = [&](std::vector<double>& st,
                             const std::vector<double>& propensities,
                             double maxDt,
                             double curStepStart,
                             double& dtOut) -> bool {
        double minTau = std::numeric_limits<double>::infinity();
        std::size_t chosen = compiledRxns_.size();
        for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
            if (propensities[r] <= 0.0) continue;
            const double tauR = getNextFiringInternalTime(r) / propensities[r];
            if (tauR < minTau) {
                minTau = tauR;
                chosen = r;
            }
        }
        if (chosen >= compiledRxns_.size() || minTau > maxDt) {
            for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                if (propensities[r] > 0.0 && !bridgeQueue[r].empty()) {
                    consumeNoFiringInterval(r, propensities[r] * maxDt);
                }
            }
            dtOut = maxDt;
            return false;
        }
        for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
            if (propensities[r] <= 0.0) continue;
            if (r == chosen) {
                consumeWinningEsFiring(r);
            } else {
                consumeNoFiringInterval(r, propensities[r] * minTau);
            }
        }
        applySingleReaction(st, chosen, curStepStart + minTau);
        dtOut = minTau;
        return true;
    };

    auto stepExactSsa = [&](std::vector<double>& st,
                            const std::vector<double>& propensities,
                            double a0,
                            double maxDt,
                            double curStepStart,
                            double& dtOut) -> bool {
        const double ssaTau = -std::log(drawOpenUnit()) / a0;
        if (ssaTau > maxDt) {
            dtOut = maxDt;
            return false;
        }
        const double target = u01(rng) * a0;
        double cum = 0.0;
        std::size_t chosen = compiledRxns_.size();
        std::size_t lastPositive = compiledRxns_.size();
        for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
            if (propensities[r] > 0.0) {
                lastPositive = r;
            }
            cum += propensities[r];
            if (cum >= target && propensities[r] > 0.0) {
                chosen = r;
                break;
            }
        }
        if (chosen == compiledRxns_.size()) {
            chosen = lastPositive;
        }
        applySingleReaction(st, chosen, curStepStart + ssaTau);
        dtOut = ssaTau;
        return true;
    };

    OdeResult result;
    result.timePoints.reserve(targetTimes.size());
    result.concentrations.reserve(targetTimes.size());
    result.observables.reserve(targetTimes.size());

    std::vector<double> obsValues;
    std::vector<double> a;
    std::vector<double> savedState;
    std::vector<double> firings(compiledRxns_.size(), 0.0);
    std::vector<bool> alreadyES(compiledRxns_.size(), false);

    // Advance the simulation clock in elapsed coordinates relative to tStart
    // so large absolute clock origins (e.g. t_start = 1e16) never lose
    // floating-point resolution on waiting times, leaps, or output intervals.
    double elapsed = 0.0;
    bool systemInactive = false;
    bool hitStopCondition = false;
    double postTau = 0.0;
    bool hasPostTau = false;
    std::size_t plaStepCount = 0;
    std::size_t stagnantTimeSteps = 0;
    std::size_t stagnantProgressWindows = 0;
    double lastProgressCheckElapsed = 0.0;
    auto checkPlaProgress = [&](double prevElapsed, double newElapsed) {
        ++plaStepCount;
        if (newElapsed <= prevElapsed) {
            if (++stagnantTimeSteps >= 1024) {
                throw std::runtime_error(
                    "PLA time stagnation detected: step size is below floating-point "
                    "clock precision");
            }
        } else {
            stagnantTimeSteps = 0;
        }
        if ((plaStepCount % 100000) == 0) {
            const double progress = newElapsed - lastProgressCheckElapsed;
            lastProgressCheckElapsed = newElapsed;
            if (progress <= 0.0 || (totalSpan > 0.0 && progress < totalSpan * 1e-12)) {
                if (++stagnantProgressWindows >= 10) {
                    throw std::runtime_error(
                        "PLA progress stagnation detected: elapsed time advance is "
                        "negligible relative to simulation horizon");
                }
            } else {
                stagnantProgressWindows = 0;
            }
        }
    };

    if (stopIfExpr.has_value() && stopConditionMet(tStart, state)) {
        result.timePoints.push_back(tStart);
        result.concentrations.push_back(state);
        updateObservables(state, obsValues);
        result.observables.push_back(obsValues);
        populateResultFunctions(result);
        saveSessionState();
        return result;
    }

    for (std::size_t outIdx = 0; outIdx < targetTimes.size(); ++outIdx) {
        const double nextOutputTime = targetTimes[outIdx];
        const double nextOutputElapsed = targetElapsed[outIdx];

        while (!systemInactive && !hitStopCondition && elapsed < nextOutputElapsed) {
            if (flushDueCompletions(state, elapsed)) {
                if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                    hitStopCondition = true;
                    break;
                }
            }
            computeStepPropensities(state, a);

            const double a0 = computeTotalPropensity(a);
            if (!std::isfinite(a0)) {
                throw std::runtime_error("PLA produced non-finite total propensity");
            }
            if (a0 <= 0.0) {
                if (!pendingCompletions.empty()) {
                    const double nextDue = pendingCompletions.top().completionElapsed;
                    if (nextDue <= nextOutputElapsed) {
                        elapsed = std::max(elapsed, nextDue);
                        flushDueCompletions(state, elapsed);
                        if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                            hitStopCondition = true;
                            break;
                        }
                        continue;
                    }
                    elapsed = nextOutputElapsed;
                    break;
                }
                systemInactive = true;
                elapsed = totalSpan;
                break;
            }

            double maxTau = nextOutputElapsed - elapsed;
            if (!pendingCompletions.empty()) {
                const double toDue = std::max(0.0, pendingCompletions.top().completionElapsed - elapsed);
                if (toDue < maxTau) {
                    maxTau = toDue;
                }
            }
            double trialTau = 0.0;
            if (config.fixedTau > 0.0) {
                trialTau = config.fixedTau;
            } else if (usePostAdaptiveTau && hasPostTau) {
                trialTau = postTau;
                if (config.checkType == PlaConfig::CheckType::PostNeg) {
                    // Cap post-neg adaptive step by the eps-based leap bound so
                    // growth systems cannot grow postTau unboundedly to the output interval.
                    const double epsTau = computeTau(state, a, config);
                    if (std::isfinite(epsTau) && epsTau > 0.0) {
                        trialTau = std::min(trialTau, epsTau);
                    }
                }
            } else {
                trialTau = computeTau(state, a, config);
            }
            if (!std::isfinite(trialTau) || trialTau <= 0.0) {
                systemInactive = true;
                elapsed = totalSpan;
                break;
            }

            const bool wasCappedByOutput = (trialTau > maxTau);
            double tau = wasCappedByOutput ? maxTau : trialTau;

            auto classes = classifyReactionsForTau(a, tau, config);
            bool allES = true;
            for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                if (a[r] > 0.0 && classes[r] != RxnClass::ExactStochastic) {
                    allES = false;
                    break;
                }
            }

            if (allES) {
                double dtTaken = 0.0;
                const bool fired = (nonEmptyQueueCount == 0)
                    ? stepExactSsa(state, a, a0, maxTau, elapsed, dtTaken)
                    : stepExactMnrm(state, a, maxTau, elapsed, dtTaken);
                if (!fired) {
                    elapsed += maxTau;
                    if (flushDueCompletions(state, elapsed)) {
                        if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                            hitStopCondition = true;
                            break;
                        }
                        continue;
                    }
                    elapsed = nextOutputElapsed;
                    break;
                }
                const double prevElapsed = elapsed;
                elapsed += dtTaken;
                flushDueCompletions(state, elapsed);
                checkPlaProgress(prevElapsed, elapsed);
                hasPostTau = false;
                if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                    hitStopCondition = true;
                    break;
                }
                continue;
            }

            // Harris & Clancy (2006) iterative ES waiting-time competition using
            // the Anderson (2008) internal-time bridge queue so ES waiting times
            // are preserved across rollbacks and regime transitions.
            std::fill(alreadyES.begin(), alreadyES.end(), false);
            std::size_t esRxn = compiledRxns_.size();
            double tauES = std::numeric_limits<double>::infinity();
            bool fireES = false;
            bool esConsistent = false;
            while (!esConsistent) {
                esConsistent = true;
                allES = true;
                for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                    if (a[r] <= 0.0) continue;
                    if (classes[r] == RxnClass::ExactStochastic) {
                        if (!alreadyES[r]) {
                            alreadyES[r] = true;
                            const double tauESr = getNextFiringInternalTime(r) / a[r];
                            if (tauESr < tauES) {
                                tauES = tauESr;
                                esRxn = r;
                            }
                        }
                    } else {
                        allES = false;
                    }
                }
                if (tauES < tau || allES) {
                    tau = tauES;
                    fireES = true;
                    if (!allES) {
                        esConsistent = false;
                        auto newClasses = classifyReactionsForTau(a, tau, config);
                        for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                            classes[r] = alreadyES[r] ? RxnClass::ExactStochastic : newClasses[r];
                        }
                    }
                }
            }

            if (allES) {
                if (tau <= maxTau && esRxn < compiledRxns_.size()) {
                    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                        if (a[r] <= 0.0) continue;
                        if (r == esRxn) {
                            consumeWinningEsFiring(r);
                        } else {
                            consumeNoFiringInterval(r, a[r] * tau);
                        }
                    }
                    applySingleReaction(state, esRxn, elapsed + tau);
                    const double prevElapsed = elapsed;
                    elapsed += tau;
                    flushDueCompletions(state, elapsed);
                    checkPlaProgress(prevElapsed, elapsed);
                    hasPostTau = false;
                    if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                        hitStopCondition = true;
                        break;
                    }
                    continue;
                }
                for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                    if (a[r] > 0.0 && !bridgeQueue[r].empty()) {
                        consumeNoFiringInterval(r, a[r] * maxTau);
                    }
                }
                elapsed += maxTau;
                if (flushDueCompletions(state, elapsed)) {
                    if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                        hitStopCondition = true;
                        break;
                    }
                    continue;
                }
                elapsed = nextOutputElapsed;
                break;
            }

            // Sample all non-ES reactions over tau using the Anderson bridge
            // queue and include the winning ES firing (if any) BEFORE postleap
            // checking so competing-reactant depletion triggers rollback instead
            // of silently dropping esRxn.
            savedState = state;
            std::fill(firings.begin(), firings.end(), 0.0);
            std::fill(consumedSegments.begin(), consumedSegments.end(), 0);
            for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                if (a[r] <= 0.0 || classes[r] == RxnClass::ExactStochastic) continue;
                const double mean = a[r] * tau;
                if (!std::isfinite(mean)) {
                    throw std::runtime_error("PLA produced non-finite expected reaction firings");
                }
                if (mean <= 0.0) continue;
                firings[r] = sampleToInternalTime(r, mean, classes[r], consumedSegments[r]);
            }
            if (fireES && esRxn < compiledRxns_.size()) {
                firings[esRxn] = 1.0;
            }

            applyFirings(savedState, firings, state);
            auto postleapPasses = [&](const std::vector<double>& candidate) -> bool {
                if (checkNegativePopulations(candidate)) return false;
                if (useEpsPostcheck && !checkSpeciesEps(savedState, candidate, config.eps, 1.0)) {
                    return false;
                }
                return true;
            };

            bool accepted = postleapPasses(state);
            bool wasRejected = !accepted;
            if (!accepted) {
                fireES = false;
                constexpr int kMaxRollbackAttempts = 64;
                const double pShrink = config.p;
                for (int attempt = 0; attempt < kMaxRollbackAttempts; ++attempt) {
                    tau *= pShrink;
                    if (tau <= minTauFloor) {
                        break;
                    }
                    std::fill(firings.begin(), firings.end(), 0.0);
                    std::fill(consumedSegments.begin(), consumedSegments.end(), 0);
                    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                        if (a[r] <= 0.0 || classes[r] == RxnClass::ExactStochastic) continue;
                        const double newMean = a[r] * tau;
                        if (newMean <= 0.0) continue;
                        firings[r] = sampleToInternalTime(
                            r, newMean, classes[r], consumedSegments[r]);
                    }
                    applyFirings(savedState, firings, state);
                    if (postleapPasses(state)) {
                        accepted = true;
                        break;
                    }
                }
            }

            if (!accepted) {
                // Exact single-step MNRM/SSA fallback preserving all queued
                // bridge remainders and ES waiting times.
                state = savedState;
                double dtTaken = 0.0;
                const bool fired = (nonEmptyQueueCount == 0)
                    ? stepExactSsa(state, a, a0, maxTau, elapsed, dtTaken)
                    : stepExactMnrm(state, a, maxTau, elapsed, dtTaken);
                if (!fired) {
                    elapsed += maxTau;
                    if (flushDueCompletions(state, elapsed)) {
                        if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                            hitStopCondition = true;
                            break;
                        }
                        continue;
                    }
                    elapsed = nextOutputElapsed;
                    break;
                }
                const double prevElapsed = elapsed;
                elapsed += dtTaken;
                flushDueCompletions(state, elapsed);
                checkPlaProgress(prevElapsed, elapsed);
                hasPostTau = false;
                if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                    hitStopCondition = true;
                    break;
                }
                continue;
            }

            // Commit consumed internal-time segments on accept; all unused
            // outer bridge remainders stay queued for subsequent steps.
            for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                if (a[r] <= 0.0) continue;
                if (classes[r] == RxnClass::ExactStochastic) {
                    if (fireES && r == esRxn) {
                        consumeWinningEsFiring(r);
                    } else {
                        consumeNoFiringInterval(r, a[r] * tau);
                    }
                } else {
                    for (std::size_t c = 0; c < consumedSegments[r]; ++c) {
                        popFrontSegment(r);
                    }
                }
            }

            if (usePostAdaptiveTau && ((!wasCappedByOutput && !fireES) || wasRejected)) {
                if (config.checkType == PlaConfig::CheckType::PostNeg) {
                    postTau = std::min(std::max(tau * config.q, minTauFloor), maxPostTau);
                } else {
                    if (checkSpeciesEps(savedState, state, config.eps, config.w)) {
                        postTau = std::min(std::max(tau * config.q, minTauFloor), maxPostTau);
                    } else {
                        const double pp = 0.5 * (1.0 + config.p);
                        postTau = std::max(tau * pp, minTauFloor);
                    }
                }
                hasPostTau = true;
            }

            for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
                if (firings[r] > 0.0 && compiledRxns_[r].delay > 0.0) {
                    const double fireOffset = (fireES && r == esRxn) ? tau : (0.5 * tau);
                    pendingCompletions.push({elapsed + fireOffset + compiledRxns_[r].delay, r, firings[r]});
                }
            }

            clampNegatives(state);
            const double prevElapsed = elapsed;
            elapsed += tau;
            flushDueCompletions(state, elapsed);
            checkPlaProgress(prevElapsed, elapsed);
            if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                hitStopCondition = true;
                break;
            }
        }

        const double recordTime = hitStopCondition ? (tStart + elapsed) : nextOutputTime;
        result.timePoints.push_back(recordTime);
        result.concentrations.push_back(state);
        updateObservables(state, obsValues);
        result.observables.push_back(obsValues);

        if (!hitStopCondition && stopIfExpr.has_value() &&
            stopConditionMet(recordTime, state)) {
            hitStopCondition = true;
        }
        if (hitStopCondition) {
            break;
        }
    }

    populateResultFunctions(result);
    saveSessionState();
    return result;
}

} // namespace bng::engine
