#include "PsaSimulator.hpp"
#include "DelayedSemanticsGuard.hpp"
#include "ObservableProjection.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "ast/ExpressionBuiltins.hpp"
#include "parser/ParseBngl.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/CompiledRateLaw.hpp"
#include "compile/Document.hpp"
#include "compile/TotalRate.hpp"
#include "compile/UnitAnalysis.hpp"
#include "io/NetWriter.hpp"
#include "io/TfunReader.hpp"
#include "ast/ReactionRule.hpp"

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

// Delegate to shared compile-owned rate string evaluator
double evaluateRateString(const std::string& rateStr,
                          const std::function<double(const std::string&)>& resolve) {
    return bng::compile::evaluateRateString(rateStr, resolve);
}

bool isParameterOnlyExpression(const ast::Expression& expression,
                               const ast::Model& model,
                               std::set<std::string>& visiting) {
    switch (expression.kind()) {
        case ast::ExpressionKind::Number:
            return true;
        case ast::ExpressionKind::Identifier: {
            const auto& name = expression.name();
            if (!model.getParameters().contains(name) ||
                !visiting.insert(name).second) {
                return false;
            }
            const auto result = isParameterOnlyExpression(
                model.getParameters().get(name).getExpression(), model, visiting);
            visiting.erase(name);
            return result;
        }
        case ast::ExpressionKind::Unary:
        case ast::ExpressionKind::Binary:
            return std::all_of(
                expression.args().begin(), expression.args().end(),
                [&](const auto& child) {
                    return isParameterOnlyExpression(child, model, visiting);
                });
        case ast::ExpressionKind::Function:
        case ast::ExpressionKind::ObservableRef:
        case ast::ExpressionKind::TableFunction:
            return false;
    }
    return false;
}

std::string stripLocalRateTag(std::string rateLaw) {
    const auto local = rateLaw.find("|local:");
    if (local != std::string::npos) {
        rateLaw.erase(local);
    }
    return rateLaw;
}

bool expressionDependsOnTimeImpl(const ast::Expression& expression,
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
                    return expressionDependsOnTimeImpl(child, model, tIsUserSymbol);
                });
    }
    return false;
}

bool expressionDependsOnTime(const ast::Expression& expression,
                             const ast::Model& model,
                             const ast::ModelFunctionEvaluator& fnEval,
                             bool tIsUserSymbol) {
    try {
        const auto expanded = fnEval.expandFunctions(expression);
        return expressionDependsOnTimeImpl(expanded, model, tIsUserSymbol);
    } catch (const std::exception&) {
        return expressionDependsOnTimeImpl(expression, model, tIsUserSymbol);
    }
}

bool expressionUsesObservableImpl(const ast::Expression& expression,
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
                    return expressionUsesObservableImpl(child, obsNames);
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
                    return expressionUsesObservableImpl(child, obsNames);
                });
    }
    return false;
}

std::filesystem::path resolvePsaTfunPath(const std::string& rawPathStr,
                                           const std::filesystem::path& sourceDir) {
    if (rawPathStr.empty()) {
        throw std::runtime_error("PSA tfun: input path must not be empty");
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
            "PSA tfun: input path '" + rawPathStr +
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
                    "PSA tfun: input path '" + rawPathStr +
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
                    "PSA tfun: input path '" + rawPathStr +
                    "' escapes model directory '" + sourceDir.string() + "' via symlink");
            }
            probe = resolvedLink;
        }
        if (hops == 16) {
            throw std::runtime_error(
                "PSA tfun: input path '" + rawPathStr + "' exceeds symlink depth limit");
        }
    }
    std::error_code targetEc;
    auto canonicalTarget = std::filesystem::weakly_canonical(combined, targetEc);
    if (!targetEc && !canonicalTarget.empty()) {
        const auto canonRel = canonicalTarget.lexically_relative(canonicalBase);
        if (!isValidRel(canonRel)) {
            throw std::runtime_error(
                "PSA tfun: input path '" + rawPathStr +
                "' escapes model directory '" + sourceDir.string() + "' via symlink");
        }
    }
    return combined;
}

ast::Expression materializeTfunExpression(const ast::Expression& expr,
                                          const std::filesystem::path& sourceDir) {
    switch (expr.kind()) {
        case ast::ExpressionKind::Number:
        case ast::ExpressionKind::Identifier:
            return expr;
        case ast::ExpressionKind::Unary:
            return ast::Expression::unary(
                expr.name(), materializeTfunExpression(expr.args().front(), sourceDir));
        case ast::ExpressionKind::Binary:
            return ast::Expression::binary(
                expr.name(),
                materializeTfunExpression(expr.args()[0], sourceDir),
                materializeTfunExpression(expr.args()[1], sourceDir));
        case ast::ExpressionKind::Function: {
            std::vector<ast::Expression> args;
            args.reserve(expr.args().size());
            for (const auto& arg : expr.args()) {
                args.push_back(materializeTfunExpression(arg, sourceDir));
            }
            return ast::Expression::function(expr.name(), std::move(args));
        }
        case ast::ExpressionKind::ObservableRef: {
            std::vector<ast::Expression> args;
            args.reserve(expr.args().size());
            for (const auto& arg : expr.args()) {
                args.push_back(materializeTfunExpression(arg, sourceDir));
            }
            return ast::Expression::observableRef(expr.name(), std::move(args));
        }
        case ast::ExpressionKind::TableFunction: {
            if (expr.args().size() != 1) {
                throw std::runtime_error("TFUN expression must have one counter expression");
            }
            auto counter = materializeTfunExpression(expr.args().front(), sourceDir);
            if (!expr.tableFilePath().empty()) {
                auto table = bng::io::TfunReader::read(
                    resolvePsaTfunPath(expr.tableFilePath(), sourceDir).string());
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

bool stripTypedRateLawPrefactor(const std::string& rawRateLaw,
                                double& leadingFactor,
                                std::string& effectiveTail) {
    leadingFactor = 1.0;
    effectiveTail = rawRateLaw;
    std::string work = rawRateLaw;
    auto ws = work.find_first_not_of(" \t\r\n");
    if (ws != std::string::npos) {
        work = work.substr(ws);
    } else {
        return false;
    }
    double accum = 1.0;
    bool parsedAny = false;
    while (true) {
        char* endPtr = nullptr;
        const double val = std::strtod(work.c_str(), &endPtr);
        if (endPtr == work.c_str() || !std::isfinite(val)) break;
        const char* p = endPtr;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p != '*') break;
        ++p;
        while (*p == ' ' || *p == '\t') ++p;
        accum *= val;
        if (!std::isfinite(accum)) return false;
        parsedAny = true;
        work = std::string(p);
    }
    if (!parsedAny) return false;
    std::string wLower = work;
    std::transform(wLower.begin(), wLower.end(), wLower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    auto isWordPrefix = [](const std::string& str, const std::string& kw) {
        if (str.rfind(kw, 0) != 0) return false;
        if (str.size() == kw.size()) return true;
        const char nextC = str[kw.size()];
        return nextC == ' ' || nextC == '\t' || nextC == '\r' || nextC == '\n' || nextC == '(';
    };
    if (isWordPrefix(wLower, "sat") ||
        isWordPrefix(wLower, "mm") ||
        isWordPrefix(wLower, "hill")) {
        leadingFactor = accum;
        effectiveTail = std::move(work);
        return true;
    }
    return false;
}

std::vector<ast::Expression> extractTypedRateLawArgs(
    const ast::Rxn& rxn,
    const std::string& rawRateLaw,
    const std::string& keywordLower,
    std::size_t kwLen) {
    auto matchesKeyword = [&](const std::string& fnName) {
        std::string lo = fnName;
        std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return lo == keywordLower;
    };

    if (rxn.getRateExpression().has_value() &&
        rxn.getRateExpression()->kind() == ast::ExpressionKind::Function &&
        matchesKeyword(rxn.getRateExpression()->name())) {
        return rxn.getRateExpression()->args();
    }

    try {
        const auto parsed = parser::parseExpression(rawRateLaw);
        if (parsed.kind() == ast::ExpressionKind::Function &&
            matchesKeyword(parsed.name())) {
            return parsed.args();
        }
    } catch (...) {
    }

    auto parseArgToken = [](const std::string& text) -> ast::Expression {
        try {
            return parser::parseExpression(text);
        } catch (...) {
            char* end = nullptr;
            const double value = std::strtod(text.c_str(), &end);
            if (end != text.c_str() && end != nullptr && *end == '\0') {
                return ast::Expression::number(value);
            }
            return ast::Expression::identifier(text);
        }
    };

    std::vector<ast::Expression> argExprs;
    std::string cleaned = rawRateLaw;
    auto startP = cleaned.find_first_not_of(" \t\r\n");
    if (startP != std::string::npos) cleaned = cleaned.substr(startP);
    else cleaned.clear();
    auto endP = cleaned.find_last_not_of(" \t\r\n");
    if (endP != std::string::npos) cleaned = cleaned.substr(0, endP + 1);

    if (cleaned.size() >= kwLen) {
        cleaned = cleaned.substr(kwLen);
    } else {
        cleaned.clear();
    }

    startP = cleaned.find_first_not_of(" \t\r\n");
    if (startP != std::string::npos) cleaned = cleaned.substr(startP);
    else cleaned.clear();

    if (!cleaned.empty() && cleaned.front() == '(' && cleaned.back() == ')') {
        cleaned = cleaned.substr(1, cleaned.size() - 2);
        int depth = 0;
        std::size_t segStart = 0;
        for (std::size_t ci = 0; ci <= cleaned.size(); ++ci) {
            if (ci < cleaned.size()) {
                if (cleaned[ci] == '(') ++depth;
                else if (cleaned[ci] == ')' && depth > 0) --depth;
            }
            if (ci == cleaned.size() || (cleaned[ci] == ',' && depth == 0)) {
                std::string tok = cleaned.substr(segStart, ci - segStart);
                auto f = tok.find_first_not_of(" \t\r\n");
                if (f != std::string::npos) {
                    tok.erase(0, f);
                    tok.erase(tok.find_last_not_of(" \t\r\n") + 1);
                    argExprs.push_back(parseArgToken(tok));
                }
                segStart = ci + 1;
            }
        }
    } else {
        std::istringstream rlStream(cleaned);
        std::string tok;
        while (rlStream >> tok) {
            argExprs.push_back(parseArgToken(tok));
        }
    }
    return argExprs;
}

std::vector<double> psaOutputTimes(const OdeOptions& opts) {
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


PsaSimulator::PsaSimulator(const ast::Model& model, const GeneratedNetwork& network,
                           std::filesystem::path sourceDir)
    : model_(model),
      network_(network),
      sourceDir_(std::move(sourceDir)),
      functionEvaluator_(model) {
    requireNoExpressionDelaySemantics(model_, network_, "PSA");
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
}

void PsaSimulator::PropensityTree::assign(const std::vector<double>& values) {
    const std::size_t treeSize = values.size() + 1;
    if (tree_.size() == treeSize) {
        std::fill(tree_.begin(), tree_.end(), 0.0);
    } else {
        tree_.assign(treeSize, 0.0);
    }
    total_ = 0.0;
    for (std::size_t i = 1; i < treeSize; ++i) {
        total_ += values[i - 1];
        tree_[i] += values[i - 1];
        const auto parent = i + (i & (~i + 1));
        if (parent < treeSize) {
            tree_[parent] += tree_[i];
        }
    }
    const std::size_t count = values.size();
    std::size_t bit = 1;
    while (bit <= count / 2) {
        bit <<= 1;
    }
    highestBit_ = (count > 0) ? bit : 0;
}

void PsaSimulator::PropensityTree::add(std::size_t index, double delta) {
    total_ += delta;
    const std::size_t treeSize = tree_.size();
    for (std::size_t i = index + 1; i < treeSize; i += i & (~i + 1)) {
        tree_[i] += delta;
    }
}

std::size_t PsaSimulator::PropensityTree::select(double target) const {
    const std::size_t count = tree_.empty() ? 0 : tree_.size() - 1;
    std::size_t bit = highestBit_;
    std::size_t prefixLength = 0;
    double prefixSum = 0.0;
    while (bit != 0) {
        const auto next = prefixLength + bit;
        if (next <= count && prefixSum + tree_[next] < target) {
            prefixLength = next;
            prefixSum += tree_[next];
        }
        bit >>= 1;
    }
    return prefixLength;
}

void PsaSimulator::compile() {
    nSpecies_ = network_.species.size();
    fixedSpecies_.assign(nSpecies_, 0u);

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
        fixedSpecies_[i] = network_.species.get(i).isConstant() ? 1u : 0u;
    }

    auto paramResolver = [&](const std::string& name) -> double {
        return model_.getParameters().evaluate(name);
    };

    std::unordered_set<std::string> obsNames;
    obsNames.reserve(model_.getObservables().size());
    for (const auto& obs : model_.getObservables()) {
        obsNames.insert(obs.getName());
    }

    for (const auto& comp : model_.getCompartments()) {
        bool isDynamic = comp.isVolumeTimeDependent();
        if (!isDynamic && comp.getVolumeExpression().has_value()) {
            const auto& volExpr = *comp.getVolumeExpression();
            if (expressionDependsOnTime(volExpr, model_, functionEvaluator_, tIsUserSymbol_)) {
                isDynamic = true;
            } else {
                try {
                    const auto expanded = functionEvaluator_.expandFunctions(volExpr);
                    if (expressionUsesObservableImpl(expanded, obsNames)) {
                        isDynamic = true;
                    }
                } catch (const std::exception&) {
                    if (expressionUsesObservableImpl(volExpr, obsNames)) {
                        isDynamic = true;
                    }
                }
            }
        }
        if (isDynamic) {
            throw std::runtime_error(
                "PSA does not support dynamic (time- or state-dependent) compartment volumes ('" +
                comp.getName() + "'); failing closed.");
        }
    }

    // Build per-reaction derived rate maps from NetWriter (scoped rates,
    // FunctionProduct, and Energy BNGL Arrhenius rates + barriers + reservoirs).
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

    struct RuleRateKinds {
        bng::compile::RateLawKind forward = bng::compile::RateLawKind::Expression;
        std::optional<bng::compile::RateLawKind> reverse;
    };
    std::unordered_map<std::string, RuleRateKinds> typedRateKinds;
    for (const auto& rule : model_.getReactionRules()) {
        if (!rule.getRates().empty()) {
            RuleRateKinds kinds;
            kinds.forward = bng::compile::CompiledRateLaw::compile(rule.getRates().front()).kind;
            if (rule.getRates().size() >= 2) {
                kinds.reverse = bng::compile::CompiledRateLaw::compile(rule.getRates()[1]).kind;
            }
            typedRateKinds.emplace(rule.getRuleName(), kinds);
        }
    }
    const auto typedRateKindForOrigin = [&](std::string origin)
        -> std::optional<bng::compile::RateLawKind> {
        if (const auto exact = typedRateKinds.find(origin); exact != typedRateKinds.end()) {
            return exact->second.forward;
        }
        bool isReverse = false;
        if (origin.rfind("_reverse__", 0) == 0) {
            isReverse = true;
            origin = origin.substr(std::string("_reverse__").size());
        } else if (origin.rfind("__reverse__", 0) == 0) {
            isReverse = true;
            origin = origin.substr(std::string("__reverse__").size());
        } else if (!origin.empty() && origin.front() == '_') {
            origin.erase(origin.begin());
        }
        if (origin.size() > std::string("_reverse").size() &&
            origin.rfind("_reverse") == origin.size() - std::string("_reverse").size()) {
            isReverse = true;
            origin.erase(origin.size() - std::string("_reverse").size());
        }
        const auto it = typedRateKinds.find(origin);
        if (it == typedRateKinds.end()) return std::nullopt;
        return isReverse ? it->second.reverse : std::optional<bng::compile::RateLawKind>(it->second.forward);
    };

    compiledRxns_.clear();
    compiledRxns_.reserve(network_.reactions.size());
    std::size_t rxnIndex = 0;
    for (const auto& rxn : network_.reactions.all()) {
        CompiledReaction crxn;
        crxn.reactantIndices = rxn.getReactants();
        crxn.productIndices = rxn.getProducts();
        if (rxn.getDelayExpression()) {
            crxn.delay = delayedTime(*rxn.getDelayExpression(), model_);
        }
        crxn.nonConsuming = rxn.isNonConsuming();
        const std::size_t nReacts = crxn.reactantIndices.size();
        crxn.reactantOffsets.resize(nReacts, 0.0);
        crxn.reactantMultiplicities.resize(nReacts, 1.0);
        for (std::size_t i = 0; i < nReacts; ++i) {
            const std::size_t spec = crxn.reactantIndices[i];
            std::size_t prior = 0;
            std::size_t total = 0;
            for (std::size_t j = 0; j < nReacts; ++j) {
                if (crxn.reactantIndices[j] == spec) {
                    if (j < i) ++prior;
                    ++total;
                }
            }
            crxn.reactantOffsets[i] = static_cast<double>(prior);
            crxn.reactantMultiplicities[i] = static_cast<double>(total);
        }

        const auto& originRuleName = rxn.getOriginRuleName();
        const bool ruleIsTotalRate = bng::compile::isTotalRateReaction(model_, originRuleName);
        crxn.isAbsoluteFlux = bng::compile::isAbsoluteFluxReaction(model_, rxn);
        crxn.isTotalRate = ruleIsTotalRate || crxn.isAbsoluteFlux;
        const bool suppressUnitConv =
            crxn.isTotalRate ||
            bng::compile::suppressesCompartmentUnitConversion(model_, rxn);

        if (crxn.isAbsoluteFlux) {
            std::optional<ast::Expression> expression = rxn.getRateExpression();
            if (!expression.has_value()) {
                auto rateLaw = stripLocalRateTag(rxn.getRateLaw());
                try {
                    expression = parser::parseExpression(rateLaw);
                } catch (const std::exception&) {
                    throw std::runtime_error(
                        "PSA does not support non-constant absolute-flux rate laws; "
                        "failing closed.");
                }
            }
            std::set<std::string> visiting;
            if (!isParameterOnlyExpression(*expression, model_, visiting)) {
                throw std::runtime_error(
                    "PSA does not support state/time-dependent absolute-flux rate "
                    "laws; failing closed.");
            }
        }

        // Per BNG3 TotalRate contract (NetWriter / OdeIntegrator /
        // test_engine_network_factor_agreement), TotalRate omits both the
        // reaction-center symmetry factor and compartment unit conversion.
        double prefactor = 1.0;
        if (!suppressUnitConv) {
            const auto unitFactor =
                bng::io::NetWriter::computeUnitConversionFactor(
                    rxn, model_, network_);
            if (unitFactor.has_value()) {
                prefactor *= *unitFactor;
            }
        }
        if (!crxn.isTotalRate) {
            prefactor *= rxn.getFactor();
        }
        crxn.statFactor = prefactor;

        // Fast path: per-reaction derived rates (Arrhenius, scoped rates, FunctionProduct)
        bool resolvedDerived = false;
        if (const auto rtIt = perRxnDerivedRuntimeRateConstants.find(rxnIndex);
            rtIt != perRxnDerivedRuntimeRateConstants.end()) {
            const double baseValue = rtIt->second;
            if (!std::isfinite(baseValue)) {
                throw std::runtime_error("PSA encountered a non-finite derived reaction rate");
            }
            crxn.rateConstant = prefactor * baseValue;
            resolvedDerived = true;
        } else if (const auto fnIt = perRxnDerivedRateFunctions.find(rxnIndex);
                   fnIt != perRxnDerivedRateFunctions.end()) {
            if (expressionDependsOnTime(fnIt->second, model_, functionEvaluator_, tIsUserSymbol_)) {
                throw std::runtime_error(
                    "PSA does not support explicitly time-dependent rate laws");
            }
            const auto expanded = materializeTfunExpression(
                functionEvaluator_.expandFunctions(fnIt->second), sourceDir_);
            if (expressionUsesObservableImpl(expanded, obsNames)) {
                crxn.usesObservables = true;
                crxn.functionalExpr = expanded;
                crxn.rateConstant = std::numeric_limits<double>::quiet_NaN();
            } else {
                const double baseValue = functionEvaluator_.evaluate(expanded, paramResolver);
                if (!std::isfinite(baseValue)) {
                    throw std::runtime_error("PSA encountered a non-finite derived reaction rate");
                }
                crxn.rateConstant = prefactor * baseValue;
            }
            resolvedDerived = true;
        } else if (const auto drIt = perRxnDerivedRates.find(rxnIndex);
                   drIt != perRxnDerivedRates.end()) {
            const double baseValue = drIt->second.second;
            if (!std::isfinite(baseValue)) {
                throw std::runtime_error("PSA encountered a non-finite derived reaction rate");
            }
            crxn.rateConstant = prefactor * baseValue;
            resolvedDerived = true;
        }

        if (resolvedDerived) {
            compiledRxns_.push_back(std::move(crxn));
            ++rxnIndex;
            continue;
        }

        const std::string rawRateLaw = stripLocalRateTag(rxn.getRateLaw());
        std::string effectiveRawRateLaw = rawRateLaw;
        double leadingTypedFactor = 1.0;

        // Detect Sat / MM / Hill built-in rate laws (matching OdeIntegrator).
        std::optional<bng::compile::RateLawKind> typedKind;
        if (rxn.getRateExpression().has_value()) {
            typedKind = bng::compile::CompiledRateLaw::compile(*rxn.getRateExpression()).kind;
        } else {
            typedKind = typedRateKindForOrigin(originRuleName);
        }
        PsaRateLawKind detectedKind = PsaRateLawKind::Elementary;
        std::string kwLower;
        std::size_t kwLen = 0;
        std::vector<ast::Expression> astTypedArgs;
        std::vector<ast::Expression> astTypedPrefactors;
        if (typedKind.has_value()) {
            switch (*typedKind) {
                case bng::compile::RateLawKind::Saturation:
                    detectedKind = PsaRateLawKind::Saturation;
                    kwLower = "sat";
                    kwLen = 3;
                    break;
                case bng::compile::RateLawKind::MichaelisMenten:
                    detectedKind = PsaRateLawKind::MichaelisMenten;
                    kwLower = "mm";
                    kwLen = 2;
                    break;
                case bng::compile::RateLawKind::Hill:
                    detectedKind = PsaRateLawKind::Hill;
                    kwLower = "hill";
                    kwLen = 4;
                    break;
                default:
                    break;
            }
        }
        if (detectedKind == PsaRateLawKind::Elementary) {
            // Inspect multiplicative AST prefactors (e.g. 2*Sat(k,K), c*MM(k,K),
            // 2*Hill(k,K,2)) when CompiledRateLaw classified the outer expression
            // as RateLawKind::Expression.
            auto extractPrefactoredTyped =
                [&](const auto& self, const ast::Expression& expr) -> bool {
                if (expr.kind() == ast::ExpressionKind::Function) {
                    std::string lo = expr.name();
                    std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
                        return static_cast<char>(std::tolower(c));
                    });
                    if (lo == "sat") {
                        detectedKind = PsaRateLawKind::Saturation;
                        kwLower = "sat";
                        kwLen = 3;
                        astTypedArgs = expr.args();
                        return true;
                    }
                    if (lo == "mm") {
                        detectedKind = PsaRateLawKind::MichaelisMenten;
                        kwLower = "mm";
                        kwLen = 2;
                        astTypedArgs = expr.args();
                        return true;
                    }
                    if (lo == "hill") {
                        detectedKind = PsaRateLawKind::Hill;
                        kwLower = "hill";
                        kwLen = 4;
                        astTypedArgs = expr.args();
                        return true;
                    }
                    return false;
                }
                if (expr.kind() == ast::ExpressionKind::Unary &&
                    expr.name() == "+" && expr.args().size() == 1) {
                    return self(self, expr.args().front());
                }
                if (expr.kind() == ast::ExpressionKind::Binary &&
                    expr.name() == "*" && expr.args().size() == 2) {
                    if (self(self, expr.args()[1])) {
                        astTypedPrefactors.push_back(expr.args()[0]);
                        return true;
                    }
                    if (self(self, expr.args()[0])) {
                        astTypedPrefactors.push_back(expr.args()[1]);
                        return true;
                    }
                }
                return false;
            };
            std::optional<ast::Expression> prefactorCandidate = rxn.getRateExpression();
            if (!prefactorCandidate.has_value()) {
                try {
                    prefactorCandidate = parser::parseExpression(rawRateLaw);
                } catch (...) {}
            }
            if (prefactorCandidate.has_value()) {
                const auto expandedCandidate =
                    functionEvaluator_.expandFunctions(*prefactorCandidate);
                extractPrefactoredTyped(extractPrefactoredTyped, expandedCandidate);
            }
        }
        if (detectedKind == PsaRateLawKind::Elementary) {
            std::string tail;
            double strippedFactor = 1.0;
            if (stripTypedRateLawPrefactor(rawRateLaw, strippedFactor, tail)) {
                leadingTypedFactor = strippedFactor;
                effectiveRawRateLaw = std::move(tail);
            }
            std::string rlLower = effectiveRawRateLaw;
            const auto first = rlLower.find_first_not_of(" \t\r\n");
            if (first != std::string::npos) rlLower = rlLower.substr(first);
            std::transform(rlLower.begin(), rlLower.end(), rlLower.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            auto isWordPrefix = [&](const std::string& kw) {
                if (rlLower.rfind(kw, 0) != 0) return false;
                if (rlLower.size() == kw.size()) return true;
                const char nextC = rlLower[kw.size()];
                return nextC == ' ' || nextC == '\t' || nextC == '\r' || nextC == '\n' || nextC == '(';
            };
            if (isWordPrefix("sat")) {
                detectedKind = PsaRateLawKind::Saturation;
                kwLower = "sat";
                kwLen = 3;
            } else if (isWordPrefix("mm")) {
                detectedKind = PsaRateLawKind::MichaelisMenten;
                kwLower = "mm";
                kwLen = 2;
            } else if (isWordPrefix("hill")) {
                detectedKind = PsaRateLawKind::Hill;
                kwLower = "hill";
                kwLen = 4;
            }
        }

        if (detectedKind != PsaRateLawKind::Elementary) {
            if (leadingTypedFactor != 1.0) {
                crxn.statFactor *= leadingTypedFactor;
            }
            bool prefactorUsesObs = false;
            std::optional<ast::Expression> dynamicPrefactorExpr;
            for (const auto& prefExpr : astTypedPrefactors) {
                if (expressionDependsOnTime(prefExpr, model_, functionEvaluator_, tIsUserSymbol_)) {
                    throw std::runtime_error(
                        "PSA does not support explicitly time-dependent rate laws");
                }
                auto expandedPref = materializeTfunExpression(
                    functionEvaluator_.expandFunctions(prefExpr), sourceDir_);
                if (expressionUsesObservableImpl(expandedPref, obsNames)) {
                    prefactorUsesObs = true;
                    dynamicPrefactorExpr = dynamicPrefactorExpr.has_value()
                        ? ast::Expression::binary("*", std::move(*dynamicPrefactorExpr),
                                                  std::move(expandedPref))
                        : std::move(expandedPref);
                } else {
                    const double prefVal =
                        functionEvaluator_.evaluate(expandedPref, paramResolver);
                    if (!std::isfinite(prefVal)) {
                        throw std::runtime_error(
                            "PSA encountered a non-finite prefactor on " + kwLower + " rate law");
                    }
                    crxn.statFactor *= prefVal;
                }
            }
            auto argExprs = !astTypedArgs.empty()
                ? std::move(astTypedArgs)
                : extractTypedRateLawArgs(rxn, effectiveRawRateLaw, kwLower, kwLen);
            const bool isMM = (detectedKind == PsaRateLawKind::MichaelisMenten);
            const bool isHill = (detectedKind == PsaRateLawKind::Hill);
            if (argExprs.empty()) {
                throw std::runtime_error(
                    "PSA encountered a " + kwLower + " rate law with no arguments");
            }
            if (((isMM && argExprs.size() < 3) || (isHill && argExprs.size() < 4)) &&
                crxn.reactantIndices.empty()) {
                throw std::runtime_error(
                    "PSA encountered a " + kwLower + " rate law without reactants");
            }
            if (isMM && argExprs.size() == 2 && crxn.reactantIndices.size() >= 2) {
                for (std::size_t ri = 1; ri < crxn.reactantIndices.size(); ++ri) {
                    if (crxn.reactantIndices[0] == crxn.reactantIndices[ri]) {
                        throw std::runtime_error(
                            "MM(kcat,Km) with identical substrate and enzyme reactants is unsupported; "
                            "canonical BioNetGen rejects this rate-law configuration");
                    }
                }
            }
            if (isHill && argExprs.size() < 2) {
                throw std::runtime_error("PSA Hill rate law requires at least 2 arguments");
            }
            if (isMM && argExprs.size() < 2) {
                throw std::runtime_error("PSA MM rate law requires at least 2 arguments");
            }

            bool anyUsesObs = prefactorUsesObs;
            std::vector<ast::Expression> expandedArgs;
            expandedArgs.reserve(argExprs.size());
            for (const auto& argExpr : argExprs) {
                if (expressionDependsOnTime(argExpr, model_, functionEvaluator_, tIsUserSymbol_)) {
                    throw std::runtime_error(
                        "PSA does not support explicitly time-dependent rate laws");
                }
                auto expanded = materializeTfunExpression(
                    functionEvaluator_.expandFunctions(argExpr), sourceDir_);
                if (expressionUsesObservableImpl(expanded, obsNames)) {
                    anyUsesObs = true;
                }
                expandedArgs.push_back(std::move(expanded));
            }

            crxn.rateLawKind = detectedKind;
            crxn.usesObservables = anyUsesObs;
            if (dynamicPrefactorExpr.has_value()) {
                crxn.functionalExpr = std::move(*dynamicPrefactorExpr);
            }
            if (anyUsesObs) {
                crxn.rateLawArgExprs = std::move(expandedArgs);
                crxn.rateConstant = std::numeric_limits<double>::quiet_NaN();
            } else {
                crxn.staticRateLawArgs.reserve(expandedArgs.size());
                for (const auto& expanded : expandedArgs) {
                    const double val = functionEvaluator_.evaluate(expanded, paramResolver);
                    if (!std::isfinite(val)) {
                        throw std::runtime_error(
                            "PSA encountered a non-finite argument in " + kwLower + " rate law");
                    }
                    crxn.staticRateLawArgs.push_back(val);
                }
            }
            compiledRxns_.push_back(std::move(crxn));
            ++rxnIndex;
            continue;
        }

        std::optional<ast::Expression> parsedRate = rxn.getRateExpression();
        if (!parsedRate.has_value()) {
            char* endPtr = nullptr;
            const double numericVal = std::strtod(rawRateLaw.c_str(), &endPtr);
            if (endPtr != rawRateLaw.c_str() && endPtr != nullptr) {
                while (*endPtr != '\0' &&
                       std::isspace(static_cast<unsigned char>(*endPtr))) {
                    ++endPtr;
                }
                if (*endPtr == '\0' && std::isfinite(numericVal)) {
                    parsedRate = ast::Expression::number(numericVal);
                }
            }
        }
        if (!parsedRate.has_value()) {
            try {
                parsedRate = parser::parseExpression(rawRateLaw);
            } catch (const std::exception&) {
                // Keep the narrow legacy parser for old rate spellings that the
                // shared BNGL expression parser does not accept.
            }
        }
        if (parsedRate.has_value()) {
            if (parsedRate->kind() == ast::ExpressionKind::Number) {
                const double baseValue = parsedRate->numberValue();
                if (!std::isfinite(baseValue)) {
                    throw std::runtime_error("PSA encountered a non-finite reaction rate constant");
                }
                crxn.rateConstant = prefactor * baseValue;
            } else {
                if (expressionDependsOnTime(*parsedRate, model_, functionEvaluator_, tIsUserSymbol_)) {
                    throw std::runtime_error(
                        "PSA does not support explicitly time-dependent rate laws");
                }
                const auto expanded = materializeTfunExpression(
                    functionEvaluator_.expandFunctions(*parsedRate), sourceDir_);
                if (expressionUsesObservableImpl(expanded, obsNames)) {
                    crxn.usesObservables = true;
                    crxn.functionalExpr = expanded;
                    crxn.rateConstant = std::numeric_limits<double>::quiet_NaN();
                } else {
                    const double baseValue =
                        functionEvaluator_.evaluate(expanded, paramResolver);
                    if (!std::isfinite(baseValue)) {
                        throw std::runtime_error("PSA encountered a non-finite reaction rate constant");
                    }
                    crxn.rateConstant = prefactor * baseValue;
                }
            }
        } else {
            const double baseValue = evaluateRateString(rawRateLaw, paramResolver);
            if (!std::isfinite(baseValue)) {
                throw std::runtime_error("PSA encountered a non-finite reaction rate constant");
            }
            crxn.rateConstant = prefactor * baseValue;
        }

        compiledRxns_.push_back(std::move(crxn));
        ++rxnIndex;
    }

    nReactions_ = compiledRxns_.size();
    compileGroups();
    createUpdateLists();
}

void PsaSimulator::compileGroups() {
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

void PsaSimulator::createUpdateLists() {
    // Build dependency lists: for each reaction, determine which reactions
    // need propensity updates when it fires.
    // This mirrors create_update_lists() from network.cpp.

    // Step 1: Build species-to-reaction adjacency lists using flat vectors.
    std::vector<std::vector<std::size_t>> asReactant(nSpecies_);
    std::vector<std::vector<std::size_t>> asProduct(nSpecies_);
    std::vector<std::size_t> functionalRxns;
    for (std::size_t r = 0; r < nReactions_; ++r) {
        for (const auto idx : compiledRxns_[r].reactantIndices) {
            asReactant[idx].push_back(r);
        }
        for (const auto idx : compiledRxns_[r].productIndices) {
            asProduct[idx].push_back(r);
        }
        if (compiledRxns_[r].usesObservables) {
            functionalRxns.push_back(r);
        }
    }
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        auto& ar = asReactant[s];
        ar.erase(std::unique(ar.begin(), ar.end()), ar.end());
        auto& ap = asProduct[s];
        ap.erase(std::unique(ap.begin(), ap.end()), ap.end());
    }

    // Step 2: For each reaction, collect all dependent reactions via sort+unique.
    rxnUpdateRxn_.assign(nReactions_, {});
    std::vector<std::size_t> depRxns;
    for (std::size_t r = 0; r < nReactions_; ++r) {
        depRxns.clear();
        for (const auto idx : compiledRxns_[r].reactantIndices) {
            depRxns.insert(depRxns.end(), asReactant[idx].begin(), asReactant[idx].end());
            depRxns.insert(depRxns.end(), asProduct[idx].begin(), asProduct[idx].end());
        }
        for (const auto idx : compiledRxns_[r].productIndices) {
            depRxns.insert(depRxns.end(), asReactant[idx].begin(), asReactant[idx].end());
            depRxns.insert(depRxns.end(), asProduct[idx].begin(), asProduct[idx].end());
        }
        if (!functionalRxns.empty()) {
            depRxns.insert(depRxns.end(), functionalRxns.begin(), functionalRxns.end());
        }
        std::sort(depRxns.begin(), depRxns.end());
        depRxns.erase(std::unique(depRxns.begin(), depRxns.end()), depRxns.end());
        rxnUpdateRxn_[r] = depRxns;
    }
}

namespace {

/* Scaling factor of a reaction for the partial scaling algorithm (PSA):
 * floor(Nmin/poplevel), where Nmin is the smallest population among the
 * reaction's reactants (and its products, if pScaleChecker is set), and 1 if
 * any of those populations is below 2*poplevel (Lin, Feng & Hlavacek, J Chem
 * Phys 150:244101, 2019, Eq. 9). A reaction with no reactants, such as 0 -> A,
 * is scaled by its products whether or not pScaleChecker is set; one with no
 * reactants and no products is not scaled. Matches bionetgen #358.
 *
 * In addition, for every reactant r with stoichiometric multiplicity m_r,
 * enforce m_r * s <= state[r] (i.e. s <= floor(state[r] / m_r)). This
 * guarantees both exact mass conservation (firing never drives a reactant
 * negative even when poplevel <= m_r or poplevel < 1) and that the scaled
 * combinatorial factor (state[r] / s - (m_r - 1)) stays strictly positive
 * whenever state[r] >= m_r (never freezing homotypic reactions). */
double psaScaling(const std::vector<std::size_t>& reactants,
                  const std::vector<double>& reactantMultiplicities,
                  const std::vector<std::size_t>& products,
                  const std::vector<double>& state,
                  double poplevel,
                  bool pScaleChecker) {
    const double upperBound = 2.0 * poplevel;
    double tempPop = -1.0;
    double maxAllowedScaling = std::numeric_limits<double>::infinity();

    const std::size_t nReactants = reactants.size();
    for (std::size_t i = 0; i < nReactants; ++i) {
        const double x = state[reactants[i]];
        if (x < upperBound) return 1.0;
        if (tempPop < 0.0 || x < tempPop) tempPop = x;
        const double mult = reactantMultiplicities[i];
        if (mult >= 1.0) {
            const double cap = (mult == 1.0) ? std::floor(x) : std::floor(x / mult);
            if (cap < 1.0) return 1.0;
            if (cap < maxAllowedScaling) maxAllowedScaling = cap;
        }
    }
    if (pScaleChecker || nReactants == 0) {
        for (const auto pi : products) {
            const double x = state[pi];
            if (x < upperBound) return 1.0;
            if (tempPop < 0.0 || x < tempPop) tempPop = x;
        }
    }
    if (tempPop < 0.0) return 1.0;
    double scaling = std::floor(tempPop / poplevel);
    if (scaling > maxAllowedScaling) {
        scaling = maxAllowedScaling;
    }
    if (!std::isfinite(scaling)) {
        throw std::runtime_error("PSA scaling factor overflowed finite double range");
    }
    return scaling < 1.0 ? 1.0 : scaling;
}

double computeScaledElementaryPropensity(double baseRate,
                                         const std::vector<std::size_t>& reactants,
                                         const std::vector<double>& reactantOffsets,
                                         const std::vector<double>& reactantMultiplicities,
                                         const std::vector<std::size_t>& products,
                                         const std::vector<double>& state,
                                         double poplevel,
                                         bool pScaleChecker,
                                         double& scaling) {
    const std::size_t nReactants = reactants.size();
    if (poplevel <= 0.0) {
        scaling = 1.0;
        if (nReactants == 1) {
            const double x = state[reactants[0]];
            const double rate = (x > 0.0) ? (baseRate * x) : 0.0;
            if (!std::isfinite(rate)) {
                throw std::runtime_error("PSA produced a non-finite elementary reaction propensity");
            }
            return rate < 0.0 ? 0.0 : rate;
        }
        double rate = baseRate;
        for (std::size_t i = 0; i < nReactants; ++i) {
            const double eff = state[reactants[i]] - reactantOffsets[i];
            if (eff <= 0.0) return 0.0;
            rate *= eff;
        }
        if (!std::isfinite(rate)) {
            throw std::runtime_error("PSA produced a non-finite elementary reaction propensity");
        }
        return rate < 0.0 ? 0.0 : rate;
    }

    scaling = psaScaling(
        reactants, reactantMultiplicities, products, state, poplevel, pScaleChecker);

    double rate = baseRate;
    const double invScaling = 1.0 / scaling;
    for (std::size_t i = 0; i < nReactants; ++i) {
        const double eff = state[reactants[i]] * invScaling - reactantOffsets[i];
        if (eff <= 0.0) return 0.0;
        rate *= eff;
    }
    if (nReactants == 0) {
        rate *= invScaling;
    } else {
        for (std::size_t k = 1; k < nReactants; ++k) {
            rate *= scaling;
        }
    }
    if (!std::isfinite(rate)) {
        throw std::runtime_error("PSA produced a non-finite elementary reaction propensity");
    }
    return rate < 0.0 ? 0.0 : rate;
}

double computeScaledTypedPropensity(
    double statFactor,
    const std::vector<std::size_t>& reactants,
    const std::vector<double>& reactantOffsets,
    const std::vector<double>& reactantMultiplicities,
    const std::vector<std::size_t>& products,
    const std::vector<std::uint8_t>& fixedSpecies,
    const std::vector<double>& state,
    const std::vector<double>& args,
    int rateLawKindInt,
    double poplevel,
    bool pScaleChecker,
    double& scaling) {
    scaling = (poplevel <= 0.0)
        ? 1.0
        : psaScaling(reactants, reactantMultiplicities, products, state, poplevel, pScaleChecker);

    const std::size_t nReactants = reactants.size();

    double unscaled = 0.0;
    if (rateLawKindInt == 1) {
        // Saturation: Sat(k) or Sat(k, K1, ..., KN)
        if (args.size() == 1) {
            for (std::size_t i = 0; i < nReactants; ++i) {
                if (reactants[i] < fixedSpecies.size() && fixedSpecies[reactants[i]] != 0u) continue;
                const double required = reactantOffsets[i] + 1.0;
                if (state[reactants[i]] < required) return 0.0;
            }
            unscaled = statFactor * args[0];
        } else {
            const std::size_t nDenom = std::min(args.size() - 1, nReactants);
            double rate = statFactor * args[0];
            if (!std::isfinite(rate)) {
                throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
            }
            for (std::size_t i = 0; i < nDenom; ++i) {
                const double x = state[reactants[i]];
                const double n = reactantOffsets[i];
                const double rawEff = x - scaling * n;
                if (!std::isfinite(rawEff) || std::isnan(args[i + 1])) {
                    throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
                }
                const double eff = (rawEff < 0.0) ? 0.0 : rawEff;
                if (eff <= 0.0) return 0.0;
                if (n == 0.0) {
                    if (args[i + 1] == 0.0) continue;
                    rate = ast::builtins::evaluateSaturation(rate, args[i + 1], eff);
                } else {
                    const double scale = std::max(std::abs(args[i + 1]), std::abs(x));
                    if (scale == 0.0) return 0.0;
                    const double denomHat = (args[i + 1] / scale) + (x / scale);
                    if (denomHat == 0.0) return 0.0;
                    rate = (rate / scale) * (eff / denomHat);
                }
            }
            for (std::size_t i = nDenom; i < nReactants; ++i) {
                const double x = state[reactants[i]];
                const double n = reactantOffsets[i];
                const double rawEff = x - scaling * n;
                if (!std::isfinite(rawEff)) {
                    throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
                }
                rate *= (rawEff < 0.0) ? 0.0 : rawEff;
            }
            unscaled = rate;
        }
    } else if (rateLawKindInt == 2) {
        // Michaelis-Menten: MM(kcat, Km), MM(Vmax, Km, S), or MM(kcat, Km, St, Et)
        auto evalSelfConsistentMM = [](double kcat, double km, double st, double et) -> double {
            return ast::builtins::evaluateMichaelisMenten4(kcat, km, st, et);
        };
        if (args.size() >= 4) {
            // Gate on availability of every non-constant reactant so mass is conserved.
            for (std::size_t i = 0; i < nReactants; ++i) {
                if (reactants[i] < fixedSpecies.size() && fixedSpecies[reactants[i]] != 0u) continue;
                const double required = reactantOffsets[i] + 1.0;
                if (state[reactants[i]] < required) return 0.0;
            }
            unscaled = statFactor * evalSelfConsistentMM(args[0], args[1], args[2], args[3]);
        } else if (args.size() >= 3) {
            // Gate on availability of every non-constant reactant so mass is conserved.
            for (std::size_t i = 0; i < nReactants; ++i) {
                if (reactants[i] < fixedSpecies.size() && fixedSpecies[reactants[i]] != 0u) continue;
                const double required = reactantOffsets[i] + 1.0;
                if (state[reactants[i]] < required) return 0.0;
            }
            const double vmax = args[0];
            const double km = args[1];
            const double sVal = args[2];
            unscaled = statFactor * ast::builtins::evaluateSaturation(vmax, km, sVal);
        } else if (nReactants >= 2) {
            const double kcat = args[0];
            const double km = args[1];
            const double st = state[reactants[0]];
            double et = 0.0;
            for (std::size_t i = 1; i < nReactants; ++i) {
                et += state[reactants[i]];
            }
            if (std::isnan(kcat) || std::isnan(km) || !std::isfinite(st) || !std::isfinite(et)) {
                throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
            }
            if (st <= 0.0 || et <= 0.0) return 0.0;
            for (std::size_t i = 0; i < nReactants; ++i) {
                if (reactants[i] < fixedSpecies.size() && fixedSpecies[reactants[i]] != 0u) continue;
                const double required = reactantOffsets[i] + 1.0;
                if (state[reactants[i]] < required) return 0.0;
            }
            unscaled = statFactor * evalSelfConsistentMM(kcat, km, st, et);
        } else if (nReactants == 1) {
            const double kcat = args[0];
            const double km = args[1];
            const double st = state[reactants[0]];
            if (std::isnan(kcat) || std::isnan(km) || !std::isfinite(st)) {
                throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
            }
            if (km < 0.0 && st <= -km) return 0.0;
            unscaled = statFactor * ast::builtins::evaluateSaturation(kcat, km, st);
        }
    } else if (rateLawKindInt == 3) {
        // Hill: Hill(Vmax, Kh, n) or Hill(Vmax, Kh, n, S)
        if (args.size() < 2) return 0.0;
        const bool hasExplicitSubstrate = (args.size() >= 4);
        if (!hasExplicitSubstrate && nReactants == 0) return 0.0;
        if (hasExplicitSubstrate) {
            // Gate on availability of every non-constant reactant so mass is conserved.
            for (std::size_t i = 0; i < nReactants; ++i) {
                if (reactants[i] < fixedSpecies.size() && fixedSpecies[reactants[i]] != 0u) continue;
                const double required = reactantOffsets[i] + 1.0;
                if (state[reactants[i]] < required) return 0.0;
            }
        }
        const double vmax = args[0];
        const double kh = args[1];
        const double nExp = (args.size() >= 3) ? args[2] : 1.0;
        const double sVal = hasExplicitSubstrate ? args[3] : state[reactants[0]];
        if (!std::isfinite(sVal) || !std::isfinite(vmax) ||
            !std::isfinite(kh) || !std::isfinite(nExp)) {
            throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
        }
        if (sVal <= 0.0) {
            return 0.0;
        }
        const double hillRate = ast::builtins::evaluateHillRate(vmax, kh, nExp, sVal);
        if (!std::isfinite(hillRate)) {
            throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
        }
        double rate = statFactor * hillRate;
        if (!hasExplicitSubstrate) {
            for (std::size_t i = 1; i < nReactants; ++i) {
                const double n = reactantOffsets[i];
                const double rawEff = state[reactants[i]] - scaling * n;
                if (!std::isfinite(rawEff)) {
                    throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
                }
                rate *= (rawEff < 0.0) ? 0.0 : rawEff;
            }
        }
        unscaled = rate;
    }

    const double scaled = unscaled / scaling;
    if (!std::isfinite(scaled)) {
        throw std::runtime_error("PSA produced a non-finite typed reaction propensity");
    }
    return (scaled > 0.0) ? scaled : 0.0;
}

} // anonymous namespace

double PsaSimulator::rxnRateScaled(std::size_t rxnIdx,
                                     const std::vector<double>& state,
                                     double poplevel, bool pScaleChecker,
                                     double& scaling) const {
    const auto& rxn = compiledRxns_[rxnIdx];
    const auto& reactants = rxn.reactantIndices;
    const auto& products = rxn.productIndices;
    const std::size_t nReactants = reactants.size();

    if (rxn.rateLawKind != PsaRateLawKind::Elementary) {
        return computeScaledTypedPropensity(
            rxn.statFactor, reactants, rxn.reactantOffsets,
            rxn.reactantMultiplicities, products, fixedSpecies_, state,
            rxn.staticRateLawArgs, static_cast<int>(rxn.rateLawKind),
            poplevel, pScaleChecker, scaling);
    }

    // Absolute SBML fluxes already include reactant dependence. Authored
    // TotalRate rules still use finite-network reactant counts, with their
    // symmetry factor set to one during compilation.
    if (rxn.isAbsoluteFlux) {
        scaling = 1.0;
        for (std::size_t i = 0; i < nReactants; ++i) {
            if (reactants[i] < fixedSpecies_.size() && fixedSpecies_[reactants[i]] != 0u) continue;
            const double required = rxn.reactantOffsets[i] + 1.0;
            if (state[reactants[i]] < required) return 0.0;
        }
        return rxn.rateConstant < 0.0 ? 0.0 : rxn.rateConstant;
    }

    return computeScaledElementaryPropensity(
        rxn.rateConstant, reactants, rxn.reactantOffsets,
        rxn.reactantMultiplicities, products, state, poplevel, pScaleChecker,
        scaling);
}

bool PsaSimulator::updateConcentrationsPsa(std::size_t irxn,
                                             std::vector<double>& state,
                                             const std::vector<double>& scaling) const {
    // Faithful port of update_concentrations_psa() from network.cpp.
    // Concentration changes by +/- s[irxn] instead of +/- 1.
    const int threshOcc = 10;
    bool forceUpdate = false;
    const auto& rxn = compiledRxns_[irxn];
    const double s = scaling[irxn];

    // Loop over reactants: decrease by s
    for (const auto ri : rxn.reactantIndices) {
        if (fixedSpecies_[ri] == 0u) {
            const double prev = state[ri];
            const double next = prev - s;
            if (s > 0.0 && prev > 0.0 && next == prev) {
                throw std::runtime_error(
                    "PSA discrete population exceeds floating-point precision for "
                    "step size s; cannot decrement without stagnation");
            }
            state[ri] = next;
            if (state[ri] < 0.0) {
                state[ri] = 0.0;  // Guard against floating-point rounding only
            }
            if (state[ri] < threshOcc) {
                forceUpdate = true;
            }
        }
    }

    // Loop over products: increase by s
    for (const auto pi : rxn.productIndices) {
        if (fixedSpecies_[pi] == 0u) {
            state[pi] += s;
            if (state[pi] <= threshOcc) {
                forceUpdate = true;
            }
        }
    }

    return forceUpdate;
}

void PsaSimulator::updateRxnRatesPsa(std::size_t irxn,
                                       std::vector<double>& propensities,
                                       std::vector<double>& scaling,
                                       double& aTot,
                                       const std::vector<double>& state,
                                       double poplevel,
                                       bool pScaleChecker,
                                       PropensityTree& propensityTree) const {
    // Faithful port of update_rxn_rates_psa() from network.cpp.
    // Recompute propensities only for reactions in the dependency list of irxn.

    for (const auto jrxn : rxnUpdateRxn_[irxn]) {
        const double anew = rxnRateScaled(jrxn, state, poplevel, pScaleChecker, scaling[jrxn]);
        const double delta = anew - propensities[jrxn];
        if (delta != 0.0) {
            aTot += delta;
            propensityTree.add(jrxn, delta);
            propensities[jrxn] = anew;
        }
    }

    // Error check: recalculate if a_tot goes non-positive (floating point drift)
    if (aTot <= 0.0 && nReactions_ > 0) {
        aTot = 0.0;
        for (std::size_t i = 0; i < nReactions_; ++i) {
            aTot += propensities[i];
        }
        propensityTree.assign(propensities);
        if (aTot < 0.0) {
            aTot = 0.0;
        }
    }
}

std::size_t PsaSimulator::selectNextRxn(const PropensityTree& propensityTree,
                                       std::mt19937_64& rng) const {
    const double total = propensityTree.total();
    if (total <= 0.0) {
        return nReactions_;
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double fraction = dist(rng);
    while (fraction == 0.0 || fraction == 1.0) {
        fraction = dist(rng);
    }
    return propensityTree.select(fraction * total);
}

void PsaSimulator::updateObservables(const std::vector<double>& state,
                                      std::vector<double>& obsValues) const {
    obsValues.resize(compiledGroups_.size());
    for (std::size_t g = 0; g < compiledGroups_.size(); ++g) {
        double val = 0.0;
        for (const auto& [idx, weight] : compiledGroups_[g].entries) {
            val += weight * state[idx];
        }
        obsValues[g] = val;
    }
}

OdeResult PsaSimulator::simulate(const OdeOptions& opts, double poplevel,
                                  bool pScaleChecker) {
    // Faithful port of init_adaptive_scaling_network() + adaptive_scaling_network()
    // from network.cpp, with exact periodic Fenwick/aTot rebuild (Hlavacek #123),
    // Sat/MM/Hill scaling, stop_if support, and observable-dependent functional rates.

    if (const auto decision = bng::compile::poplevelDecisionError(poplevel)) {
        throw std::runtime_error(*decision);
    }

    const std::vector<double> targetTimes = psaOutputTimes(opts);

    // Parse optional stop_if condition
    std::optional<ast::Expression> stopIfExpr;
    if (!opts.stopIf.empty()) {
        try {
            stopIfExpr = materializeTfunExpression(
                functionEvaluator_.expandFunctions(parser::parseExpression(opts.stopIf)),
                sourceDir_);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "Failed to parse stop_if expression: " + std::string(error.what()));
        }
    }

    // Seed RNG: resume SimulationSession RNG across continue=>1 phases when
    // no explicit new seed is supplied (matching OdeIntegrator::integrateSSA).
    auto session = network_.snapshotSimulationSession();
    std::mt19937_64 rng;
    if (opts.continueSimulation && opts.seed == 0 && session.rngInitialized) {
        rng = session.rng;
    } else if (opts.seed > 0) {
        rng.seed(opts.seed);
    } else {
        std::random_device rd;
        rng.seed(rd());
    }
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    std::vector<std::optional<ast::Expression>> resultFunctions;
    for (const auto& fn : model_.getFunctions()) {
        if (fn.getArgs().empty() && isResultFunction(fn.getName())) {
            try {
                resultFunctions.push_back(materializeTfunExpression(
                    functionEvaluator_.expandFunctions(fn.getExpression()), sourceDir_));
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

    double evalTime = opts.tStart / modelTimeScale_;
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
                    fnValues.push_back(
                        functionEvaluator_.evaluate(*fnExpr, dynResolver, evalTime));
                } catch (const std::exception&) {
                    fnValues.push_back(0.0);
                }
            }
        }
    };

    // Initialize concentration array: round discrete participating species to
    // nearest integer while preserving fractional constant/spectator species
    // used only in functional rates (matching OdeIntegrator::integrateSSA).
    std::vector<bool> participatesInPsa(nSpecies_, false);
    for (const auto& rxn : compiledRxns_) {
        for (const auto idx : rxn.reactantIndices) {
            if (idx < nSpecies_) participatesInPsa[idx] = true;
        }
        for (const auto idx : rxn.productIndices) {
            if (idx < nSpecies_) participatesInPsa[idx] = true;
        }
    }
    std::vector<double> c(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        const double raw = network_.species.get(i).getAmount();
        c[i] = participatesInPsa[i] ? std::round(raw) : raw;
    }
    if (hasFunctional || stopIfExpr.has_value()) {
        updateObservables(c, currentObs);
    }

    auto stopConditionMet = [&](double checkTime, bool refreshObs) -> bool {
        if (!stopIfExpr.has_value()) return false;
        if (refreshObs) {
            updateObservables(c, currentObs);
        }
        evalTime = checkTime / modelTimeScale_;
        try {
            const double value = functionEvaluator_.evaluate(*stopIfExpr, dynResolver, evalTime);
            return value != 0.0 && !std::isnan(value);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "Failed to evaluate stop_if expression '" +
                opts.stopIf + "': " + error.what());
        }
    };

    auto evalPropensity = [&](std::size_t rxnIdx, double& rxnScaling) -> double {
        const auto& rxn = compiledRxns_[rxnIdx];
        if (!rxn.usesObservables) {
            return rxnRateScaled(rxnIdx, c, poplevel, pScaleChecker, rxnScaling);
        }
        if (rxn.rateLawKind != PsaRateLawKind::Elementary) {
            double effStatFactor = rxn.statFactor;
            if (rxn.functionalExpr.has_value()) {
                const double prefVal =
                    functionEvaluator_.evaluate(*rxn.functionalExpr, dynResolver);
                if (!std::isfinite(prefVal)) {
                    throw std::runtime_error(
                        "PSA produced a non-finite functional prefactor for reaction " +
                        std::to_string(rxnIdx + 1));
                }
                effStatFactor *= prefVal;
            }
            std::vector<double> evalArgs;
            evalArgs.reserve(rxn.rateLawArgExprs.size());
            for (const auto& argExpr : rxn.rateLawArgExprs) {
                const double v = functionEvaluator_.evaluate(argExpr, dynResolver);
                if (!std::isfinite(v)) {
                    throw std::runtime_error(
                        "PSA produced a non-finite functional rate argument for reaction " +
                        std::to_string(rxnIdx + 1));
                }
                evalArgs.push_back(v);
            }
            return computeScaledTypedPropensity(
                effStatFactor, rxn.reactantIndices, rxn.reactantOffsets,
                rxn.reactantMultiplicities, rxn.productIndices,
                fixedSpecies_, c, evalArgs, static_cast<int>(rxn.rateLawKind),
                poplevel, pScaleChecker, rxnScaling);
        }
        const double baseVal = functionEvaluator_.evaluate(*rxn.functionalExpr, dynResolver);
        if (!std::isfinite(baseVal)) {
            throw std::runtime_error(
                "PSA produced a non-finite functional rate coefficient for reaction " +
                std::to_string(rxnIdx + 1));
        }
        const double effRate = rxn.statFactor * baseVal;
        return computeScaledElementaryPropensity(
            effRate, rxn.reactantIndices, rxn.reactantOffsets,
            rxn.reactantMultiplicities, rxn.productIndices,
            c, poplevel, pScaleChecker, rxnScaling);
    };

    // Initialize scaling factor and propensity arrays
    std::vector<double> s(nReactions_, 1.0);
    std::vector<double> a(nReactions_, 0.0);
    double aTot = 0.0;
    for (std::size_t i = 0; i < nReactions_; ++i) {
        a[i] = evalPropensity(i, s[i]);
        aTot += a[i];
    }
    if (!std::isfinite(aTot)) {
        throw std::runtime_error("PSA produced non-finite total propensity");
    }
    PropensityTree propensityTree;
    propensityTree.assign(a);

    double peakATot = aTot;
    std::size_t stepsSinceRebuild = 0;
    constexpr std::size_t kRebuildInterval = 4096;
    auto rebuildPropensityTotals = [&]() {
        double exactTotal = 0.0;
        for (std::size_t i = 0; i < nReactions_; ++i) {
            if (!std::isfinite(a[i])) {
                throw std::runtime_error("PSA produced a non-finite reaction propensity");
            }
            if (a[i] < 0.0) a[i] = 0.0;
            exactTotal += a[i];
        }
        if (!std::isfinite(exactTotal)) {
            throw std::runtime_error("PSA produced non-finite total propensity");
        }
        aTot = exactTotal;
        propensityTree.assign(a);
        peakATot = aTot;
        stepsSinceRebuild = 0;
    };

    // === PREPARE OUTPUT ===

    OdeResult result;
    result.timePoints.reserve(targetTimes.size());
    result.concentrations.reserve(targetTimes.size());

    // Advance the simulation clock in relative elapsed coordinates [0, totalSpan]
    // so large absolute clock origins (e.g. t_start = 1e14 where dt < ulp(t_start))
    // never freeze output intervals into ULP staircases.
    const double tOrigin = opts.tStart;
    const double totalSpan = std::max(0.0, opts.tEnd - opts.tStart);
    std::vector<double> targetElapsed(targetTimes.size(), 0.0);
    if (opts.sampleTimes.empty() && targetTimes.size() > 1) {
        const std::size_t nIntervals = targetTimes.size() - 1;
        for (std::size_t i = 0; i < targetTimes.size(); ++i) {
            targetElapsed[i] = (i == nIntervals)
                ? totalSpan
                : (totalSpan * static_cast<double>(i) / static_cast<double>(nIntervals));
        }
    } else {
        for (std::size_t i = 0; i < targetTimes.size(); ++i) {
            targetElapsed[i] = std::max(0.0, targetTimes[i] - tOrigin);
        }
    }
    double elapsed = 0.0;

    // Determine max simulation steps
    const bool hasMaxStepLimit = (opts.maxSimStepsSpecified || opts.maxSimSteps > 0);
    const double maxStep = hasMaxStepLimit
        ? static_cast<double>(opts.maxSimSteps)
        : std::numeric_limits<double>::max();

    double nSteps = 0.0;
    std::size_t psaStepCounter = 0;
    std::size_t stagnantTimeSteps = 0;
    std::size_t stagnantProgressWindows = 0;
    double lastProgressCheckElapsed = 0.0;
    bool hitMaxSteps = false;
    bool hitStopCondition = false;

    struct PendingDelay {
        double completionElapsed = 0.0;
        std::size_t rxnIdx = 0;
        double scale = 1.0;
        bool operator>(const PendingDelay& other) const {
            return completionElapsed > other.completionElapsed;
        }
    };
    std::priority_queue<PendingDelay, std::vector<PendingDelay>, std::greater<PendingDelay>> pendingCompletions;
    if (opts.continueSimulation) {
        for (const auto& pending : session.pendingCompletions) {
            if (pending.reaction < compiledRxns_.size() && pending.count > 0.0) {
                pendingCompletions.push({pending.localOffset(tOrigin), pending.reaction, pending.count});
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
                tOrigin + item.completionElapsed,
                tOrigin,
                item.completionElapsed,
                item.rxnIdx,
                session.nextCompletionOrder++,
                item.scale,
            });
        }
        session.rng = rng;
        session.rngInitialized = true;
        network_.replaceSimulationSession(std::move(session));
    };

    if ((stopIfExpr.has_value() && stopConditionMet(tOrigin, false)) ||
        (opts.maxSimStepsSpecified && opts.maxSimSteps == 0)) {
        result.timePoints.push_back(tOrigin);
        result.concentrations.push_back(c);
        result.observables.resize(1);
        updateObservables(c, result.observables[0]);
        populateResultFunctions(result);
        saveSessionState();
        return result;
    }

    std::vector<std::size_t> completedRxns;
    auto flushDueCompletions = [&](double curElapsed) -> bool {
        bool applied = false;
        completedRxns.clear();
        const double tol = 1e-14 * std::max(1.0, std::abs(curElapsed));
        while (!pendingCompletions.empty() &&
               pendingCompletions.top().completionElapsed <= curElapsed + tol) {
            const PendingDelay item = pendingCompletions.top();
            pendingCompletions.pop();
            const auto& rxn = compiledRxns_[item.rxnIdx];
            if (rxn.nonConsuming) {
                for (const auto idx : rxn.reactantIndices) {
                    if (!fixedSpecies_[idx]) {
                        c[idx] -= item.scale;
                        if (c[idx] < 0.0) c[idx] = 0.0;
                    }
                }
            }
            for (const auto idx : rxn.productIndices) {
                if (!fixedSpecies_[idx]) {
                    c[idx] += item.scale;
                }
            }
            completedRxns.push_back(item.rxnIdx);
            applied = true;
        }
        if (applied) {
            evalTime = (tOrigin + curElapsed) / modelTimeScale_;
            if (hasFunctional || stopIfExpr.has_value()) {
                updateObservables(c, currentObs);
            }
            std::sort(completedRxns.begin(), completedRxns.end());
            completedRxns.erase(
                std::unique(completedRxns.begin(), completedRxns.end()),
                completedRxns.end());
            for (const auto completedRxn : completedRxns) {
                for (const auto jrxn : rxnUpdateRxn_[completedRxn]) {
                    a[jrxn] = evalPropensity(jrxn, s[jrxn]);
                }
            }
            rebuildPropensityTotals();
        }
        return applied;
    };

    // === MAIN SIMULATION LOOP (adaptive_scaling_network) ===
    for (std::size_t step = 0; step < targetTimes.size(); ++step) {
        const double outputTime = targetTimes[step];
        const double outputElapsed = targetElapsed[step];
        double tRemain = outputElapsed - elapsed;

        while (tRemain > 0.0) {
            const double curStartElapsed = outputElapsed - tRemain;
            if (flushDueCompletions(curStartElapsed)) {
                if (stopIfExpr.has_value() && stopConditionMet(tOrigin + curStartElapsed, false)) {
                    hitStopCondition = true;
                    break;
                }
            }

            // Check maxStep limit
            if (nSteps >= maxStep) {
                hitMaxSteps = true;
                break;
            }

            const double nextCompletionDt = pendingCompletions.empty()
                ? std::numeric_limits<double>::infinity()
                : std::max(0.0, pendingCompletions.top().completionElapsed - curStartElapsed);

            if (!std::isfinite(aTot)) {
                throw std::runtime_error("PSA produced non-finite total propensity");
            }
            if (aTot <= 0.0) {
                if (stepsSinceRebuild > 0) {
                    rebuildPropensityTotals();
                }
                if (aTot <= 0.0) {
                    if (nextCompletionDt <= tRemain) {
                        tRemain -= nextCompletionDt;
                        if (flushDueCompletions(outputElapsed - tRemain)) {
                            if (stopIfExpr.has_value() &&
                                stopConditionMet(tOrigin + (outputElapsed - tRemain), false)) {
                                hitStopCondition = true;
                                break;
                            }
                        }
                        continue;
                    }
                    break;
                }
            }

            // Determine time to next reaction
            double rnd = uniform(rng);
            while (rnd == 0.0 || rnd == 1.0) {
                rnd = uniform(rng);
            }
            const double tau = -std::log(rnd) / aTot;
            if (!std::isfinite(tau)) {
                throw std::runtime_error(
                    "PSA waiting time became non-finite due to extreme propensity");
            }

            if (nextCompletionDt <= tau && nextCompletionDt <= tRemain) {
                tRemain -= nextCompletionDt;
                if (flushDueCompletions(outputElapsed - tRemain)) {
                    if (stopIfExpr.has_value() &&
                        stopConditionMet(tOrigin + (outputElapsed - tRemain), false)) {
                        hitStopCondition = true;
                        break;
                    }
                }
                continue;
            }

            const double prevRemain = tRemain;
            tRemain -= tau;

            // Don't fire the next reaction if it occurs past the current
            // integration endpoint
            if (tRemain < 0.0) break;

            if (tRemain >= prevRemain) {
                if (++stagnantTimeSteps >= 1024) {
                    throw std::runtime_error(
                        "PSA time stagnation detected: reaction waiting time is below "
                        "floating-point clock precision");
                }
            } else {
                stagnantTimeSteps = 0;
            }

            // Select next reaction to fire
            std::size_t irxn = selectNextRxn(propensityTree, rng);
            if (irxn >= nReactions_ || a[irxn] <= 0.0) {
                // Guard against floating-point drift in Fenwick prefix sums
                rebuildPropensityTotals();
                if (aTot <= 0.0) break;
                irxn = selectNextRxn(propensityTree, rng);
                if (irxn >= nReactions_ || a[irxn] <= 0.0) {
                    // Fallback: linear scan for the last positive propensity
                    irxn = nReactions_;
                    for (std::size_t r = nReactions_; r-- > 0;) {
                        if (a[r] > 0.0) {
                            irxn = r;
                            break;
                        }
                    }
                    if (irxn == nReactions_) break;
                }
            }

            // Fire reaction by updating concentrations (PSA version)
            const double curElapsed = outputElapsed - tRemain;
            if (compiledRxns_[irxn].delay > 0.0) {
                const double sc = s[irxn];
                if (!compiledRxns_[irxn].nonConsuming) {
                    for (const auto idx : compiledRxns_[irxn].reactantIndices) {
                        if (!fixedSpecies_[idx]) {
                            c[idx] -= sc;
                            if (c[idx] < 0.0) c[idx] = 0.0;
                        }
                    }
                }
                pendingCompletions.push({curElapsed + compiledRxns_[irxn].delay, irxn, sc});
            } else {
                (void)updateConcentrationsPsa(irxn, c, s);
            }
            nSteps += 1.0;
            ++psaStepCounter;
            if (!hasMaxStepLimit && (psaStepCounter % 100000) == 0) {
                const double progress = curElapsed - lastProgressCheckElapsed;
                lastProgressCheckElapsed = curElapsed;
                if (progress <= 0.0 || (totalSpan > 0.0 && progress < totalSpan * 1e-12)) {
                    if (++stagnantProgressWindows >= 10) {
                        throw std::runtime_error(
                            "PSA progress stagnation detected: elapsed time advance is "
                            "negligible relative to simulation horizon");
                    }
                } else {
                    stagnantProgressWindows = 0;
                }
            }

            // Update observables before refreshing functional rates / stop_if
            if (hasFunctional || stopIfExpr.has_value()) {
                updateObservables(c, currentObs);
            }

            if (stopIfExpr.has_value() && stopConditionMet(tOrigin + curElapsed, false)) {
                hitStopCondition = true;
                break;
            }

            // Update affected reaction rates
            if (!hasFunctional) {
                updateRxnRatesPsa(
                    irxn, a, s, aTot, c, poplevel, pScaleChecker,
                    propensityTree);
            } else {
                for (const auto jrxn : rxnUpdateRxn_[irxn]) {
                    const double anew = evalPropensity(jrxn, s[jrxn]);
                    const double delta = anew - a[jrxn];
                    aTot += delta;
                    propensityTree.add(jrxn, delta);
                    a[jrxn] = anew;
                }
            }

            ++stepsSinceRebuild;
            if (aTot > peakATot) {
                peakATot = aTot;
            }
            // Periodically rebuild exact Fenwick tree & aTot so floating-point
            // cancellation never permanently starves slow channels (Hlavacek #123).
            if (stepsSinceRebuild >= kRebuildInterval ||
                (peakATot > 0.0 && aTot < peakATot * 1e-2) ||
                (aTot <= 0.0 && nReactions_ > 0)) {
                rebuildPropensityTotals();
            }
        }

        if (hitMaxSteps || hitStopCondition) {
            elapsed = outputElapsed - std::max(0.0, tRemain);
        } else {
            elapsed = outputElapsed;
        }
        const double recordTime =
            (hitMaxSteps || hitStopCondition) ? (tOrigin + elapsed) : outputTime;

        // Record state at this output time
        result.timePoints.push_back(recordTime);
        result.concentrations.push_back(c);

        if (!hitStopCondition && stopIfExpr.has_value() &&
            stopConditionMet(recordTime, !hasFunctional)) {
            hitStopCondition = true;
        }

        if (hitMaxSteps || hitStopCondition) {
            break;
        }
    }

    // Compute observables for each time point
    result.observables.resize(result.timePoints.size());
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateObservables(result.concentrations[step], result.observables[step]);
    }
    populateResultFunctions(result);
    saveSessionState();

    return result;
}

} // namespace bng::engine
