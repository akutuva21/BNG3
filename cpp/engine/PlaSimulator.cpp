#include "PlaSimulator.hpp"
#include "DelayedSemanticsGuard.hpp"
#include "NetworkGenerator.hpp"
#include "ObservableProjection.hpp"
#include "OdeIntegrator.hpp"
#include "ast/Model.hpp"

#include <algorithm>
#include <cctype>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <cmath>
#include <cstdint>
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

inline unsigned plaCtz64(std::uint64_t x) noexcept {
    if (x == 0) {
        return 64u;
    }
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctzll(x));
#else
    unsigned n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

inline unsigned plaClz64(std::uint64_t x) noexcept {
    if (x == 0) {
        return 64u;
    }
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanReverse64(&idx, x);
    return 63u - static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_clzll(x));
#else
    unsigned n = 0;
    while ((x & (1ULL << 63)) == 0ULL) {
        x <<= 1;
        ++n;
    }
    return n;
#endif
}

inline double plaUniform01(std::mt19937_64& rng) noexcept {
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

inline double plaOpenUnit(std::mt19937_64& rng) noexcept {
    return (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
}

// Exact standard normal N(0,1) via Marsaglia polar method with cached spare.
struct PlaFastNormal {
    bool hasSpare = false;
    double spare = 0.0;

    inline double operator()(std::mt19937_64& rng) noexcept {
        if (hasSpare) {
            hasSpare = false;
            return spare;
        }
        double u, v, s;
        do {
            u = 2.0 * plaUniform01(rng) - 1.0;
            v = 2.0 * plaUniform01(rng) - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s <= 0.0);
        const double mul = std::sqrt(-2.0 * std::log(s) / s);
        spare = v * mul;
        hasSpare = true;
        return u * mul;
    }
};

// Exact discrete Poisson(lam) sampler:
// - lam < 10: exact inverse-CDF sequential search (1 exp, 1 RNG draw, 0 lgamma).
// - 10 <= lam < 1e9: exact Hormann (1993) PTRS transformed rejection with squeeze
//   (~87% fast-path acceptance without log or lgamma).
// - lam >= 1e9: rounded normal approximation (matching existing PLA semantics).
inline double plaFastPoisson(double lam, std::mt19937_64& rng, PlaFastNormal& norm) noexcept {
    if (lam <= 0.0) return 0.0;
    if (lam < 10.0) {
        const double u = plaUniform01(rng);
        double p = std::exp(-lam);
        double s = p;
        std::int64_t k = 0;
        while (u > s && k < 1000) {
            ++k;
            p *= lam / static_cast<double>(k);
            s += p;
            if (p <= 0.0) break;
        }
        return static_cast<double>(k);
    }
    if (lam < 1e9) {
        const double slam = std::sqrt(lam);
        const double loglam = std::log(lam);
        const double b = 0.931 + 2.53 * slam;
        const double a = -0.059 + 0.02483 * b;
        const double invalpha = 1.1239 + 1.1328 / (b - 3.4);
        const double vr = 0.9277 - 3.6224 / (b - 2.0);
        for (;;) {
            const double u = plaUniform01(rng) - 0.5;
            const double v = plaUniform01(rng);
            const double us = 0.5 - std::abs(u);
            const auto k = static_cast<std::int64_t>(
                std::floor((2.0 * a / us + b) * u + lam + 0.43));
            if (us >= 0.07 && v <= vr) {
                return static_cast<double>(k);
            }
            if (k < 0) continue;
            if (us < 0.013 && v > us) continue;
            if (std::log(v * invalpha / (a / (us * us) + b)) <=
                -lam + static_cast<double>(k) * loglam -
                std::lgamma(static_cast<double>(k + 1))) {
                return static_cast<double>(k);
            }
        }
    }
    const double draw = std::round(lam + std::sqrt(lam) * norm(rng));
    return (std::isfinite(draw) && draw > 0.0) ? draw : 0.0;
}

// Exact discrete Binomial(nTotal, pFrac) sampler with fast small-mean inverse-CDF
// path (avoids std::binomial_distribution constructor overhead during rollbacks).
inline double plaFastBinomial(double nTotal, double pFrac,
                              std::mt19937_64& rng, PlaFastNormal& norm) {
    if (nTotal <= 0.0 || pFrac <= 0.0) return 0.0;
    if (pFrac >= 1.0) return nTotal;
    if (nTotal < 1e9) {
        const auto nInt = static_cast<std::int64_t>(std::llround(nTotal));
        if (nInt <= 0) return 0.0;
        const double q = (pFrac <= 0.5) ? pFrac : (1.0 - pFrac);
        const double np = static_cast<double>(nInt) * q;
        if (np < 15.0) {
            const double qComp = 1.0 - q;
            const double r = q / qComp;
            const double g = r * static_cast<double>(nInt + 1);
            double f = std::pow(qComp, static_cast<double>(nInt));
            double s = f;
            const double u = plaUniform01(rng);
            std::int64_t k = 0;
            while (u > s && k < nInt) {
                ++k;
                f *= (g / static_cast<double>(k)) - r;
                s += f;
                if (f <= 0.0) break;
            }
            return static_cast<double>(pFrac <= 0.5 ? k : (nInt - k));
        }
        std::binomial_distribution<std::int64_t> binom(nInt, pFrac);
        return static_cast<double>(binom(rng));
    }
    const double stdBridge = std::sqrt(std::max(0.0, nTotal * pFrac * (1.0 - pFrac)));
    const double draw = std::round(pFrac * nTotal + stdBridge * norm(rng));
    return std::clamp(std::isfinite(draw) ? draw : 0.0, 0.0, nTotal);
}

void classifyReactionsForTauInto(const double* a,
                                 std::size_t nRxns,
                                 double tau,
                                 const PlaConfig& config,
                                 std::vector<RxnClass>& classes,
                                 bool& allESOut,
                                 const std::uint64_t* activeWords = nullptr,
                                 std::size_t nActiveWords = 0) {
    classes.resize(nRxns);
    const double gg1 = config.gg1;
    const double apx1 = config.apx1;
    const bool useSq = (gg1 < 1e150);
    const double gg1Sq = useSq ? (gg1 * gg1) : std::numeric_limits<double>::infinity();
    bool allES = true;
    RxnClass* cls = classes.data();
    auto classifyOne = [&](std::size_t r) {
        const double ar = a[r];
        if (ar <= 0.0) {
            cls[r] = RxnClass::ExactStochastic;
            return;
        }
        const double expectedFirings = ar * tau;
        if (std::isinf(expectedFirings) && expectedFirings > 0.0) {
            cls[r] = RxnClass::Deterministic;
            allES = false;
        } else if (!std::isfinite(expectedFirings) || expectedFirings <= 0.0) {
            cls[r] = RxnClass::ExactStochastic;
        } else if (useSq ? (expectedFirings > gg1Sq) : (std::sqrt(expectedFirings) > gg1)) {
            cls[r] = RxnClass::Deterministic;
            allES = false;
        } else if (expectedFirings > gg1) {
            cls[r] = RxnClass::Langevin;
            allES = false;
        } else if (expectedFirings > apx1) {
            cls[r] = RxnClass::Poisson;
            allES = false;
        } else {
            cls[r] = RxnClass::ExactStochastic;
        }
    };
    if (activeWords != nullptr) {
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            std::uint64_t bits = activeWords[w];
            const std::size_t base = w << 6;
            while (bits) {
                const unsigned b = plaCtz64(bits);
                bits &= bits - 1;
                classifyOne(base + b);
            }
        }
    } else {
        for (std::size_t r = 0; r < nRxns; ++r) {
            classifyOne(r);
        }
    }
    allESOut = allES;
}

std::vector<RxnClass> classifyReactionsForTau(const std::vector<double>& a,
                                              double tau,
                                              const PlaConfig& config) {
    std::vector<RxnClass> classes;
    bool dummy = true;
    classifyReactionsForTauInto(a.data(), a.size(), tau, config, classes, dummy);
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
    compileFunctionalVms();
    compileDependencies();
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
        fixedSpecies_[i] = network_.species.get(i).isConstant() ? 1 : 0;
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

    const std::size_t nNetRxns = network_.reactions.all().size();
    compiledRxns_.clear();
    compiledRxns_.reserve(nNetRxns);
    const bool hasCompartments = !model_.getCompartments().empty();
    struct CachedRateEntry {
        bool usesObservables = false;
        double rateConstant = 0.0;
        std::optional<ast::Expression> functionalExpr;
    };
    std::unordered_map<std::string, CachedRateEntry> rateStrCache;
    rateStrCache.reserve(64);

    std::unordered_map<std::string, bool> totalRateRuleCache;
    totalRateRuleCache.reserve(32);

    std::size_t rxnIndex = 0;
    for (const auto& rxn : network_.reactions.all()) {
        const auto& originRule = rxn.getOriginRuleName();
        bool isTotalRate = false;
        if (!originRule.empty()) {
            auto trIt = totalRateRuleCache.find(originRule);
            if (trIt != totalRateRuleCache.end()) {
                isTotalRate = trIt->second;
            } else {
                isTotalRate = bng::compile::isTotalRateReaction(model_, originRule);
                totalRateRuleCache.emplace(originRule, isTotalRate);
            }
        }
        if (isTotalRate || bng::compile::isAbsoluteFluxReaction(model_, rxn)) {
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
        if (hasCompartments) {
            const auto unitFactor =
                bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_);
            if (unitFactor.has_value()) {
                unitScale = *unitFactor;
            }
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
            const auto cacheIt = rateStrCache.find(baseRateStr);
            if (cacheIt != rateStrCache.end()) {
                crxn.usesObservables = cacheIt->second.usesObservables;
                crxn.rateConstant = cacheIt->second.rateConstant;
                crxn.functionalExpr = cacheIt->second.functionalExpr;
            } else {
                if (isUnsupportedPlaTypedRateLaw(baseRateStr)) {
                    throw std::runtime_error(
                        "PLA does not support Sat/MM/Hill rate laws; failing closed.");
                }

                std::optional<ast::Expression> parsedRate;
                try {
                    parsedRate = parser::parseExpression(baseRateStr);
                } catch (const std::exception&) {
                }

                CachedRateEntry entry;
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
                        entry.usesObservables = true;
                        entry.functionalExpr = expanded;
                        entry.rateConstant = std::numeric_limits<double>::quiet_NaN();
                    } else {
                        const double val = fnEval.evaluate(expanded, resolver);
                        if (!std::isfinite(val)) {
                            throw std::runtime_error(
                                "PLA encountered a non-finite reaction rate constant");
                        }
                        entry.rateConstant = val;
                    }
                } else {
                    const double val = evaluateRateString(baseRateStr, resolver);
                    if (!std::isfinite(val)) {
                        throw std::runtime_error(
                            "PLA encountered a non-finite reaction rate constant");
                    }
                    entry.rateConstant = val;
                }
                crxn.usesObservables = entry.usesObservables;
                crxn.rateConstant = entry.rateConstant;
                crxn.functionalExpr = entry.functionalExpr;
                rateStrCache.emplace(baseRateStr, std::move(entry));
            }
        }

        // Compute stoichiometry without heap std::map
        if (crxn.reactantIndices.size() + crxn.productIndices.size() <= 8) {
            std::pair<std::size_t, int> tmp[8];
            std::size_t nTmp = 0;
            auto addDelta = [&](std::size_t idx, int delta) {
                for (std::size_t k = 0; k < nTmp; ++k) {
                    if (tmp[k].first == idx) {
                        tmp[k].second += delta;
                        return;
                    }
                }
                tmp[nTmp++] = {idx, delta};
            };
            for (const auto idx : crxn.reactantIndices) addDelta(idx, -1);
            for (const auto idx : crxn.productIndices) addDelta(idx, 1);
            std::sort(tmp, tmp + nTmp,
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            crxn.stoich.reserve(nTmp);
            for (std::size_t k = 0; k < nTmp; ++k) {
                if (tmp[k].second != 0) crxn.stoich.push_back(tmp[k]);
            }
        } else {
            std::map<std::size_t, int> stoichMap;
            for (auto idx : crxn.reactantIndices) stoichMap[idx] -= 1;
            for (auto idx : crxn.productIndices) stoichMap[idx] += 1;
            for (auto& [idx, coeff] : stoichMap) {
                if (coeff != 0) crxn.stoich.push_back({idx, coeff});
            }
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

    invSpeciesG_.resize(nSpecies_);
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        invSpeciesG_[s] = (speciesG_[s] > 0.0) ? (1.0 / speciesG_[s]) : 1.0;
    }

    // Build compact flat POD reaction descriptors + CSR stoichiometry/reactants.
    const std::size_t nRxns = compiledRxns_.size();
    fastRxns_.clear();
    fastRxns_.resize(nRxns);
    stoichSp_.clear();
    stoichCoeff_.clear();
    stoichCoeffD_.clear();
    stoichCoeffSqD_.clear();
    genReactSp_.clear();
    genReactDupOff_.clear();
    hasFunctional_ = false;
    hasAnyDelay_ = false;
    stoichSp_.reserve(nRxns * 3);
    stoichCoeff_.reserve(nRxns * 3);
    stoichCoeffD_.reserve(nRxns * 3);
    stoichCoeffSqD_.reserve(nRxns * 3);

    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& cr = compiledRxns_[r];
        auto& fr = fastRxns_[r];
        fr.effRate = cr.usesObservables ? cr.statFactor : (cr.statFactor * cr.rateConstant);
        std::uint8_t flags = 0;
        if (cr.usesObservables) {
            flags |= 1u;
            hasFunctional_ = true;
        }
        if (cr.delay > 0.0) {
            flags |= 2u;
            hasAnyDelay_ = true;
        }
        if (cr.nonConsuming) {
            flags |= 4u;
        }
        bool oob = false;
        for (const std::size_t idx : cr.reactantIndices) {
            if (idx >= nSpecies_) {
                oob = true;
                break;
            }
        }
        if (oob) {
            flags |= 8u;
        }
        fr.flags = flags;

        const std::size_t nr = cr.reactantIndices.size();
        if (oob) {
            fr.kind = 4;
            fr.r0 = 0;
            fr.r1 = 0;
        } else if (nr == 0) {
            fr.kind = 0;
        } else if (nr == 1) {
            fr.kind = 1;
            fr.r0 = static_cast<std::uint32_t>(cr.reactantIndices[0]);
        } else if (nr == 2) {
            const auto aIdx = static_cast<std::uint32_t>(cr.reactantIndices[0]);
            const auto bIdx = static_cast<std::uint32_t>(cr.reactantIndices[1]);
            fr.r0 = aIdx;
            fr.r1 = bIdx;
            fr.kind = (aIdx == bIdx) ? 3 : 2;
        } else {
            fr.kind = 4;
            fr.r0 = static_cast<std::uint32_t>(genReactSp_.size());
            fr.r1 = static_cast<std::uint32_t>(nr);
            for (std::size_t i = 0; i < nr; ++i) {
                const std::size_t idx = cr.reactantIndices[i];
                const auto off = static_cast<std::uint8_t>(
                    std::count(cr.reactantIndices.begin(),
                               cr.reactantIndices.begin() + static_cast<std::ptrdiff_t>(i),
                               idx));
                genReactSp_.push_back(static_cast<std::uint32_t>(idx));
                genReactDupOff_.push_back(off);
            }
        }

        fr.stoichOff = static_cast<std::uint32_t>(stoichSp_.size());
        std::uint16_t sLen = 0;
        for (const auto& [idx, coeff] : cr.stoich) {
            if (idx < nSpecies_ && !fixedSpecies_[idx] && coeff != 0) {
                stoichSp_.push_back(static_cast<std::uint32_t>(idx));
                stoichCoeff_.push_back(static_cast<std::int32_t>(coeff));
                const double cd = static_cast<double>(coeff);
                stoichCoeffD_.push_back(cd);
                stoichCoeffSqD_.push_back(cd * cd);
                ++sLen;
            }
        }
        fr.stoichLen = sLen;
    }

    delayReactOff_.clear();
    delayReactSp_.clear();
    delayReactCount_.clear();
    delayProdOff_.clear();
    delayProdSp_.clear();
    if (hasAnyDelay_) {
        delayReactOff_.resize(nRxns + 1, 0);
        delayProdOff_.resize(nRxns + 1, 0);
        for (std::size_t r = 0; r < nRxns; ++r) {
            delayReactOff_[r] = static_cast<std::uint32_t>(delayReactSp_.size());
            delayProdOff_[r] = static_cast<std::uint32_t>(delayProdSp_.size());
            const auto& cr = compiledRxns_[r];
            if (cr.delay > 0.0) {
                std::map<std::size_t, int> rc;
                for (const auto idx : cr.reactantIndices) {
                    if (idx < nSpecies_ && !fixedSpecies_[idx]) rc[idx] += 1;
                }
                for (const auto& [idx, cnt] : rc) {
                    delayReactSp_.push_back(static_cast<std::uint32_t>(idx));
                    delayReactCount_.push_back(static_cast<std::int32_t>(cnt));
                }
                for (const auto idx : cr.productIndices) {
                    if (idx < nSpecies_ && !fixedSpecies_[idx]) {
                        delayProdSp_.push_back(static_cast<std::uint32_t>(idx));
                    }
                }
            }
        }
        delayReactOff_[nRxns] = static_cast<std::uint32_t>(delayReactSp_.size());
        delayProdOff_[nRxns] = static_cast<std::uint32_t>(delayProdSp_.size());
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

    obsOff_.clear();
    obsSp_.clear();
    obsWeight_.clear();
    obsOff_.reserve(compiledGroups_.size() + 1);
    for (const auto& group : compiledGroups_) {
        obsOff_.push_back(static_cast<std::uint32_t>(obsSp_.size()));
        for (const auto& [idx, weight] : group.entries) {
            obsSp_.push_back(static_cast<std::uint32_t>(idx));
            obsWeight_.push_back(weight);
        }
    }
    obsOff_.push_back(static_cast<std::uint32_t>(obsSp_.size()));
}

void PlaSimulator::compileFunctionalVms() {
    funcVms_.clear();
    rxnVmIdx_.clear();
    funcUsedObs_.clear();
    obsToFuncRxnOff_.clear();
    obsToFuncRxn_.clear();
    allFuncCompiled_ = false;
    if (!hasFunctional_) return;

    std::unordered_map<std::string, std::size_t> obsNameToIndex;
    obsNameToIndex.reserve(compiledGroups_.size());
    for (std::size_t g = 0; g < compiledGroups_.size(); ++g) {
        obsNameToIndex.emplace(compiledGroups_[g].name, g);
    }

    const SsaFunctionalVm::ConstantResolver resolveConst =
        [&](const std::string& name, double& outVal) -> bool {
            if (!model_.getParameters().contains(name)) return false;
            if (model_.getParameters().isTimeDependent(name)) return false;
            try {
                outVal = model_.getParameters().evaluate(name);
                return std::isfinite(outVal);
            } catch (const std::exception&) {
                return false;
            }
        };

    rxnVmIdx_.assign(compiledRxns_.size(), -1);
    std::vector<std::uint8_t> usedObsMask(compiledGroups_.size(), 0);
    std::vector<std::vector<std::uint32_t>> obsToRxnTmp(compiledGroups_.size());
    bool allOk = true;
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        const auto& cr = compiledRxns_[r];
        if (!cr.usesObservables || !cr.functionalExpr.has_value()) continue;
        SsaFunctionalVm vm;
        std::vector<std::uint32_t> usedObs;
        std::vector<std::uint32_t> usedSp;
        if (SsaFunctionalVm::compile(*cr.functionalExpr, obsNameToIndex, nSpecies_,
                                     resolveConst, tIsUserSymbol_, vm, usedObs, usedSp)) {
            rxnVmIdx_[r] = static_cast<std::int32_t>(funcVms_.size());
            funcVms_.push_back(std::move(vm));
            for (const std::uint32_t o : usedObs) {
                if (o < usedObsMask.size()) {
                    usedObsMask[o] = 1;
                    obsToRxnTmp[o].push_back(static_cast<std::uint32_t>(r));
                }
            }
            // If VM directly references species, fall back to full obs-level rebuild safely
            if (!usedSp.empty()) {
                allOk = false;
            }
        } else {
            allOk = false;
        }
    }
    allFuncCompiled_ = allOk;
    if (allOk) {
        for (std::size_t g = 0; g < usedObsMask.size(); ++g) {
            if (usedObsMask[g]) funcUsedObs_.push_back(static_cast<std::uint32_t>(g));
        }
        obsToFuncRxnOff_.resize(compiledGroups_.size() + 1, 0);
        for (std::size_t g = 0; g < compiledGroups_.size(); ++g) {
            obsToFuncRxnOff_[g] = static_cast<std::uint32_t>(obsToFuncRxn_.size());
            auto& v = obsToRxnTmp[g];
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            obsToFuncRxn_.insert(obsToFuncRxn_.end(), v.begin(), v.end());
        }
        obsToFuncRxnOff_[compiledGroups_.size()] = static_cast<std::uint32_t>(obsToFuncRxn_.size());
    }
}

void PlaSimulator::compileDependencies() {
    nonFixedSpecies_.clear();
    nonFixedSpecies_.reserve(nSpecies_);
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (!fixedSpecies_[s]) nonFixedSpecies_.push_back(static_cast<std::uint32_t>(s));
    }

    const std::size_t nRxns = fastRxns_.size();
    std::vector<std::uint32_t> counts(nSpecies_, 0);
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& fr = fastRxns_[r];
        if (fr.flags & 8u) continue;
        if (fr.kind == 1 || fr.kind == 3) {
            if (!fixedSpecies_[fr.r0]) ++counts[fr.r0];
        } else if (fr.kind == 2) {
            if (!fixedSpecies_[fr.r0]) ++counts[fr.r0];
            if (!fixedSpecies_[fr.r1]) ++counts[fr.r1];
        } else if (fr.kind == 4) {
            const std::uint32_t start = fr.r0;
            const std::uint32_t end = start + fr.r1;
            for (std::uint32_t i = start; i < end; ++i) {
                if (genReactDupOff_[i] == 0 && !fixedSpecies_[genReactSp_[i]]) {
                    ++counts[genReactSp_[i]];
                }
            }
        }
    }

    spToRxnOff_.resize(nSpecies_ + 1, 0);
    std::uint32_t totalDep = 0;
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        spToRxnOff_[s] = totalDep;
        totalDep += counts[s];
    }
    spToRxnOff_[nSpecies_] = totalDep;
    spToRxn_.resize(totalDep);
    std::vector<std::uint32_t> cursor = spToRxnOff_;

    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& fr = fastRxns_[r];
        if (fr.flags & 8u) continue;
        const auto r32 = static_cast<std::uint32_t>(r);
        if (fr.kind == 1 || fr.kind == 3) {
            if (!fixedSpecies_[fr.r0]) spToRxn_[cursor[fr.r0]++] = r32;
        } else if (fr.kind == 2) {
            if (!fixedSpecies_[fr.r0]) spToRxn_[cursor[fr.r0]++] = r32;
            if (!fixedSpecies_[fr.r1]) spToRxn_[cursor[fr.r1]++] = r32;
        } else if (fr.kind == 4) {
            const std::uint32_t start = fr.r0;
            const std::uint32_t end = start + fr.r1;
            for (std::uint32_t i = start; i < end; ++i) {
                if (genReactDupOff_[i] == 0 && !fixedSpecies_[genReactSp_[i]]) {
                    spToRxn_[cursor[genReactSp_[i]]++] = r32;
                }
            }
        }
    }

    spToObsOff_.clear();
    spToObs_.clear();
    spToObsWt_.clear();

    // Build precomputed reaction -> dependent-reactions CSR for non-functional,
    // non-delayed reactions so single-reaction ES steps avoid species indirection
    // and runtime stamp deduplication.
    rxnToRxnOff_.clear();
    rxnToRxn_.clear();
    if (!hasFunctional_ && !hasAnyDelay_ && nRxns > 0 && nRxns <= 512) {
        rxnToRxnOff_.resize(nRxns + 1, 0);
        std::vector<std::uint32_t> seen(nRxns, 0);
        std::uint32_t stamp = 0;
        std::size_t totalEdges = 0;
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (++stamp == 0) {
                std::fill(seen.begin(), seen.end(), 0);
                stamp = 1;
            }
            const std::uint32_t sOff = fastRxns_[r].stoichOff;
            const std::uint32_t sEnd = sOff + fastRxns_[r].stoichLen;
            for (std::uint32_t k = sOff; k < sEnd; ++k) {
                const std::uint32_t sp = stoichSp_[k];
                const std::uint32_t dStart = spToRxnOff_[sp];
                const std::uint32_t dEnd = spToRxnOff_[sp + 1];
                for (std::uint32_t j = dStart; j < dEnd; ++j) {
                    const std::uint32_t dep = spToRxn_[j];
                    if (seen[dep] != stamp) {
                        seen[dep] = stamp;
                        ++totalEdges;
                    }
                }
            }
        }
        if (totalEdges <= 200000) {
            rxnToRxn_.reserve(totalEdges);
            std::fill(seen.begin(), seen.end(), 0);
            stamp = 0;
            for (std::size_t r = 0; r < nRxns; ++r) {
                rxnToRxnOff_[r] = static_cast<std::uint32_t>(rxnToRxn_.size());
                if (++stamp == 0) {
                    std::fill(seen.begin(), seen.end(), 0);
                    stamp = 1;
                }
                const std::uint32_t sOff = fastRxns_[r].stoichOff;
                const std::uint32_t sEnd = sOff + fastRxns_[r].stoichLen;
                for (std::uint32_t k = sOff; k < sEnd; ++k) {
                    const std::uint32_t sp = stoichSp_[k];
                    const std::uint32_t dStart = spToRxnOff_[sp];
                    const std::uint32_t dEnd = spToRxnOff_[sp + 1];
                    for (std::uint32_t j = dStart; j < dEnd; ++j) {
                        const std::uint32_t dep = spToRxn_[j];
                        if (seen[dep] != stamp) {
                            seen[dep] = stamp;
                            rxnToRxn_.push_back(dep);
                        }
                    }
                }
            }
            rxnToRxnOff_[nRxns] = static_cast<std::uint32_t>(rxnToRxn_.size());
        } else {
            rxnToRxnOff_.clear();
        }
    }
    if (hasFunctional_ && allFuncCompiled_) {
        std::vector<std::uint32_t> oCounts(nSpecies_, 0);
        for (const std::uint32_t g : funcUsedObs_) {
            const std::uint32_t start = obsOff_[g];
            const std::uint32_t end = obsOff_[g + 1];
            for (std::uint32_t k = start; k < end; ++k) {
                const std::uint32_t sp = obsSp_[k];
                if (sp < nSpecies_ && !fixedSpecies_[sp]) ++oCounts[sp];
            }
        }
        spToObsOff_.resize(nSpecies_ + 1, 0);
        std::uint32_t totalO = 0;
        for (std::size_t s = 0; s < nSpecies_; ++s) {
            spToObsOff_[s] = totalO;
            totalO += oCounts[s];
        }
        spToObsOff_[nSpecies_] = totalO;
        spToObs_.resize(totalO);
        spToObsWt_.resize(totalO);
        std::vector<std::uint32_t> oCur = spToObsOff_;
        for (const std::uint32_t g : funcUsedObs_) {
            const std::uint32_t start = obsOff_[g];
            const std::uint32_t end = obsOff_[g + 1];
            for (std::uint32_t k = start; k < end; ++k) {
                const std::uint32_t sp = obsSp_[k];
                if (sp < nSpecies_ && !fixedSpecies_[sp]) {
                    const std::uint32_t pos = oCur[sp]++;
                    spToObs_[pos] = g;
                    spToObsWt_[pos] = obsWeight_[k];
                }
            }
        }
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
    const std::size_t nRxns = fastRxns_.size();
    a.resize(nRxns);
    const double* st = state.data();
    const FastPlaRxn* rxns = fastRxns_.data();
    const std::uint32_t* grSp = genReactSp_.data();
    const std::uint8_t* grOff = genReactDupOff_.data();
    double* out = a.data();
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& fr = rxns[r];
        if (fr.flags & 8u) {
            out[r] = 0.0;
            continue;
        }
        double prop = fr.effRate;
        switch (fr.kind) {
            case 0:
                break;
            case 1: {
                const double x0 = st[fr.r0];
                if (!std::isfinite(x0)) {
                    throw std::runtime_error("PLA produced a non-finite reaction propensity");
                }
                prop *= (x0 < 0.0) ? 0.0 : x0;
                break;
            }
            case 2: {
                const double x0 = st[fr.r0];
                const double x1 = st[fr.r1];
                if (!std::isfinite(x0) || !std::isfinite(x1)) {
                    throw std::runtime_error("PLA produced a non-finite reaction propensity");
                }
                prop *= (x0 < 0.0) ? 0.0 : x0;
                prop *= (x1 < 0.0) ? 0.0 : x1;
                break;
            }
            case 3: {
                const double x0 = st[fr.r0];
                const double x1 = x0 - 1.0;
                if (!std::isfinite(x0) || !std::isfinite(x1)) {
                    throw std::runtime_error("PLA produced a non-finite reaction propensity");
                }
                prop *= (x0 < 0.0) ? 0.0 : x0;
                prop *= (x1 < 0.0) ? 0.0 : x1;
                break;
            }
            default: {
                const std::uint32_t start = fr.r0;
                const std::uint32_t end = start + fr.r1;
                for (std::uint32_t i = start; i < end; ++i) {
                    const double eff = st[grSp[i]] - static_cast<double>(grOff[i]);
                    if (!std::isfinite(eff)) {
                        throw std::runtime_error("PLA produced a non-finite reaction propensity");
                    }
                    prop *= (eff < 0.0) ? 0.0 : eff;
                }
                break;
            }
        }
        if (!std::isfinite(prop)) {
            throw std::runtime_error("PLA produced a non-finite reaction propensity");
        }
        out[r] = (prop < 0.0) ? 0.0 : prop;
    }
}

double PlaSimulator::computeTotalPropensity(const std::vector<double>& a) const {
    return std::accumulate(a.begin(), a.end(), 0.0);
}

double PlaSimulator::computeTau(const std::vector<double>& state, const std::vector<double>& a,
                                 const PlaConfig& config) const {
    if (config.fixedTau > 0.0) return config.fixedTau;
    const double a0 = computeTotalPropensity(a);
    std::vector<double> mu(nSpecies_, 0.0);
    std::vector<double> sigma2(nSpecies_, 0.0);
    return computeTauScratch(state, a, a0, config, mu, sigma2);
}

double PlaSimulator::computeTauFromMuSigma(const double* st, double a0, const PlaConfig& config,
                                           const double* muPtr, const double* sigPtr,
                                           std::size_t& minSpHint,
                                           double maxTauForAllEsSkip,
                                           double maxAForAllEsSkip,
                                           bool* fastAllEsOut) const {
    if (fastAllEsOut) *fastAllEsOut = false;
    if (config.fixedTau > 0.0) return config.fixedTau;
    if (!std::isfinite(a0)) {
        throw std::runtime_error("PLA produced non-finite total propensity");
    }
    if (a0 <= 0.0) return std::numeric_limits<double>::infinity();

    double tauMin = std::numeric_limits<double>::infinity();
    const double eps = config.eps;
    const double* gArr = speciesG_.data();
    const double* invGArr = invSpeciesG_.data();
    const std::uint32_t* nfSp = nonFixedSpecies_.data();
    const std::size_t nNF = nonFixedSpecies_.size();
    std::size_t bestIdx = 0;

    auto evalSpeciesExact = [&](std::uint32_t s, std::size_t nfPos) {
        const double absMu = std::abs(muPtr[s]);
        const double s2 = sigPtr[s];
        if (absMu < 1e-30 && s2 < 1e-30) return;

        const double xs = st[s] > 0.0 ? st[s] : 0.0;
        const double g = (gArr[s] > 0.0) ? gArr[s] : 1.0;
        const double bound = std::max(eps * xs / g, 1.0);
        const double bound_mu = (absMu > 0.0)
            ? (bound / absMu)
            : std::numeric_limits<double>::infinity();
        const double bound_sigma = (s2 > 0.0)
            ? [&]() {
                  const double ratio = bound / std::sqrt(s2);
                  return ratio * ratio;
              }()
            : std::numeric_limits<double>::infinity();

        const double tau_s = std::min(bound_mu, bound_sigma);
        if (tau_s < tauMin) {
            tauMin = tau_s;
            bestIdx = nfPos;
        }
    };

    // Prime tauMin with the previous step's bottleneck species.
    // O(1) allES upper-bound theorem: since tauMin <= tau(hint), if
    // maxA * min(tau(hint), maxTau) <= apx1 then ALL active reactions are
    // guaranteed ExactStochastic and exact SSA/MNRM does not use tau.
    if (minSpHint < nNF) {
        evalSpeciesExact(nfSp[minSpHint], minSpHint);
        if (fastAllEsOut && std::isfinite(tauMin) && tauMin > 0.0 && maxAForAllEsSkip > 0.0) {
            const double capTau = (tauMin > maxTauForAllEsSkip) ? maxTauForAllEsSkip : tauMin;
            const double maxExp = maxAForAllEsSkip * capTau;
            if (std::isfinite(maxExp) && maxExp <= config.apx1) {
                *fastAllEsOut = true;
                return tauMin;
            }
        }
    }

    constexpr double kGuard = 1.0 + 1e-11;
    const bool allNonFixed = (nNF == nSpecies_);
    for (std::size_t i = 0; i < nNF; ++i) {
        const std::uint32_t s = allNonFixed ? static_cast<std::uint32_t>(i) : nfSp[i];
        const double absMu = std::abs(muPtr[s]);
        const double s2 = sigPtr[s];
        if (absMu < 1e-30 && s2 < 1e-30) continue;

        const double xs = st[s] > 0.0 ? st[s] : 0.0;
        const double boundApprox = std::max(eps * xs * invGArr[s], 1.0);

        if (std::isfinite(tauMin)) {
            const double tGuard = tauMin * kGuard;
            const bool muCanBeat = (absMu > 0.0) && (boundApprox <= tGuard * absMu);
            bool sigCanBeat = false;
            if (s2 > 0.0) {
                if (boundApprox < 1e150 && s2 < 1e150) {
                    sigCanBeat = (boundApprox * boundApprox <= tGuard * s2);
                } else {
                    sigCanBeat = true;
                }
            }
            if (!muCanBeat && !sigCanBeat) continue;
        }

        const double g = (gArr[s] > 0.0) ? gArr[s] : 1.0;
        const double bound = std::max(eps * xs / g, 1.0);
        const double bound_mu = (absMu > 0.0)
            ? (bound / absMu)
            : std::numeric_limits<double>::infinity();
        const double bound_sigma = (s2 > 0.0)
            ? [&]() {
                  const double ratio = bound / std::sqrt(s2);
                  return ratio * ratio;
              }()
            : std::numeric_limits<double>::infinity();

        const double tau_s = std::min(bound_mu, bound_sigma);
        if (tau_s < tauMin) {
            tauMin = tau_s;
            bestIdx = i;
            if (fastAllEsOut && maxAForAllEsSkip > 0.0) {
                const double capTau = (tauMin > maxTauForAllEsSkip) ? maxTauForAllEsSkip : tauMin;
                const double maxExp = maxAForAllEsSkip * capTau;
                if (std::isfinite(maxExp) && maxExp <= config.apx1) {
                    minSpHint = bestIdx;
                    *fastAllEsOut = true;
                    return tauMin;
                }
            }
        }
    }

    minSpHint = bestIdx;
    if (!std::isfinite(tauMin)) {
        tauMin = 1.0 / a0;
    }
    return tauMin;
}

double PlaSimulator::computeTauScratch(const std::vector<double>& state, const std::vector<double>& a,
                                       double a0, const PlaConfig& config,
                                       std::vector<double>& mu, std::vector<double>& sigma2,
                                       const std::uint64_t* activeWords,
                                       std::size_t nActiveWords) const {
    if (config.fixedTau > 0.0) return config.fixedTau;

    if (!std::isfinite(a0)) {
        throw std::runtime_error("PLA produced non-finite total propensity");
    }
    if (a0 <= 0.0) return std::numeric_limits<double>::infinity();

    mu.assign(nSpecies_, 0.0);
    sigma2.assign(nSpecies_, 0.0);
    double* muPtr = mu.data();
    double* sigPtr = sigma2.data();
    const double* aPtr = a.data();
    const FastPlaRxn* rxns = fastRxns_.data();
    const std::uint32_t* sSp = stoichSp_.data();
    const double* sCD = stoichCoeffD_.data();
    const double* sCSq = stoichCoeffSqD_.data();
    const std::size_t nRxns = fastRxns_.size();

    auto scatterRxn = [&](std::size_t r) {
        const double ar = aPtr[r];
        const std::uint32_t off = rxns[r].stoichOff;
        const std::uint32_t end = off + rxns[r].stoichLen;
        for (std::uint32_t k = off; k < end; ++k) {
            const std::uint32_t idx = sSp[k];
            muPtr[idx] += sCD[k] * ar;
            sigPtr[idx] += sCSq[k] * ar;
            if (!std::isfinite(muPtr[idx]) || !std::isfinite(sigPtr[idx])) {
                throw std::runtime_error("PLA produced non-finite tau-leaping drift or variance");
            }
        }
    };

    if (activeWords != nullptr) {
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            std::uint64_t bits = activeWords[w];
            const std::size_t base = w << 6;
            while (bits) {
                const unsigned b = plaCtz64(bits);
                bits &= bits - 1;
                scatterRxn(base + b);
            }
        }
    } else {
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (aPtr[r] <= 0.0) continue;
            scatterRxn(r);
        }
    }

    std::size_t dummyHint = 0;
    return computeTauFromMuSigma(state.data(), a0, config, muPtr, sigPtr, dummyHint);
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
    const double weps = wFactor * eps;
    const double* sv = savedState.data();
    const double* nv = newState.data();
    const double* gArr = speciesG_.data();
    const std::uint8_t* fixed = fixedSpecies_.data();
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (fixed[s]) continue;
        const double dX = std::abs(nv[s] - sv[s]);
        if (dX <= (1.0 + kTol)) continue;
        const double g = (gArr[s] > 0.0) ? gArr[s] : 1.0;
        const double bound = weps * (sv[s] > 0.0 ? sv[s] : 0.0) / g;
        if (dX > bound) {
            return false;
        }
    }
    return true;
}

void PlaSimulator::clampNegatives(std::vector<double>& state) const {
    double* st = state.data();
    for (std::size_t s = 0; s < nSpecies_; ++s) {
        if (st[s] < 0.0) st[s] = 0.0;
    }
}

void PlaSimulator::updateObservables(const std::vector<double>& state,
                                      std::vector<double>& obsValues) const {
    const std::size_t nObs = compiledGroups_.size();
    obsValues.resize(nObs);
    const double* st = state.data();
    const std::uint32_t* off = obsOff_.data();
    const std::uint32_t* sp = obsSp_.data();
    const double* wt = obsWeight_.data();
    double* out = obsValues.data();
    for (std::size_t g = 0; g < nObs; ++g) {
        double val = 0.0;
        const std::uint32_t end = off[g + 1];
        for (std::uint32_t k = off[g]; k < end; ++k) {
            val += wt[k] * st[sp[k]];
        }
        out[g] = val;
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
        if (!hasFunctional_) {
            computeAllPropensities(currentState, aOut);
            return;
        }
        const double* st = currentState.data();
        if (allFuncCompiled_) {
            double* obsOut = currentObs.data();
            const std::uint32_t* oOff = obsOff_.data();
            const std::uint32_t* oSp = obsSp_.data();
            const double* oWt = obsWeight_.data();
            for (const std::uint32_t g : funcUsedObs_) {
                double val = 0.0;
                const std::uint32_t end = oOff[g + 1];
                for (std::uint32_t k = oOff[g]; k < end; ++k) {
                    val += oWt[k] * st[oSp[k]];
                }
                obsOut[g] = val;
            }
        } else {
            updateObservables(currentState, currentObs);
        }

        const std::size_t nRxns = fastRxns_.size();
        aOut.resize(nRxns);
        const FastPlaRxn* rxns = fastRxns_.data();
        const std::uint32_t* grSp = genReactSp_.data();
        const std::uint8_t* grOff = genReactDupOff_.data();
        const std::int32_t* vmIdxArr = rxnVmIdx_.data();
        const double* obsPtr = currentObs.data();
        double* out = aOut.data();

        for (std::size_t r = 0; r < nRxns; ++r) {
            const auto& fr = rxns[r];
            if (fr.flags & 8u) {
                out[r] = 0.0;
                continue;
            }
            double prop = fr.effRate;
            if (fr.flags & 1u) {
                double baseVal = 0.0;
                const std::int32_t vIdx = vmIdxArr[r];
                if (vIdx >= 0) {
                    if (!funcVms_[static_cast<std::size_t>(vIdx)].eval(obsPtr, st, baseVal)) {
                        baseVal = fnEval.evaluate(*compiledRxns_[r].functionalExpr, dynResolver);
                    }
                } else {
                    baseVal = fnEval.evaluate(*compiledRxns_[r].functionalExpr, dynResolver);
                }
                if (!std::isfinite(baseVal)) {
                    throw std::runtime_error(
                        "PLA produced a non-finite functional rate coefficient for reaction " +
                        std::to_string(r + 1));
                }
                prop *= baseVal;
            }
            switch (fr.kind) {
                case 0:
                    break;
                case 1: {
                    const double x0 = st[fr.r0];
                    if (!std::isfinite(x0)) {
                        throw std::runtime_error("PLA produced a non-finite reaction propensity");
                    }
                    prop *= (x0 < 0.0) ? 0.0 : x0;
                    break;
                }
                case 2: {
                    const double x0 = st[fr.r0];
                    const double x1 = st[fr.r1];
                    if (!std::isfinite(x0) || !std::isfinite(x1)) {
                        throw std::runtime_error("PLA produced a non-finite reaction propensity");
                    }
                    prop *= (x0 < 0.0) ? 0.0 : x0;
                    prop *= (x1 < 0.0) ? 0.0 : x1;
                    break;
                }
                case 3: {
                    const double x0 = st[fr.r0];
                    const double x1 = x0 - 1.0;
                    if (!std::isfinite(x0) || !std::isfinite(x1)) {
                        throw std::runtime_error("PLA produced a non-finite reaction propensity");
                    }
                    prop *= (x0 < 0.0) ? 0.0 : x0;
                    prop *= (x1 < 0.0) ? 0.0 : x1;
                    break;
                }
                default: {
                    const std::uint32_t start = fr.r0;
                    const std::uint32_t end = start + fr.r1;
                    for (std::uint32_t i = start; i < end; ++i) {
                        const double eff = st[grSp[i]] - static_cast<double>(grOff[i]);
                        if (!std::isfinite(eff)) {
                            throw std::runtime_error("PLA produced a non-finite reaction propensity");
                        }
                        prop *= (eff < 0.0) ? 0.0 : eff;
                    }
                    break;
                }
            }
            if (!std::isfinite(prop)) {
                throw std::runtime_error("PLA produced a non-finite reaction propensity");
            }
            out[r] = (prop < 0.0) ? 0.0 : prop;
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
    PlaFastNormal normal01;
    auto u01 = [&](std::mt19937_64& g) noexcept -> double { return plaUniform01(g); };
    auto drawOpenUnit = [&]() noexcept -> double { return plaOpenUnit(rng); };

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
        const std::size_t r = item.rxnIdx;
        double* sPtr = st.data();
        if (fastRxns_[r].flags & 4u) {
            const std::uint32_t rStart = delayReactOff_[r];
            const std::uint32_t rEnd = delayReactOff_[r + 1];
            for (std::uint32_t k = rStart; k < rEnd; ++k) {
                const std::uint32_t idx = delayReactSp_[k];
                sPtr[idx] -= static_cast<double>(delayReactCount_[k]) * item.count;
                if (sPtr[idx] < 0.0) sPtr[idx] = 0.0;
            }
        }
        const std::uint32_t pStart = delayProdOff_[r];
        const std::uint32_t pEnd = delayProdOff_[r + 1];
        for (std::uint32_t k = pStart; k < pEnd; ++k) {
            sPtr[delayProdSp_[k]] += item.count;
        }
    };

    auto flushDueCompletions = [&](std::vector<double>& st, double curElapsed) -> bool {
        if (pendingCompletions.empty()) return false;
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

    const std::size_t nRxnsTotal = compiledRxns_.size();
    const std::size_t nActiveWords = (nRxnsTotal + 63) >> 6;
    std::vector<std::uint64_t> activeWords(nActiveWords, 0);
    std::vector<std::uint64_t> firedWords(nActiveWords, 0);

    std::vector<std::uint32_t> touchedSpecies;
    touchedSpecies.reserve(std::min<std::size_t>(nSpecies_, 64));
    std::vector<std::uint32_t> spTouchStamp(nSpecies_, 0);
    std::uint32_t curSpStamp = 0;
    std::vector<std::uint32_t> rxnTouchStamp(nRxnsTotal, 0);
    std::uint32_t curRxnStamp = 0;
    std::vector<std::uint32_t> dirtyObsList;
    std::vector<std::uint32_t> obsTouchStamp(compiledGroups_.size(), 0);
    std::uint32_t curObsStamp = 0;
    std::vector<std::pair<std::uint32_t, double>> singleDeltaSp;
    singleDeltaSp.reserve(8);

    auto applySingleReaction = [&](std::vector<double>& st, std::size_t rxnIdx,
                                   double firingElapsed) {
        singleDeltaSp.clear();
        if (rxnIdx >= compiledRxns_.size()) return;
        const auto& fr = fastRxns_[rxnIdx];
        constexpr double kMaxExactFloat64Int = 9007199254740992.0;  // 2^53
        if (fr.flags & 2u) {
            double extent = 1.0;
            if (!(fr.flags & 4u)) {
                const std::uint32_t rStart = delayReactOff_[rxnIdx];
                const std::uint32_t rEnd = delayReactOff_[rxnIdx + 1];
                for (std::uint32_t k = rStart; k < rEnd; ++k) {
                    const std::uint32_t idx = delayReactSp_[k];
                    const double avail = std::max(0.0, st[idx]);
                    const double need = static_cast<double>(delayReactCount_[k]);
                    if (avail < need) extent = std::min(extent, avail / need);
                }
                if (extent <= 0.0) return;
                for (std::uint32_t k = rStart; k < rEnd; ++k) {
                    const std::uint32_t idx = delayReactSp_[k];
                    const double oldV = st[idx];
                    double newV = oldV - static_cast<double>(delayReactCount_[k]) * extent;
                    if (newV < 0.0 && newV > -1e-12) newV = 0.0;
                    st[idx] = newV;
                    if (newV != oldV) singleDeltaSp.emplace_back(idx, newV - oldV);
                }
            }
            pendingCompletions.push({firingElapsed + compiledRxns_[rxnIdx].delay, rxnIdx, extent});
            return;
        }
        double extent = 1.0;
        const std::uint32_t off = fr.stoichOff;
        const std::uint32_t end = off + fr.stoichLen;
        for (std::uint32_t k = off; k < end; ++k) {
            const std::int32_t coeff = stoichCoeff_[k];
            if (coeff < 0) {
                const std::uint32_t idx = stoichSp_[k];
                const double avail = std::max(0.0, st[idx]);
                const double need = static_cast<double>(-coeff);
                if (avail < need) {
                    extent = std::min(extent, avail / need);
                }
            }
        }
        if (extent <= 0.0) return;
        for (std::uint32_t k = off; k < end; ++k) {
            const std::uint32_t idx = stoichSp_[k];
            const double oldV = st[idx];
            if (std::abs(oldV) >= kMaxExactFloat64Int) {
                throw std::runtime_error(
                    "PLA exact-stochastic population exceeds exact float64 integer "
                    "precision (2^53); cannot apply unit firing without stagnation");
            }
            double newV = oldV + stoichCoeffD_[k] * extent;
            if (newV < 0.0 && newV > -1e-12) {
                newV = 0.0;
            }
            st[idx] = newV;
            if (newV != oldV) singleDeltaSp.emplace_back(idx, newV - oldV);
        }
    };

    auto applyFirings = [&](const std::vector<double>& baseState,
                            const std::vector<double>& firings,
                            std::vector<double>& outState) {
        outState = baseState;
        touchedSpecies.clear();
        if (++curSpStamp == 0) {
            std::fill(spTouchStamp.begin(), spTouchStamp.end(), 0);
            curSpStamp = 1;
        }
        double* out = outState.data();
        const double* fPtr = firings.data();
        const FastPlaRxn* rxns = fastRxns_.data();
        const std::uint32_t* sSp = stoichSp_.data();
        const double* sCD = stoichCoeffD_.data();
        const std::uint64_t* fw = firedWords.data();
        std::uint32_t* stamp = spTouchStamp.data();
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            std::uint64_t bits = fw[w];
            const std::size_t base = w << 6;
            while (bits) {
                const unsigned b = plaCtz64(bits);
                bits &= bits - 1;
                const std::size_t r = base + b;
                const double k = fPtr[r];
                const auto& fr = rxns[r];
                if (fr.flags & 2u) {
                    if (!(fr.flags & 4u)) {
                        const std::uint32_t rStart = delayReactOff_[r];
                        const std::uint32_t rEnd = delayReactOff_[r + 1];
                        for (std::uint32_t j = rStart; j < rEnd; ++j) {
                            const std::uint32_t sp = delayReactSp_[j];
                            if (stamp[sp] != curSpStamp) {
                                stamp[sp] = curSpStamp;
                                touchedSpecies.push_back(sp);
                            }
                            out[sp] -= static_cast<double>(delayReactCount_[j]) * k;
                        }
                    }
                    continue;
                }
                const std::uint32_t off = fr.stoichOff;
                const std::uint32_t end = off + fr.stoichLen;
                for (std::uint32_t j = off; j < end; ++j) {
                    const std::uint32_t sp = sSp[j];
                    if (stamp[sp] != curSpStamp) {
                        stamp[sp] = curSpStamp;
                        touchedSpecies.push_back(sp);
                    }
                    out[sp] += sCD[j] * k;
                }
            }
        }
    };

    // Advance the simulation clock in elapsed coordinates relative to tStart
    // so large absolute clock origins (e.g. t_start = 1e16) never lose
    // floating-point resolution on waiting times, leaps, or output intervals.
    double elapsed = 0.0;

    // Anderson (2007/2008) per-reaction internal-time bridge queue with a
    // 3-state representation and adaptive Lazy Anderson Min-Heap (R > 128):
    //   qState[r] == 0: empty
    //   qState[r] == 1: single pending ES wait (eager esWaitT for R<=128;
    //                   lazy clock + indexed min-heap esHeap for R>128)
    //   qState[r] == 2: multi-segment complex queue in complexQueues[complexQIdx[r]]
    struct BridgeSegment {
        double dT = 0.0;
        double dK = 0.0;
        bool isContinuous = false;
    };
    struct EsHeapNode {
        double fireTime = 0.0;
        std::uint32_t rxn = 0;
    };
    constexpr std::uint32_t kDeferredTag = UINT32_MAX;
    constexpr std::size_t kIncRebuildInterval = 4096;
    const bool useEsHeap = (nRxnsTotal > 128);
    std::vector<std::uint8_t> qState(nRxnsTotal, 0);
    std::vector<double> esWaitT(nRxnsTotal, 0.0);
    std::vector<double> esBaseT(useEsHeap ? nRxnsTotal : 0, 0.0);
    std::vector<double> esLastA(useEsHeap ? nRxnsTotal : 0, 0.0);
    std::vector<std::int32_t> esHeapPos(useEsHeap ? nRxnsTotal : 0, -1);
    std::vector<EsHeapNode> esHeap;
    if (useEsHeap) esHeap.reserve(std::min<std::size_t>(nRxnsTotal, 256));
    std::vector<std::int32_t> complexQIdx(nRxnsTotal, -1);
    std::vector<std::vector<BridgeSegment>> complexQueues;
    std::vector<std::uint32_t> consumedSegments(nRxnsTotal, 0);
    std::size_t nonEmptyQueueCount = 0;
    std::size_t nComplexQueues = 0;
    std::size_t activeRxnCount = 0;

    auto esHeapSiftUp = [&](std::size_t idx) noexcept {
        EsHeapNode* h = esHeap.data();
        std::int32_t* pos = esHeapPos.data();
        const EsHeapNode item = h[idx];
        while (idx > 0) {
            const std::size_t parent = (idx - 1) >> 1;
            if (item.fireTime >= h[parent].fireTime) break;
            h[idx] = h[parent];
            pos[h[idx].rxn] = static_cast<std::int32_t>(idx);
            idx = parent;
        }
        h[idx] = item;
        pos[item.rxn] = static_cast<std::int32_t>(idx);
    };

    auto esHeapSiftDown = [&](std::size_t idx) noexcept {
        const std::size_t n = esHeap.size();
        EsHeapNode* h = esHeap.data();
        std::int32_t* pos = esHeapPos.data();
        const EsHeapNode item = h[idx];
        while (true) {
            std::size_t child = (idx << 1) + 1;
            if (child >= n) break;
            if (child + 1 < n && h[child + 1].fireTime < h[child].fireTime) {
                ++child;
            }
            if (item.fireTime <= h[child].fireTime) break;
            h[idx] = h[child];
            pos[h[idx].rxn] = static_cast<std::int32_t>(idx);
            idx = child;
        }
        h[idx] = item;
        pos[item.rxn] = static_cast<std::int32_t>(idx);
    };

    auto esHeapSet = [&](std::size_t r, double fireTime) {
        const std::int32_t cur = esHeapPos[r];
        if (cur < 0) {
            const std::size_t idx = esHeap.size();
            esHeap.push_back(EsHeapNode{fireTime, static_cast<std::uint32_t>(r)});
            esHeapPos[r] = static_cast<std::int32_t>(idx);
            esHeapSiftUp(idx);
        } else {
            const auto idx = static_cast<std::size_t>(cur);
            const double oldT = esHeap[idx].fireTime;
            esHeap[idx].fireTime = fireTime;
            if (fireTime < oldT) esHeapSiftUp(idx);
            else if (fireTime > oldT) esHeapSiftDown(idx);
        }
    };

    auto esHeapRemove = [&](std::size_t r) noexcept {
        const std::int32_t cur = esHeapPos[r];
        if (cur < 0) return;
        const auto idx = static_cast<std::size_t>(cur);
        esHeapPos[r] = -1;
        const EsHeapNode last = esHeap.back();
        esHeap.pop_back();
        if (idx < esHeap.size()) {
            const double oldT = esHeap[idx].fireTime;
            esHeap[idx] = last;
            esHeapPos[last.rxn] = static_cast<std::int32_t>(idx);
            if (last.fireTime < oldT) esHeapSiftUp(idx);
            else esHeapSiftDown(idx);
        }
    };

    auto syncState1AtElapsed = [&](std::size_t r, double newA) {
        const double dt = elapsed - esBaseT[r];
        if (dt > 0.0 && esLastA[r] > 0.0) {
            const double nw = esWaitT[r] - esLastA[r] * dt;
            esWaitT[r] = (nw > 0.0) ? nw : 0.0;
        }
        esBaseT[r] = elapsed;
        esLastA[r] = newA;
        if (newA > 0.0) {
            esHeapSet(r, elapsed + esWaitT[r] / newA);
        } else {
            esHeapRemove(r);
        }
    };

    auto initState1 = [&](std::size_t r, double ar) -> double {
        const double waitDT = -std::log(drawOpenUnit());
        qState[r] = 1;
        esWaitT[r] = waitDT;
        ++nonEmptyQueueCount;
        if (useEsHeap) {
            esBaseT[r] = elapsed;
            esLastA[r] = ar;
            if (ar > 0.0) {
                esHeapSet(r, elapsed + waitDT / ar);
            }
        }
        return waitDT;
    };

    auto ensureComplexQueue = [&](std::size_t r) -> std::vector<BridgeSegment>& {
        std::int32_t idx = complexQIdx[r];
        if (idx < 0) {
            idx = static_cast<std::int32_t>(complexQueues.size());
            complexQIdx[r] = idx;
            complexQueues.emplace_back();
            complexQueues.back().reserve(4);
        }
        auto& vec = complexQueues[static_cast<std::size_t>(idx)];
        if (qState[r] == 1) {
            if (useEsHeap) {
                const double dt = elapsed - esBaseT[r];
                if (dt > 0.0 && esLastA[r] > 0.0) {
                    const double nw = esWaitT[r] - esLastA[r] * dt;
                    esWaitT[r] = (nw > 0.0) ? nw : 0.0;
                }
                esHeapRemove(r);
                esLastA[r] = 0.0;
            }
            vec.clear();
            if (esWaitT[r] > 0.0) {
                vec.push_back(BridgeSegment{esWaitT[r], 0.0, false});
            }
            vec.push_back(BridgeSegment{0.0, 1.0, false});
            qState[r] = 2;
            ++nComplexQueues;
        }
        return vec;
    };

    auto pushBackComplex = [&](std::size_t r, const BridgeSegment& seg) {
        auto& vec = ensureComplexQueue(r);
        if (qState[r] == 0) {
            vec.clear();
            qState[r] = 2;
            ++nonEmptyQueueCount;
            ++nComplexQueues;
        }
        vec.push_back(seg);
    };

    auto popFrontComplexN = [&](std::size_t r, std::size_t count) {
        if (count == 0 || qState[r] != 2) return;
        auto& vec = complexQueues[static_cast<std::size_t>(complexQIdx[r])];
        if (count >= vec.size()) {
            vec.clear();
            qState[r] = 0;
            --nonEmptyQueueCount;
            --nComplexQueues;
        } else {
            vec.erase(vec.begin(), vec.begin() + static_cast<std::ptrdiff_t>(count));
        }
    };

    auto drawPoisson = [&](double mean) noexcept -> double {
        return plaFastPoisson(mean, rng, normal01);
    };

    auto drawBinomial = [&](double nTotal, double pFrac) -> double {
        return plaFastBinomial(nTotal, pFrac, rng, normal01);
    };

    auto sampleToInternalTime = [&](std::size_t r,
                                    double targetDT,
                                    RxnClass cls,
                                    std::uint32_t& outConsumed,
                                    bool deferEmptyPush) -> double {
        outConsumed = 0;
        if (targetDT <= 0.0) return 0.0;
        if (qState[r] == 0) {
            if (cls == RxnClass::Deterministic) {
                return targetDT;
            }
            double kFresh = 0.0;
            bool isCont = false;
            if (cls == RxnClass::Langevin) {
                const double raw = targetDT + std::sqrt(targetDT) * normal01(rng);
                kFresh = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
                isCont = true;
            } else {
                kFresh = drawPoisson(targetDT);
                isCont = false;
            }
            if (deferEmptyPush) {
                outConsumed = kDeferredTag;
                return kFresh;
            }
            pushBackComplex(r, BridgeSegment{targetDT, kFresh, isCont});
            outConsumed = 1;
            return kFresh;
        }

        auto& q = ensureComplexQueue(r);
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
                    outConsumed = static_cast<std::uint32_t>(j + 1);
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
            outConsumed = static_cast<std::uint32_t>(j + 1);
            return accK + kLeft;
        }

        const double freshDT = targetDT - accT;
        if (freshDT > 0.0) {
            if (cls == RxnClass::Deterministic) {
                q.push_back(BridgeSegment{freshDT, freshDT, true});
                outConsumed = static_cast<std::uint32_t>(q.size());
                return accK + freshDT;
            }
            if (cls == RxnClass::Langevin) {
                const double raw = freshDT + std::sqrt(freshDT) * normal01(rng);
                const double kFresh = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
                q.push_back(BridgeSegment{freshDT, kFresh, true});
                outConsumed = static_cast<std::uint32_t>(q.size());
                return accK + kFresh;
            }
            const double kFresh = drawPoisson(freshDT);
            q.push_back(BridgeSegment{freshDT, kFresh, false});
            outConsumed = static_cast<std::uint32_t>(q.size());
            return accK + kFresh;
        }
        outConsumed = static_cast<std::uint32_t>(q.size());
        return accK;
    };

    auto getNextFiringInternalTimeComplex = [&](std::size_t r) -> double {
        auto& q = complexQueues[static_cast<std::size_t>(complexQIdx[r])];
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
        q.push_back(BridgeSegment{waitDT, 0.0, false});
        q.push_back(BridgeSegment{0.0, 1.0, false});
        return accT + waitDT;
    };

    auto getNextFiringInternalTime = [&](std::size_t r) -> double {
        const std::uint8_t st = qState[r];
        if (st == 1) return esWaitT[r];
        if (st == 0) return initState1(r, 0.0);
        return getNextFiringInternalTimeComplex(r);
    };

    auto consumeNoFiringComplex = [&](std::size_t r, double dt) {
        if (dt <= 0.0 || qState[r] != 2) return;
        auto& q = complexQueues[static_cast<std::size_t>(complexQIdx[r])];
        double rem = dt;
        std::size_t drop = 0;
        while (drop < q.size() && rem > 0.0) {
            if (q[drop].dK > 0.0) {
                break;
            }
            if (rem >= q[drop].dT) {
                rem -= q[drop].dT;
                ++drop;
            } else {
                q[drop].dT -= rem;
                rem = 0.0;
            }
        }
        if (drop > 0) popFrontComplexN(r, drop);
    };

    auto consumeNoFiringInterval = [&](std::size_t r, double dt) {
        if (dt <= 0.0) return;
        const std::uint8_t st = qState[r];
        if (st == 0) return;
        if (st == 1) {
            if (!useEsHeap) {
                const double nw = esWaitT[r] - dt;
                esWaitT[r] = (nw > 0.0) ? nw : 0.0;
            }
            return;
        }
        consumeNoFiringComplex(r, dt);
    };

    auto consumeWinningEsFiring = [&](std::size_t r) {
        const std::uint8_t st = qState[r];
        if (st == 0) return;
        if (st == 1) {
            if (useEsHeap) {
                esHeapRemove(r);
                esLastA[r] = 0.0;
            }
            qState[r] = 0;
            --nonEmptyQueueCount;
            return;
        }
        auto& q = complexQueues[static_cast<std::size_t>(complexQIdx[r])];
        std::size_t drop = 0;
        while (drop < q.size() && q[drop].dK <= 0.0) {
            ++drop;
        }
        if (drop < q.size() && q[drop].dT <= 0.0 && q[drop].dK >= 1.0) {
            q[drop].dK -= 1.0;
            if (q[drop].dK <= 0.0) {
                ++drop;
            }
        }
        if (drop > 0) popFrontComplexN(r, drop);
    };

    auto stepExactMnrm = [&](std::vector<double>& st,
                             const std::vector<double>& propensities,
                             double maxDt,
                             double curStepStart,
                             double& dtOut) -> bool {
        const double* pPtr = propensities.data();
        const std::uint8_t* qs = qState.data();
        const std::uint64_t* aw = activeWords.data();
        if (useEsHeap) {
            if (nComplexQueues == 0 && esHeap.size() == activeRxnCount) {
                if (esHeap.empty()) {
                    dtOut = maxDt;
                    return false;
                }
                const EsHeapNode top = esHeap[0];
                const double minTau = std::max(0.0, top.fireTime - elapsed);
                if (minTau > maxDt) {
                    dtOut = maxDt;
                    return false;
                }
                consumeWinningEsFiring(top.rxn);
                applySingleReaction(st, top.rxn, curStepStart + minTau);
                dtOut = minTau;
                return true;
            }
            double minTau = std::numeric_limits<double>::infinity();
            std::size_t chosen = nRxnsTotal;
            for (std::size_t w = 0; w < nActiveWords; ++w) {
                std::uint64_t bits = aw[w];
                const std::size_t base = w << 6;
                while (bits) {
                    const unsigned b = plaCtz64(bits);
                    bits &= bits - 1;
                    const std::size_t r = base + b;
                    const std::uint8_t s = qs[r];
                    if (s == 0) {
                        initState1(r, pPtr[r]);
                    } else if (s == 2) {
                        const double tauR = getNextFiringInternalTimeComplex(r) / pPtr[r];
                        if (tauR < minTau) {
                            minTau = tauR;
                            chosen = r;
                        }
                    }
                }
            }
            if (!esHeap.empty()) {
                const EsHeapNode top = esHeap[0];
                const double hTau = std::max(0.0, top.fireTime - elapsed);
                if (hTau < minTau) {
                    minTau = hTau;
                    chosen = top.rxn;
                }
            }
            if (chosen >= nRxnsTotal || minTau > maxDt) {
                if (nComplexQueues > 0) {
                    for (std::size_t w = 0; w < nActiveWords; ++w) {
                        std::uint64_t bits = aw[w];
                        const std::size_t base = w << 6;
                        while (bits) {
                            const unsigned b = plaCtz64(bits);
                            bits &= bits - 1;
                            const std::size_t r = base + b;
                            if (qs[r] == 2) consumeNoFiringComplex(r, pPtr[r] * maxDt);
                        }
                    }
                }
                dtOut = maxDt;
                return false;
            }
            consumeWinningEsFiring(chosen);
            if (nComplexQueues > 0) {
                for (std::size_t w = 0; w < nActiveWords; ++w) {
                    std::uint64_t bits = aw[w];
                    const std::size_t base = w << 6;
                    while (bits) {
                        const unsigned b = plaCtz64(bits);
                        bits &= bits - 1;
                        const std::size_t r = base + b;
                        if (r != chosen && qs[r] == 2) consumeNoFiringComplex(r, pPtr[r] * minTau);
                    }
                }
            }
            applySingleReaction(st, chosen, curStepStart + minTau);
            dtOut = minTau;
            return true;
        }

        // Small network (R <= 128): division-free flat esWaitT scan.
        double minTau = std::numeric_limits<double>::infinity();
        std::size_t chosen = nRxnsTotal;
        const double* ewt = esWaitT.data();
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            std::uint64_t bits = aw[w];
            const std::size_t base = w << 6;
            while (bits) {
                const unsigned b = plaCtz64(bits);
                bits &= bits - 1;
                const std::size_t r = base + b;
                const double ar = pPtr[r];
                const double wT = (qs[r] == 1) ? ewt[r] : getNextFiringInternalTime(r);
                if (wT < minTau * ar) {
                    const double tauR = wT / ar;
                    if (tauR < minTau) {
                        minTau = tauR;
                        chosen = r;
                    }
                }
            }
        }
        if (chosen >= nRxnsTotal || minTau > maxDt) {
            for (std::size_t w = 0; w < nActiveWords; ++w) {
                std::uint64_t bits = aw[w];
                const std::size_t base = w << 6;
                while (bits) {
                    const unsigned b = plaCtz64(bits);
                    bits &= bits - 1;
                    const std::size_t r = base + b;
                    if (qs[r] == 1) {
                        const double nw = esWaitT[r] - pPtr[r] * maxDt;
                        esWaitT[r] = (nw > 0.0) ? nw : 0.0;
                    } else if (qs[r] == 2) {
                        consumeNoFiringComplex(r, pPtr[r] * maxDt);
                    }
                }
            }
            dtOut = maxDt;
            return false;
        }
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            std::uint64_t bits = aw[w];
            const std::size_t base = w << 6;
            while (bits) {
                const unsigned b = plaCtz64(bits);
                bits &= bits - 1;
                const std::size_t r = base + b;
                if (r == chosen) {
                    consumeWinningEsFiring(r);
                } else if (qs[r] == 1) {
                    const double nw = esWaitT[r] - pPtr[r] * minTau;
                    esWaitT[r] = (nw > 0.0) ? nw : 0.0;
                } else if (qs[r] == 2) {
                    consumeNoFiringComplex(r, pPtr[r] * minTau);
                }
            }
        }
        applySingleReaction(st, chosen, curStepStart + minTau);
        dtOut = minTau;
        return true;
    };

    SsaPropensityTree propTree;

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
        std::size_t chosen = nRxnsTotal;
        if (nRxnsTotal <= 32) {
            const double* pPtr = propensities.data();
            double acc = 0.0;
            for (std::size_t r = 0; r < nRxnsTotal; ++r) {
                const double pr = pPtr[r];
                acc += pr;
                if (acc >= target && pr > 0.0) {
                    chosen = r;
                    break;
                }
            }
        } else {
            chosen = propTree.select(target);
        }
        if (chosen >= nRxnsTotal) {
            for (std::size_t w = nActiveWords; w-- > 0;) {
                const std::uint64_t bits = activeWords[w];
                if (bits != 0) {
                    const unsigned topBit = 63u - plaClz64(bits);
                    chosen = (w << 6) + topBit;
                    break;
                }
            }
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
    std::vector<double> a(nRxnsTotal, 0.0);
    std::vector<double> muScratch(nSpecies_, 0.0);
    std::vector<double> sigma2Scratch(nSpecies_, 0.0);
    std::vector<RxnClass> classes(nRxnsTotal, RxnClass::ExactStochastic);
    std::vector<double> savedState;
    std::vector<double> firings(nRxnsTotal, 0.0);
    std::vector<std::uint32_t> esRxnList;
    std::vector<std::uint32_t> nonEsRxnList;
    esRxnList.reserve(std::min<std::size_t>(nRxnsTotal, 256));
    nonEsRxnList.reserve(std::min<std::size_t>(nRxnsTotal, 256));
    std::size_t minTauSpHint = 0;

    const bool canUseIncremental = (!hasFunctional_ || allFuncCompiled_);
    bool propValid = false;
    bool muSigmaValid = false;
    bool maxADirty = false;
    double cachedA0 = 0.0;
    double cachedMaxA = 0.0;
    std::size_t cachedMaxARxn = 0;
    std::size_t incStepsSinceRebuild = 0;

    auto rebuildAllPropensities = [&]() {
        computeStepPropensities(state, a);
        double a0 = 0.0;
        double maxA = 0.0;
        std::size_t maxR = 0;
        std::size_t actCount = 0;
        const double* aPtr = a.data();
        std::uint64_t* aw = activeWords.data();
        const std::uint8_t* qs = qState.data();
        const bool anyHeap = useEsHeap && (nonEmptyQueueCount > nComplexQueues);
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            const std::size_t base = w << 6;
            const std::size_t lim = std::min<std::size_t>(64, nRxnsTotal - base);
            std::uint64_t mask = 0;
            for (std::size_t b = 0; b < lim; ++b) {
                const std::size_t r = base + b;
                const double ar = aPtr[r];
                a0 += ar;
                if (ar > 0.0) {
                    mask |= (std::uint64_t(1) << b);
                    ++actCount;
                    if (ar > maxA) {
                        maxA = ar;
                        maxR = r;
                    }
                }
                if (anyHeap && qs[r] == 1 && ar != esLastA[r]) {
                    syncState1AtElapsed(r, ar);
                }
            }
            aw[w] = mask;
        }
        activeRxnCount = actCount;
        propTree.assign(a);
        cachedA0 = a0;
        cachedMaxA = maxA;
        cachedMaxARxn = maxR;
        maxADirty = false;
        propValid = true;
        muSigmaValid = false;
        incStepsSinceRebuild = 0;
    };

    auto rebuildMuSigmaFromActive = [&]() {
        muScratch.assign(nSpecies_, 0.0);
        sigma2Scratch.assign(nSpecies_, 0.0);
        double* muPtr = muScratch.data();
        double* sigPtr = sigma2Scratch.data();
        const double* aPtr = a.data();
        const FastPlaRxn* rxns = fastRxns_.data();
        const std::uint32_t* sSp = stoichSp_.data();
        const double* sCD = stoichCoeffD_.data();
        const double* sCSq = stoichCoeffSqD_.data();
        for (std::size_t w = 0; w < nActiveWords; ++w) {
            std::uint64_t bits = activeWords[w];
            const std::size_t base = w << 6;
            while (bits) {
                const unsigned b = plaCtz64(bits);
                bits &= bits - 1;
                const std::size_t r = base + b;
                const double ar = aPtr[r];
                const std::uint32_t off = rxns[r].stoichOff;
                const std::uint32_t end = off + rxns[r].stoichLen;
                for (std::uint32_t k = off; k < end; ++k) {
                    const std::uint32_t idx = sSp[k];
                    muPtr[idx] += sCD[k] * ar;
                    sigPtr[idx] += sCSq[k] * ar;
                    if (!std::isfinite(muPtr[idx]) || !std::isfinite(sigPtr[idx])) {
                        throw std::runtime_error("PLA produced non-finite tau-leaping drift or variance");
                    }
                }
            }
        }
        muSigmaValid = true;
    };

    // Hoisted raw pointers for zero-indirection incremental reaction updates.
    const FastPlaRxn* fastRxnsPtr = fastRxns_.data();
    const std::uint32_t* stoichSpPtr = stoichSp_.data();
    const double* stoichCDPtr = stoichCoeffD_.data();
    const double* stoichCSqPtr = stoichCoeffSqD_.data();
    const std::uint32_t* genReactSpPtr = genReactSp_.data();
    const std::uint8_t* genReactOffPtr = genReactDupOff_.data();
    const std::int32_t* rxnVmIdxPtr = rxnVmIdx_.data();

    auto updateReactionIncremental = [&](std::size_t r) {
        const double* st = state.data();
        const FastPlaRxn& fr = fastRxnsPtr[r];
        double newA = 0.0;
        if (!(fr.flags & 8u)) {
            double prop = fr.effRate;
            if (hasFunctional_ && (fr.flags & 1u)) {
                double baseVal = 0.0;
                const std::int32_t vIdx = rxnVmIdxPtr[r];
                if (vIdx >= 0) {
                    if (!funcVms_[static_cast<std::size_t>(vIdx)].eval(currentObs.data(), st, baseVal)) {
                        baseVal = fnEval.evaluate(*compiledRxns_[r].functionalExpr, dynResolver);
                    }
                } else {
                    baseVal = fnEval.evaluate(*compiledRxns_[r].functionalExpr, dynResolver);
                }
                if (!std::isfinite(baseVal)) {
                    throw std::runtime_error(
                        "PLA produced a non-finite functional rate coefficient for reaction " +
                        std::to_string(r + 1));
                }
                prop *= baseVal;
            }
            switch (fr.kind) {
                case 0: break;
                case 1: {
                    const double x0 = st[fr.r0];
                    prop *= (x0 > 0.0 ? x0 : 0.0);
                    break;
                }
                case 2: {
                    const double x0 = st[fr.r0];
                    const double x1 = st[fr.r1];
                    prop *= (x0 > 0.0 ? x0 : 0.0);
                    prop *= (x1 > 0.0 ? x1 : 0.0);
                    break;
                }
                case 3: {
                    const double x0 = st[fr.r0];
                    const double x1 = x0 - 1.0;
                    prop *= (x0 > 0.0 ? x0 : 0.0);
                    prop *= (x1 > 0.0 ? x1 : 0.0);
                    break;
                }
                default: {
                    const std::uint32_t start = fr.r0;
                    const std::uint32_t end = start + fr.r1;
                    for (std::uint32_t i = start; i < end; ++i) {
                        const double eff = st[genReactSpPtr[i]] - static_cast<double>(genReactOffPtr[i]);
                        prop *= (eff > 0.0) ? eff : 0.0;
                    }
                    break;
                }
            }
            if (!std::isfinite(prop)) {
                throw std::runtime_error("PLA produced a non-finite reaction propensity");
            }
            newA = (prop > 0.0) ? prop : 0.0;
        }
        double* aPtr = a.data();
        const double oldA = aPtr[r];
        const double da = newA - oldA;
        if (da == 0.0) return;
        aPtr[r] = newA;
        if ((oldA > 0.0) != (newA > 0.0)) {
            const std::uint64_t bit = std::uint64_t(1) << (r & 63);
            if (newA > 0.0) {
                activeWords[r >> 6] |= bit;
                ++activeRxnCount;
            } else {
                activeWords[r >> 6] &= ~bit;
                --activeRxnCount;
            }
        }
        if (useEsHeap && qState[r] == 1) {
            syncState1AtElapsed(r, newA);
        }
        propTree.add(r, da);
        cachedA0 = propTree.total();
        if (newA > cachedMaxA) {
            cachedMaxA = newA;
            cachedMaxARxn = r;
        } else if (r == cachedMaxARxn && newA < cachedMaxA) {
            maxADirty = true;
        }
        if (muSigmaValid) {
            const std::uint32_t off = fr.stoichOff;
            const std::uint32_t end = off + fr.stoichLen;
            double* muPtr = muScratch.data();
            double* sigPtr = sigma2Scratch.data();
            for (std::uint32_t k = off; k < end; ++k) {
                const std::uint32_t idx = stoichSpPtr[k];
                const double nMu = muPtr[idx] + stoichCDPtr[k] * da;
                const double nSig = sigPtr[idx] + stoichCSqPtr[k] * da;
                muPtr[idx] = nMu;
                sigPtr[idx] = nSig;
                if (!std::isfinite(nMu + nSig) || nSig < 0.0 ||
                    (newA == 0.0 && nSig < 1e-9 * stoichCSqPtr[k] * oldA)) {
                    muSigmaValid = false;
                }
            }
        }
    };

    auto applyIncrementalDeltas = [&](const std::vector<std::pair<std::uint32_t, double>>& deltas) {
        if (!canUseIncremental || !propValid) {
            propValid = false;
            muSigmaValid = false;
            return;
        }
        if (++incStepsSinceRebuild >= kIncRebuildInterval) {
            propValid = false;
            muSigmaValid = false;
            return;
        }
        if (deltas.empty()) return;
        if (++curRxnStamp == 0) {
            std::fill(rxnTouchStamp.begin(), rxnTouchStamp.end(), 0);
            curRxnStamp = 1;
        }
        std::uint32_t* rStamp = rxnTouchStamp.data();
        if (hasFunctional_) {
            dirtyObsList.clear();
            if (++curObsStamp == 0) {
                std::fill(obsTouchStamp.begin(), obsTouchStamp.end(), 0);
                curObsStamp = 1;
            }
            std::uint32_t* oStamp = obsTouchStamp.data();
            for (const auto& [sp, dx] : deltas) {
                const std::uint32_t oStart = spToObsOff_[sp];
                const std::uint32_t oEnd = spToObsOff_[sp + 1];
                for (std::uint32_t k = oStart; k < oEnd; ++k) {
                    const std::uint32_t g = spToObs_[k];
                    currentObs[g] += spToObsWt_[k] * dx;
                    if (oStamp[g] != curObsStamp) {
                        oStamp[g] = curObsStamp;
                        dirtyObsList.push_back(g);
                    }
                }
            }
            for (const std::uint32_t g : dirtyObsList) {
                const std::uint32_t fStart = obsToFuncRxnOff_[g];
                const std::uint32_t fEnd = obsToFuncRxnOff_[g + 1];
                for (std::uint32_t k = fStart; k < fEnd; ++k) {
                    const std::uint32_t r = obsToFuncRxn_[k];
                    if (rStamp[r] != curRxnStamp) {
                        rStamp[r] = curRxnStamp;
                        updateReactionIncremental(r);
                    }
                }
            }
        }
        for (const auto& [sp, dx] : deltas) {
            (void)dx;
            const std::uint32_t dStart = spToRxnOff_[sp];
            const std::uint32_t dEnd = spToRxnOff_[sp + 1];
            for (std::uint32_t k = dStart; k < dEnd; ++k) {
                const std::uint32_t r = spToRxn_[k];
                if (rStamp[r] != curRxnStamp) {
                    rStamp[r] = curRxnStamp;
                    updateReactionIncremental(r);
                }
            }
        }
        if (cachedA0 <= 0.0) {
            propValid = false;
            muSigmaValid = false;
        }
    };

    auto applyIncrementalFromTouched = [&]() {
        if (!canUseIncremental || !propValid ||
            touchedSpecies.size() > std::max<std::size_t>(4, nSpecies_ / 3)) {
            propValid = false;
            muSigmaValid = false;
            return;
        }
        if (++incStepsSinceRebuild >= kIncRebuildInterval) {
            propValid = false;
            muSigmaValid = false;
            return;
        }
        if (touchedSpecies.empty()) return;
        if (++curRxnStamp == 0) {
            std::fill(rxnTouchStamp.begin(), rxnTouchStamp.end(), 0);
            curRxnStamp = 1;
        }
        std::uint32_t* rStamp = rxnTouchStamp.data();
        if (hasFunctional_) {
            dirtyObsList.clear();
            if (++curObsStamp == 0) {
                std::fill(obsTouchStamp.begin(), obsTouchStamp.end(), 0);
                curObsStamp = 1;
            }
            std::uint32_t* oStamp = obsTouchStamp.data();
            for (const std::uint32_t sp : touchedSpecies) {
                const double dx = state[sp] - savedState[sp];
                if (dx == 0.0) continue;
                const std::uint32_t oStart = spToObsOff_[sp];
                const std::uint32_t oEnd = spToObsOff_[sp + 1];
                for (std::uint32_t k = oStart; k < oEnd; ++k) {
                    const std::uint32_t g = spToObs_[k];
                    currentObs[g] += spToObsWt_[k] * dx;
                    if (oStamp[g] != curObsStamp) {
                        oStamp[g] = curObsStamp;
                        dirtyObsList.push_back(g);
                    }
                }
            }
            for (const std::uint32_t g : dirtyObsList) {
                const std::uint32_t fStart = obsToFuncRxnOff_[g];
                const std::uint32_t fEnd = obsToFuncRxnOff_[g + 1];
                for (std::uint32_t k = fStart; k < fEnd; ++k) {
                    const std::uint32_t r = obsToFuncRxn_[k];
                    if (rStamp[r] != curRxnStamp) {
                        rStamp[r] = curRxnStamp;
                        updateReactionIncremental(r);
                    }
                }
            }
        }
        for (const std::uint32_t sp : touchedSpecies) {
            if (state[sp] == savedState[sp]) continue;
            const std::uint32_t dStart = spToRxnOff_[sp];
            const std::uint32_t dEnd = spToRxnOff_[sp + 1];
            for (std::uint32_t k = dStart; k < dEnd; ++k) {
                const std::uint32_t r = spToRxn_[k];
                if (rStamp[r] != curRxnStamp) {
                    rStamp[r] = curRxnStamp;
                    updateReactionIncremental(r);
                }
            }
        }
        if (cachedA0 <= 0.0) {
            propValid = false;
            muSigmaValid = false;
        }
    };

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
                propValid = false;
                muSigmaValid = false;
                if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                    hitStopCondition = true;
                    break;
                }
            }
            if (!propValid) {
                rebuildAllPropensities();
            }

            const double a0 = cachedA0;
            if (!std::isfinite(a0)) {
                throw std::runtime_error("PLA produced non-finite total propensity");
            }
            if (a0 <= 0.0) {
                if (!pendingCompletions.empty()) {
                    const double nextDue = pendingCompletions.top().completionElapsed;
                    if (nextDue <= nextOutputElapsed) {
                        elapsed = std::max(elapsed, nextDue);
                        if (flushDueCompletions(state, elapsed)) {
                            propValid = false;
                            muSigmaValid = false;
                        }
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
            if (maxADirty) {
                double mA = 0.0;
                std::size_t mR = 0;
                const double* aPtr = a.data();
                for (std::size_t w = 0; w < nActiveWords; ++w) {
                    std::uint64_t bits = activeWords[w];
                    const std::size_t base = w << 6;
                    while (bits) {
                        const unsigned b = plaCtz64(bits);
                        bits &= bits - 1;
                        const std::size_t r = base + b;
                        if (aPtr[r] > mA) {
                            mA = aPtr[r];
                            mR = r;
                        }
                    }
                }
                cachedMaxA = mA;
                cachedMaxARxn = mR;
                maxADirty = false;
            }

            double trialTau = 0.0;
            bool fastAllES = false;
            if (config.fixedTau > 0.0) {
                trialTau = config.fixedTau;
            } else if (usePostAdaptiveTau && hasPostTau) {
                trialTau = postTau;
                if (config.checkType == PlaConfig::CheckType::PostNeg) {
                    if (!muSigmaValid) rebuildMuSigmaFromActive();
                    const double epsTau = computeTauFromMuSigma(
                        state.data(), a0, config, muScratch.data(), sigma2Scratch.data(),
                        minTauSpHint, std::min(trialTau, maxTau), cachedMaxA, &fastAllES);
                    if (std::isfinite(epsTau) && epsTau > 0.0) {
                        trialTau = std::min(trialTau, epsTau);
                    }
                }
            } else {
                if (!muSigmaValid) rebuildMuSigmaFromActive();
                trialTau = computeTauFromMuSigma(
                    state.data(), a0, config, muScratch.data(), sigma2Scratch.data(),
                    minTauSpHint, maxTau, cachedMaxA, &fastAllES);
            }
            if (!std::isfinite(trialTau) || trialTau <= 0.0) {
                systemInactive = true;
                elapsed = totalSpan;
                break;
            }

            const bool wasCappedByOutput = (trialTau > maxTau);
            double tau = wasCappedByOutput ? maxTau : trialTau;

            if (!fastAllES) {
                const double maxExpected = cachedMaxA * tau;
                fastAllES = !(std::isinf(maxExpected) && maxExpected > 0.0) &&
                            (!std::isfinite(maxExpected) || maxExpected <= config.apx1);
            }

            if (fastAllES) {
                if (nComplexQueues == 0 && !hasFunctional_ && !hasAnyDelay_ &&
                    !stopIfExpr.has_value() && config.fixedTau <= 0.0 &&
                    !rxnToRxnOff_.empty() && muSigmaValid && !maxADirty &&
                    minTauSpHint < nonFixedSpecies_.size() &&
                    (nonEmptyQueueCount == 0 || !useEsHeap || esHeap.size() == activeRxnCount)) {
                    // Register-pinned tight exact-SSA / MNRM loop while O(1) tau-hint
                    // upper bound guarantees allES remains true.
                    double* stPtr = state.data();
                    double* aPtr = a.data();
                    double* muPtr = muScratch.data();
                    double* sigPtr = sigma2Scratch.data();
                    std::uint64_t* awPtr = activeWords.data();
                    const std::uint32_t* r2rOff = rxnToRxnOff_.data();
                    const std::uint32_t* r2r = rxnToRxn_.data();
                    const double* gArr = speciesG_.data();
                    const std::uint32_t hintSp = nonFixedSpecies_[minTauSpHint];
                    const double hintG = (gArr[hintSp] > 0.0) ? gArr[hintSp] : 1.0;
                    const double eps = config.eps;
                    const double apx1 = config.apx1;
                    const bool smallRxns = (nRxnsTotal <= 32);
                    const bool useMnrm = (nonEmptyQueueCount > 0);
                    double curA0 = a0;
                    constexpr double kMaxExactFloat64Int = 9007199254740992.0;

                    for (;;) {
                        const double remDt = nextOutputElapsed - elapsed;
                        double stepDt = 0.0;
                        std::size_t chosen = nRxnsTotal;

                        if (!useMnrm) {
                            stepDt = -std::log(plaOpenUnit(rng)) / curA0;
                            if (stepDt > remDt) {
                                elapsed = nextOutputElapsed;
                                cachedA0 = curA0;
                                if (smallRxns) propTree.setTotal(curA0);
                                break;
                            }
                            const double target = plaUniform01(rng) * curA0;
                            if (smallRxns) {
                                double acc = 0.0;
                                for (std::size_t r = 0; r < nRxnsTotal; ++r) {
                                    const double pr = aPtr[r];
                                    acc += pr;
                                    if (acc >= target && pr > 0.0) {
                                        chosen = r;
                                        break;
                                    }
                                }
                            } else {
                                chosen = propTree.select(target);
                            }
                            if (chosen >= nRxnsTotal) {
                                for (std::size_t w = nActiveWords; w-- > 0;) {
                                    const std::uint64_t bits = awPtr[w];
                                    if (bits != 0) {
                                        chosen = (w << 6) + (63u - plaClz64(bits));
                                        break;
                                    }
                                }
                            }
                        } else if (useEsHeap) {
                            if (esHeap.empty()) {
                                elapsed = nextOutputElapsed;
                                cachedA0 = curA0;
                                break;
                            }
                            const EsHeapNode top = esHeap[0];
                            stepDt = std::max(0.0, top.fireTime - elapsed);
                            if (stepDt > remDt) {
                                elapsed = nextOutputElapsed;
                                cachedA0 = curA0;
                                break;
                            }
                            chosen = top.rxn;
                            consumeWinningEsFiring(chosen);
                        } else {
                            // Small-network eager flat esWaitT MNRM (R <= 128).
                            double minTau = std::numeric_limits<double>::infinity();
                            std::uint8_t* qs = qState.data();
                            double* ewt = esWaitT.data();
                            for (std::size_t w = 0; w < nActiveWords; ++w) {
                                std::uint64_t bits = awPtr[w];
                                const std::size_t base = w << 6;
                                while (bits) {
                                    const unsigned b = plaCtz64(bits);
                                    bits &= bits - 1;
                                    const std::size_t r = base + b;
                                    const double ar = aPtr[r];
                                    const double wT = (qs[r] == 1) ? ewt[r] : initState1(r, ar);
                                    if (wT < minTau * ar) {
                                        const double tauR = wT / ar;
                                        if (tauR < minTau) {
                                            minTau = tauR;
                                            chosen = r;
                                        }
                                    }
                                }
                            }
                            if (chosen >= nRxnsTotal || minTau > remDt) {
                                for (std::size_t w = 0; w < nActiveWords; ++w) {
                                    std::uint64_t bits = awPtr[w];
                                    const std::size_t base = w << 6;
                                    while (bits) {
                                        const unsigned b = plaCtz64(bits);
                                        bits &= bits - 1;
                                        const std::size_t r = base + b;
                                        if (qs[r] == 1) {
                                            const double nw = ewt[r] - aPtr[r] * remDt;
                                            ewt[r] = (nw > 0.0) ? nw : 0.0;
                                        }
                                    }
                                }
                                elapsed = nextOutputElapsed;
                                cachedA0 = curA0;
                                if (smallRxns) propTree.setTotal(curA0);
                                break;
                            }
                            stepDt = minTau;
                            for (std::size_t w = 0; w < nActiveWords; ++w) {
                                std::uint64_t bits = awPtr[w];
                                const std::size_t base = w << 6;
                                while (bits) {
                                    const unsigned b = plaCtz64(bits);
                                    bits &= bits - 1;
                                    const std::size_t r = base + b;
                                    if (r == chosen) {
                                        qs[r] = 0;
                                        --nonEmptyQueueCount;
                                    } else if (qs[r] == 1) {
                                        const double nw = ewt[r] - aPtr[r] * minTau;
                                        ewt[r] = (nw > 0.0) ? nw : 0.0;
                                    }
                                }
                            }
                        }

                        // Advance elapsed BEFORE propensity/heap sync so lazy
                        // Anderson clock sees the exact firing time.
                        const double prevElapsed = elapsed;
                        elapsed += stepDt;

                        // Apply chosen reaction stoichiometry directly.
                        const FastPlaRxn& cfr = fastRxnsPtr[chosen];
                        const std::uint32_t cOff = cfr.stoichOff;
                        const std::uint32_t cEnd = cOff + cfr.stoichLen;
                        double extent = 1.0;
                        for (std::uint32_t k = cOff; k < cEnd; ++k) {
                            const std::int32_t coeff = stoichCoeff_[k];
                            if (coeff < 0) {
                                const std::uint32_t idx = stoichSpPtr[k];
                                const double avail = stPtr[idx] > 0.0 ? stPtr[idx] : 0.0;
                                const double need = static_cast<double>(-coeff);
                                if (avail < need) extent = std::min(extent, avail / need);
                            }
                        }
                        if (extent > 0.0) {
                            for (std::uint32_t k = cOff; k < cEnd; ++k) {
                                const std::uint32_t idx = stoichSpPtr[k];
                                const double oldV = stPtr[idx];
                                if (std::abs(oldV) >= kMaxExactFloat64Int) {
                                    throw std::runtime_error(
                                        "PLA exact-stochastic population exceeds exact float64 integer "
                                        "precision (2^53); cannot apply unit firing without stagnation");
                                }
                                double newV = oldV + stoichCDPtr[k] * extent;
                                if (newV < 0.0 && newV > -1e-12) newV = 0.0;
                                stPtr[idx] = newV;
                            }
                            const std::uint32_t dStart = r2rOff[chosen];
                            const std::uint32_t dEnd = r2rOff[chosen + 1];
                            for (std::uint32_t di = dStart; di < dEnd; ++di) {
                                const std::uint32_t r = r2r[di];
                                const FastPlaRxn& fr = fastRxnsPtr[r];
                                double prop = fr.effRate;
                                if (fr.flags & 8u) {
                                    prop = 0.0;
                                } else {
                                    switch (fr.kind) {
                                        case 0: break;
                                        case 1: {
                                            const double x0 = stPtr[fr.r0];
                                            prop *= (x0 > 0.0 ? x0 : 0.0);
                                            break;
                                        }
                                        case 2: {
                                            const double x0 = stPtr[fr.r0];
                                            const double x1 = stPtr[fr.r1];
                                            prop *= (x0 > 0.0 ? x0 : 0.0);
                                            prop *= (x1 > 0.0 ? x1 : 0.0);
                                            break;
                                        }
                                        case 3: {
                                            const double x0 = stPtr[fr.r0];
                                            const double x1 = x0 - 1.0;
                                            prop *= (x0 > 0.0 ? x0 : 0.0);
                                            prop *= (x1 > 0.0 ? x1 : 0.0);
                                            break;
                                        }
                                        default: {
                                            const std::uint32_t gStart = fr.r0;
                                            const std::uint32_t gEnd = gStart + fr.r1;
                                            for (std::uint32_t i = gStart; i < gEnd; ++i) {
                                                const double eff = stPtr[genReactSpPtr[i]] -
                                                                   static_cast<double>(genReactOffPtr[i]);
                                                prop *= (eff > 0.0 ? eff : 0.0);
                                            }
                                            break;
                                        }
                                    }
                                }
                                if (!std::isfinite(prop)) {
                                    throw std::runtime_error("PLA produced a non-finite reaction propensity");
                                }
                                const double newA = (prop > 0.0) ? prop : 0.0;
                                const double oldA = aPtr[r];
                                const double da = newA - oldA;
                                if (da == 0.0) continue;
                                aPtr[r] = newA;
                                if ((oldA > 0.0) != (newA > 0.0)) {
                                    const std::uint64_t bit = std::uint64_t(1) << (r & 63);
                                    if (newA > 0.0) {
                                        awPtr[r >> 6] |= bit;
                                        ++activeRxnCount;
                                    } else {
                                        awPtr[r >> 6] &= ~bit;
                                        --activeRxnCount;
                                    }
                                }
                                if (useEsHeap && qState[r] == 1) {
                                    syncState1AtElapsed(r, newA);
                                }
                                if (smallRxns) {
                                    curA0 += da;
                                } else {
                                    propTree.add(r, da);
                                    curA0 = propTree.total();
                                }
                                if (newA > cachedMaxA) {
                                    cachedMaxA = newA;
                                    cachedMaxARxn = r;
                                } else if (r == cachedMaxARxn && newA < cachedMaxA) {
                                    maxADirty = true;
                                }
                                if (muSigmaValid) {
                                    const std::uint32_t sOff = fr.stoichOff;
                                    const std::uint32_t sEnd = sOff + fr.stoichLen;
                                    for (std::uint32_t k = sOff; k < sEnd; ++k) {
                                        const std::uint32_t spIdx = stoichSpPtr[k];
                                        const double nMu = muPtr[spIdx] + stoichCDPtr[k] * da;
                                        const double nSig = sigPtr[spIdx] + stoichCSqPtr[k] * da;
                                        muPtr[spIdx] = nMu;
                                        sigPtr[spIdx] = nSig;
                                        if (!std::isfinite(nMu + nSig) || nSig < 0.0 ||
                                            (newA == 0.0 && nSig < 1e-9 * stoichCSqPtr[k] * oldA)) {
                                            muSigmaValid = false;
                                        }
                                    }
                                }
                            }
                        }

                        // If in MNRM heap mode, re-initialize chosen if still active
                        // so esHeap stays synchronized with activeRxnCount.
                        if (useMnrm && useEsHeap && aPtr[chosen] > 0.0 && qState[chosen] == 0) {
                            initState1(chosen, aPtr[chosen]);
                        }

                        checkPlaProgress(prevElapsed, elapsed);
                        hasPostTau = false;
                        ++incStepsSinceRebuild;

                        if (elapsed >= nextOutputElapsed || curA0 <= 0.0 || !std::isfinite(curA0) ||
                            !muSigmaValid || maxADirty || incStepsSinceRebuild >= kIncRebuildInterval ||
                            (useMnrm && (nonEmptyQueueCount == 0 || (useEsHeap && esHeap.size() != activeRxnCount)))) {
                            cachedA0 = curA0;
                            if (smallRxns) propTree.setTotal(curA0);
                            if (curA0 <= 0.0 || incStepsSinceRebuild >= kIncRebuildInterval) {
                                propValid = false;
                                muSigmaValid = false;
                            }
                            break;
                        }

                        // Inline O(1) tau-hint upper bound check: stay in tight loop
                        // if hint species alone guarantees maxA * tau <= apx1.
                        const double absMu = std::abs(muPtr[hintSp]);
                        const double s2 = sigPtr[hintSp];
                        if (absMu < 1e-30 && s2 < 1e-30) {
                            cachedA0 = curA0;
                            if (smallRxns) propTree.setTotal(curA0);
                            break;
                        }
                        const double xs = stPtr[hintSp] > 0.0 ? stPtr[hintSp] : 0.0;
                        const double bound = std::max(eps * xs / hintG, 1.0);
                        const double bMu = (absMu > 0.0) ? (bound / absMu) : std::numeric_limits<double>::infinity();
                        const double bSig = (s2 > 0.0)
                            ? ((bound < 1e150) ? ((bound * bound) / s2) : ([&]() {
                                  const double rr = bound / std::sqrt(s2);
                                  return rr * rr;
                              }()))
                            : std::numeric_limits<double>::infinity();
                        const double tauH = (bMu < bSig) ? bMu : bSig;
                        const double remNext = nextOutputElapsed - elapsed;
                        const double capTau = (tauH < remNext) ? tauH : remNext;
                        if (!(std::isfinite(tauH) && tauH > 0.0 && cachedMaxA * capTau <= apx1)) {
                            cachedA0 = curA0;
                            if (smallRxns) propTree.setTotal(curA0);
                            break;
                        }
                    }
                    continue;
                }

                double dtTaken = 0.0;
                const bool fired = (nonEmptyQueueCount == 0)
                    ? stepExactSsa(state, a, a0, maxTau, elapsed, dtTaken)
                    : stepExactMnrm(state, a, maxTau, elapsed, dtTaken);
                if (!fired) {
                    elapsed += maxTau;
                    if (flushDueCompletions(state, elapsed)) {
                        propValid = false;
                        muSigmaValid = false;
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
                if (flushDueCompletions(state, elapsed)) {
                    propValid = false;
                    muSigmaValid = false;
                } else {
                    applyIncrementalDeltas(singleDeltaSp);
                }
                checkPlaProgress(prevElapsed, elapsed);
                hasPostTau = false;
                if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                    hitStopCondition = true;
                    break;
                }
                continue;
            }

            // Fused Pass 1: classify active reactions; use O(1) esHeap peek
            // when useEsHeap (R > 128), or division-free flat scan when R <= 128.
            esRxnList.clear();
            nonEsRxnList.clear();
            std::size_t esRxn = nRxnsTotal;
            double tauES = std::numeric_limits<double>::infinity();
            bool fireES = false;
            bool allES = false;
            {
                const double gg1 = config.gg1;
                const double apx1 = config.apx1;
                const bool useSq = (gg1 < 1e150);
                const double gg1Sq = useSq ? (gg1 * gg1) : std::numeric_limits<double>::infinity();
                const double* aPtr = a.data();
                RxnClass* cls = classes.data();
                const std::uint8_t* qs = qState.data();
                const double* ewt = esWaitT.data();
                double boundTau = tau;

                for (std::size_t w = 0; w < nActiveWords; ++w) {
                    std::uint64_t bits = activeWords[w];
                    const std::size_t base = w << 6;
                    while (bits) {
                        const unsigned b = plaCtz64(bits);
                        bits &= bits - 1;
                        const std::size_t r = base + b;
                        const double ar = aPtr[r];
                        const double expectedFirings = ar * tau;
                        RxnClass c;
                        if (std::isinf(expectedFirings) && expectedFirings > 0.0) {
                            c = RxnClass::Deterministic;
                        } else if (!std::isfinite(expectedFirings) || expectedFirings <= 0.0) {
                            c = RxnClass::ExactStochastic;
                        } else if (useSq ? (expectedFirings > gg1Sq) : (std::sqrt(expectedFirings) > gg1)) {
                            c = RxnClass::Deterministic;
                        } else if (expectedFirings > gg1) {
                            c = RxnClass::Langevin;
                        } else if (expectedFirings > apx1) {
                            c = RxnClass::Poisson;
                        } else {
                            c = RxnClass::ExactStochastic;
                        }
                        cls[r] = c;
                        if (c == RxnClass::ExactStochastic) {
                            if (useEsHeap) {
                                const std::uint8_t s = qs[r];
                                if (s == 0) {
                                    initState1(r, ar);
                                } else if (s == 2) {
                                    esRxnList.push_back(static_cast<std::uint32_t>(r));
                                    const double tauESr = getNextFiringInternalTimeComplex(r) / ar;
                                    if (tauESr < tauES) {
                                        tauES = tauESr;
                                        esRxn = r;
                                    }
                                }
                            } else {
                                esRxnList.push_back(static_cast<std::uint32_t>(r));
                                const double wT = (qs[r] == 1) ? ewt[r] : getNextFiringInternalTime(r);
                                if (wT < boundTau * ar) {
                                    const double tauESr = wT / ar;
                                    if (tauESr < tauES) {
                                        tauES = tauESr;
                                        esRxn = r;
                                        if (tauES < boundTau) boundTau = tauES;
                                    }
                                }
                            }
                        } else {
                            if (useEsHeap && qs[r] == 1) {
                                ensureComplexQueue(r);
                            }
                            nonEsRxnList.push_back(static_cast<std::uint32_t>(r));
                        }
                    }
                }
                if (useEsHeap && !esHeap.empty()) {
                    const EsHeapNode top = esHeap[0];
                    const double hTau = std::max(0.0, top.fireTime - elapsed);
                    if (hTau < tauES) {
                        tauES = hTau;
                        esRxn = top.rxn;
                    }
                }
            }

            if (tauES < tau) {
                tau = tauES;
                fireES = true;
                const double gg1 = config.gg1;
                const double apx1 = config.apx1;
                const bool useSq = (gg1 < 1e150);
                const double gg1Sq = useSq ? (gg1 * gg1) : std::numeric_limits<double>::infinity();
                const double* aPtr = a.data();
                RxnClass* cls = classes.data();
                const std::uint8_t* qs = qState.data();
                while (!nonEsRxnList.empty()) {
                    bool shrank = false;
                    std::size_t writePos = 0;
                    for (std::size_t i = 0; i < nonEsRxnList.size(); ++i) {
                        const std::uint32_t r = nonEsRxnList[i];
                        const double ar = aPtr[r];
                        const double ef = ar * tau;
                        RxnClass c;
                        if (std::isinf(ef) && ef > 0.0) {
                            c = RxnClass::Deterministic;
                        } else if (!std::isfinite(ef) || ef <= 0.0) {
                            c = RxnClass::ExactStochastic;
                        } else if (useSq ? (ef > gg1Sq) : (std::sqrt(ef) > gg1)) {
                            c = RxnClass::Deterministic;
                        } else if (ef > gg1) {
                            c = RxnClass::Langevin;
                        } else if (ef > apx1) {
                            c = RxnClass::Poisson;
                        } else {
                            c = RxnClass::ExactStochastic;
                        }
                        cls[r] = c;
                        if (c == RxnClass::ExactStochastic) {
                            double tauESr = std::numeric_limits<double>::infinity();
                            if (useEsHeap) {
                                if (qs[r] == 0) {
                                    tauESr = initState1(r, ar) / ar;
                                } else if (qs[r] == 2) {
                                    esRxnList.push_back(r);
                                    tauESr = getNextFiringInternalTimeComplex(r) / ar;
                                }
                            } else {
                                esRxnList.push_back(r);
                                tauESr = getNextFiringInternalTime(r) / ar;
                            }
                            if (tauESr < tauES) {
                                tauES = tauESr;
                                esRxn = r;
                                shrank = true;
                            }
                        } else {
                            nonEsRxnList[writePos++] = r;
                        }
                    }
                    nonEsRxnList.resize(writePos);
                    if (nonEsRxnList.empty()) {
                        allES = true;
                        tau = tauES;
                        break;
                    }
                    if (shrank) {
                        tau = tauES;
                    } else {
                        break;
                    }
                }
            }

            if (allES) {
                if (tau <= maxTau && esRxn < nRxnsTotal) {
                    consumeWinningEsFiring(esRxn);
                    for (const std::uint32_t r : esRxnList) {
                        if (r != esRxn) {
                            consumeNoFiringInterval(r, a[r] * tau);
                        }
                    }
                    applySingleReaction(state, esRxn, elapsed + tau);
                    const double prevElapsed = elapsed;
                    elapsed += tau;
                    if (flushDueCompletions(state, elapsed)) {
                        propValid = false;
                        muSigmaValid = false;
                    } else {
                        applyIncrementalDeltas(singleDeltaSp);
                    }
                    checkPlaProgress(prevElapsed, elapsed);
                    hasPostTau = false;
                    if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                        hitStopCondition = true;
                        break;
                    }
                    continue;
                }
                for (const std::uint32_t r : esRxnList) {
                    if (qState[r] != 0) {
                        consumeNoFiringInterval(r, a[r] * maxTau);
                    }
                }
                elapsed += maxTau;
                if (flushDueCompletions(state, elapsed)) {
                    propValid = false;
                    muSigmaValid = false;
                    if (stopIfExpr.has_value() && stopConditionMet(tStart + elapsed, state)) {
                        hitStopCondition = true;
                        break;
                    }
                    continue;
                }
                elapsed = nextOutputElapsed;
                break;
            }

            // Sample all non-ES reactions over tau using the dense nonEsRxnList
            // and include the winning ES firing (if any) BEFORE postleap
            // checking so competing-reactant depletion triggers rollback instead
            // of silently dropping esRxn.
            savedState = state;
            bool anyConsumedComplex = false;
            std::fill(firedWords.begin(), firedWords.end(), std::uint64_t(0));
            for (const std::uint32_t r : nonEsRxnList) {
                consumedSegments[r] = 0;
                const double mean = a[r] * tau;
                if (!std::isfinite(mean)) {
                    throw std::runtime_error("PLA produced non-finite expected reaction firings");
                }
                if (mean <= 0.0) {
                    firings[r] = 0.0;
                    continue;
                }
                const double k = sampleToInternalTime(r, mean, classes[r], consumedSegments[r], true);
                firings[r] = k;
                if (k > 0.0) firedWords[r >> 6] |= (std::uint64_t(1) << (r & 63));
                if (consumedSegments[r] > 0 && consumedSegments[r] != kDeferredTag) {
                    anyConsumedComplex = true;
                }
            }
            if (fireES && esRxn < nRxnsTotal) {
                firings[esRxn] = 1.0;
                firedWords[esRxn >> 6] |= (std::uint64_t(1) << (esRxn & 63));
            }

            applyFirings(savedState, firings, state);
            auto checkTouchedEps = [&](double wFactor) -> bool {
                constexpr double kTol = 1e-9;
                const double weps = wFactor * config.eps;
                const double* sv = savedState.data();
                const double* nv = state.data();
                const double* gArr = speciesG_.data();
                for (const std::uint32_t s : touchedSpecies) {
                    const double dX = std::abs(nv[s] - sv[s]);
                    if (dX <= (1.0 + kTol)) continue;
                    const double g = (gArr[s] > 0.0) ? gArr[s] : 1.0;
                    const double bound = weps * (sv[s] > 0.0 ? sv[s] : 0.0) / g;
                    if (dX > bound) return false;
                }
                return true;
            };
            auto postleapPasses = [&](const std::vector<double>& candidate) -> bool {
                const double* cand = candidate.data();
                for (const std::uint32_t s : touchedSpecies) {
                    if (cand[s] < -1e-9) return false;
                }
                if (useEpsPostcheck && !checkTouchedEps(1.0)) {
                    return false;
                }
                return true;
            };

            bool accepted = postleapPasses(state);
            bool wasRejected = !accepted;
            if (!accepted) {
                // Materialize deferred first-try bridge segments before rollback splitting.
                for (const std::uint32_t r : nonEsRxnList) {
                    if (consumedSegments[r] == kDeferredTag) {
                        pushBackComplex(r, BridgeSegment{
                            a[r] * tau, firings[r], classes[r] == RxnClass::Langevin});
                    }
                }
                fireES = false;
                constexpr int kMaxRollbackAttempts = 64;
                const double pShrink = config.p;
                for (int attempt = 0; attempt < kMaxRollbackAttempts; ++attempt) {
                    tau *= pShrink;
                    if (tau <= minTauFloor) {
                        break;
                    }
                    anyConsumedComplex = false;
                    std::fill(firedWords.begin(), firedWords.end(), std::uint64_t(0));
                    for (const std::uint32_t r : nonEsRxnList) {
                        consumedSegments[r] = 0;
                        const double newMean = a[r] * tau;
                        if (newMean <= 0.0) {
                            firings[r] = 0.0;
                            continue;
                        }
                        const double k = sampleToInternalTime(
                            r, newMean, classes[r], consumedSegments[r], false);
                        firings[r] = k;
                        if (k > 0.0) firedWords[r >> 6] |= (std::uint64_t(1) << (r & 63));
                        if (consumedSegments[r] > 0) anyConsumedComplex = true;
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
                        propValid = false;
                        muSigmaValid = false;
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
                if (flushDueCompletions(state, elapsed)) {
                    propValid = false;
                    muSigmaValid = false;
                } else {
                    applyIncrementalDeltas(singleDeltaSp);
                }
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
            if (fireES && esRxn < nRxnsTotal) {
                consumeWinningEsFiring(esRxn);
            }
            if (!esRxnList.empty()) {
                const double* aPtr = a.data();
                std::uint8_t* qs = qState.data();
                double* ewt = esWaitT.data();
                for (const std::uint32_t r : esRxnList) {
                    if (fireES && r == esRxn) continue;
                    if (!useEsHeap && qs[r] == 1) {
                        const double nw = ewt[r] - aPtr[r] * tau;
                        ewt[r] = (nw > 0.0) ? nw : 0.0;
                    } else if (qs[r] == 2) {
                        consumeNoFiringComplex(r, aPtr[r] * tau);
                    }
                }
            }
            if (anyConsumedComplex) {
                for (const std::uint32_t r : nonEsRxnList) {
                    if (consumedSegments[r] > 0 && consumedSegments[r] != kDeferredTag) {
                        popFrontComplexN(r, consumedSegments[r]);
                    }
                }
            }

            if (usePostAdaptiveTau && ((!wasCappedByOutput && !fireES) || wasRejected)) {
                if (config.checkType == PlaConfig::CheckType::PostNeg) {
                    postTau = std::min(std::max(tau * config.q, minTauFloor), maxPostTau);
                } else {
                    if (checkTouchedEps(config.w)) {
                        postTau = std::min(std::max(tau * config.q, minTauFloor), maxPostTau);
                    } else {
                        const double pp = 0.5 * (1.0 + config.p);
                        postTau = std::max(tau * pp, minTauFloor);
                    }
                }
                hasPostTau = true;
            }

            if (hasAnyDelay_) {
                for (std::size_t w = 0; w < nActiveWords; ++w) {
                    std::uint64_t bits = firedWords[w];
                    const std::size_t base = w << 6;
                    while (bits) {
                        const unsigned b = plaCtz64(bits);
                        bits &= bits - 1;
                        const std::size_t r = base + b;
                        if (fastRxns_[r].flags & 2u) {
                            const double fireOffset = (fireES && r == esRxn) ? tau : (0.5 * tau);
                            pendingCompletions.push({elapsed + fireOffset + compiledRxns_[r].delay, r, firings[r]});
                        }
                    }
                }
            }

            for (const std::uint32_t s : touchedSpecies) {
                if (state[s] < 0.0) state[s] = 0.0;
            }
            const double prevElapsed = elapsed;
            elapsed += tau;
            if (flushDueCompletions(state, elapsed)) {
                propValid = false;
                muSigmaValid = false;
            } else {
                applyIncrementalFromTouched();
            }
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
