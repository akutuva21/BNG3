#include "compile/CompiledModel.hpp"
#include "engine/BatchSsa.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace bng::engine {

namespace {

// Centered online moments and pairwise merging avoid subtracting two large,
// nearly equal raw moments when the ensemble has a small spread.
struct RunningMoments {
    std::size_t count = 0;
    double sum = 0.0;
    double mean = 0.0;
    double centeredSumSquares = 0.0;

    void add(double value) {
        ++count;
        sum += value;
        const double n = static_cast<double>(count);
        const double delta = value - mean;
        if (std::isfinite(delta)) {
            mean += delta / n;
            centeredSumSquares += delta * (value - mean);
        } else {
            const double scaledDelta = value / n - mean / n;
            mean += scaledDelta;
            centeredSumSquares += delta * (value - mean);
        }
    }

    void merge(const RunningMoments& other) {
        if (other.count == 0) return;
        if (count == 0) {
            *this = other;
            return;
        }
        const std::size_t combinedCount = count + other.count;
        const double delta = other.mean - mean;
        const double otherWeight = static_cast<double>(other.count) / static_cast<double>(combinedCount);
        if (std::isfinite(delta)) {
            centeredSumSquares += other.centeredSumSquares
                + delta * delta * static_cast<double>(count) * otherWeight;
            mean += delta * otherWeight;
        } else {
            const double thisWeight = static_cast<double>(count) / static_cast<double>(combinedCount);
            mean = mean * thisWeight + other.mean * otherWeight;
            centeredSumSquares = (std::isnan(mean) || std::isnan(centeredSumSquares) || std::isnan(other.centeredSumSquares))
                ? std::numeric_limits<double>::quiet_NaN()
                : std::numeric_limits<double>::infinity();
        }
        sum += other.sum;
        count = combinedCount;
    }

    double average() const {
        if (count == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double avg = sum / static_cast<double>(count);
        return std::isfinite(avg) ? avg : mean;
    }

    double standardDeviation() const {
        if (count == 0) return 0.0;
        if (std::isnan(centeredSumSquares)) return std::numeric_limits<double>::quiet_NaN();
        return centeredSumSquares <= 0.0
            ? 0.0
            : std::sqrt(centeredSumSquares / static_cast<double>(count));
    }
};

int32_t checkedPopulation(double population) {
    if (!std::isfinite(population)
        || population < std::numeric_limits<int32_t>::min()
        || population > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("Batch SSA: population is outside int32 range");
    }
    return static_cast<int32_t>(population);
}

void validateInitialSpeciesPopulations(const GeneratedNetwork& network) {
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const double amt = network.species.get(i).getAmount();
        if (!std::isfinite(amt) || amt < 0.0) {
            throw std::runtime_error(
                "Batch SSA: initial population for species " + std::to_string(i) +
                " must be finite and non-negative");
        }
    }
}

int32_t recordFinalSpeciesPopulation(double value, bool /*allowContinuousEventRange*/) {
    const double rounded = std::round(value);
    return checkedPopulation(rounded);
}

uint64_t resolveBatchBaseSeed(uint64_t baseSeed) {
    if (baseSeed != 0) return baseSeed;
    std::random_device rd;
    uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    return s == 0 ? 1ULL : s;
}

std::vector<double> batchOutputTimesDouble(const BatchSsaOptions& options) {
    const std::size_t numPoints = static_cast<std::size_t>(options.nSteps) + 1;
    std::vector<double> times(numPoints);
    const double step = (options.nSteps > 0)
        ? (options.tEnd - options.tStart) / static_cast<double>(options.nSteps)
        : 0.0;
    for (std::size_t i = 0; i < numPoints; ++i) {
        times[i] = (i == numPoints - 1 && options.nSteps > 0)
            ? options.tEnd
            : (options.tStart + static_cast<double>(i) * step);
    }
    return times;
}

} // namespace

namespace detail {

std::vector<float> batchOutputTimes(const BatchSsaOptions& options) {
    const std::size_t numPoints = static_cast<std::size_t>(options.nSteps) + 1;
    std::vector<float> times(numPoints);
    const double step = (options.nSteps > 0)
        ? (options.tEnd - options.tStart) / options.nSteps
        : 0.0;
    for (std::size_t i = 0; i < numPoints; ++i) {
        times[i] = static_cast<float>(
            (i == numPoints - 1 && options.nSteps > 0)
                ? options.tEnd
                : (options.tStart + static_cast<double>(i) * step));
    }
    return times;
}

// Populate the double-precision mean/std fields in BatchSsaMetrics from the
// float observableMeans/StdDevs already computed, so OdeIntegrator can consume
// them directly without a redundant conversion loop at the call site. Shared by
// every backend, hence declared here rather than kept in a translation unit.
void fillDoubleFields(BatchSsaMetrics& m) {
    const std::size_t T = m.timePoints.size();
    const std::size_t G = m.observableMeans.empty() ? 0 : m.observableMeans[0].size();

    if (m.timePointsDouble.size() != T) {
        m.timePointsDouble.resize(T);
        for (std::size_t t = 0; t < T; ++t)
            m.timePointsDouble[t] = static_cast<double>(m.timePoints[t]);
    }

    const bool hasExactMeans =
        m.meanObservables.size() == T &&
        (T == 0 || m.meanObservables[0].size() == G);
    if (!hasExactMeans) {
        m.meanObservables.assign(T, std::vector<double>(G));
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t g = 0; g < G; ++g)
                m.meanObservables[t][g] = static_cast<double>(m.observableMeans[t][g]);
    }
    const bool hasExactStds =
        m.stdObservables.size() == T &&
        (T == 0 || m.stdObservables[0].size() == G);
    if (!hasExactStds) {
        m.stdObservables.assign(T, std::vector<double>(G));
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t g = 0; g < G; ++g)
                m.stdObservables[t][g] = static_cast<double>(m.observableStdDevs[t][g]);
    }

    // meanSpecies/stdSpecies: backends that record a full species time grid
    // (including the GPU batch kernels) already populated these fields; never
    // replace that grid with a single final-state row. Only derive a one-point
    // grid for backends that expose finalSpecies alone.
    if (m.meanSpecies.empty() && !m.finalSpecies.empty() && m.batchSize > 0) {
        const std::size_t S = m.finalSpecies.size() / m.batchSize;
        const bool useDoubleFinal = m.finalSpeciesDouble.size() == m.finalSpecies.size();
        // We only have final-state species — build a single time-point vector.
        m.meanSpecies.assign(1, std::vector<double>(S, 0.0));
        m.stdSpecies.assign(1, std::vector<double>(S, 0.0));
        std::vector<RunningMoments> moments(S);
        for (std::size_t b = 0; b < m.batchSize; ++b)
            for (std::size_t s = 0; s < S; ++s) {
                const double val = useDoubleFinal
                    ? m.finalSpeciesDouble[b * S + s]
                    : static_cast<double>(m.finalSpecies[b * S + s]);
                moments[s].add(val);
            }
        for (std::size_t s = 0; s < S; ++s) {
            m.meanSpecies[0][s] = moments[s].average();
            m.stdSpecies[0][s] = moments[s].standardDeviation();
        }
    }
}

} // namespace detail



// ============================================================================
// Network Flattening & Validation (Fail-closed on unsupported rate laws)
// ============================================================================

namespace {

constexpr uint32_t kMaxBatchVmStack = 32u;

float checkedFloat32Constant(double value, const std::string& context) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Batch SSA: non-finite constant in " + context + "; failing closed.");
    }
    if (std::abs(value) > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::runtime_error("Batch SSA: constant out of float32 range in " + context + "; failing closed.");
    }
    const float f = static_cast<float>(value);
    if (value != 0.0 && f == 0.0f) {
        throw std::runtime_error("Batch SSA: constant underflows float32 in " + context + "; failing closed.");
    }
    return f;
}

bool parseSubstrateLocal(const std::string& name, uint32_t& speciesIdx, float& offset) {
    constexpr const char* kPrefix = "__substrate_";
    constexpr std::size_t kPrefixLen = 12;
    if (name.compare(0, kPrefixLen, kPrefix) != 0) return false;
    const std::string rest = name.substr(kPrefixLen);
    if (rest.empty()) return false;
    const std::size_t offPos = rest.find("_off");
    const std::string idxStr = (offPos == std::string::npos) ? rest : rest.substr(0, offPos);
    if (idxStr.empty()) return false;
    for (char c : idxStr) {
        if (c < '0' || c > '9') return false;
    }
    try {
        const unsigned long parsedIdx = std::stoul(idxStr);
        if (parsedIdx > std::numeric_limits<uint32_t>::max()) return false;
        speciesIdx = static_cast<uint32_t>(parsedIdx);
    } catch (...) {
        return false;
    }
    if (offPos == std::string::npos) {
        offset = 0.0f;
        return true;
    }
    const std::string offStr = rest.substr(offPos + 4);
    if (offStr.empty()) return false;
    for (char c : offStr) {
        if (c < '0' || c > '9') return false;
    }
    try {
        const unsigned long parsedOff = std::stoul(offStr);
        offset = static_cast<float>(parsedOff);
    } catch (...) {
        return false;
    }
    return true;
}

struct BatchVmCompiler {
    const compile::CompiledModel& compiledModel;
    const std::unordered_map<std::string, uint32_t>& obsNameToIndex;
    const std::vector<std::size_t>& reactantIndices;
    uint32_t numSpecies = 0;
    std::size_t reactionIndex = 0;
    std::vector<BatchVmInstr>& out;
    uint32_t baseOffset = 0;
    int32_t curStack = 0;
    int32_t maxStack = 0;
    std::unordered_set<std::size_t> activeFunctions;

    void pushInstr(BatchVmInstr ins, int32_t stackDelta) {
        curStack += stackDelta;
        if (curStack < 0 || curStack > static_cast<int32_t>(kMaxBatchVmStack)) {
            throw std::runtime_error(
                "Batch SSA: functional rate VM stack overflow in reaction " +
                std::to_string(reactionIndex) + "; failing closed.");
        }
        if (curStack > maxStack) maxStack = curStack;
        out.push_back(ins);
    }

    uint32_t emitOp(uint8_t op, int32_t stackDelta, uint32_t index = 0, float value = 0.0f) {
        const uint32_t pc = static_cast<uint32_t>(out.size()) - baseOffset;
        BatchVmInstr ins{};
        ins.op = op;
        ins.index = index;
        ins.value = value;
        pushInstr(ins, stackDelta);
        return pc;
    }

    void emitConst(double value) {
        const float f = checkedFloat32Constant(
            value, "functional rate of reaction " + std::to_string(reactionIndex));
        if (std::trunc(value) == value && std::abs(value) > 16777216.0 &&
            static_cast<double>(f) != value) {
            throw std::runtime_error(
                "Batch SSA: integer constant in functional rate of reaction " +
                std::to_string(reactionIndex) +
                " exceeds float32 exact integer range (2^24); failing closed to CPU.");
        }
        emitOp(kBatchVmConst, +1, 0u, f);
    }

    void compileExpr(const compile::ResolvedExpression& expr) {
        using K = compile::ResolvedExpressionKind;
        switch (expr.kind) {
        case K::Number:
            emitConst(expr.numberValue);
            return;

        case K::ParameterRef: {
            const compile::CompiledParameter* param = nullptr;
            if (expr.symbol && expr.symbol->kind == compile::SymbolKind::Parameter &&
                expr.symbol->index < compiledModel.parameters().size()) {
                param = &compiledModel.parameters()[expr.symbol->index];
            } else {
                for (const auto& candidate : compiledModel.parameters()) {
                    if (candidate.name == expr.operation || candidate.name == expr.source) {
                        param = &candidate;
                        break;
                    }
                }
            }
            if (!param || param->timeDependent || !param->constantValue.has_value()) {
                throw std::runtime_error(
                    "Batch SSA: unsupported or time-dependent parameter '" + expr.operation +
                    "' in functional rate of reaction " + std::to_string(reactionIndex) +
                    "; failing closed.");
            }
            emitConst(*param->constantValue);
            return;
        }

        case K::ObservableRef: {
            if (!expr.arguments.empty()) {
                throw std::runtime_error(
                    "Batch SSA: local observable reference '" + expr.operation +
                    "' is unsupported in reaction " + std::to_string(reactionIndex) +
                    "; failing closed.");
            }
            auto it = obsNameToIndex.find(expr.operation);
            if (it == obsNameToIndex.end() && expr.symbol &&
                expr.symbol->kind == compile::SymbolKind::Observable &&
                expr.symbol->index < compiledModel.observables().size()) {
                it = obsNameToIndex.find(compiledModel.observables()[expr.symbol->index].name);
            }
            if (it == obsNameToIndex.end()) {
                throw std::runtime_error(
                    "Batch SSA: unresolved observable '" + expr.operation +
                    "' in functional rate of reaction " + std::to_string(reactionIndex) +
                    "; failing closed.");
            }
            emitOp(kBatchVmObservable, +1, it->second, 0.0f);
            return;
        }

        case K::LocalRef: {
            uint32_t sIdx = 0;
            float offset = 0.0f;
            if (parseSubstrateLocal(expr.localName, sIdx, offset) && sIdx < numSpecies) {
                emitOp(kBatchVmSpeciesCount, +1, sIdx, offset);
                return;
            }
            if (expr.localName.rfind("__hill_active_", 0) == 0) {
                try {
                    const unsigned long parsedIdx = std::stoul(expr.localName.substr(14));
                    if (parsedIdx < numSpecies) {
                        emitOp(kBatchVmSpeciesCount, +1, static_cast<uint32_t>(parsedIdx), 0.0f);
                        emitConst(0.0);
                        emitOp(kBatchVmGreater, -1);
                        return;
                    }
                } catch (...) {}
            }
            throw std::runtime_error(
                "Batch SSA: unsupported local reference '" + expr.localName +
                "' in functional rate of reaction " + std::to_string(reactionIndex) +
                "; failing closed.");
        }

        case K::ReactantCountRef: {
            if (expr.reactantIndex >= reactantIndices.size()) {
                throw std::runtime_error(
                    "Batch SSA: reactant count reference out of range in reaction " +
                    std::to_string(reactionIndex) + "; failing closed.");
            }
            const std::size_t sIdx = reactantIndices[expr.reactantIndex];
            if (sIdx >= numSpecies) {
                throw std::runtime_error("Batch SSA: reactant species index out of range");
            }
            // Match OdeIntegrator::resolveReactantCount: reactant_N evaluates to
            // the raw population of reactant N (discrete combinatorics offsets
            // for __substrate_N_offK are handled by LocalRef above).
            emitOp(kBatchVmSpeciesCount, +1, static_cast<uint32_t>(sIdx), 0.0f);
            return;
        }

        case K::Unary: {
            if (expr.arguments.size() != 1 || !expr.unaryOp.has_value()) {
                throw std::runtime_error("Batch SSA: malformed unary expression; failing closed.");
            }
            compileExpr(expr.arguments[0]);
            switch (*expr.unaryOp) {
            case compile::UnaryOp::Plus:
                return;
            case compile::UnaryOp::Negate:
                emitOp(kBatchVmNeg, 0);
                return;
            case compile::UnaryOp::LogicalNot:
                emitConst(0.0);
                emitOp(kBatchVmEqual, -1);
                return;
            case compile::UnaryOp::Unknown:
                break;
            }
            throw std::runtime_error("Batch SSA: unsupported unary operator; failing closed.");
        }

        case K::Binary: {
            if (expr.arguments.size() != 2 || !expr.binaryOp.has_value()) {
                throw std::runtime_error("Batch SSA: malformed binary expression; failing closed.");
            }
            if (*expr.binaryOp == compile::BinaryOp::LogicalAnd) {
                compileExpr(expr.arguments[0]);
                const uint32_t jzPc = emitOp(kBatchVmJumpIfZero, -1, 0u);
                const int32_t stackBefore = curStack;
                compileExpr(expr.arguments[1]);
                emitConst(0.0);
                emitOp(kBatchVmNotEqual, -1);
                const uint32_t jmpPc = emitOp(kBatchVmJump, 0, 0u);
                out[baseOffset + jzPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                curStack = stackBefore;
                emitConst(0.0);
                out[baseOffset + jmpPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                return;
            }
            if (*expr.binaryOp == compile::BinaryOp::LogicalOr) {
                compileExpr(expr.arguments[0]);
                const uint32_t jzPc = emitOp(kBatchVmJumpIfZero, -1, 0u);
                const int32_t stackBefore = curStack;
                emitConst(1.0);
                const uint32_t jmpPc = emitOp(kBatchVmJump, 0, 0u);
                out[baseOffset + jzPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                curStack = stackBefore;
                compileExpr(expr.arguments[1]);
                emitConst(0.0);
                emitOp(kBatchVmNotEqual, -1);
                out[baseOffset + jmpPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                return;
            }
            compileExpr(expr.arguments[0]);
            compileExpr(expr.arguments[1]);
            switch (*expr.binaryOp) {
            case compile::BinaryOp::Add:          emitOp(kBatchVmAdd, -1); return;
            case compile::BinaryOp::Subtract:     emitOp(kBatchVmSub, -1); return;
            case compile::BinaryOp::Multiply:     emitOp(kBatchVmMul, -1); return;
            case compile::BinaryOp::Divide:       emitOp(kBatchVmDiv, -1); return;
            case compile::BinaryOp::Power:        emitOp(kBatchVmPow, -1); return;
            case compile::BinaryOp::Less:         emitOp(kBatchVmLess, -1); return;
            case compile::BinaryOp::LessEqual:    emitOp(kBatchVmLessEq, -1); return;
            case compile::BinaryOp::Greater:      emitOp(kBatchVmGreater, -1); return;
            case compile::BinaryOp::GreaterEqual: emitOp(kBatchVmGreaterEq, -1); return;
            case compile::BinaryOp::Equal:        emitOp(kBatchVmEqual, -1); return;
            case compile::BinaryOp::NotEqual:     emitOp(kBatchVmNotEqual, -1); return;
            case compile::BinaryOp::LogicalAnd:
            case compile::BinaryOp::LogicalOr:
            case compile::BinaryOp::Modulo:
            case compile::BinaryOp::LogicalXor:
            case compile::BinaryOp::Unknown:
                break;
            }
            throw std::runtime_error("Batch SSA: unsupported binary operator; failing closed.");
        }

        case K::BuiltinCall: {
            if (!expr.builtin.has_value()) {
                throw std::runtime_error("Batch SSA: unknown builtin call; failing closed.");
            }
            using B = compile::BuiltinFunction;
            switch (*expr.builtin) {
            case B::Pi:
                emitConst(3.14159265358979323846);
                return;
            case B::E:
                emitConst(2.71828182845904523536);
                return;
            case B::Exp:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: exp() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmExp, 0);
                return;
            case B::Ln:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: ln() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmLog, 0);
                return;
            case B::Log10:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: log10() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmLog, 0);
                emitConst(std::log(10.0));
                emitOp(kBatchVmDiv, -1);
                return;
            case B::Log2:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: log2() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmLog, 0);
                emitConst(std::log(2.0));
                emitOp(kBatchVmDiv, -1);
                return;
            case B::Sqrt:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: sqrt() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmSqrt, 0);
                return;
            case B::Sin:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: sin() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmSin, 0);
                return;
            case B::Cos:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: cos() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmCos, 0);
                return;
            case B::Tan:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: tan() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmTan, 0);
                return;
            case B::Abs:
                if (expr.arguments.size() != 1) throw std::runtime_error("Batch SSA: abs() expects 1 argument");
                compileExpr(expr.arguments[0]);
                emitOp(kBatchVmAbs, 0);
                return;
            case B::Min:
                if (expr.arguments.empty()) throw std::runtime_error("Batch SSA: min() expects >=1 argument");
                compileExpr(expr.arguments[0]);
                for (std::size_t i = 1; i < expr.arguments.size(); ++i) {
                    compileExpr(expr.arguments[i]);
                    emitOp(kBatchVmMin, -1);
                }
                return;
            case B::Max:
                if (expr.arguments.empty()) throw std::runtime_error("Batch SSA: max() expects >=1 argument");
                compileExpr(expr.arguments[0]);
                for (std::size_t i = 1; i < expr.arguments.size(); ++i) {
                    compileExpr(expr.arguments[i]);
                    emitOp(kBatchVmMax, -1);
                }
                return;
            case B::Sum:
                if (expr.arguments.empty()) throw std::runtime_error("Batch SSA: sum() expects >=1 argument");
                compileExpr(expr.arguments[0]);
                for (std::size_t i = 1; i < expr.arguments.size(); ++i) {
                    compileExpr(expr.arguments[i]);
                    emitOp(kBatchVmAdd, -1);
                }
                return;
            case B::Avg:
                if (expr.arguments.empty()) throw std::runtime_error("Batch SSA: avg() expects >=1 argument");
                compileExpr(expr.arguments[0]);
                for (std::size_t i = 1; i < expr.arguments.size(); ++i) {
                    compileExpr(expr.arguments[i]);
                    emitOp(kBatchVmAdd, -1);
                }
                emitConst(static_cast<double>(expr.arguments.size()));
                emitOp(kBatchVmDiv, -1);
                return;
            case B::If: {
                if (expr.arguments.size() != 3) throw std::runtime_error("Batch SSA: if() expects 3 arguments");
                compileExpr(expr.arguments[0]);
                const uint32_t jzPc = emitOp(kBatchVmJumpIfZero, -1, 0u);
                const int32_t stackBeforeBranch = curStack;
                compileExpr(expr.arguments[1]);
                const uint32_t jmpPc = emitOp(kBatchVmJump, 0, 0u);
                const uint32_t elsePc = static_cast<uint32_t>(out.size()) - baseOffset;
                out[baseOffset + jzPc].index = elsePc;
                curStack = stackBeforeBranch;
                compileExpr(expr.arguments[2]);
                const uint32_t endPc = static_cast<uint32_t>(out.size()) - baseOffset;
                out[baseOffset + jmpPc].index = endPc;
                return;
            }
            case B::Saturation: {
                // Sat(k0, K, S): (K + S != 0) ? (k0 * S / (K + S)) : 0
                if (expr.arguments.size() >= 3) {
                    compileExpr(expr.arguments[1]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmAdd, -1);
                    emitConst(0.0);
                    emitOp(kBatchVmNotEqual, -1);
                    const uint32_t jzPc = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    const int32_t stackBefore = curStack;
                    compileExpr(expr.arguments[0]);
                    compileExpr(expr.arguments[2]);
                    compileExpr(expr.arguments[1]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmAdd, -1);
                    emitOp(kBatchVmDiv, -1);
                    emitOp(kBatchVmMul, -1);
                    const uint32_t jmpPc = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    emitConst(0.0);
                    out[baseOffset + jmpPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    return;
                }
                throw std::runtime_error("Batch SSA: Sat() requires 3 arguments; failing closed.");
            }
            case B::Hill: {
                // Hill(Vmax, Kh, n, S) -> Vmax * S^n / (Kh^n + S^n).
                // For positive S and Kh, compute the bounded Hill fraction in
                // log-space via sigmoid(n * (log(S) - log(Kh))) so S^n and Kh^n
                // never underflow or overflow in float32/float64.
                if (expr.arguments.size() >= 4) {
                    const int32_t stackBefore = curStack;
                    compileExpr(expr.arguments[3]);
                    emitConst(0.0);
                    emitOp(kBatchVmLessEq, -1);
                    const uint32_t jzSPos = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    emitConst(0.0);
                    const uint32_t jmpSNonPos = emitOp(kBatchVmJump, 0, 0u);

                    out[baseOffset + jzSPos].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    compileExpr(expr.arguments[1]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzKhNotPos = emitOp(kBatchVmJumpIfZero, -1, 0u);

                    // Kh > 0: if n == 0 -> 0.5 * Vmax
                    compileExpr(expr.arguments[2]);
                    emitConst(0.0);
                    emitOp(kBatchVmEqual, -1);
                    const uint32_t jzNNotZero = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[0]);
                    emitConst(0.5);
                    emitOp(kBatchVmMul, -1);
                    const uint32_t jmpNZeroDone = emitOp(kBatchVmJump, 0, 0u);

                    // Kh > 0, n != 0: u = n * (log(S) - log(Kh))
                    out[baseOffset + jzNNotZero].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    auto emitLogRatio = [&]() {
                        compileExpr(expr.arguments[2]);
                        compileExpr(expr.arguments[3]);
                        emitOp(kBatchVmLog, 0);
                        compileExpr(expr.arguments[1]);
                        emitOp(kBatchVmLog, 0);
                        emitOp(kBatchVmSub, -1);
                        emitOp(kBatchVmMul, -1);
                    };
                    emitLogRatio();
                    emitConst(0.0);
                    emitOp(kBatchVmGreaterEq, -1);
                    const uint32_t jzUNeg = emitOp(kBatchVmJumpIfZero, -1, 0u);

                    // u >= 0: Vmax / (1 + exp(-u))
                    compileExpr(expr.arguments[0]);
                    emitConst(1.0);
                    emitLogRatio();
                    emitOp(kBatchVmNeg, 0);
                    emitOp(kBatchVmExp, 0);
                    emitOp(kBatchVmAdd, -1);
                    emitOp(kBatchVmDiv, -1);
                    const uint32_t jmpUPosDone = emitOp(kBatchVmJump, 0, 0u);

                    // u < 0: Vmax * exp(u) / (1 + exp(u))
                    out[baseOffset + jzUNeg].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    compileExpr(expr.arguments[0]);
                    emitLogRatio();
                    emitOp(kBatchVmExp, 0);
                    emitOp(kBatchVmMul, -1);
                    emitConst(1.0);
                    emitLogRatio();
                    emitOp(kBatchVmExp, 0);
                    emitOp(kBatchVmAdd, -1);
                    emitOp(kBatchVmDiv, -1);
                    const uint32_t jmpKhPosDone = emitOp(kBatchVmJump, 0, 0u);

                    // Kh <= 0: handle Kh == 0 explicitly
                    out[baseOffset + jzKhNotPos].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    compileExpr(expr.arguments[1]);
                    emitConst(0.0);
                    emitOp(kBatchVmEqual, -1);
                    const uint32_t jzKhNeg = emitOp(kBatchVmJumpIfZero, -1, 0u);

                    compileExpr(expr.arguments[2]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzKh0NNotPos = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[0]);
                    const uint32_t jmpKh0NPosDone = emitOp(kBatchVmJump, 0, 0u);

                    out[baseOffset + jzKh0NNotPos].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    compileExpr(expr.arguments[2]);
                    emitConst(0.0);
                    emitOp(kBatchVmEqual, -1);
                    const uint32_t jzKh0NNeg = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[0]);
                    emitConst(0.5);
                    emitOp(kBatchVmMul, -1);
                    const uint32_t jmpKh0NZeroDone = emitOp(kBatchVmJump, 0, 0u);

                    out[baseOffset + jzKh0NNeg].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    emitConst(0.0);
                    const uint32_t jmpKh0Done = emitOp(kBatchVmJump, 0, 0u);

                    // Kh < 0 fallback: direct powers
                    out[baseOffset + jzKhNeg].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    compileExpr(expr.arguments[1]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmPow, -1);
                    compileExpr(expr.arguments[3]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmPow, -1);
                    emitOp(kBatchVmAdd, -1);
                    emitConst(0.0);
                    emitOp(kBatchVmNotEqual, -1);
                    const uint32_t jzPc = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[0]);
                    compileExpr(expr.arguments[3]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmPow, -1);
                    emitOp(kBatchVmMul, -1);
                    compileExpr(expr.arguments[1]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmPow, -1);
                    compileExpr(expr.arguments[3]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmPow, -1);
                    emitOp(kBatchVmAdd, -1);
                    emitOp(kBatchVmDiv, -1);
                    const uint32_t jmpPc = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzPc].index =
                        static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    emitConst(0.0);

                    const uint32_t endPc = static_cast<uint32_t>(out.size()) - baseOffset;
                    out[baseOffset + jmpSNonPos].index = endPc;
                    out[baseOffset + jmpNZeroDone].index = endPc;
                    out[baseOffset + jmpUPosDone].index = endPc;
                    out[baseOffset + jmpKhPosDone].index = endPc;
                    out[baseOffset + jmpKh0NPosDone].index = endPc;
                    out[baseOffset + jmpKh0NZeroDone].index = endPc;
                    out[baseOffset + jmpKh0Done].index = endPc;
                    out[baseOffset + jmpPc].index = endPc;
                    curStack = stackBefore + 1;
                    return;
                }
                throw std::runtime_error("Batch SSA: Hill() requires 4 arguments; failing closed.");
            }
            case B::MichaelisMenten: {
                // Emit 0.0 if every expression in `args` is non-NaN; otherwise
                // propagate the NaN so GPU eval_vm fails closed instead of
                // silently swallowing NaN into 0.0.
                auto emitZeroOrPropagateNaN =
                    [&](std::initializer_list<const compile::ResolvedExpression*> args) {
                        const int32_t baseStack = curStack;
                        std::vector<uint32_t> doneJumps;
                        for (const auto* arg : args) {
                            compileExpr(*arg);
                            compileExpr(*arg);
                            emitOp(kBatchVmNotEqual, -1); // 1.0 iff isnan(*arg)
                            const uint32_t jzNotNaN = emitOp(kBatchVmJumpIfZero, -1, 0u);
                            compileExpr(*arg);
                            doneJumps.push_back(emitOp(kBatchVmJump, 0, 0u));
                            out[baseOffset + jzNotNaN].index =
                                static_cast<uint32_t>(out.size()) - baseOffset;
                            curStack = baseStack;
                        }
                        emitConst(0.0);
                        const uint32_t endPc = static_cast<uint32_t>(out.size()) - baseOffset;
                        for (const uint32_t jmp : doneJumps) {
                            out[baseOffset + jmp].index = endPc;
                        }
                        curStack = baseStack + 1;
                    };
                if (expr.arguments.size() == 3) {
                    // MM(Vmax, Km, S): if Km == 0 -> (S > 0 ? Vmax : 0), else Sat(Vmax, Km, S)
                    compileExpr(expr.arguments[1]);
                    emitConst(0.0);
                    emitOp(kBatchVmEqual, -1);
                    const uint32_t jzKmNotZero = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    const int32_t stackKm = curStack;
                    compileExpr(expr.arguments[2]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzSNonPos = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[0]);
                    const uint32_t jmpKmZeroDone = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzSNonPos].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackKm;
                    emitZeroOrPropagateNaN({&expr.arguments[0], &expr.arguments[2]});
                    const uint32_t jmpKmBranchDone = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzKmNotZero].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackKm;
                    compileExpr(expr.arguments[1]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmAdd, -1);
                    emitConst(0.0);
                    emitOp(kBatchVmNotEqual, -1);
                    const uint32_t jzPc = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    const int32_t stackBefore = curStack;
                    compileExpr(expr.arguments[0]);
                    compileExpr(expr.arguments[2]);
                    compileExpr(expr.arguments[1]);
                    compileExpr(expr.arguments[2]);
                    emitOp(kBatchVmAdd, -1);
                    emitOp(kBatchVmDiv, -1);
                    emitOp(kBatchVmMul, -1);
                    const uint32_t jmpPc = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzPc].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackBefore;
                    emitZeroOrPropagateNaN({&expr.arguments[0]});
                    const uint32_t endPc = static_cast<uint32_t>(out.size()) - baseOffset;
                    out[baseOffset + jmpPc].index = endPc;
                    out[baseOffset + jmpKmZeroDone].index = endPc;
                    out[baseOffset + jmpKmBranchDone].index = endPc;
                    return;
                }
                if (expr.arguments.size() == 4) {
                    // Self-consistent MM(kcat, Km, St, Et):
                    // if Km == 0 -> (St > 0 && Et > 0) ? kcat * min(St, Et) : 0
                    // else:
                    //   b = St - Km - Et
                    //   q = sqrt(b*b + 4*St*Km)
                    //   S = (b >= 0) ? 0.5*(b + q) : 2*St*Km / (q - b)
                    //   rate = (Km + S != 0) ? kcat * Et * S / (Km + S) : 0
                    compileExpr(expr.arguments[1]);
                    emitConst(0.0);
                    emitOp(kBatchVmEqual, -1);
                    const uint32_t jzKmNotZero = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    const int32_t stackKm = curStack;
                    compileExpr(expr.arguments[2]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzStNonPos = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[3]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzEtNonPos = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[0]);
                    compileExpr(expr.arguments[2]);
                    compileExpr(expr.arguments[3]);
                    emitOp(kBatchVmMin, -1);
                    emitOp(kBatchVmMul, -1);
                    const uint32_t jmpKmZeroDone = emitOp(kBatchVmJump, 0, 0u);
                    const uint32_t kmZeroElsePc = static_cast<uint32_t>(out.size()) - baseOffset;
                    out[baseOffset + jzStNonPos].index = kmZeroElsePc;
                    out[baseOffset + jzEtNonPos].index = kmZeroElsePc;
                    curStack = stackKm;
                    emitZeroOrPropagateNaN(
                        {&expr.arguments[0], &expr.arguments[2], &expr.arguments[3]});
                    const uint32_t jmpKmBranchDone = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzKmNotZero].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackKm;
                    // If Km > 0, normalize by M = max(Km, St, Et) so bHat^2 + 4*sHat*kHat
                    // never overflows float32 when Km, St, or Et are large.
                    compileExpr(expr.arguments[1]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzKmNotPos = emitOp(kBatchVmJumpIfZero, -1, 0u);

                    // Km > 0: if St <= 0 || Et <= 0 -> 0
                    compileExpr(expr.arguments[2]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzPosStNonPos = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    compileExpr(expr.arguments[3]);
                    emitConst(0.0);
                    emitOp(kBatchVmGreater, -1);
                    const uint32_t jzPosEtNonPos = emitOp(kBatchVmJumpIfZero, -1, 0u);

                    auto emitM = [&]() {
                        compileExpr(expr.arguments[1]);
                        compileExpr(expr.arguments[2]);
                        compileExpr(expr.arguments[3]);
                        emitOp(kBatchVmMax, -1);
                        emitOp(kBatchVmMax, -1);
                    };
                    auto emitSHat = [&]() {
                        compileExpr(expr.arguments[2]);
                        emitM();
                        emitOp(kBatchVmDiv, -1);
                    };
                    auto emitEHat = [&]() {
                        compileExpr(expr.arguments[3]);
                        emitM();
                        emitOp(kBatchVmDiv, -1);
                    };
                    auto emitKHat = [&]() {
                        compileExpr(expr.arguments[1]);
                        emitM();
                        emitOp(kBatchVmDiv, -1);
                    };
                    auto emitBHat = [&]() {
                        emitSHat();
                        emitKHat();
                        emitOp(kBatchVmSub, -1);
                        emitEHat();
                        emitOp(kBatchVmSub, -1);
                    };
                    auto emitSigma = [&]() {
                        // sigma = sHat + eHat + kHat + sqrt((sHat - kHat - eHat)^2 + 4*sHat*kHat)
                        emitSHat();
                        emitEHat();
                        emitOp(kBatchVmAdd, -1);
                        emitKHat();
                        emitOp(kBatchVmAdd, -1);
                        emitBHat();
                        emitBHat();
                        emitOp(kBatchVmMul, -1);
                        emitConst(4.0);
                        emitSHat();
                        emitOp(kBatchVmMul, -1);
                        emitKHat();
                        emitOp(kBatchVmMul, -1);
                        emitOp(kBatchVmAdd, -1);
                        emitOp(kBatchVmSqrt, 0);
                        emitOp(kBatchVmAdd, -1);
                    };

                    // rate = (2 / sigma) * (kcat * (max(St, Et) / M)) * min(St, Et)
                    emitConst(2.0);
                    emitSigma();
                    emitOp(kBatchVmDiv, -1);
                    compileExpr(expr.arguments[0]);
                    compileExpr(expr.arguments[2]);
                    compileExpr(expr.arguments[3]);
                    emitOp(kBatchVmMax, -1);
                    emitM();
                    emitOp(kBatchVmDiv, -1);
                    emitOp(kBatchVmMul, -1);
                    emitOp(kBatchVmMul, -1);
                    compileExpr(expr.arguments[2]);
                    compileExpr(expr.arguments[3]);
                    emitOp(kBatchVmMin, -1);
                    emitOp(kBatchVmMul, -1);
                    const uint32_t jmpKmPosDone = emitOp(kBatchVmJump, 0, 0u);

                    const uint32_t kmPosZeroPc = static_cast<uint32_t>(out.size()) - baseOffset;
                    out[baseOffset + jzPosStNonPos].index = kmPosZeroPc;
                    out[baseOffset + jzPosEtNonPos].index = kmPosZeroPc;
                    curStack = stackKm;
                    emitZeroOrPropagateNaN(
                        {&expr.arguments[0], &expr.arguments[2], &expr.arguments[3]});
                    const uint32_t jmpKmPosZeroDone = emitOp(kBatchVmJump, 0, 0u);

                    // Km < 0 fallback
                    out[baseOffset + jzKmNotPos].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackKm;
                    auto emitB = [&]() {
                        compileExpr(expr.arguments[2]);
                        compileExpr(expr.arguments[1]);
                        emitOp(kBatchVmSub, -1);
                        compileExpr(expr.arguments[3]);
                        emitOp(kBatchVmSub, -1);
                    };
                    auto emitQ = [&]() {
                        emitB();
                        emitB();
                        emitOp(kBatchVmMul, -1);
                        emitConst(4.0);
                        compileExpr(expr.arguments[2]);
                        emitOp(kBatchVmMul, -1);
                        compileExpr(expr.arguments[1]);
                        emitOp(kBatchVmMul, -1);
                        emitOp(kBatchVmAdd, -1);
                        emitOp(kBatchVmSqrt, 0);
                    };
                    auto emitS = [&]() {
                        emitB();
                        emitConst(0.0);
                        emitOp(kBatchVmGreaterEq, -1);
                        const uint32_t jzB = emitOp(kBatchVmJumpIfZero, -1, 0u);
                        const int32_t stackB = curStack;
                        emitConst(0.5);
                        emitB();
                        emitQ();
                        emitOp(kBatchVmAdd, -1);
                        emitOp(kBatchVmMul, -1);
                        const uint32_t jmpB = emitOp(kBatchVmJump, 0, 0u);
                        out[baseOffset + jzB].index = static_cast<uint32_t>(out.size()) - baseOffset;
                        curStack = stackB;
                        emitConst(2.0);
                        compileExpr(expr.arguments[2]);
                        emitOp(kBatchVmMul, -1);
                        compileExpr(expr.arguments[1]);
                        emitOp(kBatchVmMul, -1);
                        emitQ();
                        emitB();
                        emitOp(kBatchVmSub, -1);
                        emitOp(kBatchVmDiv, -1);
                        out[baseOffset + jmpB].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    };
                    compileExpr(expr.arguments[1]);
                    emitS();
                    emitOp(kBatchVmAdd, -1);
                    emitConst(0.0);
                    emitOp(kBatchVmNotEqual, -1);
                    const uint32_t jzDen = emitOp(kBatchVmJumpIfZero, -1, 0u);
                    const int32_t stackDen = curStack;
                    compileExpr(expr.arguments[0]);
                    compileExpr(expr.arguments[3]);
                    emitOp(kBatchVmMul, -1);
                    emitS();
                    emitOp(kBatchVmMul, -1);
                    compileExpr(expr.arguments[1]);
                    emitS();
                    emitOp(kBatchVmAdd, -1);
                    emitOp(kBatchVmDiv, -1);
                    const uint32_t jmpDen = emitOp(kBatchVmJump, 0, 0u);
                    out[baseOffset + jzDen].index = static_cast<uint32_t>(out.size()) - baseOffset;
                    curStack = stackDen;
                    emitZeroOrPropagateNaN(
                        {&expr.arguments[0], &expr.arguments[1], &expr.arguments[2], &expr.arguments[3]});
                    const uint32_t endMmPc = static_cast<uint32_t>(out.size()) - baseOffset;
                    out[baseOffset + jmpDen].index = endMmPc;
                    out[baseOffset + jmpKmPosDone].index = endMmPc;
                    out[baseOffset + jmpKmPosZeroDone].index = endMmPc;
                    out[baseOffset + jmpKmZeroDone].index = endMmPc;
                    out[baseOffset + jmpKmBranchDone].index = endMmPc;
                    return;
                }
                throw std::runtime_error("Batch SSA: MM() requires 3 or 4 arguments; failing closed.");
            }
            case B::FunctionProduct:
                if (expr.arguments.empty()) {
                    emitConst(1.0);
                    return;
                }
                compileExpr(expr.arguments[0]);
                for (std::size_t i = 1; i < expr.arguments.size(); ++i) {
                    compileExpr(expr.arguments[i]);
                    emitOp(kBatchVmMul, -1);
                }
                return;
            default:
                throw std::runtime_error(
                    "Batch SSA: unsupported builtin '" + expr.operation +
                    "' in functional rate of reaction " + std::to_string(reactionIndex) +
                    "; failing closed.");
            }
        }

        case K::FunctionRef: {
            const compile::CompiledFunction* fn = nullptr;
            std::size_t fnIdx = std::numeric_limits<std::size_t>::max();
            if (expr.symbol && expr.symbol->kind == compile::SymbolKind::Function &&
                expr.symbol->index < compiledModel.functions().size()) {
                fnIdx = expr.symbol->index;
                fn = &compiledModel.functions()[fnIdx];
            } else {
                for (std::size_t i = 0; i < compiledModel.functions().size(); ++i) {
                    if (compiledModel.functions()[i].name == expr.operation) {
                        fnIdx = i;
                        fn = &compiledModel.functions()[i];
                        break;
                    }
                }
            }
            if (!fn || !expr.arguments.empty() || !fn->arguments.empty()) {
                throw std::runtime_error(
                    "Batch SSA: unsupported function call '" + expr.source +
                    "' in reaction " + std::to_string(reactionIndex) + "; failing closed.");
            }
            if (!activeFunctions.insert(fnIdx).second) {
                throw std::runtime_error(
                    "Batch SSA: recursive function '" + fn->name +
                    "' in reaction " + std::to_string(reactionIndex) + "; failing closed.");
            }
            const auto body = compiledModel.expandFunctions(fn->expression);
            compileExpr(body);
            activeFunctions.erase(fnIdx);
            return;
        }

        case K::TimeRef:
        case K::TableFunction:
        case K::Unresolved:
            throw std::runtime_error(
                "Batch SSA: unsupported rate expression node ('" + expr.source +
                "') in reaction " + std::to_string(reactionIndex) + "; failing closed.");
        }
    }
};

} // namespace

FlattenedReactionNetwork FlattenedReactionNetwork::fromModelAndNetwork(
    const ast::Model& model,
    const GeneratedNetwork& network,
    bool requireNormalFloat32Rates
) {
    compile::requireNoNativeEvents(model, "batch SSA/JAX flattening");
    requireNoDelayedSemantics(model, network, "batch SSA/JAX flattening");
    FlattenedReactionNetwork flat;
    OdeIntegrator integrator(model, network);

    const auto& compiledRxns = integrator.getCompiledReactions();
    const auto& compiledGroups = integrator.getCompiledGroups();
    if (std::any_of(compiledRxns.begin(), compiledRxns.end(),
                    [](const auto& rxn) { return rxn.isRateRuleChannel; })) {
        throw std::runtime_error(
            "Batch SSA/JAX flattening does not support continuous SBML rateRule channels");
    }

    flat.numSpecies = static_cast<uint32_t>(network.species.size());
    flat.numReactions = static_cast<uint32_t>(compiledRxns.size());
    flat.numObservables = static_cast<uint32_t>(compiledGroups.size());

    // Initial species populations (exact integers).
    // Fail closed to CPU if any non-participating/constant spectator species
    // carries a fractional amount that int32 rounding would silently distort
    // (matching OdeIntegrator::integrateSSA's selective rounding contract).
    validateInitialSpeciesPopulations(network);
    std::vector<bool> participatesInSsa(flat.numSpecies, false);
    for (const auto& rxn : compiledRxns) {
        for (const auto idx : rxn.reactantIndices) {
            if (idx < flat.numSpecies) participatesInSsa[idx] = true;
        }
        for (const auto idx : rxn.productIndices) {
            if (idx < flat.numSpecies) participatesInSsa[idx] = true;
        }
    }
    flat.initialSpecies.resize(flat.numSpecies);
    for (std::size_t i = 0; i < flat.numSpecies; ++i) {
        double amt = network.species.get(i).getAmount();
        if (!participatesInSsa[i] && amt != std::round(amt)) {
            throw std::runtime_error(
                "Batch SSA/JAX flattening does not support fractional non-participating "
                "species (species " + std::to_string(i + 1) + " has amount " +
                std::to_string(amt) + "); falling back to CPU");
        }
        flat.initialSpecies[i] = checkedPopulation(std::round(amt));
    }

    // A constant species carries the model's "this amount does not change"
    // marker (BNGL's ``$`` seed species; SBML's ``boundaryCondition``).  The
    // deterministic reading honours it, the partitioned simulators honour it
    // and the direct method honours it, so the flattened state-change lists
    // have to omit it as well: a reaction may name a constant species, but it
    // may not change it.  The reactant list is untouched for mass-action
    // reactions so a constant species still contributes its amount to the
    // propensity; for absolute-flux reactions, constant reactants are never
    // consumed so they do not gate stoichiometric availability.
    std::vector<bool> constantSpecies(flat.numSpecies, false);
    for (std::size_t i = 0; i < flat.numSpecies; ++i) {
        constantSpecies[i] = network.species.get(i).isConstant();
    }

    // Observables (built first so functional-rate bytecode can bind observable indices)
    flat.obsOffsets.reserve(flat.numObservables + 1);
    flat.obsOffsets.push_back(0);
    std::unordered_map<std::string, uint32_t> obsNameToIndex;
    obsNameToIndex.reserve(flat.numObservables);
    for (std::size_t g = 0; g < compiledGroups.size(); ++g) {
        const auto& group = compiledGroups[g];
        flat.observableNames.push_back(group.name);
        obsNameToIndex.emplace(group.name, static_cast<uint32_t>(g));
        for (const auto& entry : group.entries) {
            flat.obsSpecies.push_back(static_cast<uint32_t>(entry.first));
            flat.obsWeights.push_back(static_cast<float>(entry.second));
        }
        flat.obsOffsets.push_back(static_cast<uint32_t>(flat.obsSpecies.size()));
    }

    std::optional<compile::CompiledModel> compiledModelOpt;
    if (integrator.hasFunctionalRates()) {
        compiledModelOpt.emplace(model);
    }

    // Reaction arrays
    flat.rateConstants.resize(flat.numReactions, 0.0f);
    flat.rateConstantsF64.resize(flat.numReactions, 0.0);
    flat.reactionFlags.resize(flat.numReactions, 0u);
    flat.rxnVmOffsets.resize(flat.numReactions, 0u);
    flat.rxnVmLens.resize(flat.numReactions, 0u);
    flat.reactantOffsets.reserve(flat.numReactions + 1);
    flat.reactChangeOffsets.reserve(flat.numReactions + 1);
    flat.prodChangeOffsets.reserve(flat.numReactions + 1);

    flat.reactantOffsets.push_back(0);
    flat.reactChangeOffsets.push_back(0);
    flat.prodChangeOffsets.push_back(0);

    for (std::size_t r = 0; r < flat.numReactions; ++r) {
        const auto& rxn = compiledRxns[r];
        uint8_t flags = 0u;
        if (rxn.isAbsoluteFlux) {
            flags |= kBatchRxnFlagAbsoluteFlux;
        }

        if (rxn.isFunctional) {
            if (rxn.isTimeDependent) {
                throw std::runtime_error(
                    "Batch SSA: unsupported rate law (reaction " + std::to_string(r) +
                    " has time-dependent functional rate); failing closed.");
            }
            if (!rxn.compiledRateLaw.has_value()) {
                throw std::runtime_error(
                    "Batch SSA: unsupported rate law (reaction " + std::to_string(r) +
                    " lacks compiled functional rate expression); failing closed.");
            }
            if (rxn.compiledRateLaw->dependsOnTime() ||
                rxn.compiledRateLaw->dependsOnDelay() ||
                rxn.compiledRateLaw->dependencies().tableFunction) {
                throw std::runtime_error(
                    "Batch SSA: unsupported rate law (reaction " + std::to_string(r) +
                    " depends on time, delay, or table function); failing closed.");
            }
            if (!compiledModelOpt.has_value()) {
                compiledModelOpt.emplace(model);
            }
            const auto expanded =
                compiledModelOpt->expandFunctions(rxn.compiledRateLaw->resolvedExpression());
            const uint32_t vmOffset = static_cast<uint32_t>(flat.vmCode.size());
            BatchVmCompiler compiler{
                *compiledModelOpt, obsNameToIndex, rxn.reactantIndices,
                flat.numSpecies, r, flat.vmCode, vmOffset, 0, 0, {}};
            compiler.compileExpr(expanded);
            if (compiler.curStack != 1) {
                throw std::runtime_error(
                    "Batch SSA: compiled functional rate VM left invalid stack depth in reaction " +
                    std::to_string(r) + "; failing closed.");
            }
            const uint32_t vmLen = static_cast<uint32_t>(flat.vmCode.size()) - vmOffset;
            flat.rxnVmOffsets[r] = vmOffset;
            flat.rxnVmLens[r] = vmLen;
            flat.rateConstants[r] = 0.0f;
            flags |= kBatchRxnFlagFunctional;
            flat.hasFunctional = true;
        } else {
            // Fail-closed rule: invalid rate constants (negative, NaN, inf)
            if (rxn.rateConstant < 0.0 || std::isnan(rxn.rateConstant) || std::isinf(rxn.rateConstant)) {
                throw std::runtime_error(
                    "Batch SSA: unsupported rate law (reaction " + std::to_string(r) +
                    " has non-positive or non-finite rate constant: " + std::to_string(rxn.rateConstant) +
                    "); failing closed.");
            }

            if (requireNormalFloat32Rates) {
                if (rxn.rateConstant > static_cast<double>(std::numeric_limits<float>::max())) {
                    throw std::runtime_error(
                        "Batch SSA: rate constant for reaction " + std::to_string(r)
                        + " is outside normal float32 range");
                }
                if (rxn.rateConstant > 0.0 &&
                    rxn.rateConstant < static_cast<double>(std::numeric_limits<float>::min())) {
                    throw std::runtime_error(
                        "Batch SSA: rate constant for reaction " + std::to_string(r)
                        + " is subnormal or outside normal float32 range "
                        "(GPU/XLA float32 kernels flush subnormals to zero)");
                }
            }
            flat.rateConstantsF64[r] = rxn.rateConstant;
            flat.rateConstants[r] = static_cast<float>(rxn.rateConstant);
        }
        flat.reactionFlags[r] = flags;

        // Reactants (with offset for identical reactants: A + A -> offset 0 for 1st, 1 for 2nd).
        // For absolute-flux reactions, only non-constant reactants gate stoichiometric
        // availability, matching OdeIntegrator::computePropensity().
        for (std::size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
            const std::size_t sIdx = rxn.reactantIndices[i];
            if (sIdx >= flat.numSpecies) {
                throw std::runtime_error("Batch SSA: reactant index out of range");
            }
            const float currentOffset = static_cast<float>(std::count(
                rxn.reactantIndices.begin(),
                rxn.reactantIndices.begin() + static_cast<std::ptrdiff_t>(i),
                sIdx));
            if (!rxn.isAbsoluteFlux || !constantSpecies[sIdx]) {
                flat.reactantSpecies.push_back(static_cast<uint32_t>(sIdx));
                flat.reactantStoichOffsets.push_back(currentOffset);
            }
            if (!constantSpecies[sIdx]) {
                flat.reactChangeSpecies.push_back(static_cast<uint32_t>(sIdx));
            }
        }
        flat.reactantOffsets.push_back(static_cast<uint32_t>(flat.reactantSpecies.size()));
        flat.reactChangeOffsets.push_back(static_cast<uint32_t>(flat.reactChangeSpecies.size()));

        // Products
        for (std::size_t pIdx : rxn.productIndices) {
            if (pIdx >= flat.numSpecies) {
                throw std::runtime_error("Batch SSA: product index out of range");
            }
            if (!constantSpecies[pIdx]) {
                flat.prodChangeSpecies.push_back(static_cast<uint32_t>(pIdx));
            }
        }
        flat.prodChangeOffsets.push_back(static_cast<uint32_t>(flat.prodChangeSpecies.size()));
    }

    return flat;
}

// ============================================================================
// CPU Batch SSA Simulator (Single Worker & Multi-core)
// ============================================================================

CpuBatchSsaSimulator::CpuBatchSsaSimulator(const ast::Model& model, const GeneratedNetwork& network)
    : model_(model), network_(network) {
    // Native bng3_events are supported on CPU batch SSA: each worker owns an
    // isolated OdeIntegrator with its own seeded SimulationSession. GPU/JAX
    // flattening remains fail-closed via FlattenedReactionNetwork.
    requireNoExpressionDelaySemantics(model_, network_, "batch SSA");
    validateInitialSpeciesPopulations(network_);
}

BatchSsaMetrics CpuBatchSsaSimulator::simulateSingleWorker(const BatchSsaOptions& options) {
    if (options.nSteps <= 0) {
        throw std::runtime_error("n_steps must be positive");
    }
    validateInitialSpeciesPopulations(network_);
    auto tStartTotal = std::chrono::high_resolution_clock::now();

    auto tStartPrep = std::chrono::high_resolution_clock::now();
    OdeIntegrator integrator(model_, network_);
    const auto& compiledGroups = integrator.getCompiledGroups();
    std::size_t numObs = compiledGroups.size();
    std::size_t numPoints = static_cast<std::size_t>(options.nSteps) + 1;
    std::size_t numSpecies = network_.species.size();
    const uint64_t effectiveBaseSeed = resolveBatchBaseSeed(options.baseSeed);

    auto tEndPrep = std::chrono::high_resolution_clock::now();
    double prepMs = std::chrono::duration<double, std::milli>(tEndPrep - tStartPrep).count();

    BatchSsaMetrics metrics;
    metrics.batchSize = options.batchSize;
    metrics.modelPrepTimeMs = prepMs;
    metrics.timePoints = detail::batchOutputTimes(options);
    metrics.timePointsDouble = batchOutputTimesDouble(options);
    metrics.observableNames.reserve(numObs);
    for (const auto& g : compiledGroups) {
        metrics.observableNames.push_back(g.name);
    }
    metrics.trajectoryEventCounts.resize(options.batchSize, 0);
    metrics.finalSpecies.resize(options.batchSize * numSpecies, 0);
    metrics.finalSpeciesDouble.resize(options.batchSize * numSpecies, 0.0);
    metrics.finalObservables.resize(options.batchSize * numObs, 0.0f);

    static constexpr std::size_t kMomentTileSize = 64;
    const std::size_t batchSize = options.batchSize;
    const std::size_t numTiles = (batchSize + kMomentTileSize - 1) / kMomentTileSize;
    const std::size_t flatObsCount = numPoints * numObs;
    std::vector<std::vector<RunningMoments>> tileMoments(numTiles);

    auto tStartSim = std::chrono::high_resolution_clock::now();

    OdeOptions odeOpts;
    odeOpts.tStart = options.tStart;
    odeOpts.tEnd = options.tEnd;
    odeOpts.nSteps = options.nSteps;
    odeOpts.method = "ssa";
    odeOpts.maxSimSteps = options.maxSimSteps;
    odeOpts.maxSimStepsSpecified = options.maxSimStepsSpecified;
    odeOpts.isolatedTrajectory = true;

    const double timeTol = 1e-12 * std::max(0.0, options.tEnd - options.tStart);
    const bool hasNativeEvents = model_.getEventFormatVersion().has_value();
    uint64_t totalEvents = 0;

    for (std::size_t tile = 0; tile < numTiles; ++tile) {
        const std::size_t startIdx = tile * kMomentTileSize;
        const std::size_t endIdx = std::min(startIdx + kMomentTileSize, batchSize);
        auto& localMoments = tileMoments[tile];
        localMoments.resize(flatObsCount);
        for (std::size_t b = startIdx; b < endIdx; ++b) {
            // Decorrelated per-trajectory seed, shared with integrateBatchSSA's CPU
            // pool and the GPU backends. `baseSeed + b` aliased: batch runs whose
            // base seeds differ by delta shared batchSize - delta trajectories.
            odeOpts.seed = batchTrajectoryEngineSeed(effectiveBaseSeed, b);
            OdeResult res = integrator.integrate(odeOpts);

            totalEvents += res.eventCount;
            metrics.trajectoryEventCounts[b] = static_cast<uint32_t>(res.eventCount);

            // Record final species
            if (!res.concentrations.empty()) {
                const auto& finalConc = res.concentrations.back();
                for (std::size_t s = 0; s < numSpecies && s < finalConc.size(); ++s) {
                    metrics.finalSpecies[b * numSpecies + s] =
                        recordFinalSpeciesPopulation(finalConc[s], hasNativeEvents);
                    metrics.finalSpeciesDouble[b * numSpecies + s] = finalConc[s];
                }
            }

            // Sample observables onto the uniform batch grid, holding the frozen
            // final state through tEnd when max_sim_steps terminates a trajectory early.
            // Use exact sample-index alignment when res.timePoints matches a prefix
            // of metrics.timePointsDouble so large t_start offsets (dt < ulp(t_start))
            // never pull future decayed states backward onto step 0.
            if (!res.observables.empty()) {
                bool alignedPrefix = res.timePoints.size() <= numPoints;
                if (alignedPrefix) {
                    for (std::size_t k = 0; k < res.timePoints.size(); ++k) {
                        if (res.timePoints[k] != metrics.timePointsDouble[k]) {
                            alignedPrefix = false;
                            break;
                        }
                    }
                }
                std::size_t srcStep = 0;
                for (std::size_t step = 0; step < numPoints; ++step) {
                    if (alignedPrefix) {
                        srcStep = std::min(step, res.observables.size() - 1);
                    } else if (step == 0 && !res.timePoints.empty() &&
                               res.timePoints[0] == metrics.timePointsDouble[0]) {
                        srcStep = 0;
                    } else {
                        const double gridTime = metrics.timePointsDouble[step];
                        if (gridTime <= options.tStart && step < res.timePoints.size() &&
                            res.timePoints[step] == options.tStart) {
                            srcStep = std::min(step, res.observables.size() - 1);
                        } else {
                            while (srcStep + 1 < res.observables.size() &&
                                   srcStep + 1 < res.timePoints.size() &&
                                   res.timePoints[srcStep + 1] <= gridTime + timeTol) {
                                ++srcStep;
                            }
                        }
                    }
                    const std::size_t rowOffset = step * numObs;
                    for (std::size_t g = 0; g < numObs && g < res.observables[srcStep].size(); ++g) {
                        const double val = res.observables[srcStep][g];
                        localMoments[rowOffset + g].add(val);
                        if (step == numPoints - 1) {
                            metrics.finalObservables[b * numObs + g] = static_cast<float>(val);
                        }
                    }
                }
            }
        }
    }

    std::vector<RunningMoments> moments(flatObsCount);
    for (std::size_t tile = 0; tile < numTiles; ++tile) {
        const auto& localMoments = tileMoments[tile];
        for (std::size_t idx = 0; idx < flatObsCount; ++idx) {
            moments[idx].merge(localMoments[idx]);
        }
    }

    auto tEndSim = std::chrono::high_resolution_clock::now();
    double simMs = std::chrono::duration<double, std::milli>(tEndSim - tStartSim).count();
    auto tEndTotal = std::chrono::high_resolution_clock::now();
    double totalMs = std::chrono::duration<double, std::milli>(tEndTotal - tStartTotal).count();

    metrics.simulationTimeMs = simMs;
    metrics.totalWallTimeMs = totalMs;
    metrics.totalEvents = totalEvents;

    metrics.trajectoriesPerSecSim = (simMs > 0.0) ? (static_cast<double>(options.batchSize) / (simMs / 1000.0)) : 0.0;
    metrics.trajectoriesPerSecTotal = (totalMs > 0.0) ? (static_cast<double>(options.batchSize) / (totalMs / 1000.0)) : 0.0;
    metrics.eventsPerSecSim = (simMs > 0.0) ? (static_cast<double>(totalEvents) / (simMs / 1000.0)) : 0.0;
    metrics.eventsPerSecTotal = (totalMs > 0.0) ? (static_cast<double>(totalEvents) / (totalMs / 1000.0)) : 0.0;
    metrics.memoryUsageBytes = sizeof(OdeIntegrator) + options.batchSize * (numSpecies * sizeof(int32_t) + numObs * sizeof(float));

    // Compute means and standard deviations in full double precision
    metrics.observableMeans.resize(numPoints, std::vector<float>(numObs, 0.0f));
    metrics.observableStdDevs.resize(numPoints, std::vector<float>(numObs, 0.0f));
    metrics.meanObservables.resize(numPoints, std::vector<double>(numObs, 0.0));
    metrics.stdObservables.resize(numPoints, std::vector<double>(numObs, 0.0));
    for (std::size_t step = 0; step < numPoints; ++step) {
        const std::size_t rowOffset = step * numObs;
        for (std::size_t g = 0; g < numObs; ++g) {
            const double mean = moments[rowOffset + g].average();
            const double stdDev = moments[rowOffset + g].standardDeviation();
            metrics.meanObservables[step][g] = mean;
            metrics.stdObservables[step][g] = stdDev;
            metrics.observableMeans[step][g] = static_cast<float>(mean);
            metrics.observableStdDevs[step][g] = static_cast<float>(stdDev);
        }
    }
    detail::fillDoubleFields(metrics);
    return metrics;
}

BatchSsaMetrics CpuBatchSsaSimulator::simulateMultiCore(const BatchSsaOptions& options, unsigned int numThreads) {
    if (options.nSteps <= 0) {
        throw std::runtime_error("n_steps must be positive");
    }
    validateInitialSpeciesPopulations(network_);
    auto tStartTotal = std::chrono::high_resolution_clock::now();

    auto tStartPrep = std::chrono::high_resolution_clock::now();
    if (numThreads == 0) {
        numThreads = std::thread::hardware_concurrency();
    }
    if (numThreads == 0) numThreads = 1;

    OdeIntegrator integrator(model_, network_);
    const auto& compiledGroups = integrator.getCompiledGroups();
    std::size_t numObs = compiledGroups.size();
    std::size_t numPoints = static_cast<std::size_t>(options.nSteps) + 1;
    std::size_t numSpecies = network_.species.size();
    const uint64_t effectiveBaseSeed = resolveBatchBaseSeed(options.baseSeed);

    auto tEndPrep = std::chrono::high_resolution_clock::now();
    double prepMs = std::chrono::duration<double, std::milli>(tEndPrep - tStartPrep).count();

    BatchSsaMetrics metrics;
    metrics.batchSize = options.batchSize;
    metrics.modelPrepTimeMs = prepMs;
    metrics.timePoints = detail::batchOutputTimes(options);
    metrics.timePointsDouble = batchOutputTimesDouble(options);
    metrics.observableNames.reserve(numObs);
    for (const auto& g : compiledGroups) {
        metrics.observableNames.push_back(g.name);
    }
    metrics.trajectoryEventCounts.resize(options.batchSize, 0);
    metrics.finalSpecies.resize(options.batchSize * numSpecies, 0);
    metrics.finalSpeciesDouble.resize(options.batchSize * numSpecies, 0.0);
    metrics.finalObservables.resize(options.batchSize * numObs, 0.0f);

    auto tStartSim = std::chrono::high_resolution_clock::now();

    // Fixed trajectory tile size independent of worker count so Chan's merge
    // runs in identical order for threads=1 and threads=N (0-ULP invariance).
    static constexpr std::size_t kMomentTileSize = 64;
    const std::size_t batchSize = options.batchSize;
    const std::size_t numTiles = (batchSize + kMomentTileSize - 1) / kMomentTileSize;
    const std::size_t flatObsCount = numPoints * numObs;
    const std::size_t tilesPerWorker = (numTiles + numThreads - 1) / numThreads;
    const double timeTol = 1e-12 * std::max(0.0, options.tEnd - options.tStart);
    const bool hasNativeEvents = model_.getEventFormatVersion().has_value();

    std::vector<std::vector<RunningMoments>> tileMoments(numTiles);
    std::vector<std::future<uint64_t>> futures;
    futures.reserve(numThreads);

    for (unsigned int t = 0; t < numThreads; ++t) {
        const std::size_t tileStart = t * tilesPerWorker;
        const std::size_t tileEnd = std::min(tileStart + tilesPerWorker, numTiles);
        if (tileStart >= tileEnd) continue;

        futures.push_back(std::async(std::launch::async, [this, &options, effectiveBaseSeed, timeTol, hasNativeEvents, tileStart, tileEnd, batchSize, numPoints, numObs, numSpecies, flatObsCount, &metrics, &tileMoments]() -> uint64_t {
            uint64_t workerEvents = 0;
            OdeIntegrator workerIntegrator(model_, network_);

            OdeOptions odeOpts;
            odeOpts.tStart = options.tStart;
            odeOpts.tEnd = options.tEnd;
            odeOpts.nSteps = options.nSteps;
            odeOpts.method = "ssa";
            odeOpts.maxSimSteps = options.maxSimSteps;
            odeOpts.maxSimStepsSpecified = options.maxSimStepsSpecified;
            odeOpts.isolatedTrajectory = true;

            for (std::size_t tile = tileStart; tile < tileEnd; ++tile) {
                const std::size_t startIdx = tile * kMomentTileSize;
                const std::size_t endIdx = std::min(startIdx + kMomentTileSize, batchSize);
                auto& localMoments = tileMoments[tile];
                localMoments.resize(flatObsCount);
                for (std::size_t b = startIdx; b < endIdx; ++b) {
                    // Same derivation as the single-worker loop above.
                    odeOpts.seed = batchTrajectoryEngineSeed(effectiveBaseSeed, b);
                    OdeResult res = workerIntegrator.integrate(odeOpts);

                    workerEvents += res.eventCount;
                    metrics.trajectoryEventCounts[b] = static_cast<uint32_t>(res.eventCount);

                    if (!res.concentrations.empty()) {
                        const auto& finalConc = res.concentrations.back();
                        for (std::size_t s = 0; s < numSpecies && s < finalConc.size(); ++s) {
                            metrics.finalSpecies[b * numSpecies + s] =
                                recordFinalSpeciesPopulation(finalConc[s], hasNativeEvents);
                            metrics.finalSpeciesDouble[b * numSpecies + s] = finalConc[s];
                        }
                    }

                    if (!res.observables.empty()) {
                        bool alignedPrefix = res.timePoints.size() <= numPoints;
                        if (alignedPrefix) {
                            for (std::size_t k = 0; k < res.timePoints.size(); ++k) {
                                if (res.timePoints[k] != metrics.timePointsDouble[k]) {
                                    alignedPrefix = false;
                                    break;
                                }
                            }
                        }
                        std::size_t srcStep = 0;
                        for (std::size_t step = 0; step < numPoints; ++step) {
                            if (alignedPrefix) {
                                srcStep = std::min(step, res.observables.size() - 1);
                            } else if (step == 0 && !res.timePoints.empty() &&
                                       res.timePoints[0] == metrics.timePointsDouble[0]) {
                                srcStep = 0;
                            } else {
                                const double gridTime = metrics.timePointsDouble[step];
                                if (gridTime <= options.tStart && step < res.timePoints.size() &&
                                    res.timePoints[step] == options.tStart) {
                                    srcStep = std::min(step, res.observables.size() - 1);
                                } else {
                                    while (srcStep + 1 < res.observables.size() &&
                                           srcStep + 1 < res.timePoints.size() &&
                                           res.timePoints[srcStep + 1] <= gridTime + timeTol) {
                                        ++srcStep;
                                    }
                                }
                            }
                            const std::size_t rowOffset = step * numObs;
                            for (std::size_t g = 0; g < numObs && g < res.observables[srcStep].size(); ++g) {
                                const double val = res.observables[srcStep][g];
                                localMoments[rowOffset + g].add(val);
                                if (step == numPoints - 1) {
                                    metrics.finalObservables[b * numObs + g] = static_cast<float>(val);
                                }
                            }
                        }
                    }
                }
            }
            return workerEvents;
        }));
    }

    uint64_t totalEvents = 0;
    for (auto& f : futures) {
        totalEvents += f.get();
    }

    std::vector<RunningMoments> moments(flatObsCount);
    for (std::size_t tile = 0; tile < numTiles; ++tile) {
        const auto& localMoments = tileMoments[tile];
        for (std::size_t idx = 0; idx < flatObsCount; ++idx) {
            moments[idx].merge(localMoments[idx]);
        }
    }

    auto tEndSim = std::chrono::high_resolution_clock::now();
    double simMs = std::chrono::duration<double, std::milli>(tEndSim - tStartSim).count();
    auto tEndTotal = std::chrono::high_resolution_clock::now();
    double totalMs = std::chrono::duration<double, std::milli>(tEndTotal - tStartTotal).count();

    metrics.simulationTimeMs = simMs;
    metrics.totalWallTimeMs = totalMs;
    metrics.totalEvents = totalEvents;

    metrics.trajectoriesPerSecSim = (simMs > 0.0) ? (static_cast<double>(options.batchSize) / (simMs / 1000.0)) : 0.0;
    metrics.trajectoriesPerSecTotal = (totalMs > 0.0) ? (static_cast<double>(options.batchSize) / (totalMs / 1000.0)) : 0.0;
    metrics.eventsPerSecSim = (simMs > 0.0) ? (static_cast<double>(totalEvents) / (simMs / 1000.0)) : 0.0;
    metrics.eventsPerSecTotal = (totalMs > 0.0) ? (static_cast<double>(totalEvents) / (totalMs / 1000.0)) : 0.0;
    // One compiled model backs the whole pool, not one per worker.
    metrics.memoryUsageBytes = sizeof(OdeIntegrator) +
                              options.batchSize * (numSpecies * sizeof(int32_t) + numObs * sizeof(float));

    metrics.observableMeans.resize(numPoints, std::vector<float>(numObs, 0.0f));
    metrics.observableStdDevs.resize(numPoints, std::vector<float>(numObs, 0.0f));
    metrics.meanObservables.resize(numPoints, std::vector<double>(numObs, 0.0));
    metrics.stdObservables.resize(numPoints, std::vector<double>(numObs, 0.0));
    for (std::size_t step = 0; step < numPoints; ++step) {
        const std::size_t rowOffset = step * numObs;
        for (std::size_t g = 0; g < numObs; ++g) {
            const double mean = moments[rowOffset + g].average();
            const double stdDev = moments[rowOffset + g].standardDeviation();
            metrics.meanObservables[step][g] = mean;
            metrics.stdObservables[step][g] = stdDev;
            metrics.observableMeans[step][g] = static_cast<float>(mean);
            metrics.observableStdDevs[step][g] = static_cast<float>(stdDev);
        }
    }
    detail::fillDoubleFields(metrics);
    return metrics;
}

} // namespace bng::engine
