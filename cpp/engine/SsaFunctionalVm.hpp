#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ast/Expression.hpp"

namespace bng::engine {

// Compact 32-byte POD reaction descriptor for exact SSA / PSA hot loops
// (2 reactions per 64-byte cache line, zero heap pointer chases).
struct alignas(32) SsaFastRxn {
    double rateConstant = 0.0;
    std::uint32_t r0 = 0;
    std::uint32_t r1 = 0;
    std::uint32_t p0 = 0;
    std::uint32_t p1 = 0;
    // kind: 0=Zero, 1=Uni, 2=BiDistinct, 3=BiHomo, 4=General (fallback)
    std::uint8_t kind = 4;
    std::uint8_t nP = 0;        // 0, 1, 2, or 3 (>2 -> fallback)
    std::uint8_t fixedMask = 0; // bit0:r0, bit1:r1, bit2:p0, bit3:p1
    std::uint8_t flags = 0;     // bit0:isFunctional, bit1:hasDelay
};
static_assert(sizeof(SsaFastRxn) == 32);

// Compact stack-based bytecode VM for evaluating non-time-dependent functional
// rate expressions in OdeIntegrator::integrateSSA without AST traversal,
// std::function allocations, or string hash lookups on every reaction firing.
class SsaFunctionalVm {
public:
    enum class Op : std::uint8_t {
        Const,
        Obs,
        Species,
        SpeciesOffset,
        HillActive,
        Add, Sub, Mul, Div, Mod, Pow, Square,
        Neg, Not,
        Eq, Neq, Gt, Ge, Lt, Le, Xor,
        Exp, Ln, Log10, Log2, Sqrt, Abs,
        Sin, Cos, Tan, Asin, Acos, Atan,
        Sinh, Cosh, Tanh, Asinh, Acosh, Atanh,
        Rint, Floor, Ceil,
        Min2, Max2,
        JumpIfZero,
        Jump,
        AndShort,
        OrShort,
        ToBool,
        Sat3,
        MM4,
        Hill4,
    };

    struct Instr {
        Op op = Op::Const;
        std::uint32_t idx = 0;
        double imm = 0.0;
    };

    enum class FastForm : std::uint8_t {
        None = 0,
        Const,
        LinearObs,
        SquareObs,
        InvLinearObs,
        Hill1Obs,
        Bytecode,
    };

    using ConstantResolver = std::function<bool(const std::string&, double&)>;

    static bool compile(
        const ast::Expression& expandedExpr,
        const std::unordered_map<std::string, std::size_t>& observableIndex,
        std::size_t nSpecies,
        const ConstantResolver& resolveConstant,
        bool tIsUserSymbol,
        SsaFunctionalVm& outProgram,
        std::vector<std::uint32_t>& outUsedObs,
        std::vector<std::uint32_t>& outUsedSpecies);

    bool valid() const noexcept { return valid_; }

    bool eval(const double* obs, double& out) const noexcept {
        return eval(obs, nullptr, out);
    }

    bool eval(const double* obs, const double* state, double& out) const noexcept {
        switch (form_) {
            case FastForm::Const:
                out = c0_;
                return true;
            case FastForm::LinearObs:
                out = c0_ * obs[obs0_] + c1_;
                return true;
            case FastForm::SquareObs: {
                const double x = obs[obs0_];
                out = c0_ * (x * x);
                return true;
            }
            case FastForm::InvLinearObs:
                out = c0_ / (c1_ + obs[obs0_]);
                return true;
            case FastForm::Hill1Obs: {
                const double x = obs[obs0_];
                out = c0_ + (c1_ * x) / (c2_ + x);
                return true;
            }
            case FastForm::Bytecode:
                return evalBytecode(obs, state, out);
            default:
                return false;
        }
    }

private:
    bool evalBytecode(const double* obs, const double* state, double& out) const noexcept;

    std::vector<Instr> code_;
    std::uint32_t maxStack_ = 0;
    std::uint32_t obs0_ = 0;
    double c0_ = 0.0;
    double c1_ = 0.0;
    double c2_ = 0.0;
    FastForm form_ = FastForm::None;
    bool valid_ = false;
};

// Adaptive 1/2/3-level cache-friendly block-sum propensity tree.
// Replaces O(log R) Fenwick updates with 0/1/2 L1-local updates while
// preserving exact left-to-right cumulative prefix selection order.
class SsaPropensityTree {
public:
    void assign(const std::vector<double>& values) {
        count_ = values.size();
        leaves_ = values.data();
        total_ = 0.0;
        if (count_ <= 32) {
            mode_ = 0;
            for (std::size_t i = 0; i < count_; ++i) {
                total_ += leaves_[i];
            }
            return;
        }
        if (count_ <= 128) {
            mode_ = 1;
            const std::size_t nL1 = (count_ + 7) >> 3;
            l1_.resize(nL1);
            for (std::size_t b = 0; b < nL1; ++b) {
                const std::size_t start = b << 3;
                const std::size_t end = std::min(start + 8, count_);
                double sum = 0.0;
                for (std::size_t i = start; i < end; ++i) sum += leaves_[i];
                l1_[b] = sum;
                total_ += sum;
            }
            return;
        }
        mode_ = 2;
        const std::size_t nL1 = (count_ + 15) >> 4;
        l1_.resize(nL1);
        const std::size_t nL2 = (nL1 + 15) >> 4;
        l2_.resize(nL2);
        for (std::size_t sb = 0; sb < nL2; ++sb) {
            const std::size_t bStart = sb << 4;
            const std::size_t bEnd = std::min(bStart + 16, nL1);
            double sbSum = 0.0;
            for (std::size_t b = bStart; b < bEnd; ++b) {
                const std::size_t start = b << 4;
                const std::size_t end = std::min(start + 16, count_);
                double sum = 0.0;
                for (std::size_t i = start; i < end; ++i) sum += leaves_[i];
                l1_[b] = sum;
                sbSum += sum;
            }
            l2_[sb] = sbSum;
            total_ += sbSum;
        }
    }

    void add(std::size_t index, double delta) noexcept {
        total_ += delta;
        if (mode_ == 1) {
            l1_[index >> 3] += delta;
        } else if (mode_ == 2) {
            l1_[index >> 4] += delta;
            l2_[index >> 8] += delta;
        }
    }

    double total() const noexcept { return total_; }
    void setTotal(double t) noexcept { total_ = t; }
    std::uint8_t mode() const noexcept { return mode_; }
    double* l1Data() noexcept { return l1_.data(); }
    double* l2Data() noexcept { return l2_.data(); }
    const double* l1Data() const noexcept { return l1_.data(); }
    const double* l2Data() const noexcept { return l2_.data(); }
    std::size_t l1Size() const noexcept { return l1_.size(); }
    std::size_t l2Size() const noexcept { return l2_.size(); }

    std::size_t select(double target) const noexcept {
        if (count_ == 0) return 0;
        const double* leaves = leaves_;
        if (mode_ == 0) {
            double acc = 0.0;
            for (std::size_t i = 0; i < count_; ++i) {
                acc += leaves[i];
                if (acc >= target && leaves[i] > 0.0) return i;
            }
            return count_;
        }
        double rem = target;
        if (mode_ == 1) {
            const double* l1 = l1_.data();
            const std::size_t nL1 = l1_.size();
            std::size_t b = 0;
            while (b + 1 < nL1 && (rem > l1[b] || l1[b] <= 0.0)) {
                if (l1[b] > 0.0) rem -= l1[b];
                ++b;
            }
            const std::size_t start = b << 3;
            const std::size_t end = std::min(start + 8, count_);
            double acc = 0.0;
            for (std::size_t i = start; i < end; ++i) {
                acc += leaves[i];
                if (acc >= rem && leaves[i] > 0.0) return i;
            }
            return count_;
        }
        const double* l2 = l2_.data();
        const std::size_t nL2 = l2_.size();
        std::size_t sb = 0;
        while (sb + 1 < nL2 && (rem > l2[sb] || l2[sb] <= 0.0)) {
            if (l2[sb] > 0.0) rem -= l2[sb];
            ++sb;
        }
        const std::size_t bStart = sb << 4;
        const std::size_t bEnd = std::min(bStart + 16, l1_.size());
        const double* l1 = l1_.data();
        std::size_t b = bStart;
        while (b + 1 < bEnd && (rem > l1[b] || l1[b] <= 0.0)) {
            if (l1[b] > 0.0) rem -= l1[b];
            ++b;
        }
        const std::size_t start = b << 4;
        const std::size_t end = std::min(start + 16, count_);
        double acc = 0.0;
        for (std::size_t i = start; i < end; ++i) {
            acc += leaves[i];
            if (acc >= rem && leaves[i] > 0.0) return i;
        }
        return count_;
    }

private:
    const double* leaves_ = nullptr;
    std::size_t count_ = 0;
    std::vector<double> l1_;
    std::vector<double> l2_;
    double total_ = 0.0;
    std::uint8_t mode_ = 0;
};

} // namespace bng::engine
