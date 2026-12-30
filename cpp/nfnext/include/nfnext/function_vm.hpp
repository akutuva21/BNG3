#pragma once

#include "nfnext/types.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nfnext {

class FunctionCompileError : public std::runtime_error {
public:
    explicit FunctionCompileError(const std::string& message) : std::runtime_error(message) {}
};
class FunctionEvaluationError : public std::runtime_error {
public:
    explicit FunctionEvaluationError(const std::string& message) : std::runtime_error(message) {}
};
class InvalidPropensity : public std::runtime_error {
public:
    explicit InvalidPropensity(const std::string& message) : std::runtime_error(message) {}
};

enum class NonFinitePolicy : std::uint8_t { Reject = 0, Allow = 1 };

struct FunctionCompilerOptions {
    NonFinitePolicy nonfinite_policy{NonFinitePolicy::Reject};
};

class FunctionEnvironment {
public:
    static constexpr std::uint32_t kInvalidSlot = std::numeric_limits<std::uint32_t>::max();

    struct Binding {
        double value{0.0};
        std::uint32_t id{0};
        std::uint32_t slot{kInvalidSlot};
    };

    FunctionEnvironment() : layout_id_(nextLayoutId()) {}

    static FunctionEnvironment parameter(const std::string& name, double value,
                                         ParameterId id = 0) {
        FunctionEnvironment environment;
        environment.addParameter(name, value, id);
        return environment;
    }

    void addParameter(const std::string& name, double value, ParameterId id) {
        auto it = parameters_.find(name);
        if (it != parameters_.end()) {
            it->second.value = value;
            it->second.id = id;
            slot_values_[it->second.slot] = value;
            return;
        }
        if (observables_.find(name) != observables_.end()) {
            layout_id_ = nextLayoutId();
        }
        const auto slot = static_cast<std::uint32_t>(slot_values_.size());
        slot_values_.push_back(value);
        parameters_.emplace(name, Binding{value, id, slot});
    }
    void addObservable(const std::string& name, double value, ObservableId id) {
        auto it = observables_.find(name);
        if (it != observables_.end()) {
            it->second.value = value;
            it->second.id = id;
            slot_values_[it->second.slot] = value;
            return;
        }
        const auto slot = static_cast<std::uint32_t>(slot_values_.size());
        slot_values_.push_back(value);
        observables_.emplace(name, Binding{value, id, slot});
    }
    void set(const std::string& name, double value) {
        auto parameter = parameters_.find(name);
        if (parameter != parameters_.end()) {
            parameter->second.value = value;
            slot_values_[parameter->second.slot] = value;
            return;
        }
        auto observable = observables_.find(name);
        if (observable != observables_.end()) {
            observable->second.value = value;
            slot_values_[observable->second.slot] = value;
            return;
        }
        throw FunctionEvaluationError("unknown function symbol: " + name);
    }

    std::uint32_t slotFor(const std::string& name) const noexcept {
        const auto parameter = parameters_.find(name);
        if (parameter != parameters_.end()) return parameter->second.slot;
        const auto observable = observables_.find(name);
        if (observable != observables_.end()) return observable->second.slot;
        return kInvalidSlot;
    }
    void setSlot(std::uint32_t slot, double value) noexcept {
        slot_values_[slot] = value;
    }
    double valueAtSlot(std::uint32_t slot) const noexcept {
        return slot_values_[slot];
    }
    const std::vector<double>& slotValues() const noexcept { return slot_values_; }
    std::uint64_t layoutId() const noexcept { return layout_id_; }

    bool has(const std::string& name) const noexcept {
        return parameters_.find(name) != parameters_.end() ||
               observables_.find(name) != observables_.end();
    }
    double value(const std::string& name) const {
        const auto parameter = parameters_.find(name);
        if (parameter != parameters_.end()) return slot_values_[parameter->second.slot];
        const auto observable = observables_.find(name);
        if (observable != observables_.end()) return slot_values_[observable->second.slot];
        throw FunctionEvaluationError("unknown function symbol: " + name);
    }
    const Binding* parameterBinding(const std::string& name) const noexcept {
        const auto it = parameters_.find(name);
        return it == parameters_.end() ? nullptr : &it->second;
    }
    const Binding* observableBinding(const std::string& name) const noexcept {
        const auto it = observables_.find(name);
        return it == observables_.end() ? nullptr : &it->second;
    }

private:
    static std::uint64_t nextLayoutId() noexcept {
        static std::atomic<std::uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    std::uint64_t layout_id_{0};
    std::vector<double> slot_values_;
    std::unordered_map<std::string, Binding> parameters_;
    std::unordered_map<std::string, Binding> observables_;
};

namespace function_vm_detail {

enum class Op : std::uint8_t {
    Constant, Symbol, Add, Subtract, Multiply, Divide, Power, Negate, Function,
    Less, LessEqual, Greater, GreaterEqual, Equal, NotEqual, JumpIfZero, Jump
};

struct Instruction {
    Op op{Op::Constant};
    double value{0.0};
    std::uint8_t function{0};
    std::uint8_t argc{0};
    std::uint32_t slot{FunctionEnvironment::kInvalidSlot};
    std::string symbol{};
    std::size_t jump_target{0};
};

struct Bytecode {
    std::vector<Instruction> code;
    std::size_t max_stack{0};
};

inline double evaluateBuiltin(std::uint8_t id, const double* args) {
    switch (id) {
        case 0: return std::exp(args[0]);
        case 1: return std::log(args[0]);
        case 2: return std::sqrt(args[0]);
        case 3: return std::pow(args[0], args[1]);
        case 4: return std::sin(args[0]);
        case 5: return std::cos(args[0]);
        case 6: return std::tan(args[0]);
        case 7: return std::abs(args[0]);
        case 8: return (std::isnan(args[0]) || std::isnan(args[1]))
            ? std::numeric_limits<double>::quiet_NaN()
            : ((args[1] < args[0]) ? args[1] : args[0]);
        case 9: return (std::isnan(args[0]) || std::isnan(args[1]))
            ? std::numeric_limits<double>::quiet_NaN()
            : ((args[0] < args[1]) ? args[1] : args[0]);
        default: throw FunctionEvaluationError("unknown compiled function");
    }
}

} // namespace function_vm_detail

class CompiledFunction {
public:
    double evaluate(const FunctionEnvironment& environment) const {
        std::array<double, 256> stack;
        std::size_t top = 0;
        const bool fastSlot = (environment.layoutId() == bound_layout_id_);
        const auto& slotValues = environment.slotValues();
        const std::size_t slotCount = slotValues.size();
        const auto& code = code_->code;
        const std::size_t codeSize = code.size();
        const bool rejectNonFinite = (options_.nonfinite_policy == NonFinitePolicy::Reject);
        for (std::size_t pc = 0; pc < codeSize;) {
            const auto& instruction = code[pc++];
            using Op = function_vm_detail::Op;
            switch (instruction.op) {
                case Op::Constant:
                    if (top >= stack.size()) throw FunctionEvaluationError("expression stack overflow");
                    stack[top++] = instruction.value;
                    break;
                case Op::Symbol:
                    if (top >= stack.size()) throw FunctionEvaluationError("expression stack overflow");
                    stack[top++] = (fastSlot && instruction.slot < slotCount)
                        ? slotValues[instruction.slot]
                        : environment.value(instruction.symbol);
                    break;
                case Op::Negate: if (top < 1) throw FunctionEvaluationError("stack underflow"); stack[top - 1] = -stack[top - 1]; break;
                case Op::Add: binary(stack, top, [](double a, double b) { return a + b; }); break;
                case Op::Subtract: binary(stack, top, [](double a, double b) { return a - b; }); break;
                case Op::Multiply: binary(stack, top, [](double a, double b) { return a * b; }); break;
                case Op::Divide:
                    binary(stack, top, [rejectNonFinite](double a, double b) {
                        if (b == 0.0 && rejectNonFinite)
                            throw FunctionEvaluationError("division by zero");
                        return a / b;
                    });
                    break;
                case Op::Power: binary(stack, top, [](double a, double b) { return std::pow(a, b); }); break;
                case Op::Less: binary(stack, top, [](double a, double b) { return a < b; }); break;
                case Op::LessEqual: binary(stack, top, [](double a, double b) { return a <= b; }); break;
                case Op::Greater: binary(stack, top, [](double a, double b) { return a > b; }); break;
                case Op::GreaterEqual: binary(stack, top, [](double a, double b) { return a >= b; }); break;
                case Op::Equal: binary(stack, top, [](double a, double b) { return a == b; }); break;
                case Op::NotEqual: binary(stack, top, [](double a, double b) { return a != b; }); break;
                case Op::JumpIfZero: {
                    if (top == 0) throw FunctionEvaluationError("condition stack underflow");
                    const double cond = stack[--top];
                    if (cond == 0.0 || std::isnan(cond)) pc = instruction.jump_target;
                    break;
                }
                case Op::Jump: pc = instruction.jump_target; break;
                case Op::Function: {
                    if (top < instruction.argc) throw FunctionEvaluationError("function stack underflow");
                    const auto first = top - instruction.argc;
                    const auto value = function_vm_detail::evaluateBuiltin(instruction.function, stack.data() + first);
                    top = first;
                    stack[top++] = value;
                    break;
                }
            }
            if (rejectNonFinite && top != 0 && !std::isfinite(stack[top - 1]))
                throw FunctionEvaluationError("non-finite function result");
        }
        if (top != 1) throw FunctionEvaluationError("function did not produce one value");
        return stack[0];
    }

    const std::vector<ParameterId>& parameterDependencies() const noexcept { return parameter_dependencies_; }
    const std::vector<ObservableId>& observableDependencies() const noexcept { return observable_dependencies_; }
    const std::vector<std::string>& dependencies() const noexcept { return dependencies_; }
    bool isImmutable() const noexcept { return true; }
    std::shared_ptr<const function_vm_detail::Bytecode> sharedCode() const noexcept { return code_; }

private:
    explicit CompiledFunction(std::shared_ptr<const function_vm_detail::Bytecode> code,
                              FunctionCompilerOptions options,
                              std::vector<ParameterId> parameter_dependencies,
                              std::vector<ObservableId> observable_dependencies,
                              std::uint64_t bound_layout_id)
        : code_(std::move(code)), options_(options),
          parameter_dependencies_(std::move(parameter_dependencies)),
          observable_dependencies_(std::move(observable_dependencies)),
          bound_layout_id_(bound_layout_id) {}

    template <class Fn>
    static void binary(std::array<double, 256>& stack, std::size_t& top, Fn&& fn) {
        if (top < 2) throw FunctionEvaluationError("operator stack underflow");
        const auto right = stack[--top];
        stack[top - 1] = fn(stack[top - 1], right);
    }

    std::shared_ptr<const function_vm_detail::Bytecode> code_;
    FunctionCompilerOptions options_;
    std::vector<ParameterId> parameter_dependencies_;
    std::vector<ObservableId> observable_dependencies_;
    std::vector<std::string> dependencies_;
    std::uint64_t bound_layout_id_{0};
    friend class FunctionCompiler;
};

class FunctionCompiler {
public:
    explicit FunctionCompiler(FunctionCompilerOptions options = {}) : options_(options) {}

    CompiledFunction compile(const std::string& source, const FunctionEnvironment& environment) const;

private:
    FunctionCompilerOptions options_;
};

inline void validatePropensity(double value) {
    if (!std::isfinite(value) || value < 0.0) throw InvalidPropensity("invalid propensity");
}

inline std::size_t allocationCounter() noexcept {
    return 0;
}

} // namespace nfnext
