#include "engine/SsaFunctionalVm.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "ast/ExpressionBuiltins.hpp"

namespace bng::engine {

namespace {

constexpr std::uint32_t kMaxVmStack = 64u;

bool parseIndexSuffix(const std::string& text, std::size_t& outIndex) {
    if (text.empty()) return false;
    try {
        std::size_t pos = 0;
        const unsigned long val = std::stoul(text, &pos);
        if (pos != text.size()) return false;
        outIndex = static_cast<std::size_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

void foldConstants(std::vector<SsaFunctionalVm::Instr>& code) {
    using Op = SsaFunctionalVm::Op;
    for (const auto& ins : code) {
        if (ins.op == Op::Jump || ins.op == Op::JumpIfZero ||
            ins.op == Op::AndShort || ins.op == Op::OrShort) {
            return;
        }
    }
    bool changed = true;
    while (changed && code.size() >= 2) {
        changed = false;
        for (std::size_t i = 0; i + 1 < code.size(); ++i) {
            // x ^ 2 -> Square(x) (exact in IEEE-754 for all finite x).
            if (code[i].op == Op::Const && code[i].imm == 2.0 &&
                code[i + 1].op == Op::Pow) {
                code[i].op = Op::Square;
                code[i].idx = 0u;
                code[i].imm = 0.0;
                code.erase(code.begin() + static_cast<std::ptrdiff_t>(i + 1));
                changed = true;
                break;
            }
            // Const(a), Neg -> Const(-a)
            if (code[i].op == Op::Const && code[i + 1].op == Op::Neg) {
                code[i].imm = -code[i].imm;
                code.erase(code.begin() + static_cast<std::ptrdiff_t>(i + 1));
                changed = true;
                break;
            }
            if (i + 2 < code.size() &&
                code[i].op == Op::Const && code[i + 1].op == Op::Const) {
                const double a = code[i].imm;
                const double b = code[i + 1].imm;
                const Op op = code[i + 2].op;
                bool foldable = true;
                double folded = 0.0;
                if (op == Op::Add) folded = a + b;
                else if (op == Op::Sub) folded = a - b;
                else if (op == Op::Mul) folded = a * b;
                else if (op == Op::Div) folded = a / b;
                else if (op == Op::Pow) folded = std::pow(a, b);
                else foldable = false;
                if (foldable && std::isfinite(folded)) {
                    code[i].imm = folded;
                    code.erase(code.begin() + static_cast<std::ptrdiff_t>(i + 1),
                               code.begin() + static_cast<std::ptrdiff_t>(i + 3));
                    changed = true;
                    break;
                }
            }
        }
    }
}

} // namespace

bool SsaFunctionalVm::compile(
    const ast::Expression& expandedExpr,
    const std::unordered_map<std::string, std::size_t>& observableIndex,
    std::size_t nSpecies,
    const ConstantResolver& resolveConstant,
    bool tIsUserSymbol,
    SsaFunctionalVm& outProgram,
    std::vector<std::uint32_t>& outUsedObs,
    std::vector<std::uint32_t>& outUsedSpecies) {
    outProgram.code_.clear();
    outProgram.maxStack_ = 0;
    outProgram.valid_ = false;
    outProgram.form_ = FastForm::None;

    std::uint32_t curStack = 0;
    auto push = [&](Instr ins, int delta) {
        outProgram.code_.push_back(ins);
        curStack = static_cast<std::uint32_t>(static_cast<int>(curStack) + delta);
        if (curStack > outProgram.maxStack_) outProgram.maxStack_ = curStack;
    };

    auto emit = [&](const auto& self, const ast::Expression& expr) -> bool {
        switch (expr.kind()) {
            case ast::ExpressionKind::Number:
                push({Op::Const, 0u, expr.numberValue()}, +1);
                return true;

            case ast::ExpressionKind::Identifier:
            case ast::ExpressionKind::ObservableRef: {
                if (!expr.args().empty()) return false;
                const auto& nm = expr.name();
                if (nm == "time" || (nm == "t" && !tIsUserSymbol)) return false;
                if (nm.rfind("__tfun_", 0) == 0 ||
                    nm.rfind("__compartment_volume_", 0) == 0) {
                    return false;
                }
                if (nm.rfind("__hill_active_", 0) == 0) {
                    std::size_t idx = 0;
                    if (!parseIndexSuffix(nm.substr(14), idx) || idx >= nSpecies) {
                        return false;
                    }
                    outUsedSpecies.push_back(static_cast<std::uint32_t>(idx));
                    push({Op::HillActive, static_cast<std::uint32_t>(idx), 0.0}, +1);
                    return true;
                }
                if (nm.rfind("__substrate_", 0) == 0) {
                    const std::string rest = nm.substr(12);
                    const std::size_t marker = rest.find("_off");
                    const std::string indexText =
                        (marker == std::string::npos) ? rest : rest.substr(0, marker);
                    std::size_t idx = 0;
                    if (!parseIndexSuffix(indexText, idx) || idx >= nSpecies) {
                        return false;
                    }
                    outUsedSpecies.push_back(static_cast<std::uint32_t>(idx));
                    if (marker == std::string::npos) {
                        push({Op::Species, static_cast<std::uint32_t>(idx), 0.0}, +1);
                        return true;
                    }
                    try {
                        const double offset = std::stod(rest.substr(marker + 4));
                        push({Op::SpeciesOffset, static_cast<std::uint32_t>(idx), offset}, +1);
                        return true;
                    } catch (...) {
                        return false;
                    }
                }
                if (const auto it = observableIndex.find(nm); it != observableIndex.end()) {
                    const auto g = static_cast<std::uint32_t>(it->second);
                    outUsedObs.push_back(g);
                    push({Op::Obs, g, 0.0}, +1);
                    return true;
                }
                double val = 0.0;
                if (resolveConstant(nm, val) && std::isfinite(val)) {
                    push({Op::Const, 0u, val}, +1);
                    return true;
                }
                return false;
            }

            case ast::ExpressionKind::Unary: {
                if (expr.args().size() != 1) return false;
                if (!self(self, expr.args()[0])) return false;
                if (expr.name() == "+") return true;
                if (expr.name() == "-") {
                    push({Op::Neg, 0u, 0.0}, 0);
                    return true;
                }
                if (expr.name() == "!" || expr.name() == "~") {
                    push({Op::Not, 0u, 0.0}, 0);
                    return true;
                }
                return false;
            }

            case ast::ExpressionKind::Binary: {
                if (expr.args().size() != 2) return false;
                const auto& op = expr.name();
                if (op == "&&" || op == "||") {
                    if (!self(self, expr.args()[0])) return false;
                    const std::size_t jmpIdx = outProgram.code_.size();
                    push({op == "&&" ? Op::AndShort : Op::OrShort, 0u, 0.0}, -1);
                    if (!self(self, expr.args()[1])) return false;
                    push({Op::ToBool, 0u, 0.0}, 0);
                    outProgram.code_[jmpIdx].idx =
                        static_cast<std::uint32_t>(outProgram.code_.size());
                    return true;
                }
                if (!self(self, expr.args()[0]) || !self(self, expr.args()[1])) return false;
                if (op == "+") push({Op::Add, 0u, 0.0}, -1);
                else if (op == "-") push({Op::Sub, 0u, 0.0}, -1);
                else if (op == "*") push({Op::Mul, 0u, 0.0}, -1);
                else if (op == "/") push({Op::Div, 0u, 0.0}, -1);
                else if (op == "%") push({Op::Mod, 0u, 0.0}, -1);
                else if (op == "^" || op == "**") push({Op::Pow, 0u, 0.0}, -1);
                else if (op == "==") push({Op::Eq, 0u, 0.0}, -1);
                else if (op == "!=" || op == "~=") push({Op::Neq, 0u, 0.0}, -1);
                else if (op == ">") push({Op::Gt, 0u, 0.0}, -1);
                else if (op == ">=") push({Op::Ge, 0u, 0.0}, -1);
                else if (op == "<") push({Op::Lt, 0u, 0.0}, -1);
                else if (op == "<=") push({Op::Le, 0u, 0.0}, -1);
                else if (op == "^^") push({Op::Xor, 0u, 0.0}, -1);
                else return false;
                return true;
            }

            case ast::ExpressionKind::Function: {
                const auto& nm = expr.name();
                const auto& args = expr.args();
                if (args.empty()) {
                    if (const auto it = observableIndex.find(nm);
                        it != observableIndex.end()) {
                        const auto g = static_cast<std::uint32_t>(it->second);
                        outUsedObs.push_back(g);
                        push({Op::Obs, g, 0.0}, +1);
                        return true;
                    }
                    if (nm == "_pi" || nm == "_PI") {
                        push({Op::Const, 0u, 3.14159265358979323846}, +1);
                        return true;
                    }
                    if (nm == "_e") {
                        push({Op::Const, 0u, 2.71828182845904523536}, +1);
                        return true;
                    }
                    return false;
                }
                if (nm == "if" && args.size() == 3) {
                    if (!self(self, args[0])) return false;
                    const std::size_t jzPos = outProgram.code_.size();
                    push({Op::JumpIfZero, 0u, 0.0}, -1);
                    const std::uint32_t stackBefore = curStack;
                    if (!self(self, args[1])) return false;
                    const std::size_t jmpPos = outProgram.code_.size();
                    push({Op::Jump, 0u, 0.0}, 0);
                    outProgram.code_[jzPos].idx =
                        static_cast<std::uint32_t>(outProgram.code_.size());
                    curStack = stackBefore;
                    if (!self(self, args[2])) return false;
                    outProgram.code_[jmpPos].idx =
                        static_cast<std::uint32_t>(outProgram.code_.size());
                    return true;
                }
                if (args.size() == 1) {
                    if (!self(self, args[0])) return false;
                    if (nm == "exp") push({Op::Exp, 0u, 0.0}, 0);
                    else if (nm == "ln") push({Op::Ln, 0u, 0.0}, 0);
                    else if (nm == "log10") push({Op::Log10, 0u, 0.0}, 0);
                    else if (nm == "log2") push({Op::Log2, 0u, 0.0}, 0);
                    else if (nm == "sqrt") push({Op::Sqrt, 0u, 0.0}, 0);
                    else if (nm == "abs") push({Op::Abs, 0u, 0.0}, 0);
                    else if (nm == "sin") push({Op::Sin, 0u, 0.0}, 0);
                    else if (nm == "cos") push({Op::Cos, 0u, 0.0}, 0);
                    else if (nm == "tan") push({Op::Tan, 0u, 0.0}, 0);
                    else if (nm == "asin") push({Op::Asin, 0u, 0.0}, 0);
                    else if (nm == "acos") push({Op::Acos, 0u, 0.0}, 0);
                    else if (nm == "atan") push({Op::Atan, 0u, 0.0}, 0);
                    else if (nm == "sinh") push({Op::Sinh, 0u, 0.0}, 0);
                    else if (nm == "cosh") push({Op::Cosh, 0u, 0.0}, 0);
                    else if (nm == "tanh") push({Op::Tanh, 0u, 0.0}, 0);
                    else if (nm == "asinh") push({Op::Asinh, 0u, 0.0}, 0);
                    else if (nm == "acosh") push({Op::Acosh, 0u, 0.0}, 0);
                    else if (nm == "atanh") push({Op::Atanh, 0u, 0.0}, 0);
                    else if (nm == "rint") push({Op::Rint, 0u, 0.0}, 0);
                    else if (nm == "floor") push({Op::Floor, 0u, 0.0}, 0);
                    else if (nm == "ceil") push({Op::Ceil, 0u, 0.0}, 0);
                    else if (nm == "min" || nm == "max" || nm == "sum" || nm == "avg") {
                        return true;
                    } else {
                        return false;
                    }
                    return true;
                }
                if ((nm == "min" || nm == "max" || nm == "sum" || nm == "avg") &&
                    !args.empty()) {
                    if (!self(self, args[0])) return false;
                    for (std::size_t i = 1; i < args.size(); ++i) {
                        if (!self(self, args[i])) return false;
                        if (nm == "min") push({Op::Min2, 0u, 0.0}, -1);
                        else if (nm == "max") push({Op::Max2, 0u, 0.0}, -1);
                        else push({Op::Add, 0u, 0.0}, -1);
                    }
                    if (nm == "avg" && args.size() > 1) {
                        push({Op::Const, 0u, 1.0 / static_cast<double>(args.size())}, +1);
                        push({Op::Mul, 0u, 0.0}, -1);
                    }
                    return true;
                }
                std::string lo = nm;
                std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                if (lo == "sat" && args.size() == 3) {
                    if (!self(self, args[0]) || !self(self, args[1]) ||
                        !self(self, args[2])) {
                        return false;
                    }
                    push({Op::Sat3, 0u, 0.0}, -2);
                    return true;
                }
                if (lo == "mm" && args.size() == 4) {
                    if (!self(self, args[0]) || !self(self, args[1]) ||
                        !self(self, args[2]) || !self(self, args[3])) {
                        return false;
                    }
                    push({Op::MM4, 0u, 0.0}, -3);
                    return true;
                }
                if (lo == "hill" && args.size() == 4) {
                    if (!self(self, args[0]) || !self(self, args[1]) ||
                        !self(self, args[2]) || !self(self, args[3])) {
                        return false;
                    }
                    push({Op::Hill4, 0u, 0.0}, -3);
                    return true;
                }
                return false;
            }

            case ast::ExpressionKind::TableFunction:
                return false;
        }
        return false;
    };

    if (!emit(emit, expandedExpr) || curStack != 1 || outProgram.maxStack_ > kMaxVmStack) {
        outProgram.code_.clear();
        outProgram.valid_ = false;
        outProgram.form_ = FastForm::None;
        return false;
    }

    foldConstants(outProgram.code_);

    outProgram.valid_ = true;
    outProgram.form_ = FastForm::Bytecode;
    const auto& c = outProgram.code_;
    if (c.size() == 1 && c[0].op == Op::Const) {
        outProgram.form_ = FastForm::Const;
        outProgram.c0_ = c[0].imm;
    } else if (c.size() == 1 && c[0].op == Op::Obs) {
        outProgram.form_ = FastForm::LinearObs;
        outProgram.obs0_ = c[0].idx;
        outProgram.c0_ = 1.0;
        outProgram.c1_ = 0.0;
    } else if (c.size() == 3 && c[2].op == Op::Mul &&
               ((c[0].op == Op::Const && c[1].op == Op::Obs) ||
                (c[0].op == Op::Obs && c[1].op == Op::Const))) {
        outProgram.form_ = FastForm::LinearObs;
        outProgram.obs0_ = (c[0].op == Op::Obs) ? c[0].idx : c[1].idx;
        outProgram.c0_ = (c[0].op == Op::Const) ? c[0].imm : c[1].imm;
        outProgram.c1_ = 0.0;
    } else if (c.size() == 4 && c[3].op == Op::Mul &&
               ((c[0].op == Op::Const && c[1].op == Op::Obs && c[2].op == Op::Square) ||
                (c[0].op == Op::Obs && c[1].op == Op::Square && c[2].op == Op::Const))) {
        outProgram.form_ = FastForm::SquareObs;
        outProgram.obs0_ = (c[0].op == Op::Obs) ? c[0].idx : c[1].idx;
        outProgram.c0_ = (c[0].op == Op::Const) ? c[0].imm : c[2].imm;
    } else if (c.size() == 5 && c[0].op == Op::Const &&
               c[3].op == Op::Add && c[4].op == Op::Div &&
               ((c[1].op == Op::Const && c[2].op == Op::Obs) ||
                (c[1].op == Op::Obs && c[2].op == Op::Const))) {
        outProgram.form_ = FastForm::InvLinearObs;
        outProgram.c0_ = c[0].imm;
        outProgram.c1_ = (c[1].op == Op::Const) ? c[1].imm : c[2].imm;
        outProgram.obs0_ = (c[1].op == Op::Obs) ? c[1].idx : c[2].idx;
    } else if (c.size() == 9 &&
               c[0].op == Op::Const &&
               c[1].op == Op::Const && c[2].op == Op::Obs && c[3].op == Op::Mul &&
               c[4].op == Op::Const && c[5].op == Op::Obs && c[6].op == Op::Add &&
               c[7].op == Op::Div && c[8].op == Op::Add &&
               c[2].idx == c[5].idx) {
        outProgram.form_ = FastForm::Hill1Obs;
        outProgram.c0_ = c[0].imm;
        outProgram.c1_ = c[1].imm;
        outProgram.c2_ = c[4].imm;
        outProgram.obs0_ = c[2].idx;
    }
    return true;
}

bool SsaFunctionalVm::evalBytecode(
    const double* obs, const double* state, double& out) const noexcept {
    if (!valid_ || code_.empty() || maxStack_ > kMaxVmStack) return false;
    double stk[kMaxVmStack];
    std::size_t sp = 0;
    const Instr* pcPtr = code_.data();
    const std::size_t n = code_.size();
    for (std::size_t pc = 0; pc < n; ++pc) {
        const Instr& ins = pcPtr[pc];
        switch (ins.op) {
            case Op::Const:         stk[sp++] = ins.imm; break;
            case Op::Obs:           stk[sp++] = obs[ins.idx]; break;
            case Op::Species:       stk[sp++] = state[ins.idx]; break;
            case Op::SpeciesOffset: stk[sp++] = std::max(0.0, state[ins.idx] - ins.imm); break;
            case Op::HillActive:    stk[sp++] = (state[ins.idx] > 0.0) ? 1.0 : 0.0; break;
            case Op::Add:           --sp; stk[sp - 1] += stk[sp]; break;
            case Op::Sub:           --sp; stk[sp - 1] -= stk[sp]; break;
            case Op::Mul:           --sp; stk[sp - 1] *= stk[sp]; break;
            case Op::Div:           --sp; stk[sp - 1] /= stk[sp]; break;
            case Op::Mod:           --sp; stk[sp - 1] = std::fmod(stk[sp - 1], stk[sp]); break;
            case Op::Pow:           --sp; stk[sp - 1] = std::pow(stk[sp - 1], stk[sp]); break;
            case Op::Square:        stk[sp - 1] *= stk[sp - 1]; break;
            case Op::Neg:           stk[sp - 1] = -stk[sp - 1]; break;
            case Op::Not: {
                const double v = stk[sp - 1];
                stk[sp - 1] = (v != 0.0 && !std::isnan(v)) ? 0.0 : 1.0;
                break;
            }
            case Op::Eq:  --sp; stk[sp - 1] = (stk[sp - 1] == stk[sp]) ? 1.0 : 0.0; break;
            case Op::Neq: --sp; stk[sp - 1] = (stk[sp - 1] != stk[sp]) ? 1.0 : 0.0; break;
            case Op::Gt:  --sp; stk[sp - 1] = (stk[sp - 1] >  stk[sp]) ? 1.0 : 0.0; break;
            case Op::Ge:  --sp; stk[sp - 1] = (stk[sp - 1] >= stk[sp]) ? 1.0 : 0.0; break;
            case Op::Lt:  --sp; stk[sp - 1] = (stk[sp - 1] <  stk[sp]) ? 1.0 : 0.0; break;
            case Op::Le:  --sp; stk[sp - 1] = (stk[sp - 1] <= stk[sp]) ? 1.0 : 0.0; break;
            case Op::Xor: {
                --sp;
                const bool a = (stk[sp - 1] != 0.0 && !std::isnan(stk[sp - 1]));
                const bool b = (stk[sp] != 0.0 && !std::isnan(stk[sp]));
                stk[sp - 1] = (a != b) ? 1.0 : 0.0;
                break;
            }
            case Op::Exp:   stk[sp - 1] = std::exp(stk[sp - 1]); break;
            case Op::Ln:    stk[sp - 1] = std::log(stk[sp - 1]); break;
            case Op::Log10: stk[sp - 1] = std::log10(stk[sp - 1]); break;
            case Op::Log2:  stk[sp - 1] = std::log2(stk[sp - 1]); break;
            case Op::Sqrt:  stk[sp - 1] = std::sqrt(stk[sp - 1]); break;
            case Op::Abs:   stk[sp - 1] = std::abs(stk[sp - 1]); break;
            case Op::Sin:   stk[sp - 1] = std::sin(stk[sp - 1]); break;
            case Op::Cos:   stk[sp - 1] = std::cos(stk[sp - 1]); break;
            case Op::Tan:   stk[sp - 1] = std::tan(stk[sp - 1]); break;
            case Op::Asin:  stk[sp - 1] = std::asin(stk[sp - 1]); break;
            case Op::Acos:  stk[sp - 1] = std::acos(stk[sp - 1]); break;
            case Op::Atan:  stk[sp - 1] = std::atan(stk[sp - 1]); break;
            case Op::Sinh:  stk[sp - 1] = std::sinh(stk[sp - 1]); break;
            case Op::Cosh:  stk[sp - 1] = std::cosh(stk[sp - 1]); break;
            case Op::Tanh:  stk[sp - 1] = std::tanh(stk[sp - 1]); break;
            case Op::Asinh: stk[sp - 1] = std::asinh(stk[sp - 1]); break;
            case Op::Acosh: stk[sp - 1] = std::acosh(stk[sp - 1]); break;
            case Op::Atanh: stk[sp - 1] = std::atanh(stk[sp - 1]); break;
            case Op::Rint:  stk[sp - 1] = ast::builtins::evaluateRintHalfUp(stk[sp - 1]); break;
            case Op::Floor: stk[sp - 1] = std::floor(stk[sp - 1]); break;
            case Op::Ceil:  stk[sp - 1] = std::ceil(stk[sp - 1]); break;
            case Op::Min2:  --sp; stk[sp - 1] = std::min(stk[sp - 1], stk[sp]); break;
            case Op::Max2:  --sp; stk[sp - 1] = std::max(stk[sp - 1], stk[sp]); break;
            case Op::JumpIfZero: {
                const double v = stk[--sp];
                if (!(v != 0.0 && !std::isnan(v))) {
                    pc = static_cast<std::size_t>(ins.idx) - 1;
                }
                break;
            }
            case Op::Jump:
                pc = static_cast<std::size_t>(ins.idx) - 1;
                break;
            case Op::AndShort: {
                const double v = stk[--sp];
                if (!(v != 0.0 && !std::isnan(v))) {
                    stk[sp++] = 0.0;
                    pc = static_cast<std::size_t>(ins.idx) - 1;
                }
                break;
            }
            case Op::OrShort: {
                const double v = stk[--sp];
                if (v != 0.0 && !std::isnan(v)) {
                    stk[sp++] = 1.0;
                    pc = static_cast<std::size_t>(ins.idx) - 1;
                }
                break;
            }
            case Op::ToBool: {
                const double v = stk[sp - 1];
                stk[sp - 1] = (v != 0.0 && !std::isnan(v)) ? 1.0 : 0.0;
                break;
            }
            case Op::Sat3: {
                sp -= 2;
                stk[sp - 1] = ast::builtins::evaluateSaturation(
                    stk[sp - 1], stk[sp], stk[sp + 1]);
                break;
            }
            case Op::MM4: {
                sp -= 3;
                stk[sp - 1] = ast::builtins::evaluateMichaelisMenten4(
                    stk[sp - 1], stk[sp], stk[sp + 1], stk[sp + 2]);
                break;
            }
            case Op::Hill4: {
                sp -= 3;
                stk[sp - 1] = ast::builtins::evaluateHillRate(
                    stk[sp - 1], stk[sp], stk[sp + 1], stk[sp + 2]);
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1) return false;
    out = stk[0];
    return true;
}

} // namespace bng::engine
