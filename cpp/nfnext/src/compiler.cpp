#include "nfnext/compiler.hpp"
#include "nfnext/family_compiler.hpp"
#include "nfnext/function_vm.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace nfnext {

void ModelCompiler::buildDependencies(ModelIR& model) {
    model.dependencies.feature_to_families.clear();
    for (const auto& f : model.rule_families) {
        for (const auto& p : f.predicates) {
            auto& ids = model.dependencies.feature_to_families[encodeFeature(p.molecule_type, p.site, p.kind, p.value)];
            if (std::find(ids.begin(), ids.end(), f.id) == ids.end()) ids.push_back(f.id);
        }
    }
}

bool ModelCompiler::latticeCompatible(const ModelIR& model) noexcept {
    if (model.lattice_length == 0 || model.rule_families.empty()) return false;
    bool has_move = false;
    for (const auto& f : model.rule_families) {
        for (const auto& a : f.actions) {
            switch (a.kind) {
                case ActionKind::MovePosition: has_move = true; break;
                case ActionKind::SetSiteState:
                case ActionKind::Create:
                case ActionKind::Destroy:
                case ActionKind::DestroyComplex:
                    break;
                default:
                    return false;
            }
        }
        for (const auto& p : f.predicates) {
            switch (p.kind) {
                case PredicateKind::PositionEq:
                case PredicateKind::PositionRange:
                case PredicateKind::NeighborFree:
                case PredicateKind::NeighborOccupied:
                case PredicateKind::SiteStateEq:
                    break;
                default:
                    return false;
            }
        }
    }
    return has_move;
}

CompileReport ModelCompiler::compile(ModelIR& model, const CompileOptions& options) const {
    CompileReport report;
    if (options.collapse_indexed_rules) {
        auto result = compileRuleFamilies(model.expanded_rules);
        model.rule_families = std::move(result.families);
        report.family_stats = result.stats;
    } else {
        model.rule_families.clear();
        FamilyId id = 0;
        for (const auto& r : model.expanded_rules) {
            RuleFamilyIR f; f.id = id++; f.name = r.name; f.default_rate = r.rate;
            f.rate_law = r.rate_law;
            f.predicates = r.predicates; f.actions = r.actions;
            f.pattern = r.pattern; f.source_rules.push_back(r.id);
            f.match_once = r.match_once; f.total_rate = r.total_rate;
            f.move_connected = r.move_connected; f.filters = r.filters;
            f.delay_duration = r.delay_duration; f.non_consuming_delay = r.non_consuming_delay;
            model.rule_families.push_back(std::move(f));
        }
        report.family_stats = {model.expanded_rules.size(), model.rule_families.size(), 0, model.rule_families.size()};
    }
    if (options.build_dependency_index) buildDependencies(model);
    report.dependency_features = model.dependencies.feature_to_families.size();
    model.preferred_backend = options.prefer_lattice_when_compatible && latticeCompatible(model)
        ? BackendKind::Lattice : BackendKind::Generic;
    report.selected_backend = model.preferred_backend;
    return report;
}

namespace {

bool resolveBuiltinFunctionId(const std::string& name, std::uint8_t& id) {
    static const char* names[] = {
        "exp", "log", "sqrt", "pow", "sin", "cos", "tan", "abs", "min", "max"
    };
    for (std::uint8_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (name == names[i]) {
            id = i;
            return true;
        }
    }
    return false;
}

class FunctionVmParser {
public:
    static constexpr std::size_t kMaxEvalDepth = 256;
    static constexpr std::size_t kMaxStackDepth = 256;

    FunctionVmParser(const std::string& source, const FunctionEnvironment& environment,
                     function_vm_detail::Bytecode& bytecode,
                     std::vector<ParameterId>& parameter_dependencies,
                     std::vector<ObservableId>& observable_dependencies)
        : source_(source), environment_(environment), bytecode_(bytecode),
          parameter_dependencies_(parameter_dependencies),
          observable_dependencies_(observable_dependencies) {}

    void parse() {
        expression();
        skipSpace();
        if (position_ != source_.size()) fail("unexpected trailing input");
        bytecode_.max_stack = std::max(bytecode_.max_stack, stack_depth_);
    }

private:
    using Op = function_vm_detail::Op;

    struct DepthGuard {
        std::size_t& depth;
        const FunctionVmParser* parser;
        DepthGuard(std::size_t& d, const FunctionVmParser* p) : depth(d), parser(p) {
            if (++depth > kMaxEvalDepth) parser->fail("expression nesting depth exceeds limit");
        }
        ~DepthGuard() { --depth; }
    };

    void skipSpace() {
        while (position_ < source_.size() &&
               std::isspace(static_cast<unsigned char>(source_[position_]))) {
            ++position_;
        }
    }
    bool consume(char value) {
        skipSpace();
        if (position_ < source_.size() && source_[position_] == value) {
            ++position_;
            return true;
        }
        return false;
    }
    bool consumePair(char first, char second) {
        skipSpace();
        if (position_ + 1 >= source_.size() ||
            source_[position_] != first || source_[position_ + 1] != second) {
            return false;
        }
        position_ += 2;
        return true;
    }
    void require(char value) {
        if (!consume(value)) fail(std::string("expected '") + value + "'");
    }
    [[noreturn]] void fail(const std::string& message) const {
        throw FunctionCompileError(message + " at offset " + std::to_string(position_));
    }

    void expression() {
        DepthGuard guard(depth_, this);
        comparison();
        for (;;) {
            if (consumePair('=', '=')) { comparison(); emitBinary(Op::Equal); }
            else if (consumePair('!', '=')) { comparison(); emitBinary(Op::NotEqual); }
            else return;
        }
    }
    void comparison() {
        addSub();
        for (;;) {
            if (consumePair('<', '=')) { addSub(); emitBinary(Op::LessEqual); }
            else if (consumePair('>', '=')) { addSub(); emitBinary(Op::GreaterEqual); }
            else if (consume('<')) { addSub(); emitBinary(Op::Less); }
            else if (consume('>')) { addSub(); emitBinary(Op::Greater); }
            else return;
        }
    }
    void addSub() {
        multiply();
        for (;;) {
            if (consume('+')) { multiply(); emitBinary(Op::Add); }
            else if (consume('-')) { multiply(); emitBinary(Op::Subtract); }
            else return;
        }
    }
    void multiply() {
        unary();
        for (;;) {
            if (consume('*')) { unary(); emitBinary(Op::Multiply); }
            else if (consume('/')) { unary(); emitBinary(Op::Divide); }
            else return;
        }
    }
    void unary() {
        if (consume('+')) { DepthGuard guard(depth_, this); unary(); return; }
        if (consume('-')) { DepthGuard guard(depth_, this); unary(); emitUnary(Op::Negate); return; }
        power();
    }
    void power() {
        primary();
        if (consume('^')) { DepthGuard guard(depth_, this); unary(); emitBinary(Op::Power); }
    }
    void conditional() {
        const auto incomingDepth = stack_depth_;
        expression();
        require(',');
        const auto jumpToElse = bytecode_.code.size();
        bytecode_.code.push_back({Op::JumpIfZero});
        stack_depth_ = incomingDepth;
        expression();
        require(',');
        const auto jumpToEnd = bytecode_.code.size();
        bytecode_.code.push_back({Op::Jump});
        bytecode_.code[jumpToElse].jump_target = bytecode_.code.size();
        stack_depth_ = incomingDepth;
        expression();
        require(')');
        bytecode_.code[jumpToEnd].jump_target = bytecode_.code.size();
    }
    void primary() {
        skipSpace();
        if (consume('(')) {
            expression();
            require(')');
            return;
        }
        if (position_ >= source_.size()) fail("expected expression");
        const char first = source_[position_];
        if (std::isdigit(static_cast<unsigned char>(first)) || first == '.') {
            const char* begin = source_.c_str() + position_;
            char* end = nullptr;
            const double value = std::strtod(begin, &end);
            if (end == begin) fail("invalid number");
            position_ += static_cast<std::size_t>(end - begin);
            bytecode_.code.push_back({Op::Constant, value});
            pushStack();
            return;
        }
        if (!std::isalpha(static_cast<unsigned char>(first)) && first != '_')
            fail("expected number, symbol, or parenthesized expression");
        const auto begin = position_++;
        while (position_ < source_.size() &&
               (std::isalnum(static_cast<unsigned char>(source_[position_])) ||
                source_[position_] == '_')) {
            ++position_;
        }
        const std::string name = source_.substr(begin, position_ - begin);
        if (consume('(')) {
            if (name == "if") {
                conditional();
                return;
            }
            std::uint8_t function_id = 0;
            if (!resolveBuiltinFunctionId(name, function_id)) {
                fail("unknown function: " + name);
            }
            std::uint8_t argc = 0;
            skipSpace();
            if (!consume(')')) {
                for (;;) {
                    expression();
                    if (argc == std::numeric_limits<std::uint8_t>::max()) {
                        fail("too many function arguments");
                    }
                    ++argc;
                    if (consume(')')) break;
                    require(',');
                }
            }
            const bool valid_arity = (function_id <= 2 && argc == 1) ||
                                     (function_id == 3 && argc == 2) ||
                                     (function_id >= 4 && function_id <= 7 && argc == 1) ||
                                     (function_id >= 8 && argc == 2);
            if (!valid_arity) fail("wrong number of function arguments: " + name);
            bytecode_.code.push_back({Op::Function, 0.0, function_id, argc});
            stack_depth_ -= argc;
            pushStack();
            return;
        }
        if (!environment_.has(name)) throw FunctionCompileError("unknown function symbol: " + name);
        const std::uint32_t symSlot = environment_.slotFor(name);
        bytecode_.code.push_back({Op::Symbol, 0.0, 0, 0, symSlot, name, 0});
        const auto* parameter = environment_.parameterBinding(name);
        if (parameter != nullptr) {
            if (std::find(parameter_dependencies_.begin(), parameter_dependencies_.end(),
                          parameter->id) == parameter_dependencies_.end()) {
                parameter_dependencies_.push_back(parameter->id);
            }
        } else {
            const auto* observable = environment_.observableBinding(name);
            if (observable != nullptr &&
                std::find(observable_dependencies_.begin(), observable_dependencies_.end(),
                          observable->id) == observable_dependencies_.end()) {
                observable_dependencies_.push_back(observable->id);
            }
        }
        pushStack();
    }
    void pushStack() {
        ++stack_depth_;
        if (stack_depth_ > kMaxStackDepth) fail("expression stack depth exceeds limit");
        bytecode_.max_stack = std::max(bytecode_.max_stack, stack_depth_);
    }
    void emitUnary(Op op) { bytecode_.code.push_back({op}); }
    void emitBinary(Op op) {
        if (stack_depth_ < 2) fail("operator stack underflow");
        --stack_depth_;
        bytecode_.code.push_back({op});
    }

    const std::string& source_;
    const FunctionEnvironment& environment_;
    function_vm_detail::Bytecode& bytecode_;
    std::vector<ParameterId>& parameter_dependencies_;
    std::vector<ObservableId>& observable_dependencies_;
    std::size_t position_{0};
    std::size_t stack_depth_{0};
    std::size_t depth_{0};
};

} // namespace

CompiledFunction FunctionCompiler::compile(const std::string& source,
                                           const FunctionEnvironment& environment) const {
    auto code = std::make_shared<function_vm_detail::Bytecode>();
    std::vector<ParameterId> parameters;
    std::vector<ObservableId> observables;
    FunctionVmParser parser(source, environment, *code, parameters, observables);
    parser.parse();
    return CompiledFunction(std::move(code), options_, std::move(parameters),
                            std::move(observables), environment.layoutId());
}

} // namespace nfnext
