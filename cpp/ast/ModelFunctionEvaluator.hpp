#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "Model.hpp"

namespace bng::ast {

// Evaluates AST expressions with the model's declared user functions. The
// expression parser can represent a user function call as either Function or
// ObservableRef, so the evaluator resolves declared function names explicitly
// and leaves actual observable references to the caller's identifier resolver.
class ModelFunctionEvaluator {
public:
    static constexpr std::size_t kMaxCallDepth = 512;
    static constexpr std::size_t kMaxExpandedNodes = 200000;

    explicit ModelFunctionEvaluator(const ast::Model& model) : model_(model) {
        const auto& functions = model_.getFunctions();
        functionIndex_.reserve(functions.size());
        for (std::size_t index = 0; index < functions.size(); ++index) {
            functionIndex_.emplace(functions[index].getName(), index);
        }
        // A call to a zero-argument function expands to exactly its fully
        // inlined body, which is immutable for the life of the model.  Pay
        // that allocation once here instead of rebuilding the same tree on
        // every derivative/output evaluation.  Bodies that cannot be expanded
        // (for example a recursive declaration) stay empty so the error is
        // still raised at evaluation time, exactly as before.
        expandedZeroArgBodies_.resize(functions.size());
        for (std::size_t index = 0; index < functions.size(); ++index) {
            if (!functions[index].getArgs().empty()) continue;
            try {
                expandedZeroArgBodies_[index] =
                    expandFunctionCalls(functions[index].getExpression());
            } catch (const std::exception&) {
                // Fall back to the evaluating-time expansion path.
            }
        }
    }

    double evaluate(
        const ast::Expression& expression,
        const std::function<double(const std::string&)>& resolveIdentifier,
        double time = 0.0,
        const ast::Expression::DelayedEvaluator& evaluateDelayed = {}) const {
        // A whole expression that is a zero-argument function call can be
        // evaluated through its precomputed expansion.  When that expansion
        // no longer names any declared function (the normal case) it can go
        // straight to the identifier resolver, avoiding both the tree rebuild
        // and the user-function machinery.
        if (const auto* expanded = expandedZeroArgBody(expression);
            expanded != nullptr && !namesDeclaredFunction(*expanded)) {
            return expanded->evaluateWithFunctions(
                resolveIdentifier, time, ast::Expression::FunctionResolver(),
                ast::Expression::FunctionPredicate(), evaluateDelayed);
        }
        // Expanding rebuilds the whole expression tree.  The overwhelmingly
        // common case is a rate/function body that names no user function, so
        // skip the rebuild when there is nothing to substitute.  The tree is
        // immutable during evaluation, which makes this check exact: the
        // predicate mirrors every rewrite expandFunctionCalls performs.
        if (!needsExpansion(expression)) {
            return expression.evaluateWithFunctions(
                resolveIdentifier, time, ast::Expression::FunctionResolver(),
                ast::Expression::FunctionPredicate(), evaluateDelayed);
        }
        const auto expandedExpression = expandFunctions(expression);
        std::vector<std::size_t> callStack;
        std::size_t evalCalls = 0;
        ast::Expression::FunctionResolver resolveFunction;
        const ast::Expression::FunctionPredicate isUserFunction =
            [this](const std::string& name) {
                return functionIndex_.find(name) != functionIndex_.end();
            };

        std::function<double(const std::string&)> resolveSymbol;
        resolveFunction = [&](const std::string& name,
                              const std::vector<double>& arguments) -> double {
            if (callStack.size() >= kMaxCallDepth) {
                throw std::runtime_error(
                    "Maximum function call depth (" +
                    std::to_string(kMaxCallDepth) + ") exceeded at '" + name + "'");
            }
            if (++evalCalls > kMaxExpandedNodes) {
                throw std::runtime_error(
                    "Maximum function evaluation budget (" +
                    std::to_string(kMaxExpandedNodes) + ") exceeded");
            }
            const auto index = functionIndex_.find(name);
            if (index == functionIndex_.end()) {
                if (arguments.empty()) return resolveIdentifier(name);
                throw std::runtime_error("Unknown function '" + name + "'");
            }

            const auto functionIndex = index->second;
            const auto& function = model_.getFunctions()[functionIndex];
            if (arguments.size() != function.getArgs().size()) {
                throw std::runtime_error(
                    "Function '" + name + "' expects " +
                    std::to_string(function.getArgs().size()) + " arguments, got " +
                    std::to_string(arguments.size()));
            }
            if (std::find(callStack.begin(), callStack.end(), functionIndex) !=
                callStack.end()) {
                throw std::runtime_error(
                    "Recursive function dependency at '" + name + "'");
            }

            std::unordered_map<std::string, double> localArguments;
            localArguments.reserve(arguments.size());
            for (std::size_t argument = 0; argument < arguments.size(); ++argument) {
                localArguments.emplace(function.getArgs()[argument],
                                       arguments[argument]);
            }

            const auto resolveLocalIdentifier = [&](const std::string& symbol) {
                const auto local = localArguments.find(symbol);
                if (local != localArguments.end()) return local->second;
                return resolveSymbol(symbol);
            };

            callStack.push_back(functionIndex);
            try {
                const double result = function.getExpression().evaluateWithFunctions(
                    resolveLocalIdentifier, time, resolveFunction, isUserFunction,
                    evaluateDelayed);
                callStack.pop_back();
                return result;
            } catch (...) {
                callStack.pop_back();
                throw;
            }
        };
        resolveSymbol = [&](const std::string& name) -> double {
            if (!model_.getParameters().contains(name)) {
                const auto index = functionIndex_.find(name);
                if (index != functionIndex_.end()) {
                    const auto& function = model_.getFunctions()[index->second];
                    if (!function.getArgs().empty()) {
                        throw std::runtime_error(
                            "Function '" + name + "' requires " +
                            std::to_string(function.getArgs().size()) + " arguments");
                    }
                    return resolveFunction(name, {});
                }
            }
            return resolveIdentifier(name);
        };

        return expandedExpression.evaluateWithFunctions(
            resolveSymbol, time, resolveFunction, isUserFunction, evaluateDelayed);
    }

    // Expose the same hygienic argument substitution used by evaluate() to
    // callers that need to inspect a function body's expression tree (for
    // example, collecting method-of-steps delays).
    ast::Expression expandFunctions(const ast::Expression& expression) const {
        return expandFunctionCalls(expression);
    }

private:
    // The precomputed expansion of a call to the declared zero-argument
    // function named by `expression`, or nullptr when this is not such a call
    // (or the body expansion failed).
    const ast::Expression* expandedZeroArgBody(
        const ast::Expression& expression) const {
        const auto kind = expression.kind();
        if (kind != ast::ExpressionKind::Function &&
            kind != ast::ExpressionKind::ObservableRef &&
            kind != ast::ExpressionKind::Identifier) {
            return nullptr;
        }
        if (kind == ast::ExpressionKind::Identifier &&
            model_.getParameters().contains(expression.name())) {
            return nullptr;
        }
        if (!expression.args().empty()) return nullptr;
        const auto declared = functionIndex_.find(expression.name());
        if (declared == functionIndex_.end()) return nullptr;
        const auto& cached = expandedZeroArgBodies_[declared->second];
        return cached.has_value() ? &*cached : nullptr;
    }

    // True when the tree still names a declared function after expansion.
    // A fully expanded tree normally names none; the remaining false positive
    // is an invalid bare identifier naming an argument-taking function, which
    // must keep going through the user-function resolver so it raises the
    // same arity diagnostic instead of being read as a parameter.
    bool namesDeclaredFunction(const ast::Expression& expression) const {
        if (functionIndex_.find(expression.name()) != functionIndex_.end()) {
            if (expression.kind() != ast::ExpressionKind::Identifier ||
                !model_.getParameters().contains(expression.name())) {
                return true;
            }
        }
        for (const auto& child : expression.args()) {
            if (namesDeclaredFunction(child)) return true;
        }
        return false;
    }

    // True when expandFunctionCalls would rewrite this tree: a declared
    // function is called (either as Function/ObservableRef, or as a bare
    // identifier naming a zero-argument function that does not collide with a
    // declared parameter), or one of its arguments contains such a call.
    // Keep this in lockstep with expandFunctionCalls.
    bool needsExpansion(const ast::Expression& expression) const {
        const auto declared = functionIndex_.find(expression.name());
        if (declared != functionIndex_.end()) {
            if (expression.kind() == ast::ExpressionKind::Function ||
                expression.kind() == ast::ExpressionKind::ObservableRef) {
                return true;
            }
            if (expression.kind() == ast::ExpressionKind::Identifier &&
                !model_.getParameters().contains(expression.name()) &&
                model_.getFunctions()[declared->second].getArgs().empty()) {
                return true;
            }
        }
        for (const auto& child : expression.args()) {
            if (needsExpansion(child)) return true;
        }
        return false;
    }

    ast::Expression expandFunctionCalls(const ast::Expression& expression) const {
        std::vector<std::size_t> callStack;
        std::unordered_map<std::string, ast::Expression> locals;
        std::size_t expandedNodes = 0;
        std::function<ast::Expression(const ast::Expression&, std::size_t)> expand;
        expand = [&](const ast::Expression& current, std::size_t depth) -> ast::Expression {
            if (depth > kMaxCallDepth || callStack.size() > kMaxCallDepth) {
                throw std::runtime_error(
                    "Maximum function expansion depth (" +
                    std::to_string(kMaxCallDepth) + ") exceeded");
            }
            if (++expandedNodes > kMaxExpandedNodes) {
                throw std::runtime_error(
                    "Maximum function expansion size (" +
                    std::to_string(kMaxExpandedNodes) + ") exceeded");
            }
            const auto function = functionIndex_.find(current.name());
            if ((current.kind() == ast::ExpressionKind::Function ||
                 current.kind() == ast::ExpressionKind::ObservableRef) &&
                function != functionIndex_.end()) {
                const auto index = function->second;
                const auto& declaration = model_.getFunctions()[index];
                if (std::find(callStack.begin(), callStack.end(), index) !=
                    callStack.end()) {
                    throw std::runtime_error(
                        "Recursive function dependency at '" + current.name() + "'");
                }
                if (current.args().size() != declaration.getArgs().size()) {
                    throw std::runtime_error(
                        "Function '" + current.name() + "' expects " +
                        std::to_string(declaration.getArgs().size()) +
                        " arguments, got " + std::to_string(current.args().size()));
                }
                // Expand all call arguments in the caller's environment FIRST
                // into a fresh callee scope so arguments never capture earlier
                // formal parameters and caller locals never leak into the callee.
                std::unordered_map<std::string, ast::Expression> calleeLocals;
                calleeLocals.reserve(current.args().size());
                for (std::size_t i = 0; i < current.args().size(); ++i) {
                    calleeLocals.insert_or_assign(declaration.getArgs()[i],
                                                  expand(current.args()[i], depth + 1));
                }
                auto savedLocals = std::move(locals);
                locals = std::move(calleeLocals);
                callStack.push_back(index);
                try {
                    auto expandedBody = expand(declaration.getExpression(), depth + 1);
                    callStack.pop_back();
                    locals = std::move(savedLocals);
                    return expandedBody;
                } catch (...) {
                    callStack.pop_back();
                    locals = std::move(savedLocals);
                    throw;
                }
            }
            if (current.kind() == ast::ExpressionKind::Identifier) {
                const auto local = locals.find(current.name());
                if (local != locals.end()) return local->second;
                if (!model_.getParameters().contains(current.name())) {
                    const auto zeroArgFunction = functionIndex_.find(current.name());
                    if (zeroArgFunction != functionIndex_.end() &&
                        model_.getFunctions()[zeroArgFunction->second].getArgs().empty()) {
                        const auto index = zeroArgFunction->second;
                        if (std::find(callStack.begin(), callStack.end(), index) !=
                            callStack.end()) {
                            throw std::runtime_error(
                                "Recursive function dependency at '" + current.name() + "'");
                        }
                        auto savedLocals = std::move(locals);
                        locals.clear();
                        callStack.push_back(index);
                        try {
                            auto body = expand(model_.getFunctions()[index].getExpression(), depth + 1);
                            callStack.pop_back();
                            locals = std::move(savedLocals);
                            return body;
                        } catch (...) {
                            callStack.pop_back();
                            locals = std::move(savedLocals);
                            throw;
                        }
                    }
                }
                return current;
            }
            const auto& args = current.args();
            switch (current.kind()) {
            case ast::ExpressionKind::Number:
            case ast::ExpressionKind::Identifier:
                return current;
            case ast::ExpressionKind::Unary:
                return ast::Expression::unary(current.name(), expand(args.front(), depth + 1));
            case ast::ExpressionKind::Binary:
                return ast::Expression::binary(
                    current.name(), expand(args[0], depth + 1), expand(args[1], depth + 1));
            case ast::ExpressionKind::Function: {
                std::vector<ast::Expression> expanded;
                expanded.reserve(args.size());
                for (const auto& arg : args) expanded.push_back(expand(arg, depth + 1));
                return ast::Expression::function(current.name(), std::move(expanded));
            }
            case ast::ExpressionKind::ObservableRef: {
                std::vector<ast::Expression> expanded;
                expanded.reserve(args.size());
                for (const auto& arg : args) expanded.push_back(expand(arg, depth + 1));
                return ast::Expression::observableRef(current.name(), std::move(expanded));
            }
            case ast::ExpressionKind::TableFunction:
                return ast::Expression::tableFunction(
                    current.tableXValues(), current.tableYValues(),
                    current.tableFilePath(), expand(args.front(), depth + 1),
                    current.tableMethod());
            }
            throw std::runtime_error("Unsupported expression kind while expanding functions");
        };
        return expand(expression, 0);
    }

    const ast::Model& model_;
    std::unordered_map<std::string, std::size_t> functionIndex_;
    std::vector<std::optional<ast::Expression>> expandedZeroArgBodies_;
};

} // namespace bng::ast
