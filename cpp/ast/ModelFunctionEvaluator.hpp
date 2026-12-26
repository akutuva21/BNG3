#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "Expression.hpp"

namespace bng::ast {

class Model;

// Evaluates AST expressions with the model's declared user functions. The
// expression parser can represent a user function call as either Function or
// ObservableRef, so the evaluator resolves declared function names explicitly
// and leaves actual observable references to the caller's identifier resolver.
class ModelFunctionEvaluator {
public:
    static constexpr std::size_t kMaxCallDepth = 512;
    static constexpr std::size_t kMaxExpandedNodes = 200000;

    explicit ModelFunctionEvaluator(const ast::Model& model);

    double evaluate(
        const ast::Expression& expression,
        const std::function<double(const std::string&)>& resolveIdentifier,
        double time = 0.0,
        const ast::Expression::DelayedEvaluator& evaluateDelayed = {}) const;

    // Expose the same hygienic argument substitution used by evaluate() to
    // callers that need to inspect a function body's expression tree (for
    // example, collecting method-of-steps delays).
    ast::Expression expandFunctions(const ast::Expression& expression) const;

private:
    const ast::Expression* expandedZeroArgBody(
        const ast::Expression& expression) const;
    bool namesDeclaredFunction(const ast::Expression& expression) const;
    bool needsExpansion(const ast::Expression& expression) const;
    ast::Expression expandFunctionCalls(const ast::Expression& expression) const;

    const ast::Model& model_;
    std::unordered_map<std::string, std::size_t> functionIndex_;
    std::vector<std::optional<ast::Expression>> expandedZeroArgBodies_;
};

} // namespace bng::ast
