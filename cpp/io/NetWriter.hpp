#pragma once

#include <filesystem>
#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ast/Expression.hpp"
#include "ast/Model.hpp"

namespace bng::compile {
class CompiledModel;
} // namespace bng::compile

namespace bng::engine {
struct GeneratedNetwork;
class ObservableProjection;
} // namespace bng::engine

namespace bng::io {

struct DerivedRateInfo {
    std::string paramName;
    std::string expression;
    ast::Expression exprTree;
    bool reverseDirection = false;
    bool asFunction = false;  // true if should be written as function (references observables)
    bool isLocalFunction =
      false; // true if this is a per-species local function rate
  bool isPerReactionLocalFunction = false;  // true if this is a per-species local function rate
    bool isPerReactionArrhenius = false;  // true for energy-pattern per-reaction rates
    // Per-species rate parameters for local function rules:
    // maps reactant species index -> (param name, numeric value)
    std::unordered_map<std::size_t, std::pair<std::string, double>> perSpeciesRates{};
    // Per-reaction rate parameters for Arrhenius energy-pattern rules:
    // maps reaction index -> (parameter name, numeric value)
    std::unordered_map<std::size_t, std::pair<std::string, double>> perReactionRates{};
    // Symbolic expressions for static per-reaction Arrhenius rate parameters:
    // maps reaction index -> (parameter name, symbolic expression)
    std::unordered_map<std::size_t, std::pair<std::string, ast::Expression>> perReactionRateExpressions{};
    // Time-dependent scoped rates remain no-argument functions evaluated by
    // the simulation clock instead of being folded to per-reaction numbers.
    std::unordered_map<std::size_t,
                       std::pair<std::string, ast::Expression>>
        perReactionRateFunctions{};
    // Runtime-only constants for scoped-rate functions whose clock-bearing
    // branches are unreachable after substituting per-reaction scope counts.
    // The symbolic functions above remain unchanged for .net serialization.
    std::unordered_map<std::size_t, double> perReactionRuntimeRateConstants{};
};

struct NetWriterOptions {
    bool evaluateExpressions = true;
    // Optional precompiled model matching `model` to avoid rebuilding CompiledModel.
    const compile::CompiledModel* precompiled = nullptr;
};

class NetWriter {
public:
    static void write(const std::filesystem::path& outputPath, ast::Model& model, const engine::GeneratedNetwork& network);
    static void write(const std::filesystem::path& outputPath, ast::Model& model, const engine::GeneratedNetwork& network, const NetWriterOptions& opts);
    static void write(std::ostream& out, ast::Model& model, const engine::GeneratedNetwork& network);
    static void write(std::ostream& out, ast::Model& model, const engine::GeneratedNetwork& network, const NetWriterOptions& opts);
    static std::string writeToString(ast::Model& model, const engine::GeneratedNetwork& network);
    static std::string writeToString(ast::Model& model, const engine::GeneratedNetwork& network, const NetWriterOptions& opts);
    static std::unordered_map<std::string, DerivedRateInfo> buildDerivedRateParams(
        const ast::Model& model,
        const engine::GeneratedNetwork& network);
    static std::unordered_map<std::string, DerivedRateInfo> buildDerivedRateParams(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const compile::CompiledModel& compiledModel,
        const engine::ObservableProjection& observableProjection);
    static std::optional<double> computeUnitConversionFactor(
        const ast::Rxn& reaction,
        const ast::Model& model,
        const engine::GeneratedNetwork& network);
    static bool isDynamicCompartment(
        const ast::Compartment& compartment,
        const ast::Model& model);
    static std::optional<ast::Expression> dynamicUnitConversionExpression(
        const ast::Rxn& reaction,
        const ast::Model& model,
        const engine::GeneratedNetwork& network);
};

namespace detail {

std::string toLowerAscii(std::string s);

ast::Expression inlineModelFunctions(
    const ast::Expression& expr,
    const std::vector<ast::Function>& functions,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    int depth = 0);

std::optional<ast::Expression> parseRateLawExpression(
    const std::string& rawRate,
    double& leadingFactor);

ast::Expression expandTopLevelRateExpression(
    const ast::Expression& rawExpr,
    const ast::Rxn& rxn,
    const std::vector<ast::Function>& functions,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    bool& consumedReactants);

struct ParticleReactionSpec {
    bool skip = false;
    std::vector<std::size_t> reactants;
    std::vector<std::size_t> products;
    std::string rateText;
};

ParticleReactionSpec lowerParticleReaction(
    const ast::Rxn& rxn,
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    std::optional<double> unitFactor,
    const std::string& formatName);

struct AffineTimeCounter {
    ast::Expression slope;
    ast::Expression offset;
    bool hasTime = false;
};

std::optional<AffineTimeCounter> tryExtractAffineTimeCounter(
    const ast::Expression& counterExpr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::unordered_set<std::string>& timeDependentParams);

std::vector<double> collectStepJumpKnots(
    const std::vector<double>& xs,
    const std::vector<double>& ys);

} // namespace detail

} // namespace bng::io
