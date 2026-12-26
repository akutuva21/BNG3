#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace BNGcore { class Node; class PatternGraph; }
namespace bng::ast {
class SpeciesGraph;
class SpeciesList;
class RxnList;
struct RateCandidateContext;
}
namespace bng::compile {
class CompiledModel;
class CompiledRule;
struct CompiledRuleDirection;
class BNGcoreLoweringContext;
}

namespace bng::engine {

// Deliberately isolated compatibility boundary around the mature
// ast::ReactionRule expansion kernel. NetworkRulePlan and other compiled-facing
// engine code should not include ast/ReactionRule.hpp directly.
struct LegacyNetworkRuleHooks {
    std::function<bool(std::size_t, const ast::SpeciesGraph&)> reactantFilter;
    std::function<bool(const std::vector<ast::SpeciesGraph>&)> productFilter;
    std::function<std::string(std::size_t, std::size_t, const BNGcore::Node*,
                              const ast::SpeciesGraph&)> localRateFingerprint;
  std::function<std::string(std::size_t, std::size_t, const BNGcore::Node *,
                            const BNGcore::PatternGraph &)>
      productScopeMatchSignature;
  std::function<std::string(const std::vector<ast::SpeciesGraph> &,
                            const std::vector<std::size_t> &)>
      productLocalRateFingerprint;
  std::function<bool(const ast::RateCandidateContext &)> rejectZeroRate;
};

class LegacyNetworkRuleKernel {
public:
    LegacyNetworkRuleKernel(const compile::CompiledRule& rule,
                            const compile::CompiledRuleDirection& direction,
                            const compile::CompiledModel& model,
                            compile::BNGcoreLoweringContext& loweringContext,
                            bool reverseDirection = false);
    ~LegacyNetworkRuleKernel();
    LegacyNetworkRuleKernel(LegacyNetworkRuleKernel&&) noexcept;
    LegacyNetworkRuleKernel& operator=(LegacyNetworkRuleKernel&&) noexcept;
    LegacyNetworkRuleKernel(const LegacyNetworkRuleKernel&) = delete;
    LegacyNetworkRuleKernel& operator=(const LegacyNetworkRuleKernel&) = delete;

    const std::string& name() const noexcept;
    void setHooks(LegacyNetworkRuleHooks hooks);
    void setPreCheckPureBinaryMerge(std::function<bool(std::size_t, std::size_t)> fn);
    void clearPatternMatchCache();
    std::size_t expand(ast::SpeciesList& species,
                       ast::RxnList& reactions,
                       std::size_t currentIteration,
                       const std::function<bool(const ast::SpeciesGraph&)>& productFilter,
                       std::size_t speciesBoundary);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bng::engine
