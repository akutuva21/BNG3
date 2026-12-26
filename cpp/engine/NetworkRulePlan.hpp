#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "compile/CompiledModel.hpp"
#include "compile/PatternLowering.hpp"

namespace bng::ast { class SpeciesGraph; class SpeciesList; class RxnList; }

namespace bng::engine {

struct CompiledModelSchema;
class CompiledSpeciesIndex;

// Backend-specific lowering of one resolved BioNetGen rule direction into the
// mature native network-expansion engine. The semantic input is CompiledRule;
// ast::ReactionRule is retained only as a private execution implementation.
class NetworkRulePlan {
public:
    NetworkRulePlan(const compile::CompiledRule& rule,
                    const compile::CompiledRuleDirection& direction,
                    const compile::CompiledModel& model,
                    compile::BNGcoreLoweringContext& loweringContext,
                    bool reverseDirection = false,
                    bool pruneZeroRates = false,
                    const CompiledModelSchema* sharedSchema = nullptr);
    ~NetworkRulePlan();
    NetworkRulePlan(NetworkRulePlan&&) noexcept;
    NetworkRulePlan& operator=(NetworkRulePlan&&) noexcept;
    NetworkRulePlan(const NetworkRulePlan&) = delete;
    NetworkRulePlan& operator=(const NetworkRulePlan&) = delete;

    const std::string& name() const noexcept;
    // Runtime architecture guard used by compiled-path regressions.
    bool usesLegacyKernel() const noexcept;
    void setPreCheckPureBinaryMerge(std::function<bool(std::size_t, std::size_t)> fn);
    void clearPatternMatchCache();

    std::size_t expand(
        ast::SpeciesList& species,
        ast::RxnList& reactions,
        std::size_t currentIteration,
        const std::function<bool(const ast::SpeciesGraph&)>& productFilter,
        std::size_t speciesBoundary,
        CompiledSpeciesIndex* speciesIndex = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<NetworkRulePlan> lowerNetworkRules(
    const compile::CompiledModel& model,
    compile::BNGcoreLoweringContext& loweringContext,
    bool pruneZeroRates = false,
    const CompiledModelSchema* sharedSchema = nullptr);

} // namespace bng::engine
