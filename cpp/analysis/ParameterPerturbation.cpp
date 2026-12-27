#include "analysis/ParameterPerturbation.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "ast/Model.hpp"
#include "compile/CompiledModel.hpp"
#include "engine/NetworkGenerator.hpp"

namespace bng::analysis {

void setTrialParameter(ast::Model& model, const std::string& name, double value) {
    const auto& original = model.getParameters().get(name);
    ast::Parameter trial(name, ast::Expression::number(value));
    if (original.hasUnit()) trial.setUnit(*original.getUnit(), original.getUnitName());
    model.getParameters().add(std::move(trial));
}

engine::GeneratedNetwork cloneNetworkWithRefreshedSeeds(
    const ast::Model& model, const engine::GeneratedNetwork& network) {
    auto copy = network;
    copy.resetSimulationSession();
    const compile::CompiledModel compiled(model);
    const auto& seeds = compiled.seeds();
    if (seeds.size() != copy.seedSpeciesIndices.size()) {
        throw std::runtime_error("Parameter perturbation requires a complete seed mapping");
    }
    for (const auto idx : copy.seedSpeciesIndices) {
        if (idx >= copy.species.size()) throw std::runtime_error("Invalid seed species index");
        copy.species.get(idx).setAmount(0.0);
    }
    for (std::size_t k = 0; k < seeds.size(); ++k) {
        auto& species = copy.species.get(copy.seedSpeciesIndices[k]);
        if (!seeds[k].evaluatedAmount) throw std::runtime_error("Unevaluable trial seed amount");
        const double amount = species.getAmount() +
            engine::NetworkGenerator::normalizeSeedAmount(compiled, seeds[k]);
        if (!std::isfinite(amount)) throw std::runtime_error("Non-finite trial seed amount");
        species.setAmount(amount);
    }
    return copy;
}

} // namespace bng::analysis
