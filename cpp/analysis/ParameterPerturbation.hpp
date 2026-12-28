#pragma once

#include <string>

namespace bng::ast { class Model; }
namespace bng::engine { struct GeneratedNetwork; }

namespace bng::analysis {

void setTrialParameter(ast::Model& model, const std::string& name, double value);

// Keep the generated topology, but apply exactly the seed normalization and
// isomorphic-species accumulation used during native network generation.
engine::GeneratedNetwork cloneNetworkWithRefreshedSeeds(
    const ast::Model& model, const engine::GeneratedNetwork& network);

} // namespace bng::analysis
