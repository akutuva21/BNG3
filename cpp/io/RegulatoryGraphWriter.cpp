#include "RegulatoryGraphWriter.hpp"
#include "engine/NetworkGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "compile/Document.hpp"
#include "engine/ObservableProjection.hpp"
#include "io/JsonUtils.hpp"


namespace bng::io {

RegulatoryGraphWriter::RegulatoryGraph RegulatoryGraphWriter::build(
    const compile::CompiledModel& model, const engine::GeneratedNetwork& network) {

    RegulatoryGraph graph;

    // Collect unique rule names from reactions
    std::map<std::string, std::size_t> ruleNameToIndex;
    for (const auto& rxn : network.reactions.all()) {
        const std::string& ruleName = rxn.getOriginRuleName();
        std::string name = ruleName.empty() ? rxn.getLabel() : ruleName;
        if (ruleNameToIndex.find(name) == ruleNameToIndex.end()) {
            ruleNameToIndex[name] = graph.ruleNames.size();
            graph.ruleNames.push_back(name);
        }
    }

    // Project observables from the already-resolved semantic model. Patterns
    // are lowered once and shared across every species rather than reparsed.
    engine::ObservableProjection projection(model);
    for (std::size_t o = 0; o < projection.size(); ++o)
        graph.observableNames.push_back(projection.name(o));

    const std::size_t nSpecies = network.species.size();
    std::vector<std::vector<std::pair<std::size_t, int>>> speciesObsWeights(nSpecies);
    for (std::size_t s = 0; s < nSpecies; ++s) {
        const auto& species = network.species.get(s);
        const auto weights = projection.weights(
            species.getSpeciesGraph().getGraph(), species.getCompartment());
        auto& spWeights = speciesObsWeights[s];
        for (std::size_t o = 0; o < weights.size(); ++o) {
            if (weights[o] != 0) spWeights.emplace_back(o, weights[o]);
        }
    }

    // For each reaction, compute stoichiometry: how each species changes
    // Then determine how each rule affects each observable
    // ruleObsEffect[ruleIndex][obsIndex] = net effect sign
    std::map<std::size_t, std::map<std::size_t, int>> ruleObsEffect;

    for (const auto& rxn : network.reactions.all()) {
        const std::string& ruleName = rxn.getOriginRuleName();
        std::string name = ruleName.empty() ? rxn.getLabel() : ruleName;
        std::size_t ruleIdx = ruleNameToIndex[name];

        // Compute per-species stoichiometry for this reaction
        std::map<std::size_t, int> speciesDelta;
        for (const auto idx : rxn.getReactants()) {
            speciesDelta[idx] -= 1;
        }
        for (const auto idx : rxn.getProducts()) {
            speciesDelta[idx] += 1;
        }

        // Accumulate net effect per observable directly over non-zero species weights
        auto& ruleEffects = ruleObsEffect[ruleIdx];
        for (const auto& [specIdx, delta] : speciesDelta) {
            if (delta == 0 || specIdx >= nSpecies) continue;
            for (const auto& [obsIdx, weight] : speciesObsWeights[specIdx]) {
                ruleEffects[obsIdx] += delta * weight;
            }
        }
    }

    // Convert to edges
    for (const auto& [ruleIdx, obsMap] : ruleObsEffect) {
        for (const auto& [obsIdx, effect] : obsMap) {
            if (effect != 0) {
                RegulatoryGraph::Edge edge;
                edge.ruleIndex = ruleIdx;
                edge.observableIndex = obsIdx;
                edge.effect = (effect > 0) ? 1 : -1;
                graph.edges.push_back(edge);
            }
        }
    }

    return graph;
}

RegulatoryGraphWriter::RegulatoryGraph RegulatoryGraphWriter::build(
    const ast::Model& model, const engine::GeneratedNetwork& network) {
    compile::Document document(model);
    if (!document.valid())
        throw std::runtime_error("cannot build regulatory graph from invalid compiled model");
    return build(document.model(), network);
}

std::string RegulatoryGraphWriter::toGML(const RegulatoryGraph& graph) {
    const std::size_t nRules = graph.ruleNames.size();
    const std::size_t nObs = graph.observableNames.size();
    std::string gml;
    gml.reserve(64 + (nRules + nObs) * 165 + graph.edges.size() * 155);
    gml.append("graph [\n  directed 1\n");

    // Rule nodes (IDs 0 .. nRules-1)
    for (std::size_t i = 0; i < nRules; ++i) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, i);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, graph.ruleNames[i]);
        gml.append("\"\n    isGroup 0\n    type \"rule\"\n    graphics [\n      type \"roundrectangle\"\n      fill \"#FFCC00\"\n    ]\n  ]\n");
    }

    // Observable nodes (IDs nRules .. nRules+nObs-1)
    for (std::size_t i = 0; i < nObs; ++i) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, nRules + i);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, graph.observableNames[i]);
        gml.append("\"\n    isGroup 0\n    type \"observable\"\n    graphics [\n      type \"ellipse\"\n      fill \"#99CCFF\"\n    ]\n  ]\n");
    }

    // Edges
    for (const auto& edge : graph.edges) {
        gml.append("  edge [\n    source ");
        detail::appendInt(gml, edge.ruleIndex);
        gml.append("\n    target ");
        detail::appendInt(gml, nRules + edge.observableIndex);
        if (edge.effect > 0) {
            gml.append("\n    label \"activating\"\n    graphics [\n      fill \"#00CC00\"\n      targetArrow \"standard\"\n    ]\n  ]\n");
        } else {
            gml.append("\n    label \"inhibiting\"\n    graphics [\n      fill \"#CC0000\"\n      targetArrow \"t_shape\"\n    ]\n  ]\n");
        }
    }

    gml.append("]\n");
    return gml;
}

std::string RegulatoryGraphWriter::toJSON(const RegulatoryGraph& graph) {
    std::string json;
    json.reserve(160 + (graph.ruleNames.size() + graph.observableNames.size()) * 96 +
                 graph.edges.size() * 140);
    json.append("{\n  \"directed\": true,\n  \"ruleNames\": [");
    for (std::size_t i = 0; i < graph.ruleNames.size(); ++i) {
        if (i > 0) json.append(", ", 2);
        json.push_back('"');
        detail::appendJsonEscaped(json, graph.ruleNames[i]);
        json.push_back('"');
    }
    json.append("],\n  \"observableNames\": [");
    for (std::size_t i = 0; i < graph.observableNames.size(); ++i) {
        if (i > 0) json.append(", ", 2);
        json.push_back('"');
        detail::appendJsonEscaped(json, graph.observableNames[i]);
        json.push_back('"');
    }
    json.append("],\n  \"nodes\": [\n");
    bool first = true;
    for (std::size_t i = 0; i < graph.ruleNames.size(); ++i) {
        if (!first) json.append(",\n", 2);
        first = false;
        json.append("    {\"id\": \"rule_");
        detail::appendInt(json, i);
        json.append("\", \"index\": ");
        detail::appendInt(json, i);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, graph.ruleNames[i]);
        json.append("\", \"type\": \"rule\"}");
    }
    for (std::size_t i = 0; i < graph.observableNames.size(); ++i) {
        if (!first) json.append(",\n", 2);
        first = false;
        json.append("    {\"id\": \"obs_");
        detail::appendInt(json, i);
        json.append("\", \"index\": ");
        detail::appendInt(json, i);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, graph.observableNames[i]);
        json.append("\", \"type\": \"observable\"}");
    }
    json.append("\n  ],\n  \"edges\": [\n");
    for (std::size_t i = 0; i < graph.edges.size(); ++i) {
        const auto& edge = graph.edges[i];
        const char* effectLabel = edge.effect > 0 ? "activating" : (edge.effect < 0 ? "inhibiting" : "ambiguous");
        if (i > 0) json.append(",\n", 2);
        json.append("    {\"source\": \"rule_");
        detail::appendInt(json, edge.ruleIndex);
        json.append("\", \"target\": \"obs_");
        detail::appendInt(json, edge.observableIndex);
        json.append("\", \"ruleIndex\": ");
        detail::appendInt(json, edge.ruleIndex);
        json.append(", \"observableIndex\": ");
        detail::appendInt(json, edge.observableIndex);
        json.append(", \"effect\": ");
        detail::appendInt(json, edge.effect);
        json.append(", \"label\": \"");
        json.append(effectLabel);
        json.append("\"}");
    }
    json.append("\n  ]\n}\n");
    return json;
}

} // namespace bng::io
