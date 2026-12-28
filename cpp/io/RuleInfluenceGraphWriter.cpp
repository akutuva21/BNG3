#include "RuleInfluenceGraphWriter.hpp"
#include "engine/NetworkGenerator.hpp"
#include "io/JsonUtils.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace bng::io {

RuleInfluenceGraphWriter::RuleInfluenceGraph RuleInfluenceGraphWriter::build(
    const engine::GeneratedNetwork& network) {

    RuleInfluenceGraph graph;
    const auto& rxns = network.reactions.all();
    const std::size_t nSpecies = network.species.size();

    // Single pass: map unique rule names -> index and collect produced/consumed species.
    std::unordered_map<std::string, std::size_t> ruleNameToIndex;
    ruleNameToIndex.reserve(rxns.size());
    std::vector<std::vector<std::size_t>> ruleProduces;
    std::vector<std::vector<std::size_t>> speciesConsumers(nSpecies);

    for (const auto& rxn : rxns) {
        const std::string& ruleName = rxn.getOriginRuleName();
        const std::string& name = ruleName.empty() ? rxn.getLabel() : ruleName;
        auto [it, inserted] = ruleNameToIndex.try_emplace(name, graph.ruleNames.size());
        if (inserted) {
            graph.ruleNames.push_back(name);
            ruleProduces.emplace_back();
        }
        const std::size_t ruleIdx = it->second;

        for (const auto idx : rxn.getReactants()) {
            if (idx < nSpecies) {
                speciesConsumers[idx].push_back(ruleIdx);
            }
        }
        auto& prod = ruleProduces[ruleIdx];
        for (const auto idx : rxn.getProducts()) {
            if (idx < nSpecies) {
                prod.push_back(idx);
            }
        }
    }

    const std::size_t numRules = graph.ruleNames.size();
    for (auto& prod : ruleProduces) {
        std::sort(prod.begin(), prod.end());
        prod.erase(std::unique(prod.begin(), prod.end()), prod.end());
    }
    for (auto& cons : speciesConsumers) {
        std::sort(cons.begin(), cons.end());
        cons.erase(std::unique(cons.begin(), cons.end()), cons.end());
    }

    // Build influence edges in exact (ruleA asc, ruleB asc) order with the lowest
    // mediating species index, matching the prior std::set iteration order.
    constexpr std::size_t kNoSpec = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> mediatingSpec(numRules, kNoSpec);
    std::vector<std::size_t> touchedB;
    touchedB.reserve(numRules);
    std::vector<std::string> speciesStrCache(nSpecies);

    for (std::size_t ruleA = 0; ruleA < numRules; ++ruleA) {
        const auto& produced = ruleProduces[ruleA];
        if (produced.empty()) continue;
        touchedB.clear();
        for (const std::size_t specIdx : produced) {
            for (const std::size_t ruleB : speciesConsumers[specIdx]) {
                if (ruleB == ruleA) continue;
                if (mediatingSpec[ruleB] == kNoSpec) {
                    mediatingSpec[ruleB] = specIdx;
                    touchedB.push_back(ruleB);
                }
            }
        }
        if (touchedB.empty()) continue;
        std::sort(touchedB.begin(), touchedB.end());
        for (const std::size_t ruleB : touchedB) {
            const std::size_t specIdx = mediatingSpec[ruleB];
            mediatingSpec[ruleB] = kNoSpec;
            if (speciesStrCache[specIdx].empty()) {
                speciesStrCache[specIdx] =
                    network.species.get(specIdx).getSpeciesGraph().toString();
            }
            RuleInfluenceGraph::InfluenceEdge edge;
            edge.sourceRule = ruleA;
            edge.targetRule = ruleB;
            edge.mediatingSpecies = speciesStrCache[specIdx];
            graph.edges.push_back(std::move(edge));
        }
    }

    return graph;
}

std::string RuleInfluenceGraphWriter::toGML(const RuleInfluenceGraph& graph) {
    std::string gml;
    gml.reserve(64 + graph.ruleNames.size() * 140 + graph.edges.size() * 150);
    gml.append("graph [\n  directed 1\n");

    // Rule nodes
    for (std::size_t i = 0; i < graph.ruleNames.size(); ++i) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, i);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, graph.ruleNames[i]);
        gml.append("\"\n    type \"rule\"\n    graphics [\n      type \"roundrectangle\"\n      fill \"#FFCC00\"\n    ]\n  ]\n");
    }

    // Influence edges
    for (const auto& edge : graph.edges) {
        gml.append("  edge [\n    source ");
        detail::appendInt(gml, edge.sourceRule);
        gml.append("\n    target ");
        detail::appendInt(gml, edge.targetRule);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, edge.mediatingSpecies);
        gml.append("\"\n    graphics [\n      fill \"#6666CC\"\n      targetArrow \"standard\"\n    ]\n  ]\n");
    }

    gml.append("]\n");
    return gml;
}

std::string RuleInfluenceGraphWriter::toJSON(const RuleInfluenceGraph& graph) {
    std::string json;
    json.reserve(128 + graph.ruleNames.size() * 72 + graph.edges.size() * 112);
    json.append("{\n  \"directed\": true,\n  \"ruleNames\": [");
    for (std::size_t i = 0; i < graph.ruleNames.size(); ++i) {
        if (i > 0) json.append(", ", 2);
        json.push_back('"');
        detail::appendJsonEscaped(json, graph.ruleNames[i]);
        json.push_back('"');
    }
    json.append("],\n  \"nodes\": [\n");
    for (std::size_t i = 0; i < graph.ruleNames.size(); ++i) {
        if (i > 0) json.append(",\n", 2);
        json.append("    {\"id\": ");
        detail::appendInt(json, i);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, graph.ruleNames[i]);
        json.append("\", \"type\": \"rule\"}");
    }
    json.append("\n  ],\n  \"edges\": [\n");
    for (std::size_t i = 0; i < graph.edges.size(); ++i) {
        const auto& edge = graph.edges[i];
        if (i > 0) json.append(",\n", 2);
        json.append("    {\"source\": ");
        detail::appendInt(json, edge.sourceRule);
        json.append(", \"target\": ");
        detail::appendInt(json, edge.targetRule);
        json.append(", \"sourceRule\": ");
        detail::appendInt(json, edge.sourceRule);
        json.append(", \"targetRule\": ");
        detail::appendInt(json, edge.targetRule);
        json.append(", \"mediatingSpecies\": \"");
        detail::appendJsonEscaped(json, edge.mediatingSpecies);
        json.append("\"}");
    }
    json.append("\n  ]\n}\n");
    return json;
}

} // namespace bng::io
