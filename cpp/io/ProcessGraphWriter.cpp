#include "ProcessGraphWriter.hpp"
#include "engine/NetworkGenerator.hpp"
#include "io/JsonUtils.hpp"

namespace bng::io {

ProcessGraphWriter::ProcessGraph ProcessGraphWriter::build(
    const engine::GeneratedNetwork& network) {

    ProcessGraph graph;
    int nextId = 0;

    // Species nodes (IDs 0 .. nSpecies-1)
    const std::size_t nSpecies = network.species.size();
    graph.speciesNodes.reserve(nSpecies);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        ProcessGraph::SpeciesNode sn;
        sn.id = nextId++;
        sn.label = network.species.get(i).getSpeciesGraph().toString();
        graph.speciesNodes.push_back(std::move(sn));
    }

    // Reaction nodes
    const auto& reactions = network.reactions.all();
    graph.reactionNodes.reserve(reactions.size());
    graph.edges.reserve(reactions.size() * 3);
    for (std::size_t ri = 0; ri < reactions.size(); ++ri) {
        ProcessGraph::ReactionNode rn;
        rn.id = nextId++;
        rn.label = reactions[ri].getLabel();
        const int rxnNodeId = rn.id;
        graph.reactionNodes.push_back(std::move(rn));

        // Edges: species -> reaction (reactant role)
        for (const auto srcIdx : reactions[ri].getReactants()) {
            ProcessGraph::ProcessEdge edge;
            edge.sourceId = static_cast<int>(srcIdx);  // species node ID == species index
            edge.targetId = rxnNodeId;
            edge.role = "reactant";
            graph.edges.push_back(std::move(edge));
        }

        // Edges: reaction -> species (product role)
        for (const auto tgtIdx : reactions[ri].getProducts()) {
            ProcessGraph::ProcessEdge edge;
            edge.sourceId = rxnNodeId;
            edge.targetId = static_cast<int>(tgtIdx);  // species node ID == species index
            edge.role = "product";
            graph.edges.push_back(std::move(edge));
        }
    }

    return graph;
}

std::string ProcessGraphWriter::toGML(const ProcessGraph& graph) {
    std::string gml;
    gml.reserve(64 + (graph.speciesNodes.size() + graph.reactionNodes.size()) * 145 +
                graph.edges.size() * 145);
    gml.append("graph [\n  directed 1\n");

    // Species nodes (circles)
    for (const auto& sn : graph.speciesNodes) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, sn.id);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, sn.label);
        gml.append("\"\n    type \"species\"\n    graphics [\n      type \"ellipse\"\n      fill \"#CCFFCC\"\n    ]\n  ]\n");
    }

    // Reaction nodes (squares)
    for (const auto& rn : graph.reactionNodes) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, rn.id);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, rn.label);
        gml.append("\"\n    type \"reaction\"\n    graphics [\n      type \"rectangle\"\n      fill \"#FFCC99\"\n    ]\n  ]\n");
    }

    // Edges
    for (const auto& edge : graph.edges) {
        gml.append("  edge [\n    source ");
        detail::appendInt(gml, edge.sourceId);
        gml.append("\n    target ");
        detail::appendInt(gml, edge.targetId);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, edge.role);
        if (edge.role == "reactant") {
            gml.append("\"\n    graphics [\n      fill \"#CC0000\"\n      targetArrow \"standard\"\n    ]\n  ]\n");
        } else {
            gml.append("\"\n    graphics [\n      fill \"#00CC00\"\n      targetArrow \"standard\"\n    ]\n  ]\n");
        }
    }

    gml.append("]\n");
    return gml;
}

std::string ProcessGraphWriter::toJSON(const ProcessGraph& graph) {
    std::string json;
    json.reserve(96 + (graph.speciesNodes.size() + graph.reactionNodes.size()) * 72 +
                 graph.edges.size() * 64);
    json.append("{\n  \"directed\": true,\n  \"nodes\": [\n");
    bool first = true;
    for (const auto& sn : graph.speciesNodes) {
        if (!first) json.append(",\n", 2);
        first = false;
        json.append("    {\"id\": ");
        detail::appendInt(json, sn.id);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, sn.label);
        json.append("\", \"type\": \"species\"}");
    }
    for (const auto& rn : graph.reactionNodes) {
        if (!first) json.append(",\n", 2);
        first = false;
        json.append("    {\"id\": ");
        detail::appendInt(json, rn.id);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, rn.label);
        json.append("\", \"type\": \"reaction\"}");
    }
    json.append("\n  ],\n  \"edges\": [\n");
    for (std::size_t i = 0; i < graph.edges.size(); ++i) {
        const auto& edge = graph.edges[i];
        if (i > 0) json.append(",\n", 2);
        json.append("    {\"source\": ");
        detail::appendInt(json, edge.sourceId);
        json.append(", \"target\": ");
        detail::appendInt(json, edge.targetId);
        json.append(", \"role\": \"");
        detail::appendJsonEscaped(json, edge.role);
        json.append("\"}");
    }
    json.append("\n  ]\n}\n");
    return json;
}

} // namespace bng::io
