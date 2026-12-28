#include "ReactionNetworkGraphWriter.hpp"
#include "engine/NetworkGenerator.hpp"
#include "io/JsonUtils.hpp"

namespace bng::io {

ReactionNetworkGraphWriter::ReactionNetworkGraph ReactionNetworkGraphWriter::build(
    const engine::GeneratedNetwork& network) {

    ReactionNetworkGraph graph;

    // Add species nodes
    const std::size_t nSpecies = network.species.size();
    graph.species.reserve(nSpecies);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        ReactionNetworkGraph::SpeciesNode node;
        node.index = i;
        node.label = network.species.get(i).getSpeciesGraph().toString();
        graph.species.push_back(std::move(node));
    }

    // Add edges from reactions: for each reaction, connect every reactant
    // to every product
    const auto& reactions = network.reactions.all();
    graph.edges.reserve(reactions.size() * 2);
    for (const auto& rxn : reactions) {
        const std::string& label = rxn.getLabel();

        for (const auto srcIdx : rxn.getReactants()) {
            for (const auto tgtIdx : rxn.getProducts()) {
                ReactionNetworkGraph::ReactionEdge edge;
                edge.sourceSpecies = srcIdx;
                edge.targetSpecies = tgtIdx;
                edge.reactionLabel = label;
                graph.edges.push_back(std::move(edge));
            }
        }
    }

    return graph;
}

std::string ReactionNetworkGraphWriter::toGML(const ReactionNetworkGraph& graph) {
    std::string gml;
    gml.reserve(64 + graph.species.size() * 120 + graph.edges.size() * 120);
    gml.append("graph [\n  directed 1\n");

    // Species nodes
    for (const auto& sp : graph.species) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, sp.index);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, sp.label);
        gml.append("\"\n    graphics [\n      type \"ellipse\"\n      fill \"#CCFFCC\"\n    ]\n  ]\n");
    }

    // Reaction edges
    for (const auto& edge : graph.edges) {
        gml.append("  edge [\n    source ");
        detail::appendInt(gml, edge.sourceSpecies);
        gml.append("\n    target ");
        detail::appendInt(gml, edge.targetSpecies);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, edge.reactionLabel);
        gml.append("\"\n    graphics [\n      targetArrow \"standard\"\n    ]\n  ]\n");
    }

    gml.append("]\n");
    return gml;
}

std::string ReactionNetworkGraphWriter::toJSON(const ReactionNetworkGraph& graph) {
    std::string json;
    json.reserve(96 + graph.species.size() * 80 + graph.edges.size() * 112);
    json.append("{\n  \"directed\": true,\n  \"nodes\": [\n");
    for (std::size_t i = 0; i < graph.species.size(); ++i) {
        const auto& sp = graph.species[i];
        if (i > 0) json.append(",\n", 2);
        json.append("    {\"id\": ");
        detail::appendInt(json, sp.index);
        json.append(", \"index\": ");
        detail::appendInt(json, sp.index);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, sp.label);
        json.append("\", \"type\": \"species\"}");
    }
    json.append("\n  ],\n  \"edges\": [\n");
    for (std::size_t i = 0; i < graph.edges.size(); ++i) {
        const auto& edge = graph.edges[i];
        if (i > 0) json.append(",\n", 2);
        json.append("    {\"source\": ");
        detail::appendInt(json, edge.sourceSpecies);
        json.append(", \"target\": ");
        detail::appendInt(json, edge.targetSpecies);
        json.append(", \"sourceSpecies\": ");
        detail::appendInt(json, edge.sourceSpecies);
        json.append(", \"targetSpecies\": ");
        detail::appendInt(json, edge.targetSpecies);
        json.append(", \"label\": \"");
        detail::appendJsonEscaped(json, edge.reactionLabel);
        json.append("\"}");
    }
    json.append("\n  ]\n}\n");
    return json;
}

} // namespace bng::io
