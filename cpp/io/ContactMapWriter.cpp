#include "ContactMapWriter.hpp"

#include <sstream>
#include <algorithm>
#include <set>
#include <tuple>

#include "compile/Document.hpp"
#include "io/JsonUtils.hpp"

namespace bng::io {

namespace {

using ContactKey = std::tuple<std::string, std::string, std::string, std::string>;

ContactKey canonicalContact(std::string mol1, std::string comp1,
                            std::string mol2, std::string comp2) {
    if (std::tie(mol2, comp2) < std::tie(mol1, comp1)) {
        std::swap(mol1, mol2);
        std::swap(comp1, comp2);
    }
    return {std::move(mol1), std::move(comp1), std::move(mol2), std::move(comp2)};
}

void collectPatternContacts(const compile::Pattern& pattern,
                            const std::string& ruleName,
                            std::map<ContactKey, std::set<std::string>>& contacts) {
    struct Endpoint { std::string molecule; std::string component; };
    std::map<std::size_t, std::vector<Endpoint>> groups;
    for (const auto& molecule : pattern.molecules()) {
        for (const auto& site : molecule.sites) {
            const auto add = [&](compile::BondConstraintKind kind,
                                 compile::PatternBondGroupId group) {
                if (kind == compile::BondConstraintKind::Exact)
                    groups[group.value].push_back({molecule.moleculeType, site.componentName});
            };
            if (site.bondConstraints.empty()) add(site.bondKind, site.bondGroup);
            else for (const auto& bond : site.bondConstraints) add(bond.kind, bond.group);
        }
    }
    for (const auto& [group, endpoints] : groups) {
        (void)group;
        if (endpoints.size() != 2) continue;
        const auto key = canonicalContact(endpoints[0].molecule, endpoints[0].component,
                                          endpoints[1].molecule, endpoints[1].component);
        contacts[key].insert(ruleName);
    }
}

const compile::PatternSiteDescriptor* siteForRef(
    const compile::CompiledRuleDirection& direction,
    const compile::PatternSiteRef& ref,
    const compile::PatternMoleculeDescriptor** moleculeOut) {
    const auto& patterns = ref.side == compile::PatternSide::Reactant
        ? direction.reactantPatterns : direction.productPatterns;
    if (ref.patternIndex >= patterns.size()) return nullptr;
    const auto& molecules = patterns[ref.patternIndex].molecules();
    if (ref.moleculeIndex >= molecules.size()) return nullptr;
    const auto& molecule = molecules[ref.moleculeIndex];
    if (ref.siteIndex >= molecule.sites.size()) return nullptr;
    if (moleculeOut) *moleculeOut = &molecule;
    return &molecule.sites[ref.siteIndex];
}

void collectMutationContacts(const compile::CompiledRuleDirection& direction,
                             const std::string& ruleName,
                             std::map<ContactKey, std::set<std::string>>& contacts) {
    for (const auto& mutation : direction.mutations) {
        if (mutation.kind != compile::MutationKind::AddBond) continue;
        const compile::PatternMoleculeDescriptor* leftMol = nullptr;
        const compile::PatternMoleculeDescriptor* rightMol = nullptr;
        const auto* left = siteForRef(direction, mutation.source, &leftMol);
        const auto* right = siteForRef(direction, mutation.partner, &rightMol);
        if (!left || !right || !leftMol || !rightMol) continue;
        const auto key = canonicalContact(leftMol->moleculeType, left->componentName,
                                          rightMol->moleculeType, right->componentName);
        contacts[key].insert(ruleName);
    }
}

std::string escapeDotString(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\r' || c == '\n' || c == '\0') {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

} // namespace

ContactMapWriter::ContactMap ContactMapWriter::buildContactMap(
    const compile::CompiledModel& model) {
    ContactMap map;
    std::map<std::string, std::map<std::string, std::set<std::string>>> molCompStates;
    std::map<std::string, std::string> molCompartment;

    for (const auto& molecule : model.moleculeTypes()) {
        map.moleculeTypes.insert(molecule.name);
        auto& compMap = molCompStates[molecule.name];
        for (const auto& comp : molecule.components) {
            auto& states = compMap[comp.name];
            for (const auto& state : comp.stateNames) {
                states.insert(state);
            }
        }
    }

    auto collectRuleStructure = [&](const compile::Pattern& pattern) {
        for (const auto& molecule : pattern.molecules()) {
            if (molecule.moleculeType == "0") continue;
            map.moleculeTypes.insert(molecule.moleculeType);
            auto& compMap = molCompStates[molecule.moleculeType];
            if (!molecule.compartment.empty() && molCompartment.find(molecule.moleculeType) == molCompartment.end()) {
                molCompartment[molecule.moleculeType] = molecule.compartment;
            }
            for (const auto& site : molecule.sites) {
                auto& states = compMap[site.componentName];
                if (!site.stateConstraint.empty() && site.stateConstraint != "?") {
                    states.insert(site.stateConstraint);
                }
            }
        }
    };

    std::map<ContactKey, std::set<std::string>> contacts;
    std::size_t ruleIdx = 0;
    for (const auto& rule : model.rules()) {
        ++ruleIdx;
        std::string rName = rule.name().empty() ? ("Rule_" + std::to_string(ruleIdx)) : rule.name();
        map.ruleNames.push_back(rName);

        for (const auto& pattern : rule.forward().reactantPatterns) {
            collectRuleStructure(pattern);
            collectPatternContacts(pattern, rName, contacts);
        }
        for (const auto& pattern : rule.forward().productPatterns) {
            collectRuleStructure(pattern);
            collectPatternContacts(pattern, rName, contacts);
        }
        collectMutationContacts(rule.forward(), rName, contacts);
        if (rule.reverse().has_value()) {
            for (const auto& pattern : rule.reverse()->reactantPatterns) {
                collectRuleStructure(pattern);
                collectPatternContacts(pattern, rName, contacts);
            }
            for (const auto& pattern : rule.reverse()->productPatterns) {
                collectRuleStructure(pattern);
                collectPatternContacts(pattern, rName, contacts);
            }
            collectMutationContacts(*rule.reverse(), rName, contacts);
        }
    }

    for (const auto& molName : map.moleculeTypes) {
        MoleculeTypeInfo info;
        info.name = molName;
        auto compIt = molCompartment.find(molName);
        if (compIt != molCompartment.end()) {
            info.compartment = compIt->second;
        }
        auto compsIt = molCompStates.find(molName);
        if (compsIt != molCompStates.end()) {
            for (const auto& [compName, stateSet] : compsIt->second) {
                ComponentInfo ci;
                ci.name = compName;
                ci.states.assign(stateSet.begin(), stateSet.end());
                info.components.push_back(std::move(ci));
            }
        }
        map.moleculeDetails.push_back(std::move(info));
    }

    for (const auto& [key, rNames] : contacts) {
        const auto& [mol1, comp1, mol2, comp2] = key;
        Edge edge;
        edge.mol1 = mol1;
        edge.mol2 = mol2;
        edge.comp1 = comp1;
        edge.comp2 = comp2;
        edge.ruleNames.assign(rNames.begin(), rNames.end());
        map.edges.push_back(std::move(edge));
    }
    return map;
}

ContactMapWriter::ContactMap ContactMapWriter::buildContactMap(const ast::Model& model) {
    compile::Document document(model);
    if (!document.valid())
        throw std::runtime_error("cannot build contact map from invalid compiled model");
    return buildContactMap(document.model());
}

std::string ContactMapWriter::toGML(const ContactMap& contactMap) {
    std::string gml;
    gml.reserve(64 + contactMap.moleculeTypes.size() * 64 + contactMap.edges.size() * 80);
    gml.append("graph [\n  directed 0\n");

    // Write nodes
    int nodeId = 0;
    std::map<std::string, int> nodeIds;
    for (const auto& molType : contactMap.moleculeTypes) {
        gml.append("  node [\n    id ");
        detail::appendInt(gml, nodeId);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, molType);
        gml.append("\"\n  ]\n");
        nodeIds[molType] = nodeId++;
    }

    // Write edges
    for (const auto& edge : contactMap.edges) {
        gml.append("  edge [\n    source ");
        detail::appendInt(gml, nodeIds[edge.mol1]);
        gml.append("\n    target ");
        detail::appendInt(gml, nodeIds[edge.mol2]);
        gml.append("\n    label \"");
        detail::appendGmlEscaped(gml, edge.comp1);
        gml.append("--", 2);
        detail::appendGmlEscaped(gml, edge.comp2);
        gml.append("\"\n  ]\n");
    }

    gml.append("]\n");
    return gml;
}

std::string ContactMapWriter::toDOT(const ContactMap& contactMap) {
    std::string dot;
    dot.reserve(64 + contactMap.moleculeTypes.size() * 32 + contactMap.edges.size() * 64);
    dot.append("graph ContactMap {\n  node [shape=box];\n\n");

    // Write nodes
    for (const auto& molType : contactMap.moleculeTypes) {
        dot.append("  \"");
        dot.append(escapeDotString(molType));
        dot.append("\";\n");
    }

    dot.push_back('\n');

    // Write edges
    for (const auto& edge : contactMap.edges) {
        dot.append("  \"");
        dot.append(escapeDotString(edge.mol1));
        dot.append("\" -- \"");
        dot.append(escapeDotString(edge.mol2));
        dot.append("\" [label=\"");
        dot.append(escapeDotString(edge.comp1));
        dot.append("--", 2);
        dot.append(escapeDotString(edge.comp2));
        dot.append("\"];\n");
    }

    dot.append("}\n");
    return dot;
}

std::string ContactMapWriter::toJSON(const ContactMap& contactMap) {
    // Fallback if moleculeDetails wasn't populated manually
    std::vector<MoleculeTypeInfo> fallbackDetails;
    const std::vector<MoleculeTypeInfo>& details =
        (!contactMap.moleculeDetails.empty() || contactMap.moleculeTypes.empty())
            ? contactMap.moleculeDetails
            : [&]() -> const std::vector<MoleculeTypeInfo>& {
                  fallbackDetails.reserve(contactMap.moleculeTypes.size());
                  for (const auto& name : contactMap.moleculeTypes) {
                      fallbackDetails.push_back(MoleculeTypeInfo{name, {}, {}});
                  }
                  return fallbackDetails;
              }();

    std::string json;
    json.reserve(256 + details.size() * 256 + contactMap.edges.size() * 200 +
                 contactMap.ruleNames.size() * 24);
    json.append("{\n");

    // Collect compartments
    std::set<std::string> compartments;
    for (const auto& mol : contactMap.moleculeDetails) {
        if (!mol.compartment.empty()) compartments.insert(mol.compartment);
    }

    // Build flat node list matching ContactMapViewer (compartment -> molecule -> component -> state)
    // and map (mol, comp) -> component node ID
    std::map<std::pair<std::string, std::string>, std::string> compNodeIds;
    std::map<std::string, std::string> molNodeIds;
    bool firstNode = true;
    auto emitComma = [&](bool& first) {
        if (!first) json.append(",\n", 2);
        first = false;
    };

    json.append("  \"nodes\": [\n");
    for (const auto& compName : compartments) {
        emitComma(firstNode);
        json.append("    {\"id\": \"compartment_");
        detail::appendJsonEscaped(json, compName);
        json.append("\", \"label\": \"");
        detail::appendJsonEscaped(json, compName);
        json.append("\", \"type\": \"compartment\", \"isGroup\": true}");
    }

    for (std::size_t mi = 0; mi < details.size(); ++mi) {
        const auto& mol = details[mi];
        const std::string molId = std::to_string(mi);
        molNodeIds[mol.name] = molId;
        emitComma(firstNode);
        json.append("    {\"id\": \"");
        json.append(molId);
        json.append("\", \"label\": \"");
        detail::appendJsonEscaped(json, mol.name);
        json.append("\", \"type\": \"molecule\", \"isGroup\": ");
        json.append(mol.components.empty() ? "false" : "true");
        if (!mol.compartment.empty()) {
            json.append(", \"parent\": \"compartment_");
            detail::appendJsonEscaped(json, mol.compartment);
            json.push_back('"');
        }
        json.push_back('}');

        for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
            const auto& comp = mol.components[ci];
            const std::string compId = molId + "." + std::to_string(ci);
            compNodeIds[{mol.name, comp.name}] = compId;
            emitComma(firstNode);
            json.append("    {\"id\": \"");
            json.append(compId);
            json.append("\", \"label\": \"");
            detail::appendJsonEscaped(json, comp.name);
            json.append("\", \"type\": \"component\", \"parent\": \"");
            json.append(molId);
            json.append("\", \"isGroup\": ");
            json.append(comp.states.empty() ? "false" : "true");
            json.push_back('}');

            for (std::size_t si = 0; si < comp.states.size(); ++si) {
                emitComma(firstNode);
                json.append("    {\"id\": \"");
                json.append(compId);
                json.push_back('.');
                detail::appendInt(json, si);
                json.append("\", \"label\": \"");
                detail::appendJsonEscaped(json, comp.states[si]);
                json.append("\", \"type\": \"state\", \"parent\": \"");
                json.append(compId);
                json.append("\"}");
            }
        }
    }
    json.append("\n  ],\n  \"edges\": [\n");
    for (std::size_t ei = 0; ei < contactMap.edges.size(); ++ei) {
        const auto& edge = contactMap.edges[ei];
        auto it1 = compNodeIds.find({edge.mol1, edge.comp1});
        auto it2 = compNodeIds.find({edge.mol2, edge.comp2});
        const std::string fromId = (it1 != compNodeIds.end()) ? it1->second
            : (molNodeIds.count(edge.mol1) ? molNodeIds[edge.mol1] : edge.mol1 + "_" + edge.comp1);
        const std::string toId = (it2 != compNodeIds.end()) ? it2->second
            : (molNodeIds.count(edge.mol2) ? molNodeIds[edge.mol2] : edge.mol2 + "_" + edge.comp2);
        if (ei > 0) json.append(",\n", 2);
        json.append("    {\"from\": \"");
        detail::appendJsonEscaped(json, fromId);
        json.append("\", \"to\": \"");
        detail::appendJsonEscaped(json, toId);
        json.append("\", \"mol1\": \"");
        detail::appendJsonEscaped(json, edge.mol1);
        json.append("\", \"comp1\": \"");
        detail::appendJsonEscaped(json, edge.comp1);
        json.append("\", \"mol2\": \"");
        detail::appendJsonEscaped(json, edge.mol2);
        json.append("\", \"comp2\": \"");
        detail::appendJsonEscaped(json, edge.comp2);
        json.append("\", \"interactionType\": \"binding\", \"componentPair\": [\"");
        detail::appendJsonEscaped(json, edge.comp1);
        json.append("\", \"");
        detail::appendJsonEscaped(json, edge.comp2);
        json.append("\"], \"ruleIds\": [");
        for (std::size_t ri = 0; ri < edge.ruleNames.size(); ++ri) {
            if (ri > 0) json.append(", ", 2);
            json.push_back('"');
            detail::appendJsonEscaped(json, edge.ruleNames[ri]);
            json.push_back('"');
        }
        json.append("], \"ruleLabels\": [");
        for (std::size_t ri = 0; ri < edge.ruleNames.size(); ++ri) {
            if (ri > 0) json.append(", ", 2);
            json.push_back('"');
            detail::appendJsonEscaped(json, edge.ruleNames[ri]);
            json.push_back('"');
        }
        json.append("]}");
    }
    json.append("\n  ],\n  \"moleculeTypes\": [\n");
    for (std::size_t mi = 0; mi < details.size(); ++mi) {
        const auto& mol = details[mi];
        if (mi > 0) json.append(",\n", 2);
        json.append("    {\"name\": \"");
        detail::appendJsonEscaped(json, mol.name);
        json.push_back('"');
        if (!mol.compartment.empty()) {
            json.append(", \"compartment\": \"");
            detail::appendJsonEscaped(json, mol.compartment);
            json.push_back('"');
        }
        json.append(", \"components\": [");
        for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
            const auto& comp = mol.components[ci];
            if (ci > 0) json.append(", ", 2);
            json.append("{\"name\": \"");
            detail::appendJsonEscaped(json, comp.name);
            json.append("\", \"states\": [");
            for (std::size_t si = 0; si < comp.states.size(); ++si) {
                if (si > 0) json.append(", ", 2);
                json.push_back('"');
                detail::appendJsonEscaped(json, comp.states[si]);
                json.push_back('"');
            }
            json.append("]}");
        }
        json.append("]}");
    }
    json.append("\n  ],\n  \"rules\": [");
    for (std::size_t ri = 0; ri < contactMap.ruleNames.size(); ++ri) {
        if (ri > 0) json.append(", ", 2);
        json.push_back('"');
        detail::appendJsonEscaped(json, contactMap.ruleNames[ri]);
        json.push_back('"');
    }
    json.append("]\n}\n");
    return json;
}

std::string escapeGmlString(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        if (c == '"') {
            out += "&quot;";
        } else if (c == '&') {
            out += "&amp;";
        } else if (c == '\r' || c == '\n' || c == '\0') {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string escapeDotString(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\r' || c == '\n' || c == '\0') {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

} // namespace bng::io
