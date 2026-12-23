#pragma once

#include <set>
#include <string>
#include <vector>

namespace bng::ast { class Model; }
namespace bng::compile { class CompiledModel; }

namespace bng::io {

/**
 * ContactMapWriter - Generate contact maps showing molecule type interactions
 *
 * Contact maps show which molecule types can bind to each other and through
 * which components. Output formats:
 * - GML (Graph Modeling Language) - for yEd, Cytoscape
 * - DOT (Graphviz) - for automatic layout
 * - JSON - structured molecule types, components, states, bonds, and rules
 *
 * Reference: BNG2/bng2/Perl2/BNGOutput.pm::visualize()
 */
class ContactMapWriter {
public:
    struct ComponentInfo {
        std::string name;
        std::vector<std::string> states;
    };

    struct MoleculeTypeInfo {
        std::string name;
        std::vector<ComponentInfo> components;
        std::string compartment;
    };

    struct Edge {
        std::string mol1;
        std::string mol2;
        std::string comp1;
        std::string comp2;
        std::vector<std::string> ruleNames;
    };

    struct ContactMap {
        std::set<std::string> moleculeTypes;
        std::vector<MoleculeTypeInfo> moleculeDetails;
        std::vector<Edge> edges;
        std::vector<std::string> ruleNames;
    };

    /**
     * Build contact map from reaction rules
     * @param model The BioNetGen model
     * @return ContactMap structure
     */
    static ContactMap buildContactMap(const compile::CompiledModel& model);
    static ContactMap buildContactMap(const ast::Model& model);

    /**
     * Export contact map to GML format
     * @param contactMap The contact map to export
     * @return GML-formatted string
     */
    static std::string toGML(const ContactMap& contactMap);

    /**
     * Export contact map to DOT (Graphviz) format
     * @param contactMap The contact map to export
     * @return DOT-formatted string
     */
    static std::string toDOT(const ContactMap& contactMap);

    /**
     * Export contact map to JSON format (molecules, components, states, bonds, rules)
     * @param contactMap The contact map to export
     * @return JSON-formatted string
     */
    static std::string toJSON(const ContactMap& contactMap);
};

} // namespace bng::io
