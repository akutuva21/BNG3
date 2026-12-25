#pragma once

#include <string>
#include <filesystem>
#include <istream>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "ast/Compartment.hpp"
#include "ast/ParameterList.hpp"

namespace bng::io {

/**
 * NetReader - Parse BioNetGen .net format files
 *
 * Reads post-network-generation .net files produced by writeNetwork or BNG2.pl
 * Enables readFile action for .net files and continue workflows.
 *
 * .net format structure:
 * - begin parameters ... end parameters
 * - begin compartments ... end compartments
 * - begin molecule types ... end molecule types
 * - begin species ... end species
 * - begin reactions ... end reactions
 * - begin groups ... end groups (observables)
 *
 * Reference: BNG2/bng2/Perl2/BNGModel.pm::readNetwork()
 */
class NetReader {
public:
    struct ParseResult {
        bool success = false;
        bool fromSbml = false;
        std::string error;
        // Parsed network data (if successful)
        std::vector<std::pair<std::string, std::string>> species;  // pattern, concentration (as string - can be number or parameter ref)
        std::vector<std::string> reactions;
        std::unordered_set<std::size_t> absoluteFluxReactionIndices;
        std::unordered_map<std::string, double> parameters;
        std::vector<ast::Parameter> parameterAsts;
        std::unordered_map<std::string, std::string> parameterExpressions;
        std::unordered_map<std::string, std::string> parameterComments;
        // SBML Core unit metadata.  These maps preserve authored UnitSIds so
        // callers can rebuild the same AST annotations without guessing from
        // numeric values.
        std::unordered_map<std::string, std::string> unitDefinitions;
        std::unordered_map<std::string, std::string> unitDefaults;
        std::unordered_map<std::string, std::string> parameterUnits;
        std::unordered_map<std::string, std::string> compartmentUnits;
        std::unordered_map<std::string, double> compartmentSizes;
        std::unordered_map<std::string, int> compartmentDimensions;
        std::vector<std::string> speciesUnits;
        std::vector<bool> speciesInitialConcentrations;
        std::vector<std::string> compartments;
        std::vector<ast::Compartment> parsedCompartments;
        std::vector<std::pair<std::string, std::vector<std::string>>> observables; // name, patterns
        std::vector<std::pair<std::string, std::string>> functions;  // name, expression
        // Raw sections for passthrough writing
        std::vector<std::string> rawFunctionLines;
        std::vector<std::string> rawReactionRuleLines;
        std::vector<std::string> rawMoleculeTypeLines;
        std::vector<std::string> rawGroupLines;
        bool hasRateRules = false;
        bool hasEvents = false;
        bool hasUnsupportedEvents = false;
        bool hasInitialAssignments = false;
        bool hasFunctionDefinitions = false;
        bool hasDelays = false;
        struct ParsedEvent {
            std::string id;
            std::string trigger;
            bool initialValue = false;
            bool persistent = true;
            bool useValuesFromTriggerTime = true;
            std::optional<std::string> delay;
            std::optional<std::string> priority;
            std::vector<std::pair<std::string, std::string>> assignments;
        };
        std::vector<ParsedEvent> events;
        // A compartment assignment can prevent native lowering even after the
        // XML species and reaction declarations have been read.
        struct SbmlDocumentStructure {
            std::size_t speciesCount;
            std::size_t reactionCount;
        };
        std::optional<SbmlDocumentStructure> sbmlDocumentStructure;
    };

    /**
     * Parse a .net file into a Model and network data
     * @param filepath Path to .net file
     * @return Parse result with model and network or error
     */
    static ParseResult parse(const std::filesystem::path& filepath);
    static ParseResult parse(std::istream& in);
    static ParseResult parseString(const std::string& text);

private:
    static void parseCompartmentLine(const std::string& line, ParseResult& result);
    static void parseSpeciesLine(const std::string& line, std::vector<std::pair<std::string, std::string>>& species);
    static void parseReactionLine(const std::string& line, std::vector<std::string>& reactions);
    static void parseGroupLine(const std::string& line, ParseResult& result);
};

} // namespace bng::io
