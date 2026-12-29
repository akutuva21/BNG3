#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ast/Expression.hpp"

namespace bng::ast {
class Model;
class ParameterList;
class Rxn;
} // namespace bng::ast
namespace bng::compile { class CompiledModel; }
namespace bng::engine { struct GeneratedNetwork; }

namespace bng::io {

/**
 * SbmlWriter - Export to SBML (Systems Biology Markup Language)
 *
 * Generates SBML Level 3 Version 2 output from BioNetGen models.  This is
 * the current SBML core version and permits the complete MathML vocabulary
 * needed by modern curated models.
 *
 * Features:
 * - Parameters (constants + expressions + observables as non-constant)
 * - Compartments (2D/3D, nesting via 'outside')
 * - Species with compartment references
 * - Reactions with full MathML kinetic laws
 * - Observable assignment rules (weighted species sums)
 * - Global function assignment rules
 * - Unit definitions (substance=item)
 * - Volume correction for compartmental rate laws
 *
 * Reference:
 * - BNG2/bng2/Perl2/BNGOutput.pm::writeSBML()
 * - BNG2/bng2/Perl2/RateLaw.pm::toMathMLString()
 * - BNG2/bng2/Perl2/Observable.pm::toMathMLString()
 * - SBML spec: http://sbml.org/
 */
class SbmlWriter {
public:
    struct Options {
        int level = 3;               // SBML level (current core)
        int version = 2;             // SBML version (current core)
        bool networksExport = true;  // Export generated network (vs rules)
        double startTime = 0.0;      // Simulation time t0 for delayed-reaction history gates
        // Optional opaque source metadata payload supplied by the modern
        // SBML importer.  It is encoded in a namespaced SBML annotation so
        // notes/CVTerms/package declarations survive the executable export
        // without being interpreted as kinetic state.
        std::string sourceMetadata;
        // Optional (target_observable, residual_expression) algebraic DAE
        // constraints attached to the model (e.g. from SBML algebraicRule).
        std::vector<std::pair<std::string, std::string>> algebraicRules;
        // Optional base directory for resolving relative tfun() file paths.
        std::filesystem::path tfunBaseDir;
        // Synthesize SBML <event> elements from multi-phase BNGL actions
        // (simulate -> setParameter/setConcentration/addConcentration -> simulate)
        // when no explicit model events or SBML sourceMetadata are present.
        bool exportActionPhaseEvents = true;
        // Optional pre-action parameter list used as the baseline when
        // replaying saveParameters()/resetParameters() actions after earlier
        // pre-simulate mutations have already updated `model`.
        const ast::ParameterList* initialParameters = nullptr;
    };

    static std::string write(
        const ast::Model& model,
        const engine::GeneratedNetwork* network
    );

    static std::string write(
        const ast::Model& model,
        const engine::GeneratedNetwork* network,
        const Options& options
    );

    static bool hasActionPhaseEvents(
        const ast::Model& model,
        const Options& options
    );

private:
    friend class SbmlMultiWriter;

    struct ScopedSbmlTarget {
        int prevLevel;
        int prevVersion;
        ScopedSbmlTarget(int level, int version);
        ~ScopedSbmlTarget();
    };

    static std::unordered_set<std::string> collectAlgebraicResidualFunctionNames(
        const ast::Model& model,
        const std::vector<std::pair<std::string, std::string>>& algebraicRules);
    static std::vector<ast::Expression> expandAlgebraicResiduals(
        const ast::Model& model,
        const std::vector<std::pair<std::string, std::string>>& algebraicRules);

    struct SymbolIds {
        std::unordered_map<std::string, std::string> compartments;
        std::unordered_map<std::string, std::string> parameters;
        std::unordered_map<std::string, std::string> functions;
        std::unordered_map<std::string, std::string> observables;
        // Every declared model function that takes arguments, with its
        // arity.  A function with arguments has no SBML counterpart in this
        // writer, so a name that also spells an SBML operator is ambiguous.
        std::unordered_map<std::string, std::size_t> parameterizedFunctions;
        // The SBML id allocated to each network reaction. Generated R<n> ids
        // share SBML's single model-wide namespace with parameters, so a
        // source parameter named R<n> must not leave a colliding reaction id.
        std::unordered_map<std::size_t, std::string> reactions;
        // The SBML id allocated to each native event.
        std::unordered_map<std::string, std::string> events;
        // The network species an observable equals, when the observable
        // covers exactly one species with weight one.  An event that names
        // such an observable can be written against that species, so a
        // re-imported document keeps the event executable.
        std::unordered_map<std::string, std::string> observableSpecies;
    };

    // Observable-to-species weight mapping
    struct ObservableGroup {
        std::string name;
        std::string sbmlId;
        std::string type;
        std::vector<std::pair<std::size_t, std::size_t>> entries; // (speciesIndex, weight)
    };

    static std::string escapeXml(const std::string& text);
    static std::string makeValidSBMLId(const std::string& text);
    static SymbolIds computeSymbolIds(
        const ast::Model& model,
        const engine::GeneratedNetwork* network,
        const std::vector<ObservableGroup>& groups,
        const std::unordered_set<std::string>& algebraicResidualFunctions = {});

    static std::string writeSourceMetadata(const std::string& payload);
    static std::string writeCompartments(
        const ast::Model& model, const engine::GeneratedNetwork* network,
        const SymbolIds& symbolIds, const compile::CompiledModel& compiled, int level,
        bool exportActionPhaseEvents = true);
    static std::string writeParameters(
        const ast::Model& model,
        const std::vector<ObservableGroup>& groups,
        const SymbolIds& symbolIds,
        const compile::CompiledModel& compiled,
        const std::unordered_set<std::string>& algebraicResidualFunctions = {},
        bool exportActionPhaseEvents = true,
        const ast::ParameterList* initialParameters = nullptr);
    static std::string writeSpecies(
        const ast::Model& model, const engine::GeneratedNetwork* network,
        const SymbolIds& symbolIds, const compile::CompiledModel& compiled, int level);
    static std::string writeInitialAssignments(const ast::Model& model);
    static std::string writeAssignmentRules(
        const ast::Model& model,
        const std::vector<ObservableGroup>& groups,
        const SymbolIds& symbolIds,
        const engine::GeneratedNetwork* network,
        const std::vector<std::pair<std::string, std::string>>& algebraicRules = {},
        const std::unordered_set<std::string>& algebraicResidualFunctions = {},
        bool exportActionPhaseEvents = true,
        const ast::ParameterList* initialParameters = nullptr);
    static std::string writeReactions(
        const engine::GeneratedNetwork& network,
        const ast::Model& model,
        const SymbolIds& symbolIds,
        int level,
        double startTime,
        bool exportActionPhaseEvents = true);
    // Serialize the native event block as SBML events so an exported model
    // keeps the trigger semantics that the BNGL block carried.
    static std::string writeEvents(
        const ast::Model& model,
        const std::vector<ObservableGroup>& groups,
        const SymbolIds& symbolIds,
        const engine::GeneratedNetwork* network,
        int level,
        double startTime,
        bool exportActionPhaseEvents = true,
        const ast::ParameterList* initialParameters = nullptr);

    static std::vector<ObservableGroup> computeObservableGroups(
        const ast::Model& model, const engine::GeneratedNetwork& network);

    // MathML generation helpers
    static std::string exprToMathML(
        const ast::Expression& expr,
        const std::string& indent,
        const SymbolIds& symbolIds,
        bool preferSpecies = false);
    static std::string rateLawToMathML(
        const ast::Rxn& rxn,
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const std::string& indent,
        const SymbolIds& symbolIds,
        const std::optional<ast::Expression>& derivedRateOverride = std::nullopt,
        bool* outConsumedReactants = nullptr,
        bool exportActionPhaseEvents = true);
};

} // namespace bng::io
