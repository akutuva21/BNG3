#pragma once

#include <string>
#include <utility>
#include <vector>
#include "ast/Model.hpp"
#include "io/SbmlWriter.hpp"

namespace bng::compile { class CompiledModel; }

namespace bng::io {

/**
 * SbmlMultiWriter - Export to SBML Level 3 with Multi package extension
 *
 * Generates SBML Level 3 Version 1 with the Multi package (version 1)
 * for rule-based models. Unlike regular writeSBML which exports the
 * flattened reaction network, writeSBMLMulti exports molecule types,
 * components, states, and reaction rules natively in the SBML Multi format.
 *
 * Key SBML Multi elements:
 * - <multi:listOfSpeciesTypes> -- molecule types with components and states
 * - <multi:listOfInSpeciesTypeBonds> -- allowed bonds within species types
 * - <multi:listOfSpeciesFeatures> -- component features (states)
 * - <multi:bindingSiteSpeciesType> -- binding site definitions
 * - Species defined as <multi:speciesType> references
 * - Core reactions reference Multi pattern species
 * - Rule-pattern species remain core species objects because Multi v1 has no
 *   reaction-rule vocabulary; the modern importer reconstructs parseable BNGL
 *   pattern names and rejects anything it cannot represent exactly.
 *
 * Reference:
 * - BNG2/bng2/Perl2/BNGOutput.pm::writeSBMLMulti()
 * - SBML Multi spec: http://sbml.org/Documents/Specifications/SBML_Level_3/Packages/multi
 */
class SbmlMultiWriter {
public:
    struct Options {
        int level = 3;
        int version = 1;
        int multiVersion = 1;
        std::vector<std::pair<std::string, std::string>> algebraicRules;
        // Optional precompiled model to avoid rebuilding CompiledModel when the
        // caller (e.g. Host ABI / ActionExecutor) already compiled `model`.
        const compile::CompiledModel* precompiled = nullptr;
    };

    static std::string write(const ast::Model& model);
    static std::string write(const ast::Model& model, const Options& options);

private:
    struct ExportContext;

    static SbmlWriter::SymbolIds computeMultiSymbolIds(
        const ast::Model& model, const ExportContext& ctx);
    static std::string escapeXml(const std::string& text);
    static std::string makeValidSBMLId(const std::string& text);

    static std::string writeCompartments(
        const ast::Model& model, const compile::CompiledModel& compiled,
        const ExportContext& ctx);
    static std::string writeSpeciesTypes(
        const ast::Model& model, const ExportContext& ctx);
    static std::string writeSeedSpecies(
        const ast::Model& model, const compile::CompiledModel& compiled,
        const ExportContext& ctx);
    static std::string writeReactionRules(
        const ast::Model& model, const ExportContext& ctx);
    static std::string writeObservableRules(
        const ast::Model& model,
        const ExportContext& ctx,
        const std::vector<std::pair<std::string, std::string>>& algebraicRules = {});
    static std::string writeParameters(
        const ast::Model& model, const compile::CompiledModel& compiled,
        const ExportContext& ctx,
        const std::vector<std::pair<std::string, std::string>>& algebraicRules = {});
};

} // namespace bng::io
