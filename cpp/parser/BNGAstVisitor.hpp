#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>

#include "ast/Model.hpp"
#include "generated/BNGParserBaseVisitor.h"
#include "parser/ParseBngl.hpp"

namespace bng::parser {

class BNGAstVisitor : public BNGParserBaseVisitor {
public:
    BNGAstVisitor();

    std::unique_ptr<ast::Model> takeModel();

    std::any visitProg(BNGParser::ProgContext* ctx) override;
    std::any visitVersion_def(BNGParser::Version_defContext* ctx) override;
    std::any visitSubstance_def(BNGParser::Substance_defContext* ctx) override;
    std::any visitSet_option(BNGParser::Set_optionContext* ctx) override;
    std::any visitSet_model_name(BNGParser::Set_model_nameContext* ctx) override;
    std::any visitParameter_def(BNGParser::Parameter_defContext* ctx) override;
    std::any visitFunction_def(BNGParser::Function_defContext* ctx) override;
    std::any visitCompartment_def(BNGParser::Compartment_defContext* ctx) override;
    std::any visitMolecule_type_def(BNGParser::Molecule_type_defContext* ctx) override;
    std::any visitSeed_species_def(BNGParser::Seed_species_defContext* ctx) override;
    std::any visitEnergy_pattern_def(BNGParser::Energy_pattern_defContext* ctx) override;
    std::any visitObservable_def(BNGParser::Observable_defContext* ctx) override;
    std::any visitReaction_rule_def(BNGParser::Reaction_rule_defContext* ctx) override;
    std::any visitGenerate_network_cmd(BNGParser::Generate_network_cmdContext* ctx) override;
    std::any visitSimulate_cmd(BNGParser::Simulate_cmdContext* ctx) override;
    std::any visitWrite_cmd(BNGParser::Write_cmdContext* ctx) override;
    std::any visitSet_cmd(BNGParser::Set_cmdContext* ctx) override;
    std::any visitOther_action_cmd(BNGParser::Other_action_cmdContext* ctx) override;
    std::any visitSimulate_protocol_cmd(BNGParser::Simulate_protocol_cmdContext* ctx) override;
    std::any visitProtocol_block(BNGParser::Protocol_blockContext* ctx) override;
    std::any visitPopulation_map_def(BNGParser::Population_map_defContext* ctx) override;
    std::any visitBng3_events_block(BNGParser::Bng3_events_blockContext* ctx) override;
    std::any visitEvent_def(BNGParser::Event_defContext* ctx) override;

    // Moves synthetic barrier rules out of the model's reaction rules and
    // attaches driving-work annotations. Must run once, after the whole tree
    // has been visited, so the result never depends on where the normalizer
    // chose to place the synthetic barrier block.
    void finalizeThermodynamicMetadata();

private:
    void addAction(const std::string& name, BNGParser::Action_argsContext* args);
    void dispatchSubtree(antlr4::tree::ParseTree* node);
    void predeclareMoleculeTypes(BNGParser::ProgContext* ctx);
    void predeclareMoleculeTypesFromScan(
        const std::vector<BNGParser::Molecule_type_defContext*>& explicitDefinitions,
        const std::vector<BNGParser::Molecule_patternContext*>& patterns);

    std::unique_ptr<ast::Model> currentModel_;
    std::unordered_set<const BNGParser::Molecule_type_defContext*> predeclaredMoleculeTypes_;
    std::size_t seedUnitIndex_ = 0;

    // Populated from the synthetic setOption channel emitted by
    // normalizeThermodynamicSyntax(); keyed by barrier index / ordinary-rule
    // index respectively.
    std::map<std::size_t, std::string> pendingBarrierLabels_;
    std::map<std::size_t, std::string> pendingDrivingWork_;
    std::map<std::size_t, std::string> pendingRuleMatchOnce_;
    std::map<std::size_t, std::string> pendingObservableMatchOnce_;
};

} // namespace bng::parser
