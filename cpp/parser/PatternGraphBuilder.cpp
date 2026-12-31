#include "PatternGraphBuilder.hpp"
#include "ParseBngl.hpp"
#include "generated/BNGLexer.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bng::parser {

namespace {

constexpr std::string_view kKeywordIdentPrefix = "__bng3_kw_";

template <std::size_t RuleIndex, typename CtxT>
inline CtxT* findFirstRuleChild(antlr4::ParserRuleContext* parent) noexcept {
    if (parent == nullptr) return nullptr;
    for (auto* child : parent->children) {
        if (child != nullptr && child->getTreeType() == antlr4::tree::ParseTreeType::RULE) {
            auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(child);
            if (ruleChild->getRuleIndex() == RuleIndex) {
                return static_cast<CtxT*>(ruleChild);
            }
        }
    }
    return nullptr;
}

template <std::size_t RuleIndex, typename CtxT, typename Fn>
inline void forEachRuleChild(antlr4::ParserRuleContext* parent, Fn&& fn) {
    if (parent == nullptr) return;
    for (auto* child : parent->children) {
        if (child != nullptr && child->getTreeType() == antlr4::tree::ParseTreeType::RULE) {
            auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(child);
            if (ruleChild->getRuleIndex() == RuleIndex) {
                fn(static_cast<CtxT*>(ruleChild));
            }
        }
    }
}

std::string unmangleKeywordIdent(std::string name) {
    if (name.rfind(kKeywordIdentPrefix, 0) == 0) {
        return name.substr(kKeywordIdentPrefix.size());
    }
    return name;
}

std::string moleculePatternName(BNGParser::Molecule_patternContext* ctx) {
    if (auto* strTok = ctx->STRING(); strTok != nullptr) {
        return unmangleKeywordIdent(strTok->getText());
    }
    if (auto* kw = ctx->keyword_as_mol_name(); kw != nullptr) {
        return unmangleKeywordIdent(kw->getText());
    }
    return unmangleKeywordIdent(ctx->getText());
}

std::string componentPatternName(BNGParser::Component_patternContext* ctx) {
    if (auto* strTok = ctx->STRING(); strTok != nullptr) {
        return unmangleKeywordIdent(strTok->getText());
    }
    if (auto* intTok = ctx->INT(); intTok != nullptr) {
        return intTok->getText();
    }
    return unmangleKeywordIdent(ctx->keyword_as_component_name()->getText());
}

const bng::ast::MoleculeType* findMoleculeType(const bng::ast::Model& model, std::string_view name) {
    for (const auto& moleculeType : model.getMoleculeTypes()) {
        if (moleculeType.getName() == name) {
            return &moleculeType;
        }
    }
    return nullptr;
}

const bng::ast::ComponentType* findComponentType(const bng::ast::MoleculeType& moleculeType, std::string_view componentName) {
    for (const auto& componentType : moleculeType.getComponents()) {
        if (componentType.name == componentName) {
            return &componentType;
        }
    }
    return nullptr;
}

} // namespace

bng::ast::MoleculeType inferMoleculeTypeFromPattern(BNGParser::Molecule_patternContext* ctx) {
    const auto name = moleculePatternName(ctx);
    std::vector<bng::ast::ComponentType> components;
    if (auto* componentList = ctx->component_pattern_list()) {
        for (auto* componentPattern : componentList->component_pattern()) {
            std::vector<std::string> states;
            for (auto* state : componentPattern->state_value()) {
                states.push_back(unmangleKeywordIdent(state->getText()));
            }
            components.push_back({componentPatternName(componentPattern), std::move(states)});
        }
    }

    // BNG2 sorts inferred species-graph components before creating a new
    // molecule type.  Keep the source pattern's order for ties (notably
    // symmetric sites), but make the canonical name ordering observable to
    // both the XML writer and direct NFsim type registration.
    std::stable_sort(components.begin(), components.end(),
                     [](const bng::ast::ComponentType& left,
                        const bng::ast::ComponentType& right) {
                         return left.name < right.name;
                     });

    return bng::ast::MoleculeType(name, std::move(components), false);
}

namespace {

const bng::ast::MoleculeType& ensureInferredMoleculeType(BNGParser::Molecule_patternContext* ctx, bng::ast::Model& model) {
    const auto name = moleculePatternName(ctx);
    if (const auto* existing = findMoleculeType(model, name)) {
        return *existing;
    }

    model.addMoleculeType(inferMoleculeTypeFromPattern(ctx));
    return model.getMoleculeTypes().back();
}

} // namespace

BNGcore::PatternGraph buildPatternGraph(
    BNGParser::Species_defContext* ctx,
    ast::Model& model,
    bool treatUnspecifiedBondAsWildcard,
    bool validateExplicitBondDegree) {
    BNGcore::PatternGraph graph;
    std::unordered_map<std::string, BNGcore::Node*> bondNodesById;
    std::vector<std::string> bondIdOrder;

    // Collect direct molecule_pattern and sparse molecule_compartment children
    // in a single pass by rule index (avoids ANTLR getRuleContexts dynamic_cast).
    std::vector<BNGParser::Molecule_patternContext*> moleculePatterns;
    std::vector<BNGParser::Molecule_compartmentContext*> speciesMolComps;
    moleculePatterns.reserve(ctx->children.size());
    for (auto* child : ctx->children) {
        if (child == nullptr || child->getTreeType() != antlr4::tree::ParseTreeType::RULE) continue;
        auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(child);
        const auto ruleIdx = ruleChild->getRuleIndex();
        if (ruleIdx == BNGParser::RuleMolecule_pattern) {
            moleculePatterns.push_back(static_cast<BNGParser::Molecule_patternContext*>(ruleChild));
        } else if (ruleIdx == BNGParser::RuleMolecule_compartment) {
            speciesMolComps.push_back(static_cast<BNGParser::Molecule_compartmentContext*>(ruleChild));
        }
    }

    for (std::size_t mi = 0; mi < moleculePatterns.size(); ++mi) {
        auto* moleculePattern = moleculePatterns[mi];
        const auto& moleculeType = ensureInferredMoleculeType(moleculePattern, model);

        BNGParser::Pattern_bond_wildcardContext* molBondWildcard = nullptr;
        BNGParser::Molecule_compartmentContext* innerMolComp = nullptr;
        BNGParser::Molecule_tagContext* firstMolTag = nullptr;
        BNGParser::Component_pattern_listContext* componentList = nullptr;
        for (auto* mChild : moleculePattern->children) {
            if (mChild == nullptr || mChild->getTreeType() != antlr4::tree::ParseTreeType::RULE) continue;
            auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(mChild);
            switch (ruleChild->getRuleIndex()) {
                case BNGParser::RulePattern_bond_wildcard:
                    if (!molBondWildcard) molBondWildcard = static_cast<BNGParser::Pattern_bond_wildcardContext*>(ruleChild);
                    break;
                case BNGParser::RuleMolecule_compartment:
                    if (!innerMolComp) innerMolComp = static_cast<BNGParser::Molecule_compartmentContext*>(ruleChild);
                    break;
                case BNGParser::RuleMolecule_tag:
                    if (!firstMolTag) firstMolTag = static_cast<BNGParser::Molecule_tagContext*>(ruleChild);
                    break;
                case BNGParser::RuleComponent_pattern_list:
                    if (!componentList) componentList = static_cast<BNGParser::Component_pattern_listContext*>(ruleChild);
                    break;
                default:
                    break;
            }
        }

        const bool hasMolBondWildcard = (molBondWildcard != nullptr);
        if (hasMolBondWildcard && validateExplicitBondDegree) {
            throw std::runtime_error(
                "Molecule-level bond wildcard '" +
                molBondWildcard->getText() +
                "' is not allowed on concrete seed species molecule '" +
                moleculeType.getName() + "'");
        }
        BNGcore::Node moleculeNodeValue(model.getGraphTypeRegistry().ensureMoleculeType(moleculeType));
        auto* moleculeNode = graph.add_node(moleculeNodeValue);
        if (hasMolBondWildcard && molBondWildcard->PLUS() != nullptr) {
            moleculeNode->set_requires_any_bond(true);
        }

        // Extract per-molecule compartment from two sources:
        // 1. Inside molecule_pattern: A@CYT(x) — compartment before parentheses
        // 2. After molecule_pattern at species_def level: A(x)@CYT — suffix compartment
        // NOTE: Species-level prefix compartment (@COMP:pattern) is NOT propagated
        // to molecule nodes here. It is handled at the species level via
        // extractSpeciesCompartment() and species-level compartment filtering
        // in the group/observable matching code.
        std::string molComp;
        if (innerMolComp != nullptr) {
            // Compartment inside molecule_pattern (e.g., A@CYT(...))
            molComp = unmangleKeywordIdent(innerMolComp->STRING()->getText());
        } else if (!speciesMolComps.empty()) {
            // Compartment at species_def level after this molecule (e.g., A(...)@CYT)
            const auto moleculeEnd = moleculePattern->getStop()->getTokenIndex();
            const auto nextMoleculeStart = mi + 1 < moleculePatterns.size()
                ? moleculePatterns[mi + 1]->getStart()->getTokenIndex()
                : ctx->getStop()->getTokenIndex() + 1;
            const auto suffixCompartment = std::find_if(
                speciesMolComps.begin(), speciesMolComps.end(),
                [&](const auto* candidate) {
                    const auto* start = candidate->getStart();
                    return start != nullptr &&
                           start->getTokenIndex() > moleculeEnd &&
                           start->getTokenIndex() < nextMoleculeStart;
                });
            if (suffixCompartment != speciesMolComps.end() &&
                *suffixCompartment != nullptr) {
                molComp = unmangleKeywordIdent((*suffixCompartment)->STRING()->getText());
            }
        }
        if (!molComp.empty()) {
            moleculeNode->set_compartment(molComp);
        }

        // Extract molecule-level correspondence tag (e.g., A(x)%1 or A%1(x)).
        // Leading %x: / %x:: scope prefixes belong to species-level local function
        // scopes and must not be duplicated onto molecule nodes.
        if (firstMolTag != nullptr) {
            std::string tag = firstMolTag->getText();
            if (!tag.empty() && tag[0] == '%') {
                tag = tag.substr(1);
            }
            if (!tag.empty()) {
                moleculeNode->set_label_tag(unmangleKeywordIdent(tag));
            }
        }

        if (componentList != nullptr) {
            forEachRuleChild<BNGParser::RuleComponent_pattern, BNGParser::Component_patternContext>(
                componentList, [&](BNGParser::Component_patternContext* componentPattern) {
                const auto componentName = componentPatternName(componentPattern);
                const auto* componentType = findComponentType(moleculeType, componentName);
                if (componentType == nullptr) {
                    throw std::runtime_error(
                        "Undeclared component '" + componentName + "' on molecule type '" +
                        moleculeType.getName() + "'");
                }

                BNGcore::Node componentNodeValue(model.getGraphTypeRegistry().ensureComponentType(moleculeType, *componentType));
                auto* componentNode = graph.add_node(componentNodeValue);
                graph.add_edge(moleculeNode, componentNode);

                BNGParser::State_valueContext* firstStateVal = nullptr;
                BNGParser::Component_labelContext* firstCompLabel = nullptr;
                bool handledBond = false;
                for (auto* cChild : componentPattern->children) {
                    if (cChild == nullptr || cChild->getTreeType() != antlr4::tree::ParseTreeType::RULE) continue;
                    auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(cChild);
                    switch (ruleChild->getRuleIndex()) {
                        case BNGParser::RuleState_value:
                            if (!firstStateVal) firstStateVal = static_cast<BNGParser::State_valueContext*>(ruleChild);
                            break;
                        case BNGParser::RuleComponent_label:
                            if (!firstCompLabel) firstCompLabel = static_cast<BNGParser::Component_labelContext*>(ruleChild);
                            break;
                        case BNGParser::RuleBond_spec: {
                            auto* bondSpec = static_cast<BNGParser::Bond_specContext*>(ruleChild);
                            if (auto* bondIdCtx = findFirstRuleChild<BNGParser::RuleBond_id, BNGParser::Bond_idContext>(bondSpec);
                                bondIdCtx != nullptr) {
                                const auto bondId = unmangleKeywordIdent(bondIdCtx->getText());
                                auto* bondNode = bondNodesById[bondId];
                                if (bondNode == nullptr) {
                                    BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                                    bondNode = graph.add_node(bondNodeValue);
                                    bondNode->set_state(BNGcore::BOUND_STATE);
                                    bondNodesById[bondId] = bondNode;
                                    bondIdOrder.push_back(bondId);
                                }
                                graph.add_edge(componentNode, bondNode);
                                handledBond = true;
                            } else if (bondSpec->PLUS() != nullptr) {
                                BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                                auto* bondNode = graph.add_node(bondNodeValue);
                                bondNode->set_state(BNGcore::BOUND_STATE);
                                graph.add_edge(componentNode, bondNode);
                                handledBond = true;
                            } else if (bondSpec->QMARK() != nullptr) {
                                BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                                auto* bondNode = graph.add_node(bondNodeValue);
                                BNGcore::BondState wildcardState(BNGcore::BOND_STATE_TYPE, BNGcore::WILDCARD_STRING);
                                bondNode->set_state(wildcardState);
                                graph.add_edge(componentNode, bondNode);
                                handledBond = true;
                            } else if (bondSpec->DOT() != nullptr) {
                                BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                                auto* bondNode = graph.add_node(bondNodeValue);
                                bondNode->set_state(BNGcore::UNBOUND_STATE);
                                graph.add_edge(componentNode, bondNode);
                                handledBond = true;
                            }
                            break;
                        }
                        default:
                            break;
                    }
                }

                const auto& runtimeStateType = componentNode->get_type().get_state_type();
                if (const auto* labelStateType = runtimeStateType.asLabelStateType()) {
                    if (firstStateVal != nullptr) {
                        const std::string stateText = unmangleKeywordIdent(firstStateVal->getText());
                        BNGcore::LabelState state(*labelStateType, stateText);
                        componentNode->set_state(state);
                        if (stateText == "?") {
                            componentNode->set_explicit_state_wildcard(true);
                        }
                    } else {
                        // No state specified in pattern → wildcard (matches any state)
                        // Use "?" which LabelState::operator== treats as wildcard
                        BNGcore::LabelState wildcardState(*labelStateType, "?");
                        componentNode->set_state(wildcardState);
                    }
                }

                if (!handledBond) {
                    BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                    auto* bondNode = graph.add_node(bondNodeValue);
                    if (treatUnspecifiedBondAsWildcard) {
                        BNGcore::BondState wildcardState(BNGcore::BOND_STATE_TYPE, BNGcore::WILDCARD_STRING);
                        bondNode->set_state(wildcardState);
                    } else {
                        bondNode->set_state(BNGcore::UNBOUND_STATE);
                    }
                    graph.add_edge(componentNode, bondNode);
                }

                // Extract component label/tag (e.g., %1, %2)
                if (firstCompLabel != nullptr) {
                    std::string tag = firstCompLabel->getText();
                    // Strip leading % sign
                    if (!tag.empty() && tag[0] == '%') {
                        tag = tag.substr(1);
                    }
                    componentNode->set_label_tag(unmangleKeywordIdent(tag));
                }
            });
        }
    }

    if (validateExplicitBondDegree) {
        for (const auto& bondId : bondIdOrder) {
            const auto* bondNode = bondNodesById.at(bondId);
            const auto endpoints = bondNode->in_degree();
            // Reject 3-way+ hyperedge bonds (more than 2 binding sites on one
            // bond label). Single-ended seed bond metadata (in_degree == 1) is
            // preserved for legacy NFsim AST adapter compatibility.
            if (endpoints > 2) {
                throw std::runtime_error(
                    "Invalid bond '!" + bondId + "' binds more than 2 components (" +
                    std::to_string(endpoints) + ") in species graph");
            }
        }
    }

    return graph;
}

std::string extractSpeciesCompartment(BNGParser::Species_defContext* ctx) {
    if (ctx == nullptr) {
        return {};
    }

    // First, check for explicit species-level prefix compartment: @COMP: or @COMP::
    if (auto* pref = findFirstRuleChild<BNGParser::RuleSpecies_compartment_prefix, BNGParser::Species_compartment_prefixContext>(ctx);
        pref != nullptr && pref->STRING() != nullptr) {
        return unmangleKeywordIdent(pref->STRING()->getText());
    }

    // Next, check for an explicit species-level suffix `(AT STRING)` token
    // directly on `species_def` (outside `molecule_compartment` children).
    // For multi-molecule patterns with per-molecule compartments such as
    // `R(l,c!1)@PM.A(r!1)@CP`, the trailing `@CP` belongs to the last
    // `molecule_compartment` and must not be mistaken for a species-level
    // override.
    if (ctx->AT() != nullptr && ctx->STRING() != nullptr) {
        return unmangleKeywordIdent(ctx->STRING()->getText());
    }

    // Finally, infer from per-molecule compartments (both `A@C(...)` and
    // `A(...)@C` forms). Return the shared compartment only when all annotated
    // molecules agree; otherwise leave empty so 2D-surface precedence inference
    // resolves the complex compartment from the model's compartment hierarchy.
    std::vector<BNGParser::Molecule_patternContext*> moleculePatterns;
    std::vector<BNGParser::Molecule_compartmentContext*> speciesMolComps;
    moleculePatterns.reserve(ctx->children.size());
    for (auto* child : ctx->children) {
        if (child == nullptr || child->getTreeType() != antlr4::tree::ParseTreeType::RULE) continue;
        auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(child);
        const auto ruleIdx = ruleChild->getRuleIndex();
        if (ruleIdx == BNGParser::RuleMolecule_pattern) {
            moleculePatterns.push_back(static_cast<BNGParser::Molecule_patternContext*>(ruleChild));
        } else if (ruleIdx == BNGParser::RuleMolecule_compartment) {
            speciesMolComps.push_back(static_cast<BNGParser::Molecule_compartmentContext*>(ruleChild));
        }
    }
    std::string inferredCompartment;
    bool allSame = true;
    for (std::size_t mi = 0; mi < moleculePatterns.size(); ++mi) {
        auto* molPattern = moleculePatterns[mi];
        if (molPattern == nullptr) continue;

        std::string molCompartment;
        if (auto* innerComp = findFirstRuleChild<BNGParser::RuleMolecule_compartment, BNGParser::Molecule_compartmentContext>(molPattern);
            innerComp != nullptr && innerComp->STRING() != nullptr) {
            molCompartment = unmangleKeywordIdent(innerComp->STRING()->getText());
        } else if (!speciesMolComps.empty()) {
            const auto moleculeEnd = molPattern->getStop()->getTokenIndex();
            const auto nextMoleculeStart = mi + 1 < moleculePatterns.size()
                ? moleculePatterns[mi + 1]->getStart()->getTokenIndex()
                : ctx->getStop()->getTokenIndex() + 1;
            const auto suffixCompartment = std::find_if(
                speciesMolComps.begin(), speciesMolComps.end(),
                [&](const auto* candidate) {
                    const auto* start = candidate->getStart();
                    return start != nullptr &&
                           start->getTokenIndex() > moleculeEnd &&
                           start->getTokenIndex() < nextMoleculeStart;
                });
            if (suffixCompartment != speciesMolComps.end() &&
                *suffixCompartment != nullptr &&
                (*suffixCompartment)->STRING() != nullptr) {
                molCompartment = unmangleKeywordIdent((*suffixCompartment)->STRING()->getText());
            }
        }

        if (inferredCompartment.empty() && !molCompartment.empty()) {
            inferredCompartment = molCompartment;
        } else if (!molCompartment.empty() && molCompartment != inferredCompartment) {
            allSame = false;
            break;
        }
    }

    return allSame ? inferredCompartment : std::string();
}

bool isSpeciesCompartmentPrefix(BNGParser::Species_defContext* ctx) {
    if (ctx == nullptr) return false;
    return findFirstRuleChild<BNGParser::RuleSpecies_compartment_prefix, BNGParser::Species_compartment_prefixContext>(ctx) != nullptr;
}

namespace {

inline bool isAsciiIdentStart(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

inline bool isAsciiIdentChar(char c) noexcept {
    return isAsciiIdentStart(c) || (c >= '0' && c <= '9');
}

inline bool isAsciiDigit(char c) noexcept {
    return c >= '0' && c <= '9';
}

// Fast-path parser for plain species patterns whose molecule and component
// types are already declared in `model` (e.g. `A(x~p)`, `@c:A(b!1).B(a!1)`).
// Returns std::nullopt to delegate any exotic syntax, undeclared molecule/
// component, suffix compartment, tag, or bond wildcard to the ANTLR4 parser.
std::optional<ParsedSpeciesPattern> tryFastParseSpeciesPattern(
    std::string_view text,
    ast::Model& model,
    const SpeciesPatternParseOptions& options) {
    std::size_t pos = 0;
    std::size_t end = text.size();
    while (pos < end && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) ++pos;
    while (end > pos && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r' || text[end - 1] == '\n')) --end;
    if (pos == end) return std::nullopt;

    // Quickly reject constructs handled by ANTLR4 (tags/scopes, wildcards, quotes, comments).
    for (std::size_t i = pos; i < end; ++i) {
        const char c = text[i];
        if (c == '%' || c == '$' || c == '*' || c == '?' || c == '+' || c == '#' || c == '\'' || c == '"') {
            return std::nullopt;
        }
    }

    auto skipWs = [&]() noexcept {
        while (pos < end && (text[pos] == ' ' || text[pos] == '\t')) ++pos;
    };

    std::string speciesComp;
    bool compIsPrefix = false;
    if (text[pos] == '@') {
        ++pos;
        const std::size_t compStart = pos;
        if (pos >= end || !isAsciiIdentStart(text[pos])) return std::nullopt;
        ++pos;
        while (pos < end && isAsciiIdentChar(text[pos])) ++pos;
        const std::string_view compView = text.substr(compStart, pos - compStart);
        if (compView.rfind(kKeywordIdentPrefix, 0) == 0) return std::nullopt;
        if (pos >= end || text[pos] != ':') return std::nullopt;
        ++pos;
        if (pos < end && text[pos] == ':') ++pos;
        skipWs();
        speciesComp.assign(compView.data(), compView.size());
        compIsPrefix = true;
    }

    BNGcore::PatternGraph graph;
    std::vector<std::pair<std::string_view, BNGcore::Node*>> bondNodes;
    auto& typeReg = model.getGraphTypeRegistry();
    bool sawMolecule = false;

    while (pos < end) {
        skipWs();
        const std::size_t molStart = pos;
        if (pos >= end || !isAsciiIdentStart(text[pos])) return std::nullopt;
        ++pos;
        while (pos < end && isAsciiIdentChar(text[pos])) ++pos;
        const std::string_view molName = text.substr(molStart, pos - molStart);
        if (molName.rfind(kKeywordIdentPrefix, 0) == 0) return std::nullopt;
        const auto* molType = findMoleculeType(model, molName);
        if (molType == nullptr) return std::nullopt;

        BNGcore::Node moleculeNodeValue(typeReg.ensureMoleculeType(*molType));
        auto* moleculeNode = graph.add_node(moleculeNodeValue);
        sawMolecule = true;

        if (pos < end && text[pos] == '(') {
            ++pos;
            skipWs();
            if (pos < end && text[pos] == ')') {
                ++pos;
            } else {
                while (true) {
                    skipWs();
                    const std::size_t cStart = pos;
                    if (pos >= end || !isAsciiIdentChar(text[pos])) return std::nullopt;
                    while (pos < end && isAsciiIdentChar(text[pos])) ++pos;
                    const std::string_view compName = text.substr(cStart, pos - cStart);
                    if (compName.rfind(kKeywordIdentPrefix, 0) == 0) return std::nullopt;
                    const auto* compType = findComponentType(*molType, compName);
                    if (compType == nullptr) return std::nullopt;

                    std::string_view stateView;
                    bool hasState = false;
                    if (pos < end && text[pos] == '~') {
                        ++pos;
                        const std::size_t sStart = pos;
                        if (pos >= end || !isAsciiIdentChar(text[pos])) return std::nullopt;
                        while (pos < end && isAsciiIdentChar(text[pos])) ++pos;
                        stateView = text.substr(sStart, pos - sStart);
                        if (stateView.rfind(kKeywordIdentPrefix, 0) == 0) return std::nullopt;
                        hasState = true;
                        if (pos < end && text[pos] == '~') return std::nullopt;
                        if (!compType->allowedStates.empty()) {
                            bool foundState = false;
                            for (const auto& allowed : compType->allowedStates) {
                                if (allowed == stateView) {
                                    foundState = true;
                                    break;
                                }
                            }
                            if (!foundState) return std::nullopt;
                        }
                    }

                    std::string_view bondId;
                    if (pos < end && text[pos] == '!') {
                        ++pos;
                        const std::size_t bStart = pos;
                        if (pos >= end || !isAsciiDigit(text[pos])) return std::nullopt;
                        while (pos < end && isAsciiDigit(text[pos])) ++pos;
                        bondId = text.substr(bStart, pos - bStart);
                        if (pos < end && text[pos] == '!') return std::nullopt;
                    }

                    BNGcore::Node componentNodeValue(typeReg.ensureComponentType(*molType, *compType));
                    auto* componentNode = graph.add_node(componentNodeValue);
                    graph.add_edge(moleculeNode, componentNode);

                    const auto& runtimeStateType = componentNode->get_type().get_state_type();
                    if (const auto* labelStateType = runtimeStateType.asLabelStateType()) {
                        if (hasState) {
                            BNGcore::LabelState state(*labelStateType, std::string(stateView));
                            componentNode->set_state(state);
                        } else {
                            BNGcore::LabelState wildcardState(*labelStateType, "?");
                            componentNode->set_state(wildcardState);
                        }
                    }

                    if (!bondId.empty()) {
                        BNGcore::Node* bondNode = nullptr;
                        for (const auto& [bid, bn] : bondNodes) {
                            if (bid == bondId) {
                                bondNode = bn;
                                break;
                            }
                        }
                        if (bondNode == nullptr) {
                            BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                            bondNode = graph.add_node(bondNodeValue);
                            bondNode->set_state(BNGcore::BOUND_STATE);
                            bondNodes.emplace_back(bondId, bondNode);
                        }
                        graph.add_edge(componentNode, bondNode);
                    } else {
                        BNGcore::Node bondNodeValue(BNGcore::BOND_NODE_TYPE);
                        auto* bondNode = graph.add_node(bondNodeValue);
                        if (options.treatUnspecifiedBondAsWildcard) {
                            BNGcore::BondState wildcardState(BNGcore::BOND_STATE_TYPE, BNGcore::WILDCARD_STRING);
                            bondNode->set_state(wildcardState);
                        } else {
                            bondNode->set_state(BNGcore::UNBOUND_STATE);
                        }
                        graph.add_edge(componentNode, bondNode);
                    }

                    skipWs();
                    if (pos < end && text[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (pos < end && text[pos] == ')') {
                        ++pos;
                        break;
                    }
                    return std::nullopt;
                }
            }
        }
        skipWs();
        if (pos == end) break;
        if (text[pos] == '.') {
            ++pos;
            if (pos >= end) return std::nullopt;
            continue;
        }
        return std::nullopt;
    }

    if (!sawMolecule) return std::nullopt;
    return ParsedSpeciesPattern{
        std::move(graph),
        std::move(speciesComp),
        compIsPrefix};
}

} // namespace

std::optional<ParsedSpeciesPattern> parseSpeciesPattern(
    const std::string& text, ast::Model& model,
    const SpeciesPatternParseOptions& options) {
    if (auto fast = tryFastParseSpeciesPattern(text, model, options)) {
        return fast;
    }
    const std::string normalizedText = normalizeSpeciesPatternForParser(text);
    antlr4::ANTLRInputStream input(normalizedText);
    BNGLexer lexer(&input);
    if (!options.reportSyntaxErrors) lexer.removeErrorListeners();
    antlr4::CommonTokenStream tokens(&lexer);
    BNGParser parser(&tokens);
    if (!options.reportSyntaxErrors) parser.removeErrorListeners();

    auto* species = parser.species_def();
    if (species == nullptr || parser.getNumberOfSyntaxErrors() != 0 ||
        (options.requireFullInput && tokens.LA(1) != antlr4::Token::EOF)) {
        return std::nullopt;
    }
    // Braced initialization evaluates left to right: graph construction
    // (which may infer molecule types into `model`) runs first.
    return ParsedSpeciesPattern{
        buildPatternGraph(species, model, options.treatUnspecifiedBondAsWildcard),
        extractSpeciesCompartment(species),
        isSpeciesCompartmentPrefix(species)};
}

std::optional<ObservablePatternSyntax> parseObservablePatternSyntax(
    const std::string& text, ast::Model& model) {
    const std::string normalizedText = normalizeSpeciesPatternForParser(text);
    antlr4::ANTLRInputStream input(normalizedText);
    BNGLexer lexer(&input);
    antlr4::CommonTokenStream tokens(&lexer);
    BNGParser parser(&tokens);
    auto* pattern = parser.observable_pattern();
    if (pattern == nullptr || parser.getNumberOfSyntaxErrors() != 0) {
        return std::nullopt;
    }
    ObservablePatternSyntax syntax;
    if (auto* species = pattern->species_def(); species != nullptr) {
        syntax.species = ParsedSpeciesPattern{
            buildPatternGraph(species, model, false),
            extractSpeciesCompartment(species),
            isSpeciesCompartmentPrefix(species)};
    }
    if (pattern->STRING() != nullptr) syntax.moleculeName = unmangleKeywordIdentifier(pattern->STRING()->getText());
    if (pattern->INT() != nullptr) syntax.quantity = pattern->INT()->getText();
    if (pattern->EQUALS() != nullptr) syntax.relation = "==";
    else if (pattern->NOT_EQUALS() != nullptr) syntax.relation = "!=";
    else if (pattern->GTE() != nullptr) syntax.relation = ">=";
    else if (pattern->GT() != nullptr) syntax.relation = ">";
    else if (pattern->LTE() != nullptr) syntax.relation = "<=";
    else if (pattern->LT() != nullptr) syntax.relation = "<";
    return syntax;
}

} // namespace bng::parser
