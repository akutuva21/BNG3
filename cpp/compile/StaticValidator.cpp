#include "compile/StaticValidator.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "ast/Model.hpp"
#include "ast/RxnList.hpp"
#include "ast/SpeciesList.hpp"
#include "compile/Document.hpp"
#include "core/IdentityContract.hpp"
#include "io/JsonUtils.hpp"

namespace bng::compile {

namespace {

// Extract molecule names from a BNGL pattern string (outside parentheses/compartments).
void countMoleculesInPattern(const std::string& pattern, std::map<std::string, int>& counts) {
    if (pattern.empty() || pattern == "0") return;
    // Strip leading @Comp: or @Comp:: prefix
    std::size_t pos = 0;
    while (pos < pattern.size() && (pattern[pos] == ' ' || pattern[pos] == '\t')) ++pos;
    if (pos < pattern.size() && pattern[pos] == '@') {
        const auto colon = pattern.find(':', pos);
        if (colon != std::string::npos) {
            pos = colon + 1;
            if (pos < pattern.size() && pattern[pos] == ':') ++pos;
        }
    }
    if (pos < pattern.size() && pattern[pos] == '$') ++pos;

    int parenDepth = 0;
    std::string cur;
    auto flushMol = [&]() {
        if (cur.empty()) return;
        // Strip leading %tag: if present
        std::string token = cur;
        if (!token.empty() && token[0] == '%') {
            const auto cpos = token.find(':');
            if (cpos != std::string::npos) token = token.substr(cpos + 1);
        }
        // Molecule name is prefix up to '(', '@', '%', or whitespace
        std::size_t end = 0;
        while (end < token.size() &&
               (std::isalnum(static_cast<unsigned char>(token[end])) || token[end] == '_')) {
            ++end;
        }
        if (end > 0) {
            const std::string name = token.substr(0, end);
            if (name != "0") {
                counts[name] += 1;
            }
        }
        cur.clear();
    };

    for (std::size_t i = pos; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == '(') {
            ++parenDepth;
            cur.push_back(c);
        } else if (c == ')') {
            if (parenDepth > 0) --parenDepth;
            cur.push_back(c);
        } else if (c == '.' && parenDepth == 0) {
            flushMol();
        } else if ((c == ' ' || c == '\t') && parenDepth == 0) {
            continue;
        } else {
            cur.push_back(c);
        }
    }
    flushMol();
}

// Check bond label pairing in a BNGL pattern string (numeric/named bond indices must occur exactly twice).
std::vector<std::string> findDanglingBonds(const std::string& pattern) {
    std::map<std::string, int> bondCounts;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] != '!') continue;
        if (i + 1 >= pattern.size()) continue;
        const char next = pattern[i + 1];
        if (next == '+' || next == '?') continue;
        std::size_t j = i + 1;
        while (j < pattern.size() &&
               (std::isalnum(static_cast<unsigned char>(pattern[j])) || pattern[j] == '_')) {
            ++j;
        }
        if (j > i + 1) {
            bondCounts[pattern.substr(i + 1, j - i - 1)] += 1;
            i = j - 1;
        }
    }
    std::vector<std::string> bad;
    for (const auto& [label, cnt] : bondCounts) {
        if (cnt != 2) {
            bad.push_back(label);
        }
    }
    return bad;
}

std::vector<std::string> extractCompartmentRefs(const std::string& pattern) {
    std::vector<std::string> refs;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] != '@') continue;
        std::size_t j = i + 1;
        while (j < pattern.size() &&
               (std::isalnum(static_cast<unsigned char>(pattern[j])) || pattern[j] == '_')) {
            ++j;
        }
        if (j > i + 1) {
            refs.push_back(pattern.substr(i + 1, j - i - 1));
            i = j - 1;
        }
    }
    return refs;
}

void accumulateStoichiometry(
    const ast::SpeciesGraph& graph,
    std::map<std::string, int>& counts) {
    const auto& nodes = graph.getGraph().node_vector();
    if (!nodes.empty()) {
        bool foundAny = false;
        for (const BNGcore::Node* node : nodes) {
            if (node != nullptr && bng::identity::isMoleculeNode(*node)) {
                const std::string& name = node->get_type().get_type_name();
                if (!name.empty() && name != "0") {
                    counts[name] += 1;
                    foundAny = true;
                }
            }
        }
        if (foundAny) return;
    }
    const std::string text = graph.toString();
    if (!text.empty() && text != "0") {
        countMoleculesInPattern(text, counts);
    }
}

bool compareMoleculeCounts(
    const std::map<std::string, int>& reactantCounts,
    const std::map<std::string, int>& productCounts,
    std::string& outDescription,
    std::map<std::string, int>& outDeltas) {
    outDescription.clear();
    outDeltas.clear();

    auto rIt = reactantCounts.begin();
    auto pIt = productCounts.begin();
    const auto rEnd = reactantCounts.end();
    const auto pEnd = productCounts.end();
    bool hasDiff = false;

    while (rIt != rEnd || pIt != pEnd) {
        const std::string* molPtr = nullptr;
        int rc = 0;
        int pc = 0;
        if (pIt == pEnd || (rIt != rEnd && rIt->first < pIt->first)) {
            molPtr = &rIt->first;
            rc = rIt->second;
            ++rIt;
        } else if (rIt == rEnd || pIt->first < rIt->first) {
            molPtr = &pIt->first;
            pc = pIt->second;
            ++pIt;
        } else {
            molPtr = &rIt->first;
            rc = rIt->second;
            pc = pIt->second;
            ++rIt;
            ++pIt;
        }
        if (rc != pc) {
            const int delta = pc - rc;
            outDeltas.emplace(*molPtr, delta);
            if (hasDiff) outDescription.append(", ", 2);
            hasDiff = true;
            outDescription.append(*molPtr);
            outDescription.append(": ", 2);
            io::detail::appendInt(outDescription, rc);
            outDescription.append(" -> ", 4);
            io::detail::appendInt(outDescription, pc);
            outDescription.append(" (", 2);
            if (delta > 0) outDescription.push_back('+');
            io::detail::appendInt(outDescription, delta);
            outDescription.push_back(')');
        }
    }
    return hasDiff;
}

std::string cleanRuleDisplayName(const ast::ReactionRule& rule, std::size_t idx) {
    std::string name = !rule.getLabel().empty() ? rule.getLabel() : rule.getRuleName();
    while (!name.empty() && (name.back() == ':' || name.back() == ' ' || name.back() == '\t')) {
        name.pop_back();
    }
    if (name.empty()) {
        name = !rule.getRuleName().empty() ? rule.getRuleName() : ("Rule_" + std::to_string(idx + 1));
    }
    return name;
}

void pushDiag(StaticValidationReport& report, StaticDiagnostic d) {
    if (d.severity == "error") ++report.errorCount;
    else if (d.severity == "warning") ++report.warningCount;
    else ++report.infoCount;
    report.diagnostics.push_back(std::move(d));
}

} // namespace

StaticValidationReport StaticValidator::validate(
    const ast::Model& model,
    const Document* /*doc*/,
    const StaticValidationOptions& options) {
    StaticValidationReport report;

    // 1. Observables presence
    if (options.checkObservables && model.getObservables().empty()) {
        pushDiag(report, {
            "warning",
            "MISSING_OBSERVABLES",
            "validate",
            "No observables defined. Add at least one observable to inspect simulation output.",
            "Add a 'begin observables ... end observables' block.",
            "observables"
        });
    }

    // 2. Seed species presence when rules exist
    if (!model.getReactionRules().empty() && model.getSeedSpecies().empty()) {
        pushDiag(report, {
            "warning",
            "ZERO_SEED_SPECIES",
            "validate",
            "Model defines reaction rules but no seed species.",
            "Add initial concentrations in 'begin seed species'.",
            "seed_species"
        });
    }

    // 3. Parameters: non-finite values, unusual magnitudes, duplicates
    {
        std::unordered_set<std::string> seenParams;
        for (const auto& p : model.getParameters().all()) {
            const std::string& name = p.getName();
            if (options.checkDuplicates && !seenParams.insert(name).second) {
                pushDiag(report, {
                    "warning",
                    "DUPLICATE_PARAMETER",
                    "validate",
                    "Parameter '" + name + "' is defined more than once.",
                    "Remove or rename the duplicate parameter definition.",
                    name
                });
            }
            const double val = p.getValue();
            if (!std::isfinite(val)) {
                pushDiag(report, {
                    "error",
                    "NON_FINITE_PARAMETER",
                    "validate",
                    "Parameter '" + name + "' evaluates to a non-finite number.",
                    "Check the parameter expression for division by zero or overflow.",
                    name
                });
            } else if (options.checkParameterMagnitudes && val != 0.0 &&
                       (std::abs(val) >= 1e6 || std::abs(val) <= 1e-6)) {
                char numBuf[32];
                const int n = std::snprintf(numBuf, sizeof(numBuf), "%.6g", val);
                std::string msg = "Parameter '" + name + "' has an unusual magnitude (";
                if (n > 0) msg.append(numBuf, static_cast<std::size_t>(n));
                msg.append(").");
                pushDiag(report, {
                    "warning",
                    "UNUSUAL_PARAMETER_MAGNITUDE",
                    "validate",
                    std::move(msg),
                    "Verify units and scaling for numerical stability.",
                    name
                });
            }
        }
    }

    // 4. Molecule types: duplicates & symmetric sites
    {
        std::unordered_set<std::string> seenMols;
        for (const auto& mt : model.getMoleculeTypes()) {
            const std::string& mname = mt.getName();
            if (options.checkDuplicates && !seenMols.insert(mname).second) {
                pushDiag(report, {
                    "error",
                    "DUPLICATE_MOLECULE_TYPE",
                    "validate",
                    "Molecule type '" + mname + "' is declared multiple times.",
                    "Keep a single declaration for '" + mname + "'.",
                    mname
                });
            }
            if (options.checkSymmetricSites) {
                std::unordered_map<std::string, int> compCounts;
                for (const auto& c : mt.getComponents()) {
                    compCounts[c.name] += 1;
                }
                for (const auto& [cname, cnt] : compCounts) {
                    if (cnt > 1) {
                        pushDiag(report, {
                            "info",
                            "SYMMETRIC_SITE",
                            "validate",
                            "Molecule type '" + mname + "' has " + std::to_string(cnt) +
                                " identical '" + cname + "' sites (symmetry factors apply).",
                            "Ensure reaction rate constants account for site multiplicity.",
                            mname + "(" + cname + ")"
                        });
                    }
                }
            }
        }
    }

    // 5. Compartments: duplicates and undeclared references
    std::unordered_set<std::string> declaredComps;
    for (const auto& c : model.getCompartments()) {
        if (options.checkDuplicates && !declaredComps.insert(c.getName()).second) {
            pushDiag(report, {
                "error",
                "DUPLICATE_COMPARTMENT",
                "validate",
                "Compartment '" + c.getName() + "' is declared multiple times.",
                "Keep a single declaration for compartment '" + c.getName() + "'.",
                c.getName()
            });
        }
    }

    auto checkPattern = [&](const std::string& pat, const std::string& entity) {
        if (options.checkDanglingBonds) {
            for (const auto& badBond : findDanglingBonds(pat)) {
                pushDiag(report, {
                    "error",
                    "DANGLING_BOND_INDEX",
                    "validate",
                    "Bond index '!" + badBond + "' in '" + entity + "' is not paired (must appear exactly twice).",
                    "Pair bond '!" + badBond + "' on a second component or remove it.",
                    entity
                });
            }
        }
        if (options.checkCompartments) {
            for (const auto& cref : extractCompartmentRefs(pat)) {
                if (declaredComps.find(cref) == declaredComps.end()) {
                    pushDiag(report, {
                        "error",
                        "UNDEFINED_COMPARTMENT",
                        "validate",
                        "Reference to undeclared compartment '@" + cref + "' in '" + entity + "'.",
                        "Declare '" + cref + "' in 'begin compartments'.",
                        entity
                    });
                }
            }
        }
    };

    auto checkCompartmentName = [&](const std::string& cref, const std::string& entity) {
        if (options.checkCompartments && !cref.empty() && declaredComps.find(cref) == declaredComps.end()) {
            pushDiag(report, {
                "error",
                "UNDEFINED_COMPARTMENT",
                "validate",
                "Reference to undeclared compartment '@" + cref + "' in '" + entity + "'.",
                "Declare '" + cref + "' in 'begin compartments'.",
                entity
            });
        }
    };

    for (const auto& sp : model.getSeedSpecies()) {
        checkPattern(sp.getPattern(), sp.getPattern());
        checkCompartmentName(sp.getCompartment(), sp.getPattern());
    }
    for (const auto& obs : model.getObservables()) {
        for (const auto& pat : obs.getPatterns()) {
            checkPattern(pat, obs.getName());
        }
    }

    // 6. Reaction rules: pattern checks + AST-backed mass-balance check
    auto checkSpeciesGraphPattern = [&](const ast::SpeciesGraph& sg, const std::string& entity) {
        const auto& nodes = sg.getGraph().node_vector();
        if (nodes.empty()) {
            checkPattern(sg.toString(), entity);
            return;
        }
        // PatternGraph::get_BNG2_string() never emits '@' compartments and emits
        // numeric '!N' bond indices exactly twice for degree-2 bound link nodes.
        // Only materialize the string if a malformed hyper-bond (in_degree > 2) exists.
        if (options.checkDanglingBonds) {
            for (const BNGcore::Node* node : nodes) {
                if (node != nullptr && bng::identity::isBondNode(*node) &&
                    !node->get_state().is_wildcard() &&
                    node->get_state() == BNGcore::BOUND_STATE &&
                    node->in_degree() > 2) {
                    checkPattern(sg.toString(), entity);
                    return;
                }
            }
        }
    };

    for (std::size_t idx = 0; idx < model.getReactionRules().size(); ++idx) {
        const auto& rule = model.getReactionRules()[idx];
        const std::string rname = cleanRuleDisplayName(rule, idx);

        std::map<std::string, int> reactantCounts;
        std::map<std::string, int> productCounts;
        for (const auto& rp : rule.getReactantPatterns()) {
            checkSpeciesGraphPattern(rp, rname);
            checkCompartmentName(rp.getCompartment(), rname);
            accumulateStoichiometry(rp, reactantCounts);
        }
        for (const auto& pp : rule.getProductPatterns()) {
            checkSpeciesGraphPattern(pp, rname);
            checkCompartmentName(pp.getCompartment(), rname);
            accumulateStoichiometry(pp, productCounts);
        }

        if (options.checkMassBalance) {
            std::string desc;
            std::map<std::string, int> deltas;
            if (compareMoleculeCounts(reactantCounts, productCounts, desc, deltas)) {
                pushDiag(report, {
                    "warning",
                    "MASS_BALANCE_IMBALANCE",
                    "mass_balance",
                    "Rule '" + rname + "' has molecule imbalance (open-system synthesis/degradation): " + desc,
                    "Verify whether molecule creation/destruction is intentional.",
                    rname
                });
            }
        }
    }

    return report;
}

std::vector<MassBalanceIssue> StaticValidator::checkMassBalance(
    const ast::Model& model,
    const ast::SpeciesList* species,
    const ast::RxnList* reactions) {
    std::vector<MassBalanceIssue> issues;

    const auto& rules = model.getReactionRules();
    for (std::size_t idx = 0; idx < rules.size(); ++idx) {
        const auto& rule = rules[idx];
        const std::string rname = cleanRuleDisplayName(rule, idx);

        std::map<std::string, int> reactantCounts;
        std::map<std::string, int> productCounts;
        for (const auto& rp : rule.getReactantPatterns()) {
            accumulateStoichiometry(rp, reactantCounts);
        }
        for (const auto& pp : rule.getProductPatterns()) {
            accumulateStoichiometry(pp, productCounts);
        }

        std::string desc;
        std::map<std::string, int> deltas;
        if (compareMoleculeCounts(reactantCounts, productCounts, desc, deltas)) {
            MassBalanceIssue item;
            item.ruleName = rname;
            item.issue = "Molecule imbalance detected: " + desc;
            item.severity = "warning";
            item.source = "rule";
            item.deltas = std::move(deltas);
            issues.push_back(std::move(item));
        }
    }

    if (species != nullptr && reactions != nullptr) {
        const auto& allRxns = reactions->all();
        for (std::size_t idx = 0; idx < allRxns.size(); ++idx) {
            const auto& rxn = allRxns[idx];
            std::map<std::string, int> reactantCounts;
            std::map<std::string, int> productCounts;
            for (const std::size_t sIdx : rxn.getReactants()) {
                if (sIdx < species->size()) {
                    accumulateStoichiometry(species->get(sIdx).getSpeciesGraph(), reactantCounts);
                }
            }
            for (const std::size_t sIdx : rxn.getProducts()) {
                if (sIdx < species->size()) {
                    accumulateStoichiometry(species->get(sIdx).getSpeciesGraph(), productCounts);
                }
            }

            std::string desc;
            std::map<std::string, int> deltas;
            if (compareMoleculeCounts(reactantCounts, productCounts, desc, deltas)) {
                std::string name = !rxn.getOriginRuleName().empty()
                    ? rxn.getOriginRuleName()
                    : (!rxn.getLabel().empty() ? rxn.getLabel() : ("Rxn_" + std::to_string(idx + 1)));
                MassBalanceIssue item;
                item.ruleName = std::move(name);
                item.issue = "Molecule imbalance in expanded reaction: " + desc;
                item.severity = "warning";
                item.source = "reaction";
                item.deltas = std::move(deltas);
                issues.push_back(std::move(item));
            }
        }
    }

    return issues;
}

} // namespace bng::compile
