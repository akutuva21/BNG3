#include "compile/SymbolLiveness.hpp"

#include <algorithm>
#include <cctype>
#include <queue>
#include <sstream>
#include <unordered_map>

#include "ast/Model.hpp"
#include "core/IdentityContract.hpp"
#include "engine/NetworkGenerator.hpp"
#include "io/BnglWriter.hpp"
#include "parser/ParseBngl.hpp"

namespace bng::compile {

namespace {

void collectIdentifiersFromText(const std::string& text, std::unordered_set<std::string>& out) {
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (std::isalpha(static_cast<unsigned char>(text[i])) || text[i] == '_') {
            std::size_t j = i + 1;
            while (j < text.size() &&
                   (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) {
                ++j;
            }
            out.insert(text.substr(i, j - i));
            i = j - 1;
        }
    }
}

void collectPatternMoleculesAndCompartments(
    const std::string& pattern,
    std::unordered_set<std::string>& mols,
    std::unordered_set<std::string>& comps) {
    if (pattern.empty() || pattern == "0") return;

    // Collect @Comp references anywhere in the pattern
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] != '@') continue;
        std::size_t j = i + 1;
        while (j < pattern.size() &&
               (std::isalnum(static_cast<unsigned char>(pattern[j])) || pattern[j] == '_')) {
            ++j;
        }
        if (j > i + 1) {
            comps.insert(pattern.substr(i + 1, j - i - 1));
            i = j - 1;
        }
    }

    // Collect top-level molecule names (outside parentheses)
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
    auto flush = [&]() {
        if (cur.empty()) return;
        std::string tok = cur;
        if (!tok.empty() && tok[0] == '%') {
            const auto cpos = tok.find(':');
            if (cpos != std::string::npos) tok = tok.substr(cpos + 1);
        }
        std::size_t end = 0;
        while (end < tok.size() &&
               (std::isalnum(static_cast<unsigned char>(tok[end])) || tok[end] == '_')) {
            ++end;
        }
        if (end > 0) {
            const std::string m = tok.substr(0, end);
            if (m != "0") mols.insert(m);
        }
        cur.clear();
    };

    for (std::size_t i = pos; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == '(') { ++parenDepth; cur.push_back(c); }
        else if (c == ')') { if (parenDepth > 0) --parenDepth; cur.push_back(c); }
        else if (c == '.' && parenDepth == 0) { flush(); }
        else if ((c == ' ' || c == '\t') && parenDepth == 0) { continue; }
        else { cur.push_back(c); }
    }
    flush();
}

void collectSpeciesGraphMoleculesAndCompartments(
    const ast::SpeciesGraph& sg,
    std::unordered_set<std::string>& mols,
    std::unordered_set<std::string>& comps) {
    const auto& nodes = sg.getGraph().node_vector();
    if (!nodes.empty()) {
        for (const BNGcore::Node* node : nodes) {
            if (node != nullptr && bng::identity::isMoleculeNode(*node)) {
                const std::string& mname = node->get_type().get_type_name();
                if (!mname.empty() && mname != "0") {
                    mols.insert(mname);
                }
            }
        }
    } else {
        collectPatternMoleculesAndCompartments(sg.toString(), mols, comps);
    }
    if (!sg.getCompartment().empty()) {
        comps.insert(sg.getCompartment());
    }
}

void collectExprDeps(const ast::Expression& expr, std::unordered_set<std::string>& out) {
    for (const auto& dep : expr.getDependencies()) {
        out.insert(dep);
    }
    if (expr.kind() == ast::ExpressionKind::Function ||
        expr.kind() == ast::ExpressionKind::ObservableRef) {
        out.insert(expr.name());
    }
    for (const auto& child : expr.args()) {
        collectExprDeps(child, out);
    }
}

} // namespace

SymbolLivenessReport SymbolLiveness::analyze(
    const ast::Model& model,
    const engine::GeneratedNetwork* network) {
    SymbolLivenessReport report;

    // Index declared symbols and their internal dependency edges
    std::unordered_map<std::string, std::unordered_set<std::string>> paramDeps;
    for (const auto& p : model.getParameters().all()) {
        auto& deps = paramDeps[p.getName()];
        collectExprDeps(p.getExpression(), deps);
    }

    std::unordered_map<std::string, std::unordered_set<std::string>> funcDeps;
    for (const auto& fn : model.getFunctions()) {
        auto& deps = funcDeps[fn.getName()];
        std::unordered_set<std::string> rawDeps;
        collectExprDeps(fn.getExpression(), rawDeps);
        std::unordered_set<std::string> locals(fn.getArgs().begin(), fn.getArgs().end());
        for (const auto& d : rawDeps) {
            if (locals.find(d) == locals.end()) {
                deps.insert(d);
            }
        }
    }

    std::unordered_map<std::string, const ast::Compartment*> compMap;
    for (const auto& c : model.getCompartments()) {
        compMap[c.getName()] = &c;
    }

    // Active roots: seed species, reaction rules, energy/barrier patterns, observables, events, actions
    std::unordered_set<std::string> rootExprSymbols;
    std::unordered_set<std::string> rootComps;
    std::unordered_set<std::string> rootMols;

    for (const auto& sp : model.getSeedSpecies()) {
        collectExprDeps(sp.getAmount(), rootExprSymbols);
        collectPatternMoleculesAndCompartments(sp.getPattern(), rootMols, rootComps);
        if (!sp.getCompartment().empty()) rootComps.insert(sp.getCompartment());
    }

    for (const auto& ep : model.getEnergyPatterns()) {
        collectExprDeps(ep.getExpression(), rootExprSymbols);
        collectPatternMoleculesAndCompartments(ep.getPattern(), rootMols, rootComps);
    }

    for (const auto& bp : model.getBarrierPatterns()) {
        if (bp.hasExpression()) {
            collectExprDeps(bp.expression(), rootExprSymbols);
        }
    }

    for (const auto& obs : model.getObservables()) {
        for (const auto& pat : obs.getPatterns()) {
            collectPatternMoleculesAndCompartments(pat, rootMols, rootComps);
        }
    }

    for (const auto& rule : model.getReactionRules()) {
        for (const auto& rp : rule.getReactantPatterns()) {
            collectSpeciesGraphMoleculesAndCompartments(rp, rootMols, rootComps);
        }
        for (const auto& pp : rule.getProductPatterns()) {
            collectSpeciesGraphMoleculesAndCompartments(pp, rootMols, rootComps);
        }
        for (const auto& rate : rule.getRates()) {
            collectExprDeps(rate, rootExprSymbols);
        }
    }

    for (const auto& ev : model.getEvents()) {
        collectExprDeps(ev.trigger, rootExprSymbols);
        if (ev.delay) collectExprDeps(*ev.delay, rootExprSymbols);
        if (ev.priority) collectExprDeps(*ev.priority, rootExprSymbols);
        for (const auto& asg : ev.assignments) {
            rootExprSymbols.insert(asg.target);
            collectExprDeps(asg.value, rootExprSymbols);
        }
    }

    auto processActions = [&](const std::vector<ast::Action>& actions) {
        for (const auto& act : actions) {
            for (const auto& [k, v] : act.arguments) {
                collectIdentifiersFromText(v, rootExprSymbols);
                // If action references a compartment directly (e.g. setVolume)
                if (compMap.count(v)) rootComps.insert(v);
            }
        }
    };
    processActions(model.getActions());
    processActions(model.getSimulationProtocol());

    // Mark parent compartments of live compartments as live, and collect their volume expression deps
    std::queue<std::string> compQueue;
    for (const auto& c : rootComps) {
        if (compMap.count(c) && report.liveCompartments.insert(c).second) {
            compQueue.push(c);
        }
    }
    while (!compQueue.empty()) {
        const std::string cname = compQueue.front();
        compQueue.pop();
        const auto* c = compMap[cname];
        if (!c) continue;
        if (c->getVolumeExpression().has_value()) {
            collectExprDeps(*c->getVolumeExpression(), rootExprSymbols);
        }
        if (!c->getParent().empty() && compMap.count(c->getParent()) &&
            report.liveCompartments.insert(c->getParent()).second) {
            compQueue.push(c->getParent());
        }
    }

    // Transitive BFS over parameters and functions from active expression roots
    std::queue<std::string> symQueue;
    for (const auto& s : rootExprSymbols) {
        symQueue.push(s);
    }
    while (!symQueue.empty()) {
        const std::string s = symQueue.front();
        symQueue.pop();
        if (paramDeps.count(s) && report.liveParameters.insert(s).second) {
            for (const auto& dep : paramDeps[s]) symQueue.push(dep);
        }
        if (funcDeps.count(s) && report.liveFunctions.insert(s).second) {
            for (const auto& dep : funcDeps[s]) symQueue.push(dep);
        }
    }

    report.liveMoleculeTypes = std::move(rootMols);

    // Emit unused symbol lists and diagnostics
    for (const auto& p : model.getParameters().all()) {
        if (report.liveParameters.find(p.getName()) == report.liveParameters.end()) {
            report.unusedParameters.push_back(p.getName());
            report.diagnostics.push_back({
                "warning",
                "UNUSED_PARAMETER",
                "Parameter '" + p.getName() + "' is defined but never used.",
                p.getName()
            });
        }
    }
    for (const auto& fn : model.getFunctions()) {
        if (report.liveFunctions.find(fn.getName()) == report.liveFunctions.end()) {
            report.unusedFunctions.push_back(fn.getName());
            report.diagnostics.push_back({
                "warning",
                "UNUSED_FUNCTION",
                "Function '" + fn.getName() + "' is defined but never used.",
                fn.getName()
            });
        }
    }
    for (const auto& mt : model.getMoleculeTypes()) {
        if (report.liveMoleculeTypes.find(mt.getName()) == report.liveMoleculeTypes.end()) {
            report.unusedMoleculeTypes.push_back(mt.getName());
            report.diagnostics.push_back({
                "warning",
                "UNUSED_MOLECULE_TYPE",
                "Molecule type '" + mt.getName() + "' is declared but never referenced.",
                mt.getName()
            });
        }
    }
    for (const auto& c : model.getCompartments()) {
        if (report.liveCompartments.find(c.getName()) == report.liveCompartments.end()) {
            report.unusedCompartments.push_back(c.getName());
            report.diagnostics.push_back({
                "warning",
                "UNUSED_COMPARTMENT",
                "Compartment '" + c.getName() + "' is declared but never referenced.",
                c.getName()
            });
        }
    }

    // Optional structural dead-rule tracking from GeneratedNetwork
    if (network != nullptr) {
        std::unordered_map<std::string, std::size_t> ruleRxnCounts;
        for (const auto& rxn : network->reactions.all()) {
            const std::string& origin = rxn.getOriginRuleName();
            if (!origin.empty()) {
                ruleRxnCounts[origin] += 1;
            }
        }
        const auto& rules = model.getReactionRules();
        for (std::size_t i = 0; i < rules.size(); ++i) {
            const std::string& rname = rules[i].getRuleName();
            const std::string fallbackKey = "R" + std::to_string(i + 1);
            const std::string revKey = "_reverse_" + rname;
            const std::string revFallback = "_reverse_" + fallbackKey;
            std::size_t cnt = 0;
            if (!rname.empty() && ruleRxnCounts.count(rname)) cnt += ruleRxnCounts[rname];
            if (ruleRxnCounts.count(fallbackKey)) cnt += ruleRxnCounts[fallbackKey];
            if (!rname.empty() && ruleRxnCounts.count(revKey)) cnt += ruleRxnCounts[revKey];
            if (ruleRxnCounts.count(revFallback)) cnt += ruleRxnCounts[revFallback];
            if (cnt == 0) {
                const std::string display = !rname.empty() ? rname : fallbackKey;
                report.deadRules.push_back({i, display, 0});
                report.diagnostics.push_back({
                    "warning",
                    "DEAD_RULE",
                    "Reaction rule '" + display + "' produced 0 concrete reactions during network generation.",
                    display
                });
            }
        }
    }

    return report;
}

std::string SymbolLiveness::pruneBngl(
    const std::string& bnglSource,
    const PruneOptions& options,
    const engine::GeneratedNetwork* network) {
    auto model = parser::parseModel(bnglSource);
    if (!model) return bnglSource;

    const auto report = analyze(*model, network);
    std::unordered_set<std::string> dropParams(
        report.unusedParameters.begin(), report.unusedParameters.end());
    std::unordered_set<std::string> dropFuncs(
        report.unusedFunctions.begin(), report.unusedFunctions.end());
    std::unordered_set<std::string> dropMols(
        report.unusedMoleculeTypes.begin(), report.unusedMoleculeTypes.end());
    std::unordered_set<std::string> dropComps(
        report.unusedCompartments.begin(), report.unusedCompartments.end());
    std::unordered_set<std::size_t> dropRuleIdx;
    if (options.pruneDeadRules) {
        for (const auto& dr : report.deadRules) dropRuleIdx.insert(dr.ruleIndex);
    }

    // Line-level conservative pruning preserving user comments and formatting
    std::istringstream iss(bnglSource);
    std::ostringstream oss;
    std::string line;
    std::string section;
    std::size_t ruleIdx = 0;
    bool inContinuation = false;
    bool dropContinuation = false;

    auto stripCommentAndTrim = [](const std::string& s) -> std::string {
        const auto hash = s.find('#');
        std::string code = (hash == std::string::npos) ? s : s.substr(0, hash);
        std::size_t b = 0;
        while (b < code.size() && std::isspace(static_cast<unsigned char>(code[b]))) ++b;
        std::size_t e = code.size();
        while (e > b && std::isspace(static_cast<unsigned char>(code[e - 1]))) --e;
        return code.substr(b, e - b);
    };

    auto isAllDigits = [](const std::string& s) -> bool {
        if (s.empty()) return false;
        for (char c : s) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        }
        return true;
    };

    auto symbolToken = [&](const std::string& s) -> std::string {
        std::istringstream ls(s);
        std::string tok;
        ls >> tok;
        if (isAllDigits(tok)) {
            std::string nextTok;
            if (ls >> nextTok) return nextTok;
        }
        return tok;
    };

    while (std::getline(iss, line)) {
        const std::string code = stripCommentAndTrim(line);
        const bool endsWithContinuation = !code.empty() && code.back() == '\\';

        if (inContinuation) {
            const bool drop = dropContinuation;
            inContinuation = endsWithContinuation;
            if (!inContinuation) dropContinuation = false;
            if (!drop) oss << line << '\n';
            continue;
        }

        if (code.empty()) {
            oss << line << '\n';
            continue;
        }

        std::string lower = code;
        for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (lower.rfind("begin ", 0) == 0) {
            section = lower.substr(6);
            while (!section.empty() && std::isspace(static_cast<unsigned char>(section.front()))) {
                section.erase(section.begin());
            }
            while (!section.empty() && std::isspace(static_cast<unsigned char>(section.back()))) {
                section.pop_back();
            }
            oss << line << '\n';
            continue;
        }
        if (lower.rfind("end ", 0) == 0) {
            section.clear();
            oss << line << '\n';
            continue;
        }

        bool drop = false;
        if (section == "parameters" && options.pruneUnusedParameters) {
            const std::string tok = symbolToken(code);
            if (dropParams.count(tok)) drop = true;
        } else if (section == "functions" && options.pruneUnusedFunctions) {
            std::string tok = symbolToken(code);
            const auto paren = tok.find('(');
            if (paren != std::string::npos) tok = tok.substr(0, paren);
            if (dropFuncs.count(tok)) drop = true;
        } else if (section == "molecule types" && options.pruneUnusedMoleculeTypes) {
            std::string tok = symbolToken(code);
            const auto paren = tok.find('(');
            if (paren != std::string::npos) tok = tok.substr(0, paren);
            if (dropMols.count(tok)) drop = true;
        } else if (section == "compartments" && options.pruneUnusedCompartments) {
            const std::string tok = symbolToken(code);
            if (dropComps.count(tok)) drop = true;
        } else if (section == "reaction rules") {
            if (options.pruneDeadRules && dropRuleIdx.count(ruleIdx)) {
                drop = true;
            }
            ++ruleIdx;
        }

        if (endsWithContinuation) {
            inContinuation = true;
            dropContinuation = drop;
        }
        if (!drop) {
            oss << line << '\n';
        }
    }
    return oss.str();
}

} // namespace bng::compile
