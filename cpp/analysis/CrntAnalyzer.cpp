#include "analysis/CrntAnalyzer.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <utility>

#include "engine/OdeIntegrator.hpp"
#include "io/JsonUtils.hpp"

namespace bng::analysis {

namespace {

void tarjanDfs(
    std::size_t u,
    const std::vector<std::vector<std::size_t>>& adj,
    std::size_t& timeCounter,
    std::vector<std::size_t>& disc,
    std::vector<std::size_t>& low,
    std::vector<bool>& onStack,
    std::stack<std::size_t>& st,
    std::vector<std::vector<std::size_t>>& sccs) {
    disc[u] = low[u] = ++timeCounter;
    st.push(u);
    onStack[u] = true;

    for (const std::size_t v : adj[u]) {
        if (disc[v] == 0) {
            tarjanDfs(v, adj, timeCounter, disc, low, onStack, st, sccs);
            low[u] = std::min(low[u], low[v]);
        } else if (onStack[v]) {
            low[u] = std::min(low[u], disc[v]);
        }
    }

    if (low[u] == disc[u]) {
        std::vector<std::size_t> scc;
        for (;;) {
            const std::size_t w = st.top();
            st.pop();
            onStack[w] = false;
            scc.push_back(w);
            if (w == u) break;
        }
        std::sort(scc.begin(), scc.end());
        sccs.push_back(std::move(scc));
    }
}

} // namespace

CrntResult CrntAnalyzer::analyze(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const CrntOptions& options) {
    CrntResult res;
    res.includeConstantSpecies = options.includeConstantSpecies;

    const std::size_t nSpecies = network.species.size();
    const auto& rxns = network.reactions.all();

    engine::OdeIntegrator integrator(model, network);
    const auto& compiledRxns = integrator.getCompiledReactions();
    const auto& fixedSpecies = integrator.getFixedSpecies();

    std::vector<double> y0(nSpecies, 0.0);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        y0[i] = network.species.get(i).getAmount();
    }
    const auto rateCoeffs = integrator.evaluateRateCoefficients(0.0, y0.data());

    // Check dynamical CRNT theorem eligibility
    std::vector<std::string> reasons;
    if (!network.generationConverged && !rxns.empty()) {
        // Note: programmatic generated networks may set generationConverged = false only if truncated
        if (network.generationPrunedSpecies) {
            reasons.push_back("network generation pruned species");
        }
    } else if (network.generationPrunedSpecies) {
        reasons.push_back("network generation pruned species");
    }
    if (!model.getEvents().empty()) {
        reasons.push_back("model contains discrete events");
    }
    for (std::size_t r = 0; r < compiledRxns.size(); ++r) {
        const auto& cr = compiledRxns[r];
        if (cr.delay > 0.0) {
            reasons.push_back("reaction contains nonzero delay");
            break;
        }
        if (cr.isFunctional || cr.isTimeDependent || cr.isAbsoluteFlux || cr.isRateRuleChannel) {
            reasons.push_back("reaction has non-mass-action / functional / time-dependent rate");
            break;
        }
    }
    if (!reasons.empty()) {
        res.eligibleForDynamicalTheorem = false;
        std::string joined;
        for (std::size_t i = 0; i < reasons.size(); ++i) {
            if (i > 0) joined.append("; ", 2);
            joined.append(reasons[i]);
        }
        res.ineligibilityReason = std::move(joined);
    }

    // Dynamic species mapping
    std::vector<bool> includeSp(nSpecies, false);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const bool isConst = (i < fixedSpecies.size()) ? fixedSpecies[i] : network.species.get(i).isConstant();
        if (options.includeConstantSpecies || !isConst) {
            includeSp[i] = true;
            ++res.numDynamicSpecies;
        }
    }

    std::map<std::map<std::size_t, int>, std::size_t> complexMap;
    const auto internComplex = [&](const std::vector<std::size_t>& spList) -> std::size_t {
        std::map<std::size_t, int> stoich;
        for (const std::size_t s : spList) {
            if (s < nSpecies && includeSp[s]) {
                stoich[s] += 1;
            }
        }
        const auto it = complexMap.find(stoich);
        if (it != complexMap.end()) {
            return it->second;
        }
        const std::size_t idx = res.complexes.size();
        CrntComplex cx;
        cx.index = idx;
        cx.stoichiometry = stoich;
        if (stoich.empty()) {
            cx.label = "0";
        } else {
            std::string lbl;
            lbl.reserve(stoich.size() * 16);
            bool first = true;
            for (const auto& [spIdx, mult] : stoich) {
                if (!first) lbl.append(" + ", 3);
                first = false;
                if (mult > 1) {
                    io::detail::appendInt(lbl, mult);
                    lbl.push_back('*');
                }
                lbl.append(network.species.get(spIdx).canonicalName());
            }
            cx.label = std::move(lbl);
        }
        complexMap.emplace(std::move(stoich), idx);
        res.complexes.push_back(std::move(cx));
        return idx;
    };

    for (std::size_t r = 0; r < rxns.size(); ++r) {
        const double rate = (r < rateCoeffs.size()) ? rateCoeffs[r] : 0.0;
        if (!std::isfinite(rate) || rate <= options.zeroRateTol) {
            res.inactiveReactionIndices.push_back(r);
            continue;
        }
        const std::size_t src = internComplex(rxns[r].getReactants());
        const std::size_t dst = internComplex(rxns[r].getProducts());
        if (src == dst) {
            // Self-loops do not change stoichiometry or reaction graph connectivity cleanly
            continue;
        }
        CrntEdge edge;
        edge.reactionIndex = r;
        edge.sourceComplex = src;
        edge.targetComplex = dst;
        edge.rateConstant = rate;
        edge.ruleName = rxns[r].getOriginRuleName();
        res.activeEdges.push_back(std::move(edge));
    }

    const std::size_t nComplexes = res.complexes.size();
    res.numComplexes = nComplexes;

    // Build directed and undirected complex adjacency graphs
    std::vector<std::vector<std::size_t>> directedAdj(nComplexes);
    std::vector<std::vector<std::size_t>> undirectedAdj(nComplexes);
    std::set<std::pair<std::size_t, std::size_t>> edgePairs;
    for (const auto& e : res.activeEdges) {
        directedAdj[e.sourceComplex].push_back(e.targetComplex);
        undirectedAdj[e.sourceComplex].push_back(e.targetComplex);
        undirectedAdj[e.targetComplex].push_back(e.sourceComplex);
        edgePairs.emplace(e.sourceComplex, e.targetComplex);
    }

    // Strict reversibility check
    res.isReversible = !res.activeEdges.empty();
    for (const auto& [u, v] : edgePairs) {
        if (edgePairs.count({v, u}) == 0) {
            res.isReversible = false;
            break;
        }
    }

    // Undirected connected components = linkage classes
    std::vector<bool> visited(nComplexes, false);
    for (std::size_t start = 0; start < nComplexes; ++start) {
        if (visited[start]) continue;
        std::vector<std::size_t> comp;
        std::queue<std::size_t> q;
        visited[start] = true;
        q.push(start);
        while (!q.empty()) {
            const std::size_t u = q.front();
            q.pop();
            comp.push_back(u);
            for (const std::size_t v : undirectedAdj[u]) {
                if (!visited[v]) {
                    visited[v] = true;
                    q.push(v);
                }
            }
        }
        std::sort(comp.begin(), comp.end());
        res.linkageClasses.push_back(std::move(comp));
    }
    res.numLinkageClasses = res.linkageClasses.size();

    // Tarjan SCC = strong linkage classes
    std::vector<std::size_t> disc(nComplexes, 0), low(nComplexes, 0);
    std::vector<bool> onStack(nComplexes, false);
    std::stack<std::size_t> st;
    std::size_t timeCounter = 0;
    for (std::size_t i = 0; i < nComplexes; ++i) {
        if (disc[i] == 0) {
            tarjanDfs(i, directedAdj, timeCounter, disc, low, onStack, st, res.strongLinkageClasses);
        }
    }
    res.numStrongLinkageClasses = res.strongLinkageClasses.size();

    std::vector<std::size_t> complexToScc(nComplexes, 0);
    for (std::size_t sIdx = 0; sIdx < res.strongLinkageClasses.size(); ++sIdx) {
        for (const std::size_t c : res.strongLinkageClasses[sIdx]) {
            complexToScc[c] = sIdx;
        }
    }
    std::vector<bool> sccHasOutgoing(res.numStrongLinkageClasses, false);
    for (const auto& e : res.activeEdges) {
        if (complexToScc[e.sourceComplex] != complexToScc[e.targetComplex]) {
            sccHasOutgoing[complexToScc[e.sourceComplex]] = true;
        }
    }
    for (const bool hasOut : sccHasOutgoing) {
        if (!hasOut) ++res.numTerminalStrongLinkageClasses;
    }

    res.isWeaklyReversible =
        (nComplexes == 0) || (res.numLinkageClasses == res.numStrongLinkageClasses);

    // Build global stoichiometric matrix N (nSpecies x numActiveEdges) over dynamic species
    const std::size_t nEdges = res.activeEdges.size();
    DenseMatrix N(nSpecies, nEdges, 0.0);
    for (std::size_t eIdx = 0; eIdx < nEdges; ++eIdx) {
        const auto& edge = res.activeEdges[eIdx];
        for (const auto& [sp, m] : res.complexes[edge.sourceComplex].stoichiometry) {
            N(sp, eIdx) -= static_cast<double>(m);
        }
        for (const auto& [sp, m] : res.complexes[edge.targetComplex].stoichiometry) {
            N(sp, eIdx) += static_cast<double>(m);
        }
    }

    res.stoichRank = (nSpecies > 0 && nEdges > 0) ? DenseLinAlg::matrixRank(N, options.rankTol) : 0;
    res.deficiency = static_cast<long>(nComplexes) -
                     static_cast<long>(res.numLinkageClasses) -
                     static_cast<long>(res.stoichRank);

    // Left nullspace over included species only
    if (res.numDynamicSpecies > 0) {
        std::vector<std::size_t> dynSpeciesList;
        for (std::size_t i = 0; i < nSpecies; ++i) {
            if (includeSp[i]) dynSpeciesList.push_back(i);
        }
        DenseMatrix Ndyn(dynSpeciesList.size(), nEdges, 0.0);
        for (std::size_t r = 0; r < dynSpeciesList.size(); ++r) {
            for (std::size_t c = 0; c < nEdges; ++c) {
                Ndyn(r, c) = N(dynSpeciesList[r], c);
            }
        }
        const DenseMatrix lawsDyn = DenseLinAlg::leftNullspace(Ndyn, options.rankTol);
        res.conservationLaws = DenseMatrix(lawsDyn.rows, nSpecies, 0.0);
        for (std::size_t row = 0; row < lawsDyn.rows; ++row) {
            for (std::size_t c = 0; c < dynSpeciesList.size(); ++c) {
                res.conservationLaws(row, dynSpeciesList[c]) = lawsDyn(row, c);
            }
        }
    }

    // Per-linkage-class deficiency
    std::vector<std::size_t> complexToLinkage(nComplexes, 0);
    for (std::size_t l = 0; l < res.linkageClasses.size(); ++l) {
        for (const std::size_t c : res.linkageClasses[l]) {
            complexToLinkage[c] = l;
        }
    }
    res.linkageDeficiencies.assign(res.numLinkageClasses, 0);
    long sumLinkageDeficiencies = 0;
    for (std::size_t l = 0; l < res.numLinkageClasses; ++l) {
        std::vector<std::size_t> classEdges;
        for (std::size_t eIdx = 0; eIdx < nEdges; ++eIdx) {
            if (complexToLinkage[res.activeEdges[eIdx].sourceComplex] == l) {
                classEdges.push_back(eIdx);
            }
        }
        DenseMatrix Nl(nSpecies, classEdges.size(), 0.0);
        for (std::size_t j = 0; j < classEdges.size(); ++j) {
            for (std::size_t r = 0; r < nSpecies; ++r) {
                Nl(r, j) = N(r, classEdges[j]);
            }
        }
        const std::size_t rankL =
            (nSpecies > 0 && !classEdges.empty()) ? DenseLinAlg::matrixRank(Nl, options.rankTol) : 0;
        const long deltaL =
            static_cast<long>(res.linkageClasses[l].size()) - 1 - static_cast<long>(rankL);
        res.linkageDeficiencies[l] = static_cast<std::size_t>(std::max<long>(0, deltaL));
        sumLinkageDeficiencies += deltaL;
    }

    // Verdicts
    if (!res.eligibleForDynamicalTheorem) {
        res.deficiencyZeroVerdict = "INELIGIBLE";
        res.deficiencyOneVerdict = "INELIGIBLE";
    } else {
        if (res.deficiency == 0) {
            res.deficiencyZeroVerdict = res.isWeaklyReversible
                ? "UNIQUE_POSITIVE_EQUILIBRIUM_STABLE"
                : "NO_POSITIVE_EQUILIBRIUM_OR_UNSTABLE";
        } else {
            res.deficiencyZeroVerdict = "NOT_APPLICABLE";
        }

        // Deficiency One Theorem checks:
        // 1) delta_l <= 1 for each linkage class l
        // 2) sum(delta_l) == delta
        // 3) each linkage class contains a single terminal strong linkage class
        bool eachLinkageDeltaLeq1 = true;
        for (const auto d : res.linkageDeficiencies) {
            if (d > 1) {
                eachLinkageDeltaLeq1 = false;
                break;
            }
        }
        std::vector<std::size_t> terminalSccsPerLinkage(res.numLinkageClasses, 0);
        for (std::size_t sIdx = 0; sIdx < res.numStrongLinkageClasses; ++sIdx) {
            if (!sccHasOutgoing[sIdx] && !res.strongLinkageClasses[sIdx].empty()) {
                const std::size_t l = complexToLinkage[res.strongLinkageClasses[sIdx].front()];
                ++terminalSccsPerLinkage[l];
            }
        }
        bool singleTerminalPerLinkage = !res.linkageClasses.empty();
        for (const auto cnt : terminalSccsPerLinkage) {
            if (cnt != 1) {
                singleTerminalPerLinkage = false;
                break;
            }
        }

        if (eachLinkageDeltaLeq1 && sumLinkageDeficiencies == res.deficiency &&
            singleTerminalPerLinkage && res.deficiency >= 1) {
            res.deficiencyOneVerdict = res.isWeaklyReversible
                ? "UNIQUE_POSITIVE_EQUILIBRIUM"
                : "MULTISTABILITY_POSSIBLE";
        } else {
            res.deficiencyOneVerdict = "NOT_APPLICABLE";
        }
    }

    return res;
}

std::string CrntResult::toJSON() const {
    std::string out;
    out.reserve(512);
    out.append("{\n  \"eligibleForDynamicalTheorem\": ");
    out.append(eligibleForDynamicalTheorem ? "true" : "false");
    out.append(",\n  \"ineligibilityReason\": \"");
    io::detail::appendJsonEscaped(out, ineligibilityReason);
    out.append("\",\n  \"includeConstantSpecies\": ");
    out.append(includeConstantSpecies ? "true" : "false");
    out.append(",\n  \"numDynamicSpecies\": ");
    io::detail::appendInt(out, numDynamicSpecies);
    out.append(",\n  \"numComplexes\": ");
    io::detail::appendInt(out, numComplexes);
    out.append(",\n  \"numLinkageClasses\": ");
    io::detail::appendInt(out, numLinkageClasses);
    out.append(",\n  \"numStrongLinkageClasses\": ");
    io::detail::appendInt(out, numStrongLinkageClasses);
    out.append(",\n  \"numTerminalStrongLinkageClasses\": ");
    io::detail::appendInt(out, numTerminalStrongLinkageClasses);
    out.append(",\n  \"stoichRank\": ");
    io::detail::appendInt(out, stoichRank);
    out.append(",\n  \"deficiency\": ");
    io::detail::appendInt(out, deficiency);
    out.append(",\n  \"isWeaklyReversible\": ");
    out.append(isWeaklyReversible ? "true" : "false");
    out.append(",\n  \"isReversible\": ");
    out.append(isReversible ? "true" : "false");
    out.append(",\n  \"deficiencyZeroVerdict\": \"");
    io::detail::appendJsonEscaped(out, deficiencyZeroVerdict);
    out.append("\",\n  \"deficiencyOneVerdict\": \"");
    io::detail::appendJsonEscaped(out, deficiencyOneVerdict);
    out.append("\",\n  \"numConservationLaws\": ");
    io::detail::appendInt(out, conservationLaws.rows);
    out.append("\n}\n");
    return out;
}

ConservationLawsResult CrntAnalyzer::analyzeConservationLaws(
    const ast::Model& /*model*/,
    const engine::GeneratedNetwork& network,
    const CrntOptions& options) {
    ConservationLawsResult out;
    const std::size_t nSpecies = network.species.size();
    out.speciesNames.resize(nSpecies);
    std::vector<double> y0(nSpecies, 0.0);
    std::vector<std::size_t> dynSpecies;
    dynSpecies.reserve(nSpecies);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const auto& sp = network.species.get(i);
        out.speciesNames[i] = sp.canonicalName();
        y0[i] = sp.getAmount();
        if (options.includeConstantSpecies || !sp.isConstant()) {
            dynSpecies.push_back(i);
        }
    }
    out.numDynamicSpecies = dynSpecies.size();

    const auto& rxns = network.reactions.all();
    const std::size_t nRxns = rxns.size();
    DenseMatrix Ndyn(dynSpecies.size(), nRxns, 0.0);
    std::vector<int> dynLookup(nSpecies, -1);
    for (std::size_t r = 0; r < dynSpecies.size(); ++r) {
        dynLookup[dynSpecies[r]] = static_cast<int>(r);
    }
    for (std::size_t rxn = 0; rxn < nRxns; ++rxn) {
        for (const std::size_t ri : rxns[rxn].getReactants()) {
            if (ri < nSpecies && dynLookup[ri] >= 0) {
                Ndyn(static_cast<std::size_t>(dynLookup[ri]), rxn) -= 1.0;
            }
        }
        for (const std::size_t pi : rxns[rxn].getProducts()) {
            if (pi < nSpecies && dynLookup[pi] >= 0) {
                Ndyn(static_cast<std::size_t>(dynLookup[pi]), rxn) += 1.0;
            }
        }
    }

    out.stoichRank = (dynSpecies.empty() || nRxns == 0)
        ? 0
        : DenseLinAlg::matrixRank(Ndyn, options.rankTol);

    if (dynSpecies.empty()) {
        out.lawMatrix = DenseMatrix(0, nSpecies, 0.0);
        return out;
    }

    const DenseMatrix lawsDyn = (nRxns == 0)
        ? DenseMatrix::identity(dynSpecies.size())
        : DenseLinAlg::leftNullspace(Ndyn, options.rankTol);

    out.numLaws = lawsDyn.rows;
    out.lawMatrix = DenseMatrix(lawsDyn.rows, nSpecies, 0.0);
    out.laws.reserve(lawsDyn.rows);

    for (std::size_t row = 0; row < lawsDyn.rows; ++row) {
        ConservationLawEntry entry;
        entry.weights.assign(nSpecies, 0.0);
        for (std::size_t c = 0; c < dynSpecies.size(); ++c) {
            const double w = lawsDyn(row, c);
            if (std::abs(w) > options.rankTol) {
                const std::size_t spIdx = dynSpecies[c];
                out.lawMatrix(row, spIdx) = w;
                entry.weights[spIdx] = w;
            }
        }

        double total = 0.0;
        std::string expr;
        expr.reserve(64);
        bool firstTerm = true;
        for (std::size_t i = 0; i < nSpecies; ++i) {
            const double w = entry.weights[i];
            if (std::abs(w) <= options.rankTol) continue;
            entry.terms.emplace_back(out.speciesNames[i], w);
            total += w * y0[i];

            if (!firstTerm) {
                expr.append(w >= 0.0 ? " + " : " - ", 3);
            } else if (w < 0.0) {
                expr.push_back('-');
            }
            const double absW = std::abs(w);
            if (std::abs(absW - 1.0) > options.rankTol) {
                io::detail::appendJsonDouble(expr, absW);
                expr.push_back('*');
            }
            expr.append(out.speciesNames[i]);
            firstTerm = false;
        }
        entry.conservedTotal = total;
        expr.append(" = ", 3);
        io::detail::appendJsonDouble(expr, total);
        entry.expression = std::move(expr);
        out.laws.push_back(std::move(entry));
    }

    return out;
}

std::string ConservationLawsResult::toJSON() const {
    std::string out;
    out.reserve(256 + speciesNames.size() * 24 + laws.size() * (96 + speciesNames.size() * 12));
    out.append("{\n  \"numDynamicSpecies\": ");
    io::detail::appendInt(out, numDynamicSpecies);
    out.append(",\n  \"stoichRank\": ");
    io::detail::appendInt(out, stoichRank);
    out.append(",\n  \"numLaws\": ");
    io::detail::appendInt(out, numLaws);
    out.append(",\n  \"speciesNames\": [");
    for (std::size_t i = 0; i < speciesNames.size(); ++i) {
        if (i > 0) out.append(", ", 2);
        out.push_back('"');
        io::detail::appendJsonEscaped(out, speciesNames[i]);
        out.push_back('"');
    }
    out.append("],\n  \"laws\": [\n");
    for (std::size_t i = 0; i < laws.size(); ++i) {
        const auto& law = laws[i];
        out.append("    {\"expression\": \"");
        io::detail::appendJsonEscaped(out, law.expression);
        out.append("\", \"conservedTotal\": ");
        io::detail::appendJsonDouble(out, law.conservedTotal);
        out.append(", \"weights\": [");
        for (std::size_t j = 0; j < law.weights.size(); ++j) {
            if (j > 0) out.append(", ", 2);
            io::detail::appendJsonDouble(out, law.weights[j]);
        }
        out.append("], \"terms\": [");
        for (std::size_t t = 0; t < law.terms.size(); ++t) {
            if (t > 0) out.append(", ", 2);
            out.append("{\"species\": \"");
            io::detail::appendJsonEscaped(out, law.terms[t].first);
            out.append("\", \"coefficient\": ");
            io::detail::appendJsonDouble(out, law.terms[t].second);
            out.push_back('}');
        }
        out.append("]}");
        if (i + 1 < laws.size()) out.push_back(',');
        out.push_back('\n');
    }
    out.append("  ]\n}\n");
    return out;
}

} // namespace bng::analysis
