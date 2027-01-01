#include "SbmlMultiWriter.hpp"

#include "EnergyExportGuard.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "compile/CompiledModel.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "SbmlUnitWriter.hpp"
#include "SbmlWriter.hpp"
#include "io/NetWriter.hpp"
#include "compile/TotalRate.hpp"
#include "compile/UnitAnalysis.hpp"
#include "compile/Pattern.hpp"
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace bng::io {

namespace {
using MultiPattern = bng::compile::Pattern;
using BondKind = bng::compile::BondConstraintKind;

class SbmlMultiTextWriter {
public:
    explicit SbmlMultiTextWriter(std::size_t reserveBytes = 256) {
        buf_.reserve(reserveBytes);
    }

    SbmlMultiTextWriter& operator<<(const char* s) {
        if (s) buf_.append(s);
        return *this;
    }

    SbmlMultiTextWriter& operator<<(std::string_view s) {
        buf_.append(s.data(), s.size());
        return *this;
    }

    SbmlMultiTextWriter& operator<<(const std::string& s) {
        buf_.append(s);
        return *this;
    }

    SbmlMultiTextWriter& operator<<(char c) {
        buf_.push_back(c);
        return *this;
    }

    SbmlMultiTextWriter& operator<<(double v) {
        char tmp[64];
        const int n = std::snprintf(tmp, sizeof(tmp), "%.17g", v);
        if (n > 0 && static_cast<std::size_t>(n) < sizeof(tmp)) {
            buf_.append(tmp, static_cast<std::size_t>(n));
        } else {
            buf_.push_back('0');
        }
        return *this;
    }

    template <typename IntT,
              std::enable_if_t<std::is_integral_v<IntT> && !std::is_same_v<IntT, bool> &&
                                   !std::is_same_v<IntT, char>,
                               int> = 0>
    SbmlMultiTextWriter& operator<<(IntT v) {
        char tmp[32];
        auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) {
            buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        }
        return *this;
    }

    bool empty() const noexcept { return buf_.empty(); }
    const std::string& view() const noexcept { return buf_; }
    std::string&& str() noexcept { return std::move(buf_); }

private:
    std::string buf_;
};

const bng::ast::MoleculeType& multiMoleculeType(
    const bng::ast::Model& model, const std::string& name) {
    for (const auto& type : model.getMoleculeTypes()) {
        if (type.getName() == name) return type;
    }
    throw std::invalid_argument("SBML-Multi pattern references unknown molecule type " + name);
}

std::vector<std::size_t> multiComponentIndexes(
    const bng::ast::Model& model,
    const bng::compile::PatternMoleculeDescriptor& molecule) {
    const auto& components = multiMoleculeType(model, molecule.moleculeType).getComponents();
    std::vector<std::size_t> result;
    for (const auto& site : molecule.sites) {
        std::size_t index = 0;
        while (index < components.size() &&
               (components[index].name != site.componentName ||
                std::find(result.begin(), result.end(), index) != result.end())) ++index;
        if (index == components.size()) {
            throw std::invalid_argument("SBML-Multi pattern has an unknown component " + site.componentName);
        }
        result.push_back(index);
    }
    return result;
}

bool multiPatternNeedsCompositeType(const MultiPattern& pattern) {
    if (pattern.moleculeCount() > 1) return true;
    for (const auto& molecule : pattern.molecules()) {
        for (const auto& site : molecule.sites) {
            if (site.bondKind == BondKind::Exact) return true;
        }
    }
    return false;
}

std::string multiTypeId(const MultiPattern& pattern, const std::string& id) {
    return !multiPatternNeedsCompositeType(pattern)
        ? "st_" + pattern.molecules().front().moleculeType : "st_" + id;
}

std::string multiComponentId(const std::string& type, std::size_t molecule,
                             std::size_t component, bool complex) {
    return complex
        ? type + "_M" + std::to_string(molecule + 1) + "_C" + std::to_string(component + 1)
        : type + "_component_" + std::to_string(component + 1);
}

// SBML Multi species below are amount-valued. An elementary BNGL rule with m
// reactant patterns in one compartment has extent flux k * product(n_i) / V^(m-1):
// - m == 0 (zero-order synthesis): multiply by product compartment volume V (exponent +1)
// - m == 1 (unimolecular): no volume factor (exponent 0)
// - m >= 2 (bimolecular+): divide by V^(m-1) (exponent -(m-1))
// Keep that volume factor in the exported kinetic law, not just the source
// BNGL simulator. Multi-compartment encounter geometry needs a separate
// lowering and must not be silently treated as a single-compartment rule.
struct MultiMassActionVolume {
    std::string compartment;
    int exponent = 0; // +1 means multiply by V; negative means divide by V^(-exponent)
};

MultiMassActionVolume multiMassActionVolume(const bng::ast::Model& model,
                                            const std::vector<std::string>& reactants,
                                            const std::vector<std::string>& products) {
    if (model.getCompartments().empty()) return {};

    std::size_t activeReactants = 0;
    for (const auto& text : reactants) {
        if (MultiPattern::parse(text).moleculeCount() > 0) {
            ++activeReactants;
        }
    }

    if (activeReactants == 0) {
        // Zero-order synthesis: multiply by product compartment size only when
        // all products share the same declared compartment (matching NetWriter / BNG2 Rxn.pm).
        std::string common;
        bool hasProduct = false;
        for (const auto& text : products) {
            const auto pattern = MultiPattern::parse(text);
            if (pattern.moleculeCount() == 0) continue;
            hasProduct = true;
            for (const auto& molecule : pattern.molecules()) {
                const auto compartment = molecule.compartment.empty()
                    ? pattern.compartment() : molecule.compartment;
                if (compartment.empty()) {
                    return {};
                }
                if (!common.empty() && compartment != common) {
                    return {};
                }
                common = compartment;
            }
        }
        if (!hasProduct || common.empty()) return {};
        if (std::none_of(model.getCompartments().begin(), model.getCompartments().end(),
                         [&](const auto& compartment) { return compartment.getName() == common; })) {
            throw std::invalid_argument(
                "SBML-Multi mass-action volume references an undeclared compartment");
        }
        return {common, 1};
    }

    if (activeReactants < 2) return {};

    std::string common;
    for (const auto& text : reactants) {
        const auto pattern = MultiPattern::parse(text);
        if (pattern.moleculeCount() == 0) continue;
        for (const auto& molecule : pattern.molecules()) {
            const auto compartment = molecule.compartment.empty()
                ? pattern.compartment() : molecule.compartment;
            if (compartment.empty()) {
                return {};
            }
            if (!common.empty() && compartment != common) {
                throw std::invalid_argument(
                    "SBML-Multi mass-action volume cannot use one compartment for mixed reactants");
            }
            common = compartment;
        }
    }
    if (common.empty()) return {};
    if (std::none_of(model.getCompartments().begin(), model.getCompartments().end(),
                     [&](const auto& compartment) { return compartment.getName() == common; })) {
        throw std::invalid_argument(
            "SBML-Multi mass-action volume references an undeclared compartment");
    }
    return {common, -static_cast<int>(activeReactants - 1)};
}

double resolveMultiNumberPerQuantityUnit(const bng::ast::Model& model) {
    const auto resolved = bng::compile::resolveNumberPerQuantityUnit(model);
    return resolved.value_or(1.0);
}

std::string multiObservableSpeciesId(std::size_t observable, std::size_t pattern) {
    return "O" + std::to_string(observable + 1) + "_P" + std::to_string(pattern + 1);
}

// A stoichiometry or count comparison (R==1, A()>5) is not a species pattern.
bool multiObservablePatternSupported(const std::string& text) {
    if (text.find_first_of("<>=") != std::string::npos) return false;
    try {
        return MultiPattern::parse(text).moleculeCount() > 0;
    } catch (const std::exception&) {
        return false;
    }
}

// Resolve a pattern's compartment from either pattern-level @C: or molecule-level @C.
std::string multiPatternCompartment(const bng::ast::Model& model,
                                    const MultiPattern& pattern) {
    if (!pattern.compartment().empty()) {
        return pattern.compartment();
    }
    std::vector<std::string> distinct;
    for (const auto& molecule : pattern.molecules()) {
        if (molecule.compartment.empty()) continue;
        if (std::find(distinct.begin(), distinct.end(), molecule.compartment) == distinct.end()) {
            distinct.push_back(molecule.compartment);
        }
    }
    if (distinct.empty()) return {};
    if (distinct.size() == 1) return distinct.front();
    std::string surface;
    std::size_t surfaceCount = 0;
    for (const auto& name : distinct) {
        for (const auto& comp : model.getCompartments()) {
            if (comp.getName() == name && comp.getDimension() == 2) {
                surface = name;
                ++surfaceCount;
                break;
            }
        }
    }
    if (surfaceCount == 1) return surface;
    return distinct.front();
}

struct MultiStateFeatureGroup {
    std::size_t firstIndex = 0;
    std::string name;
    std::vector<std::string> allowedStates;
    std::vector<std::size_t> componentIndexes;
};

std::vector<MultiStateFeatureGroup> collectMultiStateFeatureGroups(
    const bng::ast::MoleculeType& molType,
    const std::vector<std::string>& molBindingSiteIds) {
    std::vector<MultiStateFeatureGroup> groups;
    for (std::size_t c = 0; c < molType.getComponents().size(); ++c) {
        if (c < molBindingSiteIds.size() && !molBindingSiteIds[c].empty()) {
            continue;
        }
        const auto& component = molType.getComponents()[c];
        bool merged = false;
        for (auto& group : groups) {
            if (group.name == component.name &&
                group.allowedStates == component.allowedStates) {
                group.componentIndexes.push_back(c);
                merged = true;
                break;
            }
        }
        if (!merged) {
            MultiStateFeatureGroup group;
            group.firstIndex = c;
            group.name = component.name;
            group.allowedStates = component.allowedStates;
            group.componentIndexes.push_back(c);
            groups.push_back(std::move(group));
        }
    }
    return groups;
}

std::size_t checkedMulSizeT(std::size_t a, std::size_t b, const char* context) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(std::string(context) + " overflowed size_t");
    }
    return a * b;
}

std::size_t multiFactorial(std::size_t n) {
    std::size_t result = 1;
    for (std::size_t i = 2; i <= n; ++i) {
        result = checkedMulSizeT(result, i, "SBML-Multi factorial multiplicity");
    }
    return result;
}

std::size_t multiPatternAutomorphismCount(const MultiPattern& pattern) {
    const std::size_t n = pattern.moleculeCount();
    if (n == 0) return 1;
    if (n > 8) {
        throw std::invalid_argument(
            "SBML-Multi writer cannot compute observable automorphism multiplicity "
            "for patterns with more than 8 molecules");
    }

    using SiteSig = std::tuple<std::string, std::string, int>;
    using EdgeEndpoint = std::tuple<std::size_t, std::string, std::string>;
    using Edge = std::pair<EdgeEndpoint, EdgeEndpoint>;

    std::vector<std::vector<SiteSig>> nonExactSites(n);
    std::map<std::size_t, std::vector<EdgeEndpoint>> bondGroups;
    std::size_t withinMolSym = 1;
    for (std::size_t m = 0; m < n; ++m) {
        const auto& mol = pattern.molecules()[m];
        std::map<SiteSig, std::size_t> nonExactCounts;
        for (const auto& site : mol.sites) {
            if (site.bondKind == BondKind::Exact) {
                bondGroups[site.bondGroup.value].emplace_back(
                    m, site.componentName, site.stateConstraint);
            } else {
                SiteSig sig{site.componentName, site.stateConstraint,
                            static_cast<int>(site.bondKind)};
                nonExactSites[m].push_back(sig);
                ++nonExactCounts[sig];
            }
        }
        std::sort(nonExactSites[m].begin(), nonExactSites[m].end());
        for (const auto& [sig, count] : nonExactCounts) {
            (void)sig;
            withinMolSym = checkedMulSizeT(
                withinMolSym, multiFactorial(count),
                "SBML-Multi within-molecule automorphism multiplicity");
        }
    }

    std::vector<Edge> baseEdges;
    std::map<Edge, std::size_t> edgeCounts;
    for (const auto& [group, endpoints] : bondGroups) {
        (void)group;
        if (endpoints.size() != 2) continue;
        Edge e = endpoints[0] <= endpoints[1]
            ? Edge{endpoints[0], endpoints[1]}
            : Edge{endpoints[1], endpoints[0]};
        baseEdges.push_back(e);
        ++edgeCounts[e];
    }
    std::sort(baseEdges.begin(), baseEdges.end());
    std::size_t bondSym = 1;
    for (const auto& [edge, count] : edgeCounts) {
        bondSym = checkedMulSizeT(
            bondSym, multiFactorial(count),
            "SBML-Multi bond automorphism multiplicity");
        if (edge.first == edge.second) {
            for (std::size_t k = 0; k < count; ++k) {
                bondSym = checkedMulSizeT(
                    bondSym, 2, "SBML-Multi self-bond automorphism multiplicity");
            }
        }
    }

    std::vector<std::size_t> perm(n);
    for (std::size_t i = 0; i < n; ++i) perm[i] = i;
    std::size_t validPerms = 0;
    do {
        bool ok = true;
        for (std::size_t m = 0; m < n; ++m) {
            const auto& a = pattern.molecules()[m];
            const auto& b = pattern.molecules()[perm[m]];
            if (a.moleculeType != b.moleculeType ||
                a.compartment != b.compartment ||
                nonExactSites[m] != nonExactSites[perm[m]]) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        std::vector<Edge> mappedEdges;
        mappedEdges.reserve(baseEdges.size());
        for (const auto& e : baseEdges) {
            EdgeEndpoint p0{perm[std::get<0>(e.first)], std::get<1>(e.first), std::get<2>(e.first)};
            EdgeEndpoint p1{perm[std::get<0>(e.second)], std::get<1>(e.second), std::get<2>(e.second)};
            mappedEdges.push_back(p0 <= p1 ? Edge{p0, p1} : Edge{p1, p0});
        }
        std::sort(mappedEdges.begin(), mappedEdges.end());
        if (mappedEdges == baseEdges) {
            ++validPerms;
        }
    } while (std::next_permutation(perm.begin(), perm.end()));

    const std::size_t total = checkedMulSizeT(
        checkedMulSizeT(
            std::max<std::size_t>(1, validPerms), withinMolSym,
            "SBML-Multi pattern automorphism multiplicity"),
        bondSym, "SBML-Multi pattern automorphism multiplicity");
    return std::max<std::size_t>(1, total);
}

// The species each observable sums.  A pattern written exactly like a seed
// species or a rule pattern refers to that species, as BNG2's species set
// (keyed by the exact pattern string) does; any other pattern adds a species.
struct MultiObservableTerm {
    std::string speciesId;
    std::size_t weight = 1;
};

struct MultiObservableSpecies {
    std::vector<std::vector<MultiObservableTerm>> terms;      // per observable
    std::vector<std::pair<std::string, std::string>> added;   // (text, id)
};

struct MultiPatternCache {
    std::vector<std::string> seedPatternTexts;
    std::unordered_map<std::string, std::string> patternTextToIdentity;
    std::unordered_map<std::string, std::string> identityToSpeciesId;
    std::unordered_map<std::string, std::vector<std::size_t>> seedIndicesByIdentity;
    std::unordered_map<std::string, const bng::ast::MoleculeType*> molTypeByName;
    mutable std::unordered_map<std::string, MultiPattern> parsedPatterns;

    const MultiPattern& parsePattern(const std::string& text) const {
        auto it = parsedPatterns.find(text);
        if (it != parsedPatterns.end()) return it->second;
        auto [inserted, _] = parsedPatterns.emplace(text, MultiPattern::parse(text));
        return inserted->second;
    }

    std::string identityKey(const std::string& pattern) const {
        auto it = patternTextToIdentity.find(pattern);
        if (it != patternTextToIdentity.end()) return it->second;
        return "text=" + pattern;
    }

    std::string speciesId(const std::string& pattern, const std::string& fallback) const {
        const auto identity = identityKey(pattern);
        auto it = identityToSpeciesId.find(identity);
        return it != identityToSpeciesId.end() ? it->second : fallback;
    }

    const bng::ast::MoleculeType& moleculeType(const std::string& name) const {
        auto it = molTypeByName.find(name);
        if (it != molTypeByName.end()) return *it->second;
        throw std::invalid_argument("SBML-Multi pattern references unknown molecule type " + name);
    }
};

struct UniqueMultiPattern {
    std::string text;
    std::string id;
    std::string identity;
    MultiPattern pattern;
};

std::string buildSpeciesGraphIdentityKey(const bng::ast::SpeciesGraph& graph,
                                         const std::string& compartment,
                                         bool compartmentPrefix) {
    return graph.canonicalLabel() + "|graph=" +
           graph.getGraph().get_BNG2_string_with_compartments() +
           "|compartment=" + compartment +
           "|prefix=" + (compartmentPrefix ? "1" : "0");
}

MultiPatternCache buildMultiPatternCache(const bng::ast::Model& model) {
    MultiPatternCache cache;
    cache.molTypeByName.reserve(model.getMoleculeTypes().size());
    for (const auto& type : model.getMoleculeTypes()) {
        cache.molTypeByName.emplace(type.getName(), &type);
    }

    const auto& seeds = model.getSeedSpecies();
    const auto& rules = model.getReactionRules();
    cache.seedPatternTexts.reserve(seeds.size());
    cache.patternTextToIdentity.reserve(seeds.size() + rules.size() * 4);
    cache.identityToSpeciesId.reserve(seeds.size() + rules.size() * 4);

    for (std::size_t index = 0; index < seeds.size(); ++index) {
        const auto& seed = seeds[index];
        const auto& pat = seed.getPattern();
        const auto& comp = seed.getCompartment();
        std::string seedText;
        if (comp.empty()) {
            seedText = pat;
        } else {
            bool hasComp = false;
            try {
                const auto& parsed = cache.parsePattern(pat);
                if (!parsed.compartment().empty()) {
                    hasComp = true;
                } else {
                    for (const auto& m : parsed.molecules()) {
                        if (!m.compartment.empty()) {
                            hasComp = true;
                            break;
                        }
                    }
                }
            } catch (const std::exception&) {
                hasComp = true;
            }
            seedText = hasComp ? pat : ("@" + comp + ":" + pat);
        }
        cache.seedPatternTexts.push_back(seedText);
        if (cache.patternTextToIdentity.find(seedText) == cache.patternTextToIdentity.end()) {
            cache.patternTextToIdentity.emplace(
                seedText,
                buildSpeciesGraphIdentityKey(
                    bng::ast::SpeciesGraph(seed.getGraph()), seed.getCompartment(), false));
        }
    }

    for (const auto& rule : rules) {
        const auto registerSide = [&](const std::vector<std::string>& texts,
                                      const std::vector<bng::ast::SpeciesGraph>& graphs) {
            const std::size_t n = std::min(texts.size(), graphs.size());
            for (std::size_t i = 0; i < n; ++i) {
                if (cache.patternTextToIdentity.find(texts[i]) == cache.patternTextToIdentity.end()) {
                    cache.patternTextToIdentity.emplace(
                        texts[i],
                        buildSpeciesGraphIdentityKey(
                            graphs[i], graphs[i].getCompartment(),
                            graphs[i].isCompartmentPrefix()));
                }
            }
        };
        registerSide(rule.getReactants(), rule.getReactantPatterns());
        registerSide(rule.getProducts(), rule.getProductPatterns());
    }

    for (std::size_t index = 0; index < seeds.size(); ++index) {
        const auto identity = cache.identityKey(cache.seedPatternTexts[index]);
        cache.identityToSpeciesId.emplace(identity, "S" + std::to_string(index + 1));
        cache.seedIndicesByIdentity[identity].push_back(index);
    }
    for (std::size_t index = 0; index < rules.size(); ++index) {
        const auto& rule = rules[index];
        const auto prefix = "RR" + std::to_string(index + 1);
        for (std::size_t p = 0; p < rule.getReactants().size(); ++p) {
            cache.identityToSpeciesId.emplace(
                cache.identityKey(rule.getReactants()[p]),
                prefix + "_R" + std::to_string(p + 1));
        }
        for (std::size_t p = 0; p < rule.getProducts().size(); ++p) {
            cache.identityToSpeciesId.emplace(
                cache.identityKey(rule.getProducts()[p]),
                prefix + "_P" + std::to_string(p + 1));
        }
    }

    return cache;
}

MultiObservableSpecies multiObservableSpecies(const bng::ast::Model& model,
                                              const MultiPatternCache& cache) {
    std::unordered_map<std::string, std::string> known = cache.identityToSpeciesId;
    // Collect binding components directly from seeds and rules (avoiding
    // recursion into multiObservableSpecies).
    std::map<std::string, std::set<std::string>> seedRuleBinding;
    auto collectBindingsFromPattern = [&](const std::string& text) {
        try {
            const auto& pat = cache.parsePattern(text);
            for (const auto& mol : pat.molecules()) {
                for (const auto& site : mol.sites) {
                    if (site.bondKind == BondKind::Exact ||
                        site.bondKind == BondKind::Bound ||
                        site.bondKind == BondKind::Any) {
                        seedRuleBinding[mol.moleculeType].insert(site.componentName);
                    }
                }
            }
        } catch (const std::exception&) {
        }
    };
    for (const auto& seed : model.getSeedSpecies()) {
        collectBindingsFromPattern(seed.getPattern());
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& r : rule.getReactants()) collectBindingsFromPattern(r);
        for (const auto& p : rule.getProducts()) collectBindingsFromPattern(p);
    }

    auto formatSingleMolPattern = [](const MultiPattern& pat,
                                     const std::map<std::string, std::pair<std::string, std::size_t>>& groupCounts) -> std::string {
        const auto& mol = pat.molecules().front();
        SbmlMultiTextWriter oss(64);
        if (!pat.compartment().empty()) {
            oss << "@" << pat.compartment() << ":";
        }
        oss << mol.moleculeType << "(";
        bool first = true;
        std::set<std::string> emittedGroups;
        for (const auto& site : mol.sites) {
            const auto git = groupCounts.find(site.componentName);
            if (git != groupCounts.end() && site.stateConstraint == git->second.first &&
                (site.bondKind == BondKind::Unspecified || site.bondKind == BondKind::Unbound)) {
                if (emittedGroups.insert(site.componentName).second) {
                    for (std::size_t k = 0; k < git->second.second; ++k) {
                        if (!first) oss << ",";
                        first = false;
                        oss << git->first << "~" << git->second.first;
                    }
                }
                continue;
            }
            if (!first) oss << ",";
            first = false;
            oss << site.componentName;
            if (!site.stateConstraint.empty()) oss << "~" << site.stateConstraint;
            if (site.bondKind == BondKind::Bound) oss << "!+";
            else if (site.bondKind == BondKind::Any) oss << "!?";
        }
        oss << ")";
        if (!mol.compartment.empty()) {
            oss << "@" << mol.compartment;
        }
        return oss.str();
    };

    MultiObservableSpecies result;
    auto registerTerm = [&](const std::string& patText, const std::string& newId) -> std::string {
        const auto identity = cache.identityKey(patText);
        auto found = known.find(identity);
        if (found == known.end()) {
            found = known.emplace(identity, newId).first;
            result.added.emplace_back(patText, newId);
        }
        return found->second;
    };

    for (std::size_t index = 0; index < model.getObservables().size(); ++index) {
        const auto& observable = model.getObservables()[index];
        const bool isMolecules = (observable.getType() != "Species");
        const auto& patterns = observable.getPatterns();
        std::vector<MultiObservableTerm> terms;
        const auto emitPatternForCompartments = [&](const std::string& patText,
                                                     const std::string& baseId,
                                                     std::size_t weight) {
            const auto& parsed = cache.parsePattern(patText);
            if (!model.getCompartments().empty() &&
                multiPatternCompartment(model, parsed).empty()) {
                for (std::size_t c = 0; c < model.getCompartments().size(); ++c) {
                    const std::string compText =
                        "@" + model.getCompartments()[c].getName() + ":" + patText;
                    const std::string compId = (c == 0)
                        ? baseId
                        : (baseId + "_c" + std::to_string(c + 1));
                    const std::string spId = registerTerm(compText, compId);
                    terms.push_back({spId, weight});
                }
            } else {
                const std::string spId = registerTerm(patText, baseId);
                terms.push_back({spId, weight});
            }
        };
        for (std::size_t p = 0; p < patterns.size(); ++p) {
            if (!multiObservablePatternSupported(patterns[p])) {
                throw std::invalid_argument(
                    "SBML-Multi writer cannot represent observable '" +
                    observable.getName() + "' pattern '" + patterns[p] +
                    "' with stoichiometry or count quantifiers");
            }
            const auto& pat = cache.parsePattern(patterns[p]);
            if (!isMolecules) {
                const bool ground = [&]() {
                    for (const auto& mol : pat.molecules()) {
                        const auto& molDecl = multiMoleculeType(model, mol.moleculeType);
                        const auto indexes = multiComponentIndexes(model, mol);
                        if (indexes.size() != molDecl.getComponents().size()) {
                            return false;
                        }
                        for (std::size_t siteIdx = 0; siteIdx < indexes.size(); ++siteIdx) {
                            const auto& component = molDecl.getComponents()[indexes[siteIdx]];
                            const auto& site = mol.sites[siteIdx];
                            if (!component.allowedStates.empty() &&
                                (site.stateConstraint.empty() ||
                                 site.stateConstraint == "?" ||
                                 site.stateConstraint == "*")) {
                                return false;
                            }
                            const bool isBind = component.allowedStates.empty() ||
                                (seedRuleBinding.count(mol.moleculeType) != 0 &&
                                 seedRuleBinding.at(mol.moleculeType).count(component.name) != 0);
                            if (isBind &&
                                site.bondKind != BondKind::Unspecified &&
                                site.bondKind != BondKind::Unbound &&
                                site.bondKind != BondKind::Exact) {
                                return false;
                            }
                        }
                    }
                    return true;
                }();
                if (!ground) {
                    throw std::invalid_argument(
                        "SBML-Multi writer cannot represent non-ground Species observable '" +
                        observable.getName() + "' pattern '" + patterns[p] +
                        "' without losing species-versus-molecules multiplicity semantics");
                }
            }
            bool expandedRepeatedSite = false;
            auto collectMolRepeatedPartial = [&](const bng::compile::PatternMoleculeDescriptor& mol,
                                                 const bng::ast::MoleculeType& molDecl) {
                std::vector<std::string> bindingFlags(molDecl.getComponents().size());
                for (std::size_t c = 0; c < molDecl.getComponents().size(); ++c) {
                    const auto& comp = molDecl.getComponents()[c];
                    const bool isBind = comp.allowedStates.empty() ||
                        (seedRuleBinding.count(mol.moleculeType) != 0 &&
                         seedRuleBinding.at(mol.moleculeType).count(comp.name) != 0);
                    if (isBind) bindingFlags[c] = "1";
                }
                const auto groups = collectMultiStateFeatureGroups(molDecl, bindingFlags);
                struct RepeatedGroupSpec {
                    std::string compName;
                    std::string state;
                    std::size_t specified = 0;
                    std::size_t totalOccur = 0;
                };
                std::vector<RepeatedGroupSpec> specs;
                for (const auto& group : groups) {
                    if (group.componentIndexes.size() <= 1) continue;
                    std::map<std::string, std::size_t> stateCounts;
                    std::size_t totalSpecified = 0;
                    for (const auto& site : mol.sites) {
                        if (site.componentName == group.name &&
                            !site.stateConstraint.empty() &&
                            site.stateConstraint != "?" &&
                            site.stateConstraint != "*") {
                            ++stateCounts[site.stateConstraint];
                            ++totalSpecified;
                        }
                    }
                    if (totalSpecified >= 1 && totalSpecified < group.componentIndexes.size()) {
                        if (stateCounts.size() != 1) {
                            throw std::invalid_argument(
                                "SBML-Multi writer cannot represent Molecules observable '" +
                                observable.getName() + "' pattern '" + patterns[p] +
                                "' with partial multi-state repeated components");
                        }
                        const auto& [st, cnt] = *stateCounts.begin();
                        specs.push_back({group.name, st, cnt, group.componentIndexes.size()});
                    }
                }
                return specs;
            };
            if (isMolecules && pat.moleculeCount() == 1) {
                const auto& mol = pat.molecules().front();
                const auto* molDecl = [&]() -> const bng::ast::MoleculeType* {
                    for (const auto& mt : model.getMoleculeTypes()) {
                        if (mt.getName() == mol.moleculeType) return &mt;
                    }
                    return nullptr;
                }();
                if (molDecl != nullptr) {
                    const auto specs = collectMolRepeatedPartial(mol, *molDecl);
                    if (!specs.empty()) {
                        std::size_t termBudget = 1;
                        for (const auto& spec : specs) {
                            const std::size_t choices = spec.totalOccur - spec.specified + 1;
                            if (termBudget > 64 / std::max<std::size_t>(1, choices)) {
                                throw std::invalid_argument(
                                    "SBML-Multi writer repeated-site expansion exceeds limit for observable '" +
                                    observable.getName() + "'");
                            }
                            termBudget *= choices;
                        }
                        expandedRepeatedSite = true;
                        std::size_t specSpecFactorial = 1;
                        for (const auto& spec : specs) {
                            specSpecFactorial = checkedMulSizeT(
                                specSpecFactorial, multiFactorial(spec.specified),
                                "SBML-Multi repeated-site observable multiplicity");
                        }
                        const std::size_t fullPatAut = multiPatternAutomorphismCount(pat);
                        const std::size_t baseOtherWeight =
                            (fullPatAut >= specSpecFactorial &&
                             fullPatAut % specSpecFactorial == 0)
                                ? (fullPatAut / specSpecFactorial)
                                : 1;
                        std::vector<std::size_t> counts(specs.size(), 0);
                        std::function<void(std::size_t)> emitCombo = [&](std::size_t g) {
                            if (g == specs.size()) {
                                bool isBase = true;
                                std::size_t totalWeight = baseOtherWeight;
                                std::map<std::string, std::pair<std::string, std::size_t>> groupCounts;
                                std::string occSuffix;
                                for (std::size_t i = 0; i < specs.size(); ++i) {
                                    const std::size_t k = specs[i].specified;
                                    const std::size_t j = counts[i];
                                    if (j != k) isBase = false;
                                    std::size_t binom = 1;
                                    for (std::size_t t = 1; t < k; ++t) {
                                        std::size_t num = j - t;
                                        std::size_t den = t;
                                        const std::size_t g1 = std::gcd(binom, den);
                                        binom /= g1;
                                        den /= g1;
                                        const std::size_t g2 = std::gcd(num, den);
                                        num /= g2;
                                        den /= g2;
                                        binom = checkedMulSizeT(
                                            binom, num,
                                            "SBML-Multi repeated-site binomial weight") / den;
                                    }
                                    const std::size_t termWeight = checkedMulSizeT(
                                        multiFactorial(k), binom,
                                        "SBML-Multi repeated-site term weight");
                                    totalWeight = checkedMulSizeT(
                                        totalWeight, termWeight,
                                        "SBML-Multi repeated-site total weight");
                                    groupCounts[specs[i].compName] = {specs[i].state, j};
                                    if (specs.size() == 1) {
                                        occSuffix = "_occ" + std::to_string(j);
                                    } else {
                                        occSuffix += "_occ" + std::to_string(i + 1) + "_" + std::to_string(j);
                                    }
                                }
                                const std::string patJ = isBase
                                    ? patterns[p]
                                    : formatSingleMolPattern(pat, groupCounts);
                                const std::string idJ = isBase
                                    ? multiObservableSpeciesId(index, p)
                                    : multiObservableSpeciesId(index, p) + occSuffix;
                                emitPatternForCompartments(patJ, idJ, totalWeight);
                                return;
                            }
                            for (std::size_t j = specs[g].specified; j <= specs[g].totalOccur; ++j) {
                                counts[g] = j;
                                emitCombo(g + 1);
                            }
                        };
                        emitCombo(0);
                    }
                }
            } else if (isMolecules && pat.moleculeCount() > 1) {
                for (const auto& mol : pat.molecules()) {
                    const auto* molDecl = [&]() -> const bng::ast::MoleculeType* {
                        for (const auto& mt : model.getMoleculeTypes()) {
                            if (mt.getName() == mol.moleculeType) return &mt;
                        }
                        return nullptr;
                    }();
                    if (molDecl != nullptr && !collectMolRepeatedPartial(mol, *molDecl).empty()) {
                        throw std::invalid_argument(
                            "SBML-Multi writer cannot represent multi-molecule Molecules observable '" +
                            observable.getName() + "' pattern '" + patterns[p] +
                            "' with partial repeated components");
                    }
                }
            }
            if (!expandedRepeatedSite) {
                const std::size_t weight = isMolecules ? multiPatternAutomorphismCount(pat) : 1;
                emitPatternForCompartments(patterns[p], multiObservableSpeciesId(index, p), weight);
            }
        }
        result.terms.push_back(std::move(terms));
    }
    return result;
}

// Collect unique pattern species once in stable seed -> rule -> observable order.
std::vector<UniqueMultiPattern> collectUniqueMultiPatterns(
    const bng::ast::Model& model,
    const MultiPatternCache& cache,
    const MultiObservableSpecies& obsSpecies) {
    std::vector<UniqueMultiPattern> out;
    std::unordered_set<std::string> visited;
    const auto addUnique = [&](const std::string& text, const std::string& id) {
        auto identity = cache.identityKey(text);
        if (visited.insert(identity).second) {
            const auto& parsed = cache.parsePattern(text);
            out.push_back(UniqueMultiPattern{text, id, std::move(identity), parsed});
        }
    };
    for (std::size_t index = 0; index < model.getSeedSpecies().size(); ++index) {
        addUnique(cache.seedPatternTexts[index], "S" + std::to_string(index + 1));
    }
    for (std::size_t index = 0; index < model.getReactionRules().size(); ++index) {
        const auto& rule = model.getReactionRules()[index];
        const auto prefix = "RR" + std::to_string(index + 1);
        for (std::size_t p = 0; p < rule.getReactants().size(); ++p) {
            addUnique(rule.getReactants()[p], prefix + "_R" + std::to_string(p + 1));
        }
        for (std::size_t p = 0; p < rule.getProducts().size(); ++p) {
            addUnique(rule.getProducts()[p], prefix + "_P" + std::to_string(p + 1));
        }
    }
    for (const auto& [text, id] : obsSpecies.added) {
        addUnique(text, id);
    }
    return out;
}

// The components that take part in a bond somewhere in the model (an exact
// bond, !+ or !?), by molecule type and component name.  BNG2 calls them the
// binding components (SBMLMultiAux.pm extractBindingComponents); a binding
// component that also has states is a binding-site species type carrying its
// own species feature type (ComponentType.pm toSBMLMultiSpeciesTypeBinding).
std::map<std::string, std::set<std::string>> multiBindingComponents(
    const std::vector<UniqueMultiPattern>& uniquePatterns) {
    std::map<std::string, std::set<std::string>> binding;
    for (const auto& entry : uniquePatterns) {
        for (const auto& molecule : entry.pattern.molecules()) {
            for (const auto& site : molecule.sites) {
                if (site.bondKind == BondKind::Exact || site.bondKind == BondKind::Bound ||
                    site.bondKind == BondKind::Any) {
                    binding[molecule.moleculeType].insert(site.componentName);
                }
            }
        }
    }
    return binding;
}

// A component is a binding site when it has no states (a pure binding site)
// or when it has states and binds somewhere in the model.
bool isMultiBindingSite(const std::map<std::string, std::set<std::string>>& binding,
                        const std::string& moleculeType,
                        const bng::ast::ComponentType& component) {
    if (component.allowedStates.empty()) return true;
    const auto found = binding.find(moleculeType);
    return found != binding.end() && found->second.count(component.name) != 0;
}

std::string multiBindingSiteId(const std::string& validMolecule,
                               const std::string& validComponent, std::size_t index) {
    return "bst_" + validMolecule + "_" + validComponent + "_" + std::to_string(index + 1);
}

std::string multiValidId(const std::string& text) {
    std::string result;
    bool first = true;
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            result += c;
            first = false;
        } else if (!first) {
            result += '_';
        }
    }
    if (!result.empty() && std::isdigit(static_cast<unsigned char>(result.front()))) result.insert(0, "_");
    return result.empty() ? "species" : result;
}

std::vector<bool> multiRoleClonedMolecules(const bng::ast::Model& model,
                                           const MultiPattern& pattern) {
    std::vector<bool> cloned(pattern.moleculeCount(), false);
    std::map<std::size_t, std::vector<std::pair<std::size_t, std::size_t>>> bonds;
    for (std::size_t m = 0; m < pattern.moleculeCount(); ++m) {
        const auto& molecule = pattern.molecules()[m];
        const auto indexes = multiComponentIndexes(model, molecule);
        for (std::size_t site = 0; site < molecule.sites.size(); ++site) {
            if (molecule.sites[site].bondKind == BondKind::Exact) {
                bonds[molecule.sites[site].bondGroup.value].emplace_back(m, indexes[site]);
            }
        }
    }
    for (const auto& [group, endpoints] : bonds) {
        (void)group;
        if (endpoints.size() != 2 || endpoints[0].first == endpoints[1].first) continue;
        const auto& a = pattern.molecules()[endpoints[0].first];
        const auto& b = pattern.molecules()[endpoints[1].first];
        const auto& aComponent = multiMoleculeType(model, a.moleculeType).getComponents()[endpoints[0].second];
        const auto& bComponent = multiMoleculeType(model, b.moleculeType).getComponents()[endpoints[1].second];
        const bool sameType = multiBindingSiteId(
            multiValidId(a.moleculeType), multiValidId(aComponent.name), endpoints[0].second) ==
            multiBindingSiteId(multiValidId(b.moleculeType),
                               multiValidId(bComponent.name), endpoints[1].second);
        if (sameType) cloned[std::max(endpoints[0].first, endpoints[1].first)] = true;
    }
    return cloned;
}

std::string multiRoleSpeciesTypeId(const std::string& moleculeType,
                                   const std::string& patternType,
                                   std::size_t molecule) {
    return "st_" + multiValidId(moleculeType) + "_role_" +
           multiValidId(patternType) + "_M" + std::to_string(molecule + 1);
}

std::string multiRoleId(const std::string& base, const std::string& roleType) {
    return base + "_role_" + roleType.substr(3);
}

using ExtraGlobalMap = std::unordered_map<std::string, std::vector<std::string>>;

bool isMultiClockTimeName(
    const std::string& name,
    const std::set<std::string>& knownGlobals,
    const std::set<std::string>& boundArgs = {}) {
    if (boundArgs.count(name) != 0) return false;
    if (name == "time") return true;
    return (name == "t" || name == "TIME") && knownGlobals.count(name) == 0;
}

std::set<std::string> collectKnownMultiGlobals(const bng::ast::Model& model) {
    std::set<std::string> knownGlobals;
    for (const auto& param : model.getParameters().all()) {
        knownGlobals.insert(param.getName());
    }
    for (const auto& comp : model.getCompartments()) {
        knownGlobals.insert(comp.getName());
    }
    for (const auto& obs : model.getObservables()) {
        knownGlobals.insert(obs.getName());
    }
    for (const auto& func : model.getFunctions()) {
        if (func.getArgs().empty()) {
            knownGlobals.insert(func.getName());
        }
    }
    return knownGlobals;
}

void collectExprGlobals(
    const bng::ast::Expression& expr,
    const std::set<std::string>& boundArgs,
    const std::set<std::string>& paramFuncNames,
    const std::set<std::string>& knownGlobals,
    std::set<std::string>& out) {
    using Kind = bng::ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return;
    case Kind::Identifier: {
        const auto& name = expr.name();
        if (isMultiClockTimeName(name, knownGlobals, boundArgs)) {
            out.insert("time");
        } else if (boundArgs.count(name) == 0 && knownGlobals.count(name) != 0) {
            out.insert(name);
        }
        return;
    }
    case Kind::Unary:
    case Kind::Binary:
    case Kind::TableFunction:
        for (const auto& child : expr.args()) {
            collectExprGlobals(child, boundArgs, paramFuncNames, knownGlobals, out);
        }
        return;
    case Kind::Function:
    case Kind::ObservableRef: {
        const auto& name = expr.name();
        if (expr.args().empty()) {
            if (paramFuncNames.count(name) == 0) {
                if (isMultiClockTimeName(name, knownGlobals, boundArgs)) {
                    out.insert("time");
                } else if (boundArgs.count(name) == 0 && knownGlobals.count(name) != 0) {
                    out.insert(name);
                }
            }
            return;
        }
        for (const auto& child : expr.args()) {
            collectExprGlobals(child, boundArgs, paramFuncNames, knownGlobals, out);
        }
        return;
    }
    }
}

void collectCalledParamFuncs(
    const bng::ast::Expression& expr,
    const std::set<std::string>& paramFuncNames,
    std::set<std::string>& out) {
    if ((expr.kind() == bng::ast::ExpressionKind::Function ||
         expr.kind() == bng::ast::ExpressionKind::ObservableRef) &&
        !expr.args().empty() &&
        paramFuncNames.count(expr.name()) != 0) {
        out.insert(expr.name());
    }
    for (const auto& child : expr.args()) {
        collectCalledParamFuncs(child, paramFuncNames, out);
    }
}

ExtraGlobalMap computeParameterizedFunctionExtraGlobals(const bng::ast::Model& model) {
    std::set<std::string> paramFuncNames;
    for (const auto& func : model.getFunctions()) {
        if (!func.getArgs().empty()) {
            paramFuncNames.insert(func.getName());
        }
    }
    const auto knownGlobals = collectKnownMultiGlobals(model);
    std::unordered_map<std::string, std::set<std::string>> globalSets;
    std::unordered_map<std::string, std::set<std::string>> callees;
    for (const auto& func : model.getFunctions()) {
        if (func.getArgs().empty()) continue;
        std::set<std::string> bound(func.getArgs().begin(), func.getArgs().end());
        collectExprGlobals(func.getExpression(), bound, paramFuncNames, knownGlobals,
                           globalSets[func.getName()]);
        collectCalledParamFuncs(func.getExpression(), paramFuncNames, callees[func.getName()]);
    }
    // Transitive closure for nested parameterized function calls: callees'
    // captured globals are propagated even when shadowed by a caller's own
    // formal parameter so the caller forwards the true global binding.
    bool changed = true;
    for (std::size_t iter = 0; changed && iter <= paramFuncNames.size(); ++iter) {
        changed = false;
        for (const auto& [fn, calls] : callees) {
            auto& target = globalSets[fn];
            for (const auto& callee : calls) {
                for (const auto& g : globalSets[callee]) {
                    if (target.insert(g).second) {
                        changed = true;
                    }
                }
            }
        }
    }
    ExtraGlobalMap result;
    for (const auto& [fn, set] : globalSets) {
        if (!set.empty()) {
            result[fn].assign(set.begin(), set.end());
        }
    }
    return result;
}

bng::ast::Expression rewriteMultiExprCalls(
    const bng::ast::Expression& expr,
    const ExtraGlobalMap& extraGlobals,
    bool replaceTimeWithParam,
    const std::unordered_map<std::string, std::string>& extraBvarIds = {},
    const std::set<std::string>& boundArgs = {},
    const std::set<std::string>& knownGlobals = {}) {
    using Kind = bng::ast::ExpressionKind;
    const auto timeBvarId = [&]() -> std::string {
        if (const auto it = extraBvarIds.find("time"); it != extraBvarIds.end()) {
            return it->second;
        }
        return "__bng_time";
    };
    switch (expr.kind()) {
    case Kind::Number:
        return expr;
    case Kind::Identifier:
        if (replaceTimeWithParam &&
            isMultiClockTimeName(expr.name(), knownGlobals, boundArgs)) {
            return bng::ast::Expression::identifier(timeBvarId());
        }
        return expr;
    case Kind::Unary:
        return bng::ast::Expression::unary(
            expr.name(),
            rewriteMultiExprCalls(expr.args().front(), extraGlobals, replaceTimeWithParam,
                                  extraBvarIds, boundArgs, knownGlobals));
    case Kind::Binary:
        return bng::ast::Expression::binary(
            expr.name(),
            rewriteMultiExprCalls(expr.args()[0], extraGlobals, replaceTimeWithParam,
                                  extraBvarIds, boundArgs, knownGlobals),
            rewriteMultiExprCalls(expr.args()[1], extraGlobals, replaceTimeWithParam,
                                  extraBvarIds, boundArgs, knownGlobals));
    case Kind::Function:
    case Kind::ObservableRef: {
        if (expr.args().empty()) {
            if (replaceTimeWithParam &&
                isMultiClockTimeName(expr.name(), knownGlobals, boundArgs)) {
                return bng::ast::Expression::identifier(timeBvarId());
            }
            if (const auto it = extraBvarIds.find(expr.name());
                it != extraBvarIds.end() && boundArgs.count(expr.name()) != 0) {
                return bng::ast::Expression::identifier(it->second);
            }
            return expr;
        }
        std::vector<bng::ast::Expression> newArgs;
        newArgs.reserve(expr.args().size());
        for (const auto& arg : expr.args()) {
            newArgs.push_back(rewriteMultiExprCalls(arg, extraGlobals, replaceTimeWithParam,
                                                    extraBvarIds, boundArgs, knownGlobals));
        }
        if (const auto it = extraGlobals.find(expr.name()); it != extraGlobals.end()) {
            for (const auto& globalName : it->second) {
                if (const auto bvarIt = extraBvarIds.find(globalName);
                    bvarIt != extraBvarIds.end()) {
                    newArgs.push_back(bng::ast::Expression::identifier(bvarIt->second));
                } else if (replaceTimeWithParam && globalName == "time") {
                    newArgs.push_back(bng::ast::Expression::identifier(timeBvarId()));
                } else {
                    newArgs.push_back(bng::ast::Expression::identifier(globalName));
                }
            }
        }
        if (expr.kind() == Kind::ObservableRef) {
            return bng::ast::Expression::observableRef(expr.name(), std::move(newArgs));
        }
        return bng::ast::Expression::function(expr.name(), std::move(newArgs));
    }
    case Kind::TableFunction: {
        if (expr.args().empty()) return expr;
        return bng::ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            rewriteMultiExprCalls(expr.args().front(), extraGlobals, replaceTimeWithParam,
                                  extraBvarIds, boundArgs, knownGlobals),
            expr.tableMethod());
    }
    }
    return expr;
}

bool expressionContainsImplicitSaturatingMacroMulti(
    const bng::ast::Expression& expr,
    const bng::ast::Model& model,
    int depth = 0) {
    if (depth > 32) return false;
    if (expr.kind() == bng::ast::ExpressionKind::Function ||
        expr.kind() == bng::ast::ExpressionKind::ObservableRef) {
        const std::string lower = bng::io::detail::toLowerAscii(expr.name());
        const std::size_t nargs = expr.args().size();
        if ((lower == "sat" && (nargs == 1 || nargs == 2)) ||
            (lower == "mm" && nargs == 2) ||
            (lower == "hill" && (nargs == 2 || nargs == 3))) {
            return true;
        }
        if (expr.args().empty()) {
            for (const auto& fn : model.getFunctions()) {
                if (fn.getName() == expr.name() && fn.getArgs().empty()) {
                    if (expressionContainsImplicitSaturatingMacroMulti(
                            fn.getExpression(), model, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    } else if (expr.kind() == bng::ast::ExpressionKind::Identifier) {
        if (!model.getParameters().contains(expr.name())) {
            for (const auto& fn : model.getFunctions()) {
                if (fn.getName() == expr.name() && fn.getArgs().empty()) {
                    if (expressionContainsImplicitSaturatingMacroMulti(
                            fn.getExpression(), model, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    }
    for (const auto& child : expr.args()) {
        if (expressionContainsImplicitSaturatingMacroMulti(child, model, depth)) {
            return true;
        }
    }
    return false;
}

bool expressionContainsAnySaturatingMacroMulti(
    const bng::ast::Expression& expr,
    const bng::ast::Model& model,
    int depth = 0) {
    if (depth > 32) return false;
    if (expr.kind() == bng::ast::ExpressionKind::Function ||
        expr.kind() == bng::ast::ExpressionKind::ObservableRef) {
        const std::string lower = bng::io::detail::toLowerAscii(expr.name());
        if (lower == "sat" || lower == "mm" || lower == "hill") {
            return true;
        }
        for (const auto& fn : model.getFunctions()) {
            if (fn.getName() == expr.name() && fn.getArgs().size() == expr.args().size()) {
                if (expressionContainsAnySaturatingMacroMulti(
                        fn.getExpression(), model, depth + 1)) {
                    return true;
                }
            }
        }
    } else if (expr.kind() == bng::ast::ExpressionKind::Identifier) {
        if (!model.getParameters().contains(expr.name())) {
            for (const auto& fn : model.getFunctions()) {
                if (fn.getName() == expr.name() && fn.getArgs().empty()) {
                    if (expressionContainsAnySaturatingMacroMulti(
                            fn.getExpression(), model, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    }
    for (const auto& child : expr.args()) {
        if (expressionContainsAnySaturatingMacroMulti(child, model, depth)) {
            return true;
        }
    }
    return false;
}

bng::ast::Expression substituteMultiSpeciesRefs(
    const bng::ast::Expression& expr,
    const std::vector<std::string>& reactantIds) {
    using Kind = bng::ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return expr;
    case Kind::TableFunction: {
        if (expr.args().empty()) return expr;
        return bng::ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            substituteMultiSpeciesRefs(expr.args().front(), reactantIds),
            expr.tableMethod());
    }
    case Kind::Identifier:
        if (expr.name().rfind("__bng_sp_", 0) == 0) {
            const auto idx = std::stoull(expr.name().substr(9));
            if (idx < reactantIds.size()) {
                return bng::ast::Expression::identifier(reactantIds[idx]);
            }
        }
        return expr;
    case Kind::Unary:
        return bng::ast::Expression::unary(
            expr.name(), substituteMultiSpeciesRefs(expr.args().front(), reactantIds));
    case Kind::Binary:
        return bng::ast::Expression::binary(
            expr.name(),
            substituteMultiSpeciesRefs(expr.args()[0], reactantIds),
            substituteMultiSpeciesRefs(expr.args()[1], reactantIds));
    case Kind::Function:
    case Kind::ObservableRef: {
        std::vector<bng::ast::Expression> args;
        args.reserve(expr.args().size());
        for (const auto& arg : expr.args()) {
            args.push_back(substituteMultiSpeciesRefs(arg, reactantIds));
        }
        return expr.kind() == Kind::Function
            ? bng::ast::Expression::function(expr.name(), std::move(args))
            : bng::ast::Expression::observableRef(expr.name(), std::move(args));
    }
    }
    return expr;
}

void rejectScopedObservableCalls(
    const bng::ast::Expression& expr,
    const std::unordered_set<std::string>& observableNames) {
    using Kind = bng::ast::ExpressionKind;
    if ((expr.kind() == Kind::Function || expr.kind() == Kind::ObservableRef) &&
        !expr.args().empty() &&
        observableNames.count(expr.name()) != 0) {
        throw std::invalid_argument(
            "SBML-Multi cannot represent BNGL local-scope observable reference '" +
            expr.toString() + "'");
    }
    for (const auto& child : expr.args()) {
        rejectScopedObservableCalls(child, observableNames);
    }
}

void rejectUnsupportedMultiRuleFeatures(const bng::ast::Model& model) {
    std::unordered_set<std::string> observableNames;
    for (const auto& obs : model.getObservables()) {
        observableNames.insert(obs.getName());
    }
    for (const auto& func : model.getFunctions()) {
        rejectScopedObservableCalls(func.getExpression(), observableNames);
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& modifier : rule.getModifiers()) {
            if (!bng::compile::isTotalRateModifier(modifier)) {
                throw std::invalid_argument(
                    "SBML-Multi cannot represent BNGL reaction rule modifier '" +
                    modifier + "'");
            }
        }
        for (const auto& pattern : rule.getReactants()) {
            if (pattern.find('%') != std::string::npos) {
                throw std::invalid_argument(
                    "SBML-Multi cannot represent BNGL local function scope labels "
                    "in reaction rule pattern '" + pattern + "'");
            }
        }
        for (const auto& pattern : rule.getProducts()) {
            if (pattern.find('%') != std::string::npos) {
                throw std::invalid_argument(
                    "SBML-Multi cannot represent BNGL local function scope labels "
                    "in reaction rule pattern '" + pattern + "'");
            }
        }
        for (const auto& rate : rule.getRates()) {
            rejectScopedObservableCalls(rate, observableNames);
        }
    }
}

} // namespace

struct SbmlMultiWriter::ExportContext {
    MultiPatternCache patterns;
    MultiObservableSpecies observableSpecies;
    std::vector<UniqueMultiPattern> uniquePatterns;
    std::map<std::string, std::set<std::string>> binding;
    SbmlWriter::SymbolIds symbols;
    std::unordered_map<std::string, std::vector<std::string>> extraGlobals;
};

SbmlWriter::SymbolIds SbmlMultiWriter::computeMultiSymbolIds(
    const bng::ast::Model& model, const ExportContext& ctx) {
    SbmlWriter::SymbolIds symbols;
    std::unordered_set<std::string> used;
    used.insert("time");

    // Reserve all SBML-Multi species, speciesType, and reaction IDs that share
    // SBML's model-wide SId namespace before allocating compartments/symbols.
    for (const auto& entry : ctx.uniquePatterns) {
        if (entry.pattern.moleculeCount() == 0) continue;
        used.insert(entry.id);
        used.insert(multiTypeId(entry.pattern, entry.id));
    }
    for (const auto& molType : model.getMoleculeTypes()) {
        used.insert("st_" + SbmlMultiWriter::makeValidSBMLId(molType.getName()));
    }
    for (std::size_t index = 0; index < model.getReactionRules().size(); ++index) {
        const std::string rxnId = "RR" + std::to_string(index + 1);
        used.insert(rxnId);
        if (model.getReactionRules()[index].isBidirectional()) {
            used.insert(rxnId + "r");
        }
    }
    bool hasDefaultCompartment = false;
    for (const auto& compartment : model.getCompartments()) {
        if (SbmlMultiWriter::makeValidSBMLId(compartment.getName()) == "default") {
            hasDefaultCompartment = true;
            break;
        }
    }
    if (!hasDefaultCompartment) {
        used.insert("default");
    }

    const auto allocate = [&](const std::string& source, const std::string& prefix) {
        const std::string base = SbmlMultiWriter::makeValidSBMLId(source);
        std::string candidate = base;
        if (used.count(candidate) != 0) {
            candidate = prefix + base;
            std::size_t suffix = 2;
            while (used.count(candidate) != 0) {
                candidate = prefix + base + "_" + std::to_string(suffix++);
            }
        }
        used.insert(candidate);
        return candidate;
    };

    for (const auto& compartment : model.getCompartments()) {
        const auto id = allocate(compartment.getName(), "comp_");
        symbols.compartments.emplace(compartment.getName(), id);
        symbols.compartments.emplace(SbmlMultiWriter::makeValidSBMLId(compartment.getName()), id);
    }
    for (const auto& parameter : model.getParameters().all()) {
        const auto id = allocate(parameter.getName(), "param_");
        symbols.parameters.emplace(parameter.getName(), id);
        symbols.parameters.emplace(SbmlMultiWriter::makeValidSBMLId(parameter.getName()), id);
    }
    for (const auto& func : model.getFunctions()) {
        if (!func.getArgs().empty()) {
            symbols.parameterizedFunctions.emplace(func.getName(), func.getArgs().size());
        }
        if (func.getArgs().empty() &&
            !expressionContainsImplicitSaturatingMacroMulti(func.getExpression(), model)) {
            const auto id = allocate(func.getName(), "func_");
            symbols.functions.emplace(func.getName(), id);
            symbols.functions.emplace(SbmlMultiWriter::makeValidSBMLId(func.getName()), id);
        }
    }
    for (const auto& func : model.getFunctions()) {
        if (func.getArgs().empty()) continue;
        const auto id = allocate(func.getName(), "func_");
        symbols.functions.emplace(func.getName(), id);
        symbols.functions.emplace(SbmlMultiWriter::makeValidSBMLId(func.getName()), id);
    }
    for (const auto& obs : model.getObservables()) {
        const auto id = allocate(obs.getName(), "obs_");
        symbols.observables.emplace(obs.getName(), id);
        symbols.observables.emplace(SbmlMultiWriter::makeValidSBMLId(obs.getName()), id);
    }
    return symbols;
}

std::string SbmlMultiWriter::escapeXml(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    for (char c : text) {
        switch (c) {
            case '&': result += "&amp;"; break;
            case '<': result += "&lt;"; break;
            case '>': result += "&gt;"; break;
            case '"': result += "&quot;"; break;
            case '\'': result += "&apos;"; break;
            default: result += c; break;
        }
    }
    return result;
}

std::string SbmlMultiWriter::makeValidSBMLId(const std::string& text) {
    std::string result;
    result.reserve(text.size());

    bool firstChar = true;
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            result += c;
            firstChar = false;
        } else if (c == '_') {
            result += '_';
            firstChar = false;
        } else if (!firstChar) {
            result += '_';
        }
    }

    if (!result.empty() && std::isdigit(static_cast<unsigned char>(result[0]))) {
        result = "_" + result;
    }

    return result.empty() ? "species" : result;
}

std::string SbmlMultiWriter::write(const ast::Model& model) {
    Options options;
    return write(model, options);
}

std::string SbmlMultiWriter::write(const ast::Model& model, const Options& options) {
    engine::requireNoDelayedRuleSemantics(model, "SBML-Multi export");
    std::optional<compile::CompiledModel> ownedCompiled;
    const compile::CompiledModel* compiledPtr = options.precompiled;
    if (!compiledPtr) {
        ownedCompiled.emplace(model);
        compiledPtr = &(*ownedCompiled);
    }
    const compile::CompiledModel& compiled = *compiledPtr;
    requireNoEnergySemantics(compiled, "SBML-multi");
    compile::requireNoNativeEvents(model, "SBML-Multi export");
    if (sbml_units::enabled(compiled) && !model.getReactionRules().empty()) {
        throw std::invalid_argument(
            "SBML-Multi cannot preserve unit-aware reaction-rule rates because "
            "the writer emits authored rate expressions without converting them "
            "to the exported item/time basis");
    }
    rejectUnsupportedMultiRuleFeatures(model);
    ExportContext ctx;
    ctx.patterns = buildMultiPatternCache(model);
    ctx.observableSpecies = multiObservableSpecies(model, ctx.patterns);
    ctx.uniquePatterns = collectUniqueMultiPatterns(model, ctx.patterns, ctx.observableSpecies);
    ctx.binding = multiBindingComponents(ctx.uniquePatterns);
    ctx.symbols = computeMultiSymbolIds(model, ctx);
    ctx.extraGlobals = computeParameterizedFunctionExtraGlobals(model);
    SbmlWriter::ScopedSbmlTarget scopedTarget(options.level, options.version);
    SbmlMultiTextWriter sbml(
        ctx.uniquePatterns.size() * 256 + model.getReactionRules().size() * 512 + 1024);

    // SBML L3V1 header with Multi package namespace
    sbml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    sbml << "<!-- Created by BioNetGen C++ (writeSBMLMulti) -->\n";
    sbml << "<sbml xmlns=\"http://www.sbml.org/sbml/level3/version1/core\"\n";
    sbml << "      xmlns:multi=\"http://www.sbml.org/sbml/level3/version1/multi/version1\"\n";
    sbml << "      level=\"" << options.level << "\" version=\"" << options.version
         << "\" multi:required=\"true\">\n";

    sbml << "  <model id=\"" << escapeXml(makeValidSBMLId(model.getModelName())) << "\" name=\""
         << escapeXml(model.getModelName()) << "\""
         << sbml_units::modelAttributes(compiled) << ">\n";

    // Parameterized BNGL functions as SBML Core functionDefinitions
    {
        bool hasParameterizedFunctions = false;
        for (const auto& func : model.getFunctions()) {
            if (!func.getArgs().empty()) {
                hasParameterizedFunctions = true;
                break;
            }
        }
        if (hasParameterizedFunctions) {
            const auto& extraGlobals = ctx.extraGlobals;
            const auto knownGlobals = collectKnownMultiGlobals(model);
            const auto& symbols = ctx.symbols;
            sbml << "    <listOfFunctionDefinitions>\n";
            for (const auto& func : model.getFunctions()) {
                if (func.getArgs().empty()) continue;
                auto localSymbols = symbols;
                std::set<std::string> boundArgs(func.getArgs().begin(), func.getArgs().end());
                std::unordered_set<std::string> usedBvars(func.getArgs().begin(), func.getArgs().end());
                for (const auto& arg : func.getArgs()) {
                    localSymbols.compartments.erase(arg);
                    localSymbols.parameters.erase(arg);
                    localSymbols.observables.erase(arg);
                    localSymbols.functions.erase(arg);
                }
                const auto extraIt = extraGlobals.find(func.getName());
                const bool hasExtra = extraIt != extraGlobals.end();
                const auto fnIdIt = symbols.functions.find(func.getName());
                const std::string fnId = fnIdIt != symbols.functions.end()
                    ? fnIdIt->second : makeValidSBMLId(func.getName());
                sbml << "      <functionDefinition id=\"" << fnId
                     << "\" name=\"" << escapeXml(func.getName()) << "\">\n"
                     << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n"
                     << "          <lambda>\n";
                for (const auto& arg : func.getArgs()) {
                    sbml << "            <bvar><ci> " << escapeXml(arg) << " </ci></bvar>\n";
                }
                std::unordered_map<std::string, std::string> extraBvarIds;
                if (hasExtra) {
                    for (const auto& globalName : extraIt->second) {
                        std::string bvarId = globalName == "time" ? "__bng_time" : globalName;
                        if (globalName != "time") {
                            if (const auto paramIt = symbols.parameters.find(globalName);
                                paramIt != symbols.parameters.end()) {
                                bvarId = paramIt->second;
                            } else if (const auto obsIt = symbols.observables.find(globalName);
                                       obsIt != symbols.observables.end()) {
                                bvarId = obsIt->second;
                            } else if (const auto funcIt = symbols.functions.find(globalName);
                                       funcIt != symbols.functions.end()) {
                                bvarId = funcIt->second;
                            } else if (const auto compIt = symbols.compartments.find(globalName);
                                       compIt != symbols.compartments.end()) {
                                bvarId = compIt->second;
                            }
                        }
                        if (usedBvars.count(bvarId) != 0) {
                            const std::string base = "__bng_global_" + makeValidSBMLId(globalName);
                            bvarId = base;
                            std::size_t suffix = 2;
                            while (usedBvars.count(bvarId) != 0 || knownGlobals.count(bvarId) != 0) {
                                bvarId = base + "_" + std::to_string(suffix++);
                            }
                        }
                        usedBvars.insert(bvarId);
                        extraBvarIds.emplace(globalName, bvarId);
                        if (globalName != "time" && boundArgs.count(globalName) == 0) {
                            localSymbols.parameters[globalName] = bvarId;
                        }
                        sbml << "            <bvar><ci> " << escapeXml(bvarId) << " </ci></bvar>\n";
                    }
                }
                const auto bodyExpr = rewriteMultiExprCalls(
                    func.getExpression(), extraGlobals, true, extraBvarIds, boundArgs, knownGlobals);
                sbml << SbmlWriter::exprToMathML(bodyExpr, "            ", localSymbols)
                     << "          </lambda>\n"
                     << "        </math>\n"
                     << "      </functionDefinition>\n";
            }
            sbml << "    </listOfFunctionDefinitions>\n";
        }
    }

    // SBML Multi reuses SBML Core's unit system.  Emit the exact same Core
    // unit definitions as the flattened writer; no Multi-specific aliases
    // or conversion rules are introduced here.
    sbml << sbml_units::writeUnitDefinitions(compiled);

    // Species types (molecule types with components and states)
    sbml << writeSpeciesTypes(model, ctx);

    // Compartments
    sbml << writeCompartments(model, compiled, ctx);

    // Parameters
    sbml << writeParameters(model, compiled, ctx, options.algebraicRules);

    // Seed species with multi:speciesType references
    sbml << writeSeedSpecies(model, compiled, ctx);

    // Observable projections as Core assignment rules (plus algebraic rules)
    sbml << writeObservableRules(model, ctx, options.algebraicRules);

    // Reaction rules with pattern matching
    sbml << writeReactionRules(model, ctx);

    sbml << "  </model>\n";
    sbml << "</sbml>\n";

    return sbml.str();
}

std::string SbmlMultiWriter::writeCompartments(
    const ast::Model& model, const compile::CompiledModel& compiled,
    const ExportContext& ctx) {
    SbmlMultiTextWriter sbml(model.getCompartments().size() * 160 + 256);
    const auto& symbols = ctx.symbols;
    const auto compartmentId = [&](const std::string& name) -> std::string {
        if (const auto it = symbols.compartments.find(name);
            it != symbols.compartments.end()) {
            return it->second;
        }
        return makeValidSBMLId(name);
    };

    bool needsDefault = model.getCompartments().empty();
    if (!needsDefault) {
        for (const auto& entry : ctx.uniquePatterns) {
            if (entry.pattern.moleculeCount() == 0) continue;
            std::string compartment = multiPatternCompartment(model, entry.pattern);
            if (compartment.empty()) {
                needsDefault = true;
                break;
            }
        }
    }

    bool defaultDeclared = false;
    for (const auto& comp : model.getCompartments()) {
        if (compartmentId(comp.getName()) == "default") {
            defaultDeclared = true;
            break;
        }
    }

    sbml << "    <listOfCompartments>\n";
    if (needsDefault && !defaultDeclared) {
        sbml << "      <compartment id=\"default\" spatialDimensions=\"3\" "
                "size=\"1\" constant=\"true\" multi:isType=\"false\"/>\n";
    }
    for (const auto& comp : model.getCompartments()) {
        const bool dynamicComp = NetWriter::isDynamicCompartment(comp, model);
        sbml << "      <compartment id=\"" << compartmentId(comp.getName())
             << "\" name=\"" << escapeXml(comp.getName())
             << "\" spatialDimensions=\"" << comp.getDimension()
             << "\" size=\"" << comp.getVolume()
             << "\" constant=\"" << (dynamicComp ? "false" : "true") << "\""
             << sbml_units::attribute(compiled, comp.getUnitName())
             << " multi:isType=\"false\"";

        if (!comp.getParent().empty()) {
            // SBML Level 3 Core removed the Level 2 `outside` attribute on
            // <compartment>. Preserve parent hierarchy via writer annotation.
            sbml << ">\n"
                 << "        <annotation><bng:outside "
                    "xmlns:bng=\"https://bionetgen.org/sbml\">"
                 << escapeXml(compartmentId(comp.getParent()))
                 << "</bng:outside></annotation>\n"
                 << "      </compartment>\n";
        } else {
            sbml << "/>\n";
        }
    }
    sbml << "    </listOfCompartments>\n";
    return sbml.str();
}

std::string SbmlMultiWriter::writeSpeciesTypes(
    const ast::Model& model, const ExportContext& ctx) {
    if (model.getMoleculeTypes().empty()) {
        return {};
    }
    SbmlMultiTextWriter sbml(model.getMoleculeTypes().size() * 256 + ctx.uniquePatterns.size() * 256 + 256);

    // Multi distinguishes a bindingSiteSpeciesType from a state-bearing
    // speciesFeatureType.  Build stable binding-site type ids first so every
    // molecule component can reference the correct package object.
    const auto& binding = ctx.binding;
    std::vector<std::vector<std::string>> bindingSiteIds;
    bindingSiteIds.reserve(model.getMoleculeTypes().size());
    for (const auto& molType : model.getMoleculeTypes()) {
        std::vector<std::string> ids;
        ids.reserve(molType.getComponents().size());
        for (std::size_t index = 0; index < molType.getComponents().size(); ++index) {
            const auto& component = molType.getComponents()[index];
            if (isMultiBindingSite(binding, molType.getName(), component)) {
                ids.push_back(multiBindingSiteId(makeValidSBMLId(molType.getName()),
                                                 makeValidSBMLId(component.name), index));
            } else {
                ids.emplace_back();
            }
        }
        bindingSiteIds.push_back(std::move(ids));
    }

    sbml << "    <multi:listOfSpeciesTypes>\n";

    for (std::size_t molIndex = 0; molIndex < model.getMoleculeTypes().size(); ++molIndex) {
        const auto& molType = model.getMoleculeTypes()[molIndex];
        for (std::size_t componentIndex = 0;
             componentIndex < molType.getComponents().size();
             ++componentIndex) {
            const auto& component = molType.getComponents()[componentIndex];
            const auto& bindingId = bindingSiteIds[molIndex][componentIndex];
            if (bindingId.empty()) continue;
            if (component.allowedStates.empty()) {
                sbml << "      <multi:bindingSiteSpeciesType multi:id=\""
                     << bindingId << "\" multi:name=\""
                     << escapeXml(component.name) << "\"/>\n";
                continue;
            }
            // A binding site that also has states: its states are a species
            // feature type of the binding-site species type itself.
            const std::string featureId = bindingId + "_state";
            sbml << "      <multi:bindingSiteSpeciesType multi:id=\""
                 << bindingId << "\" multi:name=\"" << escapeXml(component.name) << "\">\n"
                 << "        <multi:listOfSpeciesFeatureTypes>\n"
                 << "          <multi:speciesFeatureType multi:id=\"" << featureId
                 << "\" multi:name=\"" << escapeXml(component.name)
                 << "\" multi:occur=\"1\">\n"
                 << "            <multi:listOfPossibleSpeciesFeatureValues>\n";
            for (const auto& state : component.allowedStates) {
                sbml << "              <multi:possibleSpeciesFeatureValue multi:id=\""
                     << featureId << "_" << makeValidSBMLId(state) << "\" multi:name=\""
                     << escapeXml(state) << "\"/>\n";
            }
            sbml << "            </multi:listOfPossibleSpeciesFeatureValues>\n"
                 << "          </multi:speciesFeatureType>\n"
                 << "        </multi:listOfSpeciesFeatureTypes>\n"
                 << "      </multi:bindingSiteSpeciesType>\n";
        }
    }

    for (std::size_t molIndex = 0; molIndex < model.getMoleculeTypes().size(); ++molIndex) {
        const auto& molType = model.getMoleculeTypes()[molIndex];
        std::string stId = "st_" + makeValidSBMLId(molType.getName());
        sbml << "      <multi:speciesType multi:id=\"" << stId
             << "\" multi:name=\"" << escapeXml(molType.getName()) << "\">\n";

        // State-bearing components are represented by speciesFeatureTypes;
        // repeated identical non-binding stateful sites share one feature type
        // with multi:occur="N" to preserve SBML-Multi site symmetry.
        const auto featureGroups = collectMultiStateFeatureGroups(molType, bindingSiteIds[molIndex]);
        if (!featureGroups.empty()) {
            sbml << "        <multi:listOfSpeciesFeatureTypes>\n";

            for (const auto& group : featureGroups) {
                std::string compId = stId + "_" + makeValidSBMLId(group.name) +
                    "_" + std::to_string(group.firstIndex + 1);
                sbml << "          <multi:speciesFeatureType multi:id=\"" << compId
                     << "\" multi:name=\"" << escapeXml(group.name)
                     << "\" multi:occur=\"" << group.componentIndexes.size() << "\">\n";
                sbml << "            <multi:listOfPossibleSpeciesFeatureValues>\n";
                for (const auto& state : group.allowedStates) {
                    std::string stateId = compId + "_" + makeValidSBMLId(state);
                    sbml << "              <multi:possibleSpeciesFeatureValue multi:id=\""
                         << stateId << "\" multi:name=\"" << escapeXml(state) << "\"/>\n";
                }
                sbml << "            </multi:listOfPossibleSpeciesFeatureValues>\n";
                sbml << "          </multi:speciesFeatureType>\n";
            }

            sbml << "        </multi:listOfSpeciesFeatureTypes>\n";
        }

        // Binding sites are component instances of their binding-site types.
        bool hasBindingSites = false;
        for (const auto& bindingId : bindingSiteIds[molIndex]) {
            hasBindingSites = hasBindingSites || !bindingId.empty();
        }
        if (hasBindingSites) {
            sbml << "        <multi:listOfSpeciesTypeInstances>\n";
            for (std::size_t componentIndex = 0;
                 componentIndex < molType.getComponents().size();
                 ++componentIndex) {
                const auto& bindingId = bindingSiteIds[molIndex][componentIndex];
                if (bindingId.empty()) {
                    continue;
                }
                const auto& component = molType.getComponents()[componentIndex];
                sbml << "          <multi:speciesTypeInstance multi:id=\""
                     << stId << "_component_" << (componentIndex + 1)
                     << "\" multi:name=\"" << escapeXml(component.name)
                     << "\" multi:speciesType=\"" << bindingId << "\"/>\n";
            }
            sbml << "        </multi:listOfSpeciesTypeInstances>\n";
        }

        sbml << "      </multi:speciesType>\n";
    }

    // Multi requires the two ends of an InSpeciesTypeBond to resolve to
    // different BindingSiteSpeciesType objects.  When a BNGL homodimer uses
    // the same site type twice, emit a role-specific copy for the second
    // molecular instance.  Its multi:name remains the original molecule name,
    // so import reconstructs the same BNGL molecule type.
    for (const auto& entry : ctx.uniquePatterns) {
        const auto& pattern = entry.pattern;
        const auto& id = entry.id;
        if (pattern.moleculeCount() < 2) continue;
        const auto patternType = multiTypeId(pattern, id);
        const auto cloned = multiRoleClonedMolecules(model, pattern);
        for (std::size_t m = 0; m < cloned.size(); ++m) {
            if (!cloned[m]) continue;
            const auto& molecule = pattern.molecules()[m];
            const auto& molType = ctx.patterns.moleculeType(molecule.moleculeType);
            const auto roleType = multiRoleSpeciesTypeId(molecule.moleculeType, patternType, m);
            const auto molIndex = static_cast<std::size_t>(
                &molType - model.getMoleculeTypes().data());
            std::vector<std::string> roleBindingIds(molType.getComponents().size());
            for (std::size_t c = 0; c < molType.getComponents().size(); ++c) {
                if (bindingSiteIds[molIndex][c].empty()) continue;
                const auto base = multiBindingSiteId(makeValidSBMLId(molecule.moleculeType),
                    makeValidSBMLId(molType.getComponents()[c].name), c);
                roleBindingIds[c] = multiRoleId(base, roleType);
                const auto& component = molType.getComponents()[c];
                if (component.allowedStates.empty()) {
                    sbml << "      <multi:bindingSiteSpeciesType multi:id=\"" << roleBindingIds[c]
                         << "\" multi:name=\"" << escapeXml(component.name) << "\"/>\n";
                } else {
                    const auto feature = roleBindingIds[c] + "_state";
                    sbml << "      <multi:bindingSiteSpeciesType multi:id=\"" << roleBindingIds[c]
                         << "\" multi:name=\"" << escapeXml(component.name) << "\">\n"
                         << "        <multi:listOfSpeciesFeatureTypes>\n"
                         << "          <multi:speciesFeatureType multi:id=\"" << feature
                         << "\" multi:name=\"" << escapeXml(component.name)
                         << "\" multi:occur=\"1\">\n"
                         << "            <multi:listOfPossibleSpeciesFeatureValues>\n";
                    for (const auto& state : component.allowedStates) {
                        sbml << "              <multi:possibleSpeciesFeatureValue multi:id=\""
                             << feature << "_" << makeValidSBMLId(state) << "\" multi:name=\""
                             << escapeXml(state) << "\"/>\n";
                    }
                    sbml << "            </multi:listOfPossibleSpeciesFeatureValues>\n"
                         << "          </multi:speciesFeatureType>\n"
                         << "        </multi:listOfSpeciesFeatureTypes>\n"
                         << "      </multi:bindingSiteSpeciesType>\n";
                }
            }
            sbml << "      <multi:speciesType multi:id=\"" << roleType << "\" multi:name=\""
                 << escapeXml(molecule.moleculeType) << "\">\n";
            const auto roleFeatureGroups = collectMultiStateFeatureGroups(molType, roleBindingIds);
            if (!roleFeatureGroups.empty()) {
                sbml << "        <multi:listOfSpeciesFeatureTypes>\n";
                for (const auto& group : roleFeatureGroups) {
                    if (group.allowedStates.empty()) continue;
                    const auto feature = roleType + "_" + makeValidSBMLId(group.name) + "_" +
                        std::to_string(group.firstIndex + 1);
                    sbml << "          <multi:speciesFeatureType multi:id=\"" << feature
                         << "\" multi:name=\"" << escapeXml(group.name)
                         << "\" multi:occur=\"" << group.componentIndexes.size() << "\">\n"
                         << "            <multi:listOfPossibleSpeciesFeatureValues>\n";
                    for (const auto& state : group.allowedStates) {
                        sbml << "              <multi:possibleSpeciesFeatureValue multi:id=\""
                             << feature << "_" << makeValidSBMLId(state) << "\" multi:name=\""
                             << escapeXml(state) << "\"/>\n";
                    }
                    sbml << "            </multi:listOfPossibleSpeciesFeatureValues>\n"
                         << "          </multi:speciesFeatureType>\n";
                }
                sbml << "        </multi:listOfSpeciesFeatureTypes>\n";
            }
            if (std::any_of(roleBindingIds.begin(), roleBindingIds.end(),
                            [](const auto& value) { return !value.empty(); })) {
                sbml << "        <multi:listOfSpeciesTypeInstances>\n";
                for (std::size_t c = 0; c < molType.getComponents().size(); ++c) {
                    if (roleBindingIds[c].empty()) continue;
                    sbml << "          <multi:speciesTypeInstance multi:id=\"" << roleType
                         << "_component_" << c + 1 << "\" multi:name=\""
                         << escapeXml(molType.getComponents()[c].name)
                         << "\" multi:speciesType=\"" << roleBindingIds[c] << "\"/>\n";
                }
                sbml << "        </multi:listOfSpeciesTypeInstances>\n";
            }
            sbml << "      </multi:speciesType>\n";
        }
    }

    for (const auto& entry : ctx.uniquePatterns) {
        const auto& pattern = entry.pattern;
        const auto& id = entry.id;
        if (!multiPatternNeedsCompositeType(pattern)) continue;
        const auto type = multiTypeId(pattern, id);
        const auto cloned = multiRoleClonedMolecules(model, pattern);
        sbml << "      <multi:speciesType multi:id=\"" << type << "\">\n"
             << "        <multi:listOfSpeciesTypeInstances>\n";
        for (std::size_t m = 0; m < pattern.moleculeCount(); ++m) {
            sbml << "          <multi:speciesTypeInstance multi:id=\"" << type << "_M" << m + 1
                 << "\" multi:speciesType=\""
                 << (cloned[m] ? multiRoleSpeciesTypeId(pattern.molecules()[m].moleculeType, type, m)
                               : "st_" + escapeXml(pattern.molecules()[m].moleculeType))
                 << "\"/>\n";
        }
        sbml << "        </multi:listOfSpeciesTypeInstances>\n"
             << "        <multi:listOfSpeciesTypeComponentIndexes>\n";
        std::map<std::size_t, std::vector<std::string>> bonds;
        std::map<std::size_t, std::vector<std::string>> bondSiteTypes;
        for (std::size_t m = 0; m < pattern.moleculeCount(); ++m) {
            const auto& molecule = pattern.molecules()[m];
            const auto& declaration = ctx.patterns.moleculeType(molecule.moleculeType);
            for (std::size_t c = 0; c < declaration.getComponents().size(); ++c) {
                if (!isMultiBindingSite(binding, molecule.moleculeType,
                                        declaration.getComponents()[c])) {
                    continue;
                }
                sbml << "          <multi:speciesTypeComponentIndex multi:id=\""
                     << multiComponentId(type, m, c, true)
                     << "\" multi:component=\""
                     << (cloned[m] ? multiRoleSpeciesTypeId(molecule.moleculeType, type, m)
                                    : "st_" + escapeXml(molecule.moleculeType))
                     << "_component_" << c + 1 << "\" multi:identifyingParent=\""
                     << type << "_M" << m + 1 << "\"/>\n";
            }
            const auto indexes = multiComponentIndexes(model, molecule);
            for (std::size_t site = 0; site < molecule.sites.size(); ++site) {
                if (molecule.sites[site].bondKind == BondKind::Exact) {
                    bonds[molecule.sites[site].bondGroup.value].push_back(
                        multiComponentId(type, m, indexes[site], true));
                    const auto& component = declaration.getComponents()[indexes[site]];
                    const auto baseSiteType = multiBindingSiteId(
                            makeValidSBMLId(molecule.moleculeType),
                            makeValidSBMLId(component.name), indexes[site]);
                    bondSiteTypes[molecule.sites[site].bondGroup.value].push_back(
                        cloned[m] ? multiRoleId(baseSiteType,
                            multiRoleSpeciesTypeId(molecule.moleculeType, type, m)) : baseSiteType);
                }
            }
        }
        sbml << "        </multi:listOfSpeciesTypeComponentIndexes>\n";
        if (!bonds.empty()) sbml << "        <multi:listOfInSpeciesTypeBonds>\n";
        for (const auto& [group, endpoints] : bonds) {
            if (endpoints.size() != 2) throw std::invalid_argument("SBML-Multi bond requires two endpoints");
            const auto& siteTypes = bondSiteTypes.at(group);
            if (siteTypes.size() != 2 || siteTypes[0] == siteTypes[1]) {
                throw std::invalid_argument(
                    "SBML-Multi cannot encode a bond between the same "
                    "BindingSiteSpeciesType at both endpoints (Multi section 3.13.2)");
            }
            sbml << "          <multi:inSpeciesTypeBond multi:bindingSite1=\"" << endpoints[0]
                 << "\" multi:bindingSite2=\"" << endpoints[1] << "\"/>\n";
        }
        if (!bonds.empty()) sbml << "        </multi:listOfInSpeciesTypeBonds>\n";
        sbml << "      </multi:speciesType>\n";
    }
    sbml << "    </multi:listOfSpeciesTypes>\n";
    return sbml.str();
}

std::string SbmlMultiWriter::writeParameters(
    const ast::Model& model, const compile::CompiledModel& compiled,
    const ExportContext& ctx,
    const std::vector<std::pair<std::string, std::string>>& algebraicRules) {
    const auto algebraicResidualFns =
        SbmlWriter::collectAlgebraicResidualFunctionNames(model, algebraicRules);
    bool hasZeroArgFunctions = false;
    for (const auto& func : model.getFunctions()) {
        if (func.getArgs().empty() &&
            algebraicResidualFns.count(func.getName()) == 0 &&
            !expressionContainsImplicitSaturatingMacroMulti(func.getExpression(), model)) {
            hasZeroArgFunctions = true;
            break;
        }
    }
    if (model.getParameters().all().empty() && model.getObservables().empty() &&
        !hasZeroArgFunctions) {
        return {};
    }
    const auto& symbols = ctx.symbols;
    SbmlMultiTextWriter sbml((model.getParameters().all().size() + model.getObservables().size()) * 128 + 128);
    sbml << "    <listOfParameters>\n";

    for (const auto& param : model.getParameters().all()) {
        const auto idIt = symbols.parameters.find(param.getName());
        const auto id = idIt == symbols.parameters.end()
            ? makeValidSBMLId(param.getName()) : idIt->second;
        const bool isTimeDependent = model.getParameters().isTimeDependent(param.getName());
        sbml << "      <parameter id=\"" << id
             << "\" name=\"" << escapeXml(param.getName())
             << "\" value=\"" << param.getValue()
             << "\" constant=\"" << (isTimeDependent ? "false" : "true") << "\""
             << sbml_units::attribute(compiled, param.getUnitName()) << "/>\n";
    }
    // Observables are Core parameters that assignment rules keep equal to
    // the sum of their pattern species (BNG2 writeSBMLParameters).
    for (const auto& observable : model.getObservables()) {
        const auto idIt = symbols.observables.find(observable.getName());
        const auto id = idIt == symbols.observables.end()
            ? makeValidSBMLId(observable.getName()) : idIt->second;
        sbml << "      <parameter id=\"" << id
             << "\" name=\"" << escapeXml(observable.getName())
             << "\" value=\"0\" constant=\"false\"/>\n";
    }
    // Zero-argument BNGL functions are Core non-constant parameters backed by
    // assignmentRules (matching SbmlWriter).
    for (const auto& func : model.getFunctions()) {
        if (!func.getArgs().empty() ||
            algebraicResidualFns.count(func.getName()) != 0 ||
            expressionContainsImplicitSaturatingMacroMulti(func.getExpression(), model)) {
            continue;
        }
        const auto idIt = symbols.functions.find(func.getName());
        const auto id = idIt == symbols.functions.end()
            ? makeValidSBMLId(func.getName()) : idIt->second;
        sbml << "      <parameter id=\"" << id
             << "\" name=\"" << escapeXml(func.getName())
             << "\" value=\"0\" constant=\"false\"/>\n";
    }

    sbml << "    </listOfParameters>\n";
    return sbml.str();
}

std::string SbmlMultiWriter::writeSeedSpecies(
    const ast::Model& model, const compile::CompiledModel& compiled,
    const ExportContext& ctx) {
    if (model.getSeedSpecies().empty() && model.getReactionRules().empty()) return {};
    SbmlMultiTextWriter sbml(ctx.uniquePatterns.size() * 256 + 128);
    sbml << "    <listOfSpecies>\n";
    const auto& symbols = ctx.symbols;
    const auto compartmentId = [&](const std::string& name) -> std::string {
        if (name.empty()) return "default";
        if (const auto it = symbols.compartments.find(name);
            it != symbols.compartments.end()) {
            return it->second;
        }
        return makeValidSBMLId(name);
    };
    const auto& binding = ctx.binding;
    for (const auto& entry : ctx.uniquePatterns) {
        const auto& text = entry.text;
        const auto& id = entry.id;
        const auto& pattern = entry.pattern;
        if (pattern.moleculeCount() == 0) continue;
        const auto type = multiTypeId(pattern, id);
        const bool isCompositeType = multiPatternNeedsCompositeType(pattern);
        const auto cloned = pattern.moleculeCount() > 1
            ? multiRoleClonedMolecules(model, pattern)
            : std::vector<bool>(pattern.moleculeCount(), false);
        double amount = 0;
        bool constant = false;
        std::string compartment = multiPatternCompartment(model, pattern);
        if (const auto seedIt = ctx.patterns.seedIndicesByIdentity.find(entry.identity);
            seedIt != ctx.patterns.seedIndicesByIdentity.end()) {
            for (const std::size_t index : seedIt->second) {
                const auto& seed = model.getSeedSpecies()[index];
                double seedAmount = seed.getAmount().evaluate([&](const std::string& name) {
                    return model.getParameters().evaluate(name);
                }, 0.0);
                if (sbml_units::enabled(compiled)) {
                    seedAmount = engine::NetworkGenerator::normalizeSeedAmount(compiled, compiled.seeds()[index]);
                }
                amount += seedAmount;
                if (!seed.getCompartment().empty()) compartment = seed.getCompartment();
                constant = constant || seed.isConstant();
            }
        }
        sbml << "      <species id=\"" << id << "\" name=\"" << escapeXml(text)
             << "\" compartment=\"" << compartmentId(compartment)
             << "\" initialAmount=\"" << amount << "\" hasOnlySubstanceUnits=\"true\""
             << " constant=\"" << (constant ? "true" : "false")
             << "\" boundaryCondition=\"" << (constant ? "true" : "false")
             << "\" multi:speciesType=\"" << type << "\""
             << (sbml_units::enabled(compiled) ? sbml_units::speciesAttribute(compiled, "item") : std::string{})
             << ">\n";
        std::vector<std::string> features;
        SbmlMultiTextWriter outward(128);
        for (std::size_t m = 0; m < pattern.moleculeCount(); ++m) {
            const auto& molecule = pattern.molecules()[m];
            const auto& declaration = ctx.patterns.moleculeType(molecule.moleculeType);
            const auto indexes = multiComponentIndexes(model, molecule);
            std::vector<std::string> molBindingFlags(declaration.getComponents().size());
            for (std::size_t c = 0; c < declaration.getComponents().size(); ++c) {
                const auto& component = declaration.getComponents()[c];
                const compile::PatternSiteDescriptor* site = nullptr;
                for (std::size_t p = 0; p < indexes.size(); ++p) {
                    if (indexes[p] == c) site = &molecule.sites[p];
                }
                const bool bindingSite = isMultiBindingSite(binding, molecule.moleculeType, component);
                if (bindingSite) molBindingFlags[c] = "1";
                if (!component.allowedStates.empty() && bindingSite) {
                    // The state is a feature of the binding-site instance; the
                    // bond status is an outward binding site, as for any site.
                    if (site != nullptr && !site->stateConstraint.empty() &&
                        site->stateConstraint != "?" && site->stateConstraint != "*") {
                        if (std::find(component.allowedStates.begin(), component.allowedStates.end(),
                                      site->stateConstraint) == component.allowedStates.end()) {
                            throw std::invalid_argument("SBML-Multi requires a single declared state in a species feature");
                        }
                        const auto baseFeature = multiBindingSiteId(
                            makeValidSBMLId(molecule.moleculeType),
                            makeValidSBMLId(component.name), c);
                        const auto feature = (cloned[m]
                            ? multiRoleId(baseFeature, multiRoleSpeciesTypeId(
                                  molecule.moleculeType, type, m))
                            : baseFeature) + "_state";
                        features.push_back("          <multi:speciesFeature multi:speciesFeatureType=\"" + feature +
                            "\" multi:occur=\"1\" multi:component=\"" +
                            multiComponentId(type, m, c, isCompositeType) +
                            "\"><multi:listOfSpeciesFeatureValues>"
                            "<multi:speciesFeatureValue multi:value=\"" + feature + "_" +
                            makeValidSBMLId(site->stateConstraint) +
                            "\"/></multi:listOfSpeciesFeatureValues></multi:speciesFeature>\n");
                    }
                }
                if (!component.allowedStates.empty() && !bindingSite) {
                    // A state component that never binds in this model is only
                    // a feature; an explicitly unbound site says nothing more.
                    if (site != nullptr && site->bondKind != BondKind::Unspecified &&
                        site->bondKind != BondKind::Unbound) {
                        throw std::invalid_argument("SBML-Multi state component binds but is not a binding site");
                    }
                    continue;
                }
                if (site != nullptr && site->bondKind == BondKind::Exact) continue;
                const auto status = site == nullptr || site->bondKind == BondKind::Any
                    ? "either" : site->bondKind == BondKind::Bound ? "bound" : "unbound";
                outward << "          <multi:outwardBindingSite multi:component=\""
                     << multiComponentId(type, m, c, isCompositeType)
                     << "\" multi:bindingStatus=\"" << status << "\"/>\n";
            }
            const auto featureGroups = collectMultiStateFeatureGroups(declaration, molBindingFlags);
            for (const auto& group : featureGroups) {
                if (group.allowedStates.empty()) continue;
                std::map<std::string, std::size_t> stateCounts;
                for (const std::size_t c : group.componentIndexes) {
                    const compile::PatternSiteDescriptor* site = nullptr;
                    for (std::size_t p = 0; p < indexes.size(); ++p) {
                        if (indexes[p] == c) site = &molecule.sites[p];
                    }
                    if (site == nullptr || site->stateConstraint.empty() ||
                        site->stateConstraint == "?" || site->stateConstraint == "*") {
                        continue;
                    }
                    if (std::find(group.allowedStates.begin(), group.allowedStates.end(),
                                  site->stateConstraint) == group.allowedStates.end()) {
                        throw std::invalid_argument("SBML-Multi requires a single declared state in a species feature");
                    }
                    ++stateCounts[site->stateConstraint];
                }
                if (stateCounts.empty()) continue;
                const auto baseFeature = "st_" + makeValidSBMLId(molecule.moleculeType) + "_" +
                    makeValidSBMLId(group.name) + "_" + std::to_string(group.firstIndex + 1);
                const auto feature = cloned[m]
                    ? multiRoleSpeciesTypeId(molecule.moleculeType, type, m) + "_" +
                          makeValidSBMLId(group.name) + "_" + std::to_string(group.firstIndex + 1)
                    : baseFeature;
                const auto parent = isCompositeType
                    ? " multi:component=\"" + type + "_M" + std::to_string(m + 1) + "\"" : "";
                for (const auto& state : group.allowedStates) {
                    const auto found = stateCounts.find(state);
                    if (found == stateCounts.end() || found->second == 0) continue;
                    features.push_back("          <multi:speciesFeature multi:speciesFeatureType=\"" + feature +
                        "\" multi:occur=\"" + std::to_string(found->second) + "\"" + parent +
                        "><multi:listOfSpeciesFeatureValues>"
                        "<multi:speciesFeatureValue multi:value=\"" + feature + "_" + makeValidSBMLId(state) +
                        "\"/></multi:listOfSpeciesFeatureValues></multi:speciesFeature>\n");
                }
            }
        }
        if (!outward.empty()) {
            sbml << "        <multi:listOfOutwardBindingSites>\n" << outward.view()
                 << "        </multi:listOfOutwardBindingSites>\n";
        }
        if (!features.empty()) {
            sbml << "        <multi:listOfSpeciesFeatures>\n";
            for (const auto& feature : features) sbml << feature;
            sbml << "        </multi:listOfSpeciesFeatures>\n";
        }
        sbml << "      </species>\n";
    }
    sbml << "    </listOfSpecies>\n";
    return sbml.str();
}

std::string SbmlMultiWriter::writeObservableRules(
    const ast::Model& model,
    const ExportContext& ctx,
    const std::vector<std::pair<std::string, std::string>>& algebraicRules) {
    const auto algebraicResidualFns =
        SbmlWriter::collectAlgebraicResidualFunctionNames(model, algebraicRules);
    bool hasZeroArgFunctions = false;
    for (const auto& func : model.getFunctions()) {
        if (func.getArgs().empty() &&
            algebraicResidualFns.count(func.getName()) == 0 &&
            !expressionContainsImplicitSaturatingMacroMulti(func.getExpression(), model)) {
            hasZeroArgFunctions = true;
            break;
        }
    }
    const bool hasDynamicCompartment = std::any_of(
        model.getCompartments().begin(), model.getCompartments().end(),
        [&](const auto& comp) {
            return NetWriter::isDynamicCompartment(comp, model) &&
                   comp.getVolumeExpression().has_value();
        });
    const bool hasTimeDependentParam = std::any_of(
        model.getParameters().all().begin(), model.getParameters().all().end(),
        [&](const auto& param) {
            return model.getParameters().isTimeDependent(param.getName());
        });
    if (model.getObservables().empty() && !hasZeroArgFunctions &&
        !hasDynamicCompartment && !hasTimeDependentParam &&
        algebraicRules.empty()) {
        return {};
    }
    const auto& symbols = ctx.symbols;
    const auto compartmentId = [&](const std::string& name) -> std::string {
        if (const auto it = symbols.compartments.find(name);
            it != symbols.compartments.end()) {
            return it->second;
        }
        return makeValidSBMLId(name);
    };
    const auto& extraGlobals = ctx.extraGlobals;
    SbmlMultiTextWriter sbml(model.getObservables().size() * 256 + 256);
    sbml << "    <listOfRules>\n";
    for (const auto& comp : model.getCompartments()) {
        if (!NetWriter::isDynamicCompartment(comp, model) ||
            !comp.getVolumeExpression().has_value()) {
            continue;
        }
        const auto expr = rewriteMultiExprCalls(*comp.getVolumeExpression(), extraGlobals, false);
        sbml << "      <assignmentRule variable=\"" << compartmentId(comp.getName()) << "\">\n"
             << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n"
             << SbmlWriter::exprToMathML(expr, "          ", symbols)
             << "        </math>\n"
             << "      </assignmentRule>\n";
    }
    for (const auto& param : model.getParameters().all()) {
        if (!model.getParameters().isTimeDependent(param.getName())) {
            continue;
        }
        const auto idIt = symbols.parameters.find(param.getName());
        const auto id = idIt == symbols.parameters.end()
            ? makeValidSBMLId(param.getName()) : idIt->second;
        const auto expr = rewriteMultiExprCalls(param.getExpression(), extraGlobals, false);
        sbml << "      <assignmentRule variable=\"" << id << "\">\n"
             << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n"
             << SbmlWriter::exprToMathML(expr, "          ", symbols)
             << "        </math>\n"
             << "      </assignmentRule>\n";
    }
    const auto& species = ctx.observableSpecies;
    for (std::size_t index = 0; index < model.getObservables().size(); ++index) {
        const auto& observable = model.getObservables()[index];
        const auto& terms = species.terms[index];
        const auto idIt = symbols.observables.find(observable.getName());
        const auto id = idIt == symbols.observables.end()
            ? makeValidSBMLId(observable.getName()) : idIt->second;
        sbml << "      <assignmentRule variable=\"" << id
             << "\">\n        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
        auto emitTerm = [&](const MultiObservableTerm& term, const std::string& indent) {
            if (term.weight <= 1) {
                sbml << indent << "<ci> " << term.speciesId << " </ci>\n";
            } else {
                sbml << indent << "<apply>\n"
                     << indent << "  <times/>\n"
                     << indent << "  <cn> " << term.weight << " </cn>\n"
                     << indent << "  <ci> " << term.speciesId << " </ci>\n"
                     << indent << "</apply>\n";
            }
        };
        if (terms.empty()) {
            sbml << "          <cn> 0 </cn>\n";
        } else if (terms.size() == 1) {
            emitTerm(terms.front(), "          ");
        } else {
            sbml << "          <apply>\n            <plus/>\n";
            for (const auto& term : terms) emitTerm(term, "            ");
            sbml << "          </apply>\n";
        }
        sbml << "        </math>\n      </assignmentRule>\n";
    }
    for (const auto& func : model.getFunctions()) {
        if (!func.getArgs().empty() ||
            algebraicResidualFns.count(func.getName()) != 0 ||
            expressionContainsImplicitSaturatingMacroMulti(func.getExpression(), model)) {
            continue;
        }
        const auto idIt = symbols.functions.find(func.getName());
        const auto id = idIt == symbols.functions.end()
            ? makeValidSBMLId(func.getName()) : idIt->second;
        const auto expr = rewriteMultiExprCalls(func.getExpression(), extraGlobals, false);
        sbml << "      <assignmentRule variable=\"" << id << "\">\n"
             << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n"
             << SbmlWriter::exprToMathML(expr, "          ", symbols)
             << "        </math>\n"
             << "      </assignmentRule>\n";
    }
    if (!algebraicRules.empty()) {
        auto algSymbols = symbols;
        for (std::size_t index = 0; index < model.getObservables().size(); ++index) {
            const auto& terms = species.terms[index];
            if (terms.size() == 1 && terms.front().weight == 1) {
                algSymbols.observableSpecies[model.getObservables()[index].getName()] =
                    terms.front().speciesId;
            }
        }
        for (const auto& expanded :
             SbmlWriter::expandAlgebraicResiduals(model, algebraicRules)) {
            const auto expr = rewriteMultiExprCalls(expanded, extraGlobals, false);
            sbml << "      <algebraicRule>\n"
                 << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n"
                 << SbmlWriter::exprToMathML(expr, "          ", algSymbols, /*preferSpecies=*/true)
                 << "        </math>\n"
                 << "      </algebraicRule>\n";
        }
    }
    sbml << "    </listOfRules>\n";
    return sbml.str();
}

std::string SbmlMultiWriter::writeReactionRules(
    const ast::Model& model, const ExportContext& ctx) {
    if (model.getReactionRules().empty()) return {};
    SbmlMultiTextWriter sbml(model.getReactionRules().size() * 512 + 256);
    const auto& symbols = ctx.symbols;
    const auto& extraGlobals = ctx.extraGlobals;
    std::unordered_map<std::string, std::size_t> paramIndex;
    for (std::size_t i = 0; i < model.getParameters().all().size(); ++i) {
        paramIndex.emplace(model.getParameters().all()[i].getName(), i);
    }
    std::unordered_map<std::string, std::size_t> obsIndex;
    for (std::size_t i = 0; i < model.getObservables().size(); ++i) {
        obsIndex.emplace(model.getObservables()[i].getName(), i);
    }
    sbml << "    <listOfReactions>\n";
    for (std::size_t index = 0; index < model.getReactionRules().size(); ++index) {
        const auto& rule = model.getReactionRules()[index];
        if (compile::isTotalRateRule(rule) && !rule.isAbsoluteFlux()) {
            throw std::invalid_argument(
                "SBML-Multi cannot lower BNGL TotalRate match normalization "
                "without a complete absolute-flux rate law");
        }
        const std::string patternPrefix = "RR" + std::to_string(index + 1);
        const auto direction = [&](bool reverse) {
            const auto& reactants = reverse ? rule.getProducts() : rule.getReactants();
            const auto& products = reverse ? rule.getReactants() : rule.getProducts();
            const auto& reactantPatterns = reverse
                ? rule.getProductPatterns() : rule.getReactantPatterns();
            const auto rateIndex = reverse ? 1u : 0u;
            if (rule.getRates().size() <= rateIndex) {
                throw std::invalid_argument("SBML-Multi rule direction has no rate law");
            }
            const bool absolute = rule.isAbsoluteFlux() && compile::isTotalRateRule(rule);
            const double permutationFactor = absolute ? 1.0
                : bng::ast::identicalReactantPatternPermutationFactor(reactantPatterns);
            const auto id = patternPrefix + (reverse ? "r" : "");
            auto name = rule.getRuleName().empty() ? rule.getLabel() : rule.getRuleName();
            if (name.empty()) name = patternPrefix;
            if (reverse) name = "_reverse__" + name;
            sbml << "      <reaction id=\"" << id << "\" name=\""
                 << escapeXml(name) << "\" reversible=\"false\" fast=\"false\">\n";
            std::vector<std::string> reactantIds;
            const auto writeSide = [&](const std::vector<std::string>& patterns,
                                       bool product) {
                if (patterns.empty()) return;
                sbml << (product ? "        <listOfProducts>\n" : "        <listOfReactants>\n");
                for (std::size_t position = 0; position < patterns.size(); ++position) {
                    // Both directions reference the same pattern-species objects.
                    const auto patternId = patternPrefix + ((product != reverse) ? "_P" : "_R") +
                                           std::to_string(position + 1);
                    const auto species = ctx.patterns.speciesId(patterns[position], patternId);
                    const auto reference = "ref_" + id + (product ? "_P" : "_R") +
                                           std::to_string(position + 1);
                    if (!product) reactantIds.push_back(species);
                    sbml << "          <speciesReference id=\"" << reference
                         << "\" species=\"" << species << "\" stoichiometry=\"1\" constant=\"false\"";
                    std::vector<std::string> maps;
                    if (product) {
                        for (const auto& mapping : rule.getMoleculeMappings()) {
                            const auto& target = reverse ? mapping.second : mapping.first;
                            const auto& source = reverse ? mapping.first : mapping.second;
                            if (target.patternIndex != position) continue;
                            const auto sourcePatternId = patternPrefix + (reverse ? "_P" : "_R") +
                                std::to_string(source.patternIndex + 1);
                            const auto sourceSpecies = ctx.patterns.speciesId(
                                reactants.at(source.patternIndex), sourcePatternId);
                            const auto& sourcePattern = ctx.patterns.parsePattern(reactants.at(source.patternIndex));
                            const auto& targetPattern = ctx.patterns.parsePattern(products.at(target.patternIndex));
                            const auto component = [&](const MultiPattern& pattern,
                                                       const std::string& patternId, std::size_t molecule) {
                                const auto type = multiTypeId(pattern, patternId);
                                return !multiPatternNeedsCompositeType(pattern) ? type
                                    : type + "_M" + std::to_string(molecule + 1);
                            };
                            maps.push_back("              <multi:speciesTypeComponentMapInProduct multi:reactant=\"ref_" +
                                id + "_R" + std::to_string(source.patternIndex + 1) +
                                "\" multi:reactantComponent=\"" +
                                component(sourcePattern, sourceSpecies, source.moleculeIndex) +
                                "\" multi:productComponent=\"" +
                                component(targetPattern, species, target.moleculeIndex) + "\"/>\n");
                        }
                    }
                    if (maps.empty()) {
                        sbml << "/>\n";
                    } else {
                        sbml << ">\n            <multi:listOfSpeciesTypeComponentMapsInProduct>\n";
                        for (const auto& map : maps) sbml << map;
                        sbml << "            </multi:listOfSpeciesTypeComponentMapsInProduct>\n"
                             << "          </speciesReference>\n";
                    }
                }
                sbml << (product ? "        </listOfProducts>\n" : "        </listOfReactants>\n");
            };
            writeSide(reactants, false);
            writeSide(products, true);
            sbml << "        <kineticLaw>\n"
                 << "          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            // The semantic flag belongs to this exact rule, including
            // unnamed rules.  A name-based lookup loses absolute-flux
            // semantics when no rule name was authored.
            const auto volume = absolute
                ? MultiMassActionVolume{}
                : multiMassActionVolume(model, reactants, products);
            const std::string volumeId = [&]() -> std::string {
                if (volume.compartment.empty()) return {};
                if (const auto it = symbols.compartments.find(volume.compartment);
                    it != symbols.compartments.end()) {
                    return it->second;
                }
                return makeValidSBMLId(volume.compartment);
            }();
            const bool multiplyVolume = !volumeId.empty() && volume.exponent > 0;
            const bool divideVolume = !volumeId.empty() && volume.exponent < 0;
            const double npq = resolveMultiNumberPerQuantityUnit(model);
            const auto emitVolumeDivisor = [&](int divExp) {
                if (npq != 1.0) {
                    if (divExp == 1) {
                        sbml << "              <apply><times/><cn> "
                             << npq << " </cn><ci>" << volumeId << "</ci></apply>\n";
                    } else {
                        sbml << "              <apply><power/><apply><times/><cn> "
                             << npq << " </cn><ci>" << volumeId
                             << "</ci></apply><cn>" << divExp << "</cn></apply>\n";
                    }
                } else if (divExp == 1) {
                    sbml << "              <ci>" << volumeId << "</ci>\n";
                } else {
                    sbml << "              <apply><power/><ci>" << volumeId
                         << "</ci><cn>" << divExp << "</cn></apply>\n";
                }
            };
            const auto& rawRuleRate = rule.getRates()[rateIndex];
            if (!absolute && expressionContainsAnySaturatingMacroMulti(rawRuleRate, model)) {
                std::vector<std::size_t> dummyReactants(reactantIds.size());
                std::iota(dummyReactants.begin(), dummyReactants.end(), 0);
                ast::Rxn dummyRxn("", dummyReactants, {}, "");
                bool consumedReactants = false;
                const auto expanded = ast::partialEvaluate(
                    detail::expandTopLevelRateExpression(
                        rawRuleRate, dummyRxn, model.getFunctions(),
                        paramIndex, obsIndex, consumedReactants),
                    model.getFunctions());
                const auto rateExpr = rewriteMultiExprCalls(
                    substituteMultiSpeciesRefs(expanded, reactantIds),
                    extraGlobals, false);
                const bool multiplyReactants = !consumedReactants && !reactantIds.empty();
                const bool hasPerm = permutationFactor != 1.0;
                const bool needTimes = multiplyReactants || hasPerm || multiplyVolume;
                if (divideVolume) sbml << "            <apply><divide/>\n";
                if (needTimes) {
                    sbml << "            <apply><times/>\n";
                }
                if (hasPerm) {
                    sbml << "              <cn> "
                         << permutationFactor << " </cn>\n";
                }
                if (multiplyVolume) {
                    sbml << "              <ci>" << volumeId << "</ci>\n";
                }
                sbml << SbmlWriter::exprToMathML(rateExpr, "              ", symbols);
                if (multiplyReactants) {
                    for (const auto& species : reactantIds) {
                        sbml << "              <ci>" << species << "</ci>\n";
                    }
                }
                if (needTimes) {
                    sbml << "            </apply>\n";
                }
                if (divideVolume) {
                    emitVolumeDivisor(-volume.exponent);
                    sbml << "            </apply>\n";
                }
            } else {
                const auto rateExpr = rewriteMultiExprCalls(rawRuleRate, extraGlobals, false);
                const bool needTimes = !absolute &&
                    (!reactantIds.empty() || permutationFactor != 1.0 || multiplyVolume);
                if (divideVolume) sbml << "            <apply><divide/>\n";
                if (needTimes) {
                    sbml << "            <apply><times/>\n";
                }
                if (permutationFactor != 1.0) {
                    sbml << "              <cn> "
                         << permutationFactor << " </cn>\n";
                }
                if (multiplyVolume) {
                    sbml << "              <ci>" << volumeId << "</ci>\n";
                }
                sbml << SbmlWriter::exprToMathML(rateExpr, "              ", symbols);
                if (!absolute) {
                    for (const auto& species : reactantIds) {
                        sbml << "              <ci>" << species << "</ci>\n";
                    }
                }
                if (needTimes) {
                    sbml << "            </apply>\n";
                }
                if (divideVolume) {
                    emitVolumeDivisor(-volume.exponent);
                    sbml << "            </apply>\n";
                }
            }
            sbml << "          </math>\n        </kineticLaw>\n      </reaction>\n";
        };
        direction(false);
        if (rule.isBidirectional()) direction(true);
    }
    sbml << "    </listOfReactions>\n";
    return sbml.str();
}

} // namespace bng::io
