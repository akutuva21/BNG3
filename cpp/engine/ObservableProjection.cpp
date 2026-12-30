#include "engine/ObservableProjection.hpp"

#include "compile/CompiledModel.hpp"
#include "compile/PatternLowering.hpp"
#include "core/BNGcore.hpp"
#include "core/PatternMatching.hpp"
#include "engine/CompiledComplexRule.hpp"
#include "engine/CompiledSpeciesIndex.hpp"
#include "engine/NetworkGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace bng::engine {
namespace {

bool isBondNode(const BNGcore::Node& node) {
    return node.get_type().get_type_name() == BNGcore::BOND_NODE_TYPE.get_type_name();
}

bool isComponentNode(const BNGcore::Node& node) {
    if (isBondNode(node)) return false;
    for (auto edge = node.edges_in_begin(); edge != node.edges_in_end(); ++edge) {
        if (!isBondNode(**edge)) return true;
    }
    return false;
}

bool containsPopulationMolecule(
    const BNGcore::PatternGraph& graph,
    const std::unordered_set<std::string>& populationTypeNames) {
    if (populationTypeNames.empty()) return false;
    for (auto node = graph.begin(); node != graph.end(); ++node) {
        if (isBondNode(**node) || isComponentNode(**node)) continue;
        if (populationTypeNames.count((*node)->get_type().get_type_name()) > 0) {
            return true;
        }
    }
    return false;
}

} // namespace

struct ObservableProjection::Impl {
    struct Term {
        BNGcore::PatternGraph pattern;
        // A BNGL graph prefix qualifies the species compartment independently
        // of any molecule-local compartments in `pattern`.
        std::optional<compile::CompartmentId> compartmentPrefix;
        std::string relation;
        int quantity = 0;
        // Number of automorphisms of `pattern`, i.e. the count of embeddings
        // of the pattern into itself. Computed once at construction because it
        // depends only on the pattern. Used by the Molecules CountUnique mode;
        // 1 for an asymmetric pattern, which makes that mode a no-op.
        std::size_t automorphisms = 1;
        // True when `pattern` references at least one population molecule type.
        // Particle-only Species terms must not evaluate against or terminate
        // CountUnique on population proxy species.
        bool targetsPopulation = false;
        std::optional<CompiledComplexRule::CompiledPat> compiledPat;
    };

    struct Observable {
        std::string name;
        std::string type;
        compile::ObservableKind kind = compile::ObservableKind::Unknown;
        std::vector<Term> terms;
        std::optional<std::vector<std::pair<std::size_t, double>>> indexedSpeciesWeights;
    };

    // BNG2's two counting modes. Oracle: legacy/perl/Perl2/Observable.pm:236
    // (Molecules) and :260 (Species). They are NOT the same operation, despite
    // sharing the CountUnique/CountAll spelling:
    //
    //   Molecules + CountAll     total += match_count
    //   Molecules + CountUnique  total += match_count / automorphisms
    //   Species   + CountAll     total += 1 for every matching term
    //   Species   + CountUnique  an unqualified term adds one and stops only
    //                            when it matches; a qualified term applies
    //                            `last if ($mode)` even when its predicate is
    //                            false
    //
    // Note the asymmetry: symmetry correction is commented out on the Species
    // branch in BNG2, where the flag instead short-circuits the term loop.
    enum class CountMode { CountAll, CountUnique };

    CountMode moleculesMode = CountMode::CountAll;
    CountMode speciesMode = CountMode::CountAll;

    compile::BNGcoreLoweringContext loweringContext;
    CompiledModelSchema schema;
    std::map<std::string, compile::CompartmentId, std::less<>> compartmentIds;
    std::unordered_set<std::string> populationTypeNames;
    std::vector<Observable> observables;

    explicit Impl(const compile::CompiledModel& model)
        : loweringContext(model),
          schema(model, loweringContext) {
        for (const auto& compartment : model.compartments()) {
            if (compartment.id.valid() && model.compartment(compartment.id) != nullptr)
                compartmentIds.emplace(compartment.name, compartment.id);
        }
        for (const auto& mt : model.moleculeTypes()) {
            if (mt.population) {
                populationTypeNames.insert(mt.name);
            }
        }

        // Counting modes. BNG2 restricts the value to CountUnique|CountAll and
        // defaults to CountAll when the option is absent; bng::ast::options
        // validates the spelling at setOption time, so an unexpected value here
        // means the option bypassed that seam.
        const auto& options = model.metadata().options;
        const auto readMode = [&options](const std::string& key) {
            const auto found = options.find(key);
            if (found == options.end()) return CountMode::CountAll;
            if (found->second == "CountUnique") return CountMode::CountUnique;
            if (found->second == "CountAll") return CountMode::CountAll;
            throw std::runtime_error("unsupported " + key + " value '" + found->second +
                                     "' (expected 'CountUnique' or 'CountAll')");
        };
        moleculesMode = readMode("MoleculesObservables");
        speciesMode = readMode("SpeciesObservables");

        observables.reserve(model.observables().size());
        for (const auto& source : model.observables()) {
            Observable observable;
            observable.name = source.name;
            observable.type = source.type;
            observable.kind = source.kind;
            observable.indexedSpeciesWeights = source.indexedSpeciesWeights;
            if (observable.indexedSpeciesWeights.has_value()) {
                observables.push_back(std::move(observable));
                continue;
            }

            if (source.kind != compile::ObservableKind::Molecules &&
                source.kind != compile::ObservableKind::Species) {
                throw std::runtime_error("unsupported observable type '" + source.type +
                                         "' for observable '" + source.name + "'");
            }

            observable.terms.reserve(source.terms.size());
            for (const auto& term : source.terms) {
                // BNG2 treats a relation on a Molecules term as an inert
                // qualifier. Relations are applied only by the Species branch
                // in weight(), so keep lowering the pattern without rejecting it.
                auto lowered = compile::lowerPatternToBNGcore(term.pattern, loweringContext);
                std::optional<compile::CompartmentId> compartmentPrefix;
                if (term.pattern.compartmentIsPrefix()) {
                    compartmentPrefix = term.pattern.compartmentId();
                    if (!compartmentPrefix.has_value() || !compartmentPrefix->valid() ||
                        model.compartment(*compartmentPrefix) == nullptr) {
                        throw std::runtime_error(
                            "observable '" + source.name +
                            "': graph compartment prefix has no resolved compartment ID");
                    }
                }
                // Automorphism count = embeddings of the pattern into itself.
                // Only the Molecules CountUnique mode consumes it, so skip the
                // self-match entirely otherwise; it is pure cost for every other
                // configuration.
                std::size_t automorphisms = 1;
                if (source.kind == compile::ObservableKind::Molecules &&
                    moleculesMode == CountMode::CountUnique) {
                    automorphisms = core::countExactPatternAutomorphisms(lowered);
                    if (automorphisms == 0) {
                        // A pattern always embeds into itself at least once, so
                        // zero means the matcher disagrees with itself. Fail
                        // rather than divide by zero or silently fall back to
                        // CountAll.
                        throw std::runtime_error(
                            "observable '" + source.name +
                            "': pattern has no self-embedding, so its automorphism "
                            "count cannot be established for CountUnique");
                    }
                }
                const bool targetsPopulation =
                    containsPopulationMolecule(lowered, populationTypeNames);
                std::optional<CompiledComplexRule::CompiledPat> compiledPat;
                {
                    CompiledComplexRule::CompiledPat cp;
                    if (CompiledComplexRule::compilePatternPublic(term.pattern, model, schema, cp)) {
                        compiledPat = std::move(cp);
                    }
                }
                observable.terms.push_back(Term{std::move(lowered), compartmentPrefix,
                                                term.relation, term.quantity, automorphisms,
                                                targetsPopulation, std::move(compiledPat)});
            }
            observables.push_back(std::move(observable));
        }
    }

    bool compartmentPrefixMatches(const Term& term, std::string_view speciesCompartment) const {
        if (!term.compartmentPrefix.has_value()) {
            return true;
        }
        const auto candidate = compartmentIds.find(speciesCompartment);
        return candidate != compartmentIds.end() && candidate->second == *term.compartmentPrefix;
    }

    // Returns true when Species CountUnique short-circuits remaining terms.
    bool accumulateTerm(const Observable& observable, const Term& term,
                        std::size_t count, int& total) const {
        if (observable.kind == compile::ObservableKind::Species) {
            const bool matches = compile::observablePatternCountMatches(
                count, term.relation, term.quantity);
            if (matches) ++total;
            // BNG2's Species CountUnique branch places `last if ($mode)`
            // inside the qualified relation branch, even when false; the
            // unqualified branch stops only after a positive structural match.
            // See legacy/perl/Perl2/Observable.pm:260.
            return speciesMode == CountMode::CountUnique &&
                   (!term.relation.empty() || matches);
        }
        if (observable.kind == compile::ObservableKind::Molecules) {
            if (moleculesMode == CountMode::CountUnique) {
                // Symmetry correction: divide out the pattern's automorphisms.
                //
                // The division is always exact. Aut(pattern) acts freely on
                // the set of embeddings by precomposition, so the embeddings
                // partition into orbits of size exactly |Aut(pattern)|. A
                // non-zero remainder would mean the matcher and the
                // automorphism count disagree, which is a defect rather than
                // a modelling situation, so it fails loudly instead of
                // truncating a fractional observable value.
                if (count % term.automorphisms != 0) {
                    throw std::runtime_error(
                        "observable '" + observable.name + "': match count " +
                        std::to_string(count) + " is not divisible by the pattern's "
                        "automorphism count " + std::to_string(term.automorphisms) +
                        "; CountUnique cannot produce an exact value");
                }
                total += static_cast<int>(count / term.automorphisms);
            } else {
                total += static_cast<int>(count);
            }
            return false;
        }
        throw std::runtime_error("unknown compiled observable kind: " + observable.name);
    }
};

ObservableProjection::ObservableProjection(const compile::CompiledModel& model)
    : impl_(std::make_unique<Impl>(model)) {}

ObservableProjection::~ObservableProjection() = default;
ObservableProjection::ObservableProjection(ObservableProjection&&) noexcept = default;
ObservableProjection& ObservableProjection::operator=(ObservableProjection&&) noexcept = default;

std::size_t ObservableProjection::size() const noexcept {
    return impl_->observables.size();
}

const std::string& ObservableProjection::name(std::size_t index) const {
    return impl_->observables.at(index).name;
}

int ObservableProjection::weight(std::size_t observableIndex,
                                 const BNGcore::PatternGraph& species,
                                 std::string_view speciesCompartment) const {
    const auto& observable = impl_->observables.at(observableIndex);
    if (observable.indexedSpeciesWeights.has_value()) {
        throw std::runtime_error(
            "cannot compute structural weight for indexed observable '" +
            observable.name + "' without species index");
    }
    const bool speciesIsPopulation =
        observable.kind == compile::ObservableKind::Species &&
        containsPopulationMolecule(species, impl_->populationTypeNames);
    int total = 0;
    for (const auto& term : observable.terms) {
        // A population species is an opaque proxy for a physical particle
        // species. Particle-only Species terms (such as A()==0 or A()==1)
        // must not evaluate zero structural matches against the proxy graph or
        // short-circuit CountUnique before population proxy terms added by
        // hybrid generation.
        if (speciesIsPopulation && !term.targetsPopulation) {
            continue;
        }
        // A prefix mismatch means zero structural matches, but Species
        // relations still apply to that zero (for example `A()==0`).
        const std::size_t count =
            impl_->compartmentPrefixMatches(term, speciesCompartment)
                ? core::countPatternMatches(term.pattern, species)
                : 0;
        if (impl_->accumulateTerm(observable, term, count, total)) {
            break;
        }
    }
    return total;
}

std::vector<int> ObservableProjection::weights(
    const BNGcore::PatternGraph& species, std::string_view speciesCompartment) const {
    std::vector<int> result;
    result.reserve(impl_->observables.size());
    for (std::size_t i = 0; i < impl_->observables.size(); ++i)
        result.push_back(weight(i, species, speciesCompartment));
    return result;
}

std::vector<ObservableProjection::Group> ObservableProjection::project(
    const GeneratedNetwork& network) const {
    const std::size_t nSpecies = network.species.size();
    std::vector<CompactSpecies> compactSpecies;
    const bool useCompact = impl_->schema.valid && impl_->populationTypeNames.empty() && nSpecies > 0;
    if (useCompact) {
        compactSpecies.resize(nSpecies);
        for (std::size_t i = 0; i < nSpecies; ++i) {
            const auto& sp = network.species.get(i);
            compactSpecies[i].ingest(sp.getSpeciesGraph().getGraph(),
                                     sp.getCompartment(), impl_->schema);
        }
    }

    std::vector<Group> groups;
    groups.reserve(impl_->observables.size());
    for (std::size_t observableIndex = 0; observableIndex < impl_->observables.size(); ++observableIndex) {
        const auto& obs = impl_->observables[observableIndex];
        Group group;
        group.name = obs.name;
        group.type = obs.type;

        if (obs.indexedSpeciesWeights.has_value()) {
            for (const auto& [speciesIndex, rawWeight] : *obs.indexedSpeciesWeights) {
                if (speciesIndex < nSpecies && rawWeight > 0.0) {
                    const auto w = static_cast<std::size_t>(std::llround(rawWeight));
                    if (w > 0) {
                        group.entries.emplace_back(speciesIndex, w);
                    }
                }
            }
            groups.push_back(std::move(group));
            continue;
        }

        const bool obsAllCompiled =
            useCompact &&
            std::all_of(obs.terms.begin(), obs.terms.end(),
                        [](const Impl::Term& t) { return t.compiledPat.has_value(); });

        for (std::size_t speciesIndex = 0; speciesIndex < nSpecies; ++speciesIndex) {
            int w = 0;
            if (obsAllCompiled && compactSpecies[speciesIndex].valid &&
                !compactSpecies[speciesIndex].hasPolyvalent) {
                const auto& cs = compactSpecies[speciesIndex];
                const auto& spComp = network.species.get(speciesIndex).getCompartment();
                for (const auto& term : obs.terms) {
                    const std::size_t count =
                        impl_->compartmentPrefixMatches(term, spComp)
                            ? CompiledComplexRule::countPatternMatchesPublic(*term.compiledPat, cs)
                            : 0;
                    if (impl_->accumulateTerm(obs, term, count, w)) {
                        break;
                    }
                }
            } else {
                const auto& species = network.species.get(speciesIndex);
                w = weight(
                    observableIndex,
                    species.getSpeciesGraph().getGraph(),
                    species.getCompartment());
            }
            if (w > 0) {
                group.entries.emplace_back(speciesIndex, static_cast<std::size_t>(w));
            }
        }
        groups.push_back(std::move(group));
    }
    return groups;
}

} // namespace bng::engine
