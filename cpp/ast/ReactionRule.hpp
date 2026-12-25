#pragma once

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "SpeciesGraph.hpp"
#include "RateCandidateContext.hpp"
#include <unordered_map>
#include "SpeciesList.hpp"
#include "RxnList.hpp"
#include "Expression.hpp"

namespace bng::ast {

class Model;  // forward declaration
class MoleculeType;  // forward declaration

// BNG's statistical correction for permutations of identical whole reactant
// patterns. Shared by network reactions and rule-level export.
double identicalReactantPatternPermutationFactor(
    const std::vector<SpeciesGraph>& patterns);

class ReactionRule {
public:
    // Optional backend-owned execution hooks. These let compiled backends
    // provide already-resolved filter, local-rate, and deletion semantics
    // without requiring ReactionRule to consult or reparse an ast::Model.
    struct ExecutionHooks {
        std::function<bool(std::size_t, const SpeciesGraph&)> reactantFilter;
        std::function<bool(const std::vector<SpeciesGraph>&)> productFilter;
        std::function<std::string(
            std::size_t, std::size_t, const BNGcore::Node*, const SpeciesGraph&)>
            localRateFingerprint;
    std::function<std::string(std::size_t, std::size_t, const BNGcore::Node *,
                              const BNGcore::PatternGraph &)>
        productScopeMatchSignature;
    std::function<std::string(const std::vector<SpeciesGraph> &,
                              const std::vector<std::size_t> &)>
        productLocalRateFingerprint;
        // Compiled plans may reject a candidate only when its rate is proven
        // structurally zero from candidate graph structure. The hook runs
        // before product species are inserted.
        std::function<bool(const RateCandidateContext &)> rejectZeroRate;

        // Optional pre-clone stoichiometry/aggregate-size check for pure
        // bimolecular binding merges (2 reactants -> 1 connected product, no
        // molecule add/delete, no product filters, no compartments).
        std::function<bool(std::size_t, std::size_t)> preCheckPureBinaryMerge;

        // Compiled network plans supply deletion decisions here so the
        // compatibility expansion code does not need to reconstruct them
        // from modifier text or graph edits. An unset value preserves direct
        // AST execution behavior.
        std::optional<bool> deleteMolecules;
        std::optional<std::vector<std::size_t>> wholeSpeciesDeletions;

        // Bidirectional rules are materialized as a lazily-created reverse
        // ReactionRule. Compiled execution metadata is direction-specific, so
        // the reverse rule must receive its own hooks rather than reusing the
        // forward filters/local-rate scopes. The pointee is owned by the
        // backend execution plan and must outlive expandRule().
        const ExecutionHooks* reverse = nullptr;
    };

    struct ComponentRef {
        std::size_t patternIndex = 0;
        std::size_t moleculeIndex = 0;
        std::size_t componentIndex = 0;

        bool operator==(const ComponentRef& other) const;
        bool operator<(const ComponentRef& other) const;
    };

    struct TransformOp {
        enum class Type {
            AddBond,
            DeleteBond,
            ChangeState,
            AddMolecule,
            DeleteMolecule,
        };

        Type type;
        ComponentRef source;
        ComponentRef partner;
        std::size_t moleculeIndex = 0;
        std::size_t patternIndex = 0;
        std::string newState;
    };

    struct ReactionCenterRef {
        std::size_t patternIndex = 0;
        std::size_t moleculeIndex = 0;
        bool isComponent = false;
        std::size_t componentIndex = 0;
    };

    struct EmbeddingResult {
        std::size_t speciesIndex = 0;
        BNGcore::Map map;
        std::size_t multiplicity = 1;  // Number of Ullmann maps that collapse to this embedding
        double matchOnceWeight = 1.0;  // 1/N weight when MatchOnce splits across N sites in one species
    };

    // Per-expansion state. Caches and iteration bookkeeping belong to an
    // execution context, not to the immutable rule definition.
    class ExecutionState {
    public:
        ExecutionState();
        ~ExecutionState();
        ExecutionState(ExecutionState&&) noexcept;
        ExecutionState& operator=(ExecutionState&&) noexcept;
        ExecutionState(const ExecutionState&) = delete;
        ExecutionState& operator=(const ExecutionState&) = delete;

    private:
        friend class ReactionRule;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    ReactionRule(
        std::string ruleName,
        std::string label,
        std::vector<std::string> reactants,
        std::vector<std::string> products,
        std::vector<Expression> rates,
        std::vector<std::string> modifiers,
        bool bidirectional,
        std::vector<SpeciesGraph> reactantPatterns = {},
        std::vector<SpeciesGraph> productPatterns = {});
    // Construct from resolved graphs without parsing source pattern or
    // modifier text. The graph lists are the semantic pattern authority.
    static ReactionRule fromResolvedPatterns(
        std::string ruleName,
        std::string label,
        std::vector<Expression> rates,
        std::vector<SpeciesGraph> reactantPatterns,
        std::vector<SpeciesGraph> productPatterns,
        bool bidirectional = false);
    ~ReactionRule();
    ReactionRule(ReactionRule&&) noexcept;
    ReactionRule& operator=(ReactionRule&&) noexcept;
    ReactionRule(const ReactionRule&) = delete;
    ReactionRule& operator=(const ReactionRule&) = delete;

    const std::string& getRuleName() const;
    void setLabel(std::string label);
    // Used only by the parser's post-parse pass, which removes synthetic
    // barrier rules from the model and renumbers the remaining ordinary rules
    // so the model matches one written without a barrier patterns block.
    void setRuleName(std::string ruleName);
    const std::string& getLabel() const;
    const std::vector<std::string>& getReactants() const;
    const std::vector<std::string>& getProducts() const;
    const std::vector<Expression>& getRates() const;
    const std::vector<std::string>& getModifiers() const;
    bool isBidirectional() const;
    // Atomizer-lowered SBML rules can carry a complete absolute flux even
    // though their BNGL rule is annotated TotalRate.  This provenance is
    // restored from the BNG3AbsoluteFluxRules model option.
    bool isAbsoluteFlux() const noexcept { return absoluteFlux_; }
    void setAbsoluteFlux(bool value) noexcept { absoluteFlux_ = value; }
    const std::optional<Expression>& getDelayExpression() const;
    bool isNonConsuming() const;
    void setDelay(Expression expression, bool nonConsuming);

    // Signed chemical work supplied by a driving reservoir, from a
    // `driven_by(W)` annotation. Work shifts local detailed balance to
    // k_f / k_r = exp[-(dG - W) / RT], so a nonzero value makes the rule
    // thermodynamically driven rather than equilibrium-compatible. Absent by
    // default; drivingWorkExpression() then returns a zero-valued expression.
    bool hasDrivingWork() const;
    const Expression& drivingWorkExpression() const;
    void setDrivingWorkExpression(Expression expression);
    void clearDrivingWork();

    const std::vector<SpeciesGraph>& getReactantPatterns() const;
    const std::vector<SpeciesGraph>& getProductPatterns() const;
    bool hasAnyPatternMatchOnce() const;
    bool isReactantMatchOnce(std::size_t patternIndex) const;
    bool isProductMatchOnce(std::size_t patternIndex) const;
    const std::vector<TransformOp>& getOperations() const;
    // Default deletion of every molecule in a pattern removes its entire
    // matched species, including context absent from the pattern (BNG2 MolDel).
    bool deletesWholeReactantPattern(std::size_t patternIndex) const;
    // Shared scalar decision for forward source patterns and rebuilt reverse
    // compiled patterns. Counts refer to distinct molecule occurrences.
    static bool removesWholeSpecies(bool deleteMolecules, std::size_t moleculeCount,
                                    std::size_t deletedCount, bool pureDegradation);
    // Product-to-reactant molecule correspondences computed during rule
    // initialization.  Writers use the canonical mapping so unchanged
    // molecules are not rematched heuristically.
    const std::vector<std::pair<ComponentRef, ComponentRef>>& getMoleculeMappings() const;
    const std::map<ComponentRef, ComponentRef>& getComponentMappings() const;
    std::vector<std::pair<ComponentRef, ComponentRef>> getCrossBonds() const;
    std::vector<std::pair<ComponentRef, ComponentRef>> getNewMoleculeBonds() const;

    // Structural graph-matching helpers used by backend adapters that already
    // own resolved patterns. These do not parse BNGL or consult Model.
    static bool patternMatchesSpecies(const SpeciesGraph& pattern, const SpeciesGraph& species);
    static std::size_t countPatternMatches(
        const SpeciesGraph& pattern,
        const BNGcore::PatternGraph& speciesGraph);
    static std::size_t countPatternMatchesForScopedMolecule(
        const SpeciesGraph& pattern,
        const SpeciesGraph& species,
        const BNGcore::Node* scopedMolecule);
    static std::size_t countPatternMatchesForScopedMolecule(
        const SpeciesGraph& pattern,
        const BNGcore::PatternGraph& speciesGraph,
        const BNGcore::Node* scopedMolecule);

    void initialize();
    void validateSynthesizedProducts(const std::vector<MoleculeType>& moleculeTypes) const;
    void clearPatternMatchCache() const;
    void clearPatternMatchCache(ExecutionState& state) const;
    std::unique_ptr<ExecutionState> createExecutionState() const;
    // Keep one of the given maps of reactant pattern ``patternIndex`` into a
    // single target graph per distinct image of that pattern's reaction
    // center (BNG2 RxnRule::filter_identical_by_rxn_center, called from
    // find_embeddings).  A pattern without a reaction center keeps the first
    // map only.  Maps that differ elsewhere describe the same transition.
    std::vector<BNGcore::Map> filterIdenticalByReactionCenter(
        std::size_t patternIndex, std::vector<BNGcore::Map> maps) const;
    std::vector<std::pair<BNGcore::Map, std::size_t>>
    filterIdenticalByReactionCenterWithCounts(
        std::size_t patternIndex, std::vector<BNGcore::Map> maps) const;
    std::vector<EmbeddingResult> findEmbeddings(std::size_t patternIndex, const SpeciesList& speciesList) const;
    std::vector<EmbeddingResult> findEmbeddings(
        std::size_t patternIndex,
        const SpeciesList& speciesList,
        ExecutionState& state) const;
    std::size_t expandRule(
        SpeciesList& speciesList,
        RxnList& rxnList,
        std::size_t currentIteration,
        const std::function<bool(const SpeciesGraph&)>& productFilter = {},
        std::size_t speciesBoundary = std::numeric_limits<std::size_t>::max(),
        const Model* model = nullptr,
        const ExecutionHooks* hooks = nullptr) const;
    std::size_t expandRule(
        SpeciesList& speciesList,
        RxnList& rxnList,
        std::size_t currentIteration,
        ExecutionState& state,
        const std::function<bool(const SpeciesGraph&)>& productFilter = {},
        std::size_t speciesBoundary = std::numeric_limits<std::size_t>::max(),
        const Model* model = nullptr,
        const ExecutionHooks* hooks = nullptr) const;

private:
    ReactionRule(
        std::string ruleName,
        std::string label,
        std::vector<std::string> reactants,
        std::vector<std::string> products,
        std::vector<Expression> rates,
        std::vector<std::string> modifiers,
        bool bidirectional,
        std::vector<SpeciesGraph> reactantPatterns,
        std::vector<SpeciesGraph> productPatterns,
        bool parseTextModifiers);

    ExecutionState& compatibilityState() const;
    void prepareExecutionState(ExecutionState& state) const;

    std::vector<EmbeddingResult> findEmbeddingsForSpecies(
        std::size_t patternIndex,
        const SpeciesList& speciesList,
        const std::vector<std::size_t>& candidateSpecies,
        ExecutionState& state,
        const Model* model = nullptr,
        const ExecutionHooks* hooks = nullptr) const;

    bool buildReaction(
        const std::vector<EmbeddingResult>& matchSet,
        SpeciesList& speciesList,
        RxnList& rxnList,
        const std::function<bool(const SpeciesGraph&)>& productFilter,
        const Model* model = nullptr,
        const ExecutionHooks* hooks = nullptr) const;

    std::string ruleName_;
    std::string label_;
    std::vector<std::string> reactants_;
    std::vector<std::string> products_;
    std::vector<Expression> rates_;
    std::vector<std::string> modifiers_;
    bool absoluteFlux_ = false;
    bool bidirectional_;
    Expression drivingWork_;
    bool hasDrivingWork_ = false;
    std::optional<Expression> delayExpression_;
    bool nonConsuming_ = false;
    std::vector<SpeciesGraph> reactantPatterns_;
    std::vector<SpeciesGraph> productPatterns_;
    struct PatternCache;
    mutable std::unique_ptr<PatternCache> patternCache_;
    std::vector<TransformOp> operations_;
    std::vector<std::pair<ComponentRef, ComponentRef>> moleculeMappings_;
    std::map<ComponentRef, ComponentRef> componentMappings_;
    std::vector<std::vector<ReactionCenterRef>> reactionCenter_;
    mutable std::unique_ptr<ExecutionState> compatibilityState_;
    bool hasScopePrefix_ = false;  // true if rule uses %x:: scope prefix syntax

    // Tag-based component mapping: product ComponentRef → reactant ComponentRef
    // Used when %tag labels map components across reactant/product boundaries
    std::map<ComponentRef, ComponentRef> tagComponentMap_;

    // Per-molecule compartment transport: for each product molecule (identified by
    // pattern index + molecule index), stores the compartment from the product pattern
    // and the corresponding reactant molecule ref.  Used in buildReaction to apply
    // compartment changes for bond-forming rules where product molecules originate
    // from different reactant patterns.
    struct MoleculeCompartmentTransport {
        std::size_t productPatternIndex;
        std::size_t productMoleculeIndex;
        std::string productCompartment;       // compartment on the product pattern molecule
        std::size_t reactantPatternIndex;
        std::size_t reactantMoleculeIndex;
        bool fromSpeciesPrefix = false;       // true when inherited from @COMP: species prefix
    };
    std::vector<MoleculeCompartmentTransport> moleculeCompartmentTransports_;

    // Cross-boundary bonds: bonds in product patterns that connect a component in a
    // matched reactant molecule to a component in a newly-added product molecule.
    // These bonds are NOT captured as AddBond operations (which require both sides to
    // be reactant-mapped) and must be established separately in buildReaction after
    // AddMolecule operations clone the new molecules into the aggregate graph.
    struct CrossBondRef {
        ComponentRef reactantComponent;  // reactant-side component (has match mapping)
        ComponentRef productComponent;   // product-side component (in new molecule)
    };
    std::vector<CrossBondRef> crossBonds_;

    // Bonds between two newly-added product molecules (neither side mapped to reactant).
    // Both ComponentRefs reference product-side components.
    struct NewMoleculeBondRef {
        ComponentRef productComponent1;
        ComponentRef productComponent2;
    };
    std::vector<NewMoleculeBondRef> newMoleculeBonds_;

    // Product-only component state changes: product pattern specifies a component
    // with an explicit state (e.g. s~U) that was NOT mentioned in the reactant
    // pattern.  During buildReaction, we resolve by finding the named component on
    // the matched species molecule and setting its state / breaking bonds.
    struct ProductOnlyStateChange {
        std::size_t reactantPatternIndex;   // pattern index of the mapped reactant molecule
        std::size_t reactantMoleculeIndex;  // molecule index within that pattern
        std::string componentName;          // component name to find on the species molecule
        std::string newState;               // state to set (empty = don't change state)
        bool breakBond = false;             // if true, remove any existing bond on the component
    };
    std::vector<ProductOnlyStateChange> productOnlyStateChanges_;

    // True when a product molecule has the same type name as a reactant molecule
    // but a different set of components (different count or names).  This indicates
    // a molecule "replacement" (delete old + add new) where bonded partners of the
    // old molecule become orphans that should NOT survive as products.
    bool hasMoleculeTypeMismatch_ = false;

public:
    void setHasScopePrefix(bool v) { hasScopePrefix_ = v; }
    bool hasScopePrefix() const { return hasScopePrefix_; }
    const std::map<ComponentRef, ComponentRef>& getTagComponentMap() const { return tagComponentMap_; }
private:

    // Parsed include/exclude reactant and product filters
    struct ReactantFilter {
        enum class Type { Include, Exclude };
        enum class Side { Reactant, Product };
        Type type;
        Side side = Side::Reactant;
        std::size_t patternIndex; // 0-based
        std::string moleculeName;
    };
    std::vector<ReactantFilter> reactantFilters_;
    std::vector<ReactantFilter> productFilters_;
    void parseReactantFilters();
    bool passesReactantFilters(std::size_t patternIndex, const SpeciesGraph& species) const;
    bool passesProductFilters(const std::vector<SpeciesGraph>& products) const;
};

// Set compartment dimension map for cross-compartment species assignment
void setCompartmentDimensions(const std::unordered_map<std::string, int>& dims);
// Set compartment parent map for transport (endocytosis/exocytosis)
void setCompartmentParents(const std::unordered_map<std::string, std::string>& parents);

// BNG2 SpeciesGraph::interactingSet on species-level compartments, under the
// compartment context installed for this thread: at most one surface and one
// volume, an adjacent pair if both occur, and either every compartment given
// or none.  An empty compartment means "no compartment".  With no compartment
// context installed (a model without compartments) every set interacts.
bool compartmentsFormInteractingSet(const std::vector<std::string>& compartments);

// The surface compartment among the given ones when they form an interacting
// set that contains exactly one surface, else empty.
std::string surfaceOfInteractingSet(const std::vector<std::string>& compartments);

// Temporarily installs compartment metadata for one network-generation pass.
// The metadata is thread-local and restored when the pass returns or throws.
class CompartmentContextScope {
public:
    CompartmentContextScope(
        const std::unordered_map<std::string, int>& dimensions,
        const std::unordered_map<std::string, std::string>& parents);
    ~CompartmentContextScope();

    CompartmentContextScope(const CompartmentContextScope&) = delete;
    CompartmentContextScope& operator=(const CompartmentContextScope&) = delete;
    CompartmentContextScope(CompartmentContextScope&&) = delete;
    CompartmentContextScope& operator=(CompartmentContextScope&&) = delete;

private:
    std::unordered_map<std::string, int> previousDimensions_;
    std::unordered_map<std::string, std::string> previousParents_;
};

} // namespace bng::ast
