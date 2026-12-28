#pragma once
#include "nfsim_system_reader.hh"
#include <map>
namespace NFcore { class System; class LocalFunction; class TemplateMolecule; }
namespace NFcore2 {
class NativeNFsimSystemReader : public NFsimSystemReader {
public:
    explicit NativeNFsimSystemReader(NFcore::System& system);
    virtual std::size_t moleculeTypeCount() const override;
    virtual NativeMoleculeTypeSnapshot moleculeType(std::size_t index) const override;
    virtual std::size_t reactionCount() const override;
    virtual NativeReactionHeader reactionHeader(std::size_t index) const override;
    virtual void collectDependencies(std::size_t reaction_index,std::vector<NativeDependencySnapshot>& out) const override;
    virtual void collectTransforms(std::size_t reaction_index,std::vector<NativeTransformSnapshot>& out) const override;
    virtual void collectCompartments(std::vector<NativeCompartmentSnapshot>& out) const override;
    virtual void collectGraphPatterns(std::size_t reaction_index,std::vector<NativeGraphPatternSnapshot>& out) const override;
protected:
    // Connectivity extraction is virtual so tests can simulate a reader that
    // cannot supply a graph snapshot and verify the refusal fallback.
    virtual void collectGraphPatternsWithIndices(
        std::size_t reaction_index,
        std::vector<NativeGraphPatternSnapshot>& out,
        std::map<NFcore::TemplateMolecule*, std::uint32_t>* node_indices) const;
private:
    NFcore::System& system_;
};
NativeModelSnapshot snapshotLegacyNFsim(NFcore::System& system);
// ruleworld/nfsim#104: a local function that reads both a locally-scoped
// observable and a global observable goes stale under legacy evaluation
// (fire() only re-evaluates type-II molecules on product complexes).
// Throws instead of silently falling back to the stale evaluation.
// Testable directly; both native append paths call it.
void requireNoMixedLocalGlobalScopes(NFcore::LocalFunction* local);
// Build the executable NFcore2 representation from the real NFsim object
// graph. Unsupported legacy semantics remain represented in the returned
// per-rule fallback records; callers must route those rules to NFsim.
LegacyLoweringResult lowerLegacyNFsim(NFcore::System& system);
}
