#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compile/CompiledModel.hpp"
#include "compile/PatternLowering.hpp"
#include "core/BNGcore.hpp"

namespace bng::engine {

struct CompactSite {
    std::uint16_t molIdx = 0;
    std::uint16_t compSlot = 0;
    std::uint16_t compNameId = 0;
    std::int16_t stateId = -1;     // -1 = stateless
    std::int32_t bondPartner = -1; // -1 = unbound, >=0 = unique partner siteIdx, -2 = polyvalent
    std::uint16_t bondCount = 0;
};

struct CompactMol {
    std::uint16_t typeId = 0;
    std::int16_t compId = -1;
    std::uint16_t siteBegin = 0;
    std::uint16_t siteCount = 0;
};

struct CompactBond {
    std::uint16_t siteA = 0;
    std::uint16_t siteB = 0;
};

// Compact integer-indexed schema compiled once per NetworkGenerator run (or
// lazily per NetworkRulePlan). Maps BNGcore EntityType / StateType pointers
// and string names to dense integers so matching, editing, and materializing
// species avoid string comparisons and BNGcore::PatternGraph pointer chasing.
struct CompiledModelSchema {
    struct CompMeta {
        std::string name;
        std::uint16_t nameId = 0;  // dense component-name ID within molecule type
        const BNGcore::EntityType* entityType = nullptr;
        const BNGcore::LabelStateType* labelStateType = nullptr;
        std::vector<std::string> stateNames;
        std::unordered_map<std::string, std::int16_t> stateNameToId;
        std::vector<BNGcore::LabelState> labelStates;
    };

    struct MolMeta {
        std::string name;
        const BNGcore::EntityType* entityType = nullptr;
        std::vector<CompMeta> comps;
        // Component name -> list of compSlot indices with that name (>1 for dup sites).
        std::unordered_map<std::string, std::vector<std::uint16_t>> compNameToSlots;
        std::unordered_map<std::string, std::uint16_t> compNameToNameId;
        std::vector<std::vector<std::uint16_t>> nameIdToSlots;
        bool hasDuplicateCompNames = false;
    };

    std::vector<MolMeta> molTypes;
    std::unordered_map<std::string, std::uint16_t> molNameToId;
    // Fast pointer lookup: EntityType* -> molTypeId (populated on demand / from context).
    std::unordered_map<const BNGcore::NodeType*, std::uint16_t> molEntityPtrToId;

    // Dense site-feature ID table for O(1) inverted posting lists:
    // Each (molTypeId, compNameId, stateId_or_any, boundBit) maps to a dense feature ID.
    // stateBucket = 0 means "any state", stateBucket = stateId + 1 means exact stateId.
    // boundBit = 0 (unbound), 1 (bound).
    struct FeatureTable {
        std::vector<std::uint32_t> compNameBaseOffset;  // indexed by flat (mt, compNameId)
        std::vector<std::uint32_t> molCompNameOffset;   // per mt: offset into compNameBaseOffset
        std::vector<std::uint16_t> compNameNumStates;   // per flat (mt, compNameId): #states
        std::uint32_t totalFeatures = 0;

        std::uint32_t featureId(std::uint16_t mt, std::uint16_t compNameId,
                                std::int16_t stateId, std::uint8_t boundBit) const noexcept {
            const std::uint32_t flatComp = molCompNameOffset[mt] + compNameId;
            const std::uint32_t base = compNameBaseOffset[flatComp];
            const std::uint32_t stateBucket =
                stateId < 0 ? 0U : static_cast<std::uint32_t>(stateId + 1);
            return base + stateBucket * 2U + static_cast<std::uint32_t>(boundBit & 1U);
        }
    } featureTable;

    // Compartment metadata
    std::vector<std::string> compNames;
    std::vector<int> compDims;
    std::vector<std::int16_t> compParents;  // -1 if none
    std::vector<std::int16_t> compInside;   // first child, -1 if none
    std::unordered_map<std::string, std::int16_t> compNameToId;

    bool valid = false;

    CompiledModelSchema() = default;

    CompiledModelSchema(const compile::CompiledModel& model,
                        compile::BNGcoreLoweringContext& loweringContext) {
        init(model, loweringContext);
    }

    void init(const compile::CompiledModel& model,
              compile::BNGcoreLoweringContext& loweringContext) {
        molTypes.clear();
        molNameToId.clear();
        molEntityPtrToId.clear();
        compNames.clear();
        compDims.clear();
        compParents.clear();
        compInside.clear();
        compNameToId.clear();

        const auto& srcComps = model.compartments();
        compNames.reserve(srcComps.size());
        compDims.reserve(srcComps.size());
        for (std::size_t i = 0; i < srcComps.size(); ++i) {
            compNameToId[srcComps[i].name] = static_cast<std::int16_t>(i);
            compNames.push_back(srcComps[i].name);
            compDims.push_back(srcComps[i].dimension);
        }
        compParents.assign(srcComps.size(), -1);
        compInside.assign(srcComps.size(), -1);
        for (std::size_t i = 0; i < srcComps.size(); ++i) {
            if (!srcComps[i].parentName.empty()) {
                auto it = compNameToId.find(srcComps[i].parentName);
                if (it != compNameToId.end()) {
                    compParents[i] = it->second;
                    if (compInside[static_cast<std::size_t>(it->second)] == -1) {
                        compInside[static_cast<std::size_t>(it->second)] =
                            static_cast<std::int16_t>(i);
                    }
                }
            }
        }

        const auto& srcMols = model.moleculeTypes();
        molTypes.resize(srcMols.size());
        for (std::size_t mtIdx = 0; mtIdx < srcMols.size(); ++mtIdx) {
            const auto& src = srcMols[mtIdx];
            auto& dst = molTypes[mtIdx];
            dst.name = src.name;
            molNameToId[src.name] = static_cast<std::uint16_t>(mtIdx);
            dst.entityType = &loweringContext.ensureMoleculeType(src.id);
            molEntityPtrToId[dst.entityType] = static_cast<std::uint16_t>(mtIdx);

            dst.comps.resize(src.components.size());
            for (std::size_t cIdx = 0; cIdx < src.components.size(); ++cIdx) {
                const auto& sc = src.components[cIdx];
                auto& dc = dst.comps[cIdx];
                dc.name = sc.name;
                auto nameIt = dst.compNameToNameId.find(sc.name);
                if (nameIt == dst.compNameToNameId.end()) {
                    const auto nid = static_cast<std::uint16_t>(dst.nameIdToSlots.size());
                    dst.compNameToNameId[sc.name] = nid;
                    dst.nameIdToSlots.push_back({static_cast<std::uint16_t>(cIdx)});
                    dc.nameId = nid;
                } else {
                    dc.nameId = nameIt->second;
                    dst.nameIdToSlots[nameIt->second].push_back(static_cast<std::uint16_t>(cIdx));
                    dst.hasDuplicateCompNames = true;
                }
                dst.compNameToSlots[sc.name].push_back(static_cast<std::uint16_t>(cIdx));
                dc.entityType = &loweringContext.ensureComponentType(sc.id);
                dc.labelStateType = dc.entityType->get_state_type().asLabelStateType();
                dc.stateNames = sc.stateNames;
                dc.labelStates.reserve(sc.stateNames.size());
                for (std::size_t sIdx = 0; sIdx < sc.stateNames.size(); ++sIdx) {
                    dc.stateNameToId[sc.stateNames[sIdx]] = static_cast<std::int16_t>(sIdx);
                    if (dc.labelStateType != nullptr) {
                        dc.labelStates.emplace_back(*dc.labelStateType, sc.stateNames[sIdx]);
                    }
                }
            }
        }

        // Build dense feature table for inverted posting lists.
        featureTable.molCompNameOffset.assign(molTypes.size(), 0);
        featureTable.compNameBaseOffset.clear();
        featureTable.compNameNumStates.clear();
        std::uint32_t nextFeat = 0;
        for (std::size_t mt = 0; mt < molTypes.size(); ++mt) {
            featureTable.molCompNameOffset[mt] =
                static_cast<std::uint32_t>(featureTable.compNameBaseOffset.size());
            const auto& m = molTypes[mt];
            for (std::size_t nid = 0; nid < m.nameIdToSlots.size(); ++nid) {
                const std::uint16_t firstSlot = m.nameIdToSlots[nid].front();
                const std::uint16_t nStates =
                    static_cast<std::uint16_t>(m.comps[firstSlot].stateNames.size());
                featureTable.compNameBaseOffset.push_back(nextFeat);
                featureTable.compNameNumStates.push_back(nStates);
                // Buckets: 0 (any state) + 1..nStates (exact state), each x 2 (unbound, bound).
                nextFeat += (static_cast<std::uint32_t>(nStates) + 1U) * 2U;
            }
        }
        featureTable.totalFeatures = nextFeat;
        valid = true;
    }

    std::int16_t findCompartmentId(const std::string& name) const {
        if (name.empty()) return -1;
        const auto it = compNameToId.find(name);
        return it == compNameToId.end() ? -1 : it->second;
    }

    bool isAdjacentVolumeToSurface(std::int16_t volId, std::int16_t surfId) const noexcept {
        if (volId < 0 || surfId < 0) return false;
        const auto v = static_cast<std::size_t>(volId);
        const auto s = static_cast<std::size_t>(surfId);
        if (compDims[v] != 3 || compDims[s] != 2) return false;
        // Outside of surface == volume, OR parent of volume == surface (volume is Inside of surface).
        return compParents[s] == volId || compParents[v] == surfId;
    }

    bool compartmentsCompatibleForBond(std::int16_t c1, std::int16_t c2) const noexcept {
        if (c1 == c2 || c1 < 0 || c2 < 0) return true;
        const int d1 = compDims[static_cast<std::size_t>(c1)];
        const int d2 = compDims[static_cast<std::size_t>(c2)];
        if (d1 == 2 && d2 == 3) return isAdjacentVolumeToSurface(c2, c1);
        if (d1 == 3 && d2 == 2) return isAdjacentVolumeToSurface(c1, c2);
        return false;
    }

    bool compartmentsInteract(std::int16_t c1, std::int16_t c2) const noexcept {
        if (compDims.empty()) return true;
        if (c1 < 0 && c2 < 0) return true;
        if (c1 < 0 || c2 < 0) return false;
        if (c1 == c2) return true;
        return compartmentsCompatibleForBond(c1, c2);
    }

    // Verify bond topology and infer product species outer compartment ID.
    // Returns false if the product violates cBNGL compartment topology.
    bool inferAndValidateCompartment(const std::vector<CompactMol>& mols,
                                     const std::vector<CompactSite>& sites,
                                     const std::vector<CompactBond>& bonds,
                                     std::int16_t& outOuterCompId) const noexcept {
        if (compDims.empty()) {
            outOuterCompId = -1;
            return true;
        }
        // Verify every bond links compatible compartments.
        for (const auto& b : bonds) {
            const std::int16_t cA = mols[sites[b.siteA].molIdx].compId;
            const std::int16_t cB = mols[sites[b.siteB].molIdx].compId;
            if (!compartmentsCompatibleForBond(cA, cB)) return false;
        }
        std::int16_t surface = -1;
        std::int16_t volume1 = -1;
        std::int16_t volume2 = -1;
        for (const auto& m : mols) {
            if (m.compId < 0) continue;
            const int dim = compDims[static_cast<std::size_t>(m.compId)];
            if (dim == 2) {
                if (surface >= 0 && surface != m.compId) return false;
                surface = m.compId;
            } else if (dim == 3) {
                if (volume1 < 0) volume1 = m.compId;
                else if (volume1 != m.compId) {
                    if (volume2 < 0) volume2 = m.compId;
                    else if (volume2 != m.compId) return false;
                }
            }
        }
        if (surface < 0) {
            if (volume2 >= 0) return false;  // >=2 distinct volumes without a surface
            outOuterCompId = volume1;
            return true;
        }
        // 1 surface: all present volumes must be adjacent to this surface.
        if (volume1 >= 0 && !isAdjacentVolumeToSurface(volume1, surface)) return false;
        if (volume2 >= 0 && !isAdjacentVolumeToSurface(volume2, surface)) return false;
        outOuterCompId = surface;
        return true;
    }

    std::optional<std::uint16_t> findMolTypeId(const BNGcore::Node& molNode) const {
        const auto ptrIt = molEntityPtrToId.find(&molNode.get_type());
        if (ptrIt != molEntityPtrToId.end()) return ptrIt->second;
        const auto nameIt = molNameToId.find(molNode.get_type().get_type_name());
        if (nameIt != molNameToId.end()) return nameIt->second;
        return std::nullopt;
    }
};

struct CompactSpecies {
    std::int16_t outerCompId = -1;
    bool valid = false;
    bool hasPolyvalent = false;
    bool hasCanonKey = false;
    bool allSitesCanonicalSlot = false;
    std::uint64_t molTypeMask = 0;
    std::vector<CompactMol> mols;
    std::vector<CompactSite> sites;
    std::vector<CompactBond> bonds;
    std::vector<std::uint16_t> molTypeCounts;

    void clear() {
        outerCompId = -1;
        valid = false;
        hasPolyvalent = false;
        hasCanonKey = false;
        allSitesCanonicalSlot = false;
        molTypeMask = 0;
        mols.clear();
        sites.clear();
        bonds.clear();
        molTypeCounts.clear();
    }

    void rebuildMasks(std::size_t numMolTypes) {
        molTypeMask = 0;
        molTypeCounts.assign(numMolTypes, 0);
        for (const auto& m : mols) {
            if (m.typeId < numMolTypes) {
                ++molTypeCounts[m.typeId];
                molTypeMask |= (std::uint64_t{1} << (m.typeId & 63U));
            }
        }
    }

    void rebuildSiteBonds() {
        hasPolyvalent = false;
        for (auto& s : sites) {
            s.bondPartner = -1;
            s.bondCount = 0;
        }
        for (const auto& b : bonds) {
            auto& sa = sites[b.siteA];
            auto& sb = sites[b.siteB];
            if (b.siteA == b.siteB) {
                sa.bondCount += 2;
                sa.bondPartner = -2;
                hasPolyvalent = true;
            } else {
                ++sa.bondCount;
                ++sb.bondCount;
                sa.bondPartner = (sa.bondCount == 1) ? static_cast<std::int32_t>(b.siteB) : -2;
                sb.bondPartner = (sb.bondCount == 1) ? static_cast<std::int32_t>(b.siteA) : -2;
                if (sa.bondCount > 1 || sb.bondCount > 1) hasPolyvalent = true;
            }
        }
    }

    bool hasBondBetween(std::uint16_t a, std::uint16_t b) const noexcept {
        const auto& sa = sites[a];
        if (sa.bondCount == 0) return false;
        if (sa.bondPartner >= 0) return static_cast<std::uint16_t>(sa.bondPartner) == b;
        const std::uint16_t lo = a <= b ? a : b;
        const std::uint16_t hi = a <= b ? b : a;
        for (const auto& bond : bonds) {
            if (bond.siteA == lo && bond.siteB == hi) return true;
        }
        return false;
    }

    bool ingest(const BNGcore::PatternGraph& graph,
                std::string_view outerComp,
                const CompiledModelSchema& schema) {
        clear();
        if (!schema.valid) return false;
        const std::string outerCompStr(outerComp);
        outerCompId = schema.findCompartmentId(outerCompStr);
        if (!outerCompStr.empty() && outerCompId < 0) return false;

        // Collect molecule nodes and build compact layout.
        // Map component Node* -> global site index in a tiny flat vector/map.
        std::vector<const BNGcore::Node*> compNodes;
        std::unordered_map<const BNGcore::Node*, std::uint16_t> compPtrToSite;
        std::vector<std::uint16_t> usedNameIdCounts;

        bool canonicalSlots = true;
        for (auto it = graph.begin(); it != graph.end(); ++it) {
            const BNGcore::Node* node = *it;
            if (node->get_type().is_bond_type()) continue;
            // Molecule node has no non-bond incoming edges.
            bool isComp = false;
            for (auto inIt = node->edges_in_begin(); inIt != node->edges_in_end(); ++inIt) {
                if (!(*inIt)->get_type().is_bond_type()) {
                    isComp = true;
                    break;
                }
            }
            if (isComp) continue;

            const auto mtOpt = schema.findMolTypeId(*node);
            if (!mtOpt.has_value()) return false;
            const std::uint16_t mtId = *mtOpt;
            const auto& mtMeta = schema.molTypes[mtId];

            std::int16_t molCompId = -1;
            if (!node->get_compartment().empty()) {
                molCompId = schema.findCompartmentId(node->get_compartment());
                if (molCompId < 0) return false;
            }

            const std::uint16_t molIdx = static_cast<std::uint16_t>(mols.size());
            const std::uint16_t siteBegin = static_cast<std::uint16_t>(sites.size());
            usedNameIdCounts.assign(mtMeta.nameIdToSlots.size(), 0);

            for (auto outIt = node->edges_out_begin(); outIt != node->edges_out_end(); ++outIt) {
                const BNGcore::Node* cNode = *outIt;
                if (cNode->get_type().is_bond_type()) continue;
                const auto& cName = cNode->get_type().get_type_name();
                const auto nidIt = mtMeta.compNameToNameId.find(cName);
                if (nidIt == mtMeta.compNameToNameId.end()) return false;
                const std::uint16_t nid = nidIt->second;
                const auto& slots = mtMeta.nameIdToSlots[nid];
                const std::uint16_t occ = usedNameIdCounts[nid]++;
                const std::uint16_t compSlot =
                    occ < slots.size() ? slots[occ] : slots.back();
                const auto& cMeta = mtMeta.comps[compSlot];

                std::int16_t stateId = -1;
                if (!cMeta.stateNames.empty()) {
                    const std::string stStr = cNode->get_state().get_BNG2_string();
                    if (stStr.size() < 2 || stStr[0] != '~') return false;
                    const auto sIt = cMeta.stateNameToId.find(stStr.substr(1));
                    if (sIt == cMeta.stateNameToId.end()) return false;
                    stateId = sIt->second;
                }

                const std::uint16_t siteIdx = static_cast<std::uint16_t>(sites.size());
                CompactSite cs;
                cs.molIdx = molIdx;
                cs.compSlot = compSlot;
                cs.compNameId = nid;
                cs.stateId = stateId;
                sites.push_back(cs);
                compNodes.push_back(cNode);
                compPtrToSite.emplace(cNode, siteIdx);
            }

            CompactMol cm;
            cm.typeId = mtId;
            cm.compId = molCompId;
            cm.siteBegin = siteBegin;
            cm.siteCount = static_cast<std::uint16_t>(sites.size() - siteBegin);
            if (canonicalSlots) {
                if (cm.siteCount != mtMeta.comps.size()) {
                    canonicalSlots = false;
                } else {
                    for (std::uint16_t k = 0; k < cm.siteCount; ++k) {
                        if (sites[siteBegin + k].compSlot != k) {
                            canonicalSlots = false;
                            break;
                        }
                    }
                }
            }
            mols.push_back(cm);
        }

        // Resolve bonds directly from component nodes.
        for (std::uint16_t siteA = 0; siteA < static_cast<std::uint16_t>(compNodes.size());
             ++siteA) {
            const BNGcore::Node* cNode = compNodes[siteA];
            for (auto bIt = cNode->edges_out_begin(); bIt != cNode->edges_out_end(); ++bIt) {
                const BNGcore::Node* bNode = *bIt;
                if (!bNode->get_type().is_bond_type()) continue;
                if (!(bNode->get_state() == BNGcore::BOUND_STATE)) continue;

                std::size_t selfCount = 0;
                const BNGcore::Node* partnerNode = nullptr;
                for (auto pIt = bNode->edges_in_begin(); pIt != bNode->edges_in_end(); ++pIt) {
                    if (*pIt == cNode) {
                        ++selfCount;
                    } else if (partnerNode == nullptr) {
                        partnerNode = *pIt;
                    }
                }
                if (selfCount >= 2) {
                    bonds.push_back(CompactBond{siteA, siteA});
                } else if (partnerNode != nullptr) {
                    const auto pSiteIt = compPtrToSite.find(partnerNode);
                    if (pSiteIt == compPtrToSite.end()) return false;
                    const std::uint16_t siteB = pSiteIt->second;
                    if (siteA < siteB) {
                        bonds.push_back(CompactBond{siteA, siteB});
                    }
                } else {
                    return false;
                }
            }
        }

        rebuildSiteBonds();
        rebuildMasks(schema.molTypes.size());
        allSitesCanonicalSlot = canonicalSlots;
        valid = true;
        return true;
    }

    BNGcore::PatternGraph materializeGraph(const CompiledModelSchema& schema,
                                           std::string& outOuterComp) const {
        BNGcore::PatternGraph graph;
        graph.reserve_nodes(mols.size() + sites.size() * 2 + bonds.size());
        std::array<BNGcore::Node*, 64> siteNodesStack{};
        std::vector<BNGcore::Node*> siteNodesHeap;
        BNGcore::Node** siteNodes = siteNodesStack.data();
        if (sites.size() > siteNodesStack.size()) {
            siteNodesHeap.assign(sites.size(), nullptr);
            siteNodes = siteNodesHeap.data();
        }

        for (std::size_t mIdx = 0; mIdx < mols.size(); ++mIdx) {
            const auto& m = mols[mIdx];
            const auto& mtMeta = schema.molTypes[m.typeId];
            auto* mNode = new BNGcore::Node(*mtMeta.entityType);
            if (m.siteCount > 2) {
                mNode->reserve_edges(0, m.siteCount);
            }
            graph.add_node_bulk(mNode);
            if (m.compId >= 0) {
                mNode->set_compartment(schema.compNames[static_cast<std::size_t>(m.compId)]);
            }
            for (std::uint16_t k = 0; k < m.siteCount; ++k) {
                const std::uint16_t sIdx = static_cast<std::uint16_t>(m.siteBegin + k);
                const auto& s = sites[sIdx];
                const auto& cMeta = mtMeta.comps[s.compSlot];
                BNGcore::Node* cNode = nullptr;
                if (s.stateId >= 0 &&
                    static_cast<std::size_t>(s.stateId) < cMeta.labelStates.size()) {
                    cNode = new BNGcore::Node(
                        *cMeta.entityType, cMeta.labelStates[static_cast<std::size_t>(s.stateId)]);
                } else {
                    cNode = new BNGcore::Node(*cMeta.entityType);
                }
                graph.add_node_bulk(cNode);
                graph.add_edge_bulk(mNode, cNode);
                if (s.bondCount == 0) {
                    auto* ub = new BNGcore::Node(BNGcore::BOND_NODE_TYPE, BNGcore::UNBOUND_STATE);
                    graph.add_node_bulk(ub);
                    graph.add_edge_bulk(cNode, ub);
                }
                siteNodes[sIdx] = cNode;
            }
        }

        for (const auto& b : bonds) {
            auto* bn = new BNGcore::Node(BNGcore::BOND_NODE_TYPE, BNGcore::BOUND_STATE);
            graph.add_node_bulk(bn);
            graph.add_edge_bulk(siteNodes[b.siteA], bn);
            graph.add_edge_bulk(siteNodes[b.siteB], bn);
        }

        outOuterComp =
            (outerCompId >= 0)
                ? schema.compNames[static_cast<std::size_t>(outerCompId)]
                : std::string{};
        return graph;
    }

    // Split into connected components, reusing capacity inside `out` and returning
    // component count to eliminate per-reaction heap churn. When `outMolComp` is
    // non-null (size >= mols.size()), records each old molecule's 0-based component
    // index so callers never need redundant connectivity BFS passes.
    std::size_t splitComponentsReuse(std::size_t numMolTypes,
                                     std::vector<CompactSpecies>& out,
                                     std::uint8_t* outMolComp = nullptr) const {
        const std::size_t nMols = mols.size();
        if (nMols == 0) return 0;
        if (out.size() < 2) out.resize(2);
        if (nMols == 1) {
            if (outMolComp != nullptr) outMolComp[0] = 0;
            out[0] = *this;
            return 1;
        }

        // Stack buffers for small/medium complexes (<=64 mols, <=256 sites).
        std::array<std::uint8_t, 64> visStack{};
        std::vector<std::uint8_t> visHeap;
        std::uint8_t* visited = visStack.data();
        if (nMols > visStack.size()) {
            visHeap.assign(nMols, 0);
            visited = visHeap.data();
        }

        std::array<std::uint16_t, 64> qStack{};
        std::vector<std::uint16_t> qHeap;
        std::uint16_t* queue = qStack.data();
        if (nMols > qStack.size()) {
            qHeap.resize(nMols);
            queue = qHeap.data();
        }

        std::array<std::int32_t, 256> oldToNewStack;
        std::vector<std::int32_t> oldToNewHeap;
        std::int32_t* oldSiteToNew = oldToNewStack.data();
        if (sites.size() > oldToNewStack.size()) {
            oldToNewHeap.assign(sites.size(), -1);
            oldSiteToNew = oldToNewHeap.data();
        } else {
            for (std::size_t i = 0; i < sites.size(); ++i) oldSiteToNew[i] = -1;
        }

        std::size_t outCount = 0;
        for (std::size_t start = 0; start < nMols; ++start) {
            if (visited[start]) continue;
            std::size_t qHead = 0;
            std::size_t qTail = 0;
            visited[start] = 1;
            queue[qTail++] = static_cast<std::uint16_t>(start);
            while (qHead < qTail) {
                const std::uint16_t u = queue[qHead++];
                const auto& um = mols[u];
                for (std::uint16_t k = 0; k < um.siteCount; ++k) {
                    const std::uint16_t sIdx = static_cast<std::uint16_t>(um.siteBegin + k);
                    const auto& s = sites[sIdx];
                    if (s.bondCount == 0) continue;
                    if (s.bondPartner >= 0) {
                        const std::uint16_t v =
                            sites[static_cast<std::size_t>(s.bondPartner)].molIdx;
                        if (!visited[v]) {
                            visited[v] = 1;
                            queue[qTail++] = v;
                        }
                    } else {
                        for (const auto& b : bonds) {
                            std::uint16_t otherSite = 0;
                            if (b.siteA == sIdx) otherSite = b.siteB;
                            else if (b.siteB == sIdx) otherSite = b.siteA;
                            else continue;
                            const std::uint16_t v = sites[otherSite].molIdx;
                            if (!visited[v]) {
                                visited[v] = 1;
                                queue[qTail++] = v;
                            }
                        }
                    }
                }
            }

            if (start == 0 && qTail == nMols) {
                if (outMolComp != nullptr) {
                    std::memset(outMolComp, 0, nMols);
                }
                out[0] = *this;
                return 1;
            }

            const std::uint8_t compIdx = static_cast<std::uint8_t>(outCount);
            if (outCount >= out.size()) out.resize(outCount + 1);
            CompactSpecies& cs = out[outCount++];
            cs.outerCompId = outerCompId;
            cs.hasCanonKey = false;
            cs.allSitesCanonicalSlot = allSitesCanonicalSlot;
            cs.molTypeMask = 0;
            cs.molTypeCounts.assign(numMolTypes, 0);
            cs.bonds.clear();

            if (qTail > 1) std::sort(queue, queue + qTail);
            std::size_t totalCompSites = 0;
            for (std::size_t ci = 0; ci < qTail; ++ci) {
                const std::uint16_t oldMolIdx = queue[ci];
                if (outMolComp != nullptr) outMolComp[oldMolIdx] = compIdx;
                totalCompSites += mols[oldMolIdx].siteCount;
            }
            cs.mols.resize(qTail);
            cs.sites.resize(totalCompSites);
            std::uint16_t siteCursor = 0;
            for (std::size_t ci = 0; ci < qTail; ++ci) {
                const std::uint16_t oldMolIdx = queue[ci];
                const auto& om = mols[oldMolIdx];
                if (om.typeId < numMolTypes) {
                    ++cs.molTypeCounts[om.typeId];
                    cs.molTypeMask |= (std::uint64_t{1} << (om.typeId & 63U));
                }
                cs.mols[ci] = CompactMol{om.typeId, om.compId, siteCursor, om.siteCount};
                for (std::uint16_t k = 0; k < om.siteCount; ++k) {
                    const std::uint16_t oldSiteIdx = static_cast<std::uint16_t>(om.siteBegin + k);
                    const std::uint16_t newSiteIdx = siteCursor++;
                    oldSiteToNew[oldSiteIdx] = static_cast<std::int32_t>(newSiteIdx);
                    CompactSite ns = sites[oldSiteIdx];
                    ns.molIdx = static_cast<std::uint16_t>(ci);
                    cs.sites[newSiteIdx] = ns;
                }
            }
            if (!hasPolyvalent) {
                cs.hasPolyvalent = false;
                for (std::size_t s = 0; s < totalCompSites; ++s) {
                    auto& ns = cs.sites[s];
                    if (ns.bondPartner >= 0) {
                        ns.bondPartner = oldSiteToNew[static_cast<std::size_t>(ns.bondPartner)];
                    }
                }
            }
            for (const auto& b : bonds) {
                const std::int32_t na = oldSiteToNew[b.siteA];
                const std::int32_t nb = oldSiteToNew[b.siteB];
                if (na >= 0 && nb >= 0) {
                    const std::uint16_t lo = static_cast<std::uint16_t>(std::min(na, nb));
                    const std::uint16_t hi = static_cast<std::uint16_t>(std::max(na, nb));
                    cs.bonds.push_back(CompactBond{lo, hi});
                }
            }
            for (std::size_t ci = 0; ci < qTail; ++ci) {
                const auto& om = mols[queue[ci]];
                for (std::uint16_t k = 0; k < om.siteCount; ++k) {
                    oldSiteToNew[om.siteBegin + k] = -1;
                }
            }
            if (hasPolyvalent) {
                cs.rebuildSiteBonds();
            }
            cs.valid = true;
        }
        return outCount;
    }

    // O(1) fast split when removing a bond isolates a single monomer `leafMol`
    // (all sites on leafMol have bondCount == 0). Removing a degree-1 leaf from a
    // connected graph guarantees the remaining M-1 molecules form 1 connected component!
    void splitDetachedLeaf(std::uint16_t leafMol,
                           std::size_t numMolTypes,
                           CompactSpecies& outLeaf,
                           CompactSpecies& outRest) const {
        const auto& lm = mols[leafMol];
        const std::uint16_t leafSiteEnd = static_cast<std::uint16_t>(lm.siteBegin + lm.siteCount);
        const std::uint16_t shift = lm.siteCount;

        // Build outLeaf (1 molecule, 0 bonds).
        outLeaf.outerCompId = outerCompId;
        outLeaf.hasPolyvalent = false;
        outLeaf.hasCanonKey = false;
        outLeaf.allSitesCanonicalSlot = allSitesCanonicalSlot;
        outLeaf.mols.resize(1);
        outLeaf.mols[0] = CompactMol{lm.typeId, lm.compId, 0, lm.siteCount};
        outLeaf.sites.resize(lm.siteCount);
        for (std::uint16_t k = 0; k < lm.siteCount; ++k) {
            CompactSite s = sites[lm.siteBegin + k];
            s.molIdx = 0;
            s.bondPartner = -1;
            s.bondCount = 0;
            outLeaf.sites[k] = s;
        }
        outLeaf.bonds.clear();
        outLeaf.molTypeCounts.assign(numMolTypes, 0);
        outLeaf.molTypeMask = 0;
        if (lm.typeId < numMolTypes) {
            outLeaf.molTypeCounts[lm.typeId] = 1;
            outLeaf.molTypeMask = (std::uint64_t{1} << (lm.typeId & 63U));
        }
        outLeaf.valid = true;

        // Build outRest (all molecules except leafMol).
        const std::size_t nM = mols.size();
        const std::size_t restMols = nM - 1;
        const std::size_t restSites = sites.size() - lm.siteCount;
        outRest.outerCompId = outerCompId;
        outRest.hasPolyvalent = hasPolyvalent;
        outRest.hasCanonKey = false;
        outRest.allSitesCanonicalSlot = allSitesCanonicalSlot;
        outRest.mols.resize(restMols);
        outRest.sites.resize(restSites);
        std::uint16_t dstMol = 0;
        std::uint16_t dstSite = 0;
        for (std::uint16_t m = 0; m < static_cast<std::uint16_t>(nM); ++m) {
            if (m == leafMol) continue;
            const auto& om = mols[m];
            outRest.mols[dstMol] = CompactMol{om.typeId, om.compId, dstSite, om.siteCount};
            for (std::uint16_t k = 0; k < om.siteCount; ++k) {
                CompactSite s = sites[om.siteBegin + k];
                s.molIdx = dstMol;
                if (s.bondPartner >= 0) {
                    const std::uint16_t bp = static_cast<std::uint16_t>(s.bondPartner);
                    s.bondPartner = static_cast<std::int32_t>(bp >= leafSiteEnd ? bp - shift : bp);
                }
                outRest.sites[dstSite++] = s;
            }
            ++dstMol;
        }
        const std::size_t nB = bonds.size();
        outRest.bonds.resize(nB);
        for (std::size_t bi = 0; bi < nB; ++bi) {
            const auto& b = bonds[bi];
            const std::uint16_t na = b.siteA >= leafSiteEnd ? static_cast<std::uint16_t>(b.siteA - shift) : b.siteA;
            const std::uint16_t nb = b.siteB >= leafSiteEnd ? static_cast<std::uint16_t>(b.siteB - shift) : b.siteB;
            outRest.bonds[bi] = CompactBond{na, nb};
        }
        outRest.molTypeCounts = molTypeCounts;
        outRest.molTypeMask = molTypeMask;
        if (lm.typeId < outRest.molTypeCounts.size() && outRest.molTypeCounts[lm.typeId] > 0) {
            if (--outRest.molTypeCounts[lm.typeId] == 0) {
                // Recompute mask bit only when a type count drops to zero (handles aliasing mod 64).
                if (numMolTypes <= 64) {
                    outRest.molTypeMask &= ~(std::uint64_t{1} << (lm.typeId & 63U));
                } else {
                    outRest.rebuildMasks(numMolTypes);
                }
            }
        }
        outRest.valid = true;
    }

    // Returns true iff `molIdx` has strictly one incident bond and that bond connects
    // `delLo` and `delHi` (non-polyvalent).
    bool molHasOnlySingleBond(std::uint16_t molIdx,
                              std::uint16_t delLo,
                              std::uint16_t delHi) const noexcept {
        const auto& m = mols[molIdx];
        bool seenEndpoint = false;
        for (std::uint16_t k = 0; k < m.siteCount; ++k) {
            const std::uint16_t sIdx = static_cast<std::uint16_t>(m.siteBegin + k);
            const auto& s = sites[sIdx];
            if (s.bondCount == 0) continue;
            if (s.bondCount != 1) return false;
            if ((sIdx == delLo && s.bondPartner == static_cast<std::int32_t>(delHi)) ||
                (sIdx == delHi && s.bondPartner == static_cast<std::int32_t>(delLo))) {
                seenEndpoint = true;
            } else {
                return false;
            }
        }
        return seenEndpoint;
    }

    // Zero-intermediate-copy detached-leaf split directly from an unmutated species
    // while deleting bond (delLo, delHi) where `leafMol` is isolated by that deletion.
    void splitDetachedLeafDeletingBond(std::uint16_t leafMol,
                                       std::uint16_t delLo,
                                       std::uint16_t delHi,
                                       std::size_t numMolTypes,
                                       CompactSpecies& outLeaf,
                                       CompactSpecies& outRest) const {
        const auto& lm = mols[leafMol];
        const std::uint16_t leafSiteEnd = static_cast<std::uint16_t>(lm.siteBegin + lm.siteCount);
        const std::uint16_t shift = lm.siteCount;
        const std::uint16_t restDelSite =
            (delLo >= lm.siteBegin && delLo < leafSiteEnd) ? delHi : delLo;

        // Build outLeaf (1 molecule, 0 bonds).
        outLeaf.outerCompId = outerCompId;
        outLeaf.hasPolyvalent = false;
        outLeaf.hasCanonKey = false;
        outLeaf.allSitesCanonicalSlot = allSitesCanonicalSlot;
        outLeaf.mols.resize(1);
        outLeaf.mols[0] = CompactMol{lm.typeId, lm.compId, 0, lm.siteCount};
        outLeaf.sites.resize(lm.siteCount);
        for (std::uint16_t k = 0; k < lm.siteCount; ++k) {
            CompactSite s = sites[lm.siteBegin + k];
            s.molIdx = 0;
            s.bondPartner = -1;
            s.bondCount = 0;
            outLeaf.sites[k] = s;
        }
        outLeaf.bonds.clear();
        outLeaf.molTypeCounts.assign(numMolTypes, 0);
        outLeaf.molTypeMask = 0;
        if (lm.typeId < numMolTypes) {
            outLeaf.molTypeCounts[lm.typeId] = 1;
            outLeaf.molTypeMask = (std::uint64_t{1} << (lm.typeId & 63U));
        }
        outLeaf.valid = true;

        // Build outRest (all molecules except leafMol, omitting bond (delLo, delHi)).
        const std::size_t nM = mols.size();
        const std::size_t restMols = nM - 1;
        const std::size_t restSites = sites.size() - lm.siteCount;
        outRest.outerCompId = outerCompId;
        outRest.hasPolyvalent = false;
        outRest.hasCanonKey = false;
        outRest.allSitesCanonicalSlot = allSitesCanonicalSlot;
        outRest.mols.resize(restMols);
        outRest.sites.resize(restSites);
        std::uint16_t dstMol = 0;
        std::uint16_t dstSite = 0;
        for (std::uint16_t m = 0; m < static_cast<std::uint16_t>(nM); ++m) {
            if (m == leafMol) continue;
            const auto& om = mols[m];
            outRest.mols[dstMol] = CompactMol{om.typeId, om.compId, dstSite, om.siteCount};
            for (std::uint16_t k = 0; k < om.siteCount; ++k) {
                const std::uint16_t oldSiteIdx = static_cast<std::uint16_t>(om.siteBegin + k);
                CompactSite s = sites[oldSiteIdx];
                s.molIdx = dstMol;
                if (oldSiteIdx == restDelSite) {
                    s.bondCount = 0;
                    s.bondPartner = -1;
                } else if (s.bondPartner >= 0) {
                    const std::uint16_t bp = static_cast<std::uint16_t>(s.bondPartner);
                    s.bondPartner = static_cast<std::int32_t>(bp >= leafSiteEnd ? bp - shift : bp);
                }
                outRest.sites[dstSite++] = s;
            }
            ++dstMol;
        }
        const std::size_t nB = bonds.size();
        outRest.bonds.resize(nB > 0 ? nB - 1 : 0);
        std::size_t dstBond = 0;
        for (std::size_t bi = 0; bi < nB; ++bi) {
            const auto& b = bonds[bi];
            if (b.siteA == delLo && b.siteB == delHi) continue;
            const std::uint16_t na = b.siteA >= leafSiteEnd ? static_cast<std::uint16_t>(b.siteA - shift) : b.siteA;
            const std::uint16_t nb = b.siteB >= leafSiteEnd ? static_cast<std::uint16_t>(b.siteB - shift) : b.siteB;
            outRest.bonds[dstBond++] = CompactBond{na, nb};
        }
        outRest.bonds.resize(dstBond);
        outRest.molTypeCounts = molTypeCounts;
        outRest.molTypeMask = molTypeMask;
        if (lm.typeId < outRest.molTypeCounts.size() && outRest.molTypeCounts[lm.typeId] > 0) {
            if (--outRest.molTypeCounts[lm.typeId] == 0) {
                if (numMolTypes <= 64) {
                    outRest.molTypeMask &= ~(std::uint64_t{1} << (lm.typeId & 63U));
                } else {
                    outRest.rebuildMasks(numMolTypes);
                }
            }
        }
        outRest.valid = true;
    }

    bool molIsUnbound(std::uint16_t molIdx) const noexcept {
        const auto& m = mols[molIdx];
        for (std::uint16_t k = 0; k < m.siteCount; ++k) {
            if (sites[m.siteBegin + k].bondCount > 0) return false;
        }
        return true;
    }

    // Backwards-compatible wrapper.
    void splitComponents(std::size_t numMolTypes, std::vector<CompactSpecies>& out) const {
        const std::size_t cnt = splitComponentsReuse(numMolTypes, out);
        out.resize(cnt);
    }
};

// Exact canonical structural certificate for a CompactSpecies (when !hasPolyvalent).
// Two non-polyvalent CompactSpecies produce identical CanonKey vectors iff they are
// graph-isomorphic preserving outer compartment, per-molecule compartments, molecule
// types, component names, site states, and exact bond topology.
struct CanonKey {
    std::uint64_t hash = 0;
    std::vector<std::uint32_t> words;

    bool operator==(const CanonKey& other) const noexcept {
        return hash == other.hash && words == other.words;
    }
};

struct CanonKeyHash {
    std::size_t operator()(const CanonKey& k) const noexcept {
        return static_cast<std::size_t>(k.hash);
    }
};

struct CanonScratch {
    std::vector<std::uint16_t> color;
    std::vector<std::uint16_t> molByRank;
    std::vector<std::uint32_t> siteTriples;
    std::vector<std::uint32_t> rawSiteTriples;
    std::vector<std::uint32_t> sortedSiteTriples;
    std::vector<std::uint16_t> adjBegin;
    std::vector<std::uint16_t> adjPartner;
    std::vector<std::uint64_t> adjStaticBits;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> canonBonds;
    std::vector<std::pair<std::uint64_t, std::uint16_t>> hashSigs;
    std::vector<std::uint64_t> edgeBuf;
    std::vector<std::uint16_t> uniqColors;
    std::vector<std::uint16_t> searchColors;
    std::vector<std::uint32_t> bestWords;
    std::vector<std::uint32_t> candWords;
};

namespace detail {

template <typename T>
inline void sortSmall(T* data, std::size_t n) noexcept {
    if (n <= 1) return;
    if (n == 2) {
        if (data[1] < data[0]) std::swap(data[0], data[1]);
        return;
    }
    if (n <= 24) {
        for (std::size_t i = 1; i < n; ++i) {
            T v = data[i];
            std::size_t j = i;
            while (j > 0 && v < data[j - 1]) {
                data[j] = data[j - 1];
                --j;
            }
            data[j] = v;
        }
        return;
    }
    std::sort(data, data + n);
}

inline std::uint64_t mix64(std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline std::uint64_t hashCanonWords(const std::vector<std::uint32_t>& words) noexcept {
    const std::size_t n = words.size();
    const std::uint32_t* p = words.data();
    std::uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<std::uint64_t>(n) * 0x9e3779b97f4a7c15ULL);
    std::size_t i = 0;
    for (; i + 1 < n; i += 2) {
        std::uint64_t v = 0;
        std::memcpy(&v, p + i, sizeof(std::uint64_t));
        h ^= v;
        h *= 0x100000001b3ULL;
    }
    if (i < n) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 0x100000001b3ULL;
    }
    return mix64(h);
}

inline std::uint32_t packSiteTriple(std::uint16_t compNameId,
                                    std::int16_t stateId,
                                    std::uint16_t bondCount) noexcept {
    return (static_cast<std::uint32_t>(compNameId) << 18) |
           (static_cast<std::uint32_t>(static_cast<std::uint16_t>(stateId + 1)) << 6) |
           static_cast<std::uint32_t>(bondCount & 0x3FU);
}

// Emits canonical key using pre-packed site triples; when `hasBest` is true,
// compares lexicographically against `bestWords` on the fly and aborts early
// as soon as a word is strictly greater (skipping remaining molecules and all
// bond packing/sorting). Returns true iff !hasBest or outWords < bestWords.
inline bool emitDiscreteCanonKeyPrepackedPruned(
    const CompactSpecies& sp,
    const std::uint16_t* rankByMol,
    const std::uint32_t* rawSiteTriples,
    const std::uint32_t* sortedSiteTriples,
    CanonScratch& sc,
    const std::vector<std::uint32_t>& bestWords,
    bool hasBest,
    std::vector<std::uint32_t>& outWords) {
    const std::size_t M = sp.mols.size();
    std::array<std::uint16_t, 64> molByRankStack{};
    std::uint16_t* molByRank = molByRankStack.data();
    if (M > molByRankStack.size()) {
        sc.molByRank.resize(M);
        molByRank = sc.molByRank.data();
    }
    for (std::size_t m = 0; m < M; ++m) {
        molByRank[rankByMol[m]] = static_cast<std::uint16_t>(m);
    }

    const std::size_t nBonds = sp.bonds.size();
    const std::size_t needed = 3 + M * 2 + sp.sites.size() + nBonds * 4;
    outWords.resize(needed);
    std::uint32_t* base = outWords.data();
    std::uint32_t* dst = base;
    *dst++ = static_cast<std::uint32_t>(sp.outerCompId + 1);
    *dst++ = static_cast<std::uint32_t>(M);
    *dst++ = static_cast<std::uint32_t>(nBonds);

    // cmpState: 0 = equal to bestWords prefix so far, -1 = strictly less than bestWords.
    // Note header words 0..2 are invariant across all permutations of the same species.
    int cmpState = hasBest ? 0 : -1;
    const std::uint32_t* bestPtr = hasBest ? bestWords.data() : nullptr;

    for (std::size_t r = 0; r < M; ++r) {
        const auto& m = sp.mols[molByRank[r]];
        const std::uint32_t w0 = (static_cast<std::uint32_t>(m.typeId) << 16) |
                                 static_cast<std::uint32_t>(static_cast<std::uint16_t>(m.compId + 1));
        const std::uint32_t w1 = m.siteCount;
        if (cmpState == 0) {
            const std::size_t off = static_cast<std::size_t>(dst - base);
            if (w0 != bestPtr[off]) {
                if (w0 > bestPtr[off]) return false;
                cmpState = -1;
            } else if (w1 != bestPtr[off + 1]) {
                if (w1 > bestPtr[off + 1]) return false;
                cmpState = -1;
            }
        }
        *dst++ = w0;
        *dst++ = w1;
        if (m.siteCount > 0) {
            const std::uint32_t* src = sortedSiteTriples + m.siteBegin;
            if (cmpState == 0) {
                const std::uint32_t* bp = bestPtr + static_cast<std::size_t>(dst - base);
                for (std::uint16_t k = 0; k < m.siteCount; ++k) {
                    if (src[k] != bp[k]) {
                        if (src[k] > bp[k]) return false;
                        cmpState = -1;
                        break;
                    }
                }
            }
            std::memcpy(dst, src, static_cast<std::size_t>(m.siteCount) * sizeof(std::uint32_t));
            dst += m.siteCount;
        }
    }

    if (nBonds == 0) {
        return cmpState < 0;
    }

    std::array<std::pair<std::uint64_t, std::uint64_t>, 32> bondStack;
    std::pair<std::uint64_t, std::uint64_t>* bondBuf = bondStack.data();
    if (nBonds > bondStack.size()) {
        sc.canonBonds.resize(nBonds);
        bondBuf = sc.canonBonds.data();
    }
    bool bondsSorted = true;
    for (std::size_t bi = 0; bi < nBonds; ++bi) {
        const auto& b = sp.bonds[bi];
        const std::uint64_t ea =
            (static_cast<std::uint64_t>(rankByMol[sp.sites[b.siteA].molIdx]) << 32) |
            rawSiteTriples[b.siteA];
        const std::uint64_t eb =
            (static_cast<std::uint64_t>(rankByMol[sp.sites[b.siteB].molIdx]) << 32) |
            rawSiteTriples[b.siteB];
        const std::pair<std::uint64_t, std::uint64_t> entry =
            (ea <= eb) ? std::make_pair(ea, eb) : std::make_pair(eb, ea);
        if (bi > 0 && entry < bondBuf[bi - 1]) bondsSorted = false;
        bondBuf[bi] = entry;
    }
    if (!bondsSorted) {
        sortSmall(bondBuf, nBonds);
    }
    for (std::size_t bi = 0; bi < nBonds; ++bi) {
        const auto& [ea, eb] = bondBuf[bi];
        const std::uint32_t b0 = static_cast<std::uint32_t>(ea >> 32);
        const std::uint32_t b1 = static_cast<std::uint32_t>(ea & 0xFFFFFFFFULL);
        const std::uint32_t b2 = static_cast<std::uint32_t>(eb >> 32);
        const std::uint32_t b3 = static_cast<std::uint32_t>(eb & 0xFFFFFFFFULL);
        if (cmpState == 0) {
            const std::uint32_t* bp = bestPtr + static_cast<std::size_t>(dst - base);
            if (b0 != bp[0]) { if (b0 > bp[0]) return false; cmpState = -1; }
            else if (b1 != bp[1]) { if (b1 > bp[1]) return false; cmpState = -1; }
            else if (b2 != bp[2]) { if (b2 > bp[2]) return false; cmpState = -1; }
            else if (b3 != bp[3]) { if (b3 > bp[3]) return false; cmpState = -1; }
        }
        *dst++ = b0;
        *dst++ = b1;
        *dst++ = b2;
        *dst++ = b3;
    }
    return cmpState < 0;
}

inline void emitDiscreteCanonKeyPrepacked(const CompactSpecies& sp,
                                          const std::uint16_t* rankByMol,
                                          const std::uint32_t* rawSiteTriples,
                                          const std::uint32_t* sortedSiteTriples,
                                          CanonScratch& sc,
                                          std::vector<std::uint32_t>& outWords) {
    static const std::vector<std::uint32_t> kEmpty;
    emitDiscreteCanonKeyPrepackedPruned(
        sp, rankByMol, rawSiteTriples, sortedSiteTriples, sc, kEmpty, false, outWords);
}

inline void emitDiscreteCanonKey(const CompactSpecies& sp,
                                 const std::uint16_t* rankByMol,
                                 CanonScratch& sc,
                                 std::vector<std::uint32_t>& outWords) {
    const std::size_t M = sp.mols.size();
    std::array<std::uint16_t, 64> molByRankStack{};
    std::uint16_t* molByRank = molByRankStack.data();
    if (M > molByRankStack.size()) {
        sc.molByRank.resize(M);
        molByRank = sc.molByRank.data();
    }
    for (std::size_t m = 0; m < M; ++m) {
        molByRank[rankByMol[m]] = static_cast<std::uint16_t>(m);
    }

    const std::size_t nBonds = sp.bonds.size();
    const std::size_t needed = 3 + M * 2 + sp.sites.size() + nBonds * 4;
    outWords.resize(needed);
    std::uint32_t* dst = outWords.data();
    *dst++ = static_cast<std::uint32_t>(sp.outerCompId + 1);
    *dst++ = static_cast<std::uint32_t>(M);
    *dst++ = static_cast<std::uint32_t>(nBonds);

    for (std::size_t r = 0; r < M; ++r) {
        const auto& m = sp.mols[molByRank[r]];
        *dst++ = (static_cast<std::uint32_t>(m.typeId) << 16) |
                 static_cast<std::uint32_t>(static_cast<std::uint16_t>(m.compId + 1));
        *dst++ = m.siteCount;
        std::uint32_t* sStart = dst;
        bool sorted = true;
        std::uint32_t prev = 0;
        for (std::uint16_t k = 0; k < m.siteCount; ++k) {
            const auto& s = sp.sites[m.siteBegin + k];
            const std::uint32_t t = packSiteTriple(s.compNameId, s.stateId, s.bondCount);
            if (k > 0 && t < prev) sorted = false;
            prev = t;
            *dst++ = t;
        }
        if (!sorted) {
            sortSmall(sStart, m.siteCount);
        }
    }

    if (nBonds == 0) return;

    std::array<std::pair<std::uint64_t, std::uint64_t>, 32> bondStack;
    std::pair<std::uint64_t, std::uint64_t>* bondBuf = bondStack.data();
    if (nBonds > bondStack.size()) {
        sc.canonBonds.resize(nBonds);
        bondBuf = sc.canonBonds.data();
    }
    bool bondsSorted = true;
    for (std::size_t bi = 0; bi < nBonds; ++bi) {
        const auto& b = sp.bonds[bi];
        const auto& sa = sp.sites[b.siteA];
        const auto& sb = sp.sites[b.siteB];
        const std::uint64_t ea =
            (static_cast<std::uint64_t>(rankByMol[sa.molIdx]) << 32) |
            packSiteTriple(sa.compNameId, sa.stateId, sa.bondCount);
        const std::uint64_t eb =
            (static_cast<std::uint64_t>(rankByMol[sb.molIdx]) << 32) |
            packSiteTriple(sb.compNameId, sb.stateId, sb.bondCount);
        const std::pair<std::uint64_t, std::uint64_t> entry =
            (ea <= eb) ? std::make_pair(ea, eb) : std::make_pair(eb, ea);
        if (bi > 0 && entry < bondBuf[bi - 1]) bondsSorted = false;
        bondBuf[bi] = entry;
    }
    if (!bondsSorted) {
        sortSmall(bondBuf, nBonds);
    }
    for (std::size_t bi = 0; bi < nBonds; ++bi) {
        const auto& [ea, eb] = bondBuf[bi];
        *dst++ = static_cast<std::uint32_t>(ea >> 32);
        *dst++ = static_cast<std::uint32_t>(ea & 0xFFFFFFFFULL);
        *dst++ = static_cast<std::uint32_t>(eb >> 32);
        *dst++ = static_cast<std::uint32_t>(eb & 0xFFFFFFFFULL);
    }
}

// Register-sorted 64-bit hash 1-WL color refinement over precomputed bound-only CSR
// adjacency, skipping singleton color classes (whose edges cannot split them).
inline std::size_t refineWL1CSR(std::size_t M,
                                const std::uint16_t* adjBegin,
                                const std::uint16_t* adjPartner,
                                const std::uint64_t* adjStaticBits,
                                std::uint16_t* color,
                                std::size_t prevDistinct,
                                CanonScratch& sc) {
    if (prevDistinct == M) return M;

    std::array<std::pair<std::uint64_t, std::uint16_t>, 32> sigStack;
    std::pair<std::uint64_t, std::uint16_t>* sigBuf = sigStack.data();
    if (M > sigStack.size()) {
        sc.hashSigs.resize(M);
        sigBuf = sc.hashSigs.data();
    }

    std::array<std::uint16_t, 64> colorCntStack;
    std::vector<std::uint16_t> colorCntHeap;
    std::uint16_t* colorCnt = colorCntStack.data();
    if (M > colorCntStack.size()) {
        colorCntHeap.resize(M);
        colorCnt = colorCntHeap.data();
    }

    std::array<std::uint64_t, 16> edgeStack;
    for (std::size_t round = 0; round < M; ++round) {
        std::memset(colorCnt, 0, prevDistinct * sizeof(std::uint16_t));
        for (std::size_t mIdx = 0; mIdx < M; ++mIdx) {
            ++colorCnt[color[mIdx]];
        }
        for (std::size_t mIdx = 0; mIdx < M; ++mIdx) {
            const std::uint16_t curC = color[mIdx];
            if (colorCnt[curC] == 1U) {
                // Singleton color class: strictly distinct top-16 bits, skip all edges.
                sigBuf[mIdx] = {static_cast<std::uint64_t>(curC) << 48,
                                static_cast<std::uint16_t>(mIdx)};
                continue;
            }
            const std::uint16_t eStart = adjBegin[mIdx];
            const std::uint16_t eEnd = adjBegin[mIdx + 1];
            const std::size_t eCnt = static_cast<std::size_t>(eEnd - eStart);
            std::uint64_t h = mix64(static_cast<std::uint64_t>(curC) ^ 0x9e3779b97f4a7c15ULL);
            if (eCnt == 1) {
                const std::uint64_t edgeSig =
                    (static_cast<std::uint64_t>(color[adjPartner[eStart]]) << 48) |
                    adjStaticBits[eStart];
                h = mix64(h ^ mix64(edgeSig));
            } else if (eCnt > 1) {
                std::uint64_t* eBuf = edgeStack.data();
                if (eCnt > edgeStack.size()) {
                    sc.edgeBuf.resize(eCnt);
                    eBuf = sc.edgeBuf.data();
                }
                bool eSorted = true;
                std::uint64_t ePrev = 0;
                for (std::size_t ei = 0; ei < eCnt; ++ei) {
                    const std::uint16_t idx = static_cast<std::uint16_t>(eStart + ei);
                    const std::uint64_t edgeSig =
                        (static_cast<std::uint64_t>(color[adjPartner[idx]]) << 48) |
                        adjStaticBits[idx];
                    if (ei > 0 && edgeSig < ePrev) eSorted = false;
                    ePrev = edgeSig;
                    eBuf[ei] = edgeSig;
                }
                if (!eSorted) {
                    sortSmall(eBuf, eCnt);
                }
                for (std::size_t ei = 0; ei < eCnt; ++ei) {
                    h = mix64(h ^ mix64(eBuf[ei]));
                }
            }
            // Keep curC in top 16 bits so refinement strictly subdivides each cell
            // and can never collide with a singleton color class.
            const std::uint64_t key =
                (static_cast<std::uint64_t>(curC) << 48) | (h & 0x0000FFFFFFFFFFFFULL);
            sigBuf[mIdx] = {key, static_cast<std::uint16_t>(mIdx)};
        }
        sortSmall(sigBuf, M);
        std::uint16_t nextColor = 0;
        color[sigBuf[0].second] = 0;
        for (std::size_t i = 1; i < M; ++i) {
            if (sigBuf[i].first != sigBuf[i - 1].first) ++nextColor;
            color[sigBuf[i].second] = nextColor;
        }
        const std::size_t distinct = static_cast<std::size_t>(nextColor) + 1;
        if (distinct == M || distinct == prevDistinct) return distinct;
        prevDistinct = distinct;
    }
    return prevDistinct;
}

inline std::uint64_t hashMolIntrinsicFromSorted(const CompactMol& m,
                                                const std::uint32_t* sortedTriples) noexcept {
    std::uint64_t h = mix64((static_cast<std::uint64_t>(m.typeId) << 32) |
                            (static_cast<std::uint64_t>(static_cast<std::uint16_t>(m.compId + 1)) << 16) |
                            m.siteCount);
    for (std::uint16_t k = 0; k < m.siteCount; ++k) {
        h = mix64(h ^ static_cast<std::uint64_t>(sortedTriples[k]));
    }
    return h;
}

inline bool computeExactCanonKey(const CompactSpecies& sp,
                                 CanonKey& out,
                                 CanonScratch& sc,
                                 std::size_t maxSymmetryLeaves = 0) {
    if (!sp.valid || sp.hasPolyvalent || sp.mols.empty()) return false;
    const std::size_t M = sp.mols.size();
    if (M == 1) {
        const auto& m = sp.mols[0];
        const std::size_t needed = 5 + m.siteCount;
        out.words.resize(needed);
        std::uint32_t* dst = out.words.data();
        dst[0] = static_cast<std::uint32_t>(sp.outerCompId + 1);
        dst[1] = 1U;
        dst[2] = 0U;
        dst[3] = (static_cast<std::uint32_t>(m.typeId) << 16) |
                 static_cast<std::uint32_t>(static_cast<std::uint16_t>(m.compId + 1));
        dst[4] = m.siteCount;
        bool sorted = true;
        std::uint32_t prev = 0;
        for (std::uint16_t k = 0; k < m.siteCount; ++k) {
            const auto& s = sp.sites[m.siteBegin + k];
            const std::uint32_t t = packSiteTriple(s.compNameId, s.stateId, s.bondCount);
            if (k > 0 && t < prev) sorted = false;
            prev = t;
            dst[5 + k] = t;
        }
        if (!sorted) {
            sortSmall(dst + 5, m.siteCount);
        }
        out.hash = hashCanonWords(out.words);
        return true;
    }

    if (M == 2) {
        const auto& m0 = sp.mols[0];
        const auto& m1 = sp.mols[1];
        if (m0.typeId != m1.typeId || m0.compId != m1.compId) {
            const bool m0First = (m0.typeId != m1.typeId) ? (m0.typeId < m1.typeId)
                                                          : (m0.compId < m1.compId);
            const std::array<std::uint16_t, 2> rank =
                m0First ? std::array<std::uint16_t, 2>{0, 1}
                        : std::array<std::uint16_t, 2>{1, 0};
            emitDiscreteCanonKey(sp, rank.data(), sc, out.words);
            out.hash = hashCanonWords(out.words);
            return true;
        }
    }

    // Fast paths for M >= 3 when all molecule typeIds < 64:
    //  (a) allDistinctTypes (dupTypes == 0): typeId alone defines a unique
    //      isomorphism-invariant canonical rank.
    //  (b) singleton-anchored degree-1 leaves (dupTypes != 0, M <= 64): every
    //      repeated-type molecule has siteCount == 1 bonded to a unique-type
    //      hub molecule; 1-hop edge signature distinguishes all leaves in O(M)
    //      without intrinsic hashing, CSR construction, or WL-1 refinement.
    if (M >= 3) {
        std::uint64_t seenTypes = 0;
        std::uint64_t dupTypes = 0;
        bool allSmallTypes = true;
        for (std::size_t m = 0; m < M; ++m) {
            const std::uint16_t tid = sp.mols[m].typeId;
            if (tid >= 64U) {
                allSmallTypes = false;
                break;
            }
            const std::uint64_t bit = std::uint64_t{1} << tid;
            dupTypes |= (seenTypes & bit);
            seenTypes |= bit;
        }
        if (allSmallTypes && dupTypes == 0ULL) {
            std::array<std::uint32_t, 64> typeMolStack;
            std::uint32_t* typeMol = typeMolStack.data();
            // M <= 64 is guaranteed because allDistinctTypes implies M <= 64 distinct bits.
            for (std::size_t m = 0; m < M; ++m) {
                typeMol[m] = (static_cast<std::uint32_t>(sp.mols[m].typeId) << 16) |
                             static_cast<std::uint32_t>(m);
            }
            sortSmall(typeMol, M);
            std::array<std::uint16_t, 64> rankByMol{};
            for (std::size_t r = 0; r < M; ++r) {
                rankByMol[typeMol[r] & 0xFFFFU] = static_cast<std::uint16_t>(r);
            }
            emitDiscreteCanonKey(sp, rankByMol.data(), sc, out.words);
            out.hash = hashCanonWords(out.words);
            return true;
        }
        if (allSmallTypes && M <= 64U) {
            // Check if every repeated-type molecule is a single-site leaf bonded
            // to a singleton-type molecule; build a single register-sorted 64-bit
            // isomorphism-invariant key per molecule:
            //   [63..58] m.typeId (6 bits)
            //   [57..6]  52-bit 1-hop edge+comp signature (0 for singleton-type)
            //   [5..0]   molIdx (stripped before uniqueness check)
            bool allAnchoredLeaves = true;
            std::array<std::uint64_t, 64> leafKeys;
            for (std::size_t m = 0; m < M; ++m) {
                const auto& mol = sp.mols[m];
                const std::uint64_t bit = std::uint64_t{1} << mol.typeId;
                if ((dupTypes & bit) == 0ULL) {
                    leafKeys[m] = (static_cast<std::uint64_t>(mol.typeId) << 58) |
                                  static_cast<std::uint64_t>(m);
                    continue;
                }
                if (mol.siteCount != 1U) {
                    allAnchoredLeaves = false;
                    break;
                }
                const auto& s = sp.sites[mol.siteBegin];
                if (s.bondPartner < 0) {
                    allAnchoredLeaves = false;
                    break;
                }
                const auto& ps = sp.sites[static_cast<std::size_t>(s.bondPartner)];
                const auto& pmol = sp.mols[ps.molIdx];
                if ((dupTypes & (std::uint64_t{1} << pmol.typeId)) != 0ULL ||
                    mol.compId >= 255 || ps.compNameId >= 1024U ||
                    ps.stateId >= 255 || s.stateId >= 255 || s.compNameId >= 1024U) {
                    allAnchoredLeaves = false;
                    break;
                }
                // Strictly injective 52-bit edge+state+compartment signature:
                // compId(8) + pmol.typeId(6) + ps.compNameId(10) + ps.stateId(8) +
                // s.compNameId(10) + s.stateId(8) = 50 bits <= 52 bits!
                const std::uint64_t sig =
                    (static_cast<std::uint64_t>(static_cast<std::uint8_t>(mol.compId + 1)) << 42) |
                    (static_cast<std::uint64_t>(pmol.typeId) << 36) |
                    (static_cast<std::uint64_t>(ps.compNameId) << 26) |
                    (static_cast<std::uint64_t>(static_cast<std::uint8_t>(ps.stateId + 1)) << 18) |
                    (static_cast<std::uint64_t>(s.compNameId) << 8) |
                    static_cast<std::uint64_t>(static_cast<std::uint8_t>(s.stateId + 1));
                leafKeys[m] = (static_cast<std::uint64_t>(mol.typeId) << 58) |
                              (sig << 6) |
                              static_cast<std::uint64_t>(m);
            }
            if (allAnchoredLeaves) {
                sortSmall(leafKeys.data(), M);
                bool allUnique = true;
                for (std::size_t i = 1; i < M; ++i) {
                    if ((leafKeys[i] >> 6) == (leafKeys[i - 1] >> 6)) {
                        allUnique = false;
                        break;
                    }
                }
                if (allUnique) {
                    std::array<std::uint16_t, 64> rankByMol{};
                    for (std::size_t r = 0; r < M; ++r) {
                        rankByMol[leafKeys[r] & 0x3FU] = static_cast<std::uint16_t>(r);
                    }
                    emitDiscreteCanonKey(sp, rankByMol.data(), sc, out.words);
                    out.hash = hashCanonWords(out.words);
                    return true;
                }
            }
        }
    }

    // Pre-pack all site triples and sort each molecule's slice ONCE so intrinsic
    // hashing and every emitDiscreteCanonKey leaf reuse them with zero re-packing.
    const std::size_t totalSites = sp.sites.size();
    std::array<std::uint32_t, 128> rawTriplesStack;
    std::array<std::uint32_t, 128> sortedTriplesStack;
    std::uint32_t* rawTriples = rawTriplesStack.data();
    std::uint32_t* sortedTriples = sortedTriplesStack.data();
    if (totalSites > rawTriplesStack.size()) {
        sc.rawSiteTriples.resize(totalSites);
        sc.sortedSiteTriples.resize(totalSites);
        rawTriples = sc.rawSiteTriples.data();
        sortedTriples = sc.sortedSiteTriples.data();
    }
    for (std::size_t mIdx = 0; mIdx < M; ++mIdx) {
        const auto& m = sp.mols[mIdx];
        const std::uint16_t sb = m.siteBegin;
        const std::uint16_t scnt = m.siteCount;
        bool sorted = true;
        std::uint32_t prev = 0;
        for (std::uint16_t k = 0; k < scnt; ++k) {
            const auto& s = sp.sites[sb + k];
            const std::uint32_t t = packSiteTriple(s.compNameId, s.stateId, s.bondCount);
            rawTriples[sb + k] = t;
            sortedTriples[sb + k] = t;
            if (k > 0 && t < prev) sorted = false;
            prev = t;
        }
        if (!sorted) {
            sortSmall(sortedTriples + sb, scnt);
        }
    }

    if (M == 2) {
        const std::uint64_t h0 = hashMolIntrinsicFromSorted(sp.mols[0], sortedTriples + sp.mols[0].siteBegin);
        const std::uint64_t h1 = hashMolIntrinsicFromSorted(sp.mols[1], sortedTriples + sp.mols[1].siteBegin);
        if (h0 != h1) {
            const std::array<std::uint16_t, 2> rank =
                (h0 < h1) ? std::array<std::uint16_t, 2>{0, 1}
                          : std::array<std::uint16_t, 2>{1, 0};
            emitDiscreteCanonKeyPrepacked(sp, rank.data(), rawTriples, sortedTriples, sc, out.words);
            out.hash = hashCanonWords(out.words);
            return true;
        }
        if (maxSymmetryLeaves == 0) return false;
        const std::array<std::uint16_t, 2> r01{0, 1};
        const std::array<std::uint16_t, 2> r10{1, 0};
        emitDiscreteCanonKeyPrepacked(sp, r01.data(), rawTriples, sortedTriples, sc, out.words);
        emitDiscreteCanonKeyPrepacked(sp, r10.data(), rawTriples, sortedTriples, sc, sc.candWords);
        if (sc.candWords < out.words) out.words.swap(sc.candWords);
        out.hash = hashCanonWords(out.words);
        return true;
    }

    std::array<std::pair<std::uint64_t, std::uint16_t>, 32> sigStack;
    std::pair<std::uint64_t, std::uint16_t>* sigBuf = sigStack.data();
    if (M > sigStack.size()) {
        sc.hashSigs.resize(M);
        sigBuf = sc.hashSigs.data();
    }
    for (std::size_t mIdx = 0; mIdx < M; ++mIdx) {
        sigBuf[mIdx] = {
            hashMolIntrinsicFromSorted(sp.mols[mIdx], sortedTriples + sp.mols[mIdx].siteBegin),
            static_cast<std::uint16_t>(mIdx)};
    }
    sortSmall(sigBuf, M);

    std::array<std::uint16_t, 512> searchStack;
    const std::size_t totalColorSlots = (M + 1) * M;
    std::uint16_t* searchBuf = searchStack.data();
    if (totalColorSlots > searchStack.size()) {
        sc.searchColors.resize(totalColorSlots);
        searchBuf = sc.searchColors.data();
    }
    std::uint16_t* rootColor = searchBuf;
    std::uint16_t nextColor = 0;
    rootColor[sigBuf[0].second] = 0;
    for (std::size_t i = 1; i < M; ++i) {
        if (sigBuf[i].first != sigBuf[i - 1].first) ++nextColor;
        rootColor[sigBuf[i].second] = nextColor;
    }
    const std::size_t initDistinct = static_cast<std::size_t>(nextColor) + 1;
    if (initDistinct == M) {
        emitDiscreteCanonKeyPrepacked(sp, rootColor, rawTriples, sortedTriples, sc, out.words);
        out.hash = hashCanonWords(out.words);
        return true;
    }

    // Build compact bound-only CSR adjacency directly from sp.bonds (touching
    // only bound sites instead of scanning all unbound sites across M molecules).
    const std::size_t nBonds = sp.bonds.size();
    const std::size_t maxAdjEdges = nBonds * 2;
    std::array<std::uint16_t, 65> adjBeginStack;
    std::array<std::uint16_t, 64> adjCursorStack;
    std::array<std::uint16_t, 128> adjPartnerStack;
    std::array<std::uint64_t, 128> adjStaticStack;
    std::uint16_t* adjBegin = adjBeginStack.data();
    std::uint16_t* adjCursor = adjCursorStack.data();
    std::uint16_t* adjPartner = adjPartnerStack.data();
    std::uint64_t* adjStaticBits = adjStaticStack.data();
    std::vector<std::uint16_t> adjCursorHeap;
    if (M + 1 > adjBeginStack.size()) {
        sc.adjBegin.resize(M + 1);
        adjBegin = sc.adjBegin.data();
        adjCursorHeap.resize(M);
        adjCursor = adjCursorHeap.data();
    }
    if (maxAdjEdges > adjPartnerStack.size()) {
        sc.adjPartner.resize(maxAdjEdges);
        sc.adjStaticBits.resize(maxAdjEdges);
        adjPartner = sc.adjPartner.data();
        adjStaticBits = sc.adjStaticBits.data();
    }
    std::memset(adjBegin, 0, (M + 1) * sizeof(std::uint16_t));
    for (std::size_t bi = 0; bi < nBonds; ++bi) {
        const auto& b = sp.bonds[bi];
        ++adjBegin[sp.sites[b.siteA].molIdx + 1];
        ++adjBegin[sp.sites[b.siteB].molIdx + 1];
    }
    for (std::size_t mIdx = 0; mIdx < M; ++mIdx) {
        adjBegin[mIdx + 1] = static_cast<std::uint16_t>(adjBegin[mIdx + 1] + adjBegin[mIdx]);
        adjCursor[mIdx] = adjBegin[mIdx];
    }
    for (std::size_t bi = 0; bi < nBonds; ++bi) {
        const auto& b = sp.bonds[bi];
        const auto& sa = sp.sites[b.siteA];
        const auto& sb = sp.sites[b.siteB];
        const std::uint16_t posA = adjCursor[sa.molIdx]++;
        adjPartner[posA] = sb.molIdx;
        adjStaticBits[posA] =
            (static_cast<std::uint64_t>(sa.compNameId) << 32) |
            (static_cast<std::uint64_t>(static_cast<std::uint16_t>(sa.stateId + 1)) << 20) |
            (static_cast<std::uint64_t>(sb.compNameId) << 10) |
            static_cast<std::uint64_t>(static_cast<std::uint16_t>(sb.stateId + 1));
        const std::uint16_t posB = adjCursor[sb.molIdx]++;
        adjPartner[posB] = sa.molIdx;
        adjStaticBits[posB] =
            (static_cast<std::uint64_t>(sb.compNameId) << 32) |
            (static_cast<std::uint64_t>(static_cast<std::uint16_t>(sb.stateId + 1)) << 20) |
            (static_cast<std::uint64_t>(sa.compNameId) << 10) |
            static_cast<std::uint64_t>(static_cast<std::uint16_t>(sa.stateId + 1));
    }

    const std::size_t distinct =
        refineWL1CSR(M, adjBegin, adjPartner, adjStaticBits, rootColor, initDistinct, sc);
    if (distinct == M) {
        emitDiscreteCanonKeyPrepacked(sp, rootColor, rawTriples, sortedTriples, sc, out.words);
        out.hash = hashCanonWords(out.words);
        return true;
    }

    if (maxSymmetryLeaves == 0) return false;

    bool hasBest = false;
    bool budgetExceeded = false;
    std::size_t leaves = 0;
    sc.bestWords.clear();

    auto search = [&](auto&& self, std::size_t depth, std::size_t curDistinct) -> void {
        if (budgetExceeded) return;
        const std::uint16_t* curColor = searchBuf + depth * M;
        if (curDistinct == M) {
            if (++leaves > maxSymmetryLeaves) {
                budgetExceeded = true;
                return;
            }
            if (emitDiscreteCanonKeyPrepackedPruned(
                    sp, curColor, rawTriples, sortedTriples, sc,
                    sc.bestWords, hasBest, sc.candWords)) {
                sc.bestWords.swap(sc.candWords);
                hasBest = true;
            }
            return;
        }
        std::array<std::uint16_t, 64> cntStack{};
        std::vector<std::uint16_t> cntHeap;
        std::uint16_t* counts = cntStack.data();
        if (curDistinct > cntStack.size()) {
            cntHeap.assign(curDistinct, 0);
            counts = cntHeap.data();
        }
        for (std::size_t u = 0; u < M; ++u) ++counts[curColor[u]];
        std::uint16_t targetColor = 0;
        std::uint16_t minCellSize = static_cast<std::uint16_t>(M + 1);
        for (std::uint16_t c = 0; c < static_cast<std::uint16_t>(curDistinct); ++c) {
            if (counts[c] > 1 && counts[c] < minCellSize) {
                minCellSize = counts[c];
                targetColor = c;
            }
        }
        std::uint16_t* next = searchBuf + (depth + 1) * M;
        for (std::size_t v = 0; v < M; ++v) {
            if (curColor[v] != targetColor) continue;
            for (std::size_t u = 0; u < M; ++u) {
                const std::uint16_t cu = curColor[u];
                if (cu > targetColor) {
                    next[u] = static_cast<std::uint16_t>(cu + 1);
                } else if (cu == targetColor && u != v) {
                    next[u] = static_cast<std::uint16_t>(targetColor + 1);
                } else {
                    next[u] = cu;
                }
            }
            const std::size_t nextDistinct = refineWL1CSR(
                M, adjBegin, adjPartner, adjStaticBits, next, curDistinct + 1, sc);
            self(self, depth + 1, nextDistinct);
            if (budgetExceeded) return;
        }
    };

    search(search, 0, distinct);
    if (budgetExceeded || !hasBest) return false;
    out.words.swap(sc.bestWords);
    out.hash = hashCanonWords(out.words);
    return true;
}

} // namespace detail

// Flat open-addressed hash table storing canonical keys in a single contiguous
// uint32_t arena (zero per-entry heap allocations, single cache-line probe).
class FlatCanonTable {
public:
    FlatCanonTable() { rehash(256); }

    static std::uint32_t foldHash32(std::uint64_t h) noexcept {
        return static_cast<std::uint32_t>(h ^ (h >> 32));
    }

    std::optional<std::size_t> find(const CanonKey& key) const noexcept {
        if (key.words.empty()) return std::nullopt;
        const std::size_t mask = slots_.size() - 1;
        const std::uint32_t h32 = foldHash32(key.hash);
        std::size_t pos = static_cast<std::size_t>(h32) & mask;
        const std::uint16_t klen = static_cast<std::uint16_t>(key.words.size());
        while (true) {
            const auto& s = slots_[pos];
            if (s.len == 0) return std::nullopt;
            if (s.hash32 == h32 && s.len == klen &&
                std::memcmp(arena_.data() + s.offset, key.words.data(),
                            static_cast<std::size_t>(klen) * sizeof(std::uint32_t)) == 0) {
                return static_cast<std::size_t>(s.speciesIdx);
            }
            pos = (pos + 1) & mask;
        }
    }

    void emplace(const CanonKey& key, std::size_t speciesIdx) {
        if (key.words.empty() || key.words.size() > 65535U) return;
        if ((count_ + 1) * 10 >= slots_.size() * 7) {
            rehash(slots_.size() * 2);
        }
        const std::size_t mask = slots_.size() - 1;
        const std::uint32_t h32 = foldHash32(key.hash);
        std::size_t pos = static_cast<std::size_t>(h32) & mask;
        const std::uint16_t klen = static_cast<std::uint16_t>(key.words.size());
        while (true) {
            auto& s = slots_[pos];
            if (s.len == 0) {
                const std::uint32_t off = static_cast<std::uint32_t>(arena_.size());
                arena_.insert(arena_.end(), key.words.begin(), key.words.end());
                s.hash32 = h32;
                s.offset = off;
                s.speciesIdx = static_cast<std::uint32_t>(speciesIdx);
                s.len = klen;
                ++count_;
                return;
            }
            if (s.hash32 == h32 && s.len == klen &&
                std::memcmp(arena_.data() + s.offset, key.words.data(),
                            static_cast<std::size_t>(klen) * sizeof(std::uint32_t)) == 0) {
                return;  // already present
            }
            pos = (pos + 1) & mask;
        }
    }

private:
    // 16-byte slot (4 slots per 64-byte cache line; 32-bit folded hash tag + exact memcmp).
    struct Slot {
        std::uint32_t hash32 = 0;
        std::uint32_t offset = 0;
        std::uint32_t speciesIdx = 0;
        std::uint16_t len = 0;
    };

    void rehash(std::size_t newCap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(newCap, Slot{});
        const std::size_t mask = newCap - 1;
        for (const auto& s : old) {
            if (s.len == 0) continue;
            std::size_t pos = static_cast<std::size_t>(s.hash32) & mask;
            while (slots_[pos].len != 0) pos = (pos + 1) & mask;
            slots_[pos] = s;
        }
    }

    std::vector<Slot> slots_;
    std::vector<std::uint32_t> arena_;
    std::size_t count_ = 0;
};

// Shared across all NetworkRulePlans within a single NetworkGenerator::generateNative()
// run so each species is ingested and indexed once instead of per-rule.
class CompiledSpeciesIndex {
public:
    CompiledSpeciesIndex(const compile::CompiledModel& model,
                         compile::BNGcoreLoweringContext& loweringContext,
                         std::size_t maxSymmetryLeaves = 32)
        : schema_(model, loweringContext),
          maxSymmetryLeaves_(maxSymmetryLeaves),
          byMolType_(schema_.molTypes.size()),
          byFeature_(schema_.featureTable.totalFeatures),
          featStamp_(schema_.featureTable.totalFeatures, 0) {}

    const CompiledModelSchema& schema() const noexcept { return schema_; }
    std::size_t maxSymmetryLeaves() const noexcept { return maxSymmetryLeaves_; }
    CanonScratch& scratch() noexcept { return canonScratch_; }

    template <typename SpeciesListT>
    void sync(const SpeciesListT& speciesList, std::size_t upTo) {
        const std::size_t target = std::min(upTo, speciesList.size());
        if (synced_ >= target) return;
        if (species_.size() < target) species_.resize(target);
        for (std::size_t i = synced_; i < target; ++i) {
            if (!species_[i].valid) {
                const auto& sp = speciesList.get(i);
                if (species_[i].ingest(sp.getSpeciesGraph().getGraph(),
                                       sp.getCompartment(), schema_)) {
                    ++validCompactCount_;
                    if (detail::computeExactCanonKey(species_[i], syncKey_, canonScratch_,
                                                     maxSymmetryLeaves_)) {
                        byCanonKey_.emplace(syncKey_, i);
                        if (!species_[i].hasCanonKey) {
                            species_[i].hasCanonKey = true;
                            ++canonIndexedCount_;
                        }
                    }
                }
            }
            if (species_[i].valid) {
                indexPostings(i, species_[i]);
            }
        }
        synced_ = target;
    }

    std::optional<std::size_t> findByCanonKey(const CanonKey& key) const noexcept {
        return byCanonKey_.find(key);
    }

    // True iff every species in [0, speciesListSize) has been ingested as a valid
    // CompactSpecies and had computeExactCanonKey attempted with maxSymmetryLeaves_.
    // Because computeExactCanonKey's success/failure and output are strictly
    // isomorphism-invariant, any candidate with hasCanonKey == true that misses
    // byCanonKey_ is guaranteed unique when allSpeciesCompactValid() holds.
    bool allSpeciesCompactValid(std::size_t speciesListSize) const noexcept {
        return synced_ == speciesListSize && validCompactCount_ == speciesListSize;
    }

    void registerSpecies(std::size_t idx,
                         const CompactSpecies& cs,
                         const CanonKey& key,
                         bool hasKey) {
        if (!cs.valid) return;
        if (idx >= species_.size()) {
            species_.resize(idx + 1);
        }
        if (!species_[idx].valid) {
            species_[idx] = cs;
            species_[idx].hasCanonKey = false;
            ++validCompactCount_;
        }
        if (hasKey) {
            byCanonKey_.emplace(key, idx);
            if (!species_[idx].hasCanonKey) {
                species_[idx].hasCanonKey = true;
                ++canonIndexedCount_;
            }
        }
        // Keep posting lists strictly ordered by idx by only appending when synced_ advances.
        while (synced_ < species_.size() && species_[synced_].valid) {
            indexPostings(synced_, species_[synced_]);
            ++synced_;
        }
    }

    const std::vector<std::size_t>& postingByMolType(std::uint16_t mt) const noexcept {
        return byMolType_[mt];
    }

    const std::vector<std::size_t>& postingByFeature(std::uint32_t featId) const noexcept {
        return byFeature_[featId];
    }

    const CompactSpecies& get(std::size_t idx) const noexcept {
        return species_[idx];
    }

    CompactSpecies& mutableGet(std::size_t idx) noexcept {
        return species_[idx];
    }

    std::size_t size() const noexcept { return synced_; }

private:
    void indexPostings(std::size_t spIdx, const CompactSpecies& cs) {
        for (std::size_t mt = 0; mt < cs.molTypeCounts.size(); ++mt) {
            if (cs.molTypeCounts[mt] > 0) {
                byMolType_[mt].push_back(spIdx);
            }
        }
        ++curStamp_;
        const auto& ft = schema_.featureTable;
        for (const auto& m : cs.mols) {
            for (std::uint16_t k = 0; k < m.siteCount; ++k) {
                const auto& s = cs.sites[m.siteBegin + k];
                const std::uint8_t bBit = s.bondCount > 0 ? 1U : 0U;
                const std::uint32_t fAny = ft.featureId(m.typeId, s.compNameId, -1, bBit);
                if (featStamp_[fAny] != curStamp_) {
                    featStamp_[fAny] = curStamp_;
                    byFeature_[fAny].push_back(spIdx);
                }
                if (s.stateId >= 0) {
                    const std::uint32_t fExact =
                        ft.featureId(m.typeId, s.compNameId, s.stateId, bBit);
                    if (featStamp_[fExact] != curStamp_) {
                        featStamp_[fExact] = curStamp_;
                        byFeature_[fExact].push_back(spIdx);
                    }
                }
            }
        }
    }

    CompiledModelSchema schema_;
    std::size_t maxSymmetryLeaves_ = 32;
    std::vector<CompactSpecies> species_;
    FlatCanonTable byCanonKey_;
    std::vector<std::vector<std::size_t>> byMolType_;
    std::vector<std::vector<std::size_t>> byFeature_;
    std::vector<std::uint32_t> featStamp_;
    std::uint32_t curStamp_ = 0;
    CanonScratch canonScratch_;
    CanonKey syncKey_;
    std::size_t synced_ = 0;
    std::size_t validCompactCount_ = 0;
    std::size_t canonIndexedCount_ = 0;
};

} // namespace bng::engine
