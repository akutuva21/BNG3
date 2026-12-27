#ifndef BNGCORE_ULLMANN_HPP_
#define BNGCORE_ULLMANN_HPP_

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "BNGcore.hpp"

namespace BNGcore
{

    /////////////////
    // UllmannBase //
    /////////////////
    
    class UllmannBase
    {   
        public:
            // structors
            explicit UllmannBase ( const PatternGraph & _Ga );
            UllmannBase  ( const PatternGraph & _Ga, const PatternGraph & _Gb );
            virtual ~UllmannBase ( );
          
            virtual size_t  find_mappings ( List <Map> & ) { return 0; };

            const node_container_t & pattern_nodes ( ) const { return rowOrder; }

        protected:
            void  build_ga_metadata ( );
            void  build_ga_adjacency ( );

            // Ga is the subgraph, Gb is the target graph (may be reset across calls)
            const PatternGraph &  Ga;
            const PatternGraph *  Gb_ptr = nullptr;
            // number of nodes in each graph
            const size_t   pa;
            size_t         pb = 0;
            size_t         nWords = 0;

            // Deterministic row order for the M matrix: direct reference to Ga's
            // node vector (insertion order, independent of heap addresses / ASLR).
            const node_container_t & rowOrder;

            // Precomputed Ga row metadata (computed once per pattern, reused across targets)
            std::vector< size_t >                row_in_deg;
            std::vector< size_t >                row_req_out_deg;
            std::vector< const NodeType * >      row_type;
            std::vector< uint64_t >              row_type_hash;
            std::vector< const StateType * >     row_state_type;
            std::vector< const LabelState * >    row_label_state;
            // 0 = general, 1 = trivial (NullState/wildcard, no comp/anyBond), 2 = concrete LabelState
            std::vector< uint8_t >               row_match_kind;
            std::vector< size_t >                row_eval_order;
            struct TypeDemand {
                uint64_t type_hash;
                uint32_t min_count;
                uint32_t min_mol_count;
                bool     is_bond;
            };
            std::vector< TypeDemand >            type_demands;
            std::vector< uint32_t >              row_demand_idx;
            std::vector< int32_t >               row_m0_clone_of;
            std::vector< uint16_t >              row_max_bond_out_;
            std::vector< uint8_t >               row_role_req_;
            bool                                 has_bng_filters_ = false;
            uint32_t                             min_target_nodes = 0;
            bool                                 ga_meta_built = false;

            // Precomputed Ga adjacency in dense flat CSR [0..pa-1]
            std::vector< uint32_t >              ga_out_off;
            std::vector< uint32_t >              ga_out_nbrs;
            std::vector< uint32_t >              ga_in_off;
            std::vector< uint32_t >              ga_in_nbrs;
            // Precomputed per-row bond predicates and mandatory sibling bond rows (flat CSR)
            std::vector< uint8_t >               row_wildcard_bond;
            std::vector< uint32_t >              sib_off;
            std::vector< uint32_t >              sib_nbrs;
            std::vector< uint64_t >              ga_nbr_mask;
            std::vector< uint16_t >              ga_total_deg;
            // Precomputed connected pointer-walk plan (cached per seed row)
            struct WalkPlan {
                uint32_t seed = UINT32_MAX;
                uint32_t ord[64];
                uint32_t parent[64];
                uint8_t  parent_is_out[64]; // 1: parent -> ord[d], 0: ord[d] -> parent
                uint32_t extra_out_off[65];
                uint32_t extra_in_off[65];
                uint32_t same_type_off[65];
                std::vector<uint32_t> extra_out_nbr;
                std::vector<uint32_t> extra_in_nbr;
                std::vector<uint32_t> same_type_prev;
            };
            WalkPlan                             walk_plan;
            bool                                 ga_is_connected = false;
            bool                                 ga_is_tree = false;
            bool                                 ga_has_dup_sites = false;
            bool                                 ga_has_siblings = false;
            bool                                 ga_has_self_loop = false;
            bool                                 ga_adj_built = false;
            bool                                 ga_has_edges = false;

            // Reusable working buffers across reset_target() calls
            struct TrailEntry { uint32_t idx; uint64_t val; };
            std::vector< uint64_t >              M_bits;
            std::vector< TrailEntry >            undo_trail;
            const uint64_t *                     gb_out_bits_ptr = nullptr;
            const uint64_t *                     gb_in_bits_ptr = nullptr;
            std::vector< Node * >                cur_map;
            std::vector< uint32_t >              cur_b_idx;
            std::vector< uint64_t >              used_bits;
            std::vector< uint8_t >               dirty_rows;
    };

    //////////////////
    // UllmannSGIso //
    //////////////////

    // Subgraph Isomorphism using Ullmann's 1976 method (bit-parallel refinement)
    class UllmannSGIso : public UllmannBase
    {
        public:
            // structors
            explicit UllmannSGIso ( const PatternGraph & Ga ) : UllmannBase ( Ga ) {};
            UllmannSGIso  ( const PatternGraph & Ga, const PatternGraph & Gb ) : UllmannBase ( Ga, Gb ) {};
            virtual ~UllmannSGIso ( ) {};

            // Reuse this matcher (and its precomputed Ga metadata/adjacency and
            // working buffers) on a new target graph Gb. Clears node constraints.
            void reset_target ( const PatternGraph & newGb );

            // Constrain `pattern_node` (in Ga) to map only to `target_node` (in Gb).
            // Cleared automatically by reset_target() or clear_constraints().
            void constrain_node ( const Node * pattern_node, const Node * target_node );
            void clear_constraints ( ) { constraints_.clear(); };

            // find subgraph isomorphisms
            virtual size_t  find_maps ( List <Map> & maps );
            // Find the first subgraph isomorphism accepted by `accept`.
            // Stops immediately once `accept` returns true.
            bool find_first_map ( const std::function<bool(const Map&)> & accept );

            // Zero-Map-allocation visitor: invokes `visitor(cur_map, pa)` where
            // `cur_map[i]` is the target Node* matched to `pattern_nodes()[i]`.
            // Returning false from `visitor` stops the search immediately.
            // Returns the number of matches visited.
            size_t for_each_match ( const std::function<bool(Node * const *, size_t)> & visitor );

            // Materialize the current match (valid inside a `for_each_match` callback).
            Map materialize_map ( ) const;

            // Set maximum number of maps to find (0 = unlimited). Stops early once limit reached.
            void set_max_maps ( size_t max ) { max_maps_ = max; };

            // Zero-callback fast paths: count all matches or test existence without std::function overhead.
            size_t count_matches ( );
            bool   has_match ( );

            // Opt-in per-row max bond out-degree cap & molecule/non-molecule role filter pushed
            // directly into build_M0() for BioNetGen semantic matching. Zero effect when unset.
            void set_bng_exact_filters ( std::vector<uint16_t> max_bond_out,
                                         std::vector<uint8_t>  role_req ) {
                row_max_bond_out_ = std::move( max_bond_out );
                row_role_req_ = std::move( role_req );
                has_bng_filters_ = (row_max_bond_out_.size() == pa && row_role_req_.size() == pa);
                // Recompute M0 clone sharing lazily if metadata was already built
                if ( ga_meta_built ) ga_meta_built = false;
            }

        protected:
            bool     build_M0  ( const PatternGraphMatchIndex & gidx,
                                 const PatternGraphMatchIndex::TypeBucket * const * demand_bkts );
            void     build_gb_adjacency ( );
            bool     refine_M_1w ( int seed_row, bool record_trail );
            bool     refine_M_mw ( int seed_row, bool record_trail );
            bool     sibling_bond_uses_target ( size_t row_idx, const Node * target ) const;
            template <bool SingleWord, typename Visitor>
            bool     next_node_visit_impl ( size_t d, Visitor & visitor, size_t & visited_count );
            template <bool SingleWord, int Mode, typename Visitor>
            bool     direct_ri_search ( const uint32_t * ord,
                                        const uint32_t * bk_out_off, const uint32_t * bk_out_nbr,
                                        const uint32_t * bk_in_off, const uint32_t * bk_in_nbr,
                                        size_t d, uint64_t used0, Visitor & visitor, size_t & visited_count );
            void     build_walk_plan ( uint32_t seed );
            template <bool CheckBng>
            bool     node_matches_row ( size_t row, const Node * nb ) const;
            bool     check_type_demands ( const PatternGraphMatchIndex & gidx,
                                          const PatternGraphMatchIndex::TypeBucket ** demand_bkts ) const;
            template <int Mode, bool CheckBng, typename Visitor>
            bool     ptr_walk_dfs ( size_t d, Visitor & visitor, size_t & visited_count );
            template <int Mode, typename Visitor>
            size_t   run_ptr_walk_impl ( const PatternGraphMatchIndex & gidx,
                                         const PatternGraphMatchIndex::TypeBucket * const * demand_bkts,
                                         Visitor & visitor );
            template <int Mode, typename Visitor>
            size_t   run_search_impl ( Visitor & visitor );

            std::vector< std::pair<size_t, const Node *> > constraints_;
            size_t   max_maps_ = 0;  // 0 = unlimited
    };   
   

}


#endif /* BNGCORE_ULLMANN_HPP_ */
