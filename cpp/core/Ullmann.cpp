/*
 * Ullmann.cpp
 *
 *  Created on: May 12, 2010
 *      Author: justin
 *
 *
 * Ullman refinement algorithm
 *   J.R.Ullman, "An Algorithm for Subgraph Isomorphism"
 *   J.Assoc.Computing Machinery, 1976 (p34).
 */

#include "BNGcore.hpp"
#include "Ullmann.hpp"

#include <algorithm>
#include <cstring>
#include <utility>
#ifdef _MSC_VER
#include <intrin.h>
#endif

using namespace BNGcore;

namespace {

inline unsigned ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<unsigned>(idx);
#else
    return static_cast<unsigned>(__builtin_ctzll(x));
#endif
}

inline unsigned popcnt64(uint64_t x) {
#ifdef _MSC_VER
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<unsigned>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#else
    return static_cast<unsigned>(__builtin_popcountll(x));
#endif
}

inline bool isOptionalWildcardBond(const Node* node) {
    return node != nullptr &&
           node->in_degree() == 1 &&
           node->get_type().is_bond_type() &&
           node->get_state().is_wildcard();
}

inline bool isSingleSiteWildcardBond(const Node* node) {
    return node != nullptr &&
           node->in_degree() == 1 &&
           node->get_type().is_bond_type() &&
           (node->get_state().is_wildcard() || node->get_state() == BOUND_STATE);
}

inline bool isBngMoleculeNodeFast(const Node& node, uint16_t in_deg) {
    if (node.get_type().is_bond_type()) return false;
    if (in_deg == 0) return true;
    for (auto e = node.edges_in_begin(); e != node.edges_in_end(); ++e) {
        if (!(*e)->get_type().is_bond_type()) return false;
    }
    return true;
}

inline uint16_t countBondOutEdgesFast(const Node& node) {
    uint16_t cnt = 0;
    for (auto e = node.edges_out_begin(); e != node.edges_out_end(); ++e) {
        if ((*e)->get_type().is_bond_type()) ++cnt;
    }
    return cnt;
}

// Thread-safe, zero-mutation Node* -> dense index lookup.
// Never mutates Node::index on const PatternGraph& Ga/Gb, preserving Nauty
// canonical vertex indices and preventing data races when multiple threads
// (e.g. BatchSsa worker OdeIntegrators) match against shared species graphs.
struct NodeIndexLookup {
    std::vector<std::pair<const Node*, size_t>> sorted;
    const std::vector<Node*>* linear = nullptr;

    explicit NodeIndexLookup(const std::vector<Node*>& nodes) {
        if (nodes.size() <= 16) {
            linear = &nodes;
            return;
        }
        sorted.reserve(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            sorted.emplace_back(nodes[i], i);
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    int find(const Node* node) const {
        if (linear != nullptr) {
            const auto& v = *linear;
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] == node) return static_cast<int>(i);
            }
            return -1;
        }
        auto it = std::lower_bound(
            sorted.begin(), sorted.end(), node,
            [](const auto& entry, const Node* key) { return entry.first < key; });
        if (it != sorted.end() && it->first == node) {
            return static_cast<int>(it->second);
        }
        return -1;
    }
};

} // namespace


/////////////////
// UllmannBase //
/////////////////

UllmannBase::UllmannBase ( const PatternGraph & _Ga )
  : Ga( _Ga ),
    Gb_ptr( nullptr ),
    pa( Ga.size() ),
    pb( 0 ),
    nWords( 0 ),
    rowOrder( Ga.node_vector() )
{
}

UllmannBase::UllmannBase ( const PatternGraph & _Ga, const PatternGraph & _Gb )
  : Ga( _Ga ),
    Gb_ptr( &_Gb ),
    pa( Ga.size() ),
    pb( _Gb.size() ),
    nWords( (_Gb.size() + 63) / 64 ),
    rowOrder( Ga.node_vector() )
{
}

UllmannBase::~UllmannBase ( )
{
}

void
UllmannBase::build_ga_metadata ( )
{
    if ( ga_meta_built ) return;
    row_in_deg.resize( pa );
    row_req_out_deg.resize( pa );
    row_type.resize( pa );
    row_type_hash.resize( pa );
    row_state_type.resize( pa );
    row_label_state.assign( pa, nullptr );
    row_match_kind.assign( pa, 0 );
    row_eval_order.clear();
    row_eval_order.reserve( pa );

    std::vector<size_t> deferred_rows;
    deferred_rows.reserve( pa );

    for ( size_t i = 0; i < pa; ++i )
    {
        const Node * node_a = rowOrder[i];
        const size_t in_deg_a = node_a->in_degree();
        const size_t out_deg_a = node_a->out_degree();
        size_t req_out = out_deg_a;
        if ( out_deg_a > 1 )
        {
            size_t optional_wildcards = 0;
            for ( auto e = node_a->edges_out_begin(); e != node_a->edges_out_end(); ++e )
            {
                if ( isOptionalWildcardBond( *e ) ) ++optional_wildcards;
            }
            if ( optional_wildcards > 0 )
            {
                req_out = (out_deg_a > optional_wildcards)
                    ? (out_deg_a - optional_wildcards)
                    : 1;
            }
        }
        const NodeType * ta = &node_a->get_type();
        const State & sa = node_a->get_state();
        row_in_deg[i] = in_deg_a;
        row_req_out_deg[i] = req_out;
        row_type[i] = ta;
        row_type_hash[i] = ta->type_hash();
        row_state_type[i] = &sa.get_type();

        const bool simple_node = node_a->get_compartment().empty() && !node_a->requires_any_bond();
        if ( simple_node )
        {
            if ( sa.is_wildcard() || sa.isNullState() )
            {
                row_match_kind[i] = 1;
            }
            else if ( const auto * ls = sa.asLabelState() )
            {
                row_match_kind[i] = 2;
                row_label_state[i] = ls;
            }
        }

        if ( row_match_kind[i] != 1 )
            row_eval_order.push_back( i );
        else
            deferred_rows.push_back( i );
    }
    row_eval_order.insert( row_eval_order.end(), deferred_rows.begin(), deferred_rows.end() );

    // Build unique type_hash demand table (pigeonhole bounds + bucket lookup dedup).
    type_demands.clear();
    row_demand_idx.resize( pa );
    min_target_nodes = 0;
    uint32_t non_wild_counts_stack[64];
    std::vector<uint32_t> non_wild_counts_heap;
    uint32_t * non_wild_counts = non_wild_counts_stack;
    if ( pa > 64 ) { non_wild_counts_heap.resize( pa, 0 ); non_wild_counts = non_wild_counts_heap.data(); }

    for ( size_t i = 0; i < pa; ++i )
    {
        const Node * na = rowOrder[i];
        const bool is_bond = na->get_type().is_bond_type();
        const bool is_wild = isSingleSiteWildcardBond( na );
        const bool is_mol = (!is_bond && row_in_deg[i] == 0);
        if ( !is_wild ) ++min_target_nodes;
        const uint64_t h = row_type_hash[i];
        uint32_t didx = static_cast<uint32_t>(type_demands.size());
        for ( uint32_t j = 0; j < type_demands.size(); ++j )
        {
            if ( type_demands[j].type_hash == h ) { didx = j; break; }
        }
        if ( didx == type_demands.size() )
        {
            type_demands.push_back( TypeDemand{ h, 1u, is_mol ? 1u : 0u, is_bond } );
            non_wild_counts[didx] = is_wild ? 0u : 1u;
        }
        else
        {
            if ( !is_wild )
            {
                ++non_wild_counts[didx];
                if ( non_wild_counts[didx] > type_demands[didx].min_count )
                    type_demands[didx].min_count = non_wild_counts[didx];
            }
            if ( is_mol ) ++type_demands[didx].min_mol_count;
        }
        row_demand_idx[i] = didx;
    }
    // Order type_demands: molecule types FIRST (highest selectivity), components next, bond LAST!
    if ( type_demands.size() > 1 )
    {
        std::vector<uint32_t> perm( type_demands.size() );
        for ( uint32_t j = 0; j < type_demands.size(); ++j ) perm[j] = j;
        std::stable_sort( perm.begin(), perm.end(), [&]( uint32_t a, uint32_t b ) {
            const auto & ta = type_demands[a];
            const auto & tb = type_demands[b];
            const int pa_pri = ta.is_bond ? 2 : (ta.min_mol_count > 0 ? 0 : 1);
            const int pb_pri = tb.is_bond ? 2 : (tb.min_mol_count > 0 ? 0 : 1);
            return pa_pri < pb_pri;
        } );
        std::vector<TypeDemand> sorted_td( type_demands.size() );
        std::vector<uint32_t> inv( type_demands.size() );
        for ( uint32_t j = 0; j < type_demands.size(); ++j )
        {
            sorted_td[j] = type_demands[perm[j]];
            inv[perm[j]] = j;
        }
        type_demands = std::move( sorted_td );
        for ( size_t i = 0; i < pa; ++i ) row_demand_idx[i] = inv[row_demand_idx[i]];
    }

    row_m0_clone_of.assign( pa, -1 );
    for ( size_t ei = 1; ei < pa; ++ei )
    {
        const size_t i = row_eval_order[ei];
        const uint8_t mk = row_match_kind[i];
        if ( mk == 0 ) continue;
        for ( size_t ej = 0; ej < ei; ++ej )
        {
            const size_t j = row_eval_order[ej];
            if ( row_match_kind[j] != mk ) continue;
            if ( row_demand_idx[j] != row_demand_idx[i] ) continue;
            if ( row_in_deg[j] != row_in_deg[i] || row_req_out_deg[j] != row_req_out_deg[i] ) continue;
            if ( has_bng_filters_ &&
                 (row_max_bond_out_[j] != row_max_bond_out_[i] || row_role_req_[j] != row_role_req_[i]) )
                continue;
            if ( row_type[j] != row_type[i] ) continue;
            if ( row_state_type[j] != row_state_type[i] ) continue;
            if ( mk == 2 )
            {
                const LabelState * li = row_label_state[i];
                const LabelState * lj = row_label_state[j];
                if ( li != lj && !li->equals_same_type( *lj ) ) continue;
            }
            row_m0_clone_of[i] = static_cast<int32_t>(j);
            break;
        }
    }

    ga_meta_built = true;
}

// precompute dense flat-CSR Ga adjacency lists [0..pa-1] and mandatory sibling bonds
void
UllmannBase::build_ga_adjacency ( )
{
    if ( ga_adj_built ) return;
    ga_out_off.resize( pa + 1 );
    ga_in_off.resize( pa + 1 );
    sib_off.resize( pa + 1 );
    ga_out_nbrs.clear();
    ga_in_nbrs.clear();
    sib_nbrs.clear();
    row_wildcard_bond.assign( pa, 0 );
    ga_has_edges = false;

    const NodeIndexLookup ga_lookup( rowOrder );

    for ( size_t i = 0; i < pa; ++i )
    {
        ga_out_off[i] = static_cast<uint32_t>( ga_out_nbrs.size() );
        ga_in_off[i] = static_cast<uint32_t>( ga_in_nbrs.size() );
        sib_off[i] = static_cast<uint32_t>( sib_nbrs.size() );

        Node * node_a = rowOrder[i];
        for ( auto it = node_a->edges_out_begin(); it != node_a->edges_out_end(); ++it )
        {
            const int idx = ga_lookup.find( *it );
            if ( idx >= 0 )
            {
                ga_out_nbrs.push_back( static_cast<uint32_t>(idx) );
                ga_has_edges = true;
            }
        }
        for ( auto it = node_a->edges_in_begin(); it != node_a->edges_in_end(); ++it )
        {
            const int idx = ga_lookup.find( *it );
            if ( idx >= 0 )
            {
                ga_in_nbrs.push_back( static_cast<uint32_t>(idx) );
                ga_has_edges = true;
            }
        }

        const bool wildcard_bond = isSingleSiteWildcardBond( node_a );
        row_wildcard_bond[i] = wildcard_bond ? 1 : 0;

        if ( node_a->get_type().is_bond_type() && !isOptionalWildcardBond( node_a ) )
        {
            for ( auto ci = node_a->edges_in_begin(); ci != node_a->edges_in_end(); ++ci )
            {
                Node * parentComp = *ci;
                if ( parentComp->out_degree() <= 1 ) continue;
                for ( auto e = parentComp->edges_out_begin(); e != parentComp->edges_out_end(); ++e )
                {
                    Node * sibling = *e;
                    if ( sibling == node_a ) continue;
                    if ( !sibling->get_type().is_bond_type() ) continue;
                    if ( isOptionalWildcardBond( sibling ) ) continue;
                    const int sidx = ga_lookup.find( sibling );
                    if ( sidx >= 0 && static_cast<size_t>(sidx) != i )
                    {
                        sib_nbrs.push_back( static_cast<uint32_t>(sidx) );
                    }
                }
            }
        }
    }
    ga_out_off[pa] = static_cast<uint32_t>( ga_out_nbrs.size() );
    ga_in_off[pa] = static_cast<uint32_t>( ga_in_nbrs.size() );
    sib_off[pa] = static_cast<uint32_t>( sib_nbrs.size() );

    ga_nbr_mask.assign( pa, 0ULL );
    ga_total_deg.assign( pa, 0 );
    ga_has_self_loop = false;
    ga_has_siblings = !sib_nbrs.empty();
    for ( size_t i = 0; i < pa; ++i )
    {
        ga_total_deg[i] = static_cast<uint16_t>(
            (ga_out_off[i + 1] - ga_out_off[i]) + (ga_in_off[i + 1] - ga_in_off[i]) );
        uint64_t m = 0;
        for ( uint32_t k = ga_out_off[i]; k < ga_out_off[i + 1]; ++k )
        {
            if ( ga_out_nbrs[k] == i ) ga_has_self_loop = true;
            if ( pa <= 64 ) m |= (1ULL << ga_out_nbrs[k]);
        }
        for ( uint32_t k = ga_in_off[i]; k < ga_in_off[i + 1]; ++k )
        {
            if ( ga_in_nbrs[k] == i ) ga_has_self_loop = true;
            if ( pa <= 64 ) m |= (1ULL << ga_in_nbrs[k]);
        }
        if ( pa <= 64 ) ga_nbr_mask[i] = m & ~(1ULL << i);
    }

    // Check undirected connectivity, tree property (E == V - 1), and duplicate child sites.
    ga_is_connected = false;
    ga_is_tree = false;
    ga_has_dup_sites = false;
    if ( pa >= 1 && pa <= 64 )
    {
        const uint64_t all_mask = (pa == 64) ? ~0ULL : ((1ULL << pa) - 1ULL);
        uint64_t vis = 1ULL;
        uint64_t q = 1ULL;
        while ( q )
        {
            const unsigned u = ctz64( q );
            q &= q - 1;
            const uint64_t nxt = ga_nbr_mask[u] & ~vis;
            vis |= nxt;
            q |= nxt;
        }
        ga_is_connected = (vis == all_mask);
        if ( ga_is_connected )
        {
            // Count undirected edges via sum of popcnt(ga_nbr_mask[i]) / 2
            size_t sum_deg = 0;
            for ( size_t i = 0; i < pa; ++i ) sum_deg += popcnt64( ga_nbr_mask[i] );
            ga_is_tree = (sum_deg == 2 * (pa - 1));
        }
        // Detect whether any pattern node has >=2 outgoing children of the same type_hash
        // (e.g. duplicate sites M(s,s,s) or L(r,r,r) or polyvalent bonds b!1!2).
        for ( size_t i = 0; i < pa && !ga_has_dup_sites; ++i )
        {
            const uint32_t s = ga_out_off[i], e = ga_out_off[i + 1];
            for ( uint32_t a = s; a < e; ++a )
            {
                const uint64_t ha = row_type_hash[ga_out_nbrs[a]];
                for ( uint32_t b = a + 1; b < e; ++b )
                {
                    if ( row_type_hash[ga_out_nbrs[b]] == ha ) { ga_has_dup_sites = true; break; }
                }
                if ( ga_has_dup_sites ) break;
            }
        }
    }
    walk_plan.seed = UINT32_MAX;

    ga_adj_built = true;
}


//////////////////
// UllmannSGIso //
//////////////////

void
UllmannSGIso::reset_target ( const PatternGraph & newGb )
{
    Gb_ptr = &newGb;
    pb = newGb.size();
    nWords = (pb + 63) / 64;
    constraints_.clear();
}

void
UllmannSGIso::constrain_node ( const Node * pattern_node, const Node * target_node )
{
    for ( size_t i = 0; i < pa; ++i )
    {
        if ( rowOrder[i] == pattern_node )
        {
            constraints_.emplace_back( i, target_node );
            return;
        }
    }
}

bool
UllmannSGIso::sibling_bond_uses_target ( size_t row_idx, const Node * target ) const
{
    const uint32_t s0 = sib_off[row_idx];
    const uint32_t s1 = sib_off[row_idx + 1];
    for ( uint32_t k = s0; k < s1; ++k )
    {
        if ( cur_map[sib_nbrs[k]] == target ) return true;
    }
    return false;
}

Map
UllmannSGIso::materialize_map ( ) const
{
    Map out;
    out.set_source_graph( const_cast<PatternGraph*>(&Ga) );
    out.set_target_graph( const_cast<PatternGraph*>(Gb_ptr) );
    for ( size_t i = 0; i < pa; ++i )
    {
        out.insert( rowOrder[i], cur_map[i] );
    }
    return out;
}

void
UllmannSGIso::build_gb_adjacency ( )
{
    const auto & adj = Gb_ptr->match_index().ensure_adjacency( Gb_ptr->node_vector() );
    gb_out_bits_ptr = adj.out_data();
    gb_in_bits_ptr = adj.in_data();
}

bool
UllmannSGIso::build_M0 ( const PatternGraphMatchIndex & gidx,
                         const PatternGraphMatchIndex::TypeBucket * const * demand_bkts )
{
    const size_t mat_words = pa * nWords;
    if ( M_bits.size() < mat_words ) M_bits.resize( mat_words );

    auto find_constraint = [&]( size_t row_idx ) -> const Node * {
        for ( const auto & c : constraints_ )
        {
            if ( c.first == row_idx ) return c.second;
        }
        return nullptr;
    };

    const auto * entries = gidx.entries.data();
    const bool single_word = (nWords == 1);

    auto fill_row = [&]( size_t i ) -> bool {
        const Node * node_a = rowOrder[i];
        const size_t in_deg_a = row_in_deg[i];
        const size_t required_out_deg_a = row_req_out_deg[i];
        const NodeType * type_a = row_type[i];
        const StateType * state_type_a = row_state_type[i];
        const uint8_t match_kind = row_match_kind[i];
        const LabelState * label_state_a = row_label_state[i];

        const auto * bucket = demand_bkts[row_demand_idx[i]];
        const uint32_t start = bucket->start;
        const uint32_t end = bucket->end;
        const bool uniform_same_type = (bucket->uniform_type == type_a);
        const uint16_t max_out_a = has_bng_filters_ ? row_max_bond_out_[i] : uint16_t(0xFFFFu);
        const uint8_t role_a = has_bng_filters_ ? row_role_req_[i] : uint8_t(0);

        auto passes_extra = [&]( const PatternGraphMatchIndex::NodeEntry & ent ) -> bool {
            if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a )
                return false;
            if ( role_a == 1 )
            {
                if ( ent.in_deg != 0 && !isBngMoleculeNodeFast( *ent.node, ent.in_deg ) )
                    return false;
            }
            else if ( role_a == 2 )
            {
                if ( ent.in_deg == 0 && isBngMoleculeNodeFast( *ent.node, 0 ) )
                    return false;
            }
            return true;
        };

        auto node_matches = [&]( const Node * node_b ) -> bool {
            if ( match_kind == 1 )
            {
                if ( &node_b->get_state().get_type() == state_type_a ) return true;
            }
            else if ( match_kind == 2 )
            {
                const State & sb = node_b->get_state();
                if ( &sb == label_state_a ) return true;
                if ( &sb.get_type() == state_type_a )
                    return label_state_a->equals_same_type( static_cast<const LabelState &>(sb) );
            }
            return node_a->matches_without_type_check( *node_b );
        };

        if ( !constraints_.empty() )
        {
            if ( const Node * pinned = find_constraint( i ) )
            {
                for ( uint32_t k = start; k < end; ++k )
                {
                    const auto & ent = entries[k];
                    if ( ent.node != pinned ) continue;
                    if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg )
                        return false;
                    if ( has_bng_filters_ && !passes_extra( ent ) )
                        return false;
                    if ( !uniform_same_type && ent.type != type_a && !type_a->equals_slow( *ent.type ) )
                        return false;
                    if ( !node_matches( pinned ) )
                        return false;
                    const uint32_t b = ent.b_idx;
                    if ( single_word )
                        M_bits[i] = (1ULL << b);
                    else
                    {
                        uint64_t * rb = M_bits.data() + i * nWords;
                        std::memset( rb, 0, nWords * sizeof(uint64_t) );
                        rb[b >> 6] = (1ULL << (b & 63));
                    }
                    return true;
                }
                return false;
            }
        }

        if ( single_word )
        {
            uint64_t mask = 0;
            if ( uniform_same_type )
            {
                // When uniform_same_type is true, every entry in [start, end) shares type_a*,
                // so only check max_out_a (1 register compare!) + role_a if needed.
                if ( match_kind == 1 )
                {
                    for ( uint32_t k = start; k < end; ++k )
                    {
                        const auto & ent = entries[k];
                        if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg )
                            continue;
                        if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a )
                            continue;
                        if ( &ent.node->get_state().get_type() == state_type_a ||
                             node_a->matches_without_type_check( *ent.node ) )
                        {
                            mask |= (1ULL << ent.b_idx);
                        }
                    }
                }
                else if ( match_kind == 2 )
                {
                    if ( label_state_a == &BOUND_STATE || label_state_a == &UNBOUND_STATE )
                    {
                        const State * other_bond = (label_state_a == &BOUND_STATE)
                            ? static_cast<const State*>(&UNBOUND_STATE)
                            : static_cast<const State*>(&BOUND_STATE);
                        for ( uint32_t k = start; k < end; ++k )
                        {
                            const auto & ent = entries[k];
                            if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg )
                                continue;
                            if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a )
                                continue;
                            const State & sb = ent.node->get_state();
                            if ( &sb == label_state_a )
                            {
                                mask |= (1ULL << ent.b_idx);
                            }
                            else if ( &sb != other_bond )
                            {
                                if ( (&sb.get_type() == state_type_a)
                                     ? label_state_a->equals_same_type( static_cast<const LabelState &>(sb) )
                                     : node_a->matches_without_type_check( *ent.node ) )
                                {
                                    mask |= (1ULL << ent.b_idx);
                                }
                            }
                        }
                    }
                    else
                    {
                        for ( uint32_t k = start; k < end; ++k )
                        {
                            const auto & ent = entries[k];
                            if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg )
                                continue;
                            if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a )
                                continue;
                            const State & sb = ent.node->get_state();
                            if ( &sb == label_state_a ||
                                 ((&sb.get_type() == state_type_a)
                                  ? label_state_a->equals_same_type( static_cast<const LabelState &>(sb) )
                                  : node_a->matches_without_type_check( *ent.node )) )
                            {
                                mask |= (1ULL << ent.b_idx);
                            }
                        }
                    }
                }
                else
                {
                    for ( uint32_t k = start; k < end; ++k )
                    {
                        const auto & ent = entries[k];
                        if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg )
                            continue;
                        if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a )
                            continue;
                        if ( node_a->matches_without_type_check( *ent.node ) )
                            mask |= (1ULL << ent.b_idx);
                    }
                }
            }
            else
            {
                for ( uint32_t k = start; k < end; ++k )
                {
                    const auto & ent = entries[k];
                    if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg )
                        continue;
                    if ( has_bng_filters_ && !passes_extra( ent ) )
                        continue;
                    if ( ent.type != type_a && !type_a->equals_slow( *ent.type ) )
                        continue;
                    if ( node_matches( ent.node ) )
                        mask |= (1ULL << ent.b_idx);
                }
            }
            M_bits[i] = mask;
            return mask != 0;
        }

        uint64_t * row_bits = M_bits.data() + i * nWords;
        std::memset( row_bits, 0, nWords * sizeof(uint64_t) );
        bool any_match = false;
        if ( uniform_same_type )
        {
            if ( match_kind == 1 )
            {
                for ( uint32_t k = start; k < end; ++k )
                {
                    const auto & ent = entries[k];
                    if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg ) continue;
                    if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a ) continue;
                    if ( &ent.node->get_state().get_type() == state_type_a ||
                         node_a->matches_without_type_check( *ent.node ) )
                    {
                        const uint32_t b = ent.b_idx;
                        row_bits[b >> 6] |= (1ULL << (b & 63));
                        any_match = true;
                    }
                }
            }
            else if ( match_kind == 2 )
            {
                if ( label_state_a == &BOUND_STATE || label_state_a == &UNBOUND_STATE )
                {
                    const State * other_bond = (label_state_a == &BOUND_STATE)
                        ? static_cast<const State*>(&UNBOUND_STATE)
                        : static_cast<const State*>(&BOUND_STATE);
                    for ( uint32_t k = start; k < end; ++k )
                    {
                        const auto & ent = entries[k];
                        if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg ) continue;
                        if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a ) continue;
                        const State & sb = ent.node->get_state();
                        if ( &sb == label_state_a )
                        {
                            const uint32_t b = ent.b_idx;
                            row_bits[b >> 6] |= (1ULL << (b & 63));
                            any_match = true;
                        }
                        else if ( &sb != other_bond )
                        {
                            if ( (&sb.get_type() == state_type_a)
                                 ? label_state_a->equals_same_type( static_cast<const LabelState &>(sb) )
                                 : node_a->matches_without_type_check( *ent.node ) )
                            {
                                const uint32_t b = ent.b_idx;
                                row_bits[b >> 6] |= (1ULL << (b & 63));
                                any_match = true;
                            }
                        }
                    }
                }
                else
                {
                    for ( uint32_t k = start; k < end; ++k )
                    {
                        const auto & ent = entries[k];
                        if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg ) continue;
                        if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a ) continue;
                        const State & sb = ent.node->get_state();
                        if ( &sb == label_state_a ||
                             ((&sb.get_type() == state_type_a)
                              ? label_state_a->equals_same_type( static_cast<const LabelState &>(sb) )
                              : node_a->matches_without_type_check( *ent.node )) )
                        {
                            const uint32_t b = ent.b_idx;
                            row_bits[b >> 6] |= (1ULL << (b & 63));
                            any_match = true;
                        }
                    }
                }
            }
            else
            {
                for ( uint32_t k = start; k < end; ++k )
                {
                    const auto & ent = entries[k];
                    if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg ) continue;
                    if ( ent.out_deg > max_out_a && countBondOutEdgesFast( *ent.node ) > max_out_a ) continue;
                    if ( node_a->matches_without_type_check( *ent.node ) )
                    {
                        const uint32_t b = ent.b_idx;
                        row_bits[b >> 6] |= (1ULL << (b & 63));
                        any_match = true;
                    }
                }
            }
        }
        else
        {
            for ( uint32_t k = start; k < end; ++k )
            {
                const auto & ent = entries[k];
                if ( in_deg_a > ent.in_deg || required_out_deg_a > ent.out_deg ) continue;
                if ( has_bng_filters_ && !passes_extra( ent ) ) continue;
                if ( ent.type != type_a && !type_a->equals_slow( *ent.type ) ) continue;
                if ( node_matches( ent.node ) )
                {
                    const uint32_t b = ent.b_idx;
                    row_bits[b >> 6] |= (1ULL << (b & 63));
                    any_match = true;
                }
            }
        }
        return any_match;
    };

    if ( !constraints_.empty() )
    {
        for ( const auto & c : constraints_ )
        {
            if ( !fill_row( c.first ) ) return false;
        }
        for ( size_t row_idx : row_eval_order )
        {
            if ( find_constraint( row_idx ) != nullptr ) continue;
            if ( !fill_row( row_idx ) ) return false;
        }
        return true;
    }

    for ( size_t row_idx : row_eval_order )
    {
        const int32_t src = row_m0_clone_of[row_idx];
        if ( src >= 0 )
        {
            if ( single_word )
                M_bits[row_idx] = M_bits[static_cast<size_t>(src)];
            else
                std::memcpy( M_bits.data() + row_idx * nWords,
                             M_bits.data() + static_cast<size_t>(src) * nWords,
                             nWords * sizeof(uint64_t) );
            continue;
        }
        if ( !fill_row( row_idx ) ) return false;
    }
    return true;
}

bool
UllmannSGIso::refine_M_1w ( int seed_row, bool record_trail )
{
    uint64_t * rows = M_bits.data();
    const uint64_t * out_bits = gb_out_bits_ptr;
    const uint64_t * in_bits = gb_in_bits_ptr;
    const uint32_t * o_off = ga_out_off.data();
    const uint32_t * o_nbr = ga_out_nbrs.data();
    const uint32_t * i_off = ga_in_off.data();
    const uint32_t * i_nbr = ga_in_nbrs.data();

    if ( pa <= 64 )
    {
        uint64_t dirty = 0;
        if ( seed_row < 0 )
        {
            for ( size_t r = 0; r < pa; ++r )
            {
                if ( o_off[r] != o_off[r + 1] || i_off[r] != i_off[r + 1] )
                    dirty |= (1ULL << r);
            }
        }
        else
        {
            const size_t sr = static_cast<size_t>(seed_row);
            for ( uint32_t k = o_off[sr]; k < o_off[sr + 1]; ++k ) dirty |= (1ULL << o_nbr[k]);
            for ( uint32_t k = i_off[sr]; k < i_off[sr + 1]; ++k ) dirty |= (1ULL << i_nbr[k]);
        }

        while ( dirty )
        {
            const unsigned row_idx = ctz64( dirty );
            dirty &= dirty - 1;

            const uint32_t os = o_off[row_idx], oe = o_off[row_idx + 1];
            const uint32_t is = i_off[row_idx], ie = i_off[row_idx + 1];
            const uint64_t orig_row = rows[row_idx];
            uint64_t row = orig_row;

            bool has_non_singleton = false;
            for ( uint32_t k = os; k < oe; ++k )
            {
                uint64_t adj_row = rows[o_nbr[k]];
                if ( (adj_row & (adj_row - 1)) == 0 )
                {
                    row &= in_bits[ctz64( adj_row )];
                    if ( row == 0 ) return false;
                }
                else
                {
                    const unsigned ac = popcnt64( adj_row );
                    if ( ac <= 4 && ac < popcnt64( row ) )
                    {
                        uint64_t supp = 0;
                        while ( adj_row ) { supp |= in_bits[ctz64( adj_row )]; adj_row &= adj_row - 1; }
                        row &= supp;
                        if ( row == 0 ) return false;
                    }
                    else has_non_singleton = true;
                }
            }
            for ( uint32_t k = is; k < ie; ++k )
            {
                uint64_t adj_row = rows[i_nbr[k]];
                if ( (adj_row & (adj_row - 1)) == 0 )
                {
                    row &= out_bits[ctz64( adj_row )];
                    if ( row == 0 ) return false;
                }
                else
                {
                    const unsigned ac = popcnt64( adj_row );
                    if ( ac <= 4 && ac < popcnt64( row ) )
                    {
                        uint64_t supp = 0;
                        while ( adj_row ) { supp |= out_bits[ctz64( adj_row )]; adj_row &= adj_row - 1; }
                        row &= supp;
                        if ( row == 0 ) return false;
                    }
                    else has_non_singleton = true;
                }
            }

            uint64_t kept = row;
            if ( has_non_singleton )
            {
                kept = 0;
                uint64_t rem = row;
                while ( rem )
                {
                    const unsigned b = ctz64( rem );
                    rem &= rem - 1;
                    bool ok = true;
                    const uint64_t b_out = out_bits[b];
                    for ( uint32_t k = os; k < oe; ++k )
                    {
                        if ( (b_out & rows[o_nbr[k]]) == 0 ) { ok = false; break; }
                    }
                    if ( ok )
                    {
                        const uint64_t b_in = in_bits[b];
                        for ( uint32_t k = is; k < ie; ++k )
                        {
                            if ( (b_in & rows[i_nbr[k]]) == 0 ) { ok = false; break; }
                        }
                    }
                    if ( ok ) kept |= (1ULL << b);
                }
                if ( kept == 0 ) return false;
            }

            if ( kept != orig_row )
            {
                if ( record_trail ) undo_trail.push_back( TrailEntry{ row_idx, orig_row } );
                rows[row_idx] = kept;
                for ( uint32_t k = os; k < oe; ++k ) dirty |= (1ULL << o_nbr[k]);
                for ( uint32_t k = is; k < ie; ++k ) dirty |= (1ULL << i_nbr[k]);
            }
        }
        return true;
    }

    dirty_rows.assign( pa, 0 );
    bool any_dirty = false;
    if ( seed_row < 0 )
    {
        for ( size_t r = 0; r < pa; ++r )
        {
            if ( o_off[r] != o_off[r + 1] || i_off[r] != i_off[r + 1] )
            {
                dirty_rows[r] = 1;
                any_dirty = true;
            }
        }
    }
    else
    {
        const size_t sr = static_cast<size_t>(seed_row);
        for ( uint32_t k = o_off[sr]; k < o_off[sr + 1]; ++k ) { dirty_rows[o_nbr[k]] = 1; any_dirty = true; }
        for ( uint32_t k = i_off[sr]; k < i_off[sr + 1]; ++k ) { dirty_rows[i_nbr[k]] = 1; any_dirty = true; }
    }

    while ( any_dirty )
    {
        any_dirty = false;
        for ( size_t row_idx = 0; row_idx < pa; ++row_idx )
        {
            if ( !dirty_rows[row_idx] ) continue;
            dirty_rows[row_idx] = 0;
            const uint32_t os = o_off[row_idx], oe = o_off[row_idx + 1];
            const uint32_t is = i_off[row_idx], ie = i_off[row_idx + 1];
            const uint64_t orig_row = rows[row_idx];
            uint64_t row = orig_row;
            bool has_non_singleton = false;
            for ( uint32_t k = os; k < oe; ++k )
            {
                uint64_t adj_row = rows[o_nbr[k]];
                if ( (adj_row & (adj_row - 1)) == 0 )
                {
                    row &= in_bits[ctz64( adj_row )];
                    if ( row == 0 ) return false;
                }
                else
                {
                    const unsigned ac = popcnt64( adj_row );
                    if ( ac <= 4 && ac < popcnt64( row ) )
                    {
                        uint64_t supp = 0;
                        while ( adj_row ) { supp |= in_bits[ctz64( adj_row )]; adj_row &= adj_row - 1; }
                        row &= supp;
                        if ( row == 0 ) return false;
                    }
                    else has_non_singleton = true;
                }
            }
            for ( uint32_t k = is; k < ie; ++k )
            {
                uint64_t adj_row = rows[i_nbr[k]];
                if ( (adj_row & (adj_row - 1)) == 0 )
                {
                    row &= out_bits[ctz64( adj_row )];
                    if ( row == 0 ) return false;
                }
                else
                {
                    const unsigned ac = popcnt64( adj_row );
                    if ( ac <= 4 && ac < popcnt64( row ) )
                    {
                        uint64_t supp = 0;
                        while ( adj_row ) { supp |= out_bits[ctz64( adj_row )]; adj_row &= adj_row - 1; }
                        row &= supp;
                        if ( row == 0 ) return false;
                    }
                    else has_non_singleton = true;
                }
            }
            uint64_t kept = row;
            if ( has_non_singleton )
            {
                kept = 0;
                uint64_t rem = row;
                while ( rem )
                {
                    const unsigned b = ctz64( rem );
                    rem &= rem - 1;
                    bool ok = true;
                    const uint64_t b_out = out_bits[b];
                    for ( uint32_t k = os; k < oe; ++k )
                    {
                        if ( (b_out & rows[o_nbr[k]]) == 0 ) { ok = false; break; }
                    }
                    if ( ok )
                    {
                        const uint64_t b_in = in_bits[b];
                        for ( uint32_t k = is; k < ie; ++k )
                        {
                            if ( (b_in & rows[i_nbr[k]]) == 0 ) { ok = false; break; }
                        }
                    }
                    if ( ok ) kept |= (1ULL << b);
                }
                if ( kept == 0 ) return false;
            }
            if ( kept != orig_row )
            {
                if ( record_trail ) undo_trail.push_back( TrailEntry{ static_cast<uint32_t>(row_idx), orig_row } );
                rows[row_idx] = kept;
                for ( uint32_t k = os; k < oe; ++k ) { dirty_rows[o_nbr[k]] = 1; any_dirty = true; }
                for ( uint32_t k = is; k < ie; ++k ) { dirty_rows[i_nbr[k]] = 1; any_dirty = true; }
            }
        }
    }
    return true;
}

bool
UllmannSGIso::refine_M_mw ( int seed_row, bool record_trail )
{
    uint64_t * rows = M_bits.data();
    const uint64_t * out_bits = gb_out_bits_ptr;
    const uint64_t * in_bits = gb_in_bits_ptr;
    const uint32_t * o_off = ga_out_off.data();
    const uint32_t * o_nbr = ga_out_nbrs.data();
    const uint32_t * i_off = ga_in_off.data();
    const uint32_t * i_nbr = ga_in_nbrs.data();

    auto find_singleton = [this]( const uint64_t * r ) -> int {
        int found = -1;
        for ( size_t w = 0; w < nWords; ++w )
        {
            const uint64_t v = r[w];
            if ( v == 0 ) continue;
            if ( found != -1 || (v & (v - 1)) != 0 ) return -1;
            found = static_cast<int>((w << 6) + ctz64( v ));
        }
        return found;
    };

    auto intersects = [this]( const uint64_t * a, const uint64_t * b ) -> bool {
        for ( size_t w = 0; w < nWords; ++w )
        {
            if ( (a[w] & b[w]) != 0 ) return true;
        }
        return false;
    };

    auto process_row = [&]( size_t row_idx, bool & changed ) -> bool {
        const uint32_t os = o_off[row_idx], oe = o_off[row_idx + 1];
        const uint32_t is = i_off[row_idx], ie = i_off[row_idx + 1];
        const size_t base_idx = row_idx * nWords;
        uint64_t * row_ptr = rows + base_idx;
        changed = false;

        bool has_non_singleton = false;
        for ( uint32_t k = os; k < oe; ++k )
        {
            const int u = find_singleton( rows + static_cast<size_t>(o_nbr[k]) * nWords );
            if ( u >= 0 )
            {
                const uint64_t * u_in = in_bits + static_cast<size_t>(u) * nWords;
                uint64_t any = 0;
                for ( size_t w = 0; w < nWords; ++w )
                {
                    const uint64_t oldw = row_ptr[w];
                    const uint64_t nw = oldw & u_in[w];
                    if ( nw != oldw )
                    {
                        if ( record_trail ) undo_trail.push_back( TrailEntry{ static_cast<uint32_t>(base_idx + w), oldw } );
                        row_ptr[w] = nw;
                        changed = true;
                    }
                    any |= nw;
                }
                if ( any == 0 ) return false;
            }
            else has_non_singleton = true;
        }
        for ( uint32_t k = is; k < ie; ++k )
        {
            const int u = find_singleton( rows + static_cast<size_t>(i_nbr[k]) * nWords );
            if ( u >= 0 )
            {
                const uint64_t * u_out = out_bits + static_cast<size_t>(u) * nWords;
                uint64_t any = 0;
                for ( size_t w = 0; w < nWords; ++w )
                {
                    const uint64_t oldw = row_ptr[w];
                    const uint64_t nw = oldw & u_out[w];
                    if ( nw != oldw )
                    {
                        if ( record_trail ) undo_trail.push_back( TrailEntry{ static_cast<uint32_t>(base_idx + w), oldw } );
                        row_ptr[w] = nw;
                        changed = true;
                    }
                    any |= nw;
                }
                if ( any == 0 ) return false;
            }
            else has_non_singleton = true;
        }

        if ( !has_non_singleton ) return true;

        bool any_kept = false;
        for ( size_t w = 0; w < nWords; ++w )
        {
            const uint64_t word = row_ptr[w];
            if ( word == 0 ) continue;
            uint64_t kept = 0;
            uint64_t rem = word;
            while ( rem )
            {
                const unsigned bit = ctz64( rem );
                rem &= rem - 1;
                const size_t b = (w << 6) + bit;
                bool ok = true;
                const uint64_t * b_out = out_bits + b * nWords;
                for ( uint32_t k = os; k < oe; ++k )
                {
                    if ( !intersects( b_out, rows + static_cast<size_t>(o_nbr[k]) * nWords ) ) { ok = false; break; }
                }
                if ( ok )
                {
                    const uint64_t * b_in = in_bits + b * nWords;
                    for ( uint32_t k = is; k < ie; ++k )
                    {
                        if ( !intersects( b_in, rows + static_cast<size_t>(i_nbr[k]) * nWords ) ) { ok = false; break; }
                    }
                }
                if ( ok ) kept |= (1ULL << bit);
            }
            if ( kept != 0 ) any_kept = true;
            if ( kept != word )
            {
                if ( record_trail ) undo_trail.push_back( TrailEntry{ static_cast<uint32_t>(base_idx + w), word } );
                row_ptr[w] = kept;
                changed = true;
            }
        }
        return any_kept;
    };

    if ( pa <= 64 )
    {
        uint64_t dirty = 0;
        if ( seed_row < 0 )
        {
            for ( size_t r = 0; r < pa; ++r )
            {
                if ( o_off[r] != o_off[r + 1] || i_off[r] != i_off[r + 1] )
                    dirty |= (1ULL << r);
            }
        }
        else
        {
            const size_t sr = static_cast<size_t>(seed_row);
            for ( uint32_t k = o_off[sr]; k < o_off[sr + 1]; ++k ) dirty |= (1ULL << o_nbr[k]);
            for ( uint32_t k = i_off[sr]; k < i_off[sr + 1]; ++k ) dirty |= (1ULL << i_nbr[k]);
        }

        while ( dirty )
        {
            const unsigned row_idx = ctz64( dirty );
            dirty &= dirty - 1;
            bool changed = false;
            if ( !process_row( row_idx, changed ) ) return false;
            if ( changed )
            {
                for ( uint32_t k = o_off[row_idx]; k < o_off[row_idx + 1]; ++k ) dirty |= (1ULL << o_nbr[k]);
                for ( uint32_t k = i_off[row_idx]; k < i_off[row_idx + 1]; ++k ) dirty |= (1ULL << i_nbr[k]);
            }
        }
        return true;
    }

    dirty_rows.assign( pa, 0 );
    bool any_dirty = false;
    if ( seed_row < 0 )
    {
        for ( size_t r = 0; r < pa; ++r )
        {
            if ( o_off[r] != o_off[r + 1] || i_off[r] != i_off[r + 1] )
            {
                dirty_rows[r] = 1;
                any_dirty = true;
            }
        }
    }
    else
    {
        const size_t sr = static_cast<size_t>(seed_row);
        for ( uint32_t k = o_off[sr]; k < o_off[sr + 1]; ++k ) { dirty_rows[o_nbr[k]] = 1; any_dirty = true; }
        for ( uint32_t k = i_off[sr]; k < i_off[sr + 1]; ++k ) { dirty_rows[i_nbr[k]] = 1; any_dirty = true; }
    }

    while ( any_dirty )
    {
        any_dirty = false;
        for ( size_t row_idx = 0; row_idx < pa; ++row_idx )
        {
            if ( !dirty_rows[row_idx] ) continue;
            dirty_rows[row_idx] = 0;
            bool changed = false;
            if ( !process_row( row_idx, changed ) ) return false;
            if ( changed )
            {
                for ( uint32_t k = o_off[row_idx]; k < o_off[row_idx + 1]; ++k ) { dirty_rows[o_nbr[k]] = 1; any_dirty = true; }
                for ( uint32_t k = i_off[row_idx]; k < i_off[row_idx + 1]; ++k ) { dirty_rows[i_nbr[k]] = 1; any_dirty = true; }
            }
        }
    }
    return true;
}

template <bool SingleWord, typename Visitor>
bool
UllmannSGIso::next_node_visit_impl ( size_t d, Visitor & visitor, size_t & visited_count )
{
    const auto & gb_nodes = Gb_ptr->node_vector();
    const bool wildcard_bond = (row_wildcard_bond[d] != 0);
    const bool check_siblings = (sib_off[d] != sib_off[d + 1]);
    const bool is_leaf = (d + 1 == pa);

    auto unwind = [&]( size_t mark ) {
        while ( undo_trail.size() > mark )
        {
            const auto & e = undo_trail.back();
            M_bits[e.idx] = e.val;
            undo_trail.pop_back();
        }
    };

    if constexpr ( SingleWord )
    {
        const uint64_t orig_row = M_bits[d];
        uint64_t avail = wildcard_bond ? orig_row : (orig_row & ~used_bits[0]);
        while ( avail )
        {
            const unsigned b = ctz64( avail );
            avail &= avail - 1;
            Node * node_b = gb_nodes[b];
            if ( check_siblings && sibling_bond_uses_target( d, node_b ) )
                continue;

            const size_t mark = undo_trail.size();
            const uint64_t bitm = (1ULL << b);
            bool refined = true;
            if ( orig_row != bitm )
            {
                undo_trail.push_back( TrailEntry{ static_cast<uint32_t>(d), orig_row } );
                M_bits[d] = bitm;
                if ( ga_has_edges ) refined = refine_M_1w( static_cast<int>(d), true );
            }
            if ( refined )
            {
                cur_map[d] = node_b;
                if ( !wildcard_bond ) used_bits[0] |= bitm;

                bool keep_going = true;
                if ( !is_leaf )
                {
                    keep_going = next_node_visit_impl<true>( d + 1, visitor, visited_count );
                }
                else
                {
                    ++visited_count;
                    keep_going = visitor( cur_map.data(), pa );
                    if ( max_maps_ > 0 && visited_count >= max_maps_ )
                        keep_going = false;
                }

                cur_map[d] = nullptr;
                if ( !wildcard_bond ) used_bits[0] &= ~bitm;
                if ( !keep_going ) { unwind( mark ); return false; }
            }
            unwind( mark );
        }
    }
    else
    {
        const size_t base_idx = d * nWords;
        // Copy just the single row d (tiny, nWords words) to iterate safely while M_bits mutates.
        uint64_t row_snap_stack[8];
        std::vector<uint64_t> row_snap_heap;
        uint64_t * row_snap = row_snap_stack;
        if ( nWords > 8 ) { row_snap_heap.resize( nWords ); row_snap = row_snap_heap.data(); }
        std::memcpy( row_snap, M_bits.data() + base_idx, nWords * sizeof(uint64_t) );

        for ( size_t w = 0; w < nWords; ++w )
        {
            uint64_t avail = wildcard_bond ? row_snap[w] : (row_snap[w] & ~used_bits[w]);
            while ( avail )
            {
                const unsigned bit = ctz64( avail );
                avail &= avail - 1;
                const size_t b = (w << 6) + bit;
                Node * node_b = gb_nodes[b];
                if ( check_siblings && sibling_bond_uses_target( d, node_b ) )
                    continue;

                const size_t mark = undo_trail.size();
                const uint64_t bitm = (1ULL << bit);
                bool changed_row = false;
                for ( size_t ww = 0; ww < nWords; ++ww )
                {
                    const uint64_t target_w = (ww == w) ? bitm : 0ULL;
                    if ( M_bits[base_idx + ww] != target_w )
                    {
                        undo_trail.push_back( TrailEntry{ static_cast<uint32_t>(base_idx + ww), M_bits[base_idx + ww] } );
                        M_bits[base_idx + ww] = target_w;
                        changed_row = true;
                    }
                }
                const bool refined = (!ga_has_edges || !changed_row) || refine_M_mw( static_cast<int>(d), true );
                if ( refined )
                {
                    cur_map[d] = node_b;
                    if ( !wildcard_bond ) used_bits[w] |= bitm;

                    bool keep_going = true;
                    if ( !is_leaf )
                    {
                        keep_going = next_node_visit_impl<false>( d + 1, visitor, visited_count );
                    }
                    else
                    {
                        ++visited_count;
                        keep_going = visitor( cur_map.data(), pa );
                        if ( max_maps_ > 0 && visited_count >= max_maps_ )
                            keep_going = false;
                    }

                    cur_map[d] = nullptr;
                    if ( !wildcard_bond ) used_bits[w] &= ~bitm;
                    if ( !keep_going ) { unwind( mark ); return false; }
                }
                unwind( mark );
            }
        }
    }

    return true;
}

// Mode: 0 = Visitor callback, 1 = Count-only (O(1) leaf popcnt), 2 = Exists-only (first match)
template <bool SingleWord, int Mode, typename Visitor>
bool
UllmannSGIso::direct_ri_search ( const uint32_t * ord,
                                 const uint32_t * bk_out_off, const uint32_t * bk_out_nbr,
                                 const uint32_t * bk_in_off, const uint32_t * bk_in_nbr,
                                 size_t d, uint64_t used0, Visitor & visitor, size_t & visited_count )
{
    const auto & gb_nodes = Gb_ptr->node_vector();
    const uint32_t row = ord[d];
    const bool wildcard_bond = (row_wildcard_bond[row] != 0);
    const bool check_siblings = (sib_off[row] != sib_off[row + 1]);
    const bool is_leaf = (d + 1 == pa);
    const uint32_t bo0 = bk_out_off[d], bo1 = bk_out_off[d + 1];
    const uint32_t bi0 = bk_in_off[d],  bi1 = bk_in_off[d + 1];

    if constexpr ( SingleWord )
    {
        uint64_t avail = wildcard_bond ? M_bits[row] : (M_bits[row] & ~used0);
        for ( uint32_t k = bo0; k < bo1; ++k )
            avail &= gb_in_bits_ptr[cur_b_idx[bk_out_nbr[k]]];
        for ( uint32_t k = bi0; k < bi1; ++k )
            avail &= gb_out_bits_ptr[cur_b_idx[bk_in_nbr[k]]];
        if ( avail == 0 ) return true;

        if ( is_leaf )
        {
            if constexpr ( Mode == 1 )
            {
                if ( !check_siblings )
                {
                    visited_count += popcnt64( avail );
                    if ( max_maps_ > 0 && visited_count >= max_maps_ )
                    {
                        visited_count = max_maps_;
                        return false;
                    }
                    return true;
                }
                while ( avail )
                {
                    const unsigned b = ctz64( avail );
                    avail &= avail - 1;
                    if ( sibling_bond_uses_target( row, gb_nodes[b] ) ) continue;
                    ++visited_count;
                    if ( max_maps_ > 0 && visited_count >= max_maps_ ) return false;
                }
                return true;
            }
            else if constexpr ( Mode == 2 )
            {
                if ( !check_siblings )
                {
                    visited_count = 1;
                    return false;
                }
                while ( avail )
                {
                    const unsigned b = ctz64( avail );
                    avail &= avail - 1;
                    if ( sibling_bond_uses_target( row, gb_nodes[b] ) ) continue;
                    visited_count = 1;
                    return false;
                }
                return true;
            }
            else
            {
                while ( avail )
                {
                    const unsigned b = ctz64( avail );
                    avail &= avail - 1;
                    Node * node_b = gb_nodes[b];
                    if ( check_siblings && sibling_bond_uses_target( row, node_b ) ) continue;
                    cur_map[row] = node_b;
                    ++visited_count;
                    bool keep_going = visitor( cur_map.data(), pa );
                    cur_map[row] = nullptr;
                    if ( max_maps_ > 0 && visited_count >= max_maps_ ) keep_going = false;
                    if ( !keep_going ) return false;
                }
                return true;
            }
        }

        while ( avail )
        {
            const unsigned b = ctz64( avail );
            avail &= avail - 1;
            Node * node_b = (Mode == 0 || ga_has_siblings) ? gb_nodes[b] : nullptr;
            if ( check_siblings && sibling_bond_uses_target( row, node_b ) ) continue;

            if ( Mode == 0 || ga_has_siblings ) cur_map[row] = node_b;
            cur_b_idx[row] = b;
            const uint64_t next_used0 = wildcard_bond ? used0 : (used0 | (1ULL << b));

            const bool keep_going = direct_ri_search<true, Mode>(
                ord, bk_out_off, bk_out_nbr, bk_in_off, bk_in_nbr,
                d + 1, next_used0, visitor, visited_count );

            if ( Mode == 0 || ga_has_siblings ) cur_map[row] = nullptr;
            if ( !keep_going ) return false;
        }
        return true;
    }
    else
    {
        const uint64_t * row_bits = M_bits.data() + static_cast<size_t>(row) * nWords;
        for ( size_t w = 0; w < nWords; ++w )
        {
            uint64_t avail = wildcard_bond ? row_bits[w] : (row_bits[w] & ~used_bits[w]);
            if ( avail == 0 ) continue;
            for ( uint32_t k = bo0; k < bo1; ++k )
            {
                avail &= gb_in_bits_ptr[static_cast<size_t>(cur_b_idx[bk_out_nbr[k]]) * nWords + w];
                if ( avail == 0 ) break;
            }
            if ( avail == 0 ) continue;
            for ( uint32_t k = bi0; k < bi1; ++k )
            {
                avail &= gb_out_bits_ptr[static_cast<size_t>(cur_b_idx[bk_in_nbr[k]]) * nWords + w];
                if ( avail == 0 ) break;
            }
            if ( avail == 0 ) continue;

            if ( is_leaf )
            {
                if constexpr ( Mode == 1 )
                {
                    if ( !check_siblings )
                    {
                        visited_count += popcnt64( avail );
                        if ( max_maps_ > 0 && visited_count >= max_maps_ )
                        {
                            visited_count = max_maps_;
                            return false;
                        }
                        continue;
                    }
                    while ( avail )
                    {
                        const unsigned bit = ctz64( avail );
                        avail &= avail - 1;
                        if ( sibling_bond_uses_target( row, gb_nodes[(w << 6) + bit] ) ) continue;
                        ++visited_count;
                        if ( max_maps_ > 0 && visited_count >= max_maps_ ) return false;
                    }
                    continue;
                }
                else if constexpr ( Mode == 2 )
                {
                    if ( !check_siblings ) { visited_count = 1; return false; }
                    while ( avail )
                    {
                        const unsigned bit = ctz64( avail );
                        avail &= avail - 1;
                        if ( sibling_bond_uses_target( row, gb_nodes[(w << 6) + bit] ) ) continue;
                        visited_count = 1;
                        return false;
                    }
                    continue;
                }
            }

            while ( avail )
            {
                const unsigned bit = ctz64( avail );
                avail &= avail - 1;
                const uint32_t b = static_cast<uint32_t>((w << 6) + bit);
                Node * node_b = (Mode == 0 || ga_has_siblings) ? gb_nodes[b] : nullptr;
                if ( check_siblings && sibling_bond_uses_target( row, node_b ) ) continue;

                if ( Mode == 0 || ga_has_siblings ) cur_map[row] = node_b;
                cur_b_idx[row] = b;
                const uint64_t bitm = (1ULL << bit);
                if ( !wildcard_bond ) used_bits[w] |= bitm;

                bool keep_going = true;
                if ( !is_leaf )
                {
                    keep_going = direct_ri_search<false, Mode>(
                        ord, bk_out_off, bk_out_nbr, bk_in_off, bk_in_nbr,
                        d + 1, 0ULL, visitor, visited_count );
                }
                else
                {
                    ++visited_count;
                    keep_going = visitor( cur_map.data(), pa );
                    if ( max_maps_ > 0 && visited_count >= max_maps_ ) keep_going = false;
                }

                if ( Mode == 0 || ga_has_siblings ) cur_map[row] = nullptr;
                if ( !wildcard_bond ) used_bits[w] &= ~bitm;
                if ( !keep_going ) return false;
            }
        }
        return true;
    }
}

void
UllmannSGIso::build_walk_plan ( uint32_t seed )
{
    if ( walk_plan.seed == seed ) return;
    walk_plan.seed = seed;
    walk_plan.extra_out_nbr.clear();
    walk_plan.extra_in_nbr.clear();
    walk_plan.same_type_prev.clear();

    uint8_t pos[64];
    uint8_t back_deg[64] = {};
    uint64_t unplaced = (pa == 64) ? ~0ULL : ((1ULL << pa) - 1ULL);
    uint64_t frontier = 0;

    // Build connected RI walk order starting from `seed`, preferring:
    // (1) higher back_deg (closes cycles immediately!),
    // (2) in-edge parent (component->molecule or bond->component has tiny in_degree 1-2!),
    // (3) concrete state / non-wildcard,
    // (4) higher total degree.
    for ( size_t step = 0; step < pa; ++step )
    {
        uint32_t best = seed;
        if ( step > 0 )
        {
            uint64_t scan = frontier;
            int64_t best_sc = -1;
            while ( scan )
            {
                const uint32_t v = ctz64( scan );
                scan &= scan - 1;
                const uint32_t bd = back_deg[v];
                const int64_t non_wild = (row_wildcard_bond[v] == 0) ? 1 : 0;
                const int64_t concrete = (row_match_kind[v] == 2) ? 2 : ((row_match_kind[v] == 0) ? 1 : 0);
                // Check if v has an already-placed out-neighbor (meaning we walk via edges_in, degree 1-2!)
                int64_t has_in_walk = 0;
                for ( uint32_t k = ga_out_off[v]; k < ga_out_off[v + 1]; ++k )
                {
                    if ( !(unplaced & (1ULL << ga_out_nbrs[k])) ) { has_in_walk = 1; break; }
                }
                const int64_t sc = (static_cast<int64_t>(bd) << 30)
                                 + (non_wild << 24)
                                 + (concrete << 20)
                                 + (has_in_walk << 16)
                                 + static_cast<int64_t>(ga_total_deg[v]);
                if ( sc > best_sc ) { best_sc = sc; best = v; }
            }
        }
        unplaced &= ~(1ULL << best);
        frontier = (frontier | ga_nbr_mask[best]) & unplaced;
        walk_plan.ord[step] = best;
        pos[best] = static_cast<uint8_t>(step);
        for ( uint32_t k = ga_out_off[best]; k < ga_out_off[best + 1]; ++k ) ++back_deg[ga_out_nbrs[k]];
        for ( uint32_t k = ga_in_off[best]; k < ga_in_off[best + 1]; ++k ) ++back_deg[ga_in_nbrs[k]];
    }

    // For each depth d >= 1, pick the parent edge with minimum expected target branching
    // (prefer `u -> p` via `p->edges_in` since target in_degree is 1-2 vs molecule out_degree 2-6!),
    // put all other backward edges into extra_out/extra_in, and collect earlier same-type non-wild rows!
    for ( size_t d = 0; d < pa; ++d )
    {
        const uint32_t u = walk_plan.ord[d];
        walk_plan.extra_out_off[d] = static_cast<uint32_t>(walk_plan.extra_out_nbr.size());
        walk_plan.extra_in_off[d]  = static_cast<uint32_t>(walk_plan.extra_in_nbr.size());
        walk_plan.same_type_off[d] = static_cast<uint32_t>(walk_plan.same_type_prev.size());

        if ( d > 0 )
        {
            uint32_t par = UINT32_MAX;
            uint8_t par_is_out = 0;
            // Prefer u -> p (walk p->edges_in) first!
            for ( uint32_t k = ga_out_off[u]; k < ga_out_off[u + 1]; ++k )
            {
                const uint32_t nb = ga_out_nbrs[k];
                if ( pos[nb] < d )
                {
                    if ( par == UINT32_MAX ) { par = nb; par_is_out = 0; }
                    else walk_plan.extra_out_nbr.push_back( nb );
                }
            }
            for ( uint32_t k = ga_in_off[u]; k < ga_in_off[u + 1]; ++k )
            {
                const uint32_t nb = ga_in_nbrs[k];
                if ( pos[nb] < d )
                {
                    if ( par == UINT32_MAX ) { par = nb; par_is_out = 1; }
                    else walk_plan.extra_in_nbr.push_back( nb );
                }
            }
            walk_plan.parent[d] = par;
            walk_plan.parent_is_out[d] = par_is_out;

            if ( row_wildcard_bond[u] == 0 )
            {
                const uint32_t didx = row_demand_idx[u];
                for ( size_t prev = 0; prev < d; ++prev )
                {
                    const uint32_t pr = walk_plan.ord[prev];
                    if ( row_wildcard_bond[pr] == 0 && row_demand_idx[pr] == didx )
                        walk_plan.same_type_prev.push_back( pr );
                }
            }
        }
        else
        {
            walk_plan.parent[0] = UINT32_MAX;
            walk_plan.parent_is_out[0] = 0;
        }
    }
    walk_plan.extra_out_off[pa] = static_cast<uint32_t>(walk_plan.extra_out_nbr.size());
    walk_plan.extra_in_off[pa]  = static_cast<uint32_t>(walk_plan.extra_in_nbr.size());
    walk_plan.same_type_off[pa] = static_cast<uint32_t>(walk_plan.same_type_prev.size());
}

template <bool CheckBng>
inline bool
UllmannSGIso::node_matches_row ( size_t row, const Node * nb ) const
{
    const NodeType * type_a = row_type[row];
    const NodeType * type_b = &nb->get_type();
    if ( type_b != type_a )
    {
        if ( type_b->type_hash() != row_type_hash[row] || !type_a->equals_slow( *type_b ) )
            return false;
    }
    const size_t in_b = nb->in_degree();
    const size_t out_b = nb->out_degree();
    if ( row_in_deg[row] > in_b || row_req_out_deg[row] > out_b )
        return false;
    if constexpr ( CheckBng )
    {
        const uint16_t max_out = row_max_bond_out_[row];
        if ( out_b > max_out && countBondOutEdgesFast( *nb ) > max_out )
            return false;
        if ( type_b != type_a )
        {
            const uint8_t role_a = row_role_req_[row];
            if ( role_a == 1 && in_b != 0 && !isBngMoleculeNodeFast( *nb, static_cast<uint16_t>(in_b) ) )
                return false;
            if ( role_a == 2 && in_b == 0 && isBngMoleculeNodeFast( *nb, 0 ) )
                return false;
        }
    }
    const uint8_t mk = row_match_kind[row];
    if ( mk == 1 )
    {
        if ( &nb->get_state().get_type() == row_state_type[row] ) return true;
        return rowOrder[row]->matches_without_type_check( *nb );
    }
    if ( mk == 2 )
    {
        const LabelState * la = row_label_state[row];
        const State & sb = nb->get_state();
        if ( &sb == la ) return true;
        if ( &sb.get_type() == row_state_type[row] )
            return la->equals_same_type( static_cast<const LabelState &>(sb) );
        return rowOrder[row]->matches_without_type_check( *nb );
    }
    return rowOrder[row]->matches_without_type_check( *nb );
}

template <int Mode, bool CheckBng, typename Visitor>
bool
UllmannSGIso::ptr_walk_dfs ( size_t d, Visitor & visitor, size_t & visited_count )
{
    const uint32_t u = walk_plan.ord[d];
    const Node * pnode = cur_map[walk_plan.parent[d]];
    const bool walk_out = (walk_plan.parent_is_out[d] != 0);
    const bool is_leaf = (d + 1 == pa);
    const uint32_t st0 = walk_plan.same_type_off[d], st1 = walk_plan.same_type_off[d + 1];
    const uint32_t eo0 = walk_plan.extra_out_off[d], eo1 = walk_plan.extra_out_off[d + 1];
    const uint32_t ei0 = walk_plan.extra_in_off[d],  ei1 = walk_plan.extra_in_off[d + 1];
    const bool check_sibs = (sib_off[u] != sib_off[u + 1]);

    auto try_candidate = [&]( Node * nb ) -> bool {
        if ( !node_matches_row<CheckBng>( u, nb ) ) return true;
        for ( uint32_t k = st0; k < st1; ++k )
        {
            if ( cur_map[walk_plan.same_type_prev[k]] == nb ) return true;
        }
        if ( check_sibs && sibling_bond_uses_target( u, nb ) ) return true;
        for ( uint32_t k = eo0; k < eo1; ++k )
        {
            if ( nb->find_out_edge( cur_map[walk_plan.extra_out_nbr[k]] ) == nb->edges_out_end() )
                return true;
        }
        for ( uint32_t k = ei0; k < ei1; ++k )
        {
            if ( nb->find_in_edge( cur_map[walk_plan.extra_in_nbr[k]] ) == nb->edges_in_end() )
                return true;
        }

        if ( is_leaf )
        {
            if constexpr ( Mode == 2 )
            {
                visited_count = 1;
                return false;
            }
            else if constexpr ( Mode == 1 )
            {
                ++visited_count;
                if ( max_maps_ > 0 && visited_count >= max_maps_ ) return false;
                return true;
            }
            else
            {
                cur_map[u] = nb;
                ++visited_count;
                bool keep_going = visitor( cur_map.data(), pa );
                cur_map[u] = nullptr;
                if ( max_maps_ > 0 && visited_count >= max_maps_ ) keep_going = false;
                return keep_going;
            }
        }

        cur_map[u] = nb;
        const bool keep_going = ptr_walk_dfs<Mode, CheckBng>( d + 1, visitor, visited_count );
        cur_map[u] = nullptr;
        return keep_going;
    };

    if ( walk_out )
    {
        for ( auto it = pnode->edges_out_begin(); it != pnode->edges_out_end(); ++it )
        {
            if ( !try_candidate( *it ) ) return false;
        }
    }
    else
    {
        for ( auto it = pnode->edges_in_begin(); it != pnode->edges_in_end(); ++it )
        {
            if ( !try_candidate( *it ) ) return false;
        }
    }
    return true;
}

bool
UllmannSGIso::check_type_demands ( const PatternGraphMatchIndex & gidx,
                                   const PatternGraphMatchIndex::TypeBucket ** demand_bkts ) const
{
    const size_t n_demands = type_demands.size();
    for ( size_t j = 0; j < n_demands; ++j )
    {
        const auto & td = type_demands[j];
        const PatternGraphMatchIndex::TypeBucket * bkt = td.is_bond
            ? (gidx.bond_bucket_idx >= 0 ? &gidx.buckets[static_cast<size_t>(gidx.bond_bucket_idx)] : nullptr)
            : gidx.find_bucket( td.type_hash );
        if ( bkt == nullptr || (bkt->end - bkt->start) < td.min_count || bkt->mol_count < td.min_mol_count )
            return false;
        demand_bkts[j] = bkt;
    }
    return true;
}

template <int Mode, typename Visitor>
size_t
UllmannSGIso::run_ptr_walk_impl ( const PatternGraphMatchIndex & gidx,
                                  const PatternGraphMatchIndex::TypeBucket * const * demand_bkts,
                                  Visitor & visitor )
{
    auto dispatch_dfs = [&]( uint32_t seed, Node * seed_node, size_t & visited_count ) -> bool {
        cur_map[seed] = seed_node;
        const bool kg = has_bng_filters_
            ? ptr_walk_dfs<Mode, true>( 1, visitor, visited_count )
            : ptr_walk_dfs<Mode, false>( 1, visitor, visited_count );
        cur_map[seed] = nullptr;
        return kg;
    };

    // Pinned single-constraint fast path (e.g., countPatternMatchesForScopedMolecule)
    if ( constraints_.size() == 1 )
    {
        const uint32_t seed = static_cast<uint32_t>(constraints_[0].first);
        const Node * pinned = constraints_[0].second;
        if ( pinned == nullptr ) return 0;
        const bool ok_seed = has_bng_filters_
            ? node_matches_row<true>( seed, pinned )
            : node_matches_row<false>( seed, pinned );
        if ( !ok_seed ) return 0;
        const auto * bkt = demand_bkts[row_demand_idx[seed]];
        bool in_gb = false;
        for ( uint32_t k = bkt->start; k < bkt->end; ++k )
        {
            if ( gidx.entries[k].node == pinned ) { in_gb = true; break; }
        }
        if ( !in_gb ) return 0;

        build_walk_plan( seed );
        if ( cur_map.size() < pa ) cur_map.assign( pa, nullptr );
        size_t visited_count = 0;
        dispatch_dfs( seed, const_cast<Node*>(pinned), visited_count );
        return visited_count;
    }

    // Zero-probe, zero-copy seed selection: choose rarest non-wildcard bucket (favoring concrete states).
    uint32_t seed = 0;
    uint64_t best_cost = UINT64_MAX;
    for ( size_t r = 0; r < pa; ++r )
    {
        if ( row_wildcard_bond[r] != 0 ) continue;
        const auto * bkt = demand_bkts[row_demand_idx[r]];
        const uint64_t sz = static_cast<uint64_t>(bkt->end - bkt->start);
        uint64_t eff = sz * 6;
        if ( row_match_kind[r] == 2 ) eff = sz * 2;
        else if ( row_match_kind[r] == 0 ) eff = sz * 3;
        if ( row_type[r]->is_bond_type() ) eff += 2;
        const uint64_t cost = (eff << 16) + (0xFFFFu - static_cast<uint64_t>(ga_total_deg[r]));
        if ( cost < best_cost ) { best_cost = cost; seed = static_cast<uint32_t>(r); }
    }

    build_walk_plan( seed );
    if ( cur_map.size() < pa ) cur_map.assign( pa, nullptr );

    const auto * bkt = demand_bkts[row_demand_idx[seed]];
    const auto * entries = gidx.entries.data();
    size_t visited_count = 0;
    if ( has_bng_filters_ )
    {
        for ( uint32_t k = bkt->start; k < bkt->end; ++k )
        {
            Node * nb = const_cast<Node*>(entries[k].node);
            if ( !node_matches_row<true>( seed, nb ) ) continue;
            cur_map[seed] = nb;
            const bool kg = ptr_walk_dfs<Mode, true>( 1, visitor, visited_count );
            cur_map[seed] = nullptr;
            if ( !kg ) break;
        }
    }
    else
    {
        for ( uint32_t k = bkt->start; k < bkt->end; ++k )
        {
            Node * nb = const_cast<Node*>(entries[k].node);
            if ( !node_matches_row<false>( seed, nb ) ) continue;
            cur_map[seed] = nb;
            const bool kg = ptr_walk_dfs<Mode, false>( 1, visitor, visited_count );
            cur_map[seed] = nullptr;
            if ( !kg ) break;
        }
    }
    return visited_count;
}

template <int Mode, typename Visitor>
size_t
UllmannSGIso::run_search_impl ( Visitor & visitor )
{
    if ( pa == 0 || pb == 0 || Gb_ptr == nullptr ) return 0;

    build_ga_metadata();
    if ( pb < min_target_nodes ) return 0;

    // Check unique type_demands ONCE (O(1) pigeonhole bail-out BEFORE build_ga_adjacency)!
    const auto & gidx = Gb_ptr->match_index();
    const size_t n_demands = type_demands.size();
    const PatternGraphMatchIndex::TypeBucket * demand_bkt_stack[64];
    std::vector<const PatternGraphMatchIndex::TypeBucket *> demand_bkt_heap;
    const PatternGraphMatchIndex::TypeBucket ** demand_bkts = demand_bkt_stack;
    if ( n_demands > 64 ) { demand_bkt_heap.resize( n_demands ); demand_bkts = demand_bkt_heap.data(); }
    if ( !check_type_demands( gidx, demand_bkts ) ) return 0;

    // 1-node pattern fast path
    if ( pa == 1 )
    {
        if ( !build_M0( gidx, demand_bkts ) ) return 0;
        if constexpr ( Mode == 2 ) return 1;
        if constexpr ( Mode == 1 )
        {
            size_t cnt = 0;
            for ( size_t w = 0; w < nWords; ++w ) cnt += popcnt64( M_bits[w] );
            return (max_maps_ > 0 && cnt > max_maps_) ? max_maps_ : cnt;
        }
        const auto & gb_nodes = Gb_ptr->node_vector();
        cur_map.resize( 1 );
        size_t visited_count = 0;
        for ( size_t w = 0; w < nWords; ++w )
        {
            uint64_t avail = M_bits[w];
            while ( avail )
            {
                const unsigned bit = ctz64( avail );
                avail &= avail - 1;
                cur_map[0] = gb_nodes[(w << 6) + bit];
                ++visited_count;
                if ( !visitor( cur_map.data(), 1 ) ) return visited_count;
                if ( max_maps_ > 0 && visited_count >= max_maps_ ) return visited_count;
            }
        }
        return visited_count;
    }

    build_ga_adjacency();

    // Adaptive Hybrid Dispatch:
    // 1. Direct Pointer-Walk for single-pinned connected patterns (e.g. scoped local functions)
    //    AND for single-word (pb <= 64) tree-structured connected patterns without duplicate child sites!
    // 2. Bit-parallel MRV-RI engine for multi-word (pb > 64), duplicate-site, cyclic, or disconnected patterns!
    if ( ga_is_connected && !ga_has_self_loop &&
         (constraints_.size() == 1 || (constraints_.empty() && nWords == 1 && ga_is_tree && !ga_has_dup_sites)) )
    {
        return run_ptr_walk_impl<Mode>( gidx, demand_bkts, visitor );
    }

    if ( !build_M0( gidx, demand_bkts ) ) return 0;

    const bool single_word = (nWords == 1);
    bool did_init_refine = false;
    if ( ga_has_edges )
    {
        build_gb_adjacency();
        if ( single_word || pa > 64 || ga_has_self_loop )
        {
            if ( single_word ? !refine_M_1w( -1, false ) : !refine_M_mw( -1, false ) ) return 0;
            did_init_refine = true;
        }
    }

    if ( Mode == 0 || ga_has_siblings || pa > 64 ) cur_map.assign( pa, nullptr );
    if ( !single_word || pa > 64 ) used_bits.assign( nWords, 0ULL );

    if ( pa <= 64 )
    {
        uint32_t dom_cnt[64];
        bool all_singleton = true;
        uint32_t seed = 0;
        uint32_t seed_cnt = 0xFFFFFFFFu;
        uint32_t seed_deg = 0;
        for ( size_t r = 0; r < pa; ++r )
        {
            uint32_t c = 0;
            if ( single_word ) c = popcnt64( M_bits[r] );
            else {
                const uint64_t * rp = M_bits.data() + r * nWords;
                for ( size_t w = 0; w < nWords; ++w ) c += popcnt64( rp[w] );
            }
            dom_cnt[r] = c;
            if ( c != 1 ) all_singleton = false;
            const uint32_t deg = ga_total_deg[r];
            if ( c < seed_cnt || (c == seed_cnt && deg > seed_deg) )
            {
                seed_cnt = c;
                seed_deg = deg;
                seed = static_cast<uint32_t>(r);
            }
        }

        if ( all_singleton )
        {
            const auto & gb_nodes = Gb_ptr->node_vector();
            uint32_t b_idx_arr[64];
            uint64_t u0 = 0;
            bool ok = true;
            for ( size_t r = 0; r < pa; ++r )
            {
                uint32_t b = 0;
                if ( single_word ) b = ctz64( M_bits[r] );
                else {
                    const uint64_t * rp = M_bits.data() + r * nWords;
                    for ( size_t w = 0; w < nWords; ++w )
                    {
                        if ( rp[w] ) { b = static_cast<uint32_t>((w << 6) + ctz64( rp[w] )); break; }
                    }
                }
                b_idx_arr[r] = b;
                const bool wb = (row_wildcard_bond[r] != 0);
                if ( !wb )
                {
                    if ( single_word )
                    {
                        const uint64_t bitm = (1ULL << b);
                        if ( u0 & bitm ) { ok = false; break; }
                        u0 |= bitm;
                    }
                    else
                    {
                        const uint64_t bitm = (1ULL << (b & 63));
                        if ( used_bits[b >> 6] & bitm ) { ok = false; break; }
                        used_bits[b >> 6] |= bitm;
                    }
                }
                if ( Mode == 0 || ga_has_siblings )
                {
                    Node * nb = gb_nodes[b];
                    if ( sib_off[r] != sib_off[r + 1] && sibling_bond_uses_target( r, nb ) ) { ok = false; break; }
                    cur_map[r] = nb;
                }
            }
            if ( ok && ga_has_edges && !did_init_refine )
            {
                for ( size_t r = 0; r < pa && ok; ++r )
                {
                    const uint32_t br = b_idx_arr[r];
                    const uint64_t * out_r = gb_out_bits_ptr + static_cast<size_t>(br) * nWords;
                    for ( uint32_t k = ga_out_off[r]; k < ga_out_off[r + 1]; ++k )
                    {
                        const uint32_t bn = b_idx_arr[ga_out_nbrs[k]];
                        if ( (out_r[bn >> 6] & (1ULL << (bn & 63))) == 0 ) { ok = false; break; }
                    }
                }
            }
            if ( !ok ) return 0;
            if constexpr ( Mode == 0 ) visitor( cur_map.data(), pa );
            return 1;
        }

        if ( cur_b_idx.size() < pa ) cur_b_idx.resize( pa );
        size_t visited_count = 0;

        // Dynamic MRV-seeded connected RI order on the stack
        uint32_t ord[64];
        uint8_t pos[64];
        uint8_t back_deg[64] = {};
        uint64_t unplaced = (pa == 64) ? ~0ULL : ((1ULL << pa) - 1ULL);
        uint64_t frontier = 0;

        for ( size_t step = 0; step < pa; ++step )
        {
            uint32_t best = 0;
            if ( step == 0 )
            {
                best = seed;
            }
            else
            {
                uint64_t scan = frontier ? frontier : unplaced;
                int64_t best_score = -1;
                while ( scan )
                {
                    const uint32_t v = ctz64( scan );
                    scan &= scan - 1;
                    const uint32_t c = dom_cnt[v];
                    const uint32_t bd = back_deg[v];
                    const uint32_t deg = ga_total_deg[v];
                    int64_t sc = 0;
                    if ( c == 1 ) sc += (1LL << 48);
                    sc += (static_cast<int64_t>(bd) << 30);
                    sc += (static_cast<int64_t>(c < 1024 ? (1024 - c) : 0) << 16);
                    sc += static_cast<int64_t>(deg);
                    if ( sc > best_score ) { best_score = sc; best = v; }
                }
            }
            unplaced &= ~(1ULL << best);
            frontier = (frontier | ga_nbr_mask[best]) & unplaced;
            ord[step] = best;
            pos[best] = static_cast<uint8_t>(step);
            for ( uint32_t k = ga_out_off[best]; k < ga_out_off[best + 1]; ++k ) ++back_deg[ga_out_nbrs[k]];
            for ( uint32_t k = ga_in_off[best]; k < ga_in_off[best + 1]; ++k ) ++back_deg[ga_in_nbrs[k]];
        }

        uint32_t bk_out_off[65];
        uint32_t bk_in_off[65];
        uint32_t bk_out_stack[256];
        uint32_t bk_in_stack[256];
        std::vector<uint32_t> bk_out_heap, bk_in_heap;
        uint32_t * bk_out_nbr = bk_out_stack;
        uint32_t * bk_in_nbr = bk_in_stack;
        if ( ga_out_nbrs.size() > 256 ) { bk_out_heap.resize( ga_out_nbrs.size() ); bk_out_nbr = bk_out_heap.data(); }
        if ( ga_in_nbrs.size() > 256 ) { bk_in_heap.resize( ga_in_nbrs.size() ); bk_in_nbr = bk_in_heap.data(); }
        uint32_t bo_len = 0, bi_len = 0;
        for ( size_t d = 0; d < pa; ++d )
        {
            const uint32_t u = ord[d];
            bk_out_off[d] = bo_len;
            for ( uint32_t k = ga_out_off[u]; k < ga_out_off[u + 1]; ++k )
            {
                const uint32_t nb = ga_out_nbrs[k];
                if ( pos[nb] < d ) bk_out_nbr[bo_len++] = nb;
            }
            bk_in_off[d] = bi_len;
            for ( uint32_t k = ga_in_off[u]; k < ga_in_off[u + 1]; ++k )
            {
                const uint32_t nb = ga_in_nbrs[k];
                if ( pos[nb] < d ) bk_in_nbr[bi_len++] = nb;
            }
        }
        bk_out_off[pa] = bo_len;
        bk_in_off[pa] = bi_len;

        if ( single_word )
            direct_ri_search<true, Mode>(
                ord, bk_out_off, bk_out_nbr, bk_in_off, bk_in_nbr, 0, 0ULL, visitor, visited_count );
        else
            direct_ri_search<false, Mode>(
                ord, bk_out_off, bk_out_nbr, bk_in_off, bk_in_nbr, 0, 0ULL, visitor, visited_count );
        return visited_count;
    }

    undo_trail.clear();
    if ( undo_trail.capacity() < pa * 4 ) undo_trail.reserve( pa * 4 );

    size_t visited_count = 0;
    if ( single_word )
        next_node_visit_impl<true>( 0, visitor, visited_count );
    else
        next_node_visit_impl<false>( 0, visitor, visited_count );
    return visited_count;
}

size_t
UllmannSGIso::for_each_match ( const std::function<bool(Node * const *, size_t)> & visitor )
{
    return run_search_impl<0>( visitor );
}

size_t
UllmannSGIso::count_matches ( )
{
    auto noop = []( Node * const *, size_t ) -> bool { return true; };
    return run_search_impl<1>( noop );
}

bool
UllmannSGIso::has_match ( )
{
    auto stop = []( Node * const *, size_t ) -> bool { return false; };
    return run_search_impl<2>( stop ) > 0;
}

size_t
UllmannSGIso::find_maps ( List <Map> & maps )
{
    return for_each_match( [this, &maps]( Node * const *, size_t ) -> bool {
        maps.deposit_back( new Map( materialize_map() ) );
        return true;
    } );
}

bool
UllmannSGIso::find_first_map ( const std::function<bool(const Map&)> & accept )
{
    bool found = false;
    for_each_match( [this, &accept, &found]( Node * const *, size_t ) -> bool {
        if ( accept( materialize_map() ) )
        {
            found = true;
            return false;
        }
        return true;
    } );
    return found;
}
