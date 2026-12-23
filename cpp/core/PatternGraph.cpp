/*
 * PatternGraph.cpp
 *
 *  Created on: May 11, 2010
 *      Author: justin
 */

#include "BNGcore.hpp"
#include "Ullmann.hpp"
#include "nausparse.h"  /* which includes nauty.h */
#include <algorithm>
#include <charconv>
#include <iostream>
#include <mutex>
#include <set>
using namespace BNGcore;

namespace {

inline void appendInt(std::string& out, int value) {
    char buf[16];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), value);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        out += std::to_string(value);
    }
}

// Nauty 2.4 stores working buffers and graph state in file-scope static globals
// (g, canong, orbits, stats, defltwork, workperm, etc.). Serialize calls across
// threads when independent models run under py::gil_scoped_release.
std::mutex g_nautyMutex;
std::atomic<uint64_t> g_nextPatternGraphVersion{ 1 };

} // namespace

uint64_t
PatternGraph::next_structure_version ( ) noexcept
{
    return g_nextPatternGraphVersion.fetch_add( 1, std::memory_order_relaxed );
}


// Constructor
PatternGraph::PatternGraph ( )
{
    label = "";
    canonical_flag = false;
}


// Copy constructor
PatternGraph::PatternGraph ( const PatternGraph & source )
{
    // copy source graph to this
    Map * copy_map = copy_from_source ( source );
    delete copy_map;
    rawString_ = source.rawString_;
}
   

// Move constructor
PatternGraph::PatternGraph ( PatternGraph && source ) noexcept
  : nodes( std::move(source.nodes) ),
    label( std::move(source.label) ),
    canonical_flag( source.canonical_flag ),
    rawString_( std::move(source.rawString_) ),
    match_index_( source.match_index_.exchange( nullptr, std::memory_order_acq_rel ) )
{
    source.canonical_flag = false;
    source.structure_version_ = next_structure_version();
}

// Move assignment
PatternGraph & PatternGraph::operator= ( PatternGraph && source ) noexcept
{
    if ( this != &source )
    {
        invalidate_match_index();
        // delete existing nodes
        for ( auto * node : nodes )
            delete node;
        nodes = std::move(source.nodes);
        label = std::move(source.label);
        canonical_flag = source.canonical_flag;
        rawString_ = std::move(source.rawString_);
        match_index_.store(
            source.match_index_.exchange( nullptr, std::memory_order_acq_rel ),
            std::memory_order_release );
        source.canonical_flag = false;
        source.structure_version_ = next_structure_version();
    }
    return *this;
}

// Destructor
PatternGraph::~PatternGraph ( )
{
    invalidate_match_index();
    //std::cout << "PatternGraph destructor" << std::endl;
    // delete nodes explicitly
    node_iter_t  node_iter;
    for ( node_iter = nodes.begin();  node_iter != nodes.end();  ++node_iter )
        delete *node_iter;
}



// core machinery for graph copy
// copy source graph into "this" graph
//  return map from nodes in source to the copies in this.
Map *
PatternGraph::copy_from_source ( const PatternGraph & source )
{
    // initialize map    
    Map   * copy_map  = new Map ( );
    // don't set source graph, so we preserve const-ness of source
    copy_map->set_target_graph ( this );

    node_const_iter_t  node_iter;
    edge_const_iter_t  edge_iter, edges_end;
    Node               *orig_node, *copy_node, *orig_edge;

    nodes.reserve( nodes.size() + source.size() );
    // copy nodes and build map from original nodes to copied nodes    
    for ( node_iter = source.begin();  node_iter != source.end();  ++node_iter )
    {
        orig_node = *node_iter;     
        // insert copy into the new graph
        copy_node = orig_node->clone();
        add_node_bulk ( copy_node );
        // map original node to copy
        copy_map->insert( orig_node, copy_node );    
    }
 
    // relink edges
    for ( node_iter = source.begin();  node_iter != source.end();  ++node_iter )
    { 
        orig_node = *node_iter;
        // out bound edges
        edges_end = orig_node->edges_out_end();
        for ( edge_iter = orig_node->edges_out_begin();  edge_iter != edges_end;  ++edge_iter )
        {
            orig_edge = *edge_iter;        
            add_edge_bulk ( copy_map->mapf(orig_node), copy_map->mapf(orig_edge) );
        }

    }
    finish_bulk_build();

    // copy canonical label
    if ( (canonical_flag = source.is_canonical()) )
        label = source.get_label();
    else
        label = "";
      
    return copy_map;
}


// copy graph and get a correspondence map between original and copy
std::pair < PatternGraph*, Map* >
PatternGraph::copy_and_get_map ( ) const
{
    // create new graph
    PatternGraph * copy_graph = new PatternGraph ( );
    // copy and get make from original to copy
    Map * copy_map = copy_graph->copy_from_source ( *this );
    // set map target and source
    // NOTE: this is done here (not inside copy_from_source
    // to protect the "const-ness" of source parameter in copy_from_source.  
    copy_map->set_source_graph ( (PatternGraph*)this );
    copy_map->set_target_graph ( copy_graph );
    // return copy graph and map    
    return std::pair <PatternGraph*,Map*> (copy_graph, copy_map);
}


// add node to graph
//   NOTE: this is the safe version for use outside the CLass.
//   Pass by reference insures that the Node is instantiated!
Node *
PatternGraph::add_node ( Node & node )
{
    canonical_flag = false;
    invalidate_match_index();
    nodes.push_back(node.clone());
    return nodes.back();
}


// delete node from graph
bool
PatternGraph::delete_node ( Node * node )
{
    canonical_flag = false;
    invalidate_match_index();

    auto node_iter = std::find( begin(), end(), node );
    if ( node_iter == end() )
        return false;

    // remove in edges
    while ( node->in_degree() > 0 )
        delete_edge ( *node->edges_in_begin(), node );

    // remove out edges
    while ( node->out_degree() > 0 )
        delete_edge ( node, *node->edges_out_begin() );
    
    // erase node from graph
    delete node;
    (*node_iter) = nodes.back();
    nodes.pop_back();
    return true;
}


// add directed edge to graph
bool
PatternGraph::add_edge ( Node * node1, Node * node2 )
{
    canonical_flag = false;
    invalidate_match_index();
    // add out edge to node1
    node1->add_edge_out ( node2 ); 
    // add in edge to node2
    node2->add_edge_in ( node1 );
    return true;
}


// delete edge from graph
size_t
PatternGraph::delete_edge ( Node * node1, Node * node2 )
{
    canonical_flag = false;
    invalidate_match_index();
    // delete out edge from node1
    node1->delete_edge_out ( node2 );
    // delete in edge to node2
    node2->delete_edge_in ( node1 );
    return 1;
}


// set the state of a node
bool
PatternGraph::set_node_state ( Node * node, const State & state )
{
    if ( node->set_state ( state ) )
    {
        canonical_flag = false;
        structure_version_ = next_structure_version();
        return true;
    }
    return false;
}


// add node to graph by address (careful!)
void
PatternGraph::add_node ( Node * node )
{
    canonical_flag = false;
    invalidate_match_index();
    nodes.push_back( node );
}

node_container_t
PatternGraph::release_nodes ( ) noexcept
{
    canonical_flag = false;
    invalidate_match_index();
    label.clear();
    node_container_t released;
    released.swap( nodes );
    return released;
}


// query canonical status of graph
bool
PatternGraph::is_canonical ( ) const
{
    return canonical_flag;
}



// Helper for gather_subtree
void gather_subtree_impl( Node * curr_node, node_container_t & visited_vec, node_container_t & bonds_vec, std::set<Node*> & visited_set, std::set<Node*> & bonds_set )
{
    if ( curr_node->get_type() < ENTITY_NODE_TYPE )
    {
        if ( visited_set.find( curr_node ) == visited_set.end() )
        {
            visited_set.insert( curr_node );
            visited_vec.push_back( curr_node );
            for ( auto node_const_iter = curr_node->edges_out_begin();  node_const_iter != curr_node->edges_out_end();  ++node_const_iter )
                gather_subtree_impl ( *node_const_iter, visited_vec, bonds_vec, visited_set, bonds_set );
        }
    } 
    else if ( curr_node->get_type() < LINK_NODE_TYPE )
    {
        if ( bonds_set.find( curr_node ) == bonds_set.end() )
        {
            bonds_set.insert( curr_node );
            bonds_vec.push_back( curr_node );
        }
    }    
}

// gather descendents of a node
void
PatternGraph::gather_subtree ( Node * curr_node, node_container_t & visited, node_container_t & bonds )
{
    std::set<Node*> visited_set(visited.begin(), visited.end());
    std::set<Node*> bonds_set(bonds.begin(), bonds.end());
    gather_subtree_impl(curr_node, visited, bonds, visited_set, bonds_set);
}


// Helper to perform the actual gather recursively, tracking visited in a set.
void gather_connected_impl( Node * curr_node, node_container_t & visited_vec, std::set<Node*> & visited_set )
{
    if ( visited_set.find( curr_node ) == visited_set.end() )
    {
        visited_set.insert( curr_node );
        visited_vec.push_back( curr_node );

        for ( auto node_const_iter = curr_node->edges_in_begin();  node_const_iter != curr_node->edges_in_end();  ++node_const_iter )
            gather_connected_impl ( *node_const_iter, visited_vec, visited_set );

        for ( auto node_const_iter = curr_node->edges_out_begin();  node_const_iter != curr_node->edges_out_end();  ++node_const_iter )
            gather_connected_impl ( *node_const_iter, visited_vec, visited_set );
    }
}

// gather nodes connected to a node by any path (forward of reverse)
void
PatternGraph::gather_connected ( Node * curr_node, node_container_t & visited )
{
    // O(N) setup, but prevents O(N^2) traversal behavior for highly-connected or large components.
    std::set<Node*> visited_set(visited.begin(), visited.end());
    gather_connected_impl(curr_node, visited, visited_set);
}


// write graph as string
namespace {

struct CompSortEntry {
    const Node* node;
    int bonds;
};

int countBoundLinks(const Node* comp) {
    int bonds = 0;
    for (auto it = comp->edges_out_begin(); it != comp->edges_out_end(); ++it) {
        if ((*it)->get_type() < LINK_NODE_TYPE &&
            !(*it)->get_state().is_wildcard() &&
            (*it)->get_state() == BOUND_STATE) {
            ++bonds;
        }
    }
    return bonds;
}

std::vector<CompSortEntry> buildSortedComponents(const Node* mol) {
    std::vector<CompSortEntry> comps;
    comps.reserve(mol->out_degree());
    for (auto it = mol->edges_out_begin(); it != mol->edges_out_end(); ++it) {
        if ((*it)->get_type() < ENTITY_NODE_TYPE) {
            comps.push_back({*it, countBoundLinks(*it)});
        }
    }
    std::sort(comps.begin(), comps.end(),
        [](const CompSortEntry& a, const CompSortEntry& b) -> bool {
            const int typeCmp = compare_node_types_strict(a.node->get_type(), b.node->get_type());
            if (typeCmp != 0) return typeCmp < 0;
            const int stateCmp = compare_states_strict(a.node->get_state(), b.node->get_state());
            if (stateCmp != 0) return stateCmp < 0;
            if (a.bonds != b.bonds) return a.bonds > b.bonds;
            return a.node->get_index() < b.node->get_index();
        });
    return comps;
}

std::string buildBNG2String(const node_container_t& nodes,
                            const std::string& rawString,
                            std::vector<std::string>* moleculeCompartments,
                            bool appendCompartmentsSuffix = false) {
    if (moleculeCompartments != nullptr) {
        moleculeCompartments->clear();
    }
    if (!rawString.empty()) {
        return rawString;
    }
    if (nodes.empty()) {
        return "";
    }

    // Collect root molecule nodes (entity nodes without entity parents).
    // Most nodes are components/bonds, so filter first without sorting them.
    // Stack-allocate up to 16 roots (covers nearly all complexes) with vector fallback.
    constexpr std::size_t kRootStackMax = 16;
    Node* rootStack[kRootStackMax];
    node_container_t rootHeap;
    std::size_t nRoots = 0;
    for (Node* node : nodes) {
        if (node->get_type().is_entity_subtype()) {
            bool has_parents = false;
            for (auto edge_iter = node->edges_in_begin(); edge_iter != node->edges_in_end(); ++edge_iter) {
                if ((*edge_iter)->get_type().is_entity_subtype()) {
                    has_parents = true;
                    break;
                }
            }
            if (!has_parents) {
                if (rootHeap.empty()) {
                    if (nRoots < kRootStackMax) {
                        rootStack[nRoots++] = node;
                    } else {
                        rootHeap.assign(rootStack, rootStack + kRootStackMax);
                        rootHeap.push_back(node);
                        ++nRoots;
                    }
                } else {
                    rootHeap.push_back(node);
                    ++nRoots;
                }
            }
        }
    }
    Node** roots = rootHeap.empty() ? rootStack : rootHeap.data();

    if (nRoots > 1) {
        // Check whether all root molecules have distinct NodeTypes (e.g. E.S dimer).
        // When distinct, molecule-type comparison alone orders them with zero
        // component-sorting allocations.
        bool hasDupMolType = false;
        for (std::size_t i = 0; i < nRoots && !hasDupMolType; ++i) {
            const NodeType& ti = roots[i]->get_type();
            for (std::size_t j = i + 1; j < nRoots; ++j) {
                if (ti == roots[j]->get_type() ||
                    ti.get_type_name() == roots[j]->get_type().get_type_name()) {
                    hasDupMolType = true;
                    break;
                }
            }
        }

        if (!hasDupMolType) {
            std::sort(roots, roots + nRoots,
                [](const Node* a, const Node* b) -> bool {
                    const int molTypeCmp = compare_node_types_strict(a->get_type(), b->get_type());
                    if (molTypeCmp != 0) return molTypeCmp < 0;
                    return a->get_index() < b->get_index();
                });
        } else {
            // Sort root molecules using Perl BNG2 convention (cmp_molecule):
            // 1. Molecule name (lexical)
            // 2. Number of components (ascending)
            // 3. Component-by-component comparison (name, state, bond count desc)
            // 4. Canonical index (ascending)
            std::vector<std::size_t> order(nRoots);
            for (std::size_t i = 0; i < nRoots; ++i) order[i] = i;
            std::vector<std::vector<CompSortEntry>> cachedComps(nRoots);
            std::vector<unsigned char> hasComps(nRoots, 0);

            auto getComps = [&](std::size_t idx) -> const std::vector<CompSortEntry>& {
                if (!hasComps[idx]) {
                    cachedComps[idx] = buildSortedComponents(roots[idx]);
                    hasComps[idx] = 1;
                }
                return cachedComps[idx];
            };

            std::sort(order.begin(), order.end(),
                [&](std::size_t ia, std::size_t ib) -> bool {
                    const Node* a = roots[ia];
                    const Node* b = roots[ib];
                    const int molTypeCmp = compare_node_types_strict(a->get_type(), b->get_type());
                    if (molTypeCmp != 0) return molTypeCmp < 0;
                    const auto& ac = getComps(ia);
                    const auto& bc = getComps(ib);
                    if (ac.size() != bc.size()) return ac.size() < bc.size();
                    for (std::size_t i = 0; i < ac.size(); ++i) {
                        const int compTypeCmp = compare_node_types_strict(ac[i].node->get_type(), bc[i].node->get_type());
                        if (compTypeCmp != 0) return compTypeCmp < 0;
                        const int compStateCmp = compare_states_strict(ac[i].node->get_state(), bc[i].node->get_state());
                        if (compStateCmp != 0) return compStateCmp < 0;
                        if (ac[i].bonds != bc[i].bonds) return ac[i].bonds > bc[i].bonds;
                    }
                    return a->get_index() < b->get_index();
                });

            if (nRoots <= kRootStackMax) {
                Node* tmp[kRootStackMax];
                for (std::size_t i = 0; i < nRoots; ++i) tmp[i] = roots[order[i]];
                for (std::size_t i = 0; i < nRoots; ++i) roots[i] = tmp[i];
            } else {
                node_container_t sorted_roots;
                sorted_roots.reserve(nRoots);
                for (std::size_t idx : order) sorted_roots.push_back(roots[idx]);
                rootHeap.swap(sorted_roots);
                roots = rootHeap.data();
            }
        }
    }

    int ii = 1;
    std::vector<std::pair<const Node*, int>> bond_index;
    if (nRoots > 1) bond_index.reserve(8);
    std::string s;
    s.reserve(nRoots * 24);
    if (moleculeCompartments != nullptr) {
        moleculeCompartments->reserve(nRoots);
    }
    bool hasAnyComp = false;
    for (std::size_t idx = 0; idx < nRoots; ++idx) {
        if (idx > 0) s.push_back('.');
        roots[idx]->append_BNG2_string(s, bond_index, ii);
        const std::string& mc = roots[idx]->get_compartment();
        if (!mc.empty()) hasAnyComp = true;
        if (moleculeCompartments != nullptr) {
            moleculeCompartments->push_back(mc);
        }
    }
    if (appendCompartmentsSuffix && hasAnyComp) {
        s += "||";
        for (std::size_t idx = 0; idx < nRoots; ++idx) {
            if (idx > 0) s.push_back(',');
            s += roots[idx]->get_compartment();
        }
    }
    return s;
}

} // namespace

std::string
PatternGraph::get_BNG2_string ( ) const
{
    return buildBNG2String(nodes, rawString_, nullptr);
}



// Overload that also returns per-molecule compartments in string order
std::string
PatternGraph::get_BNG2_string ( std::vector<std::string>& moleculeCompartments ) const
{
    return buildBNG2String(nodes, rawString_, &moleculeCompartments);
}

// Get BNG2 string with per-molecule compartments appended as suffixes.
// Used for species deduplication only (not for .net output).
std::string
PatternGraph::get_BNG2_string_with_compartments ( ) const
{
    return buildBNG2String(nodes, rawString_, nullptr, true);
}

// Generate a canonical string for graph (requires that canonical ordering has been determined.
std::string
PatternGraph::get_label ( ) const
{
    return get_label_ref();
}

const std::string &
PatternGraph::get_label_ref ( ) const
{
    if ( !rawString_.empty() ) return rawString_;
    if ( canonical_flag ) return label;
    build_canonical_label( false );
    return label;
}


// Returns a canonical string for this graph.
//  Generates canonical ordering if not already done.
std::string
PatternGraph::get_label ( bool preserve_prior_order ) const
{
    // Return raw string if set (for species loaded from .net files)
    if ( !rawString_.empty() ) return rawString_;

    // return canonical label if it's available
    if ( canonical_flag ) return label;

    build_canonical_label( preserve_prior_order );
    return label;
}

void
PatternGraph::build_canonical_label ( bool preserve_prior_order ) const
{
    find_canonical_order( preserve_prior_order );

    // build canonical label directly in std::string (avoiding stringstream overhead)
    const size_t nv = nodes.size();
    std::string s;
    s.reserve( nv * 16 );

    // Place nodes directly by canonical index [0..nv-1] when unique (O(N)),
    // falling back to stable_sort only if indices are out of range or duplicated.
    constexpr size_t kNodeStackMax = 128;
    Node * node_stack[kNodeStackMax];
    std::vector<Node*> node_heap;
    Node ** node_vec = node_stack;
    if ( nv > kNodeStackMax )
    {
        node_heap.assign( nv, nullptr );
        node_vec = node_heap.data();
    }
    else if ( nv > 0 )
    {
        std::memset( node_stack, 0, nv * sizeof(Node*) );
    }

    bool direct_placed = true;
    for ( Node * node : nodes )
    {
        const int idx = node->get_index();
        if ( idx < 0 || static_cast<size_t>(idx) >= nv || node_vec[static_cast<size_t>(idx)] != nullptr )
        {
            direct_placed = false;
            break;
        }
        node_vec[static_cast<size_t>(idx)] = node;
    }
    if ( !direct_placed )
    {
        for ( size_t i = 0; i < nv; ++i ) node_vec[i] = nodes[i];
        std::stable_sort( node_vec, node_vec + nv, Node::less_by_index );
    }

    constexpr size_t kEdgeStackMax = 16;
    Node * edge_stack[kEdgeStackMax];
    std::vector<Node*> edge_heap;

    // write nodes
    bool first_node = true;
    for ( size_t i = 0; i < nv; ++i )
    {
        Node * node = node_vec[i];
        if ( !first_node )
            s += "; ";
        first_node = false;
        node->append_label( s );

        const size_t deg = node->out_degree();
        if ( deg == 0 )
            continue;

        if ( deg == 1 )
        {
            s += "->";
            appendInt( s, (*node->edges_out_begin())->get_index() );
            continue;
        }

        // sort outbound edges
        Node ** edge_ptr = edge_stack;
        if ( deg > kEdgeStackMax )
        {
            edge_heap.resize( deg );
            edge_ptr = edge_heap.data();
        }
        size_t ei = 0;
        for ( auto it = node->edges_out_begin(); it != node->edges_out_end(); ++it )
            edge_ptr[ei++] = *it;
        std::sort( edge_ptr, edge_ptr + deg, Node::less_by_index );

        // write edges
        s += "->";
        for ( size_t e = 0; e < deg; ++e )
        {
            if ( e != 0 ) s.push_back(',');
            appendInt( s, edge_ptr[e]->get_index() );
        }
    }

    // flag this graph as canonical (returns to false if anything modifies the graph)
    canonical_flag = true;
    label = std::move(s);
}


// find a canonical ordering of the nodes 
void
PatternGraph::find_canonical_order ( bool preserve_prior_order ) const
{
    #if BNGCORE_DEBUG_NAUTY==1
    std::cout << "find_canonical_order.  preserve_prior_order=" << preserve_prior_order << std::endl;
    #endif
    
    // Empty species graphs are valid inputs.  They have no Nauty vertex or
    // partition array, so canonicalization is the empty label rather than an
    // attempt to write ptn[-1].
    if ( nodes.empty() )
    {
        label.clear();
        canonical_flag = true;
        return;
    }

    if ( !preserve_prior_order )
        canonical_flag = false;

    const int nv = static_cast<int>(size());

    // Copy nodes into a stack buffer for common graphs (<= 128 nodes) with vector fallback.
    constexpr int kStackMax = 128;
    Node * node_stack[kStackMax];
    std::vector<Node*> node_heap;
    Node ** node_vec = node_stack;
    if ( nv > kStackMax )
    {
        node_heap.resize( static_cast<size_t>(nv) );
        node_vec = node_heap.data();
    }
    std::copy( nodes.begin(), nodes.end(), node_vec );

    // When preserve_prior_order is false, all prior indices are ignored (equivalent
    // to reset_index() before sorting), and Nauty canonicalization is independent of
    // relative order within equal color cells — so std::sort avoids stable_sort's
    // temporary heap merge buffer.
    if ( preserve_prior_order )
        std::stable_sort( node_vec, node_vec + nv, Node::less );
    else
        std::sort( node_vec, node_vec + nv, Node::less_ignoring_index );

    int lab_stack[kStackMax];
    int ptn_stack[kStackMax];
    std::vector<int> lab_heap;
    std::vector<int> ptn_heap;
    int * lab = lab_stack;
    int * ptn = ptn_stack;
    if ( nv > kStackMax )
    {
        lab_heap.resize( static_cast<size_t>(nv) );
        ptn_heap.resize( static_cast<size_t>(nv) );
        lab = lab_heap.data();
        ptn = ptn_heap.data();
    }

    // Build color cells (lab, ptn) directly from sorted node_vec.
    bool nauty_required = false;
    Node * prev_node = nullptr;
    for ( int v_index = 0; v_index < nv; ++v_index )
    {
        Node * curr_node = node_vec[static_cast<size_t>(v_index)];
        lab[v_index] = v_index;
        if ( v_index != 0 )
        {
            const bool strictly_less = preserve_prior_order
                ? Node::less( prev_node, curr_node )
                : Node::less_ignoring_index( prev_node, curr_node );
            if ( strictly_less )
            {
                ptn[v_index - 1] = 0;
            }
            else
            {
                nauty_required = true;
                ptn[v_index - 1] = 1;
            }
        }
        prev_node = curr_node;
    }
    ptn[nv - 1] = 0;

    if ( !nauty_required )
    {
        // Every node is already in a singleton color cell; skip Nauty completely.
        for ( int v_index = 0; v_index < nv; ++v_index )
            node_vec[static_cast<size_t>(v_index)]->set_index( v_index );
        return;
    }

    // Assign temporary dense vertex indices directly on Node::index (safe now
    // that Node::less sorting and cell partitioning are complete, and every
    // node's index will be overwritten by Nauty's canonical lab below).
    int nde = 0;
    for ( int v_index = 0; v_index < nv; ++v_index )
    {
        Node * curr_node = node_vec[static_cast<size_t>(v_index)];
        curr_node->set_index( v_index );
        #if BNGCORE_NAUTY_DIGRAPH==1
        nde += static_cast<int>(curr_node->out_degree());
        #else
        nde += static_cast<int>(curr_node->in_degree() + curr_node->out_degree());
        #endif
    }

    // declare various data elements for Nauty (stack-local for thread safety)
    DEFAULTOPTIONS_SPARSEGRAPH(options);
    statsblk stats;

    // Select option for canonical labelling
    options.getcanon     = TRUE;
    options.defaultptn   = FALSE;

    // SIMPLE GRAPH:
    #if BNGCORE_NAUTY_DIGRAPH==1
    options.digraph       = TRUE;
    options.invarproc     = adjacencies_sg;
    options.mininvarlevel = 1;
    options.maxinvarlevel = 50;
    #else
    options.digraph = FALSE;
    #endif

    // define m (see Nauty documentation)
    const int m = (nv + WORDSIZE - 1) / WORDSIZE;

    // Stack-backed sparsegraph `sg` for common graphs (<= 128 nodes, <= 512 directed edges)
    // to eliminate 3 malloc/free pairs per canonicalization.
    constexpr int kEdgeBufStackMax = 512;
    int sg_v_stack[kStackMax];
    int sg_d_stack[kStackMax];
    int sg_e_stack[kEdgeBufStackMax];
    std::vector<int> sg_v_heap;
    std::vector<int> sg_d_heap;
    std::vector<int> sg_e_heap;
    sparsegraph sg;
    SG_INIT( sg );
    if ( nv <= kStackMax )
    {
        sg.v = sg_v_stack;
        sg.d = sg_d_stack;
    }
    else
    {
        sg_v_heap.resize( static_cast<size_t>(nv) );
        sg_d_heap.resize( static_cast<size_t>(nv) );
        sg.v = sg_v_heap.data();
        sg.d = sg_d_heap.data();
    }
    if ( nde <= kEdgeBufStackMax )
    {
        sg.e = sg_e_stack;
    }
    else
    {
        sg_e_heap.resize( static_cast<size_t>(nde) );
        sg.e = sg_e_heap.data();
    }
    sg.vlen = static_cast<size_t>(nv);
    sg.dlen = static_cast<size_t>(nv);
    sg.elen = static_cast<size_t>(nde);
    sg.nv   = nv;   // Number of vertices
    sg.nde  = nde;  // Number of directed edges

    int orbits_stack[kStackMax];
    std::vector<int> orbits_heap;
    int * orbits = orbits_stack;
    if ( nv > kStackMax )
    {
        orbits_heap.resize( static_cast<size_t>(nv) );
        orbits = orbits_heap.data();
    }

    constexpr int kWorkStackMax = 64;
    setword work_stack[kWorkStackMax];
    std::vector<setword> work_heap;
    const int work_len = 10 * m;
    setword * workspace = work_stack;
    if ( work_len > kWorkStackMax )
    {
        work_heap.resize( static_cast<size_t>(work_len) );
        workspace = work_heap.data();
    }

    // build sparse graph using O(1) dense Node::index lookups
    int e_index = 0;
    for ( int v_index = 0; v_index < nv; ++v_index )
    {
        Node * curr_node = node_vec[static_cast<size_t>(v_index)];

        #if BNGCORE_NAUTY_DIGRAPH==1
        sg.d[v_index] = static_cast<int>(curr_node->out_degree());
        #else
        sg.d[v_index] = static_cast<int>(curr_node->in_degree() + curr_node->out_degree());
        #endif

        sg.v[v_index] = e_index;

        #if BNGCORE_NAUTY_DIGRAPH!=1
        for ( edge_const_iter_t edge_iter = curr_node->edges_in_begin();
              edge_iter != curr_node->edges_in_end(); ++edge_iter )
        {
            sg.e[e_index++] = (*edge_iter)->get_index();
        }
        #endif

        for ( edge_const_iter_t edge_iter = curr_node->edges_out_begin();
              edge_iter != curr_node->edges_out_end(); ++edge_iter )
        {
            sg.e[e_index++] = (*edge_iter)->get_index();
        }
    }

    {
        std::lock_guard<std::mutex> nautyLock( g_nautyMutex );
        // Reuse persistent canonical-graph output buffer across calls (already
        // serialized by g_nautyMutex), eliminating 3 malloc/free pairs per call.
        static sparsegraph g_cg_buf = { 0, 0, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0 };
        nauty_check( WORDSIZE, m, nv, NAUTYVERSIONID );
        nauty( (graph*)&sg, lab, ptn, NULL, orbits, &options, &stats,
               workspace, work_len, m, nv, (graph*)&g_cg_buf );
    }

    // set canonical index for each node in graph
    for ( int v_index = 0; v_index < nv; ++v_index )
        node_vec[static_cast<size_t>(lab[v_index])]->set_index( v_index );
}


// reset the canonical indexing of nodes
void
PatternGraph::reset_index ( ) const
{
    canonical_flag = false;
    // Canonical labels can be queried concurrently for independent graphs.
    node_const_iter_t node_iter;
    for ( node_iter = nodes.begin();  node_iter != nodes.end();  ++node_iter )
        (*node_iter)->set_index( -1 );
}


// print graph information to STDOUT
void
PatternGraph::print ( ) const
{
    node_const_iter_t  node_const_iter;
    edge_const_iter_t  edge_iter;

    std::cout << "/// PatternGraph::print_graph : " << this << " ///" << std::endl;
    std::cout << "number of nodes: " << nodes.size() << std::endl;
    std::cout << "canonical? " << canonical_flag << std::endl;    
    if ( canonical_flag )
        std::cout << "Canonical string:\n" << get_label() << std::endl;
    std::cout << "BNG2 string:  " << get_BNG2_string() << std::endl;

    // print detailed graph info 
    std::cout << "// detailed graph spec //" << std::endl;
    for ( node_const_iter = nodes.begin(); node_const_iter != nodes.end(); ++node_const_iter )
    {
        Node * node = *node_const_iter;
        std::cout << node->get_label() << " : " << node << " -> ";
        for ( edge_iter = node->edges_out_begin(); edge_iter != node->edges_out_end(); ++edge_iter )
        {
            Node * edge = *edge_iter;
            std::cout << edge->get_label() << " : " << edge << ", ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}


// Compute a structural fingerprint that is invariant to node ordering.
// Used for fast species deduplication: isomorphic species always produce the same fingerprint.
// The fingerprint encodes molecule types, component types+states, and bond connectivity.
std::string
PatternGraph::computeFingerprint ( ) const
{
    if ( !rawString_.empty() ) return rawString_;

    // Collect molecule-level signatures
    std::vector<std::string> moleculeSigs;

    for ( node_const_iter_t molIter = nodes.begin(); molIter != nodes.end(); ++molIter )
    {
        Node* mol = *molIter;
        // Molecule nodes have in_degree == 0 (top-level nodes in species graphs)
        if ( mol->in_degree() != 0 ) continue;

        std::string molType = mol->get_type().get_type_name();
        std::vector<std::string> compSigs;

        // Iterate over component children (out-edges of molecule)
        for ( edge_const_iter_t compIter = mol->edges_out_begin();
              compIter != mol->edges_out_end(); ++compIter )
        {
            Node* comp = *compIter;
            std::string sig = comp->get_type().get_type_name();

            // Add component state if it's not a null/wildcard state
            const State& st = comp->get_state();
            std::string stLabel = st.get_label();
            if ( !stLabel.empty() && stLabel.find("Null") == std::string::npos )
                sig += stLabel;

            // Describe bond connectivity
            for ( edge_const_iter_t bondIter = comp->edges_out_begin();
                  bondIter != comp->edges_out_end(); ++bondIter )
            {
                Node* bond = *bondIter;
                if ( bond->get_state().is_wildcard() )
                {
                    // Wildcard bond (!?): must be checked before BOUND_STATE
                    // because LabelState::operator== treats "?" as matching all states.
                    sig += "!?";
                }
                else if ( bond->get_state() == BOUND_STATE )
                {
                    if ( bond->in_degree() < 2 )
                    {
                        sig += "!+";
                    }
                    else
                    {
                        // Find partner component (other in-edge of bond node)
                        for ( edge_const_iter_t partnerIter = bond->edges_in_begin();
                              partnerIter != bond->edges_in_end(); ++partnerIter )
                        {
                            Node* partner = *partnerIter;
                            if ( partner == comp ) continue;
                            // Get partner's parent molecule (in-edge of partner component)
                            for ( edge_const_iter_t pmIter = partner->edges_in_begin();
                                  pmIter != partner->edges_in_end(); ++pmIter )
                            {
                                sig += "!" + (*pmIter)->get_type().get_type_name()
                                     + "." + partner->get_type().get_type_name();
                                break;
                            }
                        }
                    }
                }
                else if ( bond->get_state() == UNBOUND_STATE )
                {
                    // Explicitly unbound — no suffix needed (default)
                }
            }

            compSigs.push_back( sig );
        }

        std::sort( compSigs.begin(), compSigs.end() );

        std::string molSig = molType + "(";
        for ( size_t i = 0; i < compSigs.size(); ++i )
        {
            if ( i > 0 ) molSig += ",";
            molSig += compSigs[i];
        }
        molSig += ")";

        // Include molecule-level compartment if set
        const std::string& molComp = mol->get_compartment();
        if ( !molComp.empty() )
            molSig += "@" + molComp;

        moleculeSigs.push_back( molSig );
    }

    std::sort( moleculeSigs.begin(), moleculeSigs.end() );

    std::string fingerprint;
    for ( size_t i = 0; i < moleculeSigs.size(); ++i )
    {
        if ( i > 0 ) fingerprint += ".";
        fingerprint += moleculeSigs[i];
    }
    return fingerprint;
}

bool
PatternGraph::has_nauty_complete_label ( ) const noexcept
{
    if ( !rawString_.empty() ) return false;
    for ( const Node * u : nodes )
    {
        const NodeType & ut = u->get_type();
        for ( edge_const_iter_t it = u->edges_out_begin(); it != u->edges_out_end(); ++it )
        {
            if ( compare_node_types_strict( ut, (*it)->get_type() ) == 0 )
                return false;
        }
    }
    return true;
}


// splice g2 onto this graph according to overlap map.
//  NOTE: overlap_map: g2 -> g1.
//
//  g2 is splice onto g1 by copy.  At return, g2 is unmodified.
//  However,"this" graph (i.e. g1) is spliced in place.
bool
PatternGraph::splice ( PatternGraph & g2, Map & overlap_map )
{
    // get alias to this
    PatternGraph & g1 = (*this);
    
    // local variables
    Node               *node1, *node2;
    node_iter_t        node_iter;
    edge_const_iter_t  edge_const_iter;
    // a map from nodes in g2 to their copy in g1. 
    Map                  node_map;
    // a vector of nodes added to g1 from g2.
    node_vector_t        add_nodes;
    node_vector_iter_t   add_iter;        
    
    // Loop over nodes in g2 and build map to their counterpart in g1.
    //  Add node to g1 if its missing.
    for ( node_iter = g2.begin();  node_iter != g2.end();  ++node_iter )
    {
        // get graph2 node.
        node2 = *node_iter;   
        // get overlap node in graph1
        node1 = overlap_map.mapf( node2 );
        if ( node1 == 0 )
        {
            // node2 is not in graph1
            // remember that node2 is being added to graph1
            add_nodes.push_back( node2 );
            // make a copy of node2
            node1 = node2->clone();
            // insert in graph1
            g1.add_node( node1 );
        }
        else
        {
            // node2 is already part of graph1
            // overwrite wildcards in graph1 with state of node in graph2
          if ( node1->get_state().is_wildcard() )
                g1.set_node_state ( node1, node2->get_state() );
        }
        
        // add map element from node2 in graph2 to node1 in graph1
        node_map.insert( node2, node1 );        
    }
    
    // now loop over added nodes and insert edges.
    for ( add_iter = add_nodes.begin();  add_iter != add_nodes.end();  ++add_iter )
    {
        // get node from graph2
        node2 = *add_iter;
        // get overlap node in graph1
        node1 = node_map.mapf( node2 );  
        // add inbound edges
        for ( edge_const_iter = node2->edges_in_begin();  edge_const_iter != node2->edges_in_end();  ++edge_const_iter )
            g1.add_edge ( node_map.mapf( *edge_const_iter ), node1 );
        // add outbound edges
        for ( edge_const_iter = node2->edges_out_begin();  edge_const_iter != node2->edges_out_end();  ++edge_const_iter )
            g1.add_edge ( node1, node_map.mapf( *edge_const_iter ) );
        // NOTE: some edges may be added twice, but this won't cause any problems (edges will simply be
        //  ignored when added the second time).
    }
    
    // return
    return true;
}


// Check if this graph is "embedded" in target graph by the overlap_map.
//  A source_graph is embedded in a target_graph if there is an overlap_map
//  from the source_graph into target_graph whose domain includes all nodes
//  of the source_graph.  Furthermore, a node in the image of the overlap_map
//  has wildcard state only if the corresponding node in the source_graph has
//  a wildcard state.
bool
PatternGraph::check_embedding ( const Map & overlap_map ) const
{
    // local variables
    nodemap_const_iter_t  nodemap_iter;

    // first check that all nodes of this graph are included in the overlap_map !
    if (  (*this).size() != overlap_map.size()  ) return false;
    
    // now check for wildcards!
    for ( nodemap_iter = overlap_map.begin();  nodemap_iter != overlap_map.end();  ++nodemap_iter )
    {   
        if (  nodemap_iter->second->get_state().is_wildcard() &&
             !(nodemap_iter->first->get_state().is_wildcard())    )  return false;
    }
    
    // the overlap map is an embedding!
    return true;
}


// validate graph typing as an instance (or not)
bool
PatternGraph::validate ( bool instance ) const
{
    // local variables
    node_const_iter_t  node_iter;

    // loop over nodes
    for ( node_iter = nodes.begin();  node_iter != nodes.end();  ++node_iter )
    {   // validate typing of this node 
        if ( !((**node_iter).validate_typing(instance)) )
            return false;
    }    
    return true;
}


// validate graph typing, and verify that any instance type nodes are fully specified
bool
PatternGraph::validate_instance_types ( ) const
{
    // local variables
    const Node *       node;
    const Node *       child_node;
    const Node *       bond_neighbor;
    node_const_iter_t  node_iter;
    edge_const_iter_t  child_iter;
    edge_const_iter_t  neighbor_iter;

    // loop over nodes
    for ( node_iter = nodes.begin();  node_iter != nodes.end();  ++node_iter )
    {
        node = *node_iter;
        // check the nodetype instance flag
        if ( node->get_type().get_instance_flag() )
        {
            // validate typing of this node as an instance
            if ( !(node->validate_typing(true)) )
                return false;

            // check that bonds are well-defined
            for ( child_iter = node->edges_out_begin();  child_iter != node->edges_out_end();  ++child_iter )
            {
                child_node = *child_iter;
                if ( child_node->get_type() < LINK_NODE_TYPE )
                {
                    if ( !(child_node->validate_typing(true)) )
                        return false;

                    // Validate bond neighbors: for each bond node connected to this
                    // instance node, check the in-edge neighbors of the bond (i.e. the
                    // other entity endpoints). If a bond neighbor is also an instance
                    // node, verify it passes instance typing validation.
                    for ( neighbor_iter = child_node->edges_in_begin();
                          neighbor_iter != child_node->edges_in_end();  ++neighbor_iter )
                    {
                        bond_neighbor = *neighbor_iter;
                        if ( bond_neighbor != node
                             && bond_neighbor->get_type().get_instance_flag() )
                        {
                            if ( !(bond_neighbor->validate_typing(true)) )
                                return false;
                        }
                    }
                }
            }
        }
        else
        {   // validate typing of this node as a non-instance
            if ( !(node->validate_typing(false)) )
                return false;
        }
    }
    return true;
}


// build a tree graph with nodetype at root and all its descendents below.
//  returns a reference to the root node.
Node *
PatternGraph::build_tree_graph ( const NodeType & nodetype )
{
    Node *                node;
    Node *                child_node;
    typemap_const_iter_t  type_iter;
    NodeType *            child_type;
    NodeFunction *        type_fcn;
    size_t                ii;
    size_t                n_copies;

    node = new Node ( nodetype );
    add_node ( node );
    
    for ( type_iter = nodetype.edges_out_begin();  type_iter != nodetype.edges_out_end();  ++type_iter )
    {
        child_type = type_iter->first;
        type_fcn = type_iter->second;
        
        n_copies = type_fcn->map( Node(*child_type) );
        for ( ii = 0; ii < n_copies; ++ii )
        {
            child_node = build_tree_graph( *child_type );
            add_edge( node, child_node );
        }
    }
    
    return node;
}



// check if graph contains instance nodes
bool
PatternGraph::contains_instance_nodes ( ) const
{
    node_const_iter_t  node_iter;    
    for ( node_iter = nodes.begin();  node_iter != nodes.end();  ++node_iter )
    {
        if (  (**node_iter).get_type().get_instance_flag()  )
            // instance node found.  return true
            return true;
    }
    // no instance nodes found
    return false;
}


// quick merge graphs in container (graph container is empty after merge!)
void
PatternGraph::quick_merge ( patterngraph_container_t & graphs )
{
    PatternGraph * curr_graph;
    node_iter_t    node_iter;
    
    canonical_flag = false;    
    invalidate_match_index();
    while ( !graphs.empty() )
    {   // remove graph from back of graphs
        curr_graph = graphs.withdraw_back();
        curr_graph->invalidate_match_index();
        // insert nodes of this graph into aggregate graph
        for ( node_iter = curr_graph->nodes.begin();  node_iter != curr_graph->nodes.end();  ++node_iter )
            nodes.push_back( *node_iter );
        // clear nodes of this graph (being careful not to erase nodes!), then destroy graph
        curr_graph->nodes.clear();
        delete curr_graph;
    };
}


// quick split into connected components. (this graph is empty after split!)
// On return, connected graphs are loaded into graphs container.
void
PatternGraph::split_connected ( patterngraph_container_t & split_graphs )
{
    node_container_t  connected_nodes;
    node_iter_t       node_iter;

    canonical_flag = false;
    invalidate_match_index();
    while ( !nodes.empty() )
    {   // start new graph
        split_graphs.push_back_default_element();
        // gather a new connected component
        gather_connected( nodes.front(), connected_nodes );
        // move components to new graph (by pointer)
        for ( node_iter = connected_nodes.begin();  node_iter != connected_nodes.end();  ++node_iter )
        {   // add node to new split graph
            split_graphs.back().add_node( *node_iter );
            // remove node from the old graph  (move node at back into the old space)
            *std::find(nodes.begin(), nodes.end(), *node_iter) = nodes.back();
            nodes.pop_back();
        }
        connected_nodes.clear();
    }
}

const PatternGraphMatchIndex::AdjBits &
PatternGraphMatchIndex::ensure_adjacency ( const node_container_t & gb_nodes ) const
{
    if ( AdjBits * existing = adj_bits.load( std::memory_order_acquire ) )
        return *existing;

    auto * built = new AdjBits();
    const size_t pb = gb_nodes.size();
    const size_t nWords = (pb + 63) / 64;
    const size_t half = pb * nWords;
    built->nWords = nWords;
    built->half_words = half;
    built->bits.assign( half * 2, 0ULL );

    if ( pb > 0 )
    {
        constexpr size_t kCanonStackMax = 128;
        int canon_stack[kCanonStackMax];
        std::vector<int> canon_heap;
        int * canon_to_b = canon_stack;
        if ( pb > kCanonStackMax )
        {
            canon_heap.resize( pb );
            canon_to_b = canon_heap.data();
        }
        std::memset( canon_to_b, -1, pb * sizeof(int) );
        bool dense_canon = true;
        for ( size_t b = 0; b < pb; ++b )
        {
            const int ci = gb_nodes[b]->get_index();
            if ( ci < 0 || static_cast<size_t>(ci) >= pb || canon_to_b[ci] != -1 )
            {
                dense_canon = false;
                break;
            }
            canon_to_b[ci] = static_cast<int>(b);
        }

        auto populate = [&]( auto && find_idx ) {
            uint64_t * out_base = built->bits.data();
            uint64_t * in_base = built->bits.data() + half;
            if ( nWords == 1 )
            {
                for ( size_t b = 0; b < pb; ++b )
                {
                    const Node * node_b = gb_nodes[b];
                    uint64_t ob = 0;
                    for ( auto it = node_b->edges_out_begin(); it != node_b->edges_out_end(); ++it )
                    {
                        const int idx = find_idx( *it );
                        if ( idx >= 0 ) ob |= (1ULL << static_cast<unsigned>(idx));
                    }
                    uint64_t ib = 0;
                    for ( auto it = node_b->edges_in_begin(); it != node_b->edges_in_end(); ++it )
                    {
                        const int idx = find_idx( *it );
                        if ( idx >= 0 ) ib |= (1ULL << static_cast<unsigned>(idx));
                    }
                    out_base[b] = ob;
                    in_base[b] = ib;
                }
            }
            else
            {
                for ( size_t b = 0; b < pb; ++b )
                {
                    const Node * node_b = gb_nodes[b];
                    uint64_t * out_row = out_base + b * nWords;
                    uint64_t * in_row = in_base + b * nWords;
                    for ( auto it = node_b->edges_out_begin(); it != node_b->edges_out_end(); ++it )
                    {
                        const int idx = find_idx( *it );
                        if ( idx >= 0 )
                            out_row[static_cast<size_t>(idx) >> 6] |= (1ULL << (static_cast<size_t>(idx) & 63));
                    }
                    for ( auto it = node_b->edges_in_begin(); it != node_b->edges_in_end(); ++it )
                    {
                        const int idx = find_idx( *it );
                        if ( idx >= 0 )
                            in_row[static_cast<size_t>(idx) >> 6] |= (1ULL << (static_cast<size_t>(idx) & 63));
                    }
                }
            }
        };

        if ( dense_canon )
        {
            populate( [&]( const Node * nb ) -> int {
                const int ci = nb->get_index();
                if ( ci < 0 || static_cast<size_t>(ci) >= pb ) return -1;
                const int b = canon_to_b[ci];
                return (b >= 0 && gb_nodes[static_cast<size_t>(b)] == nb) ? b : -1;
            } );
        }
        else
        {
            std::vector<std::pair<const Node*, int>> sorted;
            sorted.reserve( pb );
            for ( size_t b = 0; b < pb; ++b )
                sorted.emplace_back( gb_nodes[b], static_cast<int>(b) );
            std::sort( sorted.begin(), sorted.end(),
                []( const auto & a, const auto & b ) { return a.first < b.first; } );
            populate( [&]( const Node * nb ) -> int {
                auto it = std::lower_bound( sorted.begin(), sorted.end(), nb,
                    []( const auto & p, const Node * key ) { return p.first < key; } );
                return (it != sorted.end() && it->first == nb) ? it->second : -1;
            } );
        }
    }

    AdjBits * expected = nullptr;
    if ( !adj_bits.compare_exchange_strong( expected, built,
            std::memory_order_release, std::memory_order_acquire ) )
    {
        delete built;
        return *expected;
    }
    return *built;
}

const PatternGraphMatchIndex &
PatternGraph::match_index ( ) const
{
    if ( PatternGraphMatchIndex * existing = match_index_.load( std::memory_order_acquire ) )
        return *existing;

    auto * built = new PatternGraphMatchIndex();
    const size_t pb = nodes.size();
    if ( pb > 0 )
    {
        struct TaggedEntry
        {
            uint64_t         type_hash;
            const Node *     node;
            const NodeType * type;
            uint32_t         b_idx;
            uint16_t         in_deg;
            uint16_t         out_deg;
            bool             is_mol;
        };
        constexpr size_t kStackMax = 64;
        TaggedEntry stack_buf[kStackMax];
        std::vector<TaggedEntry> heap_buf;
        TaggedEntry * tagged = stack_buf;
        if ( pb > kStackMax )
        {
            heap_buf.resize( pb );
            tagged = heap_buf.data();
        }
        for ( size_t b = 0; b < pb; ++b )
        {
            const Node * n = nodes[b];
            const NodeType & nt = n->get_type();
            const size_t in_d = n->in_degree();
            const size_t out_d = n->out_degree();
            tagged[b] = TaggedEntry{
                nt.type_hash(),
                n,
                &nt,
                static_cast<uint32_t>(b),
                static_cast<uint16_t>(in_d > 0xFFFFu ? 0xFFFFu : in_d),
                static_cast<uint16_t>(out_d > 0xFFFFu ? 0xFFFFu : out_d),
                (!nt.is_bond_type() && in_d == 0)
            };
        }
        std::sort( tagged, tagged + pb, []( const TaggedEntry & a, const TaggedEntry & b ) {
            if ( a.type_hash != b.type_hash ) return a.type_hash < b.type_hash;
            return a.b_idx < b.b_idx;
        } );

        built->entries.resize( pb );
        built->buckets.reserve( pb < 16 ? pb : 16 );
        const uint64_t bond_hash = BOND_NODE_TYPE.type_hash();
        size_t i = 0;
        while ( i < pb )
        {
            const uint64_t h = tagged[i].type_hash;
            const uint32_t start = static_cast<uint32_t>(i);
            const NodeType * uniform_type = tagged[i].type;
            uint32_t mol_cnt = 0;
            while ( i < pb && tagged[i].type_hash == h )
            {
                if ( tagged[i].type != uniform_type ) uniform_type = nullptr;
                built->entries[i] = PatternGraphMatchIndex::NodeEntry{
                    tagged[i].node,
                    tagged[i].type,
                    tagged[i].b_idx,
                    tagged[i].in_deg,
                    tagged[i].out_deg
                };
                if ( tagged[i].is_mol ) ++mol_cnt;
                ++i;
            }
            if ( h == bond_hash )
                built->bond_bucket_idx = static_cast<int32_t>(built->buckets.size());
            built->buckets.push_back( PatternGraphMatchIndex::TypeBucket{
                h, uniform_type, start, static_cast<uint32_t>(i), mol_cnt
            } );
        }
    }

    PatternGraphMatchIndex * expected = nullptr;
    if ( !match_index_.compare_exchange_strong( expected, built,
            std::memory_order_release, std::memory_order_acquire ) )
    {
        delete built;
        return *expected;
    }
    return *built;
}

