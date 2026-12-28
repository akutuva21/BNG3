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
#include <cstdlib>
#include <iostream>
#include <mutex>
using namespace BNGcore;

namespace {

static constexpr char kTwoDigits[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

inline char* writeIntFast(char* dst, int value) noexcept {
    if (value >= 0) {
        if (value < 10) {
            *dst++ = static_cast<char>('0' + value);
            return dst;
        }
        if (value < 100) {
            dst[0] = kTwoDigits[value * 2];
            dst[1] = kTwoDigits[value * 2 + 1];
            return dst + 2;
        }
        if (value < 1000) {
            const int hi = value / 100;
            const int lo = value - hi * 100;
            dst[0] = static_cast<char>('0' + hi);
            dst[1] = kTwoDigits[lo * 2];
            dst[2] = kTwoDigits[lo * 2 + 1];
            return dst + 3;
        }
    }
    auto [ptr, ec] = std::to_chars(dst, dst + 16, value);
    return (ec == std::errc()) ? ptr : dst;
}

inline void appendInt(std::string& out, int value) {
    char buf[16];
    char* end = writeIntFast(buf, value);
    out.append(buf, static_cast<size_t>(end - buf));
}

// Nauty 2.4 stores working buffers and graph state in file-scope static globals
// (g, canong, orbits, stats, defltwork, workperm, etc.). Serialize calls across
// threads when independent models run under py::gil_scoped_release.
std::mutex g_nautyMutex;
std::atomic<uint64_t> g_nextPatternGraphVersion{ 1 };

// Flat stack-backed open-addressed pointer hash map (Node* -> Node*).
struct FlatNodePtrMap {
    static constexpr size_t kStackCap = 512;
    struct Slot {
        const Node* key;
        Node* val;
    };
    Slot stack_slots[kStackCap];
    std::vector<Slot> heap_slots;
    Slot* slots = stack_slots;
    size_t mask = kStackCap - 1;

    explicit FlatNodePtrMap(size_t n_expected) {
        size_t cap = 16;
        while (cap < n_expected * 2 + 4) cap <<= 1;
        if (cap <= kStackCap) {
            slots = stack_slots;
        } else {
            heap_slots.resize(cap);
            slots = heap_slots.data();
        }
        mask = cap - 1;
        std::memset(slots, 0, cap * sizeof(Slot));
    }

    static inline size_t hashPtr(const Node* p) noexcept {
        uintptr_t x = reinterpret_cast<uintptr_t>(p);
        x ^= x >> 16;
        x *= 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(x >> 32) ^ static_cast<size_t>(x);
    }

    inline void insert(const Node* key, Node* val) noexcept {
        size_t idx = hashPtr(key) & mask;
        while (slots[idx].key != nullptr) {
            idx = (idx + 1) & mask;
        }
        slots[idx] = { key, val };
    }

    inline Node* find(const Node* key) const noexcept {
        size_t idx = hashPtr(key) & mask;
        while (true) {
            const Node* k = slots[idx].key;
            if (k == key) return slots[idx].val;
            if (k == nullptr) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
};

// Flat stack-backed open-addressed pointer hash set (Node*) with automatic growth.
struct FlatNodePtrSet {
    static constexpr size_t kStackCap = 128;
    const Node* stack_slots[kStackCap];
    std::vector<const Node*> heap_slots;
    const Node** slots = stack_slots;
    size_t cap = kStackCap;
    size_t mask = kStackCap - 1;
    size_t count = 0;

    explicit FlatNodePtrSet(size_t n_expected = 32) {
        size_t c = 32;
        while (c < n_expected * 2 + 8) c <<= 1;
        if (c <= kStackCap) {
            slots = stack_slots;
        } else {
            heap_slots.resize(c);
            slots = heap_slots.data();
        }
        cap = c;
        mask = c - 1;
        std::memset(slots, 0, cap * sizeof(const Node*));
    }

    void grow() {
        const size_t new_cap = cap << 1;
        std::vector<const Node*> next(new_cap, nullptr);
        const size_t new_mask = new_cap - 1;
        for (size_t i = 0; i < cap; ++i) {
            const Node* k = slots[i];
            if (k == nullptr) continue;
            size_t idx = FlatNodePtrMap::hashPtr(k) & new_mask;
            while (next[idx] != nullptr) idx = (idx + 1) & new_mask;
            next[idx] = k;
        }
        heap_slots.swap(next);
        slots = heap_slots.data();
        cap = new_cap;
        mask = new_mask;
    }

    inline bool insert(const Node* key) {
        if ((count + 1) * 2 > cap) grow();
        size_t idx = FlatNodePtrMap::hashPtr(key) & mask;
        while (true) {
            const Node* k = slots[idx];
            if (k == key) return false;
            if (k == nullptr) {
                slots[idx] = key;
                ++count;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
};

// Flat stack-backed open-addressed pointer -> index hash map (Node* -> int32_t).
struct FlatNodeIdxMap {
    static constexpr size_t kStackCap = 256;
    struct Slot {
        const Node* key;
        int32_t val;
    };
    Slot stack_slots[kStackCap];
    std::vector<Slot> heap_slots;
    Slot* slots = stack_slots;
    size_t mask = kStackCap - 1;

    explicit FlatNodeIdxMap(size_t n_expected) {
        size_t cap = 16;
        while (cap < n_expected * 2 + 4) cap <<= 1;
        if (cap <= kStackCap) {
            slots = stack_slots;
        } else {
            heap_slots.resize(cap);
            slots = heap_slots.data();
        }
        mask = cap - 1;
        std::memset(slots, 0, cap * sizeof(Slot));
    }

    inline void insert(const Node* key, int32_t val) noexcept {
        size_t idx = FlatNodePtrMap::hashPtr(key) & mask;
        while (slots[idx].key != nullptr) idx = (idx + 1) & mask;
        slots[idx] = { key, val };
    }

    inline int32_t find(const Node* key) const noexcept {
        size_t idx = FlatNodePtrMap::hashPtr(key) & mask;
        while (true) {
            const Node* k = slots[idx].key;
            if (k == key) return slots[idx].val;
            if (k == nullptr) return -1;
            idx = (idx + 1) & mask;
        }
    }
};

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


// Copy constructor (zero-Map O(N + E) flat-hash copy)
PatternGraph::PatternGraph ( const PatternGraph & source )
  : canonical_flag( source.canonical_flag ),
    rawString_( source.rawString_ )
{
    const size_t n = source.nodes.size();
    if ( n > 0 )
    {
        nodes.reserve( n );
        FlatNodePtrMap ptrMap( n );
        for ( size_t i = 0; i < n; ++i )
        {
            const Node* orig_node = source.nodes[i];
            Node* copy_node = orig_node->clone();
            nodes.push_back( copy_node );
            ptrMap.insert( orig_node, copy_node );
        }
        for ( size_t i = 0; i < n; ++i )
        {
            const Node* orig_node = source.nodes[i];
            Node* copy_node = nodes[i];
            const auto edges_end = orig_node->edges_out_end();
            for ( auto edge_iter = orig_node->edges_out_begin(); edge_iter != edges_end; ++edge_iter )
            {
                Node* target = ptrMap.find( *edge_iter );
                if ( target != nullptr )
                {
                    copy_node->add_edge_out( target );
                    target->add_edge_in( copy_node );
                }
            }
        }
    }
    if ( canonical_flag )
        label = source.label;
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

    const size_t n = source.nodes.size();
    const size_t base = nodes.size();
    nodes.reserve( base + n );

    if ( n > 0 )
    {
        FlatNodePtrMap ptrMap( n );
        // copy nodes and build map from original nodes to copied nodes
        for ( size_t i = 0; i < n; ++i )
        {
            Node* orig_node = source.nodes[i];
            Node* copy_node = orig_node->clone();
            add_node_bulk ( copy_node );
            ptrMap.insert( orig_node, copy_node );
            copy_map->insert( orig_node, copy_node );
        }

        // relink edges in O(1) via flat pointer map instead of O(log N) std::map lookups
        for ( size_t i = 0; i < n; ++i )
        {
            const Node* orig_node = source.nodes[i];
            Node* copy_node = nodes[base + i];
            const auto edges_end = orig_node->edges_out_end();
            for ( auto edge_iter = orig_node->edges_out_begin(); edge_iter != edges_end; ++edge_iter )
            {
                Node* target = ptrMap.find( *edge_iter );
                if ( target != nullptr )
                {
                    add_edge_bulk ( copy_node, target );
                }
            }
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



// gather descendents of a node (iterative flat-hash traversal, zero std::set heap allocations)
void
PatternGraph::gather_subtree ( Node * curr_node, node_container_t & visited, node_container_t & bonds )
{
    if ( curr_node == nullptr ) return;
    FlatNodePtrSet visited_set( visited.size() + 16 );
    FlatNodePtrSet bonds_set( bonds.size() + 8 );
    for ( Node* n : visited ) visited_set.insert( n );
    for ( Node* b : bonds ) bonds_set.insert( b );

    constexpr size_t kStackMax = 64;
    Node* dfs_stack_s[kStackMax];
    std::vector<Node*> dfs_stack_h;
    size_t sp = 0;
    auto push = [&]( Node* n ) {
        if ( dfs_stack_h.empty() ) {
            if ( sp < kStackMax ) {
                dfs_stack_s[sp++] = n;
            } else {
                dfs_stack_h.assign( dfs_stack_s, dfs_stack_s + kStackMax );
                dfs_stack_h.push_back( n );
                ++sp;
            }
        } else {
            dfs_stack_h.push_back( n );
            ++sp;
        }
    };
    auto pop = [&]() -> Node* {
        --sp;
        if ( dfs_stack_h.empty() ) return dfs_stack_s[sp];
        Node* top = dfs_stack_h.back();
        dfs_stack_h.pop_back();
        return top;
    };

    push( curr_node );
    while ( sp > 0 )
    {
        Node* u = pop();
        const NodeType& ut = u->get_type();
        if ( ut.is_entity_subtype() )
        {
            if ( visited_set.insert( u ) )
            {
                visited.push_back( u );
                // Push children in reverse order to preserve exact DFS visit order.
                const size_t deg = u->out_degree();
                if ( deg > 0 )
                {
                    auto beg = u->edges_out_begin();
                    for ( size_t i = deg; i > 0; --i )
                        push( *(beg + static_cast<ptrdiff_t>(i - 1)) );
                }
            }
        }
        else if ( ut.is_link_subtype() )
        {
            if ( bonds_set.insert( u ) )
                bonds.push_back( u );
        }
    }
}


// gather nodes connected to a node by any path (forward or reverse)
void
PatternGraph::gather_connected ( Node * curr_node, node_container_t & visited )
{
    if ( curr_node == nullptr ) return;
    FlatNodePtrSet visited_set( visited.size() + 32 );
    for ( Node* n : visited ) visited_set.insert( n );

    size_t q_head = visited.size();
    if ( visited_set.insert( curr_node ) )
        visited.push_back( curr_node );

    while ( q_head < visited.size() )
    {
        Node* u = visited[q_head++];
        for ( auto it = u->edges_in_begin(); it != u->edges_in_end(); ++it )
        {
            if ( visited_set.insert( *it ) )
                visited.push_back( *it );
        }
        for ( auto it = u->edges_out_begin(); it != u->edges_out_end(); ++it )
        {
            if ( visited_set.insert( *it ) )
                visited.push_back( *it );
        }
    }
}


// write graph as string
namespace {

struct CompSortEntry {
    const Node* node;
    const NodeType* type;
    const State* state;
    int bonds;
    int index;
};

inline int countBoundLinksFast(const Node* comp) {
    int bonds = 0;
    for (auto it = comp->edges_out_begin(); it != comp->edges_out_end(); ++it) {
        const Node* lnk = *it;
        if (!lnk->get_type().is_link_subtype()) continue;
        const State& st = lnk->get_state();
        if (&st == &BOUND_STATE) {
            ++bonds;
        } else if (&st != &UNBOUND_STATE && !st.is_wildcard() && st == BOUND_STATE) {
            ++bonds;
        }
    }
    return bonds;
}

inline bool compSortLess(const CompSortEntry& a, const CompSortEntry& b) {
    if (a.type != b.type) {
        const int typeCmp = compare_node_types_strict(*a.type, *b.type);
        if (typeCmp != 0) return typeCmp < 0;
    }
    if (a.state != b.state) {
        const int stateCmp = compare_states_strict(*a.state, *b.state);
        if (stateCmp != 0) return stateCmp < 0;
    }
    if (a.bonds != b.bonds) return a.bonds > b.bonds;
    return a.index < b.index;
}

inline void sortCompSlice(CompSortEntry* arr, std::size_t n) {
    if (n <= 1) return;
    if (n <= 16) {
        for (std::size_t i = 1; i < n; ++i) {
            CompSortEntry key = arr[i];
            std::size_t j = i;
            while (j > 0 && compSortLess(key, arr[j - 1])) {
                arr[j] = arr[j - 1];
                --j;
            }
            arr[j] = key;
        }
    } else {
        std::sort(arr, arr + n, compSortLess);
    }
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
    // Most root molecules have in_degree == 0, skipping the edges_in scan.
    constexpr std::size_t kRootStackMax = 32;
    Node* rootStack[kRootStackMax];
    node_container_t rootHeap;
    std::size_t nRoots = 0;
    for (Node* node : nodes) {
        if (!node->get_type().is_entity_subtype()) continue;
        bool has_parents = false;
        if (node->in_degree() != 0) {
            for (auto edge_iter = node->edges_in_begin(); edge_iter != node->edges_in_end(); ++edge_iter) {
                if ((*edge_iter)->get_type().is_entity_subtype()) {
                    has_parents = true;
                    break;
                }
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
    Node** roots = rootHeap.empty() ? rootStack : rootHeap.data();

    if (nRoots > 1) {
        // First sort strictly by (NodeType, index). If all molecule types are distinct,
        // we are already done in one pass without computing any component lists.
        auto molTypeIdxLess = [](const Node* a, const Node* b) -> bool {
            const NodeType& ta = a->get_type();
            const NodeType& tb = b->get_type();
            if (&ta != &tb) {
                const int cmp = compare_node_types_strict(ta, tb);
                if (cmp != 0) return cmp < 0;
            }
            return a->get_index() < b->get_index();
        };
        if (nRoots <= 16) {
            for (std::size_t i = 1; i < nRoots; ++i) {
                Node* key = roots[i];
                std::size_t j = i;
                while (j > 0 && molTypeIdxLess(key, roots[j - 1])) {
                    roots[j] = roots[j - 1];
                    --j;
                }
                roots[j] = key;
            }
        } else {
            std::sort(roots, roots + nRoots, molTypeIdxLess);
        }

        // Only resolve tied runs of identical molecule NodeType using Perl BNG2
        // convention (cmp_molecule): num components, component-by-component, index.
        constexpr std::size_t kPoolStackMax = 128;
        CompSortEntry poolStack[kPoolStackMax];
        std::vector<CompSortEntry> poolHeap;
        struct RunSpan {
            Node* node;
            uint32_t off;
            uint32_t len;
            int index;
        };
        RunSpan spanStack[kRootStackMax];
        std::vector<RunSpan> spanHeap;

        for (std::size_t runStart = 0; runStart < nRoots; ) {
            std::size_t runEnd = runStart + 1;
            const NodeType& rt = roots[runStart]->get_type();
            while (runEnd < nRoots &&
                   (&roots[runEnd]->get_type() == &rt ||
                    compare_node_types_strict(rt, roots[runEnd]->get_type()) == 0)) {
                ++runEnd;
            }
            const std::size_t runLen = runEnd - runStart;
            if (runLen > 1) {
                std::size_t totalComps = 0;
                for (std::size_t k = runStart; k < runEnd; ++k) {
                    totalComps += roots[k]->out_degree();
                }
                CompSortEntry* pool = poolStack;
                if (totalComps > kPoolStackMax) {
                    poolHeap.resize(totalComps);
                    pool = poolHeap.data();
                }
                RunSpan* spans = spanStack;
                if (runLen > kRootStackMax) {
                    spanHeap.resize(runLen);
                    spans = spanHeap.data();
                }
                uint32_t curOff = 0;
                for (std::size_t k = 0; k < runLen; ++k) {
                    Node* mol = roots[runStart + k];
                    const uint32_t startOff = curOff;
                    for (auto it = mol->edges_out_begin(); it != mol->edges_out_end(); ++it) {
                        const Node* ch = *it;
                        if (ch->get_type().is_entity_subtype()) {
                            pool[curOff++] = { ch, &ch->get_type(), &ch->get_state(),
                                               countBoundLinksFast(ch), ch->get_index() };
                        }
                    }
                    const uint32_t clen = curOff - startOff;
                    sortCompSlice(pool + startOff, clen);
                    spans[k] = { mol, startOff, clen, mol->get_index() };
                }
                auto spanLess = [pool](const RunSpan& a, const RunSpan& b) -> bool {
                    if (a.len != b.len) return a.len < b.len;
                    const CompSortEntry* ac = pool + a.off;
                    const CompSortEntry* bc = pool + b.off;
                    for (uint32_t i = 0; i < a.len; ++i) {
                        if (ac[i].type != bc[i].type) {
                            const int tc = compare_node_types_strict(*ac[i].type, *bc[i].type);
                            if (tc != 0) return tc < 0;
                        }
                        if (ac[i].state != bc[i].state) {
                            const int sc = compare_states_strict(*ac[i].state, *bc[i].state);
                            if (sc != 0) return sc < 0;
                        }
                        if (ac[i].bonds != bc[i].bonds) return ac[i].bonds > bc[i].bonds;
                    }
                    return a.index < b.index;
                };
                if (runLen <= 16) {
                    for (std::size_t i = 1; i < runLen; ++i) {
                        RunSpan key = spans[i];
                        std::size_t j = i;
                        while (j > 0 && spanLess(key, spans[j - 1])) {
                            spans[j] = spans[j - 1];
                            --j;
                        }
                        spans[j] = key;
                    }
                } else {
                    std::sort(spans, spans + runLen, spanLess);
                }
                for (std::size_t k = 0; k < runLen; ++k) {
                    roots[runStart + k] = spans[k].node;
                }
            }
            runStart = runEnd;
        }
    }

    int ii = 1;
    thread_local std::vector<std::pair<const Node*, int>> bond_index;
    bond_index.clear();
    if (bond_index.capacity() > 256) {
        std::vector<std::pair<const Node*, int>>().swap(bond_index);
    }
    std::string s;
    s.reserve(std::max<std::size_t>(nRoots * 24, nodes.size() * 6));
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
        s.append("||", 2);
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

namespace {

// State key encoding for O(1) exact comparison of common states within identical NodeTypes:
// - 0: NULL_STATE_TYPE
// - 1: BOUND_STATE
// - 2: UNBOUND_STATE
// - bit 63 set + exact short LabelState (len <= 7): [1][56-bit big-endian chars][len in low 7 bits]
// - UINT64_MAX: fallback to compare_states_strict
static constexpr uint64_t kStateKeyFallback = ~0ULL;
static constexpr uint64_t kStateKeyShortLabelTag = (1ULL << 63);

inline uint64_t encodeStateKey(const State* st) noexcept {
    if (&st->get_type() == &NULL_STATE_TYPE) return 0ULL;
    if (st == &BOUND_STATE) return 1ULL;
    if (st == &UNBOUND_STATE) return 2ULL;
    if (st->isExactLabelState()) {
        const auto& raw = static_cast<const LabelState*>(st)->raw_value();
        const size_t len = raw.size();
        if (len <= 7) {
            uint64_t k = kStateKeyShortLabelTag | static_cast<uint64_t>(len);
            for (size_t i = 0; i < len; ++i) {
                k |= static_cast<uint64_t>(static_cast<unsigned char>(raw[i])) << (55 - 8 * i);
            }
            return k;
        }
    }
    return kStateKeyFallback;
}

struct CanonSortEntry {
    Node* node;
    uint64_t type_hash;
    uint64_t state_key;
    const NodeType* type;
    const State* state;
    int prior_idx;
    uint32_t deg;
};

inline int compareEntryStateFast(const CanonSortEntry& a, const CanonSortEntry& b) {
    if (a.state == b.state) return 0;
    if (a.type == b.type && a.state_key != kStateKeyFallback && b.state_key != kStateKeyFallback) {
        if (a.state_key != b.state_key) return (a.state_key < b.state_key) ? -1 : 1;
        return 0;
    }
    return compare_states_strict(*a.state, *b.state);
}

inline bool canonEntryLessIgnoreIdx(const CanonSortEntry& a, const CanonSortEntry& b) {
    if (a.type != b.type) {
        if (a.type_hash != b.type_hash) return a.type_hash < b.type_hash;
        const int tc = compare_node_types_strict(*a.type, *b.type);
        if (tc != 0) return tc < 0;
    }
    const int sc = compareEntryStateFast(a, b);
    if (sc != 0) return sc < 0;
    return a.deg < b.deg;
}

inline bool canonEntryLessWithIdx(const CanonSortEntry& a, const CanonSortEntry& b) {
    if (a.type != b.type) {
        if (a.type_hash != b.type_hash) return a.type_hash < b.type_hash;
        const int tc = compare_node_types_strict(*a.type, *b.type);
        if (tc != 0) return tc < 0;
    }
    const int sc = compareEntryStateFast(a, b);
    if (sc != 0) return sc < 0;
    if (a.prior_idx != b.prior_idx) return a.prior_idx < b.prior_idx;
    return a.deg < b.deg;
}

// Fast inline canonical node-label formatter matching Node::append_label byte-for-byte.
inline void appendCanonNodeLabel(std::string& out, int idx, const Node* node) {
    appendInt(out, idx);
    const NodeType& nt = node->get_type();
    const State& st = node->get_state();
    if (&nt == &BOND_NODE_TYPE) {
        if (&st == &BOUND_STATE) {
            out.append(":!~<!>+", 7);
            return;
        }
        if (&st == &UNBOUND_STATE) {
            out.append(":!~<!>-", 7);
            return;
        }
    }
    out.push_back(':');
    out += nt.get_type_name();
    const StateType& stype = st.get_type();
    if (&stype == &NULL_STATE_TYPE) {
        out.append("~<0>", 4);
    } else if (const LabelState* ls = st.asLabelState()) {
        out.append("~<", 2);
        out += stype.get_label_ref();
        out.push_back('>');
        out += ls->raw_value();
    } else {
        st.append_label(out);
    }
}

// Lightweight 1-WL equitable partition refiner + exact twin-cell collapse.
// Keeps common graphs (nv <= 320) 100% on stack with zero certificate or search-tree allocation.
struct RefineScratch {
    int nv;
    const int* sg_v;
    const int* sg_d;
    const int* sg_e;

    static constexpr int kStack = 320;
    int deg_s[kStack];
    int touched_c_s[kStack];
    int hit_cnt_s[kStack];
    int touched_v_s[kStack];
    int active_q_s[kStack];
    uint8_t in_active_s[kStack];

    std::vector<int> scratch_h;
    std::vector<uint8_t> in_active_h;

    int* deg;
    int* touched_c;
    int* hit_cnt;
    int* touched_v;
    int* active_q;
    uint8_t* in_active;

    RefineScratch(int n, const int* v, const int* d, const int* e)
        : nv(n), sg_v(v), sg_d(d), sg_e(e) {
        if (nv <= kStack) {
            deg       = deg_s;
            touched_c = touched_c_s;
            hit_cnt   = hit_cnt_s;
            touched_v = touched_v_s;
            active_q  = active_q_s;
            in_active = in_active_s;
        } else {
            scratch_h.resize(static_cast<size_t>(nv) * 5);
            deg       = scratch_h.data();
            touched_c = deg + nv;
            hit_cnt   = touched_c + nv;
            touched_v = hit_cnt + nv;
            active_q  = touched_v + nv;
            in_active_h.resize(static_cast<size_t>(nv));
            in_active = in_active_h.data();
        }
        std::memset(deg, 0, static_cast<size_t>(nv) * sizeof(int));
        std::memset(hit_cnt, 0, static_cast<size_t>(nv) * sizeof(int));
        std::memset(in_active, 0, static_cast<size_t>(nv));
    }

    int refine(int* lab, int* cell_len, int* v_cell, int num_cells, int q_tail) {
        int q_head = 0;
        while (q_head < q_tail && num_cells < nv) {
            const int w = active_q[q_head++];
            in_active[w] = 0;
            const int wlen = cell_len[w];

            // Fast O(1) path for singleton pendant splitter (degree == 1): avoids all deg/hit/touched writes.
            if (wlen == 1) {
                const int u = lab[w];
                const int ud = sg_d[u];
                if (ud == 0) continue;
                if (ud == 1) {
                    const int v = sg_e[sg_v[u]];
                    const int tc = v_cell[v];
                    const int tlen = cell_len[tc];
                    if (tlen <= 1) continue;
                    const int split_pos = tc + tlen - 1;
                    for (int k = tc; k < tc + tlen; ++k) {
                        if (lab[k] == v) {
                            lab[k] = lab[split_pos];
                            lab[split_pos] = v;
                            break;
                        }
                    }
                    cell_len[tc] = tlen - 1;
                    cell_len[split_pos] = 1;
                    v_cell[v] = split_pos;
                    ++num_cells;
                    if (in_active[tc]) {
                        active_q[q_tail++] = split_pos;
                        in_active[split_pos] = 1;
                    } else {
                        // On equal subcell sizes (tlen == 2), push `tc` to preserve bond-to-molecule monotonicity.
                        const int push_c = (tlen == 2) ? tc : split_pos;
                        active_q[q_tail++] = push_c;
                        in_active[push_c] = 1;
                    }
                    continue;
                }
            }

            int n_tc = 0;
            int n_tv = 0;
            int max_hit_deg = 0;

            for (int p = w; p < w + wlen; ++p) {
                const int u = lab[p];
                const int e_beg = sg_v[u];
                const int e_end = e_beg + sg_d[u];
                for (int ei = e_beg; ei < e_end; ++ei) {
                    const int v = sg_e[ei];
                    const int tc = v_cell[v];
                    if (cell_len[tc] <= 1) continue;
                    const int d_prev = deg[v];
                    if (d_prev == 0) {
                        if (hit_cnt[tc] == 0) touched_c[n_tc++] = tc;
                        ++hit_cnt[tc];
                        touched_v[n_tv++] = v;
                    }
                    const int d_new = d_prev + 1;
                    deg[v] = d_new;
                    if (d_new > max_hit_deg) max_hit_deg = d_new;
                }
            }
            if (n_tc == 0) continue;

            if (n_tc > 1) {
                if (n_tc <= 16) {
                    for (int i = 1; i < n_tc; ++i) {
                        int key = touched_c[i], j = i - 1;
                        while (j >= 0 && touched_c[j] > key) { touched_c[j + 1] = touched_c[j]; --j; }
                        touched_c[j + 1] = key;
                    }
                } else {
                    std::sort(touched_c, touched_c + n_tc);
                }
            }

            if (max_hit_deg == 1) {
                // Fast binary split path (ascending: deg == 0 first at tc, deg == 1 second at tc + len0).
                for (int ci = 0; ci < n_tc; ++ci) {
                    const int tc = touched_c[ci];
                    const int tlen = cell_len[tc];
                    const int hits = hit_cnt[tc];
                    hit_cnt[tc] = 0;
                    if (hits == tlen) continue; // All vertices in cell have deg == 1 -> no split!

                    int lo = tc;
                    int hi = tc + tlen - 1;
                    while (lo < hi) {
                        while (lo < hi && deg[lab[lo]] == 0) ++lo;
                        while (lo < hi && deg[lab[hi]] != 0) --hi;
                        if (lo < hi) {
                            const int a = lab[lo];
                            lab[lo] = lab[hi];
                            lab[hi] = a;
                            ++lo; --hi;
                        }
                    }
                    const int split_pos = tc + (tlen - hits);
                    const int len0 = split_pos - tc;
                    const int len1 = hits;
                    cell_len[tc] = len0;
                    cell_len[split_pos] = len1;
                    for (int k = split_pos; k < tc + tlen; ++k) v_cell[lab[k]] = split_pos;
                    ++num_cells;
                    if (in_active[tc]) {
                        active_q[q_tail++] = split_pos;
                        in_active[split_pos] = 1;
                    } else {
                        // On equal subcell sizes (len0 == len1), push `tc` to preserve bond-to-molecule monotonicity.
                        const int push_c = (len0 > len1) ? split_pos : tc;
                        active_q[q_tail++] = push_c;
                        in_active[push_c] = 1;
                    }
                }
            } else {
                for (int ci = 0; ci < n_tc; ++ci) {
                    const int tc = touched_c[ci];
                    const int tlen = cell_len[tc];
                    const int hits = hit_cnt[tc];
                    hit_cnt[tc] = 0;

                    int min_d = deg[lab[tc]];
                    int max_d = min_d;
                    for (int k = tc + 1; k < tc + tlen; ++k) {
                        const int d = deg[lab[k]];
                        if (d < min_d) min_d = d;
                        if (d > max_d) max_d = d;
                    }
                    if (min_d == max_d) continue;

                    if (min_d == 0 && max_d == 1) {
                        int lo = tc;
                        int hi = tc + tlen - 1;
                        while (lo < hi) {
                            while (lo < hi && deg[lab[lo]] == 0) ++lo;
                            while (lo < hi && deg[lab[hi]] != 0) --hi;
                            if (lo < hi) {
                                const int a = lab[lo];
                                lab[lo] = lab[hi];
                                lab[hi] = a;
                                ++lo; --hi;
                            }
                        }
                        const int split_pos = tc + (tlen - hits);
                        const int len0 = split_pos - tc;
                        const int len1 = hits;
                        cell_len[tc] = len0;
                        cell_len[split_pos] = len1;
                        for (int k = split_pos; k < tc + tlen; ++k) v_cell[lab[k]] = split_pos;
                        ++num_cells;
                        if (in_active[tc]) {
                            active_q[q_tail++] = split_pos;
                            in_active[split_pos] = 1;
                        } else {
                            const int push_c = (len0 > len1) ? split_pos : tc;
                            active_q[q_tail++] = push_c;
                            in_active[push_c] = 1;
                        }
                    } else {
                        if (tlen <= 24) {
                            for (int i = tc + 1; i < tc + tlen; ++i) {
                                const int v = lab[i];
                                const int dv = deg[v];
                                int j = i - 1;
                                while (j >= tc && deg[lab[j]] > dv) {
                                    lab[j + 1] = lab[j];
                                    --j;
                                }
                                lab[j + 1] = v;
                            }
                        } else {
                            std::sort(lab + tc, lab + tc + tlen,
                                      [&](int a, int b) { return deg[a] < deg[b]; });
                        }

                        const bool was_active = (in_active[tc] != 0);
                        int largest_start = tc;
                        int largest_len = -1;
                        int n_sub = 0;
                        int sub_starts_s[32];
                        std::vector<int> sub_starts_h;
                        int* sub_starts = sub_starts_s;
                        if (tlen > 32) {
                            sub_starts_h.resize(static_cast<size_t>(tlen));
                            sub_starts = sub_starts_h.data();
                        }

                        for (int k = tc; k < tc + tlen; ) {
                            const int d = deg[lab[k]];
                            int end = k + 1;
                            while (end < tc + tlen && deg[lab[end]] == d) ++end;
                            const int slen = end - k;
                            cell_len[k] = slen;
                            for (int m = k; m < end; ++m) v_cell[lab[m]] = k;
                            sub_starts[n_sub++] = k;
                            if (slen >= largest_len) {
                                largest_len = slen;
                                largest_start = k;
                            }
                            k = end;
                        }
                        num_cells += (n_sub - 1);
                        for (int si = 0; si < n_sub; ++si) {
                            const int sc = sub_starts[si];
                            if (was_active) {
                                if (sc != tc) {
                                    active_q[q_tail++] = sc;
                                    in_active[sc] = 1;
                                }
                            } else if (sc != largest_start) {
                                active_q[q_tail++] = sc;
                                in_active[sc] = 1;
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < n_tv; ++i) deg[touched_v[i]] = 0;
        }
        while (q_head < q_tail) in_active[active_q[q_head++]] = 0;
        return num_cells;
    }

    int collapseTwinCells(int* lab, int* cell_len, int* v_cell, int num_cells) const {
        for (int c = 0; c < nv && num_cells < nv; ) {
            const int len = cell_len[c];
            if (len <= 1) {
                c += len;
                continue;
            }
            const int u0 = lab[c];
            const int d0 = sg_d[u0];
            bool all_twins = true;
            if (d0 == 0) {
                for (int k = 1; k < len; ++k) {
                    if (sg_d[lab[c + k]] != 0) { all_twins = false; break; }
                }
            } else if (d0 == 1) {
                const int nbr0 = sg_e[sg_v[u0]];
                if (v_cell[nbr0] == c) {
                    all_twins = false;
                } else {
                    for (int k = 1; k < len; ++k) {
                        const int uk = lab[c + k];
                        if (sg_d[uk] != 1 || sg_e[sg_v[uk]] != nbr0) {
                            all_twins = false;
                            break;
                        }
                    }
                }
            } else if (d0 == 2) {
                int a0 = sg_e[sg_v[u0]];
                int b0 = sg_e[sg_v[u0] + 1];
                if (a0 > b0) std::swap(a0, b0);
                if (v_cell[a0] == c || v_cell[b0] == c) {
                    all_twins = false;
                } else {
                    for (int k = 1; k < len; ++k) {
                        const int uk = lab[c + k];
                        if (sg_d[uk] != 2) { all_twins = false; break; }
                        int ak = sg_e[sg_v[uk]];
                        int bk = sg_e[sg_v[uk] + 1];
                        if (ak > bk) std::swap(ak, bk);
                        if (ak != a0 || bk != b0) { all_twins = false; break; }
                    }
                }
            } else {
                all_twins = false;
            }

            if (all_twins) {
                for (int k = 0; k < len; ++k) {
                    cell_len[c + k] = 1;
                    v_cell[lab[c + k]] = c + k;
                }
                num_cells += (len - 1);
            }
            c += len;
        }
        return num_cells;
    }
};

// Lazy Individualization-Refinement canonicalizer (only constructed when 1-WL + Twin Collapse
// leaves a non-discrete equitable partition). Uses stack-backed arenas + McKay backjump.
struct CanonIRSearch {
    RefineScratch& rs;
    int nv;

    static constexpr int kStack = 128;
    static constexpr int kCertStack = 768;
    static constexpr int kSnapStack = 2048;
    static constexpr int kOrbitStack = 512;
    static constexpr int kMaxDepth = 64;

    int pos_s[kStack];
    int best_lab_s[kStack];
    int first_lab_s[kStack];
    int best_cert_s[kCertStack];
    int first_cert_s[kCertStack];
    int cur_cert_s[kCertStack];
    int snap_s[kSnapStack];
    int orbit_s[kOrbitStack];

    std::vector<int> aux_h;
    std::vector<int> cert_h;
    std::vector<int> snap_h;
    std::vector<int> orbit_h;

    int* pos_buf = pos_s;
    int* best_lab = best_lab_s;
    int* first_lab = first_lab_s;
    int* best_cert = best_cert_s;
    int* first_cert = first_cert_s;
    int* cur_cert = cur_cert_s;

    bool has_best = false;
    bool has_first = false;
    int backjump_depth = kMaxDepth;

    int chosen_v[kMaxDepth];
    int chosen_ci[kMaxDepth];
    size_t cands_off[kMaxDepth];
    uint64_t cur_inv[kMaxDepth];
    uint64_t best_inv[kMaxDepth];
    uint64_t first_inv[kMaxDepth];
    int best_depth = 0;
    int first_depth = 0;
    int orbit_depth_alloc = 0;
    bool orbit_on_heap = false;
    bool snap_on_heap = false;
    size_t snap_size = 0;

    static inline uint64_t computePartitionInv(const int* cell_len, int n, int num_cells) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int c = 0; c < n; ) {
            const int len = cell_len[c];
            h ^= static_cast<uint64_t>(len);
            h *= 1099511628211ULL;
            c += len;
        }
        // Maximize num_cells first (invert into top 16 bits so smaller inv == more cells == faster termination).
        const uint64_t top = static_cast<uint64_t>(65535 - std::min(num_cells, 65535)) << 48;
        return top | (h & 0x0000FFFFFFFFFFFFULL);
    }

    CanonIRSearch(RefineScratch& refiner, int nde) : rs(refiner), nv(refiner.nv) {
        if (nv > kStack) {
            aux_h.resize(static_cast<size_t>(nv) * 3);
            pos_buf   = aux_h.data();
            best_lab  = pos_buf + nv;
            first_lab = best_lab + nv;
        }
        const int max_cert = nv + nde + 4;
        if (max_cert > kCertStack) {
            cert_h.resize(static_cast<size_t>(max_cert) * 3);
            best_cert  = cert_h.data();
            first_cert = best_cert + max_cert;
            cur_cert   = first_cert + max_cert;
        }
    }

    static inline int ufFind(int* parent, int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    static inline void ufUnion(int* parent, int a, int b) {
        int ra = ufFind(parent, a);
        int rb = ufFind(parent, b);
        if (ra != rb) {
            if (ra < rb) parent[rb] = ra;
            else parent[ra] = rb;
        }
    }

    inline int* snapData() noexcept { return snap_on_heap ? snap_h.data() : snap_s; }
    inline int* orbitData() noexcept { return orbit_on_heap ? orbit_h.data() : orbit_s; }

    void ensureSnapSize(size_t need) {
        if (!snap_on_heap) {
            if (need <= kSnapStack) {
                snap_size = need;
                return;
            }
            snap_h.reserve(std::max<size_t>(need * 2, 4096));
            snap_h.assign(snap_s, snap_s + snap_size);
            snap_on_heap = true;
        }
        snap_h.resize(need);
        snap_size = need;
    }

    void ensureOrbitDepth(int depth) {
        if (depth < orbit_depth_alloc) return;
        const int next_d = depth + 1;
        const size_t need = static_cast<size_t>(next_d) * static_cast<size_t>(nv);
        if (!orbit_on_heap) {
            if (need <= kOrbitStack) {
                orbit_depth_alloc = next_d;
                return;
            }
            orbit_h.reserve(std::max<size_t>(need * 2, 1024));
            orbit_h.assign(orbit_s, orbit_s + static_cast<size_t>(orbit_depth_alloc) * static_cast<size_t>(nv));
            orbit_on_heap = true;
        }
        orbit_h.resize(need);
        orbit_depth_alloc = next_d;
    }

    void recordAutomorphism(const int* ref_lab, const int* cur_lab, int depth) {
        for (int i = 0; i < nv; ++i) pos_buf[ref_lab[i]] = cur_lab[i];
        const int lim = std::min(depth, orbit_depth_alloc);
        int* orb_base = orbitData();
        const int* sn_base = snapData();
        for (int a = 0; a < lim; ++a) {
            int* par = orb_base + static_cast<size_t>(a) * static_cast<size_t>(nv);
            for (int u = 0; u < nv; ++u) {
                if (pos_buf[u] != u) ufUnion(par, u, pos_buf[u]);
            }
            const int cv = chosen_v[a];
            if (pos_buf[cv] != cv) {
                // McKay backjump: if chosen_v[a] is now in the same orbit as an earlier
                // tried sibling at depth `a`, the entire subtree under chosen_v[a] is
                // automorphic to that already-explored sibling!
                if (chosen_ci[a] > 0) {
                    const int rcv = ufFind(par, cv);
                    const int* cands_a = sn_base + cands_off[a];
                    for (int cj = 0; cj < chosen_ci[a]; ++cj) {
                        if (ufFind(par, cands_a[cj]) == rcv) {
                            if (a < backjump_depth) backjump_depth = a;
                            break;
                        }
                    }
                }
                break;
            }
        }
    }

    void evalLeaf(const int* lab, int depth, int inv_cmp_best, bool inv_eq_first) {
        for (int i = 0; i < nv; ++i) pos_buf[lab[i]] = i;

        int row_s[16];
        std::vector<int> row_h;

        // If inv_cmp_best < 0, our path invariant is strictly better than best_inv, so this leaf
        // strictly beats best regardless of adjacency certificate; still check first_cert if inv_eq_first.
        int cmp_best = (!has_best || inv_cmp_best < 0) ? -1 : (inv_cmp_best > 0 ? 1 : 0);
        int cmp_first = (!has_first) ? -1 : ((inv_eq_first && depth == first_depth) ? 0 : 1);
        int cert_pos = 0;

        for (int i = 0; i < nv; ++i) {
            const int u = lab[i];
            const int e_beg = rs.sg_v[u];
            const int d = rs.sg_d[u];
            int rlen = 0;
            int* row = row_s;
            if (d == 1) {
                const int p = pos_buf[rs.sg_e[e_beg]];
                if (p >= i) row_s[rlen++] = p;
            } else if (d == 2) {
                const int p0 = pos_buf[rs.sg_e[e_beg]];
                const int p1 = pos_buf[rs.sg_e[e_beg + 1]];
                if (p0 >= i) row_s[rlen++] = p0;
                if (p1 >= i) row_s[rlen++] = p1;
                if (rlen == 2 && row_s[0] > row_s[1]) std::swap(row_s[0], row_s[1]);
            } else {
                if (d > 16) {
                    row_h.resize(static_cast<size_t>(d));
                    row = row_h.data();
                }
                for (int k = 0; k < d; ++k) {
                    const int p = pos_buf[rs.sg_e[e_beg + k]];
                    if (p >= i) row[rlen++] = p;
                }
                if (rlen > 1) {
                    if (rlen <= 12) {
                        for (int a = 1; a < rlen; ++a) {
                            int key = row[a], b = a - 1;
                            while (b >= 0 && row[b] > key) { row[b + 1] = row[b]; --b; }
                            row[b + 1] = key;
                        }
                    } else {
                        std::sort(row, row + rlen);
                    }
                }
            }
            for (int k = 0; k <= rlen; ++k) {
                const int val = (k < rlen) ? row[k] : -1;
                if (cmp_best == 0) {
                    const int bv = best_cert[cert_pos];
                    if (val < bv) cmp_best = -1;
                    else if (val > bv) cmp_best = 1;
                }
                if (cmp_first == 0) {
                    const int fv = first_cert[cert_pos];
                    if (val < fv) cmp_first = -1;
                    else if (val > fv) cmp_first = 1;
                }
                cur_cert[cert_pos++] = val;
            }
            if (cmp_best > 0 && cmp_first != 0) return;
        }

        if (!has_first) {
            has_first = true;
            first_depth = depth;
            const int dlim = std::min(depth, kMaxDepth);
            if (dlim > 0) std::memcpy(first_inv, cur_inv, static_cast<size_t>(dlim) * sizeof(uint64_t));
            std::memcpy(first_lab, lab, static_cast<size_t>(nv) * sizeof(int));
            std::memcpy(first_cert, cur_cert, static_cast<size_t>(cert_pos) * sizeof(int));
        } else if (cmp_first == 0) {
            recordAutomorphism(first_lab, lab, depth);
        }

        if (!has_best || cmp_best < 0) {
            has_best = true;
            best_depth = depth;
            const int dlim = std::min(depth, kMaxDepth);
            if (dlim > 0) std::memcpy(best_inv, cur_inv, static_cast<size_t>(dlim) * sizeof(uint64_t));
            std::memcpy(best_lab, lab, static_cast<size_t>(nv) * sizeof(int));
            std::memcpy(best_cert, cur_cert, static_cast<size_t>(cert_pos) * sizeof(int));
        } else if (cmp_best == 0) {
            recordAutomorphism(best_lab, lab, depth);
        }
    }

    void search(int* lab, int* cell_len, int* v_cell, int num_cells, int depth,
                int inv_cmp_best, bool inv_eq_first) {
        if (num_cells == nv) {
            evalLeaf(lab, depth, inv_cmp_best, inv_eq_first);
            return;
        }

        // Select smallest non-singleton cell, tie-breaking by max vertex degree (100% invariant).
        int best_tc = -1;
        int best_tlen = nv + 1;
        int best_deg = -1;
        for (int c = 0; c < nv; ) {
            const int len = cell_len[c];
            if (len >= 2) {
                const int d = rs.sg_d[lab[c]];
                if (len < best_tlen || (len == best_tlen && d > best_deg)) {
                    best_tlen = len;
                    best_deg = d;
                    best_tc = c;
                }
            }
            c += len;
        }

        const int tc = best_tc;
        const int tlen = best_tlen;

        const size_t snap_off = snap_size;
        ensureSnapSize(snap_off + static_cast<size_t>(3 * nv + tlen));
        int* s_lab   = snapData() + snap_off;
        int* s_clen  = s_lab + nv;
        int* s_vcell = s_clen + nv;
        int* cands   = s_vcell + nv;
        std::memcpy(s_lab, lab, static_cast<size_t>(nv) * sizeof(int));
        std::memcpy(s_clen, cell_len, static_cast<size_t>(nv) * sizeof(int));
        std::memcpy(s_vcell, v_cell, static_cast<size_t>(nv) * sizeof(int));
        std::memcpy(cands, lab + tc, static_cast<size_t>(tlen) * sizeof(int));

        if (depth < kMaxDepth) {
            cands_off[depth] = snap_off + static_cast<size_t>(3 * nv);
            ensureOrbitDepth(depth);
            int* par = orbitData() + static_cast<size_t>(depth) * static_cast<size_t>(nv);
            for (int i = 0; i < nv; ++i) par[i] = i;
        }

        for (int ci = 0; ci < tlen; ++ci) {
            const int* s_base = snapData() + snap_off;
            const int* cur_cands = s_base + 3 * nv;
            const int v = cur_cands[ci];

            if (depth < kMaxDepth && ci > 0) {
                int* par = orbitData() + static_cast<size_t>(depth) * static_cast<size_t>(nv);
                const int rv = ufFind(par, v);
                bool already_tried = false;
                for (int cj = 0; cj < ci; ++cj) {
                    if (ufFind(par, cur_cands[cj]) == rv) {
                        already_tried = true;
                        break;
                    }
                }
                if (already_tried) continue;
            }

            if (ci > 0) {
                std::memcpy(lab, s_base, static_cast<size_t>(nv) * sizeof(int));
                std::memcpy(cell_len, s_base + nv, static_cast<size_t>(nv) * sizeof(int));
                std::memcpy(v_cell, s_base + 2 * nv, static_cast<size_t>(nv) * sizeof(int));
            }

            for (int k = tc; k < tc + tlen; ++k) {
                if (lab[k] == v) {
                    lab[k] = lab[tc];
                    lab[tc] = v;
                    break;
                }
            }
            cell_len[tc] = 1;
            cell_len[tc + 1] = tlen - 1;
            for (int k = tc + 1; k < tc + tlen; ++k) v_cell[lab[k]] = tc + 1;

            if (depth < kMaxDepth) {
                chosen_v[depth] = v;
                chosen_ci[depth] = ci;
            }
            rs.active_q[0] = tc;
            rs.in_active[tc] = 1;
            int nc2 = rs.refine(lab, cell_len, v_cell, num_cells + 1, 1);
            nc2 = rs.collapseTwinCells(lab, cell_len, v_cell, nc2);

            // Recompute prefix comparison against best_inv / first_inv (best may have updated
            // on an earlier sibling at this depth!).
            int next_cmp_best = inv_cmp_best;
            bool next_eq_first = inv_eq_first;
            if (depth < kMaxDepth) {
                const uint64_t inv = computePartitionInv(cell_len, nv, nc2);
                cur_inv[depth] = inv;
                if (has_best) {
                    // Re-check prefix against current best_inv since earlier siblings may have improved best.
                    int cmp = 0;
                    for (int d = 0; d <= depth; ++d) {
                        if (d >= best_depth) { cmp = 1; break; }
                        if (cur_inv[d] < best_inv[d]) { cmp = -1; break; }
                        if (cur_inv[d] > best_inv[d]) { cmp = 1; break; }
                    }
                    next_cmp_best = cmp;
                } else {
                    next_cmp_best = -1;
                }
                if (has_first && next_eq_first) {
                    next_eq_first = (depth < first_depth && inv == first_inv[depth]);
                }
                // Tree-node invariant pruning: discard strictly worse subtrees immediately!
                if (has_best && next_cmp_best > 0 && !next_eq_first) {
                    continue;
                }
            }

            search(lab, cell_len, v_cell, nc2, depth + 1, next_cmp_best, next_eq_first);

            if (backjump_depth < depth) {
                snap_size = snap_off;
                if (snap_on_heap) snap_h.resize(snap_off);
                return;
            }
            if (backjump_depth == depth) {
                backjump_depth = kMaxDepth;
            }
        }

        snap_size = snap_off;
        if (snap_on_heap) snap_h.resize(snap_off);
    }
};

// Shared canonical ordering implementation. If `out_ordered != nullptr`, writes the
// nodes directly in canonical order [0..nv-1] so build_canonical_label avoids rescattering.
void computeCanonicalOrder(const node_container_t& nodes,
                           bool preserve_prior_order,
                           Node** out_ordered) {
    const int nv = static_cast<int>(nodes.size());
    constexpr int kStackMax = 320;
    CanonSortEntry entry_stack[kStackMax];
    std::vector<CanonSortEntry> entry_heap;
    CanonSortEntry* entries = entry_stack;
    if (nv > kStackMax) {
        entry_heap.resize(static_cast<size_t>(nv));
        entries = entry_heap.data();
    }
    int nde = 0;
    for (int i = 0; i < nv; ++i) {
        Node* nd = nodes[static_cast<size_t>(i)];
        const NodeType& nt = nd->get_type();
        const State* st = &nd->get_state();
        #if BNGCORE_NAUTY_DIGRAPH==1
        const uint32_t d = static_cast<uint32_t>(nd->out_degree());
        #else
        const uint32_t d = static_cast<uint32_t>(nd->in_degree() + nd->out_degree());
        #endif
        nde += static_cast<int>(d);
        entries[i] = { nd, nt.type_hash(), encodeStateKey(st), &nt, st, nd->get_index(), d };
    }

    if (preserve_prior_order) {
        if (nv <= 24) {
            for (int i = 1; i < nv; ++i) {
                CanonSortEntry key = entries[i];
                int j = i - 1;
                while (j >= 0 && canonEntryLessWithIdx(key, entries[j])) {
                    entries[j + 1] = entries[j];
                    --j;
                }
                entries[j + 1] = key;
            }
        } else {
            std::stable_sort(entries, entries + nv, canonEntryLessWithIdx);
        }
    } else {
        if (nv <= 24) {
            for (int i = 1; i < nv; ++i) {
                CanonSortEntry key = entries[i];
                int j = i - 1;
                while (j >= 0 && canonEntryLessIgnoreIdx(key, entries[j])) {
                    entries[j + 1] = entries[j];
                    --j;
                }
                entries[j + 1] = key;
            }
        } else {
            std::sort(entries, entries + nv, canonEntryLessIgnoreIdx);
        }
    }

    int lab_stack[kStackMax];
    int ptn_stack[kStackMax];
    std::vector<int> lab_heap;
    std::vector<int> ptn_heap;
    int* lab = lab_stack;
    int* ptn = ptn_stack;
    if (nv > kStackMax) {
        lab_heap.resize(static_cast<size_t>(nv));
        ptn_heap.resize(static_cast<size_t>(nv));
        lab = lab_heap.data();
        ptn = ptn_heap.data();
    }

    bool refine_required = false;
    for (int v_index = 0; v_index < nv; ++v_index) {
        lab[v_index] = v_index;
        if (v_index != 0) {
            const bool strictly_less = preserve_prior_order
                ? canonEntryLessWithIdx(entries[v_index - 1], entries[v_index])
                : canonEntryLessIgnoreIdx(entries[v_index - 1], entries[v_index]);
            if (strictly_less) {
                ptn[v_index - 1] = 0;
            } else {
                refine_required = true;
                ptn[v_index - 1] = 1;
            }
        }
    }
    ptn[nv - 1] = 0;

    if (!refine_required) {
        for (int v_index = 0; v_index < nv; ++v_index) {
            Node* nd = entries[v_index].node;
            nd->set_index(v_index);
            if (out_ordered) out_ordered[v_index] = nd;
        }
        return;
    }

    for (int v_index = 0; v_index < nv; ++v_index) {
        entries[v_index].node->set_index(v_index);
    }

    constexpr int kEdgeBufStackMax = 1024;
    int sg_v_stack[kStackMax];
    int sg_d_stack[kStackMax];
    int sg_e_stack[kEdgeBufStackMax];
    std::vector<int> sg_v_heap;
    std::vector<int> sg_d_heap;
    std::vector<int> sg_e_heap;
    int* sg_v = sg_v_stack;
    int* sg_d = sg_d_stack;
    int* sg_e = sg_e_stack;
    if (nv > kStackMax) {
        sg_v_heap.resize(static_cast<size_t>(nv));
        sg_d_heap.resize(static_cast<size_t>(nv));
        sg_v = sg_v_heap.data();
        sg_d = sg_d_heap.data();
    }
    if (nde > kEdgeBufStackMax) {
        sg_e_heap.resize(static_cast<size_t>(nde));
        sg_e = sg_e_heap.data();
    }

    int e_index = 0;
    for (int v_index = 0; v_index < nv; ++v_index) {
        Node* curr_node = entries[v_index].node;
        sg_d[v_index] = static_cast<int>(entries[v_index].deg);
        sg_v[v_index] = e_index;
        #if BNGCORE_NAUTY_DIGRAPH!=1
        for (edge_const_iter_t edge_iter = curr_node->edges_in_begin();
             edge_iter != curr_node->edges_in_end(); ++edge_iter) {
            sg_e[e_index++] = (*edge_iter)->get_index();
        }
        #endif
        for (edge_const_iter_t edge_iter = curr_node->edges_out_begin();
             edge_iter != curr_node->edges_out_end(); ++edge_iter) {
            sg_e[e_index++] = (*edge_iter)->get_index();
        }
    }

    #if BNGCORE_NAUTY_DIGRAPH==0
    if (nv <= 512) {
        RefineScratch rs(nv, sg_v, sg_d, sg_e);
        int clen_s[kStackMax], vcell_s[kStackMax];
        std::vector<int> part_h;
        int* cell_len = clen_s;
        int* v_cell = vcell_s;
        if (nv > kStackMax) {
            part_h.resize(static_cast<size_t>(nv) * 2);
            cell_len = part_h.data();
            v_cell   = cell_len + nv;
        }
        int num_cells = 0;
        int q_tail = 0;
        int largest_c = -1;
        int largest_len = -1;
        for (int i = 0; i < nv; ) {
            int j = i;
            while (j + 1 < nv && ptn[j] != 0) ++j;
            const int len = j - i + 1;
            cell_len[i] = len;
            for (int k = i; k <= j; ++k) v_cell[lab[k]] = i;
            if (sg_d[lab[i]] > 0) {
                rs.active_q[q_tail++] = i;
                rs.in_active[i] = 1;
                if (len > largest_len) {
                    largest_len = len;
                    largest_c = i;
                }
            }
            ++num_cells;
            i = j + 1;
        }
        // Hopcroft's Lemma with degree-pre-split cells: since every initial cell has constant
        // total vertex degree, neighbor counts into the first largest active cell are uniquely
        // determined by counts into all other active cells. Skipping it is 100% isomorphism-invariant.
        if (largest_c >= 0 && q_tail > 0) {
            rs.in_active[largest_c] = 0;
            int out_q = 0;
            for (int k = 0; k < q_tail; ++k) {
                if (rs.active_q[k] != largest_c) rs.active_q[out_q++] = rs.active_q[k];
            }
            q_tail = out_q;
        }
        num_cells = rs.refine(lab, cell_len, v_cell, num_cells, q_tail);
        num_cells = rs.collapseTwinCells(lab, cell_len, v_cell, num_cells);
        if (num_cells < nv) {
            CanonIRSearch ir(rs, nde);
            ir.search(lab, cell_len, v_cell, num_cells, 0, -1, true);
            if (ir.has_best) {
                std::memcpy(lab, ir.best_lab, static_cast<size_t>(nv) * sizeof(int));
            }
        }
        for (int v_index = 0; v_index < nv; ++v_index) {
            Node* nd = entries[lab[v_index]].node;
            nd->set_index(v_index);
            if (out_ordered) out_ordered[v_index] = nd;
        }
        return;
    }
    #endif

    sparsegraph sg;
    SG_INIT(sg);
    sg.v = sg_v;
    sg.d = sg_d;
    sg.e = sg_e;
    sg.vlen = static_cast<size_t>(nv);
    sg.dlen = static_cast<size_t>(nv);
    sg.elen = static_cast<size_t>(nde);
    sg.nv   = nv;
    sg.nde  = nde;

    DEFAULTOPTIONS_SPARSEGRAPH(options);
    statsblk stats;
    options.getcanon     = TRUE;
    options.defaultptn   = FALSE;

    #if BNGCORE_NAUTY_DIGRAPH==1
    options.digraph       = TRUE;
    options.invarproc     = adjacencies_sg;
    options.mininvarlevel = 1;
    options.maxinvarlevel = 50;
    #else
    options.digraph = FALSE;
    #endif

    const int m = (nv + WORDSIZE - 1) / WORDSIZE;
    std::vector<int> orbits(static_cast<size_t>(nv));
    const int work_len = 10 * m;
    std::vector<setword> workspace(static_cast<size_t>(work_len));

    {
        std::lock_guard<std::mutex> nautyLock(g_nautyMutex);
        static sparsegraph g_cg_buf = { 0, 0, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0 };
        nauty_check(WORDSIZE, m, nv, NAUTYVERSIONID);
        nauty((graph*)&sg, lab, ptn, NULL, orbits.data(), &options, &stats,
              workspace.data(), work_len, m, nv, (graph*)&g_cg_buf);
    }

    for (int v_index = 0; v_index < nv; ++v_index) {
        Node* nd = entries[lab[v_index]].node;
        nd->set_index(v_index);
        if (out_ordered) out_ordered[v_index] = nd;
    }
}

} // namespace

void
PatternGraph::build_canonical_label ( bool preserve_prior_order ) const
{
    const size_t nv = nodes.size();
    if ( nv == 0 )
    {
        label.clear();
        canonical_flag = true;
        return;
    }

    if ( !preserve_prior_order )
        canonical_flag = false;

    constexpr size_t kNodeStackMax = 320;
    Node* node_stack[kNodeStackMax];
    std::vector<Node*> node_heap;
    Node** node_vec = node_stack;
    if ( nv > kNodeStackMax )
    {
        node_heap.resize( nv );
        node_vec = node_heap.data();
    }

    computeCanonicalOrder( nodes, preserve_prior_order, node_vec );

    std::string& s = label;
    constexpr size_t kEdgeStackMax = 16;
    int edge_stack[kEdgeStackMax];
    std::vector<int> edge_heap;

    // Compute exact upper bound on output length to write directly via raw char* pointer
    // (eliminating hundreds of per-token std::string length/capacity updates).
    size_t max_bytes = nv * 16;
    bool all_fast = true;
    for ( size_t i = 0; i < nv; ++i )
    {
        const Node* node = node_vec[i];
        const NodeType& nt = node->get_type();
        const State& st = node->get_state();
        if ( &nt == &BOND_NODE_TYPE && (&st == &BOUND_STATE || &st == &UNBOUND_STATE) )
        {
            max_bytes += 7;
        }
        else
        {
            max_bytes += 1 + nt.get_type_name().size();
            const StateType& stype = st.get_type();
            if ( &stype == &NULL_STATE_TYPE )
            {
                max_bytes += 4;
            }
            else if ( const LabelState* ls = st.asLabelState() )
            {
                max_bytes += 3 + stype.get_label_ref().size() + ls->raw_value().size();
            }
            else
            {
                all_fast = false;
                break;
            }
        }
        const size_t deg = node->out_degree();
        if ( deg > 0 ) max_bytes += 2 + deg * 12;
    }

    if ( all_fast )
    {
        s.resize( max_bytes );
        char* dst = s.data();
        for ( size_t i = 0; i < nv; ++i )
        {
            const Node* node = node_vec[i];
            if ( i != 0 )
            {
                dst[0] = ';';
                dst[1] = ' ';
                dst += 2;
            }
            dst = writeIntFast( dst, static_cast<int>(i) );
            const NodeType& nt = node->get_type();
            const State& st = node->get_state();
            if ( &nt == &BOND_NODE_TYPE && &st == &BOUND_STATE )
            {
                std::memcpy( dst, ":!~<!>+", 7 );
                dst += 7;
            }
            else if ( &nt == &BOND_NODE_TYPE && &st == &UNBOUND_STATE )
            {
                std::memcpy( dst, ":!~<!>-", 7 );
                dst += 7;
            }
            else
            {
                *dst++ = ':';
                const std::string& tname = nt.get_type_name();
                if ( !tname.empty() )
                {
                    std::memcpy( dst, tname.data(), tname.size() );
                    dst += tname.size();
                }
                const StateType& stype = st.get_type();
                if ( &stype == &NULL_STATE_TYPE )
                {
                    std::memcpy( dst, "~<0>", 4 );
                    dst += 4;
                }
                else
                {
                    const LabelState* ls = st.asLabelState();
                    dst[0] = '~';
                    dst[1] = '<';
                    dst += 2;
                    const std::string& sl = stype.get_label_ref();
                    if ( !sl.empty() )
                    {
                        std::memcpy( dst, sl.data(), sl.size() );
                        dst += sl.size();
                    }
                    *dst++ = '>';
                    const std::string& rv = ls->raw_value();
                    if ( !rv.empty() )
                    {
                        std::memcpy( dst, rv.data(), rv.size() );
                        dst += rv.size();
                    }
                }
            }

            const size_t deg = node->out_degree();
            if ( deg == 0 ) continue;
            dst[0] = '-';
            dst[1] = '>';
            dst += 2;
            if ( deg == 1 )
            {
                dst = writeIntFast( dst, (*node->edges_out_begin())->get_index() );
                continue;
            }
            if ( deg == 2 )
            {
                auto it = node->edges_out_begin();
                int a = (*it)->get_index();
                ++it;
                int b = (*it)->get_index();
                if ( a > b ) std::swap( a, b );
                dst = writeIntFast( dst, a );
                *dst++ = ',';
                dst = writeIntFast( dst, b );
                continue;
            }
            int* eidx = edge_stack;
            if ( deg > kEdgeStackMax )
            {
                edge_heap.resize( deg );
                eidx = edge_heap.data();
            }
            size_t ei = 0;
            for ( auto it = node->edges_out_begin(); it != node->edges_out_end(); ++it )
                eidx[ei++] = (*it)->get_index();
            if ( deg <= 12 )
            {
                for ( size_t a = 1; a < deg; ++a )
                {
                    int key = eidx[a];
                    size_t b = a;
                    while ( b > 0 && eidx[b - 1] > key )
                    {
                        eidx[b] = eidx[b - 1];
                        --b;
                    }
                    eidx[b] = key;
                }
            }
            else
            {
                std::sort( eidx, eidx + deg );
            }
            for ( size_t e = 0; e < deg; ++e )
            {
                if ( e != 0 ) *dst++ = ',';
                dst = writeIntFast( dst, eidx[e] );
            }
        }
        s.resize( static_cast<size_t>(dst - s.data()) );
        canonical_flag = true;
        return;
    }

    s.clear();
    if ( s.capacity() < nv * 22 )
        s.reserve( nv * 22 );

    for ( size_t i = 0; i < nv; ++i )
    {
        Node* node = node_vec[i];
        if ( i != 0 )
            s.append( "; ", 2 );
        appendCanonNodeLabel( s, static_cast<int>(i), node );

        const size_t deg = node->out_degree();
        if ( deg == 0 )
            continue;

        s.append( "->", 2 );
        if ( deg == 1 )
        {
            appendInt( s, (*node->edges_out_begin())->get_index() );
            continue;
        }
        if ( deg == 2 )
        {
            auto it = node->edges_out_begin();
            int a = (*it)->get_index();
            ++it;
            int b = (*it)->get_index();
            if ( a > b ) std::swap( a, b );
            appendInt( s, a );
            s.push_back( ',' );
            appendInt( s, b );
            continue;
        }

        int* eidx = edge_stack;
        if ( deg > kEdgeStackMax )
        {
            edge_heap.resize( deg );
            eidx = edge_heap.data();
        }
        size_t ei = 0;
        for ( auto it = node->edges_out_begin(); it != node->edges_out_end(); ++it )
            eidx[ei++] = (*it)->get_index();
        if ( deg <= 12 )
        {
            for ( size_t a = 1; a < deg; ++a )
            {
                int key = eidx[a];
                size_t b = a;
                while ( b > 0 && eidx[b - 1] > key )
                {
                    eidx[b] = eidx[b - 1];
                    --b;
                }
                eidx[b] = key;
            }
        }
        else
        {
            std::sort( eidx, eidx + deg );
        }

        for ( size_t e = 0; e < deg; ++e )
        {
            if ( e != 0 ) s.push_back( ',' );
            appendInt( s, eidx[e] );
        }
    }

    canonical_flag = true;
}


// find a canonical ordering of the nodes
void
PatternGraph::find_canonical_order ( bool preserve_prior_order ) const
{
    #if BNGCORE_DEBUG_NAUTY==1
    std::cout << "find_canonical_order.  preserve_prior_order=" << preserve_prior_order << std::endl;
    #endif

    if ( nodes.empty() )
    {
        label.clear();
        canonical_flag = true;
        return;
    }

    if ( !preserve_prior_order )
        canonical_flag = false;

    computeCanonicalOrder( nodes, preserve_prior_order, nullptr );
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


namespace {

struct FpSpan {
    uint64_t prefix;
    uint32_t off;
    uint32_t len;
};

inline uint64_t loadBigEndianPrefix8(const char* p, uint32_t len) {
    uint64_t v = 0;
    if (len >= 8) {
        std::memcpy(&v, p, 8);
#if defined(_MSC_VER)
        v = _byteswap_uint64(v);
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        v = __builtin_bswap64(v);
#else
        v = ((uint64_t)(unsigned char)p[0] << 56) | ((uint64_t)(unsigned char)p[1] << 48) |
            ((uint64_t)(unsigned char)p[2] << 40) | ((uint64_t)(unsigned char)p[3] << 32) |
            ((uint64_t)(unsigned char)p[4] << 24) | ((uint64_t)(unsigned char)p[5] << 16) |
            ((uint64_t)(unsigned char)p[6] << 8)  | (uint64_t)(unsigned char)p[7];
#endif
        return v;
    }
    for (uint32_t i = 0; i < len; ++i) {
        v |= static_cast<uint64_t>(static_cast<unsigned char>(p[i])) << (56 - 8 * i);
    }
    return v;
}

inline bool fpSpanLess(const char* base, const FpSpan& a, const FpSpan& b) {
    if (a.prefix != b.prefix) return a.prefix < b.prefix;
    const uint32_t minLen = a.len < b.len ? a.len : b.len;
    if (minLen > 8) {
        const int cmp = std::memcmp(base + a.off + 8, base + b.off + 8, minLen - 8);
        if (cmp != 0) return cmp < 0;
    }
    return a.len < b.len;
}

inline void sortFpSpans(const char* base, FpSpan* spans, size_t n) {
    if (n <= 1) return;
    if (n == 2) {
        if (fpSpanLess(base, spans[1], spans[0])) std::swap(spans[0], spans[1]);
        return;
    }
    if (n <= 16) {
        for (size_t i = 1; i < n; ++i) {
            const FpSpan key = spans[i];
            size_t j = i;
            while (j > 0 && fpSpanLess(base, key, spans[j - 1])) {
                spans[j] = spans[j - 1];
                --j;
            }
            spans[j] = key;
        }
    } else {
        std::sort(spans, spans + n, [base](const FpSpan& a, const FpSpan& b) {
            return fpSpanLess(base, a, b);
        });
    }
}

inline void appendCompStateForFp(std::string& arena, const State& st) {
    const StateType& stype = st.get_type();
    if (&stype == &NULL_STATE_TYPE) {
        arena.append("~<0>", 4);
        return;
    }
    const size_t before = arena.size();
    if (const LabelState* ls = st.asLabelState()) {
        arena.append("~<", 2);
        arena += stype.get_label_ref();
        arena.push_back('>');
        arena += ls->raw_value();
    } else {
        st.append_label(arena);
    }
    const size_t added = arena.size() - before;
    if (added >= 4) {
        const char* p = arena.data() + before;
        if (std::memchr(p, 'N', added) != nullptr &&
            std::string_view(p, added).find("Null") != std::string_view::npos) {
            arena.resize(before);
        }
    }
}

inline void appendMoleculeFp(const Node* mol,
                             std::string& out,
                             std::string& compArena,
                             std::vector<FpSpan>& compHeap) {
    compArena.clear();
    constexpr size_t kCompStackMax = 32;
    FpSpan compStack[kCompStackMax];
    const size_t nOut = mol->out_degree();
    FpSpan* compSpans = compStack;
    if (nOut > kCompStackMax) {
        compHeap.resize(nOut);
        compSpans = compHeap.data();
    }

    size_t nComps = 0;
    for (edge_const_iter_t compIter = mol->edges_out_begin();
         compIter != mol->edges_out_end(); ++compIter) {
        const Node* comp = *compIter;
        const uint32_t off = static_cast<uint32_t>(compArena.size());
        compArena += comp->get_type().get_type_name();
        appendCompStateForFp(compArena, comp->get_state());

        for (edge_const_iter_t bondIter = comp->edges_out_begin();
             bondIter != comp->edges_out_end(); ++bondIter) {
            const Node* bond = *bondIter;
            const State& bst = bond->get_state();
            if (&bst == &UNBOUND_STATE) continue;
            bool isBound = (&bst == &BOUND_STATE);
            if (!isBound) {
                if (bst.is_wildcard()) {
                    compArena.append("!?", 2);
                    continue;
                }
                if (bst == BOUND_STATE) {
                    isBound = true;
                } else {
                    continue;
                }
            }
            if (bond->in_degree() < 2) {
                compArena.append("!+", 2);
            } else {
                for (edge_const_iter_t partnerIter = bond->edges_in_begin();
                     partnerIter != bond->edges_in_end(); ++partnerIter) {
                    const Node* partner = *partnerIter;
                    if (partner == comp) continue;
                    edge_const_iter_t pmIter = partner->edges_in_begin();
                    if (pmIter != partner->edges_in_end()) {
                        compArena.push_back('!');
                        compArena += (*pmIter)->get_type().get_type_name();
                        compArena.push_back('.');
                        compArena += partner->get_type().get_type_name();
                    }
                }
            }
        }

        const uint32_t len = static_cast<uint32_t>(compArena.size()) - off;
        compSpans[nComps++] = { loadBigEndianPrefix8(compArena.data() + off, len), off, len };
    }

    sortFpSpans(compArena.data(), compSpans, nComps);

    out += mol->get_type().get_type_name();
    out.push_back('(');
    const char* cbase = compArena.data();
    for (size_t i = 0; i < nComps; ++i) {
        if (i > 0) out.push_back(',');
        out.append(cbase + compSpans[i].off, compSpans[i].len);
    }
    out.push_back(')');
    const std::string& molComp = mol->get_compartment();
    if (!molComp.empty()) {
        out.push_back('@');
        out += molComp;
    }
}

} // namespace

// Compute a structural fingerprint that is invariant to node ordering.
// Used for fast species deduplication: isomorphic species always produce the same fingerprint.
// The fingerprint encodes molecule types, component types+states, and bond connectivity.
std::string
PatternGraph::computeFingerprint ( ) const
{
    if ( !rawString_.empty() ) return rawString_;
    if ( nodes.empty() ) return {};

    constexpr size_t kMolStackMax = 32;
    const Node* molStack[kMolStackMax];
    std::vector<const Node*> molHeap;
    size_t nMols = 0;
    for ( const Node* n : nodes )
    {
        if ( n->in_degree() != 0 ) continue;
        if ( molHeap.empty() )
        {
            if ( nMols < kMolStackMax )
            {
                molStack[nMols++] = n;
            }
            else
            {
                molHeap.assign( molStack, molStack + kMolStackMax );
                molHeap.push_back( n );
                ++nMols;
            }
        }
        else
        {
            molHeap.push_back( n );
            ++nMols;
        }
    }
    if ( nMols == 0 ) return {};
    const Node** mols = molHeap.empty() ? molStack : molHeap.data();

    thread_local std::string compArena;
    thread_local std::string molArena;
    thread_local std::vector<FpSpan> compHeap;
    if ( compArena.capacity() > 8192 ) std::string().swap( compArena );
    if ( molArena.capacity() > 16384 ) std::string().swap( molArena );

    if ( nMols == 1 )
    {
        std::string fingerprint;
        fingerprint.reserve( nodes.size() * 10 );
        appendMoleculeFp( mols[0], fingerprint, compArena, compHeap );
        return fingerprint;
    }

    molArena.clear();
    FpSpan molSpanStack[kMolStackMax];
    std::vector<FpSpan> molSpanHeap;
    FpSpan* molSpans = molSpanStack;
    if ( nMols > kMolStackMax )
    {
        molSpanHeap.resize( nMols );
        molSpans = molSpanHeap.data();
    }

    for ( size_t i = 0; i < nMols; ++i )
    {
        const uint32_t off = static_cast<uint32_t>(molArena.size());
        appendMoleculeFp( mols[i], molArena, compArena, compHeap );
        const uint32_t len = static_cast<uint32_t>(molArena.size()) - off;
        molSpans[i] = { loadBigEndianPrefix8(molArena.data() + off, len), off, len };
    }

    sortFpSpans( molArena.data(), molSpans, nMols );

    std::string fingerprint;
    fingerprint.reserve( molArena.size() + nMols );
    const char* mbase = molArena.data();
    for ( size_t i = 0; i < nMols; ++i )
    {
        if ( i > 0 ) fingerprint.push_back( '.' );
        fingerprint.append( mbase + molSpans[i].off, molSpans[i].len );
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
        const uint64_t uh = ut.type_hash();
        for ( edge_const_iter_t it = u->edges_out_begin(); it != u->edges_out_end(); ++it )
        {
            const NodeType & vt = (*it)->get_type();
            if ( &ut == &vt ) return false;
            if ( uh == vt.type_hash() && compare_node_types_strict( ut, vt ) == 0 )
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


// quick split into connected components in O(N + E). (this graph is empty after split!)
// On return, connected graphs are loaded into split_graphs container.
void
PatternGraph::split_connected ( patterngraph_container_t & split_graphs )
{
    canonical_flag = false;
    invalidate_match_index();
    const size_t n = nodes.size();
    if ( n == 0 ) return;

    FlatNodeIdxMap nodeToIdx( n );
    for ( size_t i = 0; i < n; ++i )
        nodeToIdx.insert( nodes[i], static_cast<int32_t>(i) );

    constexpr size_t kStackMax = 128;
    uint8_t assigned_s[kStackMax];
    int32_t queue_s[kStackMax];
    std::vector<uint8_t> assigned_h;
    std::vector<int32_t> queue_h;
    uint8_t* assigned = assigned_s;
    int32_t* queue = queue_s;
    if ( n > kStackMax )
    {
        assigned_h.resize( n );
        queue_h.resize( n );
        assigned = assigned_h.data();
        queue = queue_h.data();
    }
    std::memset( assigned, 0, n );

    for ( size_t seed = 0; seed < n; ++seed )
    {
        if ( assigned[seed] ) continue;
        assigned[seed] = 1;
        size_t qh = 0, qt = 0;
        queue[qt++] = static_cast<int32_t>(seed);

        split_graphs.push_back_default_element();
        PatternGraph& comp = split_graphs.back();

        while ( qh < qt )
        {
            Node* u = nodes[static_cast<size_t>(queue[qh++])];
            comp.add_node_bulk( u );
            for ( auto it = u->edges_in_begin(); it != u->edges_in_end(); ++it )
            {
                const int32_t idx = nodeToIdx.find( *it );
                if ( idx >= 0 && !assigned[static_cast<size_t>(idx)] )
                {
                    assigned[static_cast<size_t>(idx)] = 1;
                    queue[qt++] = idx;
                }
            }
            for ( auto it = u->edges_out_begin(); it != u->edges_out_end(); ++it )
            {
                const int32_t idx = nodeToIdx.find( *it );
                if ( idx >= 0 && !assigned[static_cast<size_t>(idx)] )
                {
                    assigned[static_cast<size_t>(idx)] = 1;
                    queue[qt++] = idx;
                }
            }
        }
    }
    nodes.clear();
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

