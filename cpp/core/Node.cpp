/*
 * Node.cpp
 *
 *  Created on: May 11, 2010
 *      Author: justin
 */

#include "BNGcore.hpp"
#include <algorithm>
#include <charconv>
#include <climits>
#include <iterator>
#include <new>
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

NullState* sharedNullState() {
    static NullState instance(NULL_STATE_TYPE);
    return &instance;
}

} // namespace


//////////
// NODE //
//////////

void
Node::destroy_state ( ) noexcept
{
    if ( state_storage_ == StateStorage::OwnedHeap )
    {
        delete state;
    }
    else if ( state_storage_ == StateStorage::InlineLabel )
    {
        static_cast<LabelState*>(state)->~LabelState();
    }
    state = nullptr;
    state_storage_ = StateStorage::SharedStatic;
}

void
Node::assign_state_from ( const State & src )
{
    if ( &src.get_type() == &NULL_STATE_TYPE )
    {
        state = sharedNullState();
        state_storage_ = StateStorage::SharedStatic;
        return;
    }
    if ( &src == &BOUND_STATE )
    {
        state = const_cast<BondState*>(&BOUND_STATE);
        state_storage_ = StateStorage::SharedStatic;
        return;
    }
    if ( &src == &UNBOUND_STATE )
    {
        state = const_cast<BondState*>(&UNBOUND_STATE);
        state_storage_ = StateStorage::SharedStatic;
        return;
    }
    if ( src.isExactLabelState() )
    {
        state = ::new (inline_label_buf_) LabelState( *static_cast<const LabelState*>(&src) );
        state_storage_ = StateStorage::InlineLabel;
        return;
    }
    if ( &src.get_type() == &BOND_STATE_TYPE )
    {
        if ( const LabelState * ls = src.asLabelState(); ls != nullptr && !ls->is_wildcard() )
        {
            if ( ls->equals_same_type( BOUND_STATE ) )
            {
                state = const_cast<BondState*>(&BOUND_STATE);
                state_storage_ = StateStorage::SharedStatic;
                return;
            }
            if ( ls->equals_same_type( UNBOUND_STATE ) )
            {
                state = const_cast<BondState*>(&UNBOUND_STATE);
                state_storage_ = StateStorage::SharedStatic;
                return;
            }
        }
    }
    state = src.clone();
    state_storage_ = StateStorage::OwnedHeap;
}

// Constructor
Node::Node ( const NodeType & _type  )
  : type( &_type )
{
    const StateType & st = type->get_state_type();
    if ( &st == &NULL_STATE_TYPE )
    {
        state = sharedNullState();
        state_storage_ = StateStorage::SharedStatic;
    }
    else if ( &st == &BOND_STATE_TYPE )
    {
        state = const_cast<BondState*>(&UNBOUND_STATE);
        state_storage_ = StateStorage::SharedStatic;
    }
    else if ( const LabelStateType * lst = st.asExactLabelStateType() )
    {
        state = ::new (inline_label_buf_) LabelState( *lst, lst->get_default_state() );
        state_storage_ = StateStorage::InlineLabel;
    }
    else
    {
        state = st.get_state_object();
        state_storage_ = StateStorage::OwnedHeap;
    }
    index = -1;
}


// Copy Constructor
Node::Node ( const Node & orig )
  : type( orig.type )
{
    if ( orig.state_storage_ == StateStorage::SharedStatic )
    {
        state = orig.state;
        state_storage_ = StateStorage::SharedStatic;
    }
    else if ( orig.state_storage_ == StateStorage::InlineLabel )
    {
        state = ::new (inline_label_buf_) LabelState( *static_cast<const LabelState*>(orig.state) );
        state_storage_ = StateStorage::InlineLabel;
    }
    else
    {
        assign_state_from( *orig.state );
    }
    index = orig.index;
    compartment_ = orig.compartment_;
    labelTag_ = orig.labelTag_;
    explicitStateWildcard_ = orig.explicitStateWildcard_;
    requireAnyBond_ = orig.requireAnyBond_;
}


// Destructor
Node::~Node ( )
{
    destroy_state();
}

// set index
void
Node::set_index ( int _index )
{
    index = _index;
}


// set state
bool 
Node::set_state ( const State & new_state )
{
    // check compatible state typing!
    // Ask NodeType to do this, because some NodeTypes are more flexible than
    //  others.  For example, ChangeStateNodes may have a state of any LabelStateType.
    if ( type->check_state( new_state ) )
    {
        if ( &new_state == state )
            return true;
        if ( state_storage_ == StateStorage::InlineLabel && new_state.isExactLabelState() )
        {
            const auto & srcLabel = *static_cast<const LabelState*>(&new_state);
            auto * dstLabel = static_cast<LabelState*>(state);
            if ( &dstLabel->get_type() == &srcLabel.get_type() )
            {
                dstLabel->~LabelState();
                state = ::new (inline_label_buf_) LabelState( srcLabel );
                return true;
            }
        }
        destroy_state();
        assign_state_from( new_state );
        return true;
    }
    else  return false;
}

// remove inbound edge method
bool
Node::delete_edge_in ( Node * node )
{
    auto node_iter = std::find( edges_in.begin(), edges_in.end(), node );
    if ( node_iter == edges_in.end() )
    {   // edges from node was not found
        return false;
    }
    else
    {   // removing edge
        (*node_iter) = edges_in.back();
        edges_in.pop_back();
        return true;
    }
}

// remove outbound edge method
bool
Node::delete_edge_out ( Node * node )
{
    auto node_iter = std::find( edges_out.begin(), edges_out.end(), node );
    if ( node_iter == edges_out.end() )
    {   // edges from node was not found
        return false;
    }
    else
    {   // removing edge
        (*node_iter) = edges_out.back();
        edges_out.pop_back();
        return true;
    }
}



// find an inbound edges by node address
edge_const_iter_t
Node::find_in_edge ( Node * node ) const
{
    return std::find( edges_in.begin(), edges_in.end(), node );
}
// find an inbound edges by node address
edge_const_iter_t
Node::find_out_edge ( Node * node ) const
{
    return std::find( edges_out.begin(), edges_out.end(), node );
}


// node equal operator (compares type and state only).
bool
Node::matches_without_type_check ( const Node & node2 ) const
{
    // check state (wildcards allowed)
    if ( get_state() != node2.get_state() )  return false;
    // check compartment: if this node (the pattern) specifies a compartment,
    // node2 (the target species node) must be in the same compartment.
    // An empty compartment on the pattern acts as a wildcard.
    if ( !compartment_.empty() && compartment_ != node2.compartment_ )  return false;
    // check molecule-level '!+' bond wildcard: pattern molecule requires at
    // least one bound component on the matched target molecule.
    if ( requireAnyBond_ && !node2.requireAnyBond_ )
    {
        bool hasBoundComponent = false;
        for ( auto compIt = node2.edges_out_begin(); compIt != node2.edges_out_end(); ++compIt )
        {
            const Node * comp = *compIt;
            if ( comp == nullptr ) continue;
            for ( auto bondIt = comp->edges_out_begin(); bondIt != comp->edges_out_end(); ++bondIt )
            {
                const Node * bond = *bondIt;
                if ( bond != nullptr &&
                     bond->get_type().is_bond_type() &&
                     bond->get_state() == BOUND_STATE )
                {
                    hasBoundComponent = true;
                    break;
                }
            }
            if ( hasBoundComponent ) break;
        }
        if ( !hasBoundComponent ) return false;
    }
    // at this point the nodes are locally equivalent
    return  true;
}

bool
Node::operator== ( const Node & node2 ) const
{
    // check type
    if ( get_type() != node2.get_type() )  return false;
    return matches_without_type_check( node2 );
}


// Less-than operator for canonical sorting.
// Delegates to the static less() method, comparing type, state, then index.
bool
Node::operator< ( const Node & node2 ) const
{
    return Node::less( this, &node2 );
}


// "less than" method for sorting nodes before canonical labeling.
// This function is static because sort algorithms require this prototype.
bool
Node::less ( const Node * node1, const Node * node2 )
{
    const int typeCmp = compare_node_types_strict( node1->get_type(), node2->get_type() );
    if ( typeCmp != 0 )
        return ( typeCmp < 0 );

    const int stateCmp = compare_states_strict( node1->get_state(), node2->get_state() );
    if ( stateCmp != 0 )
        return ( stateCmp < 0 );

    return ( node1->index < node2->index );
}

bool
Node::less_ignoring_index ( const Node * node1, const Node * node2 )
{
    const int typeCmp = compare_node_types_strict( node1->get_type(), node2->get_type() );
    if ( typeCmp != 0 )
        return ( typeCmp < 0 );

    return compare_states_strict( node1->get_state(), node2->get_state() ) < 0;
}


// "less than" method for comparing nodes by index.
// This function is static because sort algorithms require this prototype.
bool
Node::less_by_index ( const Node * node1, const Node * node2 )
{
    return  (node1->index < node2->index); 
}


// get Node label (canonical)
void
Node::append_label ( std::string & out ) const
{
    appendInt( out, index );
    out.push_back(':');
    out += type->get_type_name();
    state->append_label( out );
}

std::string
Node::get_label ( ) const
{
    std::string s;
    s.reserve( 16 + type->get_type_name().size() );
    append_label( s );
    return s;
}





// check node typing
bool
Node::validate_typing ( bool instance ) const
{
    // define alias for *this
    const Node &      node = *this;
    const NodeType &  node_type = node.get_type();
    // local variables
    typemap_const_iter_t  type_iter;
    NodeType *            adj_type;
    edge_const_iter_t     node_iter;
    NodeFunction *        typing_fcn;    
    int                   type_mult;
    int                   n_type;
    
    // if this is a instance of a node (rather than a pattern)
    //   check that the state not wildcard
    if ( instance )
        if ( node.get_state().is_wildcard() )  return false;
    
    // loop over child types
    for ( type_iter = node_type.edges_out_begin();  type_iter != node_type.edges_out_end();  ++type_iter )
    {
        // get type and function typing object
        adj_type   = type_iter->first;
        typing_fcn = type_iter->second;
        // reset n_type and get type multiplicity
        n_type = 0;
        type_mult = typing_fcn->map(node);
        
        // loop over children of node and find children of this type
        for ( node_iter = node.edges_out_begin();  node_iter != node.edges_out_end();  ++node_iter )
        {           
            // check type multiplcity
            if ( (*node_iter)->get_type() < *adj_type )  ++n_type;
        }
    
        // check that the number of named nodes of this type is okay. 
        if ( instance )
        {   if ( type_mult != n_type )
                return false;
        }
        else
        {   if ( type_mult < n_type  )
                return false;
        }
       
    } // done handling children
    
    
    // loop over parent types
    for ( type_iter = node_type.edges_in_begin();  type_iter != node_type.edges_in_end();  ++type_iter )
    {        
        // get type and typing function object
        adj_type   = type_iter->first;
        typing_fcn = type_iter->second;
        // reset n_type and get type multiplicity
        n_type = 0;      
        type_mult = typing_fcn->map(node);             
       
        // loop over parents of node1 and find parents of this type
        for ( node_iter = node.edges_in_begin();  node_iter != node.edges_in_end();  ++node_iter )
        {
            // check type multiplcity
            if (  (*node_iter)->get_type() < *adj_type  )  ++n_type;
        }
        
        // check that the number of named nodes of this type is okay. 
        if ( instance )
        {   if ( type_mult != n_type )
                return false;
        }
        else
        {   if ( type_mult < n_type  )
                return false;
        }
                
    } // done handling parents
    
    // overlap is ok!
    return true;
}



namespace {

int findLinkIndex(const std::vector<std::pair<const Node*, int>>& link_index, const Node* node) {
    for (const auto& entry : link_index) {
        if (entry.first == node) return entry.second;
    }
    return -1;
}

struct ChildSortEntry {
    Node* node;
    int bonds;
    int min_bond;
};

} // namespace

void
Node::append_BNG2_string ( std::string & out,
                           std::vector<std::pair<const Node*, int>> & link_index,
                           int & next_bond ) const
{
    if ( get_type().is_link_subtype() )
    {   // handle a link node
        if ( get_state().is_wildcard() )
        {
            out += "!?";
        }
        else if ( get_state() == BOUND_STATE && edges_in.size() < 2 )
        {
            out += "!+";
        }
        else if ( get_state() == BOUND_STATE )
        {
            const int existing = findLinkIndex( link_index, this );
            if ( existing < 0 )
            {
                link_index.emplace_back( this, next_bond );
                out.push_back('!');
                appendInt( out, next_bond );
                ++next_bond;
            }
            else
            {
                out.push_back('!');
                appendInt( out, existing );
            }
        }
        return;
    }

    // add type_name
    if ( !get_type().is_bond_type() ) {
        out += get_type().get_type_name();
    }
    if ( get_type().is_entity_subtype() && !get_label_tag().empty() ) {
        out.push_back('%');
        out += get_label_tag();
    }
    // add state
    get_state().append_BNG2_string( out );

    bool has_entity_parent = false;
    for ( const Node* parent : edges_in )
    {
        if ( parent->get_type().is_entity_subtype() )
        {
            has_entity_parent = true;
            break;
        }
    }

    if ( edges_out.empty() )
    {
        if ( !has_entity_parent ) out += "()";
        return;
    }

    if ( edges_out.size() == 1 )
    {
        Node* child_node = edges_out[0];
        if ( child_node->get_type().is_entity_subtype() )
        {
            out.push_back('(');
            child_node->append_BNG2_string( out, link_index, next_bond );
            out.push_back(')');
        }
        else
        {
            if ( child_node->get_type().is_link_subtype() )
                child_node->append_BNG2_string( out, link_index, next_bond );
            if ( !has_entity_parent ) out += "()";
        }
        return;
    }

    // Precompute bond count and min assigned bond number once per entity child
    // before sorting, avoiding repeated scans inside the comparator.
    // Use a stack buffer for the common case (<= 16 children) to avoid heap allocations.
    constexpr size_t kChildStackMax = 16;
    ChildSortEntry childStack[kChildStackMax];
    std::vector<ChildSortEntry> childHeap;
    const size_t nChildren = edges_out.size();
    ChildSortEntry* childrenData = childStack;
    if ( nChildren > kChildStackMax )
    {
        childHeap.resize( nChildren );
        childrenData = childHeap.data();
    }

    size_t childIdx = 0;
    bool has_link_child = false;
    bool has_entity_child = false;
    for ( Node* child : edges_out )
    {
        int bonds = 0;
        int min_bond = INT_MAX;
        if ( child->get_type().is_entity_subtype() )
        {
            has_entity_child = true;
            for ( const Node* link : child->edges_out )
            {
                if ( link->get_type().is_link_subtype() &&
                     !link->get_state().is_wildcard() &&
                     link->get_state() == BOUND_STATE )
                {
                    ++bonds;
                    const int bi = findLinkIndex( link_index, link );
                    if ( bi >= 0 && bi < min_bond ) min_bond = bi;
                }
            }
        }
        else if ( child->get_type().is_link_subtype() )
        {
            has_link_child = true;
        }
        childrenData[childIdx++] = { child, bonds, min_bond };
    }

    std::sort( childrenData, childrenData + nChildren,
        []( const ChildSortEntry& a, const ChildSortEntry& b ) -> bool {
            const int typeCmp = compare_node_types_strict( a.node->get_type(), b.node->get_type() );
            if ( typeCmp != 0 ) return typeCmp < 0;
            const int stateCmp = compare_states_strict( a.node->get_state(), b.node->get_state() );
            if ( stateCmp != 0 ) return stateCmp < 0;
            if ( a.node->get_type().is_entity_subtype() )
            {
                if ( a.bonds != b.bonds ) return a.bonds > b.bonds;
                if ( a.min_bond != b.min_bond ) return a.min_bond < b.min_bond;
            }
            return a.node->index < b.node->index;
        } );

    // Emit link children first (directly onto `out`), and entity children inside `(...)`.
    // Note: in the original loop, entity children were collected into `t` while link
    // children were appended to `s`, then `s += "(" + t + ")"` — meaning all link
    // children precede `(...)` AND bond numbering follows `children` order!
    // Check if any link child exists; if none (the common molecule case), stream
    // entity children directly into `out` without allocating `t`.
    if ( !has_link_child )
    {
        if ( has_entity_child )
        {
            out.push_back('(');
            bool first = true;
            for ( size_t i = 0; i < nChildren; ++i )
            {
                if ( childrenData[i].node->get_type().is_entity_subtype() )
                {
                    if ( !first ) out.push_back(',');
                    childrenData[i].node->append_BNG2_string( out, link_index, next_bond );
                    first = false;
                }
            }
            out.push_back(')');
        }
        else if ( !has_entity_parent )
        {
            out += "()";
        }
        return;
    }

    std::string t;
    bool found_entity_child = false;
    for ( size_t i = 0; i < nChildren; ++i )
    {
        const auto& entry = childrenData[i];
        Node* child_node = entry.node;
        if ( child_node->get_type().is_entity_subtype() )
        {
            if ( found_entity_child ) t.push_back(',');
            child_node->append_BNG2_string( t, link_index, next_bond );
            found_entity_child = true;
        }
        else if ( child_node->get_type().is_link_subtype() )
        {
            child_node->append_BNG2_string( out, link_index, next_bond );
        }
    }
    if ( found_entity_child )
    {
        out.push_back('(');
        out += t;
        out.push_back(')');
    }
    else if ( !has_entity_parent )
    {
        out += "()";
    }
}

// write Node to BNG2 string
std::string
Node::get_BNG2_string ( link_index_t & link_index, int & next_bond ) const
{
    std::vector<std::pair<const Node*, int>> flat_links( link_index.begin(), link_index.end() );
    const size_t initial_size = flat_links.size();
    std::string out;
    out.reserve( 32 );
    append_BNG2_string( out, flat_links, next_bond );
    for ( size_t i = initial_size; i < flat_links.size(); ++i )
        link_index.emplace( flat_links[i].first, flat_links[i].second );
    return out;
}
