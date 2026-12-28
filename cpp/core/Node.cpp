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
    if (value >= 0) {
        if (value < 10) {
            out.push_back(static_cast<char>('0' + value));
            return;
        }
        static constexpr char kDigits[201] =
            "0001020304050607080910111213141516171819"
            "2021222324252627282930313233343536373839"
            "4041424344454647484950515253545556575859"
            "6061626364656667686970717273747576777879"
            "8081828384858687888990919293949596979899";
        if (value < 100) {
            out.append(kDigits + value * 2, 2);
            return;
        }
        if (value < 1000) {
            char buf[3];
            const int hi = value / 100;
            const int lo = value - hi * 100;
            buf[0] = static_cast<char>('0' + hi);
            buf[1] = kDigits[lo * 2];
            buf[2] = kDigits[lo * 2 + 1];
            out.append(buf, 3);
            return;
        }
    }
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

inline int findLinkIndex(const std::vector<std::pair<const Node*, int>>& link_index, const Node* node) {
    const size_t n = link_index.size();
    const auto* data = link_index.data();
    for (size_t i = 0; i < n; ++i) {
        if (data[i].first == node) return data[i].second;
    }
    return -1;
}

inline void appendStateBNG2Fast(std::string& out, const State& st) {
    if (&st.get_type() == &NULL_STATE_TYPE) return;
    if (st.isExactLabelState()) {
        out.push_back('~');
        out += static_cast<const LabelState&>(st).raw_value();
        return;
    }
    st.append_BNG2_string(out);
}

inline void appendLinkBNG2Fast(std::string& out,
                               const Node* lnk,
                               std::vector<std::pair<const Node*, int>>& link_index,
                               int& next_bond) {
    const State& st = lnk->get_state();
    if (&st == &UNBOUND_STATE) return;
    if (&st == &BOUND_STATE) {
        if (lnk->in_degree() < 2) {
            out.append("!+", 2);
            return;
        }
        const int existing = findLinkIndex(link_index, lnk);
        if (existing < 0) {
            link_index.emplace_back(lnk, next_bond);
            out.push_back('!');
            appendInt(out, next_bond);
            ++next_bond;
        } else {
            out.push_back('!');
            appendInt(out, existing);
        }
        return;
    }
    if (st.is_wildcard()) {
        out.append("!?", 2);
    } else if (st == BOUND_STATE) {
        if (lnk->in_degree() < 2) {
            out.append("!+", 2);
        } else {
            const int existing = findLinkIndex(link_index, lnk);
            if (existing < 0) {
                link_index.emplace_back(lnk, next_bond);
                out.push_back('!');
                appendInt(out, next_bond);
                ++next_bond;
            } else {
                out.push_back('!');
                appendInt(out, existing);
            }
        }
    }
}

struct ChildSortEntry {
    Node* node;
    const NodeType* type;
    const State* state;
    uint32_t name_prefix;
    int bonds;
    int min_bond;
    int index;
    bool is_entity;
};

inline uint32_t loadNamePrefix4(const std::string& s) noexcept {
    const size_t n = s.size();
    uint32_t v = 0;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    if (n >= 4) {
        return (static_cast<uint32_t>(p[0]) << 24) |
               (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8)  |
               static_cast<uint32_t>(p[3]);
    }
    for (size_t i = 0; i < n; ++i)
        v |= static_cast<uint32_t>(p[i]) << (24 - 8 * i);
    return v;
}

inline bool childSortLess(const ChildSortEntry& a, const ChildSortEntry& b) {
    if (a.type != b.type) {
        if (a.name_prefix != b.name_prefix) return a.name_prefix < b.name_prefix;
        const int typeCmp = compare_node_types_strict(*a.type, *b.type);
        if (typeCmp != 0) return typeCmp < 0;
    }
    if (a.state != b.state) {
        const int stateCmp = compare_states_strict(*a.state, *b.state);
        if (stateCmp != 0) return stateCmp < 0;
    }
    if (a.is_entity) {
        if (a.bonds != b.bonds) return a.bonds > b.bonds;
        if (a.min_bond != b.min_bond) return a.min_bond < b.min_bond;
    }
    return a.index < b.index;
}

} // namespace

void
Node::append_BNG2_string ( std::string & out,
                           std::vector<std::pair<const Node*, int>> & link_index,
                           int & next_bond ) const
{
    const NodeType& nt = *type;
    if ( nt.is_link_subtype() )
    {
        appendLinkBNG2Fast( out, this, link_index, next_bond );
        return;
    }

    // add type_name
    if ( !nt.is_bond_type() ) {
        out += nt.get_type_name();
    }
    if ( nt.is_entity_subtype() && !labelTag_.empty() ) {
        out.push_back('%');
        out += labelTag_;
    }
    // add state
    appendStateBNG2Fast( out, *state );

    bool has_entity_parent = false;
    if ( !edges_in.empty() )
    {
        for ( const Node* parent : edges_in )
        {
            if ( parent->get_type().is_entity_subtype() )
            {
                has_entity_parent = true;
                break;
            }
        }
    }

    const size_t nChildren = edges_out.size();
    if ( nChildren == 0 )
    {
        if ( !has_entity_parent ) out.append("()", 2);
        return;
    }

    if ( nChildren == 1 )
    {
        const Node* child_node = edges_out[0];
        const NodeType& ct = child_node->get_type();
        if ( ct.is_entity_subtype() )
        {
            out.push_back('(');
            const size_t chOut = child_node->edges_out.size();
            if ( chOut == 0 )
            {
                if ( !ct.is_bond_type() ) out += ct.get_type_name();
                if ( !child_node->labelTag_.empty() ) {
                    out.push_back('%');
                    out += child_node->labelTag_;
                }
                appendStateBNG2Fast( out, *child_node->state );
            }
            else if ( chOut == 1 && child_node->edges_out[0]->type->is_link_subtype() )
            {
                if ( !ct.is_bond_type() ) out += ct.get_type_name();
                if ( !child_node->labelTag_.empty() ) {
                    out.push_back('%');
                    out += child_node->labelTag_;
                }
                appendStateBNG2Fast( out, *child_node->state );
                appendLinkBNG2Fast( out, child_node->edges_out[0], link_index, next_bond );
            }
            else
            {
                child_node->append_BNG2_string( out, link_index, next_bond );
            }
            out.push_back(')');
        }
        else
        {
            if ( ct.is_link_subtype() )
                appendLinkBNG2Fast( out, child_node, link_index, next_bond );
            if ( !has_entity_parent ) out.append("()", 2);
        }
        return;
    }

    // Precompute bond count and min assigned bond number once per entity child
    // before sorting, avoiding repeated scans inside the comparator.
    constexpr size_t kChildStackMax = 16;
    ChildSortEntry childStack[kChildStackMax];
    std::vector<ChildSortEntry> childHeap;
    ChildSortEntry* childrenData = childStack;
    if ( nChildren > kChildStackMax )
    {
        childHeap.resize( nChildren );
        childrenData = childHeap.data();
    }

    size_t childIdx = 0;
    bool has_link_child = false;
    bool has_entity_child = false;
    const bool has_assigned_links = !link_index.empty();
    for ( Node* child : edges_out )
    {
        const NodeType& ct = *child->type;
        const bool is_ent = ct.is_entity_subtype();
        int bonds = 0;
        int min_bond = INT_MAX;
        if ( is_ent )
        {
            has_entity_child = true;
            for ( const Node* link : child->edges_out )
            {
                if ( !link->type->is_link_subtype() ) continue;
                const State& lst = *link->state;
                bool is_bound = (&lst == &BOUND_STATE);
                if ( !is_bound && &lst != &UNBOUND_STATE && !lst.is_wildcard() && lst == BOUND_STATE )
                    is_bound = true;
                if ( is_bound )
                {
                    ++bonds;
                    if ( has_assigned_links )
                    {
                        const int bi = findLinkIndex( link_index, link );
                        if ( bi >= 0 && bi < min_bond ) min_bond = bi;
                    }
                }
            }
        }
        else if ( ct.is_link_subtype() )
        {
            has_link_child = true;
        }
        childrenData[childIdx++] = { child, &ct, child->state, loadNamePrefix4(ct.get_type_name()), bonds, min_bond, child->index, is_ent };
    }

    if ( nChildren == 2 )
    {
        if ( childSortLess( childrenData[1], childrenData[0] ) )
            std::swap( childrenData[0], childrenData[1] );
    }
    else if ( nChildren <= 12 )
    {
        for ( size_t i = 1; i < nChildren; ++i )
        {
            ChildSortEntry key = childrenData[i];
            size_t j = i;
            while ( j > 0 && childSortLess( key, childrenData[j - 1] ) )
            {
                childrenData[j] = childrenData[j - 1];
                --j;
            }
            childrenData[j] = key;
        }
    }
    else
    {
        std::sort( childrenData, childrenData + nChildren, childSortLess );
    }

    if ( !has_link_child )
    {
        if ( has_entity_child )
        {
            out.push_back('(');
            bool first = true;
            for ( size_t i = 0; i < nChildren; ++i )
            {
                if ( !childrenData[i].is_entity ) continue;
                if ( !first ) out.push_back(',');
                first = false;
                const Node* ch = childrenData[i].node;
                const size_t chOut = ch->edges_out.size();
                if ( chOut == 0 )
                {
                    // Inline leaf component emission (parent is an entity node).
                    const NodeType& cht = *ch->type;
                    if ( !cht.is_bond_type() ) out += cht.get_type_name();
                    if ( !ch->labelTag_.empty() ) {
                        out.push_back('%');
                        out += ch->labelTag_;
                    }
                    appendStateBNG2Fast( out, *ch->state );
                }
                else if ( chOut == 1 && ch->edges_out[0]->type->is_link_subtype() )
                {
                    const NodeType& cht = *ch->type;
                    if ( !cht.is_bond_type() ) out += cht.get_type_name();
                    if ( !ch->labelTag_.empty() ) {
                        out.push_back('%');
                        out += ch->labelTag_;
                    }
                    appendStateBNG2Fast( out, *ch->state );
                    appendLinkBNG2Fast( out, ch->edges_out[0], link_index, next_bond );
                }
                else
                {
                    ch->append_BNG2_string( out, link_index, next_bond );
                }
            }
            out.push_back(')');
        }
        else if ( !has_entity_parent )
        {
            out.append("()", 2);
        }
        return;
    }

    std::string t;
    bool found_entity_child = false;
    for ( size_t i = 0; i < nChildren; ++i )
    {
        const auto& entry = childrenData[i];
        const Node* child_node = entry.node;
        if ( entry.is_entity )
        {
            if ( found_entity_child ) t.push_back(',');
            child_node->append_BNG2_string( t, link_index, next_bond );
            found_entity_child = true;
        }
        else if ( entry.type->is_link_subtype() )
        {
            appendLinkBNG2Fast( out, child_node, link_index, next_bond );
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
        out.append("()", 2);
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
