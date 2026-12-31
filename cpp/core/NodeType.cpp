/*
 * NodeType.cpp
 *
 *  Created on: June 10, 2010
 *      Author: justin
 */

#include "BNGcore.hpp"
using namespace BNGcore;


// define static members



//////////////
// NODETYPE //
//////////////

// Destructor
NodeType::~NodeType ( )
{
    // The edge maps own the node functions they hold: every entry is
    // created by ``add_edges_in``/``add_edges_out`` with ``new`` or with
    // ``NodeFunction::clone()``.  Releasing them here keeps a node type
    // from leaking its typing functions -- including the header-scope
    // static node types, one copy of which exists per translation unit.
    for ( typemap_iter_t it = edges_in.begin(); it != edges_in.end(); ++it )
        delete it->second;
    for ( typemap_iter_t it = edges_out.begin(); it != edges_out.end(); ++it )
        delete it->second;
}


namespace {

uint64_t computeNodeTypeHash(const std::string& type_name, const char* parent_name) {
    uint64_t h = hashTypeString(type_name);
    h ^= static_cast<unsigned char>(0xFF);
    h *= 1099511628211ULL;
    if (parent_name != nullptr) {
        h ^= 1ULL;
        h *= 1099511628211ULL;
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(parent_name); *p != 0; ++p) {
            h ^= *p;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

} // namespace

// Constructor 
NodeType::NodeType  ( const std::string & _type_name, const StateType & _state_type )
  : is_entity_subtype_( _type_name == "Entity" ),
    is_link_subtype_( _type_name == "Link" ),
    is_bond_type_( false ),
    type_hash_( computeNodeTypeHash( _type_name, nullptr ) ),
    type_name( _type_name ),
    parent_type( nullptr ),
    state_type( &_state_type ),
    instance_flag( false )
{
};


// Constructor w/ parent type
NodeType::NodeType  ( const std::string & _type_name, const NodeType & _parent_type, const StateType & _state_type )
  : is_entity_subtype_( _type_name == "Component" || _parent_type.is_entity_subtype_ ),
    is_link_subtype_( _parent_type.is_link_subtype_ ),
    is_bond_type_( _type_name == "!" && _parent_type.parent_type == nullptr && _parent_type.is_link_subtype_ ),
    type_hash_( computeNodeTypeHash( _type_name, _parent_type.type_name.c_str() ) ),
    type_name( _type_name ),
    parent_type( &_parent_type ),
    state_type( &_state_type ),
    instance_flag( false )
{
};

// Protected constructor with explicit cached ancestor flags (avoids dereferencing
// _parent_type during cross-TU static initialization).
NodeType::NodeType  ( const std::string & _type_name, const NodeType & _parent_type,
                      const StateType & _state_type,
                      bool is_entity_subtype, bool is_link_subtype, bool is_bond_type )
  : is_entity_subtype_( is_entity_subtype ),
    is_link_subtype_( is_link_subtype ),
    is_bond_type_( is_bond_type ),
    type_hash_( computeNodeTypeHash( _type_name, is_bond_type ? "Link" : nullptr ) ),
    type_name( _type_name ),
    parent_type( &_parent_type ),
    state_type( &_state_type ),
    instance_flag( false )
{
};


// get label method (concatenates local label with category index)
std::string
NodeType::get_label ( ) const
{
    // The label is exactly the type name.  Building it through a
    // std::stringstream costs a stringbuf allocation and the iostream
    // format/teardown machinery per call, for a value that is already
    // available as a std::string; this runs once per node per candidate
    // during network expansion.  Returning type_name copies the same bytes.
    return type_name;
}


// nodetype equal slow path (invoked only after pointer & 64-bit hash checks)
bool
NodeType::equals_slow ( const NodeType & type2 ) const
{
    if ( type_name != type2.type_name )  return false;
    // Also compare parent type to distinguish molecule nodes from component
    // nodes.  Without this check, a component named "X" on one molecule can
    // incorrectly match a molecule named "X" during subgraph isomorphism.
    if ( parent_type == nullptr && type2.parent_type == nullptr )  return true;
    if ( parent_type == nullptr || type2.parent_type == nullptr )  return false;
    if ( parent_type == type2.parent_type )  return true;
    return ( parent_type->type_name == type2.parent_type->type_name );
}


// less than comparator for sorting
bool
NodeType::less ( const NodeType & type2 ) const
{
    if ( this == &type2 )  return false;
    if ( type_name != type2.type_name )
        return ( type_name < type2.type_name );
    if ( parent_type == nullptr && type2.parent_type == nullptr )
        return false;
    if ( parent_type == nullptr )
        return true;
    if ( type2.parent_type == nullptr )
        return false;
    if ( parent_type == type2.parent_type )
        return false;
    return ( parent_type->type_name < type2.parent_type->type_name );
}


// partial ordering comparator (not same as sorting less than!)
//  returns true if type2 is an ancestor of this.
bool
NodeType::operator< ( const NodeType & type2 ) const
{
    if ( this == &type2 ) return true;
    if ( type2.parent_type == nullptr )
    {
        if ( type2.is_entity_subtype_ ) return is_entity_subtype_;
        if ( type2.is_link_subtype_ )   return is_link_subtype_;
    }
    if ( *this == type2 ) return true;
    
    const NodeType * parent;
    parent = this->parent_type;
    while ( parent != nullptr )
    {
        if ( parent == &type2 || *parent == type2 ) return true;
        parent = parent->parent_type;
    }
    return false; 
}


// Add required in edges
bool
NodeType::add_edges_in ( NodeType & node_type, int multiplicity )
{
    type_iter = edges_in.find ( &node_type );
    if ( type_iter == edges_in.end() )
    {
        edges_in.insert (  std::pair < NodeType*, NodeFunction* >
                           ( &node_type, new ConstantNodeFunction(multiplicity) )  );
        return true;
    }
    else  return false;
};

// Add required in edges
bool
NodeType::add_edges_in ( NodeType & node_type, NodeFunction & nodefcn )
{
    type_iter = edges_in.find ( &node_type );
    if ( type_iter == edges_in.end() )
    {
        edges_in.insert (  std::pair < NodeType*, NodeFunction* >
                                                ( &node_type, nodefcn.clone() )  );
        return true;
    }
    else  return false;
};

// Add required out edges
bool
NodeType::add_edges_out ( NodeType & node_type, int multiplicity )
{
    type_iter = edges_out.find ( &node_type );
    if ( type_iter == edges_out.end() )
    {
        edges_out.insert (  std::pair < NodeType*, NodeFunction* >
                            ( &node_type, new ConstantNodeFunction(multiplicity) )  );
        return true;
    }
    else  return false;
}

// Add required out edges
bool
NodeType::add_edges_out ( NodeType & node_type, NodeFunction & nodefcn )
{
    type_iter = edges_out.find ( &node_type );
    if ( type_iter == edges_out.end() )
    {
        edges_out.insert (  std::pair < NodeType*, NodeFunction* >
                                                 ( &node_type, nodefcn.clone() )  );
        return true;
    }
    else  return false;
}

     
// write NodeType to a string
std::string
NodeType::get_BNG2_string ( bool /*instance*/ ) const
{
    // For both instance and non-instance (pattern) modes, the BNG2 string
    // representation of a base NodeType is simply the type name label.
    // No additional distinction is needed at this level; subclasses
    // (EntityType, BondType) override for type-specific formatting.
    // get_label() already yields those exact bytes; routing them through a
    // std::stringstream only bought an allocation and the iostream teardown.
    return get_label();
}






////////////////
// ENTITYTYPE //
////////////////

EntityType::EntityType ( const std::string & type_name,
                         const NodeType & parent_type,
                         const StateType & state_type  )
    : NodeType ( type_name, parent_type, state_type )
{
    is_entity_subtype_ = true;
}


// write EntityType to a BNG2 string
std::string
EntityType::get_BNG2_string ( bool /*instance*/ ) const
{
    // For both instance and non-instance (pattern) modes, the BNG2 string
    // representation of an EntityType is the type name label. In BNG2 syntax,
    // entity types (molecules, components) are written the same way regardless
    // of whether they appear in a pattern or a fully-specified species.
    return get_label();
}






//////////////
// BONDTYPE //
//////////////

// constructor
BondType::BondType ( BondNodeFunction & typing_fcn )
    : NodeType ( "!", LINK_NODE_TYPE, BOND_STATE_TYPE, false, true, true )
{
    add_edges_in( ENTITY_NODE_TYPE, typing_fcn );
}


// write NodeType to a string            
std::string
BondType::get_BNG2_string ( bool /*instance*/ ) const
{
    // A bond node contributes no type text of its own; the bond decoration is
    // emitted by Node::get_BNG2_string.
    return std::string();
}


// bond typing function
int
BondNodeFunction::map ( const Node & node ) const
{
    // argument x = targets_needed + named_targets
    if ( node.get_state() == BOUND_STATE )
        return 2;
    else
        return 1;
}

// bond typing function
int
BondNodeFunction::map ( const Node & node1, const Node & node2 ) const
{
    // argument x = targets_needed + named_targets
    if ( node1.get_state() == UNBOUND_STATE  ||  node2.get_state() == UNBOUND_STATE )
        return 1;
    else
        return 2;
}

namespace BNGcore
{
    const std::string NULL_STRING = std::string("");
    const std::string BOUND_STRING = std::string("+");
    const std::string UNBOUND_STRING = std::string("-");
    const std::string WILDCARD_STRING = std::string("?");

    StateType  LABEL_STATE_TYPE   = StateType ( "Label" );
    StateType  COUNTER_STATE_TYPE = StateType ( "Counter" );

    NullStateType  NULL_STATE_TYPE = NullStateType ( );
    BondStateType  BOND_STATE_TYPE = BondStateType ( );

    BondState  UNBOUND_STATE = BondState ( BOND_STATE_TYPE, UNBOUND_STRING );
    BondState  BOUND_STATE   = BondState ( BOND_STATE_TYPE, BOUND_STRING );

    NodeType  ENTITY_NODE_TYPE = NodeType ( "Entity", NULL_STATE_TYPE );
    NodeType  COMPONENT_NODE_TYPE = NodeType ( "Component", ENTITY_NODE_TYPE, NULL_STATE_TYPE );
    NodeType  LINK_NODE_TYPE   = NodeType ( "Link", NULL_STATE_TYPE );

    BondNodeFunction  BOND_TYPING_FCN;
    BondType  BOND_NODE_TYPE = BondType ( BOND_TYPING_FCN );
}


