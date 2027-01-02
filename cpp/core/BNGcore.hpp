/*
 * BNGcore.hpp
 *
 *  Created on: May 11, 2010
 *  Last Update: Dec 12, 2012
 *      Author: Justin
 */



#ifndef BNGCORE_HPP_
#define BNGCORE_HPP_

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <set>
#include <vector>
#include <map>
#include <list>

#include "List.hpp"
#include "Vector.hpp"


// set digraph option for nauty
#define  BNGCORE_NAUTY_DIGRAPH  0
// set debug option for nauty
#define  BNGCORE_DEBUG_NAUTY    0
// set debug option for Reactionrule
#define  BNGCORE_DEBUG_RULE     0
// set debug option for Overlap
#define  BNGCORE_DEBUG_OVERLAP  0


namespace BNGcore
{
    // forward declarations for cyclic dependencies
    class State;
    class LabelState;
    class LabelStateType;
    class NodeType;
    class Node;  
    class PatternGraph;
    class Map;
    class Transformation;
    
    class NodeFunction; 
    class ConstantNodeFunction;
    class BondNodeFunction;
   
    
    // useful type definitions
    typedef  std::pair <Node*, Node*>          node_pair_t;

    // Node Container
    typedef  std::vector <Node*>               node_container_t;
    typedef  node_container_t::iterator        node_iter_t;
    typedef  node_container_t::const_iterator  node_const_iter_t;

    // Node vector (stl)
    typedef  std::vector <Node*>               node_vector_t;
    typedef  node_vector_t::iterator           node_vector_iter_t;
    typedef  node_vector_t::const_iterator     node_vector_const_iter_t;

    // Mappinf: Node->Node
    typedef  std::map <Node*, Node*>           nodemap_t;
    typedef  nodemap_t::iterator               nodemap_iter_t;
    typedef  nodemap_t::const_iterator         nodemap_const_iter_t;
    
    // Map Container
    typedef  Vector < Map >                    map_container_t;
    typedef  map_container_t::iterator         map_iter_t;
    typedef  map_container_t::const_iterator   map_const_iter_t;

    // PatternGraph Container
    typedef  Vector < PatternGraph >                   patterngraph_container_t;
    typedef  patterngraph_container_t::iterator        patterngraph_iter_t;
    typedef  patterngraph_container_t::const_iterator  patterngraph_const_iter_t;

    // Transformation Container
    typedef  Vector < Transformation >                   transformation_container_t;
    typedef  transformation_container_t::iterator        transformation_iter_t;
    typedef  transformation_container_t::const_iterator  transformation_const_iter_t;
    
    // Map: string -> Map (for use with LabeledList <PatternGraph>)
    typedef  std::map  < std::string, std::list <PatternGraph*>::iterator >  label_map_t;
    typedef  label_map_t::iterator                                           label_map_iter_t;
    typedef  std::pair < std::string, std::list <PatternGraph*>::iterator >  label_map_element_t;

    // Types for Ullmann subgraph algorithm
    typedef  std::map < Node*, node_container_t* >   ullmann_M_t;
    typedef  ullmann_M_t::iterator                   row_iter_t;
    typedef  ullmann_M_t::reverse_iterator           row_rev_iter_t;       
    typedef  node_container_t::iterator              col_iter_t;
    
    // Types for the edge type maps in NodeType
    typedef  std::map < NodeType*, NodeFunction* >   typemap_t;
    typedef  typemap_t::iterator                     typemap_iter_t;
    typedef  typemap_t::const_iterator               typemap_const_iter_t;
    
    // A type for mapping link nodes to indices
    typedef std::map < const Node*, int >            link_index_t;


    ////
    ////
    ////




    ////
    ////
    ////
    

    class LabelStateType;

    // base class for StateTypes
    inline uint64_t hashTypeString(const std::string& s, uint64_t seed = 14695981039346656037ULL) {
        uint64_t h = seed;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return h;
    }

    class StateType
    {
        public:
            StateType ( const std::string & _type_name )
               : type_name(_type_name), parent_type( nullptr ), type_hash_(hashTypeString(_type_name)) { };
            StateType ( const std::string & _type_name, const StateType & _parent_type )
               : type_name(_type_name), parent_type( &_parent_type ), type_hash_(hashTypeString(_type_name)) { };
            virtual ~StateType ( ) { };

            // get new state object
            virtual State * get_state_object ( ) const;
    
            // state type equivalence operator
            bool  operator== ( const StateType & type2 ) const
            {   return (this == &type2) || (type_hash_ == type2.type_hash_ && type_name == type2.type_name);   };
            bool  operator!= ( const StateType & type2 ) const
            {   return !(*this == type2);   };

            // partial ordering operator (is this node a subtype of node2?)
            bool  operator< ( const StateType & type2 ) const;
            
            // less-than method for sorting (note that this isn't static!)
            bool  less ( const StateType & type2 ) const
            {   return ( this != &type2 ) && ( type_name < type2.type_name );   };

            // check states
            virtual bool  check_state ( int ) const                 { return false; };
            virtual bool  check_state ( const std::string & ) const { return false; };
                        
            // get state_type label
            std::string          get_label ( ) const { return type_name; };
            const std::string &  get_label_ref ( ) const { return type_name; };
            uint64_t             type_hash ( ) const { return type_hash_; };

            // RTTI-free downcast to LabelStateType
            virtual const LabelStateType* asLabelStateType() const noexcept { return nullptr; }
            virtual const LabelStateType * asExactLabelStateType ( ) const noexcept { return nullptr; }

        protected:
            const std::string  type_name;
            const StateType    * const parent_type;
            const uint64_t     type_hash_;
    };

    // a state type with a finite set of possible labels
    class NullStateType : public StateType
    {
        public:
            // constructor
            NullStateType ( ) : StateType("0") { };
            // destructor
            virtual ~NullStateType ( ) override { };
            // get new state object
            virtual State * get_state_object ( ) const override;
    };

    // a state type with a finite set of possible labels
    class LabelStateType : public StateType
    {
        public:
            // constructor
            LabelStateType ( const std::string & type_name, const std::string & _default_state );
            // constructor with parent argument
            LabelStateType ( const std::string & type_name, const StateType & parent_type,
                             const std::string & _default_state );        
            // destructor
            virtual ~LabelStateType ( ) override { };
            // get new state object
            virtual State *  get_state_object ( ) const override;
            virtual const LabelStateType * asExactLabelStateType ( ) const noexcept override { return this; }
            // add an allowed label_state to this type  
            bool  add_state ( const std::string & state );
            // check a label_state is valid
            virtual bool  check_state ( const std::string & state ) const override;
            virtual const LabelStateType* asLabelStateType() const noexcept override { return this; }
            const std::string & get_default_state ( ) const noexcept { return default_state; }
            
        protected:
            const std::string            default_state;
            std::set < std::string >     states;
    };

    class BondStateType : public LabelStateType
    {
        public:
            BondStateType ( );
            virtual ~BondStateType ( ) override { };
        
            // get new state object
            virtual State *  get_state_object ( ) const override;
            virtual const LabelStateType * asExactLabelStateType ( ) const noexcept override { return nullptr; }
            State *  get_state_object ( bool bound ) const;              
    };

    // a state type for non-negative integers
    class CounterStateType : public StateType
    {
        public:
            CounterStateType ( const std::string & type_name )
               : StateType( type_name ) { };        
            CounterStateType ( const std::string & type_name, const StateType & parent_type )
               : StateType( type_name, parent_type ) { };
            virtual ~CounterStateType ( ) override { };

            // get new state object
            virtual State *  get_state_object ( ) const override;
            // check if state value is valid
            virtual bool  check_state ( int state_value ) const override { return (state_value >= 0); };
    };

    
    ////
    ////
    ////

    
    class State
    {
        public:
            // constructors
            State ( const StateType & _state_type );
            State ( const State & x );
            virtual State * clone ( ) const { return new State(*this); };
            virtual ~State ( ) {};
            // get type
            const StateType &  get_type ( ) const { return *state_type; };
            virtual const LabelState* asLabelState() const noexcept { return nullptr; }
            virtual bool isExactLabelState() const noexcept { return false; }
            virtual bool isNullState() const noexcept { return false; }
            // modify state
            virtual bool set_state ( const std::string & ) {  return false;  };
            virtual bool set_state ( int ) {  return false;  };
            virtual bool add ( int ) {  return false;  };
            virtual bool increment ( ) {  return false;  };
            virtual bool decrement ( ) {  return false;  };
            // get labels, BNG2 string
            virtual std::string  get_label ( ) const;
            virtual std::string  get_BNG2_string ( ) const;
            virtual void         append_label ( std::string & out ) const;
            virtual void         append_BNG2_string ( std::string & out ) const;
            // test equality, compare for sorting
            virtual bool  operator== ( const State & state2 ) const;
            bool  operator!= ( const State & state2 ) const { return !(*this == state2); };
            virtual bool  less ( const State & state2 ) const;
            virtual bool  is_wildcard ( ) const { return false; };

        protected:
            const StateType  *const state_type;
    };
    
    class NullState : public State
    {
        public:
            // constructors, etc
            NullState ( const NullStateType & _state_type );
            NullState ( const NullState & x );
            virtual NullState * clone ( ) const override { return new NullState(*this); };
            virtual ~NullState ( ) override {};
            bool isNullState() const noexcept override { return true; }
    };

    class LabelState : public State
    {
        public:
            // constructors, etc
            LabelState ( const LabelStateType & state_type, const std::string & _state );
            LabelState ( const LabelState & x );
            virtual LabelState * clone ( ) const override { return new LabelState(*this); };
            virtual ~LabelState ( ) override {};
            const LabelState* asLabelState() const noexcept override { return this; }
            virtual bool isExactLabelState() const noexcept override { return true; }
            // set/modify state
            virtual bool  set_state ( const std::string & _state ) override;
            // get labels, BNG2 string
            virtual std::string  get_label ( ) const override;
            virtual std::string  get_BNG2_string ( ) const override;
            virtual void         append_label ( std::string & out ) const override;
            virtual void         append_BNG2_string ( std::string & out ) const override;
            // test equality, compare for sorting
            virtual bool  operator== ( const State & state2 ) const override;
            virtual bool  less ( const State & state2 ) const override;
            virtual bool  is_wildcard ( ) const override;
            inline const std::string & raw_value ( ) const noexcept { return state; }
            inline bool   equals_same_type ( const LabelState & other ) const
            {
                if ( is_wildcard_ || other.is_wildcard_ ) return true;
                const size_t n = state.size();
                if ( n != other.state.size() ) return false;
                if ( n == 1 ) return state[0] == other.state[0];
                if ( n == 0 ) return true;
                return std::memcmp( state.data(), other.state.data(), n ) == 0;
            }
 
        protected:
            std::string  state;
            bool         is_wildcard_ = false;
    };

    class BondState : public LabelState
    {
        public:
            // constructors
            BondState ( const BondStateType & state_type, const std::string & state );         
            BondState ( const BondState & x );
            virtual BondState * clone ( ) const override { return new BondState(*this); };
            virtual ~BondState ( ) override {};
            virtual bool isExactLabelState() const noexcept override { return false; }
            // get labels, BNG2 string
            virtual std::string  get_label ( ) const override;
            virtual std::string  get_BNG2_string ( ) const override;
            virtual void         append_label ( std::string & out ) const override;
            virtual void         append_BNG2_string ( std::string & out ) const override;
    };
    
    class CounterState : public State
    {
        public:
            // constructors,etc
            CounterState ( const CounterStateType & _state_type, int _state );
            CounterState ( const CounterState & x );                         
            virtual CounterState * clone ( ) const override { return new CounterState(*this); };
            virtual ~CounterState ( ) override {};
            // set/modify state value
            virtual bool set_state ( int new_state_value ) override;
            virtual bool add ( int x ) override;
            virtual bool increment ( ) override;
            virtual bool decrement ( ) override;
            // test equivalence or compare for sorting
            virtual bool  operator== ( const State & state2 ) const override;
            virtual bool  less ( const State & state2 ) const override;
            // get labels, BNG2 string
            virtual std::string  get_label ( ) const override;
            virtual std::string  get_BNG2_string ( ) const override;
            virtual void         append_label ( std::string & out ) const override;
            virtual void         append_BNG2_string ( std::string & out ) const override;
    
        protected:
            int  state;
    };


    ////
    ////
    ////


    class NodeType
    {    
        public:
            // constructor 
            NodeType ( const std::string & type_name, const StateType & _state_type );
            // constructor w/ parent type
            NodeType ( const std::string & type_name, const NodeType & parent_type,
                                                      const StateType & state_type  ); 
            // destructor
            // Defined out of line: the node functions it owns are only
            // complete further down this header.
            virtual ~NodeType ( );
            
            // equivalent operator (inline pointer + 64-bit hash fast path)
            inline bool  operator== ( const NodeType & type2 ) const
            {
                if ( this == &type2 ) return true;
                if ( type_hash_ != type2.type_hash_ ) return false;
                return equals_slow( type2 );
            }
            bool  equals_slow ( const NodeType & type2 ) const;
            bool  operator!= ( const NodeType & type2 ) const { return !(*this == type2); };
            uint64_t type_hash ( ) const { return type_hash_; };
            // less than comparator for sorting
            bool  less ( const NodeType & type2 ) const;
            // partial ordering operator (not same as sorting less than!)
            bool  operator< ( const NodeType & type2 ) const;
            
            // get basic info
            const std::string &  get_type_name     ( ) const { return type_name;     };
            bool                 has_parent_type   ( ) const { return parent_type != nullptr; };
            bool                 is_entity_subtype ( ) const { return is_entity_subtype_; };
            bool                 is_link_subtype   ( ) const { return is_link_subtype_; };
            bool                 is_bond_type      ( ) const { return is_bond_type_; };
            const NodeType &     get_parent_type   ( ) const { return *parent_type;  };                     
            const StateType &    get_state_type    ( ) const { return *state_type;   };  
            std::string          get_label         ( ) const;
            bool                 get_instance_flag ( ) const { return instance_flag; }; 

            // set instance flag
            void  set_instance_flag ( bool value ) { instance_flag = value; };

            // check a state
            virtual bool  check_state ( const State & state ) const
            {  return ( get_state_type() == state.get_type() );  };

            // add allowed edges
            bool add_edges_in  ( NodeType & node_type, int multiplicity );
            bool add_edges_in  ( NodeType & node_type, NodeFunction & nodefcn );
            bool add_edges_out ( NodeType & node_type, int multiplicity );         
            bool add_edges_out ( NodeType & node_type, NodeFunction & nodefcn );
                  
            // get const_iterators for the edge typemaps
            typemap_const_iter_t  edges_in_begin  ( ) const {  return edges_in.begin();   };
            typemap_const_iter_t  edges_in_end    ( ) const {  return edges_in.end();     };
            typemap_const_iter_t  edges_out_begin ( ) const {  return edges_out.begin();  };
            typemap_const_iter_t  edges_out_end   ( ) const {  return edges_out.end();    };            
        
            // write NodeType as a BNG2 string            
            virtual std::string  get_BNG2_string ( bool instance ) const;
            
        protected:
            // Avoids dereferencing _parent_type during cross-TU static initialization
            // (e.g. header-scope static BondType constructed before NodeType.cpp's
            // LINK_NODE_TYPE).
            NodeType ( const std::string & type_name, const NodeType & parent_type,
                       const StateType & _state_type,
                       bool is_entity_subtype, bool is_link_subtype, bool is_bond_type );
            bool                     is_entity_subtype_ = false;
            bool                     is_link_subtype_ = false;
            bool                     is_bond_type_ = false;
            uint64_t                 type_hash_ = 0;
        private:
            const std::string        type_name;
            const NodeType * const   parent_type;
            const StateType * const  state_type;
            bool                     instance_flag;
            typemap_t                edges_in;
            typemap_t                edges_out;
            typemap_iter_t           type_iter;
    };  

    ///
    ///

    class EntityType : public NodeType
    {
        public:
            EntityType ( const std::string & type_name,
                         const NodeType & parent_type, const StateType & state_type );
            virtual ~EntityType ( ) override { };
            
            virtual std::string  get_BNG2_string ( bool instance ) const override;
    };

    ///
    ///

    class BondType : public NodeType
    {
        public:    
            BondType ( BondNodeFunction & typing_fcn );
            virtual ~BondType ( ) override { };

            virtual std::string  get_BNG2_string ( bool instance ) const override;
    };

          
    ////
    ////
    ////    
    
    
    // Compact 24-byte inline-capacity pointer vector (same sizeof as std::vector)
    // for Node adjacency lists. Stores up to 2 pointers inline with zero heap
    // allocation (covering 100% of edges_in and ~95% of edges_out: all bonds,
    // all components, and <=2-site molecules) and spills cleanly to heap.
    class SmallNodeVector
    {
        public:
            static constexpr uint32_t kInlineCap = 2;
            using value_type = Node*;
            using iterator = Node**;
            using const_iterator = Node* const*;

            SmallNodeVector ( ) noexcept
              : size_( 0 ), cap_( kInlineCap ) {}
            ~SmallNodeVector ( )
            {
                if ( cap_ > kInlineCap ) delete[] storage_.heap;
            }
            SmallNodeVector ( const SmallNodeVector & ) = delete;
            SmallNodeVector & operator= ( const SmallNodeVector & ) = delete;

            Node **        data  ( ) noexcept       { return cap_ <= kInlineCap ? storage_.inline_buf : storage_.heap; }
            Node * const * data  ( ) const noexcept { return cap_ <= kInlineCap ? storage_.inline_buf : storage_.heap; }
            size_t         size  ( ) const noexcept { return size_; }
            bool           empty ( ) const noexcept { return size_ == 0; }
            iterator       begin ( ) noexcept       { return data(); }
            iterator       end   ( ) noexcept       { return data() + size_; }
            const_iterator begin ( ) const noexcept { return data(); }
            const_iterator end   ( ) const noexcept { return data() + size_; }
            Node *&        back  ( ) noexcept       { return data()[size_ - 1]; }
            Node * const & back  ( ) const noexcept { return data()[size_ - 1]; }
            Node *&        operator[] ( size_t i ) noexcept       { return data()[i]; }
            Node * const & operator[] ( size_t i ) const noexcept { return data()[i]; }

            void reserve ( size_t n )
            {
                if ( n <= cap_ ) return;
                grow( n );
            }
            void push_back ( Node * v )
            {
                if ( size_ == cap_ ) grow( static_cast<size_t>(cap_) * 2 );
                data()[size_++] = v;
            }
            void pop_back ( ) noexcept { --size_; }

        private:
            void grow ( size_t new_cap )
            {
                Node ** nb = new Node*[new_cap];
                if ( size_ > 0 ) std::memcpy( nb, data(), size_ * sizeof(Node*) );
                if ( cap_ > kInlineCap ) delete[] storage_.heap;
                storage_.heap = nb;
                cap_ = static_cast<uint32_t>(new_cap);
            }

            uint32_t size_;
            uint32_t cap_;
            union Storage {
                Node *  inline_buf[kInlineCap];
                Node ** heap;
            } storage_;
    };

    using edge_const_iter_t = Node * const *;

    // A class that defines graph nodes (i.e. vertices).
    //  Each node contains knows its neighbors, which are stored in an adjacency lists (implemented as sets)s.
	class Node
	{	        
		public:
            // structors
			Node ( const NodeType & _type );
			Node ( const NodeType & _type, const LabelState & _labelState )
              : type( &_type ), index( -1 ), state_storage_( StateStorage::InlineLabel )
            {
                state = ::new (inline_label_buf_) LabelState( _labelState );
            }
			Node ( const NodeType & _type, const BondState & _bondState ) noexcept
              : type( &_type ), state( const_cast<BondState*>(&_bondState) ),
                index( -1 ), state_storage_( StateStorage::SharedStatic ) {}
			Node ( const Node & orig );
			Node * clone ( ) const { return new Node(*this); };
			~Node ( );

		    // get methods
            const NodeType &  get_type  ( ) const {  return *type;   };
            const State &     get_state ( ) const {  return *state;  };
            int               get_index ( ) const {  return index;   };
            const std::string & get_compartment ( ) const { return compartment_; };
            const std::string & get_label_tag ( ) const { return labelTag_; };
            bool  has_explicit_state_wildcard ( ) const { return explicitStateWildcard_; };
            bool  requires_any_bond ( ) const { return requireAnyBond_; };
            // set methods
            bool  set_state ( const State & new_state );
            void  set_index ( int _index );
            void  set_compartment ( const std::string & comp ) { compartment_ = comp; };
            void  set_label_tag ( const std::string & tag ) { labelTag_ = tag; };
            void  set_explicit_state_wildcard ( bool v ) { explicitStateWildcard_ = v; };
            void  set_requires_any_bond ( bool v ) { requireAnyBond_ = v; };
            // query in and out degree of node
            size_t  in_degree   ( ) const { return edges_in.size();  };
            size_t  out_degree  ( ) const { return edges_out.size(); };
            // add and delete edges
            void  reserve_edges   ( size_t in_cap, size_t out_cap ) {
                if ( in_cap > SmallNodeVector::kInlineCap ) edges_in.reserve( in_cap );
                if ( out_cap > SmallNodeVector::kInlineCap ) edges_out.reserve( out_cap );
            };
            void  add_edge_in     ( Node * node ) { edges_in.push_back( node ); };
            void  add_edge_out    ( Node * node ) { edges_out.push_back( node ); };
            bool  delete_edge_in  ( Node * node );
            bool  delete_edge_out ( Node * node );
            
            // check two nodes for local equivalence (checks type and state)
            bool  operator== ( const Node & node2 ) const;
            bool  matches_without_type_check ( const Node & node2 ) const;
            bool  operator!= ( const Node & node2 ) const { return !(*this == node2); };
            // less-than comparison for canonical sorting (compares type, state, and index)
            bool  operator< ( const Node & node2 ) const;

            // compare nodes for canonical sorting (compares type, state, and index)
            static bool  less ( const Node * node1, const Node * node2 );
            // compare nodes by type and state only (for find_canonical_order(false))
            static bool  less_ignoring_index ( const Node * node1, const Node * node2 );
            // compare nodes for index sorting (compares index only)
            static bool  less_by_index ( const Node * node1, const Node * node2 );
            // validate typing of this node
            bool  validate_typing ( bool instance ) const;

            // get node label (for canonical labeling)
            std::string  get_label ( ) const;
            void         append_label ( std::string & out ) const;
            // write node as a BNG2 string
            std::string  get_BNG2_string ( link_index_t & link_index, int & next_bond ) const;
            void         append_BNG2_string ( std::string & out,
                                              std::vector<std::pair<const Node*, int>> & link_index,
                                              int & next_bond ) const;

            // get iterators to look at edges
            edge_const_iter_t  edges_in_begin  ( ) const { return edges_in.begin();  };
            edge_const_iter_t  edges_in_end    ( ) const { return edges_in.end();    };
            edge_const_iter_t  edges_out_begin ( ) const { return edges_out.begin(); };
            edge_const_iter_t  edges_out_end   ( ) const { return edges_out.end();   };
            // find edges
            edge_const_iter_t  find_in_edge    ( Node * node ) const;
            edge_const_iter_t  find_out_edge   ( Node * node ) const;
		protected:
		private:
            enum class StateStorage : uint8_t { OwnedHeap = 0, SharedStatic = 1, InlineLabel = 2 };
            void destroy_state ( ) noexcept;
            void assign_state_from ( const State & src );

		    // members
            const NodeType       * const type;
            State                * state = nullptr;
            SmallNodeVector        edges_in;
            SmallNodeVector        edges_out;
            alignas(LabelState) unsigned char inline_label_buf_[sizeof(LabelState)];
		    mutable int            index;
            std::string            compartment_;
            std::string            labelTag_;  // component tag label (e.g., "1" from %1)
            StateStorage           state_storage_ = StateStorage::SharedStatic;
            bool                   explicitStateWildcard_ = false;  // explicit '~?' in pattern
            bool                   requireAnyBond_ = false;         // molecule-level '!+' wildcard
	};



    //////////////////
    // PatternGraph //
    //////////////////

    // Fast 3-way string comparison with 1-byte first-character early exit.
    inline int compare_strings_fast ( const std::string & a, const std::string & b ) noexcept
    {
        const size_t na = a.size();
        const size_t nb = b.size();
        if ( na > 0 && nb > 0 )
        {
            const unsigned char ca = static_cast<unsigned char>(a[0]);
            const unsigned char cb = static_cast<unsigned char>(b[0]);
            if ( ca != cb ) return (ca < cb) ? -1 : 1;
            if ( na == 1 && nb == 1 ) return 0;
        }
        return a.compare( b );
    }

    // Strict 3-way NodeType comparison (pointer identity + name + parent type).
    inline int compare_node_types_strict ( const NodeType & a, const NodeType & b )
    {
        if ( &a == &b ) return 0;
        const int nameCmp = compare_strings_fast( a.get_type_name(), b.get_type_name() );
        if ( nameCmp != 0 ) return nameCmp;
        const bool aHasParent = a.has_parent_type();
        const bool bHasParent = b.has_parent_type();
        if ( aHasParent != bHasParent ) return aHasParent ? 1 : -1;
        if ( aHasParent )
        {
            const auto & aParent = a.get_parent_type();
            const auto & bParent = b.get_parent_type();
            if ( &aParent != &bParent )
            {
                const int pCmp = compare_strings_fast( aParent.get_type_name(), bParent.get_type_name() );
                if ( pCmp != 0 ) return pCmp;
            }
        }
        return 0;
    }

    // Strict 3-way State comparison (pointer identity + direct LabelState/BondState
    // fast path without double virtual State::less() dispatch).
    inline int compare_states_strict ( const State & a, const State & b )
    {
        if ( &a == &b ) return 0;
        if ( const LabelState * la = a.asLabelState() )
        {
            if ( const LabelState * lb = b.asLabelState() )
            {
                if ( &la->get_type() == &lb->get_type() )
                {
                    return compare_strings_fast( la->raw_value(), lb->raw_value() );
                }
            }
        }
        if ( a.less( b ) ) return -1;
        if ( b.less( a ) ) return 1;
        return 0;
    }

    // Lazy, thread-safe structural index for target PatternGraphs used by
    // UllmannSGIso and ReactionRule pre-filtering. Caches only immutable node
    // type hashes, graph degrees, node indices, and lazy bitset adjacency; never
    // caches mutable Node::state or compartment values. Invalidated on any
    // PatternGraph structural mutation.
    struct PatternGraphMatchIndex
    {
        struct NodeEntry
        {
            const Node *     node;
            const NodeType * type;
            uint32_t         b_idx;
            uint16_t         in_deg;
            uint16_t         out_deg;
        };
        struct TypeBucket
        {
            uint64_t         type_hash;
            const NodeType * uniform_type; // non-null if all entries in [start,end) share this exact NodeType*
            uint32_t         start;
            uint32_t         end;
            uint32_t         mol_count;
        };
        struct AdjBits
        {
            size_t                  nWords = 0;
            size_t                  half_words = 0;
            std::vector<uint64_t>   bits; // [0..half_words) = out_bits, [half_words..2*half_words) = in_bits
            const uint64_t * out_data ( ) const noexcept { return bits.data(); }
            const uint64_t * in_data  ( ) const noexcept { return bits.data() + half_words; }
        };

        std::vector<NodeEntry>           entries;
        std::vector<TypeBucket>          buckets;
        int32_t                          bond_bucket_idx = -1;
        mutable std::atomic<AdjBits*>    adj_bits{ nullptr };

        PatternGraphMatchIndex ( ) = default;
        PatternGraphMatchIndex ( const PatternGraphMatchIndex & ) = delete;
        PatternGraphMatchIndex & operator= ( const PatternGraphMatchIndex & ) = delete;
        ~PatternGraphMatchIndex ( )
        {
            delete adj_bits.load( std::memory_order_relaxed );
        }

        const TypeBucket * find_bucket ( uint64_t type_hash ) const noexcept
        {
            const size_t n = buckets.size();
            if ( n <= 12 )
            {
                for ( size_t i = 0; i < n; ++i )
                {
                    const uint64_t h = buckets[i].type_hash;
                    if ( h == type_hash ) return &buckets[i];
                    if ( h > type_hash ) return nullptr;
                }
                return nullptr;
            }
            size_t lo = 0;
            size_t hi = n;
            while ( lo < hi )
            {
                const size_t mid = lo + ( (hi - lo) >> 1 );
                const uint64_t h = buckets[mid].type_hash;
                if ( h == type_hash ) return &buckets[mid];
                if ( h < type_hash ) lo = mid + 1;
                else hi = mid;
            }
            return nullptr;
        }

        const AdjBits & ensure_adjacency ( const node_container_t & gb_nodes ) const;
    };

	class PatternGraph
	{
		public:
		    // structors
			PatternGraph ( );
			PatternGraph ( const PatternGraph & source );
			PatternGraph ( PatternGraph && source ) noexcept;
			PatternGraph & operator= ( PatternGraph && source ) noexcept;
            PatternGraph * clone ( ) const { return new PatternGraph(*this); };
			~PatternGraph ( );
            
            // copy graph and get map from original (this) to the copy
            std::pair < PatternGraph*, Map* >   copy_and_get_map ( ) const;
            
            // Build a tree graph with nodetype at root and all its descendents below
            //  Returns a reference to the root node.
            Node *  build_tree_graph ( const NodeType & nodetype );

		    // methods for manipulation of graph
            Node *  add_node       ( Node & node );  // safest way, since node is copied
            bool    delete_node    ( Node * node );
            bool    add_edge       ( Node * node1, Node * node2 );
            size_t  delete_edge    ( Node * node1, Node * node2 );
            bool    set_node_state ( Node * node, const State & state );            
            // add node by pointer (use carefully! once the pointer is passed to the graph,
            //   memory deallocation is handled by graph)
		    void    add_node ( Node * node );
            // Reserve node storage capacity before bulk node insertions.
            void    reserve_nodes ( size_t n ) { nodes.reserve( n ); };
            // Transfer ownership of all Node* pointers out of this graph without
            // deleting them (leaves this graph empty and non-canonical).
            node_container_t release_nodes ( ) noexcept;
		    
            // query canonical status, or reset canonical indexing
            bool  is_canonical ( ) const;
            void  reset_index ( ) const;  

            // write graph to a string
            std::string  get_BNG2_string ( ) const;
            // write graph to a string and return per-molecule compartments in string order
            std::string  get_BNG2_string ( std::vector<std::string>& moleculeCompartments ) const;
            // write graph to a string with per-molecule compartment suffixes embedded (for dedup)
            std::string  get_BNG2_string_with_compartments ( ) const;
            std::string  get_label ( ) const ;
            std::string  get_label ( bool preserve_prior_order ) const;
            const std::string & get_label_ref ( ) const;
            // set a raw string representation (used for species loaded from .net files)
            void  set_raw_string ( const std::string & raw ) { rawString_ = raw; };
            const std::string& get_raw_string ( ) const { return rawString_; };    
            // print detailed graph information
            void   print ( ) const;
            // compute a structural fingerprint invariant to node ordering
            std::string computeFingerprint ( ) const;
            // True when Nauty canonical labeling is a complete structural isomorphism
            // invariant (no rawString_ override and no edges between nodes sharing
            // the same strict NodeType color class, as in all BioNetGen species graphs).
            bool has_nauty_complete_label ( ) const noexcept;
            
            // add node and edge during bulk graph construction without per-call atomics;
            // caller must invoke finish_bulk_build() once when mutating an existing graph
            // (a freshly default-constructed PatternGraph already has canonical_flag=false,
            // match_index_=nullptr, and a unique structure_version_).
            void  add_node_bulk ( Node * node ) { nodes.push_back( node ); };
            void  add_edge_bulk ( Node * node1, Node * node2 ) {
                node1->add_edge_out( node2 );
                node2->add_edge_in( node1 );
            };
            void  finish_bulk_build ( ) noexcept {
                canonical_flag = false;
                invalidate_match_index();
            };

            // direct access to nodes (careful!!)
            node_iter_t        begin ( ) {  return nodes.begin();  };
            node_iter_t        end   ( ) {  return nodes.end();    };
            // safer access to nodes
            node_const_iter_t  begin ( ) const {  return nodes.begin();  };
            node_const_iter_t  end   ( ) const {  return nodes.end();    };
            size_t             size  ( ) const {  return nodes.size();   };
            bool               empty ( ) const {  return nodes.empty();  };
            const node_container_t & node_vector ( ) const { return nodes; };
            // Lazy, thread-safe structural index for fast subgraph matching.
            const PatternGraphMatchIndex & match_index ( ) const;
            // Globally unique monotonic version bumped on construction and every mutation
            // (enables ABA-free thread-local pattern matcher caching).
            uint64_t structure_version ( ) const noexcept { return structure_version_; };

		    // gather nodes for molecule and species deletions
		    void  gather_subtree   ( Node * curr_node, node_container_t & visited, node_container_t & bonds );
		    void  gather_connected ( Node * curr_node, node_container_t & visited );

            // validate a PatternGraph
            bool validate ( bool instance ) const;
            bool validate_instance_types ( ) const;           
            // check if overlap_map embeds this graph in the target graph
            bool  check_embedding ( const Map & overlap_map ) const;
            // check if graph contains instance nodes
            bool  contains_instance_nodes ( ) const;
            
            
            // quick merge graphs in container (graph container is empty after merge!)
            void quick_merge ( patterngraph_container_t & graphs );
            
            // quick split into connected components. (this graph is empty after split!)
            // On return, connected graphs are loaded into graphs container.
            void split_connected ( patterngraph_container_t & split_graphs );

            // splice g2 onto this graph according to overlap_map
            bool  splice ( PatternGraph & g2, Map & overlap_map ); 


		protected:
            // core copying mechanism
            Map * copy_from_source ( const PatternGraph & source );		    
		    // find canonical ordering of the graph nodes (this info stored internal to nodes)
		    void  find_canonical_order ( bool preserve_prior_order ) const;
            // build and cache canonical label directly into `label`
            void  build_canonical_label ( bool preserve_prior_order ) const;
            static uint64_t next_structure_version ( ) noexcept;
            void  invalidate_match_index ( ) noexcept
            {
                structure_version_ = next_structure_version();
                if ( match_index_.load( std::memory_order_relaxed ) != nullptr )
                {
                    PatternGraphMatchIndex * old = match_index_.exchange( nullptr, std::memory_order_acq_rel );
                    delete old;
                }
            }

		    // members
            node_container_t     nodes;
            mutable std::string  label;
            mutable bool         canonical_flag;
            std::string          rawString_;  // raw string for species loaded from .net files
            uint64_t             structure_version_{ next_structure_version() };
            mutable std::atomic<PatternGraphMatchIndex*> match_index_{ nullptr };

		private:
		    // members
	};




    ////
    ////
    ////
        

    // A class that maps nodes in a source graph into nodes in a target graph.
    class Map
    {
        public:
            // structors
            Map ( );
            Map ( PatternGraph * source, PatternGraph * target ); 
            Map ( const Map & source_map );
            Map ( Map && source_map ) noexcept;
            Map & operator= ( const Map & source_map ) = default;
            Map & operator= ( Map && source_map ) noexcept;
            // construct an automap for this graph
            Map ( const PatternGraph & graph );
            Map * clone ( ) const { return new Map(*this); };
            ~Map ( );

            // map a node to its target
            Node * mapf ( Node * node ) const;
            // compose maps (i.e. remap f through this map) or invert map
            Map * mapf ( const Map & f ) const;
            Map * invert ( ) const;
            // get image of a range of nodes
            void  image ( node_const_iter_t  nodes_begin,
                          node_const_iter_t  nodes_end,
                          node_container_t & image ) const;
            
            // find node in domain and get iterator pointing to nodemap
            nodemap_iter_t        find ( Node * node );
            nodemap_const_iter_t  find ( Node * node ) const;
            
            // add or erase a node mapping
            bool     insert ( Node * node1, Node * node2 );
            size_t   erase  ( Node * node );  

            // get/set source and target graphs
            PatternGraph  * get_source_graph ( ) const;
            PatternGraph  * get_target_graph ( ) const;
            void     set_source_graph ( PatternGraph * source );
            void     set_target_graph ( PatternGraph * target );

            // iterators and size
            nodemap_iter_t        begin ( ) {  return nodemap.begin();  };        
            nodemap_iter_t        end   ( ) {  return nodemap.end();    };
            nodemap_const_iter_t  begin ( ) const {  return nodemap.begin();  };    
            nodemap_const_iter_t  end   ( ) const {  return nodemap.end();    };            
            size_t                size  ( ) const {  return nodemap.size();   };  
            bool                  empty ( ) const {  return nodemap.empty();  }; 

            // quick merge
            void  quick_merge ( map_container_t & maps );

            // copy the target graph of this map, then get a copy of this map
            //  that is targeted to the copy graph.
            std::pair < Map*, PatternGraph* >  copy_map_and_target ( ) const;
            
            // print a map
            void  print ( ) const;   
        
        protected:
            // members
            nodemap_t              nodemap;
            mutable PatternGraph * source_graph;          
            mutable PatternGraph * target_graph;

        private:
            // static iterators
            static nodemap_iter_t        nodemap_iter;
            static nodemap_const_iter_t  nodemap_const_iter;            
    };


    ////
    ////
    //// 
    

    // a polymorphic family of operations on graphs
    class Transformation
    {
        public:
            Transformation  ( ) {};
            Transformation  ( const Transformation & ) {};
            virtual ~Transformation ( ) {};

			virtual Transformation * clone ( ) const { return new Transformation(*this); };
			virtual Transformation * clone_and_remap ( Map & ) const { return new Transformation(*this); };

            virtual void transform ( Map & ) {};
            virtual void remap ( Map & ) {};
            virtual void print ( );
            virtual void get_center ( node_container_t & ) {  };
            //virtual void get_elementary_rule ( );            
    };  
    ///
    ///
    class AddNode : public Transformation
    {
        public:
            AddNode  ( Node & new_node );
            AddNode  ( const AddNode & source_op );
            virtual ~AddNode ( ) override;
            
            virtual AddNode * clone ( ) const override { return new AddNode ( *this ); };
			virtual AddNode * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            //virtual void get_elementary_rule ( );                                     
        
            Node * get_pointer ( ) { return node; };
            
        private:
            Node *  node;
    };
    ///
    ///
    class DeleteNode : public Transformation
    {
        public:
            DeleteNode  ( Node * node );
            DeleteNode  ( const DeleteNode & source_op );
            virtual ~DeleteNode ( ) override {};
            
            virtual DeleteNode * clone ( ) const override { return new DeleteNode ( *this ); };
			virtual DeleteNode * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            //virtual void get_elementary_rule ( );                                    
            
        private:
            Node *  node; 
    };
    ///
    ///
    class AddEdge : public Transformation
    {
        public:
            AddEdge  ( Node * _node1, Node * _node2 );
            AddEdge  ( const AddEdge & source_op );
            virtual ~AddEdge ( ) override {};
            
            virtual AddEdge * clone ( ) const override { return new AddEdge ( *this ); };
			virtual AddEdge * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            //virtual void get_elementary_rule ( );                                   
            
        private:
            Node *  node1;
            Node *  node2; 
    };
    ///
    ///
    class AddBond : public Transformation
    {
        public:
            AddBond  ( Node * _node1, Node * _bond1, Node * _node2, Node * _bond2 );
            AddBond  ( const AddBond & source_op );
            virtual ~AddBond ( ) override {};
            
            virtual AddBond * clone ( ) const override { return new AddBond ( *this ); };
			virtual AddBond * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            
        private:
            Node *  node1;
            Node *  bond1;
            Node *  node2;
            Node *  bond2;             
    };    
    ///
    ///
    class DeleteEdge : public Transformation
    {
        public:
            DeleteEdge  ( Node * _node1, Node * _node2 );
            DeleteEdge  ( const DeleteEdge & source_op );
            virtual ~DeleteEdge ( ) override {};
            
            virtual DeleteEdge * clone ( ) const override { return new DeleteEdge ( *this ); };
			virtual DeleteEdge * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            
        private:
            Node *  node1;
            Node *  node2;     
    }; 
    ///
    ///
    class DeleteBond : public Transformation
    {
        public:
            DeleteBond  ( Node * _node1, Node * _bond, Node * _node2 );
            DeleteBond  ( const DeleteBond & source_op );
            virtual ~DeleteBond ( ) override {};
            
            virtual DeleteBond * clone ( ) const override { return new DeleteBond ( *this ); };
			virtual DeleteBond * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            
        private:
            Node *  node1;
            Node *  bond; 
            Node *  node2;    
    }; 
    ///
    ///      
    class ChangeState : public Transformation
    {
        public:
            ChangeState  ( Node * _node, const State & _state );         
            ChangeState  ( const ChangeState & source_op );
            virtual ~ChangeState ( ) override {};
            
            virtual ChangeState * clone ( ) const override { return new ChangeState ( *this ); };
			virtual ChangeState * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            
        private:
            Node *   node;
            State *  state; 
    };
    ///
    ///
    class DeleteSubtree : public Transformation
    {
        public:
            DeleteSubtree  ( Node * _node );
            DeleteSubtree  ( const DeleteSubtree & source_op );
            virtual ~DeleteSubtree ( ) override {};
            
            virtual DeleteSubtree * clone ( ) const override { return new DeleteSubtree ( *this ); };
			virtual DeleteSubtree * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            
        private:
            Node *  node; 
    };
    ///
    ///  
    class DeleteConnected : public Transformation
    {
        public:
            DeleteConnected  ( Node * _node );
            DeleteConnected  ( const DeleteConnected & source_op );
            virtual ~DeleteConnected ( ) override {};
            
            virtual DeleteConnected * clone ( ) const override { return new DeleteConnected ( *this ); };
			virtual DeleteConnected * clone_and_remap ( Map & map ) const override;
            
            virtual void transform ( Map & map ) override;
            virtual void remap ( Map & map ) override;
            virtual void print ( ) override;
            virtual void get_center ( node_container_t & center_nodes ) override;
            
        private:
            Node *  node;  
    };

    
    ////
    ////
    ////
    
    // a class for defining functions on Nodes
    class NodeFunction
    {
        public:
            NodeFunction ( ) { };
            NodeFunction ( const NodeFunction & ) { };
            virtual NodeFunction * clone ( ) const { return new NodeFunction(*this); };
            virtual ~NodeFunction ( ) { };
            
            virtual int  map ( const Node & ) const { return 0; };
            virtual int  map ( const Node &, const Node & ) const { return 0; };
    }; 

    class ConstantNodeFunction : public NodeFunction
    {
        public:
            ConstantNodeFunction ( int x ) : value( x ) { };
            ConstantNodeFunction ( const ConstantNodeFunction & x ) : value( x.value ) { };
            virtual ConstantNodeFunction * clone ( ) const override { return new ConstantNodeFunction(*this); };
            virtual ~ConstantNodeFunction ( ) override { };
            virtual int  map ( const Node & ) const override { return value; };
            virtual int  map ( const Node &, const Node & ) const override { return value; };
        private:
            const int  value;
    };

    class BondNodeFunction : public NodeFunction
    {
        public:
            BondNodeFunction ( ) { };
            BondNodeFunction ( const BondNodeFunction & ) { };
            virtual BondNodeFunction * clone ( ) const override { return new BondNodeFunction(*this); };
            virtual ~BondNodeFunction ( ) override { };
            // this method is defined in NodeType.cpp (along with BondType class)
            virtual int  map ( const Node & node ) const override;
            virtual int  map ( const Node & node1, const Node & node2 ) const override;
    };


    ////
    ////
    ////


    // Global singleton type and state constants (defined once in NodeType.cpp).
    // Sharing a single process-wide address across all translation units ensures
    // O(1) pointer-identity fast paths succeed for BondType, BondStateType,
    // NullStateType, BOUND_STATE, UNBOUND_STATE, and ancestor NodeTypes.

    // Common strings
    extern const std::string NULL_STRING;
    extern const std::string BOUND_STRING;
    extern const std::string UNBOUND_STRING;
    extern const std::string WILDCARD_STRING;

    // Ancestor state types
    extern StateType  LABEL_STATE_TYPE;
    extern StateType  COUNTER_STATE_TYPE;

    // State types for Null and Bonds
    extern NullStateType  NULL_STATE_TYPE;
    extern BondStateType  BOND_STATE_TYPE;

    // Singleton states for bound and unbound bonds
    extern BondState  UNBOUND_STATE;
    extern BondState  BOUND_STATE;

    // Ancestor node types for each category
    extern NodeType  ENTITY_NODE_TYPE;
    // Component node type: a child of ENTITY_NODE_TYPE, used to distinguish
    // component nodes from molecule nodes during subgraph matching.  Without
    // this, a component whose name collides with a molecule name (e.g. the
    // component "CDKN1A" on molecule CCNE vs. the molecule "CDKN1A") would
    // be treated as matchable, producing wrong observable groups.
    extern NodeType  COMPONENT_NODE_TYPE;
    extern NodeType  LINK_NODE_TYPE;

    // Bond typing object and bond node type
    extern BondNodeFunction  BOND_TYPING_FCN;
    extern BondType  BOND_NODE_TYPE;

    ////
    ////
    ////
}



#endif /* BNGCORE_HPP_ */
