/*
 * State.cpp
 *
 *  Created on: July 3, 2010
 *      Author: justin
 */

#include "BNGcore.hpp"
#include <stdexcept>
using namespace BNGcore;


// define static members


///////////
// STATE //
///////////

// constructor
State::State ( const StateType & _state_type )
    : state_type( &_state_type )
{

}

// copy constructor
State::State ( const State & x )
    : state_type( x.state_type )
{

}

// get label for canonical sorting
void
State::append_label ( std::string & out ) const
{
    out += "~<";
    out += get_type().get_label_ref();
    out.push_back('>');
}

void
State::append_BNG2_string ( std::string & ) const
{
}

std::string
State::get_label ( ) const
{
    std::string s;
    const auto & tl = get_type().get_label_ref();
    s.reserve( 3 + tl.size() );
    s += "~<";
    s += tl;
    s.push_back('>');
    return s;
}

// get BNG2 string
std::string
State::get_BNG2_string ( ) const
{
    return std::string();
}

// test for equality
bool
State::operator== ( const State & state2 ) const
{
    if ( get_type() == state2.get_type() )  return true;
    else  return false;               
}

// compare for sorting
bool
State::less ( const State & state2 ) const
{
    if ( this == &state2 ) return false;
    return  get_type().less( state2.get_type() );
}


///////////////
// NULLSTATE //
///////////////

// Constructor
NullState::NullState ( const NullStateType & state_type )
   : State( state_type )
{
}


// Copy constructor            
NullState::NullState ( const NullState & x )
   : State ( x )
{

}


////////////////
// LABELSTATE //
////////////////

// Constructor
LabelState::LabelState ( const LabelStateType & state_type, const std::string & _state )
   : State( state_type ),
     state( _state ),
     is_wildcard_( _state.size() == 1 && _state[0] == '?' )
{
}


// Copy constructor            
LabelState::LabelState ( const LabelState & x )
   : State ( x ),
     state( x.state ),
     is_wildcard_( x.is_wildcard_ )
{
}


// set state
bool
LabelState::set_state ( const std::string & _state )
{
    if ( get_type().check_state( _state ) )
    {
        state = _state;
        is_wildcard_ = (state.size() == 1 && state[0] == '?');
        return true;
    }
    else
        return false;
} 


// compare states
bool
LabelState::operator== ( const State & state2 ) const
{
    if ( get_type() == state2.get_type() )
    {
        return equals_same_type( static_cast<const LabelState&>(state2) );
    }
    return false;
}

// less-than method for sorting
bool
LabelState::less ( const State & state2 ) const
{   
    if ( this == &state2 ) return false;
    if ( &get_type() == &state2.get_type() || get_type() == state2.get_type() )
    {
        const std::string & other = static_cast<const LabelState&>(state2).state;
        return compare_strings_fast( state, other ) < 0;
    }
    else
        return  get_type().less( state2.get_type() );
}


// get label (canonical)
void
LabelState::append_label ( std::string & out ) const
{
    out += "~<";
    out += get_type().get_label_ref();
    out.push_back('>');
    out += state;
}

void
LabelState::append_BNG2_string ( std::string & out ) const
{
    out.push_back('~');
    out += state;
}

std::string
LabelState::get_label ( ) const
{
    std::string s;
    const auto & tl = get_type().get_label_ref();
    s.reserve( 3 + tl.size() + state.size() );
    s += "~<";
    s += tl;
    s.push_back('>');
    s += state;
    return s;
}

             
// get BNG2 string
std::string
LabelState::get_BNG2_string ( ) const
{
    std::string s;
    s.reserve( 1 + state.size() );
    s.push_back('~');
    s += state;
    return s;
}

// check if a wildcard
bool
LabelState::is_wildcard ( ) const
{
    return is_wildcard_;
} 





///////////////
// BONDSTATE //
///////////////

// constructor
BondState::BondState ( const BondStateType & state_type, const std::string & state )
   : LabelState( state_type, state )
{
    // Validate that the bond state is a recognized value for the BondStateType.
    // Valid bond states are "-" (unbound) and "+" (bound), as defined by BondStateType.
    if ( !state.empty() && !state_type.check_state( state ) )
    {
        throw std::runtime_error( "BondState: invalid bond state '" + state + "'" );
    }
}


// copy constructor            
BondState::BondState ( const BondState & x )
   : LabelState( x )
{
}
            

// get label
void
BondState::append_label ( std::string & out ) const
{
    out += "~<";
    out += get_type().get_label_ref();
    out.push_back('>');
    out += state;
}

void
BondState::append_BNG2_string ( std::string & out ) const
{
    out.push_back('!');
    out += state;
}

std::string
BondState::get_label ( ) const
{
    std::string s;
    const auto & tl = get_type().get_label_ref();
    s.reserve( 3 + tl.size() + state.size() );
    s += "~<";
    s += tl;
    s.push_back('>');
    s += state;
    return s;
}

             
// get BNG2 string
std::string
BondState::get_BNG2_string ( ) const
{
    std::string s;
    s.reserve( 1 + state.size() );
    s.push_back('!');
    s += state;
    return s;
}  





//////////////////
// COUNTERSTATE //
//////////////////

// constructor
CounterState::CounterState ( const CounterStateType & _state_type, int _state )
   : State( _state_type )
{
    state = _state;
}

// copy constructor       
CounterState::CounterState ( const CounterState & x )
   : State( x )
{
    state = x.state;
}
                         

// set state
bool
CounterState::set_state ( int _state )
{   
    if ( get_type().check_state( _state ) )
    {   
        state = _state;
        return true;
    }
    else
        return false;
}     

// add integer to state value
bool
CounterState::add ( int x )
{
    if ( get_type().check_state( state + x ) )
    {
        state += x;
        return true;
    }
    else
        return false;
}

// increment state value
bool
CounterState::increment ( )
{
    if ( get_type().check_state( state + 1 ) )
    {
        ++state;
        return true;
    }
    else
        return false;
}

// decrement state value
bool
CounterState::decrement ( )
{
    if ( get_type().check_state( state - 1 ) )
    {
        --state;
        return true;
    }
    else
        return false;
}


// compare states
bool
CounterState::operator== ( const State & state2 ) const
{   
    if ( get_type() == state2.get_type() )
        return ( state == ((const CounterState&)state2).state );
    else
        return false;               
}


// less-than method for sorting
bool
CounterState::less ( const State & state2 ) const
{   
    if ( get_type() == state2.get_type() )
        return ( state < ((const CounterState&)state2).state );
    else
        return  get_type().less( state2.get_type() );
}


// get label
void
CounterState::append_label ( std::string & out ) const
{
    out += "~<";
    out += get_type().get_label_ref();
    out.push_back('>');
    out += std::to_string( state );
}

void
CounterState::append_BNG2_string ( std::string & out ) const
{
    out.push_back('~');
    out += std::to_string( state );
}

std::string
CounterState::get_label ( ) const
{
    std::string s;
    append_label( s );
    return s;
} 


// get BNG2 string
std::string
CounterState::get_BNG2_string ( ) const
{
    std::string s;
    append_BNG2_string( s );
    return s;
}




