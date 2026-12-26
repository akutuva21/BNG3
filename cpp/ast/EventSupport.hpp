#pragma once

namespace bng::ast {

class Model;

// The native event runtime executes the events of a model: each event has a
// continuous scalar trigger, an optional constant delay, a priority that
// orders the events executed at the same instant, and assignments to species
// observables and static parameters.
void validateNativeEventSubset(const Model& model);

} // namespace bng::ast
