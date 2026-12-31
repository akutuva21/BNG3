#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomizer/ir.hpp"
#include "atomizer/math_expr.hpp"

namespace bng::atomizer {

struct WriterHooks;

struct NativeStateTarget {
    std::string observable;
    double amount_factor = 1.0;
    std::string compartment;
    std::optional<std::string> volume_observable;

    bool operator==(const NativeStateTarget& other) const = default;
};

struct NativeEventEntry {
    std::string identifier;
    std::string trigger;
    bool initial_value = true;
    bool persistent = true;
    bool use_values_from_trigger_time = true;
    std::optional<std::string> delay;
    std::optional<std::string> priority;
    std::vector<std::pair<std::string, std::string>> assignments;

    bool operator==(const NativeEventEntry& other) const = default;
};

struct NativeEventLowering {
    std::optional<std::string> block;
    std::optional<std::string> reason;

    bool operator==(const NativeEventLowering& other) const = default;
};

struct EventSet {
    std::string kind;
    std::string target;
    double value = 0.0;
    std::string variable;

    bool operator==(const EventSet& other) const = default;
};

struct EventTranslationResult {
    std::optional<std::string> actions_block;
    int converted = 0;
    std::vector<std::pair<SBMLEvent, std::string>> untranslated;
    int horizon_limited = 0;
    std::vector<double> scheduled_times;
};

using EventActionsResult = EventTranslationResult;

struct EventTranslationContext {
    EventTranslationContext();
    ~EventTranslationContext();
    EventTranslationContext(const EventTranslationContext&);
    EventTranslationContext(EventTranslationContext&&) noexcept;
    EventTranslationContext& operator=(const EventTranslationContext&);
    EventTranslationContext& operator=(EventTranslationContext&&) noexcept;

    std::function<std::optional<std::string>(const std::string&)> resolve_species_pattern;
    std::function<std::optional<double>(const std::string&)> resolve_param;
    std::function<bool(const std::string&)> is_param;

    std::string method = "ode";
    bool scheduled_events_present = false;
    std::vector<double> scheduled_execution_times;
    std::optional<std::string> seed;
    double base_t_end = 10.0;
    int base_steps = 100;
    bool horizon_specified = true;

    std::function<bool(const std::string&)> is_compile_time_constant;
    bool unapplied_algebraic_rule = false;

    std::function<std::optional<double>(const std::string&)> resolve_constant;
    std::function<std::string(const std::string&)> expand_functions;
    std::function<bool(const std::string&)> is_compartment;
    std::function<std::optional<double>(const std::string&)> resolve_static_compartment_volume;
    std::function<std::optional<double>(const std::string&)> resolve_initial_value;
    std::function<std::optional<std::string>(const std::string&, const SBMLEvent&)>
        resolve_rate_rule_expression_for_event;
    std::function<std::optional<std::pair<double, double>>(const std::string&)>
        resolve_affine_rate;
    std::function<std::optional<std::pair<double, double>>(const std::string&, const SBMLEvent&)>
        resolve_affine_rate_for_event;
    std::function<std::optional<std::pair<double, double>>(const std::string&, const SBMLEvent&)>
        resolve_affine_priority_rate;
    std::function<std::optional<std::pair<double, double>>(const std::string&)>
        resolve_exponential_rate;
    std::function<std::optional<std::pair<double, double>>(const std::string&, const SBMLEvent&)>
        resolve_exponential_rate_for_event;
    std::function<std::optional<std::pair<double, double>>(const std::string&, const SBMLEvent&)>
        resolve_square_linear_rate_for_event;
    std::function<std::optional<std::pair<double, double>>(const std::string&, const SBMLEvent&)>
        resolve_species_volume_change_for_event;
    std::function<std::vector<std::string>(const std::string&, const SBMLEvent&)>
        resolve_event_volume_assignment_targets;
    std::function<std::optional<std::string>(const std::string&)>
        resolve_compartment_state_pattern;
    std::function<std::optional<double>(const std::string&, const SBMLEvent&, double)>
        resolve_species_concentration_volume;
    std::function<std::optional<std::array<double, 4>>(const std::string&, const SBMLEvent&)>
        resolve_quadratic_rate_for_event;
    std::function<std::optional<std::unordered_map<std::string, double>>(
        const std::string&, double, const SBMLEvent&)>
        resolve_quadratic_state_values_for_event;
    std::function<std::optional<std::array<double, 4>>(
        const std::string&, const SBMLEvent&, const std::unordered_map<std::string, double>&)>
        resolve_quadratic_rate_from_state;
    std::function<std::optional<std::unordered_map<std::string, double>>(
        const std::string&, double, const SBMLEvent&, const std::unordered_map<std::string, double>&)>
        resolve_quadratic_state_values_from_state;
    std::function<std::optional<double>(const std::string&, const SBMLEvent&)>
        resolve_reaction_rate_for_event;
    std::function<std::optional<double>(
        const std::string&, const SBMLEvent&, const std::unordered_map<std::string, double>*)>
        resolve_priority_reaction_rate_for_event;
    std::function<std::optional<double>(
        const std::string&, double, const SBMLEvent&, const std::unordered_map<std::string, double>&)>
        resolve_priority_assignment_value;
    std::function<std::optional<double>(
        const std::string&, double, const SBMLEvent&, const std::unordered_map<std::string, double>&)>
        resolve_assignment_rule_value_for_event;
    std::function<std::optional<double>(const std::string&)>
        resolve_priority_initial_parameter_value;
    std::function<std::optional<std::pair<double, double>>(const std::string&)>
        resolve_rate_reset;
    std::function<std::optional<std::string>(const std::string&)>
        resolve_rate_rule_state_pattern;

    bool static_event_state = false;

    std::function<std::optional<std::pair<std::array<std::string, 3>, std::array<double, 3>>>()>
        resolve_first_order_cycle_event_system;
    std::function<std::optional<std::tuple<std::string, std::string, double>>()>
        resolve_first_order_transfer_event_system;
    std::function<std::optional<std::tuple<std::string, std::string, std::string, double, double>>()>
        resolve_first_order_chain_event_system;

    std::function<std::optional<NativeStateTarget>(const std::string&)> resolve_native_state;
    std::function<std::optional<std::string>(const std::string&)> resolve_native_parameter;
    std::function<std::optional<std::string>(const std::string&)>
        resolve_native_assignment_function;
    std::function<std::optional<std::string>(const std::string&)>
        resolve_explicit_rate_rule_expression;

    bool has_reactions = false;
    bool has_reaction_reading_rate_rule = false;

    std::function<std::vector<std::tuple<std::string, std::string, double>>(
        const std::string&, const SBMLEvent&, double, double, const std::set<std::string>&)>
        resolve_compartment_volume_rescales;

    std::map<std::tuple<std::string, std::string, std::string>,
             std::pair<std::string, std::vector<std::string>>>
        delayed_volume_snapshots;
    std::map<std::pair<std::string, std::string>,
             std::pair<std::string, std::vector<std::string>>>
        or_trigger_vars;

    std::function<std::optional<std::string>(const std::string&)>
        resolve_assignment_rule_expression;
    std::function<bool(const std::string&)> is_algebraic_state;
};

// ---------------------------------------------------------------------------
// Disjunctive boolean trigger AST & interval types
// ---------------------------------------------------------------------------

struct DisjunctiveTriggerNode;
using DisjunctiveTriggerNodePtr = std::shared_ptr<const DisjunctiveTriggerNode>;

enum class DisjunctiveOpKind { Leaf, Not, And, Or, Xor };

struct DisjunctiveTriggerNode {
    DisjunctiveOpKind op = DisjunctiveOpKind::Leaf;
    std::size_t leaf_index = 0;
    std::vector<DisjunctiveTriggerNodePtr> children;
};

struct DisjunctiveTriggerLeaf {
    std::string op;
    std::string lhs;
    std::string rhs;

    bool operator==(const DisjunctiveTriggerLeaf& other) const = default;
};

struct DisjunctiveTriggerAst {
    std::vector<DisjunctiveTriggerLeaf> leaves;
    DisjunctiveTriggerNodePtr root;
};

struct TimeTailInterval {
    double lo = 0.0;
    double hi = 0.0;

    bool operator==(const TimeTailInterval& other) const = default;
};

struct PeriodicTrigTrigger {
    std::string trig_fn; // "sin" or "cos"
    double omega = 0.0;
    double phase = 0.0;
    std::string op; // "gt", "geq", "lt", "leq"
    double threshold = 0.0;

    bool operator==(const PeriodicTrigTrigger& other) const = default;
};

// ---------------------------------------------------------------------------
// Analytic first-order cycle / transfer / chain helpers
// ---------------------------------------------------------------------------

struct FirstOrderCycleTrajectory {
    double total = 0.0;
    std::array<double, 3> rates{};
    std::array<double, 3> equilibrium{};
    double mu = 0.0;
    double discriminant = 0.0;
    double u = 0.0;
    double w = 0.0;
    double v = 0.0;
    double z = 0.0;
    double a11 = 0.0;
    double a12 = 0.0;
    double a21 = 0.0;
    double a22 = 0.0;

    double discriminant_tolerance() const noexcept;
    std::optional<std::array<double, 3>> state_at(double elapsed) const;
    std::optional<double> first_derivative(double elapsed) const;
    std::optional<std::vector<double>> extrema_times(double horizon) const;
};

std::optional<FirstOrderCycleTrajectory> _first_order_cycle_trajectory(
    const std::array<double, 3>& state,
    const std::array<double, 3>& rates);
std::optional<FirstOrderCycleTrajectory> _first_order_cycle_trajectory(
    const std::vector<double>& state,
    const std::vector<double>& rates);

std::optional<std::pair<double, double>> _first_order_transfer_state_at(
    double source, double sink, double rate, double elapsed);

std::optional<std::pair<double, double>> _first_order_chain_state_at(
    double source,
    double intermediate,
    double first_rate,
    double second_rate,
    double elapsed);

std::optional<std::pair<double, bool>> _first_order_cycle_next_trigger_crossing(
    const std::array<double, 3>& state,
    const std::array<double, 3>& rates,
    double threshold,
    std::string_view op,
    double horizon);
std::optional<std::pair<double, bool>> _first_order_cycle_next_trigger_crossing(
    const std::vector<double>& state,
    const std::vector<double>& rates,
    double threshold,
    std::string_view op,
    double horizon);

// ---------------------------------------------------------------------------
// Tokenization, numeric folding & comparison aliases (events_actions.cpp)
// ---------------------------------------------------------------------------

std::optional<std::vector<std::string>> _tokenize(std::string_view expression);
std::set<std::string> _expression_id_runs(std::string_view expression);
bool _preserves_hyphenated_ids(std::string_view source, std::string_view rewritten);

class NumericParser {
public:
    NumericParser(std::vector<std::string> tokens,
                  std::function<std::optional<double>(const std::string&)> resolve);

    std::optional<std::string_view> peek() const noexcept;
    std::optional<std::string> take();
    std::optional<double> parse();

private:
    std::vector<std::string> tokens_;
    std::function<std::optional<double>(const std::string&)> resolve_;
    std::size_t position_ = 0;

    std::optional<double> parse_expression();
    std::optional<double> parse_term();
    std::optional<double> parse_factor();
    std::optional<double> parse_unary();
    std::optional<double> parse_primary();
};

std::optional<double> fold_numeric(
    std::string_view expression,
    const std::function<std::optional<double>(const std::string&)>& resolve);

std::optional<std::string_view> _comparison_alias(std::string_view name) noexcept;
std::optional<std::string_view> _equality_alias(std::string_view name) noexcept;
std::optional<std::string_view> _reversed_comparison_operator(std::string_view op) noexcept;
std::optional<std::string_view> _comparison_complement(std::string_view op) noexcept;
std::optional<std::string_view> _native_comparison_operator(std::string_view op) noexcept;
bool is_reserved_trigger_symbol(std::string_view name);

// ---------------------------------------------------------------------------
// String / call / trigger parsers (events_actions.cpp)
// ---------------------------------------------------------------------------

std::string _strip_outer_parens(std::string_view value);
std::string _drop_unmatched_trailing_paren(std::string_view value);
std::string _balanced_inner(std::string_view value);

bool _is_strict_time_trigger(std::string_view trigger);
std::optional<std::string> parse_time_threshold(std::string_view trigger);

std::optional<std::vector<std::string>> _split_call_arguments(std::string_view expression);
std::optional<std::vector<std::string>> _split_arguments(std::string_view expression);

std::optional<std::pair<std::vector<std::string>, std::vector<std::string>>>
_parse_time_window(std::string_view trigger);

std::optional<std::tuple<std::vector<std::string>, std::vector<std::string>, bool>>
_parse_gated_time_window(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& fold_static);

std::optional<std::pair<std::string, std::string>>
_parse_scaled_time_threshold(std::string_view trigger);

std::optional<std::pair<std::string, std::string>>
_match_equality_call(std::string_view expression);

std::optional<std::pair<std::string, std::string>>
_match_comparison_call(std::string_view expression);

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_affine_state_threshold(std::string_view trigger);

std::optional<std::string> _unspellable_state_id(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& fold_threshold);

// ---------------------------------------------------------------------------
// Analytic / static event system expanders (events_actions.cpp)
// ---------------------------------------------------------------------------

std::vector<SBMLEvent> expand_sinusoidal_assignment_rule_events(
    const std::vector<SBMLEvent>& events,
    const std::vector<SBMLRule>& rules,
    double t_end,
    const std::function<std::optional<double>(const std::string&)>& resolve_constant,
    const std::function<std::string(const std::string&)>& expand_functions =
        [](const std::string& expr) { return expr; });

std::vector<SBMLEvent> expand_cosh_assignment_rule_events(
    const std::vector<SBMLEvent>& events,
    const std::vector<SBMLRule>& rules,
    const std::function<std::optional<double>(const std::string&)>& resolve_constant,
    const std::function<std::string(const std::string&)>& expand_functions =
        [](const std::string& expr) { return expr; });

std::optional<std::vector<SBMLEvent>> expand_static_parameter_event_system(
    const std::vector<SBMLEvent>& events,
    double t_end,
    const std::vector<std::string>& parameter_ids,
    const std::function<std::optional<double>(const std::string&)>& resolve_initial,
    const std::unordered_map<std::string, double>& affine_rate_parameters = {},
    const std::function<std::string(const std::string&)>& expand_functions =
        [](const std::string& expr) { return expr; });

// ---------------------------------------------------------------------------
// State threshold / interval / quadratic / action rendering (events_actions.cpp)
// ---------------------------------------------------------------------------

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_state_difference_threshold(std::string_view trigger);

std::optional<std::pair<std::string, std::string>>
_state_difference_components(std::string_view expression);

std::optional<std::tuple<std::string, std::vector<std::string>, std::vector<std::string>, bool>>
_parse_gated_affine_state_threshold(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& fold_static);

std::optional<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>>
_parse_affine_state_interval(std::string_view trigger);

std::optional<std::tuple<std::string, std::string, std::vector<std::pair<std::string, std::string>>>>
_parse_delayed_affine_state_interval(std::string_view trigger);

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_rate_of_state_threshold(std::string_view trigger);

std::optional<std::tuple<std::string, std::string, std::string, std::string>>
_parse_scaled_state_threshold(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& resolve_scale = nullptr);

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_periodic_reset_trigger(std::string_view trigger);

std::pair<std::string, std::string> _event_assignment(const SBMLEventAssignment& assignment);
std::string _format_number(double value);

std::optional<double> _quadratic_state_at_time(
    double initial, double quadratic, double linear, double constant, double time);
std::optional<double> _quadratic_crossing_time(
    double initial, double target, double quadratic, double linear, double constant);

std::string _render_set(std::string_view kind, std::string_view target, double value);

std::optional<std::tuple<std::string, std::string, double>> _assignment_action(
    const EventTranslationContext& context,
    std::string_view variable,
    const SBMLEvent& event,
    double time,
    double value,
    const std::optional<std::string>& pattern);

std::vector<std::string> _render_sets(
    const std::vector<std::tuple<std::string, std::string, double>>& sets);

// ---------------------------------------------------------------------------
// Disjunctive triggers, periodic trig triggers, time-tail intervals (events_actions.cpp)
// ---------------------------------------------------------------------------

std::optional<DisjunctiveTriggerAst> parse_disjunctive_trigger_ast(
    std::string_view trigger,
    const EventTranslationContext* context = nullptr);

std::string _render_disjunctive_formula(
    const DisjunctiveTriggerNodePtr& node,
    const std::vector<std::string>& leaf_observables);

std::string _shift_fall_comparison(
    std::string_view fall_cond,
    std::string_view rhs_text,
    const EventTranslationContext& context);

std::optional<std::string> _expand_pure_time_trigger(
    std::string_view raw_trigger,
    const EventTranslationContext& context);

std::optional<PeriodicTrigTrigger> extract_periodic_trig_trigger(
    std::string_view trigger,
    const EventTranslationContext& context);

std::optional<TimeTailInterval> _interval_ok(TimeTailInterval value);

class TimeTailIntervalParser {
public:
    TimeTailIntervalParser(
        std::vector<std::string> tokens,
        std::function<std::optional<TimeTailInterval>(const std::string&)> resolve);

    std::optional<std::string_view> peek() const noexcept;
    std::optional<std::string> take();
    std::optional<TimeTailInterval> parse();

    static std::optional<TimeTailInterval> add(TimeTailInterval a, TimeTailInterval b);
    static TimeTailInterval neg(TimeTailInterval a);
    static std::optional<TimeTailInterval> mul(TimeTailInterval a, TimeTailInterval b);
    static std::optional<TimeTailInterval> div(TimeTailInterval a, TimeTailInterval b);
    static std::optional<TimeTailInterval> monotone(
        double (*func)(double), TimeTailInterval a, double lower_open);
    static TimeTailInterval compare(
        std::string_view op, TimeTailInterval a, TimeTailInterval b);
    static std::optional<TimeTailInterval> power(TimeTailInterval base, TimeTailInterval exponent);

private:
    std::vector<std::string> tokens_;
    std::function<std::optional<TimeTailInterval>(const std::string&)> resolve_;
    std::size_t position_ = 0;

    std::optional<TimeTailInterval> parse_expression();
    std::optional<TimeTailInterval> parse_term();
    std::optional<TimeTailInterval> parse_factor();
    std::optional<TimeTailInterval> parse_unary();
    std::optional<TimeTailInterval> parse_primary();
    std::optional<TimeTailInterval> call(
        std::string_view name, const std::vector<TimeTailInterval>& args);
};

std::optional<bool> _pure_time_trigger_truth_on_tail(
    std::string_view expanded,
    const std::function<bool(const std::string&)>& is_time,
    const std::function<std::optional<double>(const std::string&)>& resolve_constant,
    double time_lower);

std::optional<std::vector<std::pair<std::string, bool>>> _pure_time_trigger_crossings(
    const SBMLEvent& event,
    const EventTranslationContext& context,
    double delay_seconds,
    bool delay_is_dynamic = false);

// ---------------------------------------------------------------------------
// Native event lowering & action synthesis (implemented in M4B: events.cpp)
// ---------------------------------------------------------------------------

std::optional<NativeStateTarget> _native_state_target(
    std::string_view identifier,
    const EventTranslationContext& context);

std::optional<std::string> _native_static_text(
    std::string_view expression,
    const EventTranslationContext& context);

bool _is_sbml_time_symbol(
    std::string_view identifier,
    const EventTranslationContext* context = nullptr);

std::optional<std::tuple<std::string, bool, bool>> _native_continuous_expression(
    std::string_view expression,
    const EventTranslationContext& context,
    bool allow_delay = false,
    bool allow_nonroot_calls = true,
    const std::set<std::string>* visited = nullptr);

std::optional<std::tuple<std::string, bool, bool>> _native_piecewise_value_expression(
    std::string_view expression,
    const EventTranslationContext& context);

std::string complement_negated_comparison(std::string_view trigger);

std::optional<std::pair<double, double>> _extract_affine_time(
    std::string_view expression,
    const EventTranslationContext& context);

bool _native_time_against_static(
    std::string_view left_text,
    std::string_view right_text,
    const EventTranslationContext& context);

std::optional<std::string> _native_time_minus_state_comparison(
    std::string_view left_text,
    std::string_view right_text,
    std::string_view symbol,
    const EventTranslationContext& context);

std::optional<std::string> _native_state_minus_time_comparison(
    std::string_view left_text,
    std::string_view right_text,
    std::string_view op_symbol,
    const EventTranslationContext& context);

std::optional<std::string> _native_scaled_static(
    std::string_view expression,
    double factor,
    const EventTranslationContext& context);

bool _native_piecewise_time_rate_crosses_transversally(
    std::string_view identifier,
    double threshold,
    const SBMLEvent& event,
    const EventTranslationContext& context);

bool _native_state_is_monotone(
    std::string_view identifier,
    const SBMLEvent& event,
    const EventTranslationContext& context,
    std::optional<double> threshold = std::nullopt);

std::string _normalize_native_trigger_boolean(
    std::string_view trigger,
    const EventTranslationContext& context);

std::optional<std::string> _native_comparison_expression(
    std::string_view left_text,
    std::string_view right_text,
    std::string_view op,
    const SBMLEvent& event,
    const EventTranslationContext& context);

bool _native_is_clock_window(
    std::string_view trigger,
    const EventTranslationContext& context);

std::optional<std::string> _native_conjunction_expression(
    std::string_view trigger,
    const SBMLEvent& event,
    const EventTranslationContext& context);

std::optional<std::string> _native_trigger_expression(
    const SBMLEvent& event,
    const EventTranslationContext& context,
    bool instantaneous);

std::optional<double> _native_fold_term(
    const MathExprPtr& node,
    const EventTranslationContext& context);

std::optional<double> _native_fold_term_text(
    std::string_view text,
    const EventTranslationContext& context);

std::optional<std::string> _native_value_expression(
    std::string_view expression,
    const NativeStateTarget& target,
    const EventTranslationContext& context);

std::optional<double> _native_fixed_trigger_instant(
    std::string_view trigger,
    const EventTranslationContext& context);

bool _is_ssa_affine_trigger_expression(
    std::string_view trigger,
    const std::set<std::string>& continuous_observables);

std::optional<std::vector<NativeEventEntry>> _lower_native_event(
    const SBMLEvent& event,
    const EventTranslationContext& context);

std::optional<std::string> _native_simultaneous_order_refusal(
    const std::vector<NativeEventEntry>& entries);

NativeEventLowering lower_native_events(
    const std::vector<SBMLEvent>& events,
    const EventTranslationContext& context);

std::optional<std::string> synthesize_native_event_block(
    const std::vector<SBMLEvent>& events,
    const EventTranslationContext& context);

bool _group_trigger_is_independent_of_assignments(
    const std::vector<SBMLEvent>& events,
    const SBMLEvent& event);

std::vector<std::pair<std::string, std::string>> _equal_priority_conflicts(
    const std::vector<std::pair<double, std::vector<std::tuple<std::string, std::string, double>>>>&
        members);

EventTranslationResult synthesize_event_actions(
    const std::vector<SBMLEvent>& events,
    const EventTranslationContext& context);

// Hook factory for writer integration (implemented in events.cpp)
WriterHooks make_events_writer_hooks();

} // namespace bng::atomizer
