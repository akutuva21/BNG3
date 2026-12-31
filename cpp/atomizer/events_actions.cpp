#include "atomizer/events.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "atomizer/math_builtins.hpp"
#include "atomizer/writer_math.hpp"
#include <functional>
#include <optional>
#include <memory>

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// Character & string utilities (zero std::regex)
// ---------------------------------------------------------------------------

bool is_ident_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_word_char(char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

bool is_id_run_cont(char c) noexcept {
    return is_word_char(c) || c == '-';
}

bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

bool is_space_char(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && is_space_char(s.front())) {
        s.remove_prefix(1);
    }
    while (!s.empty() && is_space_char(s.back())) {
        s.remove_suffix(1);
    }
    return s;
}

std::string trim_copy(std::string_view s) {
    return std::string(trim_sv(s));
}

bool is_sbml_sid_token(std::string_view s) noexcept {
    if (s.empty() || !is_ident_start(s.front())) {
        return false;
    }
    for (std::size_t i = 1; i < s.size(); ++i) {
        if (!is_word_char(s[i])) {
            return false;
        }
    }
    return true;
}

bool is_sbml_id_token(std::string_view s) noexcept {
    if (s.empty() || !is_ident_start(s.front())) {
        return false;
    }
    for (std::size_t i = 1; i < s.size(); ++i) {
        if (!is_id_run_cont(s[i])) {
            return false;
        }
    }
    return true;
}

bool is_number_token(std::string_view s) noexcept {
    if (s.empty()) {
        return false;
    }
    std::size_t i = 0;
    const std::size_t n = s.size();
    bool has_digits = false;
    while (i < n && is_digit(s[i])) {
        has_digits = true;
        ++i;
    }
    if (i < n && s[i] == '.') {
        ++i;
        while (i < n && is_digit(s[i])) {
            has_digits = true;
            ++i;
        }
    }
    if (!has_digits) {
        return false;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) {
            ++i;
        }
        if (i >= n || !is_digit(s[i])) {
            return false;
        }
        while (i < n && is_digit(s[i])) {
            ++i;
        }
    }
    return i == n;
}

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

struct IdentMatch {
    std::size_t start = 0;
    std::size_t end = 0;
    std::string text;
};

std::vector<IdentMatch> find_sid_tokens(std::string_view s) {
    std::vector<IdentMatch> out;
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        if (is_ident_start(s[i]) && (i == 0 || !is_word_char(s[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < n && is_word_char(s[i])) {
                ++i;
            }
            out.push_back({start, i, std::string(s.substr(start, i - start))});
        } else {
            ++i;
        }
    }
    return out;
}

bool is_followed_by_lparen(std::string_view s, std::size_t pos) noexcept {
    while (pos < s.size() && is_space_char(s[pos])) {
        ++pos;
    }
    return pos < s.size() && s[pos] == '(';
}

bool contains_word_ci(std::string_view text, std::string_view word) {
    if (word.empty() || text.size() < word.size()) {
        return false;
    }
    for (const auto& m : find_sid_tokens(text)) {
        if (iequals(m.text, word)) {
            return true;
        }
    }
    return false;
}

std::string replace_word_ci(std::string_view text,
                            std::string_view word,
                            std::string_view repl) {
    auto matches = find_sid_tokens(text);
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    bool changed = false;
    for (const auto& m : matches) {
        if (iequals(m.text, word)) {
            out.append(text.substr(pos, m.start - pos));
            out.append(repl);
            pos = m.end;
            changed = true;
        }
    }
    if (!changed) {
        return std::string(text);
    }
    out.append(text.substr(pos));
    return out;
}

std::string replace_word_non_call(std::string_view text,
                                  std::string_view word,
                                  std::string_view repl) {
    auto matches = find_sid_tokens(text);
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    bool changed = false;
    for (const auto& m : matches) {
        if (m.text == word && !is_followed_by_lparen(text, m.end)) {
            out.append(text.substr(pos, m.start - pos));
            out.append(repl);
            pos = m.end;
            changed = true;
        }
    }
    if (!changed) {
        return std::string(text);
    }
    out.append(text.substr(pos));
    return out;
}

bool contains_or_xor_call(std::string_view text) {
    for (const auto& m : find_sid_tokens(text)) {
        if ((m.text == "or" || m.text == "xor") && is_followed_by_lparen(text, m.end)) {
            return true;
        }
    }
    return false;
}

bool contains_disallowed_pure_time_call(std::string_view text) {
    static constexpr std::string_view kDisallowed[] = {
        "eq", "neq", "floor", "ceil", "mod", "rem", "quotient", "if", "piecewise",
    };
    for (const auto& m : find_sid_tokens(text)) {
        if (!is_followed_by_lparen(text, m.end)) {
            continue;
        }
        for (std::string_view name : kDisallowed) {
            if (iequals(m.text, name)) {
                return true;
            }
        }
    }
    return false;
}

// Shewchuk exact adaptive floating-point summation matching Python's math.fsum().
double exact_fsum(const double* vals, std::size_t count) {
    std::vector<double> partials;
    partials.reserve(count);
    for (std::size_t idx = 0; idx < count; ++idx) {
        double x = vals[idx];
        if (!std::isfinite(x)) {
            // Fall back to standard sum for non-finite values so inf/nan propagate.
            double s = 0.0;
            for (std::size_t k = 0; k < count; ++k) {
                s += vals[k];
            }
            return s;
        }
        std::size_t i = 0;
        for (double y : partials) {
            if (std::abs(x) < std::abs(y)) {
                std::swap(x, y);
            }
            double hi = x + y;
            double lo = y - (hi - x);
            if (lo != 0.0) {
                partials[i++] = lo;
            }
            x = hi;
        }
        partials.resize(i);
        partials.push_back(x);
    }
    double sum = 0.0;
    for (double p : partials) {
        sum += p;
    }
    return sum;
}

bool contains_time_symbol_ci(const MathExprPtr& expr) {
    if (!expr) {
        return false;
    }
    for (const auto& sym : collect_symbols(expr)) {
        if (iequals(sym, "time")) {
            return true;
        }
    }
    return false;
}

bool contains_symbol_exact(const MathExprPtr& expr, std::string_view target) {
    if (!expr) {
        return false;
    }
    for (const auto& sym : collect_symbols(expr)) {
        if (sym == target) {
            return true;
        }
    }
    return false;
}

std::optional<std::string_view> match_prefix_call(std::string_view text,
                                                  std::string_view expected_name_ci) {
    std::string_view trimmed = trim_sv(text);
    if (trimmed.size() < expected_name_ci.size() + 2 || trimmed.back() != ')') {
        return std::nullopt;
    }
    if (!iequals(trimmed.substr(0, expected_name_ci.size()), expected_name_ci)) {
        return std::nullopt;
    }
    std::size_t pos = expected_name_ci.size();
    while (pos < trimmed.size() && is_space_char(trimmed[pos])) {
        ++pos;
    }
    if (pos >= trimmed.size() || trimmed[pos] != '(') {
        return std::nullopt;
    }
    return trimmed.substr(pos + 1, trimmed.size() - pos - 2);
}

std::optional<std::pair<std::string, std::vector<std::string>>> match_any_call(
    std::string_view expr) {
    std::string stripped = _strip_outer_parens(expr);
    std::size_t i = 0;
    if (stripped.empty() || !is_ident_start(stripped[0])) {
        return std::nullopt;
    }
    ++i;
    while (i < stripped.size() && is_word_char(stripped[i])) {
        ++i;
    }
    std::string name = stripped.substr(0, i);
    while (i < stripped.size() && is_space_char(stripped[i])) {
        ++i;
    }
    if (i >= stripped.size() || stripped[i] != '(' || stripped.back() != ')') {
        return std::nullopt;
    }
    auto args = _split_arguments(std::string_view(stripped).substr(i + 1, stripped.size() - i - 2));
    if (!args.has_value()) {
        return std::nullopt;
    }
    return std::make_pair(std::move(name), std::move(*args));
}

} // namespace

// ---------------------------------------------------------------------------
// FirstOrderCycleTrajectory & analytic first-order system helpers
// ---------------------------------------------------------------------------

double FirstOrderCycleTrajectory::discriminant_tolerance() const noexcept {
    double s02 = (rates[0] + rates[2]) * (rates[0] + rates[2]);
    double s1 = rates[1] * rates[1];
    double s0m2 = std::abs(rates[0] * rates[2]);
    double scale = std::max({s02, s1, s0m2, 1e-300});
    return 1e-14 * scale;
}

std::optional<std::array<double, 3>> FirstOrderCycleTrajectory::state_at(double elapsed) const {
    if (!std::isfinite(elapsed) || elapsed < 0.0) {
        return std::nullopt;
    }
    double q = discriminant;
    double tol = discriminant_tolerance();
    double first = 0.0;
    double second = 0.0;
    if (q > tol) {
        double delta = std::sqrt(q);
        double plus = std::exp((mu + delta) * elapsed);
        double minus = std::exp((mu - delta) * elapsed);
        if (!std::isfinite(plus) || !std::isfinite(minus)) {
            return std::nullopt;
        }
        first = 0.5 * (u + v / delta) * plus + 0.5 * (u - v / delta) * minus;
        second = 0.5 * (w + z / delta) * plus + 0.5 * (w - z / delta) * minus;
    } else if (q < -tol) {
        double omega = std::sqrt(-q);
        double decay = std::exp(mu * elapsed);
        if (!std::isfinite(decay)) {
            return std::nullopt;
        }
        double cosine = std::cos(omega * elapsed);
        double sine = std::sin(omega * elapsed);
        first = decay * (u * cosine + v * sine / omega);
        second = decay * (w * cosine + z * sine / omega);
    } else {
        double decay = std::exp(mu * elapsed);
        if (!std::isfinite(decay)) {
            return std::nullopt;
        }
        first = decay * (u + v * elapsed);
        second = decay * (w + z * elapsed);
    }

    first += equilibrium[0];
    second += equilibrium[1];
    double third = total - first - second;
    std::array<double, 3> values{first, second, third};
    for (double val : values) {
        if (!std::isfinite(val)) {
            return std::nullopt;
        }
    }
    double scale = std::max(
        {1e-300, std::abs(total), std::abs(values[0]), std::abs(values[1]), std::abs(values[2])});
    for (double& val : values) {
        if (val < -1e-12 * scale) {
            return std::nullopt;
        }
        if (val < 0.0) {
            val = 0.0;
        }
    }
    double correction = total - exact_fsum(values.data(), values.size());
    values[2] += correction;
    if (values[2] < -1e-12 * scale) {
        return std::nullopt;
    }
    return std::array<double, 3>{values[0], values[1], std::max(0.0, values[2])};
}

std::optional<double> FirstOrderCycleTrajectory::first_derivative(double elapsed) const {
    auto values = state_at(elapsed);
    if (!values.has_value()) {
        return std::nullopt;
    }
    double derivative = -rates[0] * (*values)[0] + rates[2] * (*values)[2];
    return std::isfinite(derivative) ? std::optional<double>(derivative) : std::nullopt;
}

std::optional<std::vector<double>> FirstOrderCycleTrajectory::extrema_times(double horizon) const {
    if (!std::isfinite(horizon) || horizon < 0.0) {
        return std::nullopt;
    }
    double q = discriminant;
    double tol = discriminant_tolerance();
    std::vector<double> roots;
    if (q < -tol) {
        double omega = std::sqrt(-q);
        double cosine_coeff = mu * u + v;
        double sine_coeff = mu * v / omega - omega * u;
        if (!std::isfinite(cosine_coeff) || !std::isfinite(sine_coeff)) {
            return std::nullopt;
        }
        if (cosine_coeff == 0.0 && sine_coeff == 0.0) {
            return roots;
        }
        double phase = std::atan2(-cosine_coeff, sine_coeff);
        if (!std::isfinite(phase)) {
            return std::nullopt;
        }
        constexpr double pi = std::numbers::pi;
        long long first_n = static_cast<long long>(std::floor(-phase / pi)) - 1;
        double span_ratio = omega * horizon / pi;
        if (!std::isfinite(span_ratio) || span_ratio > 10000.0) {
            return std::nullopt;
        }
        long long count = static_cast<long long>(std::ceil(span_ratio)) + 4;
        if (count > 10000) {
            return std::nullopt;
        }
        for (long long n = first_n; n < first_n + count; ++n) {
            double val = (phase + static_cast<double>(n) * pi) / omega;
            if (val > 1e-12 && val < horizon - 1e-12) {
                roots.push_back(val);
            }
        }
    } else if (q > tol) {
        double delta = std::sqrt(q);
        double positive_mode = 0.5 * (u + v / delta);
        double negative_mode = 0.5 * (u - v / delta);
        double numerator = -(mu - delta) * negative_mode;
        double denominator = (mu + delta) * positive_mode;
        if (denominator != 0.0 && numerator / denominator > 0.0) {
            double val = std::log(numerator / denominator) / (2.0 * delta);
            if (val > 1e-12 && val < horizon - 1e-12) {
                roots.push_back(val);
            }
        }
    } else if (mu * v != 0.0) {
        double val = -(mu * u + v) / (mu * v);
        if (val > 1e-12 && val < horizon - 1e-12) {
            roots.push_back(val);
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    return roots;
}

std::optional<FirstOrderCycleTrajectory> _first_order_cycle_trajectory(
    const std::array<double, 3>& state,
    const std::array<double, 3>& rates) {
    for (double val : state) {
        if (!std::isfinite(val) || val < 0.0) {
            return std::nullopt;
        }
    }
    for (double r : rates) {
        if (!std::isfinite(r) || r <= 0.0) {
            return std::nullopt;
        }
    }
    double total = exact_fsum(state.data(), state.size());
    std::array<double, 3> inv_rates{1.0 / rates[0], 1.0 / rates[1], 1.0 / rates[2]};
    double inverse_rate_sum = exact_fsum(inv_rates.data(), inv_rates.size());
    if (!std::isfinite(total) || !std::isfinite(inverse_rate_sum)) {
        return std::nullopt;
    }
    double flux = total / inverse_rate_sum;
    std::array<double, 3> equilibrium{flux / rates[0], flux / rates[1], flux / rates[2]};
    double m00 = -(rates[0] + rates[2]);
    double m01 = -rates[2];
    double m10 = rates[0];
    double m11 = -rates[1];
    double mu = 0.5 * (m00 + m11);
    double a11 = m00 - mu;
    double a12 = m01;
    double a21 = m10;
    double a22 = m11 - mu;
    double discriminant = a11 * a11 + a12 * a21;
    double u = state[0] - equilibrium[0];
    double w = state[1] - equilibrium[1];
    double v = a11 * u + a12 * w;
    double z = a21 * u + a22 * w;
    for (double comp : {equilibrium[0], equilibrium[1], equilibrium[2],
                        total, mu, discriminant, u, w, v, z}) {
        if (!std::isfinite(comp)) {
            return std::nullopt;
        }
    }
    FirstOrderCycleTrajectory traj;
    traj.total = total;
    traj.rates = rates;
    traj.equilibrium = equilibrium;
    traj.mu = mu;
    traj.discriminant = discriminant;
    traj.u = u;
    traj.w = w;
    traj.v = v;
    traj.z = z;
    traj.a11 = a11;
    traj.a12 = a12;
    traj.a21 = a21;
    traj.a22 = a22;
    return traj;
}

std::optional<FirstOrderCycleTrajectory> _first_order_cycle_trajectory(
    const std::vector<double>& state,
    const std::vector<double>& rates) {
    if (state.size() != 3 || rates.size() != 3) {
        return std::nullopt;
    }
    return _first_order_cycle_trajectory(
        std::array<double, 3>{state[0], state[1], state[2]},
        std::array<double, 3>{rates[0], rates[1], rates[2]});
}

std::optional<std::pair<double, double>> _first_order_transfer_state_at(
    double source, double sink, double rate, double elapsed) {
    if (!std::isfinite(source) || !std::isfinite(sink) || !std::isfinite(rate) ||
        !std::isfinite(elapsed) || source < 0.0 || sink < 0.0 || rate <= 0.0 || elapsed < 0.0) {
        return std::nullopt;
    }
    double remaining = std::exp(-rate * elapsed);
    if (!std::isfinite(remaining)) {
        return std::nullopt;
    }
    double next_source = source * remaining;
    double next_sink = sink + source * (1.0 - remaining);
    if (!std::isfinite(next_source) || !std::isfinite(next_sink) ||
        next_source < 0.0 || next_sink < 0.0) {
        return std::nullopt;
    }
    return std::make_pair(next_source, next_sink);
}

std::optional<std::pair<double, double>> _first_order_chain_state_at(
    double source,
    double intermediate,
    double first_rate,
    double second_rate,
    double elapsed) {
    if (!std::isfinite(source) || !std::isfinite(intermediate) ||
        !std::isfinite(first_rate) || !std::isfinite(second_rate) ||
        !std::isfinite(elapsed) || source < 0.0 || intermediate < 0.0 ||
        first_rate <= 0.0 || second_rate <= 0.0 || elapsed < 0.0) {
        return std::nullopt;
    }
    double first_decay = std::exp(-first_rate * elapsed);
    double second_decay = std::exp(-second_rate * elapsed);
    if (!std::isfinite(first_decay) || !std::isfinite(second_decay)) {
        return std::nullopt;
    }
    double next_source = source * first_decay;
    double rate_scale = std::max({first_rate, second_rate, 1e-300});
    double next_intermediate = 0.0;
    if (std::abs(first_rate - second_rate) <= 1e-14 * rate_scale) {
        next_intermediate = second_decay * (intermediate + first_rate * source * elapsed);
    } else {
        next_intermediate = second_decay * intermediate +
                            (first_rate * source * (first_decay - second_decay) /
                             (second_rate - first_rate));
    }
    if (!std::isfinite(next_source) || !std::isfinite(next_intermediate) ||
        next_source < 0.0 || next_intermediate < 0.0) {
        return std::nullopt;
    }
    return std::make_pair(next_source, next_intermediate);
}

std::optional<std::pair<double, bool>> _first_order_cycle_next_trigger_crossing(
    const std::array<double, 3>& state,
    const std::array<double, 3>& rates,
    double threshold,
    std::string_view op,
    double horizon) {
    auto trajectory = _first_order_cycle_trajectory(state, rates);
    if (!trajectory.has_value()) {
        return std::nullopt;
    }
    auto extrema = trajectory->extrema_times(horizon);
    if (!extrema.has_value()) {
        return std::nullopt;
    }
    std::vector<double> partitions;
    partitions.reserve(extrema->size() + 2);
    partitions.push_back(0.0);
    partitions.insert(partitions.end(), extrema->begin(), extrema->end());
    partitions.push_back(horizon);

    for (std::size_t i = 0; i + 1 < partitions.size(); ++i) {
        double left = partitions[i];
        double right = partitions[i + 1];
        if (right <= 1e-12) {
            continue;
        }
        auto left_state = trajectory->state_at(left);
        auto right_state = trajectory->state_at(right);
        if (!left_state.has_value() || !right_state.has_value()) {
            return std::nullopt;
        }
        double left_delta = (*left_state)[0] - threshold;
        double right_delta = (*right_state)[0] - threshold;
        bool same_sign = (left_delta > 0.0 && right_delta > 0.0) ||
                         (left_delta < 0.0 && right_delta < 0.0);
        double zero_tol = 1e-13 * std::max({1e-300,
                                            std::abs(threshold),
                                            std::abs((*left_state)[0]),
                                            std::abs((*right_state)[0])});
        if (same_sign || (std::abs(left_delta) <= zero_tol && left <= 1e-12)) {
            continue;
        }
        double root = 0.0;
        if (std::abs(left_delta) <= zero_tol) {
            root = left;
        } else if (std::abs(right_delta) <= zero_tol) {
            root = right;
        } else {
            double low = left;
            double high = right;
            double low_value = left_delta;
            for (int iter = 0; iter < 80; ++iter) {
                double middle = 0.5 * (low + high);
                auto middle_state = trajectory->state_at(middle);
                if (!middle_state.has_value()) {
                    return std::nullopt;
                }
                double middle_value = (*middle_state)[0] - threshold;
                if ((middle_value < 0.0) == (low_value < 0.0)) {
                    low = middle;
                    low_value = middle_value;
                } else {
                    high = middle;
                }
            }
            root = 0.5 * (low + high);
        }
        if (root <= 1e-12 || root > horizon + 1e-12) {
            continue;
        }
        auto root_state = trajectory->state_at(root);
        if (!root_state.has_value()) {
            return std::nullopt;
        }
        auto derivative = trajectory->first_derivative(root);
        if (!derivative.has_value()) {
            return std::nullopt;
        }
        double derivative_scale = std::max(
            {1e-300, trajectory->rates[0] * (*root_state)[0], trajectory->rates[2] * (*root_state)[2]});
        if (std::abs(*derivative) <= 1e-14 * derivative_scale) {
            if (op == "leq" || op == "geq") {
                return std::nullopt;
            }
            continue;
        }
        bool enters_true =
            ((op == "lt" || op == "leq") && *derivative < 0.0) ||
            ((op == "gt" || op == "geq") && *derivative > 0.0);
        return std::make_pair(std::min(root, horizon), enters_true);
    }
    return std::make_pair(std::numeric_limits<double>::infinity(), false);
}

std::optional<std::pair<double, bool>> _first_order_cycle_next_trigger_crossing(
    const std::vector<double>& state,
    const std::vector<double>& rates,
    double threshold,
    std::string_view op,
    double horizon) {
    if (state.size() != 3 || rates.size() != 3) {
        return std::nullopt;
    }
    return _first_order_cycle_next_trigger_crossing(
        std::array<double, 3>{state[0], state[1], state[2]},
        std::array<double, 3>{rates[0], rates[1], rates[2]},
        threshold, op, horizon);
}

// ---------------------------------------------------------------------------
// Tokenization, NumericParser, fold_numeric & operator tables
// ---------------------------------------------------------------------------

std::optional<std::vector<std::string>> _tokenize(std::string_view expression) {
    std::vector<std::string> tokens;
    std::size_t pos = 0;
    const std::size_t n = expression.size();
    while (pos < n) {
        while (pos < n && is_space_char(expression[pos])) {
            ++pos;
        }
        if (pos >= n) {
            break;
        }
        char c = expression[pos];
        if (is_ident_start(c)) {
            std::size_t start = pos++;
            while (pos < n && is_id_run_cont(expression[pos])) {
                ++pos;
            }
            tokens.emplace_back(expression.substr(start, pos - start));
            continue;
        }
        if (is_digit(c) || (c == '.' && pos + 1 < n && is_digit(expression[pos + 1]))) {
            std::size_t start = pos;
            if (is_digit(c)) {
                while (pos < n && is_digit(expression[pos])) {
                    ++pos;
                }
                if (pos < n && expression[pos] == '.') {
                    ++pos;
                    while (pos < n && is_digit(expression[pos])) {
                        ++pos;
                    }
                }
            } else {
                ++pos; // '.'
                while (pos < n && is_digit(expression[pos])) {
                    ++pos;
                }
            }
            if (pos < n && (expression[pos] == 'e' || expression[pos] == 'E')) {
                std::size_t exp_pos = pos + 1;
                if (exp_pos < n && (expression[exp_pos] == '+' || expression[exp_pos] == '-')) {
                    ++exp_pos;
                }
                if (exp_pos < n && is_digit(expression[exp_pos])) {
                    pos = exp_pos;
                    while (pos < n && is_digit(expression[pos])) {
                        ++pos;
                    }
                }
            }
            tokens.emplace_back(expression.substr(start, pos - start));
            continue;
        }
        if (c == '(' || c == ')' || c == ',' || c == '+' || c == '-' ||
            c == '*' || c == '/' || c == '^') {
            tokens.emplace_back(1, c);
            ++pos;
            continue;
        }
        return std::nullopt;
    }
    return tokens;
}

std::set<std::string> _expression_id_runs(std::string_view expression) {
    return id_runs(expression);
}

bool _preserves_hyphenated_ids(std::string_view source, std::string_view rewritten) {
    std::set<std::string> after = _expression_id_runs(rewritten);
    for (const auto& run : _expression_id_runs(source)) {
        if (run.find('-') != std::string::npos && after.count(run) == 0) {
            return false;
        }
    }
    return true;
}

std::optional<std::string_view> _comparison_alias(std::string_view name) noexcept {
    if (iequals(name, "gt") || iequals(name, "greaterthan")) return "gt";
    if (iequals(name, "geq") || iequals(name, "greaterorequal") ||
        iequals(name, "greaterthanorequal")) {
        return "geq";
    }
    if (iequals(name, "lt") || iequals(name, "lessthan")) return "lt";
    if (iequals(name, "leq") || iequals(name, "lessorequal") ||
        iequals(name, "lessthanorequal")) {
        return "leq";
    }
    return std::nullopt;
}

std::optional<std::string_view> _equality_alias(std::string_view name) noexcept {
    if (iequals(name, "eq")) return "eq";
    if (iequals(name, "neq")) return "neq";
    return std::nullopt;
}

std::optional<std::string_view> _reversed_comparison_operator(std::string_view op) noexcept {
    if (op == "gt") return "lt";
    if (op == "geq") return "leq";
    if (op == "lt") return "gt";
    if (op == "leq") return "geq";
    return std::nullopt;
}

bool is_reserved_trigger_symbol(std::string_view name) {
    if (_comparison_alias(name).has_value()) {
        return true;
    }
    static const std::unordered_set<std::string_view> kReserved = {
        "abs", "and", "eq", "exponentiale", "if", "neq", "not", "or", "pi", "plus", "times",
    };
    return kReserved.count(ascii_lower(name)) > 0;
}

NumericParser::NumericParser(
    std::vector<std::string> tokens,
    std::function<std::optional<double>(const std::string&)> resolve)
    : tokens_(std::move(tokens)), resolve_(std::move(resolve)) {}

std::optional<std::string_view> NumericParser::peek() const noexcept {
    if (position_ >= tokens_.size()) {
        return std::nullopt;
    }
    return std::string_view(tokens_[position_]);
}

std::optional<std::string> NumericParser::take() {
    if (position_ >= tokens_.size()) {
        return std::nullopt;
    }
    return tokens_[position_++];
}

std::optional<double> NumericParser::parse() {
    auto value = parse_expression();
    if (!value.has_value() || position_ != tokens_.size() || !std::isfinite(*value)) {
        return std::nullopt;
    }
    return value;
}

std::optional<double> NumericParser::parse_expression() {
    auto left = parse_term();
    if (!left.has_value()) {
        return std::nullopt;
    }
    while (auto tok = peek()) {
        if (*tok != "+" && *tok != "-") {
            break;
        }
        auto op = take();
        auto right = parse_term();
        if (!right.has_value()) {
            return std::nullopt;
        }
        left = (*op == "+") ? (*left + *right) : (*left - *right);
    }
    return left;
}

std::optional<double> NumericParser::parse_term() {
    auto left = parse_factor();
    if (!left.has_value()) {
        return std::nullopt;
    }
    while (auto tok = peek()) {
        if (*tok != "*" && *tok != "/") {
            break;
        }
        auto op = take();
        auto right = parse_factor();
        if (!right.has_value() || (*op == "/" && *right == 0.0)) {
            return std::nullopt;
        }
        left = (*op == "*") ? (*left * *right) : (*left / *right);
    }
    return left;
}

std::optional<double> NumericParser::parse_factor() {
    auto base = parse_unary();
    if (!base.has_value()) {
        return std::nullopt;
    }
    if (auto tok = peek(); tok.has_value() && *tok == "^") {
        take();
        auto exponent = parse_factor();
        if (!exponent.has_value()) {
            return std::nullopt;
        }
        double val = std::pow(*base, *exponent);
        if (!std::isfinite(val)) {
            return std::nullopt;
        }
        base = val;
    }
    return std::isfinite(*base) ? base : std::nullopt;
}

std::optional<double> NumericParser::parse_unary() {
    if (auto tok = peek()) {
        if (*tok == "+") {
            take();
            return parse_unary();
        }
        if (*tok == "-") {
            take();
            auto val = parse_unary();
            return val.has_value() ? std::optional<double>(-*val) : std::nullopt;
        }
    }
    return parse_primary();
}

std::optional<double> NumericParser::parse_primary() {
    auto token_opt = peek();
    if (!token_opt.has_value()) {
        return std::nullopt;
    }
    std::string_view token = *token_opt;
    if (token == "(") {
        take();
        auto value = parse_expression();
        auto close = take();
        if (!value.has_value() || !close.has_value() || *close != ")") {
            return std::nullopt;
        }
        return value;
    }
    if (is_number_token(token)) {
        std::string num_str(token);
        take();
        char* endptr = nullptr;
        double value = std::strtod(num_str.c_str(), &endptr);
        if (endptr == num_str.c_str() || *endptr != '\0' || !std::isfinite(value)) {
            return std::nullopt;
        }
        return value;
    }
    if (is_sbml_id_token(token)) {
        if (position_ + 1 < tokens_.size() && tokens_[position_ + 1] == "(") {
            std::string function_name = ascii_lower(token);
            take();
            take(); // '('
            std::vector<std::optional<double>> arguments;
            if (auto next = peek(); next.has_value() && *next != ")") {
                while (true) {
                    arguments.push_back(parse_expression());
                    auto sep = peek();
                    if (!sep.has_value() || *sep != ",") {
                        break;
                    }
                    take();
                }
            }
            auto close = take();
            if (!close.has_value() || *close != ")") {
                return std::nullopt;
            }

            auto all_present = [&]() -> bool {
                for (const auto& a : arguments) {
                    if (!a.has_value()) return false;
                }
                return true;
            };

            auto order = _comparison_alias(function_name);
            if (order.has_value() && arguments.size() >= 2 && all_present()) {
                bool ok = true;
                for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
                    double l = *arguments[i];
                    double r = *arguments[i + 1];
                    bool step = false;
                    if (*order == "lt") step = (l < r);
                    else if (*order == "leq") step = (l <= r);
                    else if (*order == "gt") step = (l > r);
                    else if (*order == "geq") step = (l >= r);
                    if (!step) {
                        ok = false;
                        break;
                    }
                }
                return ok ? 1.0 : 0.0;
            }
            if (function_name == "eq" && arguments.size() >= 2 && all_present()) {
                bool ok = true;
                for (std::size_t i = 1; i < arguments.size(); ++i) {
                    if (*arguments[i] != *arguments[0]) {
                        ok = false;
                        break;
                    }
                }
                return ok ? 1.0 : 0.0;
            }
            if (function_name == "neq" && arguments.size() == 2 && all_present()) {
                return (*arguments[0] != *arguments[1]) ? 1.0 : 0.0;
            }
            if (function_name == "if" && arguments.size() == 3) {
                if (!arguments[0].has_value()) {
                    return std::nullopt;
                }
                return (*arguments[0] != 0.0) ? arguments[1] : arguments[2];
            }
            if (function_name == "piecewise" && !arguments.empty()) {
                std::size_t pair_limit = arguments.size() - (arguments.size() % 2);
                for (std::size_t i = 0; i < pair_limit; i += 2) {
                    if (!arguments[i + 1].has_value()) {
                        return std::nullopt;
                    }
                    if (*arguments[i + 1] != 0.0) {
                        return arguments[i];
                    }
                }
                return (arguments.size() % 2 == 1) ? arguments.back() : std::nullopt;
            }
            if (function_name == "piecewise_undefined") {
                return std::nullopt;
            }
            if (function_name == "and" && !arguments.empty()) {
                for (const auto& a : arguments) {
                    if (a.has_value() && *a == 0.0) {
                        return 0.0;
                    }
                }
                return all_present() ? std::optional<double>(1.0) : std::nullopt;
            }
            if (function_name == "or" && !arguments.empty()) {
                for (const auto& a : arguments) {
                    if (a.has_value() && *a != 0.0) {
                        return 1.0;
                    }
                }
                return all_present() ? std::optional<double>(0.0) : std::nullopt;
            }
            if (function_name == "xor" && !arguments.empty()) {
                if (!all_present()) {
                    return std::nullopt;
                }
                std::size_t trues = 0;
                for (const auto& a : arguments) {
                    if (*a != 0.0) ++trues;
                }
                return static_cast<double>(trues % 2);
            }
            if (function_name == "not" && arguments.size() == 1 && arguments[0].has_value()) {
                return (*arguments[0] == 0.0) ? 1.0 : 0.0;
            }

            if (!all_present()) {
                return std::nullopt;
            }
            std::vector<double> vals;
            vals.reserve(arguments.size());
            for (const auto& a : arguments) {
                vals.push_back(*a);
            }

            double value = std::numeric_limits<double>::quiet_NaN();
            if (function_name == "plus") {
                value = std::accumulate(vals.begin(), vals.end(), 0.0);
            } else if (function_name == "times") {
                value = 1.0;
                for (double v : vals) value *= v;
            } else if (function_name == "minus" && vals.size() == 1) {
                value = -vals[0];
            } else if (function_name == "minus" && vals.size() >= 2) {
                double rest = std::accumulate(vals.begin() + 1, vals.end(), 0.0);
                value = vals[0] - rest;
            } else if (function_name == "divide" && vals.size() == 2) {
                if (vals[1] == 0.0) return std::nullopt;
                value = vals[0] / vals[1];
            } else if (function_name == "arcsec" && vals.size() == 1) {
                if (vals[0] == 0.0) return std::nullopt;
                value = std::acos(1.0 / vals[0]);
            } else if (function_name == "arccsc" && vals.size() == 1) {
                if (vals[0] == 0.0) return std::nullopt;
                value = std::asin(1.0 / vals[0]);
            } else if (function_name == "arccot" && vals.size() == 1) {
                if (vals[0] == 0.0) return std::nullopt;
                value = std::atan(1.0 / vals[0]);
            } else if (function_name == "arcsech" && vals.size() == 1) {
                if (vals[0] == 0.0) return std::nullopt;
                value = std::acosh(1.0 / vals[0]);
            } else if (function_name == "arccsch" && vals.size() == 1) {
                if (vals[0] == 0.0) return std::nullopt;
                value = std::asinh(1.0 / vals[0]);
            } else if (function_name == "arccoth" && vals.size() == 1) {
                if (vals[0] == 0.0) return std::nullopt;
                value = std::atanh(1.0 / vals[0]);
            } else if (vals.size() == 1 && function_name == "abs") {
                value = std::abs(vals[0]);
            } else if (vals.size() == 1 && function_name == "sqrt") {
                if (vals[0] < 0.0) return std::nullopt;
                value = std::sqrt(vals[0]);
            } else if (vals.size() == 1 && function_name == "exp") {
                value = std::exp(vals[0]);
            } else if (vals.size() == 1 && function_name == "ln") {
                if (vals[0] <= 0.0) return std::nullopt;
                value = std::log(vals[0]);
            } else if (vals.size() == 1 && function_name == "log10") {
                if (vals[0] <= 0.0) return std::nullopt;
                value = std::log10(vals[0]);
            } else if (vals.size() == 1 && function_name == "sin") {
                value = std::sin(vals[0]);
            } else if (vals.size() == 1 && function_name == "cos") {
                value = std::cos(vals[0]);
            } else if (vals.size() == 1 && function_name == "tan") {
                value = std::tan(vals[0]);
            } else if (vals.size() == 1 && function_name == "asin") {
                value = std::asin(vals[0]);
            } else if (vals.size() == 1 && function_name == "acos") {
                value = std::acos(vals[0]);
            } else if (vals.size() == 1 && function_name == "atan") {
                value = std::atan(vals[0]);
            } else if (vals.size() == 1 && (function_name == "asinh" || function_name == "arcsinh")) {
                value = std::asinh(vals[0]);
            } else if (vals.size() == 1 && (function_name == "acosh" || function_name == "arccosh")) {
                value = std::acosh(vals[0]);
            } else if (vals.size() == 1 && (function_name == "atanh" || function_name == "arctanh")) {
                value = std::atanh(vals[0]);
            } else if (vals.size() == 1 && function_name == "sinh") {
                value = std::sinh(vals[0]);
            } else if (vals.size() == 1 && function_name == "cosh") {
                value = std::cosh(vals[0]);
            } else if (vals.size() == 1 && function_name == "tanh") {
                value = std::tanh(vals[0]);
            } else if (vals.size() == 1 && function_name == "floor") {
                value = std::floor(vals[0]);
            } else if (vals.size() == 1 && function_name == "ceil") {
                value = std::ceil(vals[0]);
            } else if (function_name == "log" && vals.size() == 1) {
                if (vals[0] <= 0.0) return std::nullopt;
                value = std::log10(vals[0]);
            } else if (function_name == "log" && vals.size() == 2) {
                if (vals[0] <= 0.0 || vals[1] <= 0.0) return std::nullopt;
                double denom = std::log(vals[0]);
                if (denom == 0.0) return std::nullopt;
                value = std::log(vals[1]) / denom;
            } else if ((function_name == "pow" || function_name == "power") && vals.size() == 2) {
                value = std::pow(vals[0], vals[1]);
            } else if (function_name == "root" && vals.size() == 2) {
                value = evaluate_real_root(vals[0], vals[1]);
            } else if (function_name == "sec" && vals.size() == 1) {
                double c = std::cos(vals[0]);
                if (c == 0.0) return std::nullopt;
                value = 1.0 / c;
            } else if (function_name == "csc" && vals.size() == 1) {
                double s = std::sin(vals[0]);
                if (s == 0.0) return std::nullopt;
                value = 1.0 / s;
            } else if (function_name == "cot" && vals.size() == 1) {
                double t = std::tan(vals[0]);
                if (t == 0.0) return std::nullopt;
                value = 1.0 / t;
            } else if (function_name == "sech" && vals.size() == 1) {
                double ch = std::cosh(vals[0]);
                if (ch == 0.0) return std::nullopt;
                value = 1.0 / ch;
            } else if (function_name == "csch" && vals.size() == 1) {
                double sh = std::sinh(vals[0]);
                if (sh == 0.0) return std::nullopt;
                value = 1.0 / sh;
            } else if (function_name == "coth" && vals.size() == 1) {
                double sh = std::sinh(vals[0]);
                if (sh == 0.0) return std::nullopt;
                value = std::cosh(vals[0]) / sh;
            } else if (function_name == "min" && !vals.empty()) {
                value = *std::min_element(vals.begin(), vals.end());
            } else if (function_name == "max" && !vals.empty()) {
                value = *std::max_element(vals.begin(), vals.end());
            } else {
                return std::nullopt;
            }
            return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
        }
        std::string sym(token);
        take();
        auto val = resolve_ ? resolve_(sym) : std::nullopt;
        return (val.has_value() && std::isfinite(*val)) ? val : std::nullopt;
    }
    return std::nullopt;
}

std::optional<double> fold_numeric(
    std::string_view expression,
    const std::function<std::optional<double>(const std::string&)>& resolve) {
    if (trim_sv(expression).empty()) {
        return std::nullopt;
    }
    auto tokens = _tokenize(expression);
    if (!tokens.has_value() || tokens->empty()) {
        return std::nullopt;
    }
    return NumericParser(std::move(*tokens), resolve).parse();
}

// ---------------------------------------------------------------------------
// String / call / trigger parsers
// ---------------------------------------------------------------------------

std::string _strip_outer_parens(std::string_view value) {
    std::string result = trim_copy(value);
    while (result.size() >= 2 && result.front() == '(' && result.back() == ')') {
        int depth = 0;
        bool balanced = true;
        for (std::size_t i = 0; i < result.size(); ++i) {
            if (result[i] == '(') {
                ++depth;
            } else if (result[i] == ')') {
                --depth;
                if (depth == 0 && i + 1 != result.size()) {
                    balanced = false;
                    break;
                }
            }
        }
        if (!balanced || depth != 0) {
            break;
        }
        result = trim_copy(std::string_view(result).substr(1, result.size() - 2));
    }
    return result;
}

std::string _drop_unmatched_trailing_paren(std::string_view value) {
    std::string result = trim_copy(value);
    while (!result.empty() && result.back() == ')') {
        auto opens = std::count(result.begin(), result.end(), '(');
        auto closes = std::count(result.begin(), result.end(), ')');
        if (closes <= opens) {
            break;
        }
        result.pop_back();
        while (!result.empty() && is_space_char(result.back())) {
            result.pop_back();
        }
    }
    return result;
}

std::string _balanced_inner(std::string_view value) {
    int depth = 0;
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '(') {
            ++depth;
        } else if (value[i] == ')') {
            if (depth == 0) {
                return trim_copy(value.substr(0, i));
            }
            --depth;
        }
    }
    return trim_copy(value);
}

bool _is_strict_time_trigger(std::string_view trigger) {
    std::string value = trim_copy(trigger);
    auto comparison = _match_comparison_call(value);
    if (comparison.has_value()) {
        auto parts = _split_arguments(comparison->second);
        if (parts.has_value() && parts->size() == 2) {
            std::string left = ascii_lower(trim_sv((*parts)[0]));
            std::string right = ascii_lower(trim_sv((*parts)[1]));
            if (comparison->first == "gt" || comparison->first == "lt") {
                return (comparison->first == "gt" && left == "time") ||
                       (comparison->first == "lt" && right == "time");
            }
            return false;
        }
    }
    std::string lowered = ascii_lower(value);
    {
        std::size_t i = 0;
        if (i < lowered.size() && lowered[i] == '(') {
            ++i;
        }
        while (i < lowered.size() && is_space_char(lowered[i])) ++i;
        if (lowered.compare(i, 4, "time") == 0) {
            i += 4;
            while (i < lowered.size() && is_space_char(lowered[i])) ++i;
            if (i < lowered.size() && lowered[i] == '>') {
                ++i;
                while (i < lowered.size() && is_space_char(lowered[i])) ++i;
                if (i >= lowered.size() || lowered[i] != '=') {
                    return true;
                }
            }
        }
    }
    {
        std::size_t end = lowered.size();
        while (end > 0 && is_space_char(lowered[end - 1])) --end;
        if (end > 0 && lowered[end - 1] == ')') --end;
        while (end > 0 && is_space_char(lowered[end - 1])) --end;
        if (end >= 4 && lowered.compare(end - 4, 4, "time") == 0) {
            end -= 4;
            while (end > 0 && is_space_char(lowered[end - 1])) --end;
            if (end > 0 && lowered[end - 1] == '<') {
                char prev = (end >= 2) ? lowered[end - 2] : '\0';
                if (prev != '<' && prev != '>' && prev != '=') {
                    return true;
                }
            }
        }
    }
    return false;
}

std::optional<std::string> parse_time_threshold(std::string_view trigger) {
    std::string value = trim_copy(trigger);
    if (value.empty()) {
        return std::nullopt;
    }
    if (auto comparison = _match_comparison_call(value)) {
        auto arguments = _split_arguments(comparison->second);
        if (arguments.has_value() && arguments->size() == 2) {
            const std::string& left = (*arguments)[0];
            const std::string& right = (*arguments)[1];
            if ((comparison->first == "gt" || comparison->first == "geq") &&
                iequals(trim_sv(left), "time")) {
                return _strip_outer_parens(right);
            }
            if ((comparison->first == "lt" || comparison->first == "leq") &&
                iequals(trim_sv(right), "time")) {
                return _strip_outer_parens(left);
            }
        }
    }

    // eq(time, <expr>)
    if (auto eq_body = match_prefix_call(value, "eq")) {
        std::size_t i = 0;
        while (i < eq_body->size() && is_space_char((*eq_body)[i])) ++i;
        if (eq_body->size() - i >= 4 && iequals(eq_body->substr(i, 4), "time")) {
            i += 4;
            while (i < eq_body->size() && is_space_char((*eq_body)[i])) ++i;
            if (i < eq_body->size() && (*eq_body)[i] == ',') {
                ++i;
                while (i < eq_body->size() && is_space_char((*eq_body)[i])) ++i;
                std::string_view rest = eq_body->substr(i);
                if (!rest.empty()) {
                    return _strip_outer_parens(_balanced_inner(rest));
                }
            }
        }
    }

    // ^\(?\s*time\s*(?:>=|>)\s*(.+?)\s*\)?$ or ==
    {
        std::size_t i = 0;
        if (i < value.size() && value[i] == '(') ++i;
        while (i < value.size() && is_space_char(value[i])) ++i;
        if (value.size() - i >= 4 && iequals(value.substr(i, 4), "time")) {
            i += 4;
            while (i < value.size() && is_space_char(value[i])) ++i;
            bool matched_op = false;
            if (i + 1 < value.size() &&
                (value.compare(i, 2, ">=") == 0 || value.compare(i, 2, "==") == 0)) {
                i += 2;
                matched_op = true;
            } else if (i < value.size() && value[i] == '>') {
                i += 1;
                matched_op = true;
            }
            if (matched_op) {
                std::string_view rhs = trim_sv(std::string_view(value).substr(i));
                if (!rhs.empty() && rhs != ")") {
                    return _strip_outer_parens(_drop_unmatched_trailing_paren(rhs));
                }
            }
        }
    }

    // ^\(?\s*(.+?)\s*(?:<=|<)\s*time\s*\)?$
    {
        std::size_t start = 0;
        if (start < value.size() && value[start] == '(') ++start;
        while (start < value.size() && is_space_char(value[start])) ++start;

        std::size_t end = value.size();
        while (end > start && is_space_char(value[end - 1])) --end;
        if (end > start && value[end - 1] == ')') --end;
        while (end > start && is_space_char(value[end - 1])) --end;
        if (end - start >= 4 && iequals(std::string_view(value).substr(end - 4, 4), "time")) {
            end -= 4;
            while (end > start && is_space_char(value[end - 1])) --end;
            std::size_t op_pos = end;
            if (end >= start + 2 && std::string_view(value).substr(end - 2, 2) == "<=") {
                op_pos = end - 2;
            } else if (end >= start + 1 && value[end - 1] == '<') {
                op_pos = end - 1;
            }
            if (op_pos < end) {
                std::string_view lhs = trim_sv(std::string_view(value).substr(start, op_pos - start));
                if (!lhs.empty()) {
                    return _strip_outer_parens(_drop_unmatched_trailing_paren(lhs));
                }
            }
        }
    }

    return std::nullopt;
}

std::optional<std::vector<std::string>> _split_call_arguments(std::string_view expression) {
    std::string_view value = trim_sv(expression);
    std::size_t opening = value.find('(');
    if (opening == std::string_view::npos || opening == 0 || value.back() != ')') {
        return std::nullopt;
    }
    if (!iequals(trim_sv(value.substr(0, opening)), "and")) {
        return std::nullopt;
    }
    std::string_view body = value.substr(opening + 1, value.size() - opening - 2);
    auto arguments = _split_arguments(body);
    if (!arguments.has_value() || arguments->size() < 2) {
        return std::nullopt;
    }
    return arguments;
}

std::optional<std::vector<std::string>> _split_arguments(std::string_view expression) {
    std::vector<std::string> parts;
    int depth = 0;
    std::size_t start = 0;
    for (std::size_t i = 0; i < expression.size(); ++i) {
        char c = expression[i];
        if (c == '(') {
            ++depth;
        } else if (c == ')') {
            --depth;
            if (depth < 0) {
                return std::nullopt;
            }
        } else if (c == ',' && depth == 0) {
            std::string part = trim_copy(expression.substr(start, i - start));
            if (part.empty()) {
                return std::nullopt;
            }
            parts.push_back(std::move(part));
            start = i + 1;
        }
    }
    if (depth != 0) {
        return std::nullopt;
    }
    std::string tail = trim_copy(expression.substr(start));
    if (tail.empty()) {
        return std::nullopt;
    }
    parts.push_back(std::move(tail));
    return parts;
}

std::optional<std::pair<std::vector<std::string>, std::vector<std::string>>>
_parse_time_window(std::string_view trigger) {
    auto terms = _split_call_arguments(trigger);
    if (!terms.has_value()) {
        return std::nullopt;
    }
    std::vector<std::string> lower;
    std::vector<std::string> upper;
    for (const auto& term : *terms) {
        auto comparison = _match_comparison_call(term);
        if (!comparison.has_value()) {
            return std::nullopt;
        }
        auto parts = _split_arguments(comparison->second);
        if (!parts.has_value() || parts->size() != 2) {
            return std::nullopt;
        }
        std::string left = _strip_outer_parens((*parts)[0]);
        std::string right = _strip_outer_parens((*parts)[1]);
        std::string left_l = ascii_lower(left);
        std::string right_l = ascii_lower(right);
        const std::string& op = comparison->first;
        if (left_l == "time" && right_l.find("time") == std::string::npos) {
            if (op == "geq" || op == "gt") lower.push_back(std::move(right));
            else upper.push_back(std::move(right));
        } else if (right_l == "time" && left_l.find("time") == std::string::npos) {
            if (op == "leq" || op == "lt") lower.push_back(std::move(left));
            else upper.push_back(std::move(left));
        } else {
            return std::nullopt;
        }
    }
    if (lower.empty()) {
        return std::nullopt;
    }
    return std::make_pair(std::move(lower), std::move(upper));
}

std::optional<std::tuple<std::vector<std::string>, std::vector<std::string>, bool>>
_parse_gated_time_window(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& fold_static) {
    auto terms = _split_call_arguments(trigger);
    if (!terms.has_value()) {
        return std::nullopt;
    }
    std::vector<std::string> lower;
    std::vector<std::string> upper;
    for (const auto& term : *terms) {
        auto comparison = _match_comparison_call(term);
        if (!comparison.has_value()) {
            auto value = fold_static(term);
            if (!value.has_value()) {
                return std::nullopt;
            }
            if (*value == 0.0) {
                return std::make_tuple(std::vector<std::string>{}, std::vector<std::string>{}, false);
            }
            continue;
        }
        auto parts = _split_arguments(comparison->second);
        if (!parts.has_value() || parts->size() != 2) {
            return std::nullopt;
        }
        std::string left = _strip_outer_parens((*parts)[0]);
        std::string right = _strip_outer_parens((*parts)[1]);
        std::string left_l = ascii_lower(left);
        std::string right_l = ascii_lower(right);
        const std::string& op = comparison->first;
        if (left_l == "time" && right_l.find("time") == std::string::npos) {
            if (op == "geq" || op == "gt") lower.push_back(std::move(right));
            else upper.push_back(std::move(right));
        } else if (right_l == "time" && left_l.find("time") == std::string::npos) {
            if (op == "leq" || op == "lt") lower.push_back(std::move(left));
            else upper.push_back(std::move(left));
        } else {
            auto value = fold_static(term);
            if (!value.has_value()) {
                return std::nullopt;
            }
            if (*value == 0.0) {
                return std::make_tuple(std::vector<std::string>{}, std::vector<std::string>{}, false);
            }
        }
    }
    if (lower.empty()) {
        return std::nullopt;
    }
    return std::make_tuple(std::move(lower), std::move(upper), true);
}

std::optional<std::pair<std::string, std::string>>
_parse_scaled_time_threshold(std::string_view trigger) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value() ||
        (comparison->first != "gt" && comparison->first != "geq")) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string lhs = trim_copy((*arguments)[0]);
    std::string inner = lhs;
    if (inner.size() >= 2 && inner.front() == '(' && inner.back() == ')') {
        inner = trim_copy(std::string_view(inner).substr(1, inner.size() - 2));
    }
    if (inner.size() < 6 || !iequals(std::string_view(inner).substr(0, 4), "time")) {
        return std::nullopt;
    }
    std::size_t pos = 4;
    while (pos < inner.size() && is_space_char(inner[pos])) ++pos;
    if (pos >= inner.size() || inner[pos] != '/') {
        return std::nullopt;
    }
    ++pos;
    while (pos < inner.size() && is_space_char(inner[pos])) ++pos;
    std::string_view scale_sv = trim_sv(std::string_view(inner).substr(pos));
    if (!is_sbml_sid_token(scale_sv)) {
        return std::nullopt;
    }
    std::string scale_identifier(scale_sv);
    std::string threshold = _strip_outer_parens((*arguments)[1]);
    return std::make_pair("(" + threshold + ") * (" + scale_identifier + ")",
                          std::move(scale_identifier));
}

std::optional<std::pair<std::string, std::string>>
_match_equality_call(std::string_view expression) {
    std::string_view trimmed = trim_sv(expression);
    if (trimmed.empty() || trimmed.back() != ')') {
        return std::nullopt;
    }
    std::size_t i = 0;
    while (i < trimmed.size() && is_ident_start(trimmed[0]) && is_word_char(trimmed[i])) {
        ++i;
    }
    auto alias = _equality_alias(trimmed.substr(0, i));
    if (!alias.has_value()) {
        return std::nullopt;
    }
    while (i < trimmed.size() && is_space_char(trimmed[i])) {
        ++i;
    }
    if (i >= trimmed.size() || trimmed[i] != '(') {
        return std::nullopt;
    }
    return std::make_pair(std::string(*alias),
                          std::string(trimmed.substr(i + 1, trimmed.size() - i - 2)));
}

std::optional<std::pair<std::string, std::string>>
_match_comparison_call(std::string_view expression) {
    std::string_view trimmed = trim_sv(expression);
    if (trimmed.empty() || trimmed.back() != ')') {
        return std::nullopt;
    }
    std::size_t i = 0;
    while (i < trimmed.size() && is_ident_start(trimmed[0]) && is_word_char(trimmed[i])) {
        ++i;
    }
    auto alias = _comparison_alias(trimmed.substr(0, i));
    if (!alias.has_value()) {
        return std::nullopt;
    }
    while (i < trimmed.size() && is_space_char(trimmed[i])) {
        ++i;
    }
    if (i >= trimmed.size() || trimmed[i] != '(') {
        return std::nullopt;
    }
    return std::make_pair(std::string(*alias),
                          std::string(trimmed.substr(i + 1, trimmed.size() - i - 2)));
}

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_affine_state_threshold(std::string_view trigger) {
    std::string value = trim_copy(trigger);
    auto comparison = _match_comparison_call(value);
    if (!comparison.has_value()) {
        auto conjunction = _split_call_arguments(value);
        if (conjunction.has_value()) {
            std::vector<std::string> dynamic_terms;
            for (const auto& term : *conjunction) {
                auto static_val = fold_numeric(
                    term, [](const std::string&) { return std::optional<double>{}; });
                if (!static_val.has_value()) {
                    dynamic_terms.push_back(term);
                } else if (*static_val == 0.0) {
                    return std::nullopt;
                }
            }
            if (dynamic_terms.size() == 1) {
                return _parse_affine_state_threshold(dynamic_terms[0]);
            }
        }
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);
    if (is_sbml_sid_token(left)) {
        return std::make_tuple(std::move(left), comparison->first, std::move(right));
    }
    if (is_sbml_sid_token(right)) {
        auto rev = _reversed_comparison_operator(comparison->first);
        if (!rev.has_value()) return std::nullopt;
        return std::make_tuple(std::move(right), std::string(*rev), std::move(left));
    }
    return std::nullopt;
}

std::optional<std::string> _unspellable_state_id(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& fold_threshold) {
    auto comparison = _match_comparison_call(trim_sv(trigger));
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);
    for (const auto& [state_side, threshold_side] :
         {std::make_pair(left, right), std::make_pair(right, left)}) {
        if (is_sbml_sid_token(state_side) || !is_sbml_id_token(state_side)) {
            continue;
        }
        if (fold_threshold(threshold_side).has_value()) {
            return state_side;
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Sinusoidal, Cosh, and Static Parameter Event System Expanders
// ---------------------------------------------------------------------------

std::vector<SBMLEvent> expand_sinusoidal_assignment_rule_events(
    const std::vector<SBMLEvent>& events,
    const std::vector<SBMLRule>& rules,
    double t_end,
    const std::function<std::optional<double>(const std::string&)>& resolve_constant,
    const std::function<std::string(const std::string&)>& expand_functions) {
    auto constant_of = [&](const MathExprPtr& node) -> std::optional<double> {
        if (!node) return std::nullopt;
        std::string text = unparse_math_expr(node);
        auto val = fold_numeric(text, resolve_constant);
        return (val.has_value() && std::isfinite(*val)) ? val : std::nullopt;
    };

    std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> time_affine =
        [&](const MathExprPtr& node) -> std::optional<std::pair<double, double>> {
        if (!node) return std::nullopt;
        if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
            return iequals(sym->name, "time")
                       ? std::optional<std::pair<double, double>>({0.0, 1.0})
                       : std::nullopt;
        }
        if (const auto* num = std::get_if<NumberExpr>(&node->node)) {
            return std::isfinite(num->value)
                       ? std::optional<std::pair<double, double>>({num->value, 0.0})
                       : std::nullopt;
        }
        if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
            if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) {
                return std::nullopt;
            }
            auto inner = time_affine(un->operand);
            if (!inner.has_value()) return std::nullopt;
            double scale = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
            return std::make_pair(inner->first * scale, inner->second * scale);
        }
        if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
            auto left = time_affine(bin->left);
            auto right = time_affine(bin->right);
            if (!left.has_value() || !right.has_value()) return std::nullopt;
            if (bin->op == BinOpKind::Add) {
                return std::make_pair(left->first + right->first, left->second + right->second);
            }
            if (bin->op == BinOpKind::Sub) {
                return std::make_pair(left->first - right->first, left->second - right->second);
            }
            if (bin->op == BinOpKind::Mul) {
                if (left->second != 0.0 && right->second != 0.0) return std::nullopt;
                return std::make_pair(left->first * right->first,
                                      left->first * right->second + left->second * right->first);
            }
            if (bin->op == BinOpKind::Div && right->second == 0.0 && right->first != 0.0) {
                return std::make_pair(left->first / right->first, left->second / right->first);
            }
        }
        if (!contains_time_symbol_ci(node)) {
            auto val = constant_of(node);
            if (val.has_value()) {
                return std::make_pair(*val, 0.0);
            }
        }
        return std::nullopt;
    };

    std::unordered_map<std::string, const SBMLRule*> rule_by_variable;
    for (const auto& rule : rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            rule_by_variable[standardize_name(*rule.variable)] = &rule;
        }
    }

    std::vector<SBMLEvent> output;
    for (const auto& event : events) {
        auto parsed_trigger = _parse_affine_state_threshold(event.trigger);
        if (!parsed_trigger.has_value()) {
            output.push_back(event);
            continue;
        }
        const auto& identifier = std::get<0>(*parsed_trigger);
        const auto& op = std::get<1>(*parsed_trigger);
        const auto& threshold_expr = std::get<2>(*parsed_trigger);
        auto rule_it = rule_by_variable.find(standardize_name(identifier));
        if (rule_it == rule_by_variable.end() ||
            (op != "gt" && op != "geq" && op != "lt" && op != "leq")) {
            output.push_back(event);
            continue;
        }
        if (event.delay.has_value() && !event.delay->empty() &&
            event.trigger_persistent == false) {
            output.push_back(event);
            continue;
        }
        auto threshold = fold_numeric(expand_functions(threshold_expr), resolve_constant);
        if (!threshold.has_value() || !std::isfinite(*threshold) || std::abs(*threshold) > 1.0) {
            output.push_back(event);
            continue;
        }
        std::string formula = expand_functions(rule_it->second->math);
        auto expression = parse_math_expr(formula);
        if (!expression) {
            output.push_back(event);
            continue;
        }
        const auto* call = std::get_if<CallExpr>(&expression->node);
        if (!call || call->args.size() != 3 ||
            (!iequals(call->func, "piecewise") && !iequals(call->func, "if") &&
             !iequals(call->func, "sbml_if"))) {
            output.push_back(event);
            continue;
        }
        MathExprPtr condition;
        MathExprPtr sine;
        MathExprPtr fallback;
        if (iequals(call->func, "if") || iequals(call->func, "sbml_if")) {
            condition = call->args[0];
            sine = call->args[1];
            fallback = call->args[2];
        } else {
            sine = call->args[0];
            condition = call->args[1];
            fallback = call->args[2];
        }

        std::string cond_op;
        MathExprPtr cond_var;
        MathExprPtr cond_cutoff;
        if (const auto* cond_call = std::get_if<CallExpr>(&condition->node)) {
            if ((iequals(cond_call->func, "lt") || iequals(cond_call->func, "leq")) &&
                cond_call->args.size() == 2) {
                if (const auto* sym = std::get_if<SymbolExpr>(&cond_call->args[0]->node);
                    sym && iequals(sym->name, "time")) {
                    cond_op = ascii_lower(cond_call->func);
                    cond_var = cond_call->args[0];
                    cond_cutoff = cond_call->args[1];
                }
            }
        } else if (const auto* cond_cmp = std::get_if<CompareExpr>(&condition->node)) {
            if (cond_cmp->ops.size() == 1 && cond_cmp->operands.size() == 2 &&
                (cond_cmp->ops[0] == CmpOpKind::Lt || cond_cmp->ops[0] == CmpOpKind::Le)) {
                if (const auto* sym = std::get_if<SymbolExpr>(&cond_cmp->operands[0]->node);
                    sym && iequals(sym->name, "time")) {
                    cond_op = (cond_cmp->ops[0] == CmpOpKind::Le) ? "leq" : "lt";
                    cond_var = cond_cmp->operands[0];
                    cond_cutoff = cond_cmp->operands[1];
                }
            }
        }

        const auto* sine_call = std::get_if<CallExpr>(&sine->node);
        if (!sine_call || !iequals(sine_call->func, "sin") || sine_call->args.size() != 1 ||
            (cond_op != "lt" && cond_op != "leq") || !cond_var || !cond_cutoff) {
            output.push_back(event);
            continue;
        }
        auto coefficients = time_affine(sine_call->args[0]);
        auto cutoff = constant_of(cond_cutoff);
        auto fallback_value = constant_of(fallback);
        if (!coefficients.has_value() || !cutoff.has_value() || !fallback_value.has_value() ||
            coefficients->second == 0.0 || t_end <= 0.0) {
            output.push_back(event);
            continue;
        }

        double phase = coefficients->first;
        double omega = coefficients->second;
        double scan_end = std::min(t_end, *cutoff);
        double asin_threshold = std::asin(*threshold);
        std::array<double, 2> families{asin_threshold, std::numbers::pi - asin_threshold};
        double y_end = phase + omega * scan_end;
        double y_min = std::min(phase, y_end);
        double y_max = std::max(phase, y_end);
        std::vector<double> roots;
        bool ambiguous_boundary = false;
        constexpr double period = 2.0 * std::numbers::pi;

        auto trigger_true = [&](double val) -> bool {
            if (op == "gt") return val > *threshold;
            if (op == "geq") return val >= *threshold;
            if (op == "lt") return val < *threshold;
            return val <= *threshold;
        };

        for (double base : families) {
            long long first = static_cast<long long>(std::floor((y_min - base) / period)) - 1;
            long long last = static_cast<long long>(std::ceil((y_max - base) / period)) + 1;
            if (last - first > 100000) {
                roots.clear();
                break;
            }
            for (long long cycle = first; cycle <= last; ++cycle) {
                double time_val = (base + static_cast<double>(cycle) * period - phase) / omega;
                if (time_val < -1e-12 || time_val > scan_end + 1e-12) {
                    continue;
                }
                if (std::abs(time_val - *cutoff) <= 1e-12) {
                    ambiguous_boundary = true;
                    continue;
                }
                double delta = std::min(1e-6 / std::abs(omega), 1e-5);
                double left_time = std::max(0.0, time_val - delta);
                double right_time = std::min(scan_end, time_val + delta);
                bool left_truth = trigger_true(std::sin(phase + omega * left_time));
                bool right_truth = trigger_true(std::sin(phase + omega * right_time));
                if (time_val <= 1e-12) {
                    left_truth = event.trigger_initial_value.value_or(false);
                }
                if (!left_truth && right_truth) {
                    roots.push_back(std::max(0.0, time_val));
                }
            }
        }

        double boundary_time = *cutoff;
        if (boundary_time <= t_end && boundary_time > 0.0) {
            double delta = std::min(1e-6 / std::abs(omega), 1e-5);
            bool before = trigger_true(std::sin(phase + omega * (boundary_time - delta)));
            bool after = trigger_true(*fallback_value);
            if (!before && after) {
                roots.push_back(boundary_time);
            }
        }
        if (ambiguous_boundary || roots.empty()) {
            output.push_back(event);
            continue;
        }
        for (double& r : roots) {
            r = std::round(r * 1e14) / 1e14;
            if (r == 0.0) r = 0.0; // normalize -0.0
        }
        std::sort(roots.begin(), roots.end());
        roots.erase(std::unique(roots.begin(), roots.end()), roots.end());

        for (std::size_t idx = 0; idx < roots.size(); ++idx) {
            SBMLEvent copy = event;
            copy.id = event.id + "__sine_edge_" + std::to_string(idx + 1);
            copy.trigger = "geq(time, " + _format_number(roots[idx]) + ")";
            copy.trigger_initial_value = false;
            output.push_back(std::move(copy));
        }
    }
    return output;
}

std::vector<SBMLEvent> expand_cosh_assignment_rule_events(
    const std::vector<SBMLEvent>& events,
    const std::vector<SBMLRule>& rules,
    const std::function<std::optional<double>(const std::string&)>& resolve_constant,
    const std::function<std::string(const std::string&)>& expand_functions) {
    auto is_cosh_time = [](const MathExprPtr& expr) -> bool {
        if (!expr) return false;
        const auto* call = std::get_if<CallExpr>(&expr->node);
        if (!call || !iequals(call->func, "cosh") || call->args.size() != 1) {
            return false;
        }
        const auto* sym = std::get_if<SymbolExpr>(&call->args[0]->node);
        return sym != nullptr && iequals(sym->name, "time");
    };

    std::unordered_map<std::string, const SBMLRule*> rules_by_variable;
    for (const auto& rule : rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            rules_by_variable[standardize_name(*rule.variable)] = &rule;
        }
    }

    std::vector<SBMLEvent> output;
    for (const auto& event : events) {
        std::string trig_str = trim_copy(event.trigger);
        auto terms_opt = _split_call_arguments(trig_str);
        std::vector<std::string> terms;
        if (terms_opt.has_value()) {
            terms = std::move(*terms_opt);
        } else {
            terms.push_back(trig_str);
        }
        if (terms.size() != 1 && terms.size() != 2) {
            output.push_back(event);
            continue;
        }

        std::vector<std::pair<std::string, double>> parsed;
        bool unsupported = false;
        for (const auto& term : terms) {
            auto comparison = _match_comparison_call(term);
            if (!comparison.has_value()) {
                unsupported = true;
                break;
            }
            auto arguments = _split_arguments(comparison->second);
            if (!arguments.has_value() || arguments->size() != 2) {
                unsupported = true;
                break;
            }
            std::string left = _strip_outer_parens((*arguments)[0]);
            std::string right = _strip_outer_parens((*arguments)[1]);
            std::string op = comparison->first;
            auto left_node = parse_math_expr(expand_functions(left));
            std::string threshold_expr;
            if (is_cosh_time(left_node)) {
                threshold_expr = right;
            } else {
                auto right_node = parse_math_expr(expand_functions(right));
                if (!is_cosh_time(right_node)) {
                    unsupported = true;
                    break;
                }
                threshold_expr = left;
                auto rev = _reversed_comparison_operator(op);
                if (!rev.has_value()) {
                    unsupported = true;
                    break;
                }
                op = std::string(*rev);
            }
            auto threshold = fold_numeric(expand_functions(threshold_expr), resolve_constant);
            if (!threshold.has_value() || !std::isfinite(*threshold)) {
                unsupported = true;
                break;
            }
            parsed.emplace_back(std::move(op), *threshold);
        }

        if (unsupported || parsed.size() != terms.size()) {
            output.push_back(event);
            continue;
        }
        const SBMLRule* matching_rule = nullptr;
        for (const auto& [_, candidate] : rules_by_variable) {
            auto rule_expr = parse_math_expr(expand_functions(candidate->math));
            if (is_cosh_time(rule_expr)) {
                matching_rule = candidate;
                break;
            }
        }
        if (!matching_rule) {
            output.push_back(event);
            continue;
        }

        if (parsed.size() == 1) {
            const auto& [op, threshold] = parsed[0];
            if (op != "gt" && op != "geq") {
                output.push_back(event);
                continue;
            }
            double trigger_time = (threshold < 1.0) ? 0.0 : std::acosh(threshold);
            SBMLEvent copy = event;
            copy.trigger = "geq(time, " + _format_number(trigger_time) + ")";
            output.push_back(std::move(copy));
            continue;
        }

        const std::pair<std::string, double>* lower = nullptr;
        const std::pair<std::string, double>* upper = nullptr;
        for (const auto& item : parsed) {
            if (!lower && (item.first == "gt" || item.first == "geq")) {
                lower = &item;
            }
            if (!upper && (item.first == "lt" || item.first == "leq")) {
                upper = &item;
            }
        }
        if (!lower || !upper || lower->second <= 1.0 || upper->second <= lower->second) {
            output.push_back(event);
            continue;
        }
        double lower_time = std::acosh(lower->second);
        double upper_time = std::acosh(upper->second);
        std::string lower_op = (lower->first == "geq") ? "geq" : "gt";
        std::string upper_op = (upper->first == "leq") ? "leq" : "lt";
        SBMLEvent copy = event;
        copy.trigger = "and(" + lower_op + "(time, " + _format_number(lower_time) + "), " +
                       upper_op + "(time, " + _format_number(upper_time) + "))";
        output.push_back(std::move(copy));
    }
    return output;
}

namespace {

struct StaticEventTimeEdge {
    std::optional<std::string> offset;
    double threshold = 0.0;
};

struct StaticEventStateEdge {
    std::string identifier;
    std::string op;
    double threshold = 0.0;
};

struct StaticEventPendingRecord {
    std::size_t index = 0;
    double due = 0.0;
    std::unordered_map<std::string, double> snapshot;
    double trigger_time = 0.0;
    bool active = true;
    int sequence = 0;
};

struct StaticEventEvalContext {
    const std::unordered_map<std::string, double>& initial_values;
    const std::unordered_map<std::string, double>& affine_rates;
    const std::function<std::string(const std::string&)>& expand_functions;
};

std::optional<double> static_event_resolve_state(
    const StaticEventEvalContext& ctx,
    const std::string& identifier,
    const std::unordered_map<std::string, double>& state,
    double time_value) {
    if (iequals(identifier, "pi")) {
        return std::numbers::pi;
    }
    if (iequals(identifier, "exponentiale")) {
        return std::numbers::e;
    }
    std::string normalized = standardize_name(identifier);
    auto ar_it = ctx.affine_rates.find(normalized);
    if (ar_it != ctx.affine_rates.end()) {
        double val = ctx.initial_values.at(normalized) + ar_it->second * time_value;
        return std::isfinite(val) ? std::optional<double>(val) : std::nullopt;
    }
    auto st_it = state.find(normalized);
    if (st_it != state.end()) {
        return st_it->second;
    }
    return std::nullopt;
}

MathExprPtr static_event_rewrite_node(
    const StaticEventEvalContext& ctx,
    const MathExprPtr& node,
    const std::unordered_map<std::string, double>& state,
    double current_time);

std::optional<bool> static_event_condition_value(
    const StaticEventEvalContext& ctx,
    const MathExprPtr& node,
    const std::unordered_map<std::string, double>& state,
    double current_time) {
    if (!node) return std::nullopt;
    const auto* cmp = std::get_if<CompareExpr>(&node->node);
    if (!cmp || cmp->ops.size() != 1 || cmp->operands.size() != 2) {
        return std::nullopt;
    }
    auto state_resolver = [&](const std::string& name) {
        return static_event_resolve_state(ctx, name, state, current_time);
    };
    auto l_node = static_event_rewrite_node(ctx, cmp->operands[0], state, current_time);
    auto r_node = static_event_rewrite_node(ctx, cmp->operands[1], state, current_time);
    auto left = fold_numeric(unparse_math_expr(l_node), state_resolver);
    auto right = fold_numeric(unparse_math_expr(r_node), state_resolver);
    if (!left.has_value() || !right.has_value()) {
        return std::nullopt;
    }
    switch (cmp->ops[0]) {
        case CmpOpKind::Eq: return *left == *right;
        case CmpOpKind::Ne: return *left != *right;
        case CmpOpKind::Lt: return *left < *right;
        case CmpOpKind::Le: return *left <= *right;
        case CmpOpKind::Gt: return *left > *right;
        case CmpOpKind::Ge: return *left >= *right;
    }
    return std::nullopt;
}

MathExprPtr static_event_rewrite_node(
    const StaticEventEvalContext& ctx,
    const MathExprPtr& node,
    const std::unordered_map<std::string, double>& state,
    double current_time) {
    if (!node) return nullptr;
    if (const auto* call = std::get_if<CallExpr>(&node->node)) {
        if ((iequals(call->func, "if") || iequals(call->func, "_event_if")) &&
            call->args.size() == 3) {
            auto cond = static_event_condition_value(ctx, call->args[0], state, current_time);
            if (cond.has_value()) {
                return static_event_rewrite_node(
                    ctx, *cond ? call->args[1] : call->args[2], state, current_time);
            }
        }
        if (iequals(call->func, "rateof") && call->args.size() == 1) {
            if (const auto* sym = std::get_if<SymbolExpr>(&call->args[0]->node)) {
                auto ar_it = ctx.affine_rates.find(standardize_name(sym->name));
                if (ar_it != ctx.affine_rates.end()) {
                    return make_number(ar_it->second);
                }
            }
        }
        if (iequals(call->func, "delay") && call->args.size() == 2) {
            if (const auto* sym = std::get_if<SymbolExpr>(&call->args[0]->node)) {
                std::string ident = standardize_name(sym->name);
                auto ar_it = ctx.affine_rates.find(ident);
                if (ar_it != ctx.affine_rates.end()) {
                    auto dur_node =
                        static_event_rewrite_node(ctx, call->args[1], state, current_time);
                    std::string dur_expr = unparse_math_expr(dur_node);
                    auto state_resolver = [&](const std::string& name) {
                        return static_event_resolve_state(ctx, name, state, current_time);
                    };
                    auto dur = fold_numeric(dur_expr, state_resolver);
                    if (dur.has_value() && std::isfinite(*dur) && *dur >= 0.0) {
                        double query_time = current_time - *dur;
                        double val = ctx.initial_values.at(ident) +
                                     ar_it->second * std::max(0.0, query_time);
                        if (std::isfinite(val)) {
                            return make_number(val);
                        }
                    }
                }
            }
        }
        std::vector<MathExprPtr> args;
        args.reserve(call->args.size());
        for (const auto& a : call->args) {
            args.push_back(static_event_rewrite_node(ctx, a, state, current_time));
        }
        return make_call(call->func, std::move(args));
    }
    if (std::holds_alternative<NumberExpr>(node->node) ||
        std::holds_alternative<SymbolExpr>(node->node)) {
        return node;
    }
    if (const auto* u = std::get_if<UnaryOpExpr>(&node->node)) {
        return make_unary(u->op, static_event_rewrite_node(ctx, u->operand, state, current_time));
    }
    if (const auto* b = std::get_if<BinOpExpr>(&node->node)) {
        return make_binop(
            b->op,
            static_event_rewrite_node(ctx, b->left, state, current_time),
            static_event_rewrite_node(ctx, b->right, state, current_time));
    }
    if (const auto* cmp = std::get_if<CompareExpr>(&node->node)) {
        std::vector<MathExprPtr> ops;
        ops.reserve(cmp->operands.size());
        for (const auto& o : cmp->operands) {
            ops.push_back(static_event_rewrite_node(ctx, o, state, current_time));
        }
        return make_compare(cmp->ops, std::move(ops));
    }
    if (const auto* bl = std::get_if<BoolOpExpr>(&node->node)) {
        std::vector<MathExprPtr> vals;
        vals.reserve(bl->values.size());
        for (const auto& v : bl->values) {
            vals.push_back(static_event_rewrite_node(ctx, v, state, current_time));
        }
        return make_boolop(bl->op, std::move(vals));
    }
    const auto& ie = std::get<IfExpr>(node->node);
    return make_if_expr(
        static_event_rewrite_node(ctx, ie.test, state, current_time),
        static_event_rewrite_node(ctx, ie.body, state, current_time),
        static_event_rewrite_node(ctx, ie.orelse, state, current_time));
}

std::optional<double> static_event_evaluate(
    const StaticEventEvalContext& ctx,
    std::string_view expression,
    const std::unordered_map<std::string, double>& state,
    double current_time) {
    std::string expanded = ctx.expand_functions(std::string(expression));
    expanded = replace_word_ci(expanded, "time", _format_number(current_time));
    std::string source = expanded;
    auto tree = parse_math_expr(expanded);
    if (!tree) {
        return std::nullopt;
    }
    auto rewritten_tree = static_event_rewrite_node(ctx, tree, state, current_time);
    std::string rewritten = unparse_math_expr(rewritten_tree);
    if (!_preserves_hyphenated_ids(source, rewritten)) {
        return std::nullopt;
    }
    auto state_resolver = [&](const std::string& name) {
        return static_event_resolve_state(ctx, name, state, current_time);
    };
    auto val = fold_numeric(rewritten, state_resolver);
    return (val.has_value() && std::isfinite(*val)) ? val : std::nullopt;
}

std::optional<StaticEventTimeEdge> static_event_parse_time_edge(
    const StaticEventEvalContext& ctx,
    const std::unordered_map<std::string, std::string>& parameter_names,
    const std::unordered_map<std::string, double>& values,
    std::string_view trigger) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);
    std::string time_expr;
    std::string threshold_expr;
    if (comparison->first == "gt" || comparison->first == "geq") {
        time_expr = std::move(left);
        threshold_expr = std::move(right);
    } else {
        threshold_expr = std::move(left);
        time_expr = std::move(right);
    }
    std::optional<std::string> offset;
    if (!iequals(time_expr, "time")) {
        if (time_expr.size() < 6 || !iequals(std::string_view(time_expr).substr(0, 4), "time")) {
            return std::nullopt;
        }
        std::size_t pos = 4;
        while (pos < time_expr.size() && is_space_char(time_expr[pos])) ++pos;
        if (pos >= time_expr.size() || time_expr[pos] != '-') {
            return std::nullopt;
        }
        ++pos;
        while (pos < time_expr.size() && is_space_char(time_expr[pos])) ++pos;
        std::string_view ident_sv = std::string_view(time_expr).substr(pos);
        if (!is_sbml_sid_token(ident_sv)) {
            return std::nullopt;
        }
        std::string off = standardize_name(ident_sv);
        if (parameter_names.count(off) == 0) {
            return std::nullopt;
        }
        offset = std::move(off);
    }
    for (const auto& m : find_sid_tokens(threshold_expr)) {
        if (!iequals(m.text, "pi") && !iequals(m.text, "exponentiale")) {
            return std::nullopt;
        }
    }
    auto threshold = static_event_evaluate(ctx, threshold_expr, values, 0.0);
    if (!threshold.has_value() || *threshold < 0.0) {
        return std::nullopt;
    }
    return StaticEventTimeEdge{std::move(offset), *threshold};
}

std::optional<StaticEventStateEdge> static_event_parse_affine_state_edge(
    const StaticEventEvalContext& ctx,
    const std::unordered_map<std::string, double>& values,
    std::string_view trigger) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string op = comparison->first;
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);
    std::string identifier;
    std::string threshold_expr;
    if (is_sbml_sid_token(left)) {
        std::string cand = standardize_name(left);
        if (ctx.affine_rates.count(cand) > 0) {
            identifier = std::move(cand);
            threshold_expr = right;
        }
    }
    if (identifier.empty() && is_sbml_sid_token(right)) {
        std::string cand = standardize_name(right);
        if (ctx.affine_rates.count(cand) > 0) {
            identifier = std::move(cand);
            threshold_expr = left;
            auto rev = _reversed_comparison_operator(op);
            if (!rev.has_value()) return std::nullopt;
            op = std::string(*rev);
        }
    }
    if (identifier.empty()) {
        return std::nullopt;
    }
    for (const auto& m : find_sid_tokens(threshold_expr)) {
        if (!iequals(m.text, "pi") && !iequals(m.text, "exponentiale")) {
            return std::nullopt;
        }
    }
    auto threshold = static_event_evaluate(ctx, threshold_expr, values, 0.0);
    double slope = ctx.affine_rates.at(identifier);
    bool rising = ((op == "gt" || op == "geq") && slope > 0.0) ||
                  ((op == "lt" || op == "leq") && slope < 0.0);
    if (!threshold.has_value() || !rising) {
        return std::nullopt;
    }
    return StaticEventStateEdge{std::move(identifier), std::move(op), *threshold};
}

bool static_event_records_independent(
    const StaticEventEvalContext& ctx,
    const std::vector<SBMLEvent>& active_events,
    const std::vector<std::string>& triggers,
    const std::vector<std::vector<std::pair<std::string, std::string>>>& targets,
    const std::unordered_map<std::string, double>& values,
    double next_time,
    const std::vector<StaticEventPendingRecord>& records) {
    for (const auto& left_record : records) {
        std::size_t left_index = left_record.index;
        const auto& left_event = active_events[left_index];
        std::set<std::string> left_targets;
        std::unordered_map<std::string, std::string> left_expr_map;
        std::set<std::string> left_assignment_reads;
        for (const auto& item : targets[left_index]) {
            left_targets.insert(item.first);
            left_expr_map[item.first] = item.second;
            for (const auto& m : find_sid_tokens(item.second)) {
                left_assignment_reads.insert(standardize_name(m.text));
            }
        }
        for (const auto& right_record : records) {
            if (right_record.sequence == left_record.sequence ||
                right_record.index == left_index) {
                continue;
            }
            std::size_t right_index = right_record.index;
            const auto& right_event = active_events[right_index];
            std::set<std::string> right_targets;
            std::unordered_map<std::string, std::string> right_expr_map;
            for (const auto& item : targets[right_index]) {
                right_targets.insert(item.first);
                right_expr_map[item.first] = item.second;
            }
            for (const auto& shared : left_targets) {
                if (right_targets.count(shared) == 0) {
                    continue;
                }
                bool l_trig = left_event.use_values_from_trigger_time;
                bool r_trig = right_event.use_values_from_trigger_time;
                auto l_val = static_event_evaluate(
                    ctx,
                    left_expr_map.at(shared),
                    l_trig ? left_record.snapshot : values,
                    l_trig ? left_record.trigger_time : next_time);
                auto r_val = static_event_evaluate(
                    ctx,
                    right_expr_map.at(shared),
                    r_trig ? right_record.snapshot : values,
                    r_trig ? right_record.trigger_time : next_time);
                if (!l_val.has_value() || !r_val.has_value() || *l_val != *r_val) {
                    return false;
                }
            }
            if (right_event.trigger_persistent == false) {
                for (const auto& m : find_sid_tokens(triggers[right_index])) {
                    if (left_targets.count(standardize_name(m.text)) > 0) {
                        return false;
                    }
                }
            }
            if (right_event.priority.has_value() && !right_event.priority->empty()) {
                for (const auto& m : find_sid_tokens(*right_event.priority)) {
                    if (left_targets.count(standardize_name(m.text)) > 0) {
                        return false;
                    }
                }
            }
            if (!left_event.use_values_from_trigger_time) {
                for (const auto& rd : left_assignment_reads) {
                    if (right_targets.count(rd) > 0) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

std::optional<std::vector<SBMLEvent>> expand_static_parameter_event_system(
    const std::vector<SBMLEvent>& events,
    double t_end,
    const std::vector<std::string>& parameter_ids,
    const std::function<std::optional<double>(const std::string&)>& resolve_initial,
    const std::unordered_map<std::string, double>& affine_rate_parameters,
    const std::function<std::string(const std::string&)>& expand_functions) {
    if (!std::isfinite(t_end) || t_end < 0.0) {
        return std::nullopt;
    }
    std::vector<SBMLEvent> active_events;
    for (const auto& e : events) {
        if (!trim_sv(e.trigger).empty()) {
            active_events.push_back(e);
        }
    }
    if (active_events.empty()) {
        return std::vector<SBMLEvent>{};
    }

    std::unordered_map<std::string, std::string> parameter_names;
    for (const auto& name : parameter_ids) {
        parameter_names[standardize_name(name)] = name;
    }
    if (parameter_names.size() != parameter_ids.size()) {
        return std::nullopt;
    }

    std::unordered_map<std::string, double> affine_rates;
    for (const auto& entry : affine_rate_parameters) {
        std::string norm = standardize_name(entry.first);
        if (parameter_names.count(norm) == 0 || !std::isfinite(entry.second)) {
            return std::nullopt;
        }
        affine_rates[norm] = entry.second;
    }

    std::unordered_map<std::string, double> values;
    for (const auto& entry : parameter_names) {
        auto initial = resolve_initial(entry.second);
        if (!initial.has_value() || !std::isfinite(*initial)) {
            return std::nullopt;
        }
        values[entry.first] = *initial;
    }
    const std::unordered_map<std::string, double> initial_values = values;
    const StaticEventEvalContext eval_ctx{initial_values, affine_rates, expand_functions};

    std::vector<std::string> triggers;
    std::vector<std::optional<StaticEventTimeEdge>> time_edges;
    std::vector<std::optional<StaticEventStateEdge>> state_edges;
    std::vector<std::optional<std::string>> delay_expressions;
    std::vector<std::vector<std::pair<std::string, std::string>>> targets;

    for (const auto& event : active_events) {
        std::string trigger = expand_functions(event.trigger);
        bool has_time = contains_word_ci(trigger, "time");
        std::optional<StaticEventTimeEdge> time_edge =
            has_time ? static_event_parse_time_edge(eval_ctx, parameter_names, values, trigger)
                     : std::nullopt;
        if (has_time && !time_edge.has_value()) {
            return std::nullopt;
        }
        bool has_rate_sym = false;
        for (const auto& entry : affine_rates) {
            if (contains_word_ci(trigger, entry.first)) {
                has_rate_sym = true;
                break;
            }
        }
        std::optional<StaticEventStateEdge> state_edge =
            has_rate_sym ? static_event_parse_affine_state_edge(eval_ctx, values, trigger)
                         : std::nullopt;
        if (has_rate_sym && !state_edge.has_value()) {
            return std::nullopt;
        }
        if (trigger.empty()) {
            return std::nullopt;
        }
        for (const auto& m : find_sid_tokens(trigger)) {
            if (iequals(m.text, "pi") || iequals(m.text, "exponentiale") ||
                iequals(m.text, "time")) {
                continue;
            }
            if (is_followed_by_lparen(trigger, m.end)) {
                continue;
            }
            if (parameter_names.count(standardize_name(m.text)) == 0) {
                return std::nullopt;
            }
        }
        if (!static_event_evaluate(eval_ctx, trigger, values, 0.0).has_value()) {
            return std::nullopt;
        }
        std::optional<std::string> delay_expr;
        if (event.delay.has_value() && !event.delay->empty()) {
            delay_expr = expand_functions(*event.delay);
        }
        std::vector<std::pair<std::string, std::string>> event_targets;
        for (const auto& assignment : event.assignments) {
            auto parsed_assignment = _event_assignment(assignment);
            std::string normalized = standardize_name(parsed_assignment.first);
            if (parameter_names.count(normalized) == 0 || affine_rates.count(normalized) > 0) {
                return std::nullopt;
            }
            event_targets.emplace_back(
                std::move(normalized), expand_functions(parsed_assignment.second));
        }
        if (event_targets.empty()) {
            return std::nullopt;
        }
        triggers.push_back(std::move(trigger));
        time_edges.push_back(std::move(time_edge));
        state_edges.push_back(std::move(state_edge));
        delay_expressions.push_back(std::move(delay_expr));
        targets.push_back(std::move(event_targets));
    }

    std::vector<StaticEventPendingRecord> pending;
    std::vector<bool> trigger_truth(active_events.size(), true);
    for (std::size_t i = 0; i < active_events.size(); ++i) {
        trigger_truth[i] = active_events[i].trigger_initial_value.value_or(true);
    }
    int sequence = 0;

    auto state_edge_time = [&](std::size_t index) -> double {
        if (!state_edges[index].has_value()) {
            return std::numeric_limits<double>::infinity();
        }
        const auto& edge = *state_edges[index];
        double slope = affine_rates.at(edge.identifier);
        return (edge.threshold - initial_values.at(edge.identifier)) / slope;
    };

    auto trigger_value = [&](std::size_t index, double time_value) -> std::optional<double> {
        if (time_edges[index].has_value()) {
            const auto& edge = *time_edges[index];
            double crossing = (edge.offset.has_value() ? values.at(*edge.offset) : 0.0) +
                              edge.threshold;
            if (std::abs(crossing - time_value) <= 1e-12) {
                return 1.0;
            }
        }
        if (state_edges[index].has_value() &&
            std::abs(state_edge_time(index) - time_value) <= 1e-12) {
            return 1.0;
        }
        return static_event_evaluate(eval_ctx, triggers[index], values, time_value);
    };

    auto schedule_edges = [&](double time_value, const std::vector<bool>& previous) -> bool {
        for (std::size_t index = 0; index < active_events.size(); ++index) {
            auto actual = trigger_value(index, time_value);
            if (!actual.has_value()) {
                return false;
            }
            bool current = (*actual != 0.0);
            if (!previous[index] && current) {
                double delay = 0.0;
                if (delay_expressions[index].has_value()) {
                    auto d =
                        static_event_evaluate(eval_ctx, *delay_expressions[index], values, time_value);
                    if (!d.has_value() || *d < 0.0) {
                        return false;
                    }
                    delay = *d;
                }
                pending.push_back(StaticEventPendingRecord{
                    index,
                    time_value + delay,
                    values,
                    time_value,
                    true,
                    sequence,
                });
                ++sequence;
            }
            if (previous[index] && !current && active_events[index].trigger_persistent == false) {
                for (auto& record : pending) {
                    if (record.index == index) {
                        record.active = false;
                    }
                }
            }
            trigger_truth[index] = current;
        }
        return true;
    };

    if (!schedule_edges(0.0, trigger_truth)) {
        return std::nullopt;
    }

    std::vector<SBMLEvent> executions;
    int count = 0;
    double current_time = 0.0;

    while (true) {
        pending.erase(
            std::remove_if(pending.begin(), pending.end(),
                           [](const StaticEventPendingRecord& r) { return !r.active; }),
            pending.end());

        double next_due = std::numeric_limits<double>::infinity();
        for (const auto& r : pending) {
            next_due = std::min(next_due, r.due);
        }

        double next_clock = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < active_events.size(); ++i) {
            if (time_edges[i].has_value() && !trigger_truth[i]) {
                const auto& edge = *time_edges[i];
                double cand = (edge.offset.has_value() ? values.at(*edge.offset) : 0.0) +
                              edge.threshold;
                if (cand > current_time + 1e-12) {
                    next_clock = std::min(next_clock, cand);
                }
            }
            if (state_edges[i].has_value() && !trigger_truth[i]) {
                double cand = state_edge_time(i);
                if (cand >= current_time - 1e-12) {
                    next_clock = std::min(next_clock, cand);
                }
            }
        }

        double next_time = std::min(next_due, next_clock);
        if (!std::isfinite(next_time) || next_time > t_end + 1e-12) {
            break;
        }
        if (std::abs(next_clock - next_time) <= 1e-12) {
            std::vector<bool> previous = trigger_truth;
            if (!schedule_edges(next_time, previous)) {
                return std::nullopt;
            }
        }

        std::vector<StaticEventPendingRecord> batch;
        std::vector<StaticEventPendingRecord> remaining_pending;
        for (auto& r : pending) {
            if (std::abs(r.due - next_time) <= 1e-12) {
                batch.push_back(std::move(r));
            } else {
                remaining_pending.push_back(std::move(r));
            }
        }
        pending = std::move(remaining_pending);

        std::vector<StaticEventPendingRecord> candidates;
        for (auto& r : batch) {
            if (active_events[r.index].trigger_persistent != false) {
                candidates.push_back(std::move(r));
            } else {
                auto tv = trigger_value(r.index, next_time);
                if (!tv.has_value()) return std::nullopt;
                if (*tv != 0.0) {
                    candidates.push_back(std::move(r));
                }
            }
        }

        while (!candidates.empty()) {
            std::vector<std::optional<double>> priority_values;
            priority_values.reserve(candidates.size());
            for (const auto& r : candidates) {
                const auto& prio = active_events[r.index].priority;
                if (!prio.has_value() || prio->empty()) {
                    priority_values.push_back(std::nullopt);
                } else {
                    auto pval = static_event_evaluate(eval_ctx, *prio, values, next_time);
                    if (!pval.has_value()) {
                        return std::nullopt;
                    }
                    priority_values.push_back(pval);
                }
            }

            bool has_priority = false;
            bool has_unprioritized = false;
            for (const auto& pv : priority_values) {
                if (pv.has_value()) has_priority = true;
                else has_unprioritized = true;
            }
            if (has_priority && has_unprioritized &&
                !static_event_records_independent(
                    eval_ctx, active_events, triggers, targets, values, next_time, candidates)) {
                return std::nullopt;
            }

            std::vector<std::size_t> order(candidates.size());
            std::iota(order.begin(), order.end(), 0);
            if (has_priority) {
                std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    const auto& pa = priority_values[a];
                    const auto& pb = priority_values[b];
                    if (pa.has_value() != pb.has_value()) {
                        return pa.has_value();
                    }
                    return pa.value_or(0.0) > pb.value_or(0.0);
                });
            }

            std::size_t selected = order[0];
            const auto& selected_priority = priority_values[selected];
            std::vector<StaticEventPendingRecord> tied;
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                if (priority_values[i] == selected_priority) {
                    tied.push_back(candidates[i]);
                }
            }
            if (tied.size() > 1 &&
                !static_event_records_independent(
                    eval_ctx, active_events, triggers, targets, values, next_time, tied)) {
                return std::nullopt;
            }

            StaticEventPendingRecord record = std::move(candidates[selected]);
            candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(selected));
            std::size_t event_index = record.index;
            const SBMLEvent& ev = active_events[event_index];
            ++count;
            if (count > 10000) {
                return std::nullopt;
            }

            const std::unordered_map<std::string, double> pre_execution = values;
            const auto& assignment_state =
                ev.use_values_from_trigger_time ? record.snapshot : pre_execution;
            double assignment_time =
                ev.use_values_from_trigger_time ? record.trigger_time : next_time;

            std::unordered_map<std::string, double> updates;
            for (const auto& item : targets[event_index]) {
                if (updates.count(item.first) > 0) {
                    return std::nullopt;
                }
                auto val =
                    static_event_evaluate(eval_ctx, item.second, assignment_state, assignment_time);
                if (!val.has_value()) {
                    return std::nullopt;
                }
                updates[item.first] = *val;
            }
            for (const auto& item : updates) {
                values[item.first] = item.second;
            }

            SBMLEvent materialized = ev;
            materialized.id = (ev.id.empty() ? std::string("event") : ev.id) +
                              "__static_" + std::to_string(record.sequence + 1);
            materialized.trigger = "geq(time, " + _format_number(next_time) + ")";
            materialized.delay = std::nullopt;
            materialized.trigger_initial_value = false;
            materialized.trigger_persistent = true;
            materialized.priority = std::nullopt;
            materialized.assignments.clear();
            for (const auto& item : targets[event_index]) {
                materialized.assignments.push_back(SBMLEventAssignment{
                    parameter_names.at(item.first),
                    _format_number(updates.at(item.first)),
                });
            }
            executions.push_back(std::move(materialized));

            std::vector<bool> previous = trigger_truth;
            if (!schedule_edges(next_time, previous)) {
                return std::nullopt;
            }

            std::vector<StaticEventPendingRecord> kept_candidates;
            for (auto& cand : candidates) {
                if (active_events[cand.index].trigger_persistent != false) {
                    kept_candidates.push_back(std::move(cand));
                } else {
                    auto tv = trigger_value(cand.index, next_time);
                    if (!tv.has_value()) return std::nullopt;
                    if (*tv != 0.0) {
                        kept_candidates.push_back(std::move(cand));
                    }
                }
            }
            candidates = std::move(kept_candidates);

            std::vector<StaticEventPendingRecord> still_pending;
            for (auto& pr : pending) {
                if (pr.active && std::abs(pr.due - next_time) <= 1e-12) {
                    if (active_events[pr.index].trigger_persistent != false) {
                        candidates.push_back(std::move(pr));
                    } else {
                        auto tv = trigger_value(pr.index, next_time);
                        if (!tv.has_value()) return std::nullopt;
                        if (*tv != 0.0) {
                            candidates.push_back(std::move(pr));
                        }
                    }
                } else {
                    still_pending.push_back(std::move(pr));
                }
            }
            pending = std::move(still_pending);
        }
        current_time = next_time;
    }

    return executions;
}

// ---------------------------------------------------------------------------
// State threshold, interval, quadratic & action rendering helpers
// ---------------------------------------------------------------------------

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_state_difference_threshold(std::string_view trigger) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);
    if (is_sbml_sid_token(left) && is_sbml_sid_token(right)) {
        return std::make_tuple("(" + left + ") - (" + right + ")", comparison->first,
                               std::string("0"));
    }
    return std::nullopt;
}

std::optional<std::pair<std::string, std::string>>
_state_difference_components(std::string_view expression) {
    std::string_view s = trim_sv(expression);
    std::size_t i = 0;
    if (i < s.size() && s[i] == '(') {
        ++i;
        while (i < s.size() && is_space_char(s[i])) ++i;
    }
    std::size_t l_start = i;
    if (i >= s.size() || !is_ident_start(s[i])) return std::nullopt;
    ++i;
    while (i < s.size() && is_word_char(s[i])) ++i;
    std::string left(s.substr(l_start, i - l_start));
    while (i < s.size() && is_space_char(s[i])) ++i;
    if (i < s.size() && s[i] == ')') {
        ++i;
        while (i < s.size() && is_space_char(s[i])) ++i;
    }
    if (i >= s.size() || s[i] != '-') return std::nullopt;
    ++i;
    while (i < s.size() && is_space_char(s[i])) ++i;
    if (i < s.size() && s[i] == '(') {
        ++i;
        while (i < s.size() && is_space_char(s[i])) ++i;
    }
    std::size_t r_start = i;
    if (i >= s.size() || !is_ident_start(s[i])) return std::nullopt;
    ++i;
    while (i < s.size() && is_word_char(s[i])) ++i;
    std::string right(s.substr(r_start, i - r_start));
    while (i < s.size() && is_space_char(s[i])) ++i;
    if (i < s.size() && s[i] == ')') {
        ++i;
        while (i < s.size() && is_space_char(s[i])) ++i;
    }
    if (i != s.size()) return std::nullopt;
    return std::make_pair(std::move(left), std::move(right));
}

std::optional<std::tuple<std::string, std::vector<std::string>, std::vector<std::string>, bool>>
_parse_gated_affine_state_threshold(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& fold_static) {
    auto terms = _split_call_arguments(trim_sv(trigger));
    if (!terms.has_value()) {
        return std::nullopt;
    }
    std::vector<std::string> lower;
    std::vector<std::string> upper;
    std::vector<std::string> dynamic;
    for (const auto& term : *terms) {
        auto comparison = _match_comparison_call(term);
        if (comparison.has_value()) {
            auto arguments = _split_arguments(comparison->second);
            if (!arguments.has_value() || arguments->size() != 2) {
                return std::nullopt;
            }
            std::string left = _strip_outer_parens((*arguments)[0]);
            std::string right = _strip_outer_parens((*arguments)[1]);
            std::string left_l = ascii_lower(left);
            std::string right_l = ascii_lower(right);
            const std::string& op = comparison->first;
            if (left_l == "time" && right_l.find("time") == std::string::npos) {
                if (op == "geq" || op == "gt") lower.push_back(std::move(right));
                else upper.push_back(std::move(right));
                continue;
            }
            if (right_l == "time" && left_l.find("time") == std::string::npos) {
                if (op == "leq" || op == "lt") lower.push_back(std::move(left));
                else upper.push_back(std::move(left));
                continue;
            }
        }
        auto val = fold_static(term);
        if (val.has_value()) {
            if (*val == 0.0) {
                return std::make_tuple(std::string{}, std::vector<std::string>{},
                                       std::vector<std::string>{}, false);
            }
            continue;
        }
        dynamic.push_back(term);
    }
    if (dynamic.size() != 1 || lower.empty()) {
        return std::nullopt;
    }
    if (!_parse_affine_state_threshold(dynamic[0]).has_value()) {
        return std::nullopt;
    }
    return std::make_tuple(std::move(dynamic[0]), std::move(lower), std::move(upper), true);
}

std::optional<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>>
_parse_affine_state_interval(std::string_view trigger) {
    auto comparisons = _split_call_arguments(trim_sv(trigger));
    if (!comparisons.has_value() || comparisons->size() != 2) {
        return std::nullopt;
    }
    std::set<std::string> identifiers;
    std::vector<std::pair<std::string, std::string>> bounds;
    bool has_lower = false;
    bool has_upper = false;
    for (const auto& term : *comparisons) {
        auto parsed = _parse_affine_state_threshold(term);
        if (!parsed.has_value()) {
            return std::nullopt;
        }
        const auto& [ident, op, val] = *parsed;
        identifiers.insert(ident);
        if (op == "gt" || op == "geq") has_lower = true;
        if (op == "lt" || op == "leq") has_upper = true;
        bounds.emplace_back(op, val);
    }
    if (identifiers.size() != 1 || !has_lower || !has_upper) {
        return std::nullopt;
    }
    return std::make_pair(*identifiers.begin(), std::move(bounds));
}

std::optional<std::tuple<std::string, std::string, std::vector<std::pair<std::string, std::string>>>>
_parse_delayed_affine_state_interval(std::string_view trigger) {
    auto terms = _split_call_arguments(trim_sv(trigger));
    if (!terms.has_value() || terms->size() != 2) {
        return std::nullopt;
    }
    std::set<std::string> identifiers;
    std::set<std::string> delays;
    std::vector<std::pair<std::string, std::string>> bounds;
    bool has_lower = false;
    bool has_upper = false;

    for (const auto& term : *terms) {
        auto comparison = _match_comparison_call(term);
        if (!comparison.has_value()) {
            return std::nullopt;
        }
        auto arguments = _split_arguments(comparison->second);
        if (!arguments.has_value() || arguments->size() != 2) {
            return std::nullopt;
        }
        std::string left = _strip_outer_parens((*arguments)[0]);
        std::string right = _strip_outer_parens((*arguments)[1]);
        std::string op = comparison->first;
        auto state_body = match_prefix_call(left, "delay");
        std::string bound = right;
        if (!state_body.has_value()) {
            state_body = match_prefix_call(right, "delay");
            if (!state_body.has_value()) {
                return std::nullopt;
            }
            auto rev = _reversed_comparison_operator(op);
            if (!rev.has_value()) return std::nullopt;
            op = std::string(*rev);
            bound = left;
        }
        auto delay_args = _split_arguments(*state_body);
        if (!delay_args.has_value() || delay_args->size() != 2) {
            return std::nullopt;
        }
        std::string ident = _strip_outer_parens((*delay_args)[0]);
        std::string delay = _strip_outer_parens((*delay_args)[1]);
        if (!is_sbml_sid_token(ident)) {
            return std::nullopt;
        }
        identifiers.insert(std::move(ident));
        delays.insert(std::move(delay));
        if (op == "gt" || op == "geq") has_lower = true;
        if (op == "lt" || op == "leq") has_upper = true;
        bounds.emplace_back(std::move(op), std::move(bound));
    }
    if (identifiers.size() != 1 || delays.size() != 1 || !has_lower || !has_upper) {
        return std::nullopt;
    }
    return std::make_tuple(*identifiers.begin(), *delays.begin(), std::move(bounds));
}

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_rate_of_state_threshold(std::string_view trigger) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);
    if (auto lbody = match_prefix_call(left, "rateof")) {
        std::string_view ident = trim_sv(*lbody);
        if (is_sbml_sid_token(ident)) {
            return std::make_tuple(std::string(ident), comparison->first, std::move(right));
        }
    }
    if (auto rbody = match_prefix_call(right, "rateof")) {
        std::string_view ident = trim_sv(*rbody);
        if (is_sbml_sid_token(ident)) {
            auto rev = _reversed_comparison_operator(comparison->first);
            if (!rev.has_value()) return std::nullopt;
            return std::make_tuple(std::string(ident), std::string(*rev), std::move(left));
        }
    }
    return std::nullopt;
}

std::optional<std::tuple<std::string, std::string, std::string, std::string>>
_parse_scaled_state_threshold(
    std::string_view trigger,
    const std::function<std::optional<double>(const std::string&)>& resolve_scale) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left = _strip_outer_parens((*arguments)[0]);
    std::string right = _strip_outer_parens((*arguments)[1]);

    using DecompResult = std::pair<std::optional<std::string>, std::optional<std::string>>;
    std::function<std::optional<DecompResult>(const MathExprPtr&, std::string_view)> decompose =
        [&](const MathExprPtr& node, std::string_view identifier) -> std::optional<DecompResult> {
        if (!node) return std::nullopt;
        if (!contains_symbol_exact(node, identifier)) {
            return DecompResult{unparse_math_expr(node), std::nullopt};
        }
        if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
            if (sym->name == identifier) {
                return DecompResult{std::nullopt, std::string("1")};
            }
        }
        if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
            if (un->op == UnaryOpKind::Plus || un->op == UnaryOpKind::Minus) {
                auto val = decompose(un->operand, identifier);
                if (!val.has_value()) return std::nullopt;
                std::string sign = (un->op == UnaryOpKind::Minus) ? "-" : "+";
                std::optional<std::string> c_out;
                std::optional<std::string> l_out;
                if (val->first.has_value()) c_out = "(" + sign + *val->first + ")";
                if (val->second.has_value()) l_out = "(" + sign + *val->second + ")";
                return DecompResult{std::move(c_out), std::move(l_out)};
            }
        }
        if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
            auto left_term = decompose(bin->left, identifier);
            auto right_term = decompose(bin->right, identifier);
            if (!left_term.has_value() || !right_term.has_value()) return std::nullopt;
            const auto& [lc, ll] = *left_term;
            const auto& [rc, rl] = *right_term;
            if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                if (ll.has_value() || rl.has_value()) {
                    if (lc.has_value() || rc.has_value()) {
                        return std::nullopt;
                    }
                    std::string op_str = (bin->op == BinOpKind::Add) ? "+" : "-";
                    return DecompResult{std::nullopt, "(" + *ll + ") " + op_str + " (" + *rl + ")"};
                }
                return DecompResult{unparse_math_expr(node), std::nullopt};
            }
            if (bin->op == BinOpKind::Mul) {
                if (ll.has_value() && rl.has_value()) return std::nullopt;
                if (ll.has_value()) {
                    return DecompResult{std::nullopt, "(" + *ll + ") * (" + *rc + ")"};
                }
                if (rl.has_value()) {
                    return DecompResult{std::nullopt, "(" + *lc + ") * (" + *rl + ")"};
                }
                return DecompResult{unparse_math_expr(node), std::nullopt};
            }
            if (bin->op == BinOpKind::Div) {
                if (rl.has_value()) return std::nullopt;
                if (ll.has_value()) {
                    return DecompResult{std::nullopt, "(" + *ll + ") / (" + *rc + ")"};
                }
                return DecompResult{unparse_math_expr(node), std::nullopt};
            }
            if (bin->op == BinOpKind::Pow && !rl.has_value()) {
                double power = std::numeric_limits<double>::quiet_NaN();
                if (rc.has_value() && !rc->empty()) {
                    char* endptr = nullptr;
                    power = std::strtod(rc->c_str(), &endptr);
                    if (endptr == rc->c_str() || *endptr != '\0') {
                        return std::nullopt;
                    }
                } else {
                    return std::nullopt;
                }
                if (power == 1.0 && ll.has_value()) {
                    return DecompResult{std::nullopt, ll};
                }
                if (!ll.has_value()) {
                    return DecompResult{unparse_math_expr(node), std::nullopt};
                }
            }
        }
        return std::nullopt;
    };

    auto parse_scaled = [&](std::string_view value) -> std::vector<std::pair<std::string, std::string>> {
        std::string expression = _strip_outer_parens(value);
        auto parsed = parse_math_expr(expression);
        if (!parsed) {
            return {};
        }
        std::set<std::string> names = collect_symbols(parsed);
        std::vector<std::pair<std::string, std::string>> candidates;
        for (const auto& identifier : names) {
            auto result = decompose(parsed, identifier);
            if (!result.has_value() || result->first.has_value() || !result->second.has_value()) {
                continue;
            }
            candidates.emplace_back(identifier, *result->second);
        }
        if (resolve_scale) {
            std::vector<std::pair<std::string, std::string>> filtered;
            for (auto& cand : candidates) {
                auto val = resolve_scale(cand.second);
                if (val.has_value() && std::isfinite(*val) && *val != 0.0) {
                    filtered.push_back(std::move(cand));
                }
            }
            candidates = std::move(filtered);
        }
        return candidates;
    };

    auto left_scaled = parse_scaled(left);
    if (!left_scaled.empty()) {
        return std::make_tuple(left_scaled[0].first, comparison->first, right, left_scaled[0].second);
    }
    auto right_scaled = parse_scaled(right);
    if (!right_scaled.empty()) {
        auto rev = _reversed_comparison_operator(comparison->first);
        if (!rev.has_value()) return std::nullopt;
        return std::make_tuple(right_scaled[0].first, std::string(*rev), left,
                               right_scaled[0].second);
    }
    return std::nullopt;
}

std::optional<std::tuple<std::string, std::string, std::string>>
_parse_periodic_reset_trigger(std::string_view trigger) {
    auto comparison = _match_comparison_call(trigger);
    if (!comparison.has_value() ||
        (comparison->first != "gt" && comparison->first != "geq")) {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string elapsed = _strip_outer_parens((*arguments)[0]);
    std::string interval = _strip_outer_parens((*arguments)[1]);

    if (auto body = match_prefix_call(elapsed, "minus"); body.has_value()) {
        auto parts = _split_arguments(*body);
        if (parts.has_value() && parts->size() == 2 &&
            iequals(trim_sv((*parts)[0]), "time") &&
            is_sbml_sid_token(trim_sv((*parts)[1]))) {
            return std::make_tuple(trim_copy((*parts)[1]), comparison->first, std::move(interval));
        }
    }
    if (auto body = match_prefix_call(elapsed, "subtract"); body.has_value()) {
        auto parts = _split_arguments(*body);
        if (parts.has_value() && parts->size() == 2 &&
            iequals(trim_sv((*parts)[0]), "time") &&
            is_sbml_sid_token(trim_sv((*parts)[1]))) {
            return std::make_tuple(trim_copy((*parts)[1]), comparison->first, std::move(interval));
        }
    }
    if (elapsed.size() >= 6 && iequals(std::string_view(elapsed).substr(0, 4), "time")) {
        std::size_t pos = 4;
        while (pos < elapsed.size() && is_space_char(elapsed[pos])) ++pos;
        if (pos < elapsed.size() && elapsed[pos] == '-') {
            ++pos;
            while (pos < elapsed.size() && is_space_char(elapsed[pos])) ++pos;
            std::string_view ident = std::string_view(elapsed).substr(pos);
            if (is_sbml_sid_token(ident)) {
                return std::make_tuple(std::string(ident), comparison->first, std::move(interval));
            }
        }
    }
    return std::nullopt;
}

std::pair<std::string, std::string> _event_assignment(const SBMLEventAssignment& assignment) {
    return {assignment.variable, assignment.math};
}

std::string _format_number(double value) {
    if (!std::isfinite(value)) {
        return format_number(value);
    }
    if (value == 0.0) {
        return "0";
    }
    if (std::trunc(value) == value && std::abs(value) < 9e18) {
        return std::to_string(static_cast<long long>(value));
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.12g", value);
    double rounded = std::strtod(buf, nullptr);
    return format_number(rounded);
}

std::optional<double> _quadratic_state_at_time(
    double initial, double quadratic, double linear, double constant, double time) {
    if (time < 0.0 || !std::isfinite(initial) || !std::isfinite(quadratic) ||
        !std::isfinite(linear) || !std::isfinite(constant) || !std::isfinite(time)) {
        return std::nullopt;
    }
    if (time == 0.0) {
        return initial;
    }
    double scale = std::max({1.0, std::abs(quadratic), std::abs(linear), std::abs(constant)});
    if (std::abs(quadratic) <= 1e-14 * scale) {
        if (std::abs(linear) <= 1e-14 * scale) {
            double value = initial + constant * time;
            return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
        }
        double equilibrium = -constant / linear;
        double value = equilibrium + (initial - equilibrium) * std::exp(linear * time);
        return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
    }
    double discriminant = linear * linear - 4.0 * quadratic * constant;
    double tolerance = 1e-14 * std::max({1.0, linear * linear, std::abs(4.0 * quadratic * constant)});
    if (!std::isfinite(discriminant) || !std::isfinite(tolerance)) {
        return std::nullopt;
    }
    double value = 0.0;
    if (discriminant > tolerance) {
        double root = std::sqrt(discriminant);
        double first = 0.0;
        double second = 0.0;
        if (linear >= 0.0) {
            double denom_q = -linear - root;
            second = denom_q / (2.0 * quadratic);
            first = (2.0 * constant) / denom_q;
        } else {
            double denom_q = -linear + root;
            first = denom_q / (2.0 * quadratic);
            second = (2.0 * constant) / denom_q;
        }
        if (!std::isfinite(first) || !std::isfinite(second)) {
            return std::nullopt;
        }
        if (std::abs(initial - first) <= 1e-14 * std::max(std::abs(initial), std::abs(first)) ||
            std::abs(initial - second) <= 1e-14 * std::max(std::abs(initial), std::abs(second))) {
            return initial;
        }
        double initial_ratio = (initial - first) / (initial - second);
        bool blows_up = (0.0 < initial_ratio && initial_ratio < 1.0);
        double ratio = initial_ratio * std::exp(root * time);
        if (!std::isfinite(ratio)) {
            return blows_up ? std::nullopt : std::optional<double>(second);
        }
        if (blows_up && ratio >= 1.0 - 1e-14) {
            return std::nullopt;
        }
        double denominator = ratio - 1.0;
        if (std::abs(denominator) <= 1e-14) {
            return std::nullopt;
        }
        value = (ratio * second - first) / denominator;
    } else if (discriminant < -tolerance) {
        double root = std::sqrt(-discriminant);
        double angle = std::atan((2.0 * quadratic * initial + linear) / root);
        angle += root * time / 2.0;
        if (angle >= std::numbers::pi / 2.0) {
            return std::nullopt;
        }
        value = (root * std::tan(angle) - linear) / (2.0 * quadratic);
    } else {
        double repeated = -linear / (2.0 * quadratic);
        double delta = initial - repeated;
        if (delta == 0.0) {
            return initial;
        }
        double denominator = 1.0 - quadratic * delta * time;
        if (denominator <= 1e-14) {
            return std::nullopt;
        }
        value = repeated + delta / denominator;
    }
    return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
}

std::optional<double> _quadratic_crossing_time(
    double initial, double target, double quadratic, double linear, double constant) {
    if (!std::isfinite(initial) || !std::isfinite(target) || !std::isfinite(quadratic) ||
        !std::isfinite(linear) || !std::isfinite(constant)) {
        return std::nullopt;
    }
    if (initial == target) {
        return 0.0;
    }
    double scale = std::max({1.0, std::abs(quadratic), std::abs(linear), std::abs(constant)});
    double time = 0.0;
    if (std::abs(quadratic) <= 1e-14 * scale) {
        if (std::abs(linear) <= 1e-14 * scale) {
            return (constant != 0.0) ? std::optional<double>((target - initial) / constant)
                                     : std::nullopt;
        }
        double initial_derivative = linear * initial + constant;
        if (initial_derivative == 0.0) {
            return std::nullopt;
        }
        double ratio = (target + constant / linear) / (initial + constant / linear);
        if (ratio <= 0.0) {
            return std::nullopt;
        }
        time = std::log(ratio) / linear;
    } else {
        double discriminant = linear * linear - 4.0 * quadratic * constant;
        double tolerance =
            1e-14 * std::max({1.0, linear * linear, std::abs(4.0 * quadratic * constant)});
        if (!std::isfinite(discriminant) || !std::isfinite(tolerance)) {
            return std::nullopt;
        }
        if (discriminant > tolerance) {
            double root = std::sqrt(discriminant);
            double first = 0.0;
            double second = 0.0;
            if (linear >= 0.0) {
                double denom_q = -linear - root;
                second = denom_q / (2.0 * quadratic);
                first = (2.0 * constant) / denom_q;
            } else {
                double denom_q = -linear + root;
                first = denom_q / (2.0 * quadratic);
                second = (2.0 * constant) / denom_q;
            }
            if (!std::isfinite(first) || !std::isfinite(second)) {
                return std::nullopt;
            }
            if (target == first || target == second || initial == first || initial == second) {
                return std::nullopt;
            }
            double initial_ratio = (initial - first) / (initial - second);
            double target_ratio = (target - first) / (target - second);
            if (0.0 < initial_ratio && initial_ratio < 1.0 && target_ratio >= 1.0) {
                return std::nullopt;
            }
            double ratio = (initial_ratio != 0.0) ? (target_ratio / initial_ratio) : -1.0;
            if (ratio <= 0.0 || !std::isfinite(ratio)) {
                return std::nullopt;
            }
            time = std::log(ratio) / root;
        } else if (discriminant < -tolerance) {
            double root = std::sqrt(-discriminant);
            double initial_angle = std::atan((2.0 * quadratic * initial + linear) / root);
            double target_angle = std::atan((2.0 * quadratic * target + linear) / root);
            time = 2.0 * (target_angle - initial_angle) / root;
        } else {
            double repeated = -linear / (2.0 * quadratic);
            double initial_delta = initial - repeated;
            double target_delta = target - repeated;
            if (initial_delta == 0.0 || target_delta == 0.0 ||
                initial_delta * target_delta <= 0.0) {
                return std::nullopt;
            }
            time = (1.0 / initial_delta - 1.0 / target_delta) / quadratic;
        }
    }
    return (std::isfinite(time) && time >= 0.0) ? std::optional<double>(time) : std::nullopt;
}

std::string _render_set(std::string_view kind, std::string_view target, double value) {
    if (kind == "volume") {
        return "setVolume({target=>\"" + std::string(target) + "\", value=>" +
               _format_number(value) + "})";
    }
    std::string command;
    if (kind == "conc" || kind == "amount") {
        command = "setConcentration";
    } else if (kind == "param") {
        command = "setParameter";
    } else {
        throw std::invalid_argument("unsupported event assignment kind: " + std::string(kind));
    }
    return command + "(\"" + std::string(target) + "\", \"" + _format_number(value) + "\")";
}

std::optional<std::tuple<std::string, std::string, double>> _assignment_action(
    const EventTranslationContext& context,
    std::string_view variable,
    const SBMLEvent& event,
    double time,
    double value,
    const std::optional<std::string>& pattern) {
    std::string var_str(variable);
    if (!pattern.has_value()) {
        auto state_pattern = context.resolve_rate_rule_state_pattern(var_str);
        if (state_pattern.has_value()) {
            return std::make_tuple(std::string("conc"), *state_pattern, value);
        }
        return std::make_tuple(std::string("param"), standardize_name(var_str), value);
    }
    auto volume = context.resolve_species_concentration_volume(var_str, event, time);
    if (!volume.has_value()) {
        return std::nullopt;
    }
    return std::make_tuple(std::string("conc"), *pattern, value * (*volume));
}

// ---------------------------------------------------------------------------
// Disjunctive trigger AST, periodic trig triggers, time-tail intervals
// ---------------------------------------------------------------------------

std::optional<DisjunctiveTriggerAst> parse_disjunctive_trigger_ast(
    std::string_view trigger,
    const EventTranslationContext* context) {
    std::string raw = trim_copy(trigger);
    if (raw.empty()) {
        return std::nullopt;
    }
    std::string normalized = (context != nullptr)
                                 ? _normalize_native_trigger_boolean(raw, *context)
                                 : _strip_outer_parens(raw);
    if (!contains_or_xor_call(normalized)) {
        return std::nullopt;
    }

    std::vector<DisjunctiveTriggerLeaf> leaves;
    std::map<std::tuple<std::string, std::string, std::string>, std::size_t> leaf_index;

    std::function<DisjunctiveTriggerNodePtr(std::string_view)> parse_node =
        [&](std::string_view expr) -> DisjunctiveTriggerNodePtr {
        auto call = match_any_call(expr);
        if (!call.has_value()) {
            return nullptr;
        }
        const std::string& op = call->first;
        const std::vector<std::string>& args = call->second;
        if (op == "and" || op == "or" || op == "xor") {
            if (args.empty() || args.size() > 8) {
                return nullptr;
            }
            std::vector<DisjunctiveTriggerNodePtr> children;
            children.reserve(args.size());
            for (const auto& arg : args) {
                auto sub = parse_node(arg);
                if (!sub) return nullptr;
                children.push_back(std::move(sub));
            }
            if (op == "xor") {
                DisjunctiveTriggerNodePtr acc = children[0];
                for (std::size_t i = 1; i < children.size(); ++i) {
                    auto node = std::make_shared<DisjunctiveTriggerNode>();
                    node->op = DisjunctiveOpKind::Xor;
                    node->children = {acc, children[i]};
                    acc = std::move(node);
                }
                return acc;
            }
            auto node = std::make_shared<DisjunctiveTriggerNode>();
            node->op = (op == "and") ? DisjunctiveOpKind::And : DisjunctiveOpKind::Or;
            node->children = std::move(children);
            return node;
        }
        if (op == "not") {
            if (args.size() != 1) {
                return nullptr;
            }
            auto sub = parse_node(args[0]);
            if (!sub) return nullptr;
            auto node = std::make_shared<DisjunctiveTriggerNode>();
            node->op = DisjunctiveOpKind::Not;
            node->children = {std::move(sub)};
            return node;
        }
        if ((op == "lt" || op == "leq" || op == "gt" || op == "geq") && args.size() == 2) {
            std::string lhs = _strip_outer_parens(args[0]);
            std::string rhs = _strip_outer_parens(args[1]);
            auto key = std::make_tuple(op, lhs, rhs);
            auto it = leaf_index.find(key);
            std::size_t idx = 0;
            if (it == leaf_index.end()) {
                if (leaves.size() >= 16) {
                    return nullptr;
                }
                idx = leaves.size();
                leaf_index.emplace(std::move(key), idx);
                leaves.push_back(DisjunctiveTriggerLeaf{op, std::move(lhs), std::move(rhs)});
            } else {
                idx = it->second;
            }
            auto node = std::make_shared<DisjunctiveTriggerNode>();
            node->op = DisjunctiveOpKind::Leaf;
            node->leaf_index = idx;
            return node;
        }
        return nullptr;
    };

    auto root = parse_node(normalized);
    if (!root || leaves.empty()) {
        return std::nullopt;
    }
    return DisjunctiveTriggerAst{std::move(leaves), std::move(root)};
}

std::string _render_disjunctive_formula(
    const DisjunctiveTriggerNodePtr& node,
    const std::vector<std::string>& leaf_observables) {
    if (!node) {
        throw std::invalid_argument("null disjunctive AST node");
    }
    switch (node->op) {
        case DisjunctiveOpKind::Leaf:
            return leaf_observables.at(node->leaf_index);
        case DisjunctiveOpKind::Not:
            return "(1 - " + _render_disjunctive_formula(node->children.at(0), leaf_observables) +
                   ")";
        case DisjunctiveOpKind::And: {
            std::string out = "(";
            for (std::size_t i = 0; i < node->children.size(); ++i) {
                if (i > 0) out += " * ";
                out += _render_disjunctive_formula(node->children[i], leaf_observables);
            }
            out += ")";
            return out;
        }
        case DisjunctiveOpKind::Or: {
            std::string factors;
            for (std::size_t i = 0; i < node->children.size(); ++i) {
                if (i > 0) factors += " * ";
                factors += "(1 - " +
                           _render_disjunctive_formula(node->children[i], leaf_observables) + ")";
            }
            return "(1 - " + factors + ")";
        }
        case DisjunctiveOpKind::Xor: {
            std::string left =
                _render_disjunctive_formula(node->children.at(0), leaf_observables);
            std::string right =
                _render_disjunctive_formula(node->children.at(1), leaf_observables);
            return "(" + left + " + " + right + " - 2 * " + left + " * " + right + ")";
        }
    }
    throw std::invalid_argument("unsupported disjunctive AST node");
}

std::string _shift_fall_comparison(
    std::string_view fall_cond,
    std::string_view rhs_text,
    const EventTranslationContext& context) {
    int depth = 0;
    std::size_t match_start = std::string_view::npos;
    std::size_t match_end = 0;
    std::string op_sym;
    for (std::size_t i = 0; i < fall_cond.size(); ++i) {
        char ch = fall_cond[i];
        if (ch == '(') {
            ++depth;
        } else if (ch == ')') {
            depth = std::max(0, depth - 1);
        } else if (depth == 0) {
            if (i + 1 < fall_cond.size()) {
                std::string_view two = fall_cond.substr(i, 2);
                if (two == "<=" || two == ">=") {
                    match_start = i;
                    match_end = i + 2;
                    op_sym = std::string(two);
                    break;
                }
            }
            if (ch == '<' || ch == '>') {
                match_start = i;
                match_end = i + 1;
                op_sym = std::string(1, ch);
                break;
            }
        }
    }
    if (match_start == std::string_view::npos) {
        return std::string(fall_cond);
    }
    std::string_view left_part = trim_sv(fall_cond.substr(0, match_start));
    std::string_view right_part = trim_sv(fall_cond.substr(match_end));

    auto scaled_rhs_val = _native_fold_term_text(right_part, context);
    if (!scaled_rhs_val.has_value() || !std::isfinite(*scaled_rhs_val)) {
        scaled_rhs_val = _native_fold_term_text(rhs_text, context);
    }
    double eps = 1e-8;
    if (scaled_rhs_val.has_value() && std::isfinite(*scaled_rhs_val)) {
        double mag = std::abs(*scaled_rhs_val);
        eps = (mag > 0.0) ? std::max(1e-11 * mag, std::min(1e-8, 1e-6 * mag)) : 1e-8;
    }
    std::string eps_str = _format_number(eps);
    if (op_sym == "<" || op_sym == "<=") {
        return "(" + std::string(left_part) + ") < (" + std::string(right_part) + ") - " +
               eps_str;
    }
    return "(" + std::string(left_part) + ") > (" + std::string(right_part) + ") + " + eps_str;
}

std::optional<std::string> _expand_pure_time_trigger(
    std::string_view raw_trigger,
    const EventTranslationContext& context) {
    std::string expanded = context.expand_functions(std::string(raw_trigger));
    for (int iter = 0; iter < 32; ++iter) {
        bool replaced = false;
        auto matches = find_sid_tokens(expanded);
        std::set<std::string> tokens;
        std::set<std::string> fn_tokens;
        for (const auto& m : matches) {
            tokens.insert(m.text);
            if (is_followed_by_lparen(expanded, m.end)) {
                fn_tokens.insert(m.text);
            }
        }
        std::vector<std::string> candidates;
        for (const auto& tok : tokens) {
            if (fn_tokens.count(tok) == 0) {
                candidates.push_back(tok);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });
        for (const auto& tok : candidates) {
            if (_is_sbml_time_symbol(tok, &context)) {
                continue;
            }
            if (context.resolve_native_state(tok).has_value() ||
                context.resolve_explicit_rate_rule_expression(tok).has_value()) {
                return std::nullopt;
            }
            auto assign_expr = context.resolve_assignment_rule_expression(tok);
            if (assign_expr.has_value()) {
                std::string repl = "(" + context.expand_functions(*assign_expr) + ")";
                expanded = replace_word_non_call(expanded, tok, repl);
                replaced = true;
            }
        }
        if (!replaced) {
            return expanded;
        }
    }
    return std::nullopt;
}

std::optional<PeriodicTrigTrigger> extract_periodic_trig_trigger(
    std::string_view trigger,
    const EventTranslationContext& context) {
    std::string raw = trim_copy(trigger);
    if (raw.empty()) {
        return std::nullopt;
    }
    auto expanded = _expand_pure_time_trigger(raw, context);
    if (!expanded.has_value()) {
        return std::nullopt;
    }
    std::string normalized = _normalize_native_trigger_boolean(*expanded, context);
    auto comparison = _match_comparison_call(normalized);
    if (!comparison.has_value()) {
        return std::nullopt;
    }
    const std::string& op = comparison->first;
    if (op != "gt" && op != "geq" && op != "lt" && op != "leq") {
        return std::nullopt;
    }
    auto arguments = _split_arguments(comparison->second);
    if (!arguments.has_value() || arguments->size() != 2) {
        return std::nullopt;
    }
    std::string left_text = _strip_outer_parens((*arguments)[0]);
    std::string right_text = _strip_outer_parens((*arguments)[1]);

    struct TrigKey {
        std::string fn;
        double omega = 0.0;
        double phase = 0.0;
        bool operator==(const TrigKey& other) const = default;
    };
    struct TrigAccum {
        std::optional<TrigKey> key;
        double amp = 0.0;
        double offset = 0.0;
    };
    struct AffineTrig {
        std::string fn;
        double omega = 0.0;
        double phase = 0.0;
        double amp = 0.0;
        double offset = 0.0;
    };

    auto parse_affine_trig = [&](std::string_view expr_text) -> std::optional<AffineTrig> {
        auto tree = parse_math_expr(expr_text);
        if (!tree) {
            return std::nullopt;
        }
        std::function<std::optional<TrigAccum>(const MathExprPtr&)> visit =
            [&](const MathExprPtr& node) -> std::optional<TrigAccum> {
            if (!node) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&node->node)) {
                return std::isfinite(num->value)
                           ? std::optional<TrigAccum>(TrigAccum{std::nullopt, 0.0, num->value})
                           : std::nullopt;
            }
            if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
                auto val = _native_fold_term_text(sym->name, context);
                if (val.has_value() && std::isfinite(*val)) {
                    return TrigAccum{std::nullopt, 0.0, *val};
                }
                return std::nullopt;
            }
            if (const auto* call = std::get_if<CallExpr>(&node->node)) {
                std::string fn = ascii_lower(call->func);
                if ((fn == "sin" || fn == "cos") && call->args.size() == 1) {
                    std::string arg_text = unparse_math_expr(call->args[0]);
                    auto aff = _extract_affine_time(arg_text, context);
                    if (aff.has_value() && aff->first != 0.0) {
                        return TrigAccum{TrigKey{std::move(fn), aff->first, aff->second}, 1.0, 0.0};
                    }
                }
                return std::nullopt;
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
                auto inner = visit(un->operand);
                if (!inner.has_value()) return std::nullopt;
                if (un->op == UnaryOpKind::Plus) return inner;
                if (un->op == UnaryOpKind::Minus) {
                    return TrigAccum{inner->key, -inner->amp, -inner->offset};
                }
                return std::nullopt;
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
                auto left = visit(bin->left);
                auto right = visit(bin->right);
                if (!left.has_value() || !right.has_value()) return std::nullopt;
                if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                    double sign = (bin->op == BinOpKind::Add) ? 1.0 : -1.0;
                    if (left->key.has_value() && right->key.has_value() &&
                        !(*left->key == *right->key)) {
                        return std::nullopt;
                    }
                    auto merged_key = left->key.has_value() ? left->key : right->key;
                    return TrigAccum{std::move(merged_key), left->amp + sign * right->amp,
                                     left->offset + sign * right->offset};
                }
                if (bin->op == BinOpKind::Mul) {
                    if (left->key.has_value() && right->key.has_value()) {
                        return std::nullopt;
                    }
                    if (!left->key.has_value()) {
                        return TrigAccum{right->key, left->offset * right->amp,
                                         left->offset * right->offset};
                    }
                    return TrigAccum{left->key, left->amp * right->offset,
                                     left->offset * right->offset};
                }
                if (bin->op == BinOpKind::Div) {
                    if (right->key.has_value() || right->offset == 0.0) {
                        return std::nullopt;
                    }
                    return TrigAccum{left->key, left->amp / right->offset,
                                     left->offset / right->offset};
                }
            }
            return std::nullopt;
        };

        auto parsed = visit(tree);
        if (!parsed.has_value() || !parsed->key.has_value() || parsed->amp == 0.0) {
            return std::nullopt;
        }
        if (!std::isfinite(parsed->key->omega) || !std::isfinite(parsed->key->phase) ||
            !std::isfinite(parsed->amp) || !std::isfinite(parsed->offset)) {
            return std::nullopt;
        }
        return AffineTrig{parsed->key->fn, parsed->key->omega, parsed->key->phase,
                          parsed->amp, parsed->offset};
    };

    auto trig_side = parse_affine_trig(left_text);
    auto rhs_val = _native_fold_term_text(right_text, context);
    std::string eff_op = op;
    if (!trig_side.has_value() || !rhs_val.has_value() || !std::isfinite(*rhs_val)) {
        trig_side = parse_affine_trig(right_text);
        rhs_val = _native_fold_term_text(left_text, context);
        auto rev = _reversed_comparison_operator(op);
        if (!trig_side.has_value() || !rhs_val.has_value() || !std::isfinite(*rhs_val) ||
            !rev.has_value()) {
            return std::nullopt;
        }
        eff_op = std::string(*rev);
    }

    double threshold = (*rhs_val - trig_side->offset) / trig_side->amp;
    if (trig_side->amp < 0.0) {
        eff_op = std::string(*_reversed_comparison_operator(eff_op));
    }
    if (!std::isfinite(threshold) || std::abs(threshold) >= 1.0) {
        return std::nullopt;
    }
    return PeriodicTrigTrigger{trig_side->fn, trig_side->omega, trig_side->phase,
                               std::move(eff_op), threshold};
}

std::optional<TimeTailInterval> _interval_ok(TimeTailInterval value) {
    if (std::isnan(value.lo) || std::isnan(value.hi) || value.lo > value.hi) {
        return std::nullopt;
    }
    return value;
}

TimeTailIntervalParser::TimeTailIntervalParser(
    std::vector<std::string> tokens,
    std::function<std::optional<TimeTailInterval>(const std::string&)> resolve)
    : tokens_(std::move(tokens)), resolve_(std::move(resolve)) {}

std::optional<std::string_view> TimeTailIntervalParser::peek() const noexcept {
    if (position_ >= tokens_.size()) {
        return std::nullopt;
    }
    return std::string_view(tokens_[position_]);
}

std::optional<std::string> TimeTailIntervalParser::take() {
    if (position_ >= tokens_.size()) {
        return std::nullopt;
    }
    return tokens_[position_++];
}

std::optional<TimeTailInterval> TimeTailIntervalParser::parse() {
    auto value = parse_expression();
    if (!value.has_value() || position_ != tokens_.size()) {
        return std::nullopt;
    }
    return value;
}

std::optional<TimeTailInterval> TimeTailIntervalParser::add(TimeTailInterval a,
                                                            TimeTailInterval b) {
    return _interval_ok({a.lo + b.lo, a.hi + b.hi});
}

TimeTailInterval TimeTailIntervalParser::neg(TimeTailInterval a) {
    return {-a.hi, -a.lo};
}

std::optional<TimeTailInterval> TimeTailIntervalParser::mul(TimeTailInterval a,
                                                            TimeTailInterval b) {
    std::array<double, 4> products{a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
    for (double p : products) {
        if (std::isnan(p)) {
            return std::nullopt;
        }
    }
    auto [min_it, max_it] = std::minmax_element(products.begin(), products.end());
    return TimeTailInterval{*min_it, *max_it};
}

std::optional<TimeTailInterval> TimeTailIntervalParser::div(TimeTailInterval a,
                                                            TimeTailInterval b) {
    if (b.lo <= 0.0 && 0.0 <= b.hi) {
        return std::nullopt;
    }
    return mul(a, {1.0 / b.hi, 1.0 / b.lo});
}

std::optional<TimeTailInterval> TimeTailIntervalParser::monotone(
    double (*func)(double), TimeTailInterval a, double lower_open) {
    if (a.lo <= lower_open) {
        return std::nullopt;
    }
    return _interval_ok({func(a.lo), func(a.hi)});
}

TimeTailInterval TimeTailIntervalParser::compare(
    std::string_view op, TimeTailInterval a, TimeTailInterval b) {
    std::string_view eff_op = op;
    if (eff_op == "gt" || eff_op == "geq") {
        std::swap(a, b);
        eff_op = (eff_op == "gt") ? "lt" : "leq";
    }
    bool strict = (eff_op == "lt");
    if (strict ? (a.hi < b.lo) : (a.hi <= b.lo)) {
        return {1.0, 1.0};
    }
    if (strict ? (a.lo >= b.hi) : (a.lo > b.hi)) {
        return {0.0, 0.0};
    }
    return {0.0, 1.0};
}

std::optional<TimeTailInterval> TimeTailIntervalParser::power(
    TimeTailInterval base, TimeTailInterval exponent) {
    if (exponent.lo != exponent.hi || exponent.lo < 0.0 || base.lo < 0.0) {
        return std::nullopt;
    }
    double e = exponent.lo;
    return _interval_ok({std::pow(base.lo, e), std::pow(base.hi, e)});
}

std::optional<TimeTailInterval> TimeTailIntervalParser::parse_expression() {
    auto left = parse_term();
    while (left.has_value()) {
        auto tok = peek();
        if (!tok.has_value() || (*tok != "+" && *tok != "-")) {
            break;
        }
        auto op = take();
        auto right = parse_term();
        if (!right.has_value()) {
            return std::nullopt;
        }
        left = add(*left, (*op == "+") ? *right : neg(*right));
    }
    return left;
}

std::optional<TimeTailInterval> TimeTailIntervalParser::parse_term() {
    auto left = parse_factor();
    while (left.has_value()) {
        auto tok = peek();
        if (!tok.has_value() || (*tok != "*" && *tok != "/")) {
            break;
        }
        auto op = take();
        auto right = parse_factor();
        if (!right.has_value()) {
            return std::nullopt;
        }
        left = (*op == "*") ? mul(*left, *right) : div(*left, *right);
    }
    return left;
}

std::optional<TimeTailInterval> TimeTailIntervalParser::parse_factor() {
    auto base = parse_unary();
    auto tok = peek();
    if (!base.has_value() || !tok.has_value() || *tok != "^") {
        return base;
    }
    take();
    auto exponent = parse_factor();
    return exponent.has_value() ? power(*base, *exponent) : std::nullopt;
}

std::optional<TimeTailInterval> TimeTailIntervalParser::parse_unary() {
    if (auto tok = peek()) {
        if (*tok == "+") {
            take();
            return parse_unary();
        }
        if (*tok == "-") {
            take();
            auto value = parse_unary();
            return value.has_value() ? std::optional<TimeTailInterval>(neg(*value)) : std::nullopt;
        }
    }
    return parse_primary();
}

std::optional<TimeTailInterval> TimeTailIntervalParser::parse_primary() {
    auto token_opt = peek();
    if (!token_opt.has_value()) {
        return std::nullopt;
    }
    std::string_view token = *token_opt;
    if (token == "(") {
        take();
        auto value = parse_expression();
        auto close = take();
        if (!value.has_value() || !close.has_value() || *close != ")") {
            return std::nullopt;
        }
        return value;
    }
    if (is_number_token(token)) {
        std::string num_str(token);
        take();
        char* endptr = nullptr;
        double value = std::strtod(num_str.c_str(), &endptr);
        if (endptr == num_str.c_str() || *endptr != '\0' || !std::isfinite(value)) {
            return std::nullopt;
        }
        return TimeTailInterval{value, value};
    }
    if (!is_sbml_id_token(token)) {
        return std::nullopt;
    }
    bool is_call = (position_ + 1 < tokens_.size() && tokens_[position_ + 1] == "(");
    std::string name_orig = *take();
    if (!is_call) {
        return resolve_ ? resolve_(name_orig) : std::nullopt;
    }
    std::string name = ascii_lower(name_orig);
    take(); // '('
    std::vector<TimeTailInterval> arguments;
    if (auto next = peek(); next.has_value() && *next != ")") {
        while (true) {
            auto arg = parse_expression();
            if (!arg.has_value()) {
                return std::nullopt;
            }
            arguments.push_back(*arg);
            auto sep = peek();
            if (!sep.has_value() || *sep != ",") {
                break;
            }
            take();
        }
    }
    auto close = take();
    if (!close.has_value() || *close != ")") {
        return std::nullopt;
    }
    return call(name, arguments);
}

std::optional<TimeTailInterval> TimeTailIntervalParser::call(
    std::string_view name, const std::vector<TimeTailInterval>& args) {
    if (auto order = _comparison_alias(name); order.has_value() && args.size() == 2) {
        return compare(*order, args[0], args[1]);
    }
    auto is_bool_interval = [](TimeTailInterval iv) -> bool {
        return (iv.lo == 0.0 && iv.hi == 0.0) ||
               (iv.lo == 1.0 && iv.hi == 1.0) ||
               (iv.lo == 0.0 && iv.hi == 1.0);
    };
    if ((name == "and" || name == "or") && !args.empty()) {
        for (const auto& arg : args) {
            if (!is_bool_interval(arg)) {
                return std::nullopt;
            }
        }
        if (name == "and") {
            bool all_one = true;
            for (const auto& arg : args) {
                if (arg.lo == 0.0 && arg.hi == 0.0) return TimeTailInterval{0.0, 0.0};
                if (!(arg.lo == 1.0 && arg.hi == 1.0)) all_one = false;
            }
            return all_one ? TimeTailInterval{1.0, 1.0} : TimeTailInterval{0.0, 1.0};
        }
        bool all_zero = true;
        for (const auto& arg : args) {
            if (arg.lo == 1.0 && arg.hi == 1.0) return TimeTailInterval{1.0, 1.0};
            if (!(arg.lo == 0.0 && arg.hi == 0.0)) all_zero = false;
        }
        return all_zero ? TimeTailInterval{0.0, 0.0} : TimeTailInterval{0.0, 1.0};
    }
    if (name == "not" && args.size() == 1 &&
        ((args[0].lo == 0.0 && args[0].hi == 0.0) || (args[0].lo == 1.0 && args[0].hi == 1.0))) {
        return TimeTailInterval{1.0 - args[0].lo, 1.0 - args[0].lo};
    }
    if (name == "plus" && !args.empty()) {
        std::optional<TimeTailInterval> total = TimeTailInterval{0.0, 0.0};
        for (const auto& arg : args) {
            total = add(*total, arg);
            if (!total.has_value()) return std::nullopt;
        }
        return total;
    }
    if (name == "times" && !args.empty()) {
        std::optional<TimeTailInterval> product = TimeTailInterval{1.0, 1.0};
        for (const auto& arg : args) {
            product = mul(*product, arg);
            if (!product.has_value()) return std::nullopt;
        }
        return product;
    }
    if (name == "minus" && args.size() == 1) {
        return neg(args[0]);
    }
    if (name == "minus" && args.size() == 2) {
        return add(args[0], neg(args[1]));
    }
    if (name == "divide" && args.size() == 2) {
        return div(args[0], args[1]);
    }
    if ((name == "pow" || name == "power") && args.size() == 2) {
        return power(args[0], args[1]);
    }
    if (name == "exp" && args.size() == 1) {
        return monotone(std::exp, args[0], -std::numeric_limits<double>::infinity());
    }
    if (name == "ln" && args.size() == 1) {
        return monotone(std::log, args[0], 0.0);
    }
    if (name == "sqrt" && args.size() == 1 && args[0].lo >= 0.0) {
        return monotone(std::sqrt, args[0], -std::numeric_limits<double>::infinity());
    }
    if (name == "abs" && args.size() == 1) {
        double lo = args[0].lo;
        double hi = args[0].hi;
        if (lo >= 0.0) return TimeTailInterval{lo, hi};
        if (hi <= 0.0) return TimeTailInterval{-hi, -lo};
        return TimeTailInterval{0.0, std::max(-lo, hi)};
    }
    return std::nullopt;
}

std::optional<bool> _pure_time_trigger_truth_on_tail(
    std::string_view expanded,
    const std::function<bool(const std::string&)>& is_time,
    const std::function<std::optional<double>(const std::string&)>& resolve_constant,
    double time_lower) {
    auto tokens = _tokenize(expanded);
    if (!tokens.has_value() || tokens->empty()) {
        return std::nullopt;
    }
    auto resolve = [&](const std::string& identifier) -> std::optional<TimeTailInterval> {
        if (is_time(identifier)) {
            return TimeTailInterval{time_lower, std::numeric_limits<double>::infinity()};
        }
        auto val = resolve_constant(identifier);
        if (!val.has_value() || !std::isfinite(*val)) {
            return std::nullopt;
        }
        return TimeTailInterval{*val, *val};
    };
    auto bounds = TimeTailIntervalParser(std::move(*tokens), resolve).parse();
    if (!bounds.has_value()) {
        return std::nullopt;
    }
    if (bounds->lo == 0.0 && bounds->hi == 0.0) {
        return false;
    }
    if (bounds->lo > 0.0 || bounds->hi < 0.0) {
        return true;
    }
    return std::nullopt;
}

std::optional<std::vector<std::pair<std::string, bool>>> _pure_time_trigger_crossings(
    const SBMLEvent& event,
    const EventTranslationContext& context,
    double delay_seconds,
    bool delay_is_dynamic) {
    std::string raw_trigger = trim_copy(event.trigger);
    if (raw_trigger.empty()) {
        return std::nullopt;
    }
    auto expanded_opt = _expand_pure_time_trigger(raw_trigger, context);
    if (!expanded_opt.has_value()) {
        return std::nullopt;
    }
    const std::string& expanded = *expanded_opt;

    if (contains_disallowed_pure_time_call(expanded)) {
        return std::nullopt;
    }

    for (const auto& m : find_sid_tokens(expanded)) {
        if (is_followed_by_lparen(expanded, m.end)) {
            continue;
        }
        if (_is_sbml_time_symbol(m.text, &context) ||
            iequals(m.text, "pi") || iequals(m.text, "exponentiale") ||
            iequals(m.text, "true") || iequals(m.text, "false")) {
            continue;
        }
        if (context.resolve_native_state(m.text).has_value() ||
            context.resolve_explicit_rate_rule_expression(m.text).has_value() ||
            context.resolve_assignment_rule_expression(m.text).has_value()) {
            return std::nullopt;
        }
        if (!context.is_compile_time_constant(m.text)) {
            auto cval = context.resolve_constant(m.text);
            if (!cval.has_value() || !std::isfinite(*cval)) {
                return std::nullopt;
            }
        }
    }

    auto eval_at = [&](double t_val) -> std::optional<bool> {
        auto resolve = [&](const std::string& identifier) -> std::optional<double> {
            if (_is_sbml_time_symbol(identifier, &context)) {
                return t_val;
            }
            if (identifier == "pi") {
                return std::numbers::pi;
            }
            if (identifier == "exponentiale") {
                return std::numbers::e;
            }
            if (context.is_compile_time_constant(identifier)) {
                return context.resolve_param(identifier);
            }
            return context.resolve_constant(identifier);
        };
        auto val = fold_numeric(expanded, resolve);
        if (!val.has_value() || !std::isfinite(*val)) {
            return std::nullopt;
        }
        return *val != 0.0;
    };

    auto v0_opt = eval_at(0.0);
    if (!v0_opt.has_value()) {
        return std::nullopt;
    }
    bool v0 = *v0_opt;

    double horizon = std::max(context.base_t_end > 0.0 ? context.base_t_end : 10.0, 10.0);
    int n_grid = std::max(2000, static_cast<int>(std::ceil(horizon * 200.0)));

    struct Crossing {
        std::string trig_str;
        bool init_val = false;
        double time = 0.0;
    };
    std::vector<Crossing> crossings;
    std::vector<std::pair<double, bool>> falling_edges;

    if (event.trigger_initial_value == false && v0) {
        crossings.push_back({"time >= 0", false, 0.0});
    }

    double prev_t = 0.0;
    bool prev_v = v0;
    for (int k = 1; k <= n_grid; ++k) {
        double cur_t = horizon * (static_cast<double>(k) / static_cast<double>(n_grid));
        auto cur_v_opt = eval_at(cur_t);
        if (!cur_v_opt.has_value()) {
            return std::nullopt;
        }
        bool cur_v = *cur_v_opt;
        if (!prev_v && cur_v) {
            double lo = prev_t;
            double hi = cur_t;
            for (int iter = 0; iter < 60; ++iter) {
                double mid = 0.5 * (lo + hi);
                auto mv = eval_at(mid);
                if (!mv.has_value()) return std::nullopt;
                if (*mv) hi = mid;
                else lo = mid;
            }
            double t_cross = 0.5 * (lo + hi);
            auto v_cross = eval_at(t_cross);
            if (!v_cross.has_value()) return std::nullopt;
            if (crossings.empty() || std::abs(t_cross - crossings.back().time) > 1e-12) {
                if (t_cross <= 1e-15 && !v0) {
                    crossings.push_back({"time > 0", true, 0.0});
                } else {
                    std::string op_str = *v_cross ? ">=" : ">";
                    crossings.push_back(
                        {"time " + op_str + " " + _format_number(t_cross), true, t_cross});
                }
            }
        } else if (prev_v && !cur_v) {
            double lo = prev_t;
            double hi = cur_t;
            for (int iter = 0; iter < 60; ++iter) {
                double mid = 0.5 * (lo + hi);
                auto mv = eval_at(mid);
                if (!mv.has_value()) return std::nullopt;
                if (*mv) lo = mid;
                else hi = mid;
            }
            double t_fall = 0.5 * (lo + hi);
            auto v_fall = eval_at(t_fall);
            if (!v_fall.has_value()) return std::nullopt;
            if (falling_edges.empty() || std::abs(t_fall - falling_edges.back().first) > 1e-12) {
                falling_edges.emplace_back(t_fall, *v_fall);
            }
        }
        prev_t = cur_t;
        prev_v = cur_v;
    }

    if (!context.horizon_specified) {
        auto resolve_constant = [&](const std::string& identifier) -> std::optional<double> {
            if (identifier == "pi") {
                return std::numbers::pi;
            }
            if (identifier == "exponentiale") {
                return std::numbers::e;
            }
            if (context.is_compile_time_constant(identifier)) {
                return context.resolve_param(identifier);
            }
            return context.resolve_constant(identifier);
        };
        auto tail = _pure_time_trigger_truth_on_tail(
            expanded,
            [&](const std::string& ident) { return _is_sbml_time_symbol(ident, &context); },
            resolve_constant,
            horizon);
        if (!tail.has_value() || *tail != prev_v) {
            return std::nullopt;
        }
    }

    if (event.trigger_persistent == false && delay_is_dynamic) {
        std::vector<Crossing> windowed;
        windowed.reserve(crossings.size());
        for (const auto& c : crossings) {
            const std::pair<double, bool>* matching_fall = nullptr;
            for (const auto& fe : falling_edges) {
                if (fe.first > c.time + 1e-12) {
                    matching_fall = &fe;
                    break;
                }
            }
            if (matching_fall != nullptr) {
                std::string fall_op = matching_fall->second ? "<=" : "<";
                windowed.push_back(Crossing{
                    "(" + c.trig_str + ") && (time " + fall_op + " " +
                        _format_number(matching_fall->first) + ")",
                    c.init_val,
                    c.time,
                });
            } else {
                windowed.push_back(c);
            }
        }
        crossings = std::move(windowed);
    } else if (event.trigger_persistent == false && delay_seconds > 0.0) {
        std::vector<Crossing> filtered;
        for (const auto& c : crossings) {
            bool stayed_true = true;
            for (int step = 1; step <= 32; ++step) {
                double probe = c.time + delay_seconds * (static_cast<double>(step) / 32.0);
                auto pv = eval_at(probe);
                if (!pv.has_value() || !*pv) {
                    stayed_true = false;
                    break;
                }
            }
            if (stayed_true) {
                filtered.push_back(c);
            }
        }
        crossings = std::move(filtered);
    }

    if (crossings.empty()) {
        return std::nullopt;
    }
    std::vector<std::pair<std::string, bool>> out;
    out.reserve(crossings.size());
    for (auto& c : crossings) {
        out.emplace_back(std::move(c.trig_str), c.init_val);
    }
    return out;
}

} // namespace bng::atomizer
