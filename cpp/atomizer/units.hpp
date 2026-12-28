#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "atomizer/ir.hpp"

namespace bng::atomizer {

inline constexpr int SCALING_PRECISION = 60;

/**
 * Compact 60-digit base-10 arbitrary-precision floating-point decimal matching
 * Python's `decimal.Decimal` under `prec = 60` (round-half-even).
 */
struct Decimal60 {
    bool negative = false;
    std::vector<uint32_t> limbs; // little-endian base 10^9
    int64_t exp10 = 0;

    static Decimal60 zero();
    static Decimal60 one();
    static Decimal60 pow10(int64_t exponent);

    // Exact IEEE-754 double -> base-10 (matches Python `Decimal(float_val)`).
    static std::optional<Decimal60> from_double_exact(double value);
    // Shortest round-trip repr -> base-10 (matches Python `Decimal(repr(val))`).
    static std::optional<Decimal60> from_double_repr(double value);
    static std::optional<Decimal60> from_string(std::string_view text);

    bool is_zero() const noexcept;
    double to_double() const;
    std::string to_string() const;

    Decimal60 operator*(const Decimal60& rhs) const;
    Decimal60 operator/(const Decimal60& rhs) const;
    Decimal60 pow_int(int64_t exponent) const;
};

/**
 * Standard SBML built-in unit definitions fallback map (mole, item, litre,
 * second, metre, kilogram, dimensionless).
 */
const OrderedMap<std::string, std::vector<SBMLUnit>>& default_unit_definitions();

/**
 * Return `Π (multiplier * 10**scale)**exponent` for one unit definition.
 */
double unit_conversion_factor(const std::vector<SBMLUnit>& terms);

/**
 * Return the exact 60-digit decimal conversion factor of one unit definition,
 * or std::nullopt when any exponent/scale is non-integral or invalid.
 */
std::optional<Decimal60> decimal_conversion_factor(const std::vector<SBMLUnit>& terms);

/**
 * Resolve a declared unit id, treating unknown/base units as a no-op (1.0).
 */
double resolve_unit_factor(std::string_view unit_id, const SBMLModel& model);

/**
 * Resolve a declared unit id into its exact 60-digit decimal factor.
 */
std::optional<Decimal60> resolve_decimal_unit_factor(std::string_view unit_id,
                                                     const SBMLModel& model);

/**
 * Scale a value by an exact decimal factor and round the product once to double.
 */
double scaled_value(double value,
                    const std::optional<Decimal60>& factor,
                    double fallback = 1.0);

/**
 * Inline SBML function definitions in an expression using bounded call expansion
 * (matching `writer.py::inline_sbml_functions`).
 */
std::string inline_sbml_functions(
    std::string_view expression,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions);

/**
 * Scale parsed SBML values into SI-base units in place and return audit warnings.
 * Throws std::runtime_error if normalized flux scaling or unresolved function
 * call scaling is not losslessly representable.
 */
std::vector<SBMLImportWarning> apply_unit_scaling(SBMLModel& model);

} // namespace bng::atomizer
