#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "atomizer/ir.hpp"

class TiXmlElement;

namespace bng::atomizer {

inline constexpr double SBML_AVOGADRO_VALUE = 6.02214179e23;
inline constexpr std::string_view TIME_CSYMBOL_TOKEN = "__sbml_time_csymbol__";
inline constexpr std::string_view SBML_CSYMBOL_TIME = "__sbml_csymbol_time__";

// Resolve an SBML <csymbol> element's definitionURL to its canonical kind
// ("time", "avogadro", "delay", "rateOf", "distrib_normal", ..., or "").
std::string csymbol_kind(const TiXmlElement* element);

// Translate a MathML subtree into the atomizer's infix/function formula string.
std::string mathml_to_formula(const TiXmlElement* element, bool parenthesize = false);

// Extract formula from a parent SBML element's <math> child (or `formula` attribute fallback).
std::string extract_xml_math(const TiXmlElement* parent);

// Extract <bvar> parameter names from a <lambda> (or enclosing <math>) element.
std::vector<std::string> extract_lambda_arguments(const TiXmlElement* math_or_lambda);

// Evaluate a static arithmetic/builtin/user-function formula expression.
// Returns std::nullopt if any symbol/function is dynamic, cyclic, non-numeric, or non-finite.
std::optional<double> evaluate_static_arithmetic(
    std::string_view expression,
    const std::unordered_map<std::string, double>& symbols,
    const OrderedMap<std::string, SBMLFunctionDefinition>* functions = nullptr,
    const std::vector<std::string>& function_stack = {});

// Evaluate a literal Boolean <constraint> element without model symbols.
std::optional<bool> evaluate_constant_constraint(const TiXmlElement* constraint);

// Collect MathML import diagnostics (undefined apply operators, gcd/lcm, invalid <cn><sep/>).
std::vector<SBMLImportWarning> collect_mathml_import_warnings(const TiXmlElement* root);

} // namespace bng::atomizer
