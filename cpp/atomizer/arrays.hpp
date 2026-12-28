#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "atomizer/ir.hpp"

class TiXmlElement;

namespace bng::atomizer {

class XmlDocument;

inline constexpr std::string_view ARRAYS_NAMESPACE_V1 =
    "http://www.sbml.org/sbml/level3/version1/arrays/version1";
inline constexpr std::size_t MAX_FLATTENED_ELEMENTS = 100000;

class ArraysFlatteningError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ArraysFlattenResult {
    std::string sbml_xml;
    std::vector<SBMLImportWarning> warnings;
    bool flattened_any = false;
    std::optional<std::string> error;
};

// Return true if the SBML document contains active `arrays` elements/attributes
// (outside Core <annotation>/<notes>) or MathML <vector>/<selector> nodes.
bool has_arrays_constructs(std::string_view sbml_xml);
bool has_arrays_constructs(const XmlDocument& doc);
bool has_arrays_constructs(const TiXmlElement* root);

// Statically flatten an SBML Level 3 `arrays` v1 XML string into Core SBML.
// Returns the original `sbml_xml` unchanged when no active arrays constructs exist.
// Throws ArraysFlatteningError on any invalid, ambiguous, or non-static construct.
// If `warnings` is non-null and arrays constructs were flattened, appends an
// `arraysFlattened` (severity="info") SBMLImportWarning.
std::string flatten_arrays_sbml(
    std::string_view sbml_xml,
    std::vector<SBMLImportWarning>* warnings = nullptr);

// Non-throwing wrapper mirroring `flatten_comp_package` / Python `flatten_arrays_package`.
// Never throws ArraysFlatteningError: on failure returns original XML, `error` set,
// and an `arraysFlattening` (severity="dropped") warning in `warnings`.
ArraysFlattenResult flatten_arrays_package(std::string_view sbml_xml);
ArraysFlattenResult flatten_arrays_package(const XmlDocument& doc);
ArraysFlattenResult flatten_arrays_package(const TiXmlElement* root);

} // namespace bng::atomizer
