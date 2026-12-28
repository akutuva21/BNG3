#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "atomizer/ir.hpp"

class TiXmlElement;

namespace bng::atomizer {

inline constexpr const char* METADATA_PACKAGE_NAMES[] = {"layout", "render", "groups"};

const OrderedMap<std::string, std::string>& default_package_namespaces();

// Base64 helpers (used for <bng:sourceMetadata encoding="base64">)
std::string base64_encode(std::string_view input);
std::optional<std::string> base64_decode(std::string_view input, bool strict = true);

// Extract raw <bng:sourceMetadata> JSON payload from a <model> element's <annotation>.
std::string extract_source_metadata_payload(const TiXmlElement* model_elem);

// Extract lossless structured + raw XML metadata for layout, render, and groups
// as a JSON object string (returns "" when none of the three packages are present).
std::string extract_package_metadata_json(
    const TiXmlElement* root,
    const OrderedMap<std::string, std::string>& declared_packages = {},
    const OrderedMap<std::string, bool>& package_required = {},
    const OrderedMap<std::string, int>& package_counts = {});

// Recover preserved layout/render/groups JSON object from a sourceMetadata payload JSON string.
// Returns "" if no valid packageMetadata is found.
std::string recover_package_metadata_from_payload(std::string_view payload_text);

// Re-attach preserved layout/render/groups XML blocks onto an L3 SBML XML string.
// Level 2 documents and already-attached documents are returned unchanged.
std::string attach_preserved_package_metadata(std::string_view sbml_xml,
                                              std::string_view source_metadata_json);

// Return deterministic summary JSON matching metadata.py::source_metadata_summary().
std::string source_metadata_summary_json(const SBMLModel& model);

// Return compact machine-readable JSON payload suitable for BNGL comments
// matching metadata.py::metadata_payload().
std::string metadata_payload_json(const SBMLModel& model);

// Serialize source metadata for the executable SBML writer channel
// matching metadata.py::source_metadata_payload() (compact sorted-key JSON, or "").
std::string source_metadata_payload(const SBMLModel& model);

} // namespace bng::atomizer
