#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace bng::atomizer {

struct BngXmlMessage {
    std::string level = "INFO";
    std::string code;
    std::string message;

    bool operator==(const BngXmlMessage& other) const = default;
};

struct BngXmlConversionResult {
    std::string bngl;
    std::vector<BngXmlMessage> messages;
};

/**
 * Convert BioNetGen BNG-XML (BNG-SBML extension) text into a BNGL model string,
 * also returning diagnostic messages (`BNGXML001`, `BNGXML002`).
 *
 * Throws `std::runtime_error` if the XML fails to parse, and
 * `std::invalid_argument` if no `<model>` element is found.
 */
BngXmlConversionResult convert_bng_xml_to_bngl_with_diagnostics(std::string_view xml);

/**
 * Convert BioNetGen BNG-XML (BNG-SBML extension) text into a BNGL model string.
 */
std::string convert_bng_xml_to_bngl(std::string_view xml);

} // namespace bng::atomizer
