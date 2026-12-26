#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "nfsim/NFinput/TinyXML/tinyxml.h"

namespace bng::atomizer {

/**
 * Normalize raw XML bytes to UTF-8 and rewrite any XML declaration encoding
 * attribute to UTF-8 before parsing with TinyXML (`TIXML_ENCODING_UTF8`).
 *
 * Handles:
 * - UTF-8 BOM stripping (`EF BB BF`)
 * - UTF-16 LE / BE (with BOM or heuristic detection) -> UTF-8
 * - ISO-8859-1 / Latin-1 / Windows-1252 declarations -> UTF-8
 * - Embedded NUL byte rejection
 */
bool normalize_xml_encoding(std::string_view raw_xml,
                            std::string& out_utf8,
                            std::string& error);

/**
 * Scoped XML namespace bindings (`xmlns` default namespace and `xmlns:prefix`
 * mappings) tracked down an element traversal stack.
 */
struct XmlNsScope {
    std::string default_ns;
    std::unordered_map<std::string, std::string> prefixes;

    XmlNsScope push_element(const TiXmlElement* elem) const;
    std::string resolve_prefix(std::string_view prefix) const;
};

/**
 * Owning wrapper around a TinyXML document parsed with UTF-8 normalization
 * and whitespace preservation (`SetCondenseWhiteSpace(false)`).
 */
class XmlDocument {
public:
    XmlDocument() = default;

    bool parse(std::string_view raw_xml, std::string& error);

    const TiXmlDocument& raw_doc() const noexcept { return doc_; }
    TiXmlDocument& raw_doc() noexcept { return doc_; }
    const TiXmlElement* root() const noexcept { return doc_.RootElement(); }
    TiXmlElement* root() noexcept { return doc_.RootElement(); }
    const std::string& normalized_xml() const noexcept { return normalized_xml_; }

private:
    TiXmlDocument doc_;
    std::string normalized_xml_;
};

// Tag / QName inspection
std::string_view raw_name(const TiXmlElement* elem);
std::string_view tag_prefix(std::string_view qname);
std::string_view tag_local_name(std::string_view qname);
std::string_view local_name(const TiXmlElement* elem);

// Namespace / SBML package resolution
XmlNsScope resolve_ns_scope(const TiXmlElement* elem);
std::string namespace_uri(const TiXmlElement* elem, const XmlNsScope& scope);
std::string namespace_uri(const TiXmlElement* elem);
std::string package_name(std::string_view ns_uri);
std::string element_package(const TiXmlElement* elem, const XmlNsScope& scope);
std::string element_package(const TiXmlElement* elem);

// Attribute access
std::optional<std::string> attribute_opt(const TiXmlElement* elem,
                                         std::string_view local_name,
                                         std::string_view ns_hint = {},
                                         const XmlNsScope* scope = nullptr);

std::string attribute(const TiXmlElement* elem,
                      std::string_view local_name,
                      std::string_view ns_hint = {},
                      const std::string& default_val = {},
                      const XmlNsScope* scope = nullptr);

bool has_attribute(const TiXmlElement* elem,
                   std::string_view local_name,
                   std::string_view ns_hint = {},
                   const XmlNsScope* scope = nullptr);

// Child traversal
std::vector<const TiXmlElement*> children(const TiXmlElement* elem,
                                          std::string_view local_name_filter = {},
                                          std::string_view ns_or_pkg_filter = {},
                                          const XmlNsScope* scope = nullptr);

const TiXmlElement* first_child(const TiXmlElement* elem,
                                std::string_view local_name_filter = {},
                                std::string_view ns_or_pkg_filter = {},
                                const XmlNsScope* scope = nullptr);

// Text & XML serialization
// Concatenates all direct TiXmlText / CDATA children across comments.
std::string direct_text(const TiXmlElement* elem);

// Concatenates all descendant TiXmlText / CDATA nodes in document order (like ElementTree.itertext()).
std::string text_content(const TiXmlElement* elem);

// Serializes an element and its subtree to compact XML.
std::string serialize_element(const TiXmlElement* elem);

// Serializes all direct child elements matching `child_local_name`, joined by '\n'.
std::string raw_child_xml(const TiXmlElement* elem, std::string_view child_local_name);

// SBML L3 Core SId validation: [A-Za-z_][A-Za-z0-9_]*
bool is_valid_sid(std::string_view id) noexcept;

} // namespace bng::atomizer
