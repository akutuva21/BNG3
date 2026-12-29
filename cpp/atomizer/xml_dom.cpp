#include "atomizer/xml_dom.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <mutex>

namespace bng::atomizer {

namespace {

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool transcode_utf16(std::string_view bytes,
                     bool little_endian,
                     std::string& out,
                     std::string& error) {
    if (bytes.size() % 2 != 0) {
        error = "Truncated UTF-16 XML input (odd byte length)";
        return false;
    }
    out.clear();
    out.reserve(bytes.size());
    auto read_u16 = [&](std::size_t idx) -> uint16_t {
        uint8_t b0 = static_cast<uint8_t>(bytes[idx]);
        uint8_t b1 = static_cast<uint8_t>(bytes[idx + 1]);
        return little_endian
            ? static_cast<uint16_t>(b0 | (static_cast<uint16_t>(b1) << 8))
            : static_cast<uint16_t>((static_cast<uint16_t>(b0) << 8) | b1);
    };
    std::size_t i = 0;
    while (i + 1 < bytes.size()) {
        uint16_t w1 = read_u16(i);
        i += 2;
        if (w1 == 0xFEFF && out.empty()) {
            continue;
        }
        if (w1 >= 0xD800 && w1 <= 0xDBFF) {
            if (i + 1 >= bytes.size()) {
                error = "Truncated UTF-16 surrogate pair in XML input";
                return false;
            }
            uint16_t w2 = read_u16(i);
            if (w2 < 0xDC00 || w2 > 0xDFFF) {
                error = "Invalid UTF-16 surrogate pair in XML input";
                return false;
            }
            i += 2;
            uint32_t cp = 0x10000 + (((static_cast<uint32_t>(w1) - 0xD800) << 10) |
                                     (static_cast<uint32_t>(w2) - 0xDC00));
            append_utf8_codepoint(out, cp);
        } else if (w1 >= 0xDC00 && w1 <= 0xDFFF) {
            error = "Unpaired UTF-16 low surrogate in XML input";
            return false;
        } else {
            if (w1 == 0) {
                error = "Embedded NUL character in UTF-16 XML input";
                return false;
            }
            append_utf8_codepoint(out, w1);
        }
    }
    return true;
}

uint32_t cp1252_to_codepoint(uint8_t b) noexcept {
    static constexpr uint16_t kTable[32] = {
        0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
        0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F,
        0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
        0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
    };
    if (b >= 0x80 && b <= 0x9F) {
        return kTable[b - 0x80];
    }
    return b;
}

std::string transcode_latin1_or_cp1252(std::string_view input, bool cp1252) {
    std::string out;
    out.reserve(input.size() + input.size() / 8);
    for (unsigned char b : input) {
        if (b < 0x80) {
            out.push_back(static_cast<char>(b));
        } else {
            append_utf8_codepoint(out, cp1252 ? cp1252_to_codepoint(b) : static_cast<uint32_t>(b));
        }
    }
    return out;
}

struct XmlDeclEncodingSpan {
    bool found = false;
    std::string encoding_lower;
    std::size_t val_start = 0;
    std::size_t val_end = 0;
};

XmlDeclEncodingSpan find_xml_decl_encoding(std::string_view s) {
    XmlDeclEncodingSpan span;
    std::size_t pos = 0;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
    if (pos + 5 > s.size() || s.substr(pos, 5) != "<?xml") {
        return span;
    }
    if (pos + 5 < s.size() && !std::isspace(static_cast<unsigned char>(s[pos + 5]))) {
        return span;
    }
    std::size_t decl_end = s.find("?>", pos + 5);
    if (decl_end == std::string_view::npos) {
        return span;
    }
    std::string_view decl = s.substr(pos, decl_end - pos);
    // Search for `encoding` attribute inside XML declaration
    for (std::size_t i = 5; i + 8 < decl.size(); ++i) {
        if (std::isspace(static_cast<unsigned char>(decl[i - 1])) &&
            ascii_lower(decl.substr(i, 8)) == "encoding") {
            std::size_t j = i + 8;
            while (j < decl.size() && std::isspace(static_cast<unsigned char>(decl[j]))) {
                ++j;
            }
            if (j < decl.size() && decl[j] == '=') {
                ++j;
                while (j < decl.size() && std::isspace(static_cast<unsigned char>(decl[j]))) {
                    ++j;
                }
                if (j < decl.size() && (decl[j] == '"' || decl[j] == '\'')) {
                    char quote = decl[j];
                    std::size_t v_start = j + 1;
                    std::size_t v_end = decl.find(quote, v_start);
                    if (v_end != std::string_view::npos) {
                        span.found = true;
                        span.val_start = pos + v_start;
                        span.val_end = pos + v_end;
                        span.encoding_lower = ascii_lower(trim_sv(decl.substr(v_start, v_end - v_start)));
                        return span;
                    }
                }
            }
        }
    }
    return span;
}

std::mutex& tinyxml_parse_mutex() {
    static std::mutex mtx;
    return mtx;
}

class CondenseWhiteSpaceGuard {
public:
    explicit CondenseWhiteSpaceGuard(bool value)
        : lock_(tinyxml_parse_mutex()),
          prev_(TiXmlBase::IsWhiteSpaceCondensed()) {
        TiXmlBase::SetCondenseWhiteSpace(value);
    }
    ~CondenseWhiteSpaceGuard() {
        TiXmlBase::SetCondenseWhiteSpace(prev_);
    }
    CondenseWhiteSpaceGuard(const CondenseWhiteSpaceGuard&) = delete;
    CondenseWhiteSpaceGuard& operator=(const CondenseWhiteSpaceGuard&) = delete;

private:
    std::unique_lock<std::mutex> lock_;
    bool prev_;
};

void collect_text_recursive(const TiXmlNode* node, std::string& out) {
    if (node == nullptr) return;
    for (const TiXmlNode* child = node->FirstChild(); child != nullptr; child = child->NextSibling()) {
        if (const TiXmlText* txt = child->ToText()) {
            out += txt->ValueStr();
        } else if (const TiXmlElement* elem = child->ToElement()) {
            collect_text_recursive(elem, out);
        }
    }
}

bool match_ns_or_pkg(const std::string& uri, std::string_view filter) {
    if (filter.empty()) return true;
    if (uri == filter) return true;
    return package_name(uri) == filter;
}

std::string make_xml_parse_error(const TiXmlDocument& doc) {
    std::string msg = "XML parse error";
    if (doc.ErrorDesc() && doc.ErrorDesc()[0] != '\0') {
        msg += ": ";
        msg += doc.ErrorDesc();
    }
    if (doc.ErrorRow() > 0) {
        msg += " (line " + std::to_string(doc.ErrorRow()) +
               ", col " + std::to_string(doc.ErrorCol()) + ")";
    }
    return msg;
}

} // namespace

bool normalize_xml_encoding(std::string_view raw_xml,
                            std::string& out_utf8,
                            std::string& error) {
    out_utf8.clear();
    error.clear();

    if (raw_xml.empty()) {
        error = "Empty XML input";
        return false;
    }

    std::string working;
    // Strip UTF-8 BOM
    if (raw_xml.size() >= 3 &&
        static_cast<unsigned char>(raw_xml[0]) == 0xEF &&
        static_cast<unsigned char>(raw_xml[1]) == 0xBB &&
        static_cast<unsigned char>(raw_xml[2]) == 0xBF) {
        raw_xml.remove_prefix(3);
        working.assign(raw_xml);
    } else if (raw_xml.size() >= 2 &&
               static_cast<unsigned char>(raw_xml[0]) == 0xFF &&
               static_cast<unsigned char>(raw_xml[1]) == 0xFE) {
        // UTF-16 LE BOM
        if (!transcode_utf16(raw_xml.substr(2), true, working, error)) {
            return false;
        }
    } else if (raw_xml.size() >= 2 &&
               static_cast<unsigned char>(raw_xml[0]) == 0xFE &&
               static_cast<unsigned char>(raw_xml[1]) == 0xFF) {
        // UTF-16 BE BOM
        if (!transcode_utf16(raw_xml.substr(2), false, working, error)) {
            return false;
        }
    } else if (raw_xml.size() >= 4 && raw_xml[0] == '<' && raw_xml[1] == '\0' &&
               raw_xml[2] != '\0' && raw_xml[3] == '\0') {
        // Heuristic UTF-16 LE without BOM
        if (!transcode_utf16(raw_xml, true, working, error)) {
            return false;
        }
    } else if (raw_xml.size() >= 4 && raw_xml[0] == '\0' && raw_xml[1] == '<' &&
               raw_xml[2] == '\0' && raw_xml[3] != '\0') {
        // Heuristic UTF-16 BE without BOM
        if (!transcode_utf16(raw_xml, false, working, error)) {
            return false;
        }
    } else {
        working.assign(raw_xml);
    }

    if (working.find('\0') != std::string::npos) {
        error = "XML input contains embedded NUL byte or unsupported multi-byte encoding";
        return false;
    }

    XmlDeclEncodingSpan decl = find_xml_decl_encoding(working);
    if (decl.found && !decl.encoding_lower.empty()) {
        const std::string& enc = decl.encoding_lower;
        if (enc == "iso-8859-1" || enc == "iso8859-1" || enc == "latin1" ||
            enc == "latin-1" || enc == "l1") {
            working = transcode_latin1_or_cp1252(working, false);
            decl = find_xml_decl_encoding(working);
        } else if (enc == "windows-1252" || enc == "cp1252") {
            working = transcode_latin1_or_cp1252(working, true);
            decl = find_xml_decl_encoding(working);
        } else if (enc == "utf-8" || enc == "utf8" ||
                   enc == "us-ascii" || enc == "ascii" ||
                   enc == "utf-16" || enc == "utf-16le" || enc == "utf-16be" ||
                   enc == "utf16") {
            // Valid or already transcoded to UTF-8 above
        } else {
            error = "Unsupported XML character encoding: " + enc;
            return false;
        }
        if (decl.found) {
            working.replace(decl.val_start, decl.val_end - decl.val_start, "UTF-8");
        }
    }

    out_utf8 = std::move(working);
    return true;
}

namespace {

void apply_element_xmlns(const TiXmlElement* elem, XmlNsScope& scope) {
    if (elem == nullptr) return;
    for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
        const std::string& name = attr->NameTStr();
        if (name.size() >= 5 && name[0] == 'x' && name.compare(0, 5, "xmlns") == 0) {
            if (name.size() == 5) {
                scope.default_ns = attr->ValueStr();
            } else if (name.size() > 6 && name[5] == ':') {
                scope.prefixes[name.substr(6)] = attr->ValueStr();
            }
        }
    }
}

bool element_has_xmlns_attr(const TiXmlElement* elem) noexcept {
    if (elem == nullptr) return false;
    for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
        const std::string& name = attr->NameTStr();
        if (name.size() >= 5 && name[0] == 'x' && name.compare(0, 5, "xmlns") == 0 &&
            (name.size() == 5 || (name.size() > 6 && name[5] == ':'))) {
            return true;
        }
    }
    return false;
}

} // namespace

XmlNsScope XmlNsScope::push_element(const TiXmlElement* elem) const {
    XmlNsScope next = *this;
    apply_element_xmlns(elem, next);
    return next;
}

std::string XmlNsScope::resolve_prefix(std::string_view prefix) const {
    if (prefix.empty()) {
        return default_ns;
    }
    auto it = prefixes.find(std::string(prefix));
    if (it != prefixes.end()) {
        return it->second;
    }
    return {};
}

bool XmlDocument::parse(std::string_view raw_xml, std::string& error) {
    doc_.Clear();
    normalized_xml_.clear();
    error.clear();

    if (!normalize_xml_encoding(raw_xml, normalized_xml_, error)) {
        return false;
    }

    CondenseWhiteSpaceGuard guard(false);
    doc_.Parse(normalized_xml_.c_str(), nullptr, TIXML_ENCODING_UTF8);
    if (doc_.Error()) {
        error = make_xml_parse_error(doc_);
        return false;
    }
    if (doc_.RootElement() == nullptr) {
        error = "XML document has no root element";
        return false;
    }
    return true;
}

std::string_view raw_name(const TiXmlElement* elem) {
    if (elem == nullptr) return {};
    return elem->ValueStr();
}

std::string_view tag_prefix(std::string_view qname) {
    std::size_t colon = qname.find(':');
    if (colon == std::string_view::npos) return {};
    return qname.substr(0, colon);
}

std::string_view tag_local_name(std::string_view qname) {
    std::size_t colon = qname.rfind(':');
    if (colon == std::string_view::npos) return qname;
    return qname.substr(colon + 1);
}

std::string_view local_name(const TiXmlElement* elem) {
    return tag_local_name(raw_name(elem));
}

XmlNsScope resolve_ns_scope(const TiXmlElement* elem) {
    std::vector<const TiXmlElement*> chain;
    for (const TiXmlNode* cur = elem; cur != nullptr; cur = cur->Parent()) {
        if (const TiXmlElement* el = cur->ToElement()) {
            chain.push_back(el);
        }
    }
    XmlNsScope scope;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        apply_element_xmlns(*it, scope);
    }
    return scope;
}

std::string namespace_uri(const TiXmlElement* elem, const XmlNsScope& scope) {
    if (elem == nullptr) return {};
    std::string_view pfx = tag_prefix(raw_name(elem));
    return scope.resolve_prefix(pfx);
}

std::string namespace_uri(const TiXmlElement* elem) {
    if (elem == nullptr) return {};
    return namespace_uri(elem, resolve_ns_scope(elem));
}

std::string package_name(std::string_view ns_uri) {
    if (ns_uri.empty()) return {};
    if (ns_uri == "http://www.w3.org/1998/Math/MathML") {
        return "mathml";
    }
    if (ns_uri == "http://www.w3.org/1999/02/22-rdf-syntax-ns#") {
        return "rdf";
    }
    if (ns_uri == "http://biomodels.net/biology-qualifiers/") {
        return "bqbiol";
    }
    if (ns_uri == "http://biomodels.net/model-qualifiers/") {
        return "bqmodel";
    }
    if (ns_uri == "http://www.w3.org/2001/XMLSchema-instance") {
        return "xsi";
    }
    if (ns_uri == "http://www.w3.org/1999/xhtml") {
        return "xhtml";
    }
    std::string lower = ascii_lower(ns_uri);
    // Core SBML namespaces (L1/L2/L3)
    if (lower.find("://www.sbml.org/sbml/level") != std::string::npos) {
        // Match .../sbml/level3/versionN/<pkg>/versionM
        const std::string marker = "/sbml/level3/";
        std::size_t mpos = lower.find(marker);
        if (mpos != std::string::npos) {
            std::size_t vpos = mpos + marker.size();
            if (lower.compare(vpos, 7, "version") == 0) {
                std::size_t slash1 = lower.find('/', vpos + 7);
                if (slash1 != std::string::npos) {
                    std::string_view rest = std::string_view(lower).substr(slash1 + 1);
                    if (rest == "core") return "core";
                    std::size_t slash2 = rest.find('/');
                    if (slash2 != std::string::npos && slash2 > 0) {
                        std::string_view pkg = rest.substr(0, slash2);
                        std::string_view ver = rest.substr(slash2 + 1);
                        if (ver.compare(0, 7, "version") == 0) {
                            return std::string(pkg);
                        }
                    }
                }
            }
        }
        return "core";
    }
    // OMEX / COMBINE archive-index namespaces
    if (lower.find("identifiers.org/combine.specifications/omex-mani" "fest") != std::string::npos) {
        return "omex";
    }
    return {};
}

std::string element_package(const TiXmlElement* elem, const XmlNsScope& scope) {
    return package_name(namespace_uri(elem, scope));
}

std::string element_package(const TiXmlElement* elem) {
    return package_name(namespace_uri(elem));
}

std::optional<std::string> attribute_opt(const TiXmlElement* elem,
                                         std::string_view local_name,
                                         std::string_view ns_hint,
                                         const XmlNsScope* scope) {
    if (elem == nullptr) return std::nullopt;

    if (ns_hint.empty()) {
        // Single-pass lookup: prefer exact unprefixed attribute name, remembering
        // the first non-xmlns prefixed attribute whose local part matches.
        const TiXmlAttribute* prefixed_match = nullptr;
        for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
            const std::string& name = attr->NameTStr();
            if (name == local_name) {
                return attr->ValueStr();
            }
            if (prefixed_match == nullptr) {
                const std::size_t colon = name.rfind(':');
                if (colon != std::string::npos &&
                    !(name.size() >= 6 && name[0] == 'x' && name.compare(0, 6, "xmlns:") == 0) &&
                    std::string_view(name).substr(colon + 1) == local_name) {
                    prefixed_match = attr;
                }
            }
        }
        if (prefixed_match != nullptr) {
            return prefixed_match->ValueStr();
        }
        return std::nullopt;
    }

    XmlNsScope resolved_scope;
    const XmlNsScope* active_scope = scope;
    if (active_scope == nullptr) {
        resolved_scope = resolve_ns_scope(elem);
        active_scope = &resolved_scope;
    }

    for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
        const std::string& name = attr->NameTStr();
        std::string_view pfx = tag_prefix(name);
        if (pfx.empty()) continue;
        if (tag_local_name(name) != local_name) continue;
        std::string uri = active_scope->resolve_prefix(pfx);
        if (match_ns_or_pkg(uri, ns_hint)) {
            return attr->ValueStr();
        }
    }
    return std::nullopt;
}

std::string attribute(const TiXmlElement* elem,
                      std::string_view local_name,
                      std::string_view ns_hint,
                      const std::string& default_val,
                      const XmlNsScope* scope) {
    auto opt = attribute_opt(elem, local_name, ns_hint, scope);
    return opt.has_value() ? *opt : default_val;
}

bool has_attribute(const TiXmlElement* elem,
                   std::string_view local_name,
                   std::string_view ns_hint,
                   const XmlNsScope* scope) {
    return attribute_opt(elem, local_name, ns_hint, scope).has_value();
}

std::vector<const TiXmlElement*> children(const TiXmlElement* elem,
                                          std::string_view local_name_filter,
                                          std::string_view ns_or_pkg_filter,
                                          const XmlNsScope* scope) {
    std::vector<const TiXmlElement*> out;
    if (elem == nullptr) return out;

    XmlNsScope parent_scope;
    const XmlNsScope* active_parent_scope = scope;
    if (!ns_or_pkg_filter.empty() && active_parent_scope == nullptr) {
        parent_scope = resolve_ns_scope(elem);
        active_parent_scope = &parent_scope;
    }

    for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
         child = child->NextSiblingElement()) {
        if (!local_name_filter.empty() && local_name(child) != local_name_filter) {
            continue;
        }
        if (!ns_or_pkg_filter.empty()) {
            std::string uri;
            if (element_has_xmlns_attr(child)) {
                XmlNsScope child_scope = active_parent_scope->push_element(child);
                uri = namespace_uri(child, child_scope);
            } else {
                uri = namespace_uri(child, *active_parent_scope);
            }
            if (!match_ns_or_pkg(uri, ns_or_pkg_filter)) {
                continue;
            }
        }
        out.push_back(child);
    }
    return out;
}

const TiXmlElement* first_child(const TiXmlElement* elem,
                                std::string_view local_name_filter,
                                std::string_view ns_or_pkg_filter,
                                const XmlNsScope* scope) {
    if (elem == nullptr) return nullptr;

    XmlNsScope parent_scope;
    const XmlNsScope* active_parent_scope = scope;
    if (!ns_or_pkg_filter.empty() && active_parent_scope == nullptr) {
        parent_scope = resolve_ns_scope(elem);
        active_parent_scope = &parent_scope;
    }

    for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
         child = child->NextSiblingElement()) {
        if (!local_name_filter.empty() && local_name(child) != local_name_filter) {
            continue;
        }
        if (!ns_or_pkg_filter.empty()) {
            std::string uri;
            if (element_has_xmlns_attr(child)) {
                XmlNsScope child_scope = active_parent_scope->push_element(child);
                uri = namespace_uri(child, child_scope);
            } else {
                uri = namespace_uri(child, *active_parent_scope);
            }
            if (!match_ns_or_pkg(uri, ns_or_pkg_filter)) {
                continue;
            }
        }
        return child;
    }
    return nullptr;
}

std::string direct_text(const TiXmlElement* elem) {
    if (elem == nullptr) return {};
    std::string out;
    for (const TiXmlNode* child = elem->FirstChild(); child != nullptr; child = child->NextSibling()) {
        if (const TiXmlText* txt = child->ToText()) {
            out += txt->ValueStr();
        }
    }
    return out;
}

std::string text_content(const TiXmlElement* elem) {
    if (elem == nullptr) return {};
    std::string out;
    collect_text_recursive(elem, out);
    return out;
}

std::string serialize_element(const TiXmlElement* elem) {
    if (elem == nullptr) return {};
    TiXmlPrinter printer;
    printer.SetStreamPrinting();
    elem->Accept(&printer);
    return printer.Str();
}

std::string raw_child_xml(const TiXmlElement* elem, std::string_view child_local_name) {
    if (elem == nullptr) return {};
    std::string out;
    for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
         child = child->NextSiblingElement()) {
        if (local_name(child) != child_local_name) continue;
        std::string xml = serialize_element(child);
        auto trimmed = trim_sv(xml);
        if (!trimmed.empty()) {
            if (!out.empty()) out.push_back('\n');
            out.append(trimmed);
        }
    }
    return out;
}

bool is_valid_sid(std::string_view id) noexcept {
    if (id.empty()) return false;
    unsigned char c0 = static_cast<unsigned char>(id[0]);
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
        return false;
    }
    for (std::size_t i = 1; i < id.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(id[i]);
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '_')) {
            return false;
        }
    }
    return true;
}

} // namespace bng::atomizer
