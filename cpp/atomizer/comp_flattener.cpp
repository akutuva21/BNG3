#include "atomizer/comp_flattener.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#ifndef BNG3_HOSTED_PROFILE
#include <filesystem>
#include <fstream>
#endif
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomizer/xml_dom.hpp"

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// String / URL helpers
// ---------------------------------------------------------------------------

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim_copy(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

#ifndef BNG3_HOSTED_PROFILE
int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string url_unquote(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int hi = hex_digit(s[i + 1]);
            int lo = hex_digit(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

struct ParsedUri {
    std::string scheme;
    std::string netloc;
    std::string path;
};

ParsedUri split_uri(std::string_view uri) {
    ParsedUri out;
    std::string_view rest = uri;
    // Check scheme: [A-Za-z][A-Za-z0-9+.-]*:
    std::size_t colon = rest.find(':');
    if (colon != std::string_view::npos && colon > 0) {
        bool valid_scheme = std::isalpha(static_cast<unsigned char>(rest[0])) != 0;
        for (std::size_t i = 1; i < colon && valid_scheme; ++i) {
            unsigned char c = static_cast<unsigned char>(rest[i]);
            valid_scheme = (std::isalnum(c) || c == '+' || c == '-' || c == '.');
        }
        // On Windows, a 1-letter drive prefix like C:\... is not a scheme in local paths unless file://
        if (valid_scheme && !(colon == 1 && rest.size() > 2 && (rest[2] == '\\' || rest[2] == '/'))) {
            out.scheme = ascii_lower(rest.substr(0, colon));
            rest.remove_prefix(colon + 1);
        }
    }
    // Strip query / fragment
    std::size_t qpos = rest.find_first_of("?#");
    if (qpos != std::string_view::npos) {
        rest = rest.substr(0, qpos);
    }
    if (rest.size() >= 2 && rest[0] == '/' && rest[1] == '/') {
        rest.remove_prefix(2);
        std::size_t slash = rest.find('/');
        if (slash == std::string_view::npos) {
            out.netloc = ascii_lower(rest);
            out.path = "";
        } else {
            out.netloc = ascii_lower(rest.substr(0, slash));
            out.path = std::string(rest.substr(slash));
        }
    } else {
        out.path = std::string(rest);
    }
    return out;
}

std::string python_repr_str(std::string_view s) {
    const char quote =
        (s.find('\'') == std::string_view::npos || s.find('"') != std::string_view::npos)
            ? '\''
            : '"';
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back(quote);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == quote) {
            out.push_back('\\');
            out.push_back(quote);
        } else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    out.push_back(quote);
    return out;
}
#endif

bool is_digits(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

// Match https?://www.sbml.org/sbml/level3/version<d>/<pkg>/version<d>
std::optional<std::string> match_sbml_l3_package_uri(std::string_view uri) {
    std::string lower = ascii_lower(uri);
    std::string_view sv(lower);
    if (sv.rfind("https://", 0) == 0) {
        sv.remove_prefix(8);
    } else if (sv.rfind("http://", 0) == 0) {
        sv.remove_prefix(7);
    } else {
        return std::nullopt;
    }
    constexpr std::string_view kHostPrefix = "www.sbml.org/sbml/level3/version";
    if (sv.rfind(kHostPrefix, 0) != 0) return std::nullopt;
    sv.remove_prefix(kHostPrefix.size());
    std::size_t slash1 = sv.find('/');
    if (slash1 == std::string_view::npos || !is_digits(sv.substr(0, slash1))) return std::nullopt;
    sv.remove_prefix(slash1 + 1);
    std::size_t slash2 = sv.find('/');
    if (slash2 == std::string_view::npos) return std::nullopt;
    std::string_view pkg = sv.substr(0, slash2);
    if (pkg.empty() || !std::isalpha(static_cast<unsigned char>(pkg[0]))) return std::nullopt;
    for (unsigned char c : pkg) {
        if (!std::isalnum(c) && c != '_') return std::nullopt;
    }
    sv.remove_prefix(slash2 + 1);
    if (sv.rfind("version", 0) != 0) return std::nullopt;
    sv.remove_prefix(7);
    if (!is_digits(sv)) return std::nullopt;
    return std::string(pkg);
}

bool is_comp_namespace(std::string_view uri) {
    auto pkg = match_sbml_l3_package_uri(uri);
    return pkg.has_value() && *pkg == "comp";
}

bool is_core_namespace(std::string_view uri) {
    std::string lower = ascii_lower(uri);
    std::string_view sv(lower);
    if (sv.rfind("https://", 0) == 0) sv.remove_prefix(8);
    else if (sv.rfind("http://", 0) == 0) sv.remove_prefix(7);
    else return false;
    if (sv.rfind("www.sbml.org/sbml/level", 0) != 0) return false;
    // L1/L2 or L3 core
    if (sv.find("/core") != std::string_view::npos) {
        return sv.size() >= 5 && sv.substr(sv.size() - 5) == "/core";
    }
    return package_name(uri) == "core";
}

constexpr const char* kMathmlNs = "http://www.w3.org/1998/Math/MathML";

// ---------------------------------------------------------------------------
// Mutable DOM representation for lossless XML manipulation
// ---------------------------------------------------------------------------

struct DomAttr {
    std::string ns_uri;
    std::string prefix;
    std::string local;
    std::string value;
};

struct DomNode {
    enum class Kind { Element, Text, Comment };

    Kind kind = Kind::Element;
    std::string ns_uri;
    std::string prefix;
    std::string local;
    std::string text;
    std::vector<DomAttr> attrs;
    std::vector<std::pair<std::string, std::string>> xmlns_decls; // (prefix, uri); "" = default xmlns
    std::vector<DomNode> children;

    bool is_element() const noexcept { return kind == Kind::Element; }
    bool is_text() const noexcept { return kind == Kind::Text; }

    std::optional<std::string> get_attr(std::string_view local_name,
                                        std::string_view ns_filter = {}) const {
        if (ns_filter.empty()) {
            for (const auto& a : attrs) {
                if (a.ns_uri.empty() && a.local == local_name) return a.value;
            }
            for (const auto& a : attrs) {
                if (a.local == local_name) return a.value;
            }
            return std::nullopt;
        }
        for (const auto& a : attrs) {
            if (a.local == local_name &&
                (a.ns_uri == ns_filter ||
                 (ns_filter == "comp" && is_comp_namespace(a.ns_uri)))) {
                return a.value;
            }
        }
        return std::nullopt;
    }

    std::string attr_str(std::string_view local_name,
                         std::string_view ns_filter = {},
                         std::string_view def = {}) const {
        auto opt = get_attr(local_name, ns_filter);
        return opt.has_value() ? *opt : std::string(def);
    }

    bool has_attr(std::string_view local_name, std::string_view ns_filter = {}) const {
        return get_attr(local_name, ns_filter).has_value();
    }

    void set_attr(std::string local_name,
                  std::string value,
                  std::string ns_uri_in = {},
                  std::string prefix_in = {}) {
        for (auto& a : attrs) {
            if (a.local == local_name && a.ns_uri == ns_uri_in) {
                a.value = std::move(value);
                if (!prefix_in.empty()) a.prefix = std::move(prefix_in);
                return;
            }
        }
        attrs.push_back(DomAttr{std::move(ns_uri_in), std::move(prefix_in),
                                std::move(local_name), std::move(value)});
    }

    void remove_attr(std::string_view local_name, std::string_view ns_filter = {}) {
        attrs.erase(
            std::remove_if(attrs.begin(), attrs.end(), [&](const DomAttr& a) {
                if (a.local != local_name) return false;
                if (ns_filter.empty()) return a.ns_uri.empty();
                return a.ns_uri == ns_filter ||
                       (ns_filter == "comp" && is_comp_namespace(a.ns_uri));
            }),
            attrs.end());
    }

    std::string all_text() const {
        if (kind == Kind::Text) return text;
        std::string out;
        for (const auto& ch : children) {
            if (ch.kind == Kind::Text || ch.kind == Kind::Element) {
                out += ch.all_text();
            }
        }
        return out;
    }

    void set_text(std::string new_text) {
        children.erase(
            std::remove_if(children.begin(), children.end(),
                           [](const DomNode& n) { return n.kind == Kind::Text; }),
            children.end());
        DomNode t;
        t.kind = Kind::Text;
        t.text = std::move(new_text);
        children.insert(children.begin(), std::move(t));
    }

    DomNode* first_child_elem(std::string_view local_name = {},
                              std::string_view ns_filter = {}) {
        for (auto& ch : children) {
            if (!ch.is_element()) continue;
            if (!local_name.empty() && ch.local != local_name) continue;
            if (!ns_filter.empty()) {
                if (ns_filter == "comp" && !is_comp_namespace(ch.ns_uri)) continue;
                if (ns_filter != "comp" && ch.ns_uri != ns_filter) continue;
            }
            return &ch;
        }
        return nullptr;
    }

    const DomNode* first_child_elem(std::string_view local_name = {},
                                    std::string_view ns_filter = {}) const {
        for (const auto& ch : children) {
            if (!ch.is_element()) continue;
            if (!local_name.empty() && ch.local != local_name) continue;
            if (!ns_filter.empty()) {
                if (ns_filter == "comp" && !is_comp_namespace(ch.ns_uri)) continue;
                if (ns_filter != "comp" && ch.ns_uri != ns_filter) continue;
            }
            return &ch;
        }
        return nullptr;
    }
};

DomNode build_dom_from_tinyxml(const TiXmlElement* elem, const XmlNsScope& parent_scope) {
    DomNode node;
    node.kind = DomNode::Kind::Element;
    XmlNsScope scope = parent_scope.push_element(elem);

    std::string_view qname = raw_name(elem);
    node.prefix = std::string(tag_prefix(qname));
    node.local = std::string(tag_local_name(qname));
    node.ns_uri = scope.resolve_prefix(node.prefix);

    for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
        const std::string& name = attr->NameTStr();
        const std::string& val = attr->ValueStr();
        if (name == "xmlns") {
            node.xmlns_decls.emplace_back("", val);
        } else if (name.size() > 6 && name.compare(0, 6, "xmlns:") == 0) {
            node.xmlns_decls.emplace_back(name.substr(6), val);
        } else {
            std::string_view pfx = tag_prefix(name);
            std::string_view loc = tag_local_name(name);
            std::string a_ns = pfx.empty() ? std::string{} : scope.resolve_prefix(pfx);
            node.attrs.push_back(DomAttr{std::move(a_ns), std::string(pfx), std::string(loc), val});
        }
    }

    for (const TiXmlNode* ch = elem->FirstChild(); ch != nullptr; ch = ch->NextSibling()) {
        if (const TiXmlElement* ce = ch->ToElement()) {
            node.children.push_back(build_dom_from_tinyxml(ce, scope));
        } else if (const TiXmlText* ct = ch->ToText()) {
            DomNode t;
            t.kind = DomNode::Kind::Text;
            t.text = ct->ValueStr();
            node.children.push_back(std::move(t));
        }
    }
    return node;
}

bool parse_dom(std::string_view raw_xml, DomNode& root_out, std::string& error) {
    XmlDocument doc;
    if (!doc.parse(raw_xml, error)) {
        return false;
    }
    if (doc.root() == nullptr) {
        error = "Empty XML root";
        return false;
    }
    XmlNsScope root_scope;
    root_out = build_dom_from_tinyxml(doc.root(), root_scope);
    return true;
}

void escape_xml_text(std::string_view s, std::string& out, bool is_attr) {
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"':
                if (is_attr) out += "&quot;";
                else out.push_back(c);
                break;
            default: out.push_back(c); break;
        }
    }
}

void serialize_dom_impl(const DomNode& node,
                        std::string& out,
                        const std::unordered_map<std::string, std::string>& active_prefixes,
                        const std::string& active_default_ns) {
    if (node.kind == DomNode::Kind::Text) {
        escape_xml_text(node.text, out, false);
        return;
    }
    if (node.kind == DomNode::Kind::Comment) {
        return;
    }

    auto next_prefixes = active_prefixes;
    std::string next_default = active_default_ns;
    std::vector<std::pair<std::string, std::string>> emit_xmlns;

    for (const auto& [pfx, uri] : node.xmlns_decls) {
        if (pfx.empty()) {
            if (uri != next_default) {
                next_default = uri;
                emit_xmlns.emplace_back("", uri);
            }
        } else {
            auto it = next_prefixes.find(pfx);
            if (it == next_prefixes.end() || it->second != uri) {
                next_prefixes[pfx] = uri;
                emit_xmlns.emplace_back(pfx, uri);
            }
        }
    }

    std::string qname = node.prefix.empty() ? node.local : (node.prefix + ":" + node.local);
    // Ensure element namespace is bound
    if (!node.ns_uri.empty()) {
        if (node.prefix.empty()) {
            if (next_default != node.ns_uri) {
                next_default = node.ns_uri;
                bool already = false;
                for (auto& kv : emit_xmlns) {
                    if (kv.first.empty()) { kv.second = node.ns_uri; already = true; break; }
                }
                if (!already) emit_xmlns.emplace_back("", node.ns_uri);
            }
        } else {
            auto it = next_prefixes.find(node.prefix);
            if (it == next_prefixes.end() || it->second != node.ns_uri) {
                next_prefixes[node.prefix] = node.ns_uri;
                bool already = false;
                for (auto& kv : emit_xmlns) {
                    if (kv.first == node.prefix) { kv.second = node.ns_uri; already = true; break; }
                }
                if (!already) emit_xmlns.emplace_back(node.prefix, node.ns_uri);
            }
        }
    }

    // Ensure attribute prefixes are bound
    for (const auto& a : node.attrs) {
        if (!a.ns_uri.empty() && !a.prefix.empty()) {
            auto it = next_prefixes.find(a.prefix);
            if (it == next_prefixes.end() || it->second != a.ns_uri) {
                next_prefixes[a.prefix] = a.ns_uri;
                emit_xmlns.emplace_back(a.prefix, a.ns_uri);
            }
        }
    }

    out.push_back('<');
    out += qname;
    for (const auto& [pfx, uri] : emit_xmlns) {
        if (pfx.empty()) {
            out += " xmlns=\"";
        } else {
            out += " xmlns:";
            out += pfx;
            out += "=\"";
        }
        escape_xml_text(uri, out, true);
        out.push_back('"');
    }
    for (const auto& a : node.attrs) {
        out.push_back(' ');
        if (!a.prefix.empty()) {
            out += a.prefix;
            out.push_back(':');
        }
        out += a.local;
        out += "=\"";
        escape_xml_text(a.value, out, true);
        out.push_back('"');
    }
    if (node.children.empty()) {
        out += "/>";
        return;
    }
    out.push_back('>');
    for (const auto& ch : node.children) {
        serialize_dom_impl(ch, out, next_prefixes, next_default);
    }
    out += "</";
    out += qname;
    out.push_back('>');
}

std::string serialize_sbml_document(const DomNode& root) {
    std::string out = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    std::unordered_map<std::string, std::string> prefixes;
    serialize_dom_impl(root, out, prefixes, "");
    return out;
}

// ---------------------------------------------------------------------------
// MathML DOM constructors for conversionFactor / timeConversionFactor
// ---------------------------------------------------------------------------

DomNode make_cn(std::string value, std::string type = {}, std::string math_prefix = {}) {
    DomNode n;
    n.kind = DomNode::Kind::Element;
    n.ns_uri = kMathmlNs;
    n.prefix = std::move(math_prefix);
    n.local = "cn";
    if (!type.empty()) {
        n.set_attr("type", std::move(type));
    }
    n.set_text(std::move(value));
    return n;
}

DomNode make_ci(std::string name, std::string math_prefix = {}) {
    DomNode n;
    n.kind = DomNode::Kind::Element;
    n.ns_uri = kMathmlNs;
    n.prefix = std::move(math_prefix);
    n.local = "ci";
    n.set_text(std::move(name));
    return n;
}

DomNode make_apply(std::string op_local, std::vector<DomNode> args, std::string math_prefix = {}) {
    DomNode apply;
    apply.kind = DomNode::Kind::Element;
    apply.ns_uri = kMathmlNs;
    apply.prefix = math_prefix;
    apply.local = "apply";

    DomNode op;
    op.kind = DomNode::Kind::Element;
    op.ns_uri = kMathmlNs;
    op.prefix = std::move(math_prefix);
    op.local = std::move(op_local);

    apply.children.push_back(std::move(op));
    for (auto& a : args) {
        apply.children.push_back(std::move(a));
    }
    return apply;
}

DomNode* first_math_expr_child(DomNode* math_node) {
    if (!math_node) return nullptr;
    for (auto& ch : math_node->children) {
        if (ch.is_element()) return &ch;
    }
    return nullptr;
}

void wrap_math_divide(DomNode* math_node, const std::string& denom_id) {
    DomNode* expr = first_math_expr_child(math_node);
    if (!expr) return;
    std::string pfx = expr->prefix;
    DomNode copy = std::move(*expr);
    std::vector<DomNode> args;
    args.push_back(std::move(copy));
    args.push_back(make_ci(denom_id, pfx));
    *expr = make_apply("divide", std::move(args), pfx);
}

void wrap_math_multiply_factor(DomNode* math_node, DomNode factor) {
    DomNode* expr = first_math_expr_child(math_node);
    if (!expr) return;
    std::string pfx = expr->prefix;
    // If expr is already <apply><times/> ... </apply>, prepend factor as first arg (matches libSBML)
    if (expr->local == "apply") {
        DomNode* op = expr->first_child_elem();
        if (op && op->local == "times") {
            auto insert_pos = expr->children.begin();
            for (; insert_pos != expr->children.end(); ++insert_pos) {
                if (&(*insert_pos) == op) {
                    ++insert_pos;
                    break;
                }
            }
            expr->children.insert(insert_pos, std::move(factor));
            return;
        }
    }
    DomNode copy = std::move(*expr);
    std::vector<DomNode> args;
    args.push_back(std::move(factor));
    args.push_back(std::move(copy));
    *expr = make_apply("times", std::move(args), pfx);
}

void wrap_math_multiply_ci(DomNode* math_node, const std::string& factor_id) {
    DomNode* expr = first_math_expr_child(math_node);
    if (!expr) return;
    wrap_math_multiply_factor(math_node, make_ci(factor_id, expr->prefix));
}

void wrap_math_multiply_right_ci(DomNode* math_node, const std::string& factor_id) {
    DomNode* expr = first_math_expr_child(math_node);
    if (!expr) return;
    std::string pfx = expr->prefix;
    DomNode factor = make_ci(factor_id, pfx);
    if (expr->local == "apply") {
        DomNode* op = expr->first_child_elem();
        if (op && op->local == "times") {
            expr->children.push_back(std::move(factor));
            return;
        }
    }
    DomNode copy = std::move(*expr);
    std::vector<DomNode> args;
    args.push_back(std::move(copy));
    args.push_back(std::move(factor));
    *expr = make_apply("times", std::move(args), pfx);
}

// ---------------------------------------------------------------------------
// External file resolution & confinement
// ---------------------------------------------------------------------------

#ifndef BNG3_HOSTED_PROFILE
bool resolve_confined_external_path(std::string_view source_uri,
                                    const std::filesystem::path& current_dir,
                                    const std::filesystem::path& root_dir,
                                    std::filesystem::path& out_path,
                                    std::string& error_out) {
    std::string src = trim_copy(source_uri);
    ParsedUri parsed = split_uri(src);
    if (!(parsed.scheme.empty() || parsed.scheme == "file") ||
        !(parsed.netloc.empty() || parsed.netloc == "localhost")) {
        error_out = "comp external source \"" + src + "\" is not a local file URI";
        return false;
    }
    std::string ref = url_unquote(parsed.path);
#ifdef _WIN32
    if (parsed.scheme == "file" && ref.size() >= 3 && ref[0] == '/' &&
        std::isalpha(static_cast<unsigned char>(ref[1])) && ref[2] == ':') {
        ref.erase(0, 1);
    }
#endif
    if (ref.empty()) {
        error_out = "comp external source \"" + src + "\" has no file path";
        return false;
    }
    std::error_code ec;
    std::filesystem::path ref_path(ref);
    std::filesystem::path candidate = ref_path.is_absolute() ? ref_path : (current_dir / ref_path);
    std::filesystem::path canonical_root = std::filesystem::weakly_canonical(root_dir, ec);
    if (ec) canonical_root = root_dir.lexically_normal();
    std::filesystem::path canonical_target = std::filesystem::weakly_canonical(candidate, ec);
    if (ec) canonical_target = candidate.lexically_normal();

    // Check confinement: canonical_target must be within canonical_root
    std::filesystem::path rel = canonical_target.lexically_relative(canonical_root);
    std::string rel_str = rel.generic_string();
    if (rel.empty() || rel_str == ".." || rel_str.rfind("../", 0) == 0 || rel.is_absolute()) {
        error_out = "comp external source \"" + src + "\" resolves outside the source directory";
        return false;
    }
    if (!std::filesystem::is_regular_file(canonical_target, ec)) {
        error_out = "comp external source file \"" + canonical_target.string() + "\" does not exist";
        return false;
    }
    out_path = std::move(canonical_target);
    return true;
}

bool read_file_bytes(const std::filesystem::path& path, std::string& out_bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out_bytes.resize(static_cast<std::size_t>(sz));
    if (sz > 0) {
        ifs.read(out_bytes.data(), sz);
    }
    return static_cast<bool>(ifs);
}
#endif

// ---------------------------------------------------------------------------
// Port & SBaseRef Target Resolution
// ---------------------------------------------------------------------------

struct TargetRef {
    enum class Kind { Id, MetaId, Unit };
    Kind kind = Kind::Id;
    std::string value;
};

struct FlattenedModelInfo {
    DomNode model;
    OrderedMap<std::string, TargetRef> ports; // port_id -> TargetRef in `model`
    std::unordered_map<std::string, OrderedMap<std::string, TargetRef>> nested_ports; // submodel chain -> ports in `model`
    std::unordered_map<std::string, std::string> id_aliases;     // old_id -> new_id (from replacedBy)
    std::unordered_map<std::string, std::string> metaid_aliases; // old_metaid -> new_metaid (from replacedBy)
};

void collect_global_ids_in_model(const DomNode& node,
                                 bool in_kinetic_law,
                                 std::unordered_set<std::string>& out_ids,
                                 std::unordered_set<std::string>& out_metaids) {
    if (!node.is_element()) return;
    if (node.local == "annotation" || node.local == "notes" || node.ns_uri == kMathmlNs) {
        return;
    }
    bool now_kl = in_kinetic_law || (node.local == "kineticLaw");
    bool is_local_param = now_kl && (node.local == "localParameter" || node.local == "parameter");

    if (!is_local_param) {
        if (auto id = node.get_attr("id"); id.has_value() && !id->empty()) {
            out_ids.insert(*id);
        }
    }
    if (auto mid = node.get_attr("metaid"); mid.has_value() && !mid->empty()) {
        out_metaids.insert(*mid);
    }

    for (const auto& ch : node.children) {
        collect_global_ids_in_model(ch, now_kl, out_ids, out_metaids);
    }
}

void collect_local_param_ids_in_kl(const DomNode& kl, std::unordered_set<std::string>& out) {
    for (const auto& ch : kl.children) {
        if (!ch.is_element()) continue;
        if (ch.local == "listOfLocalParameters" || ch.local == "listOfParameters") {
            for (const auto& lp : ch.children) {
                if (!lp.is_element()) continue;
                if (lp.local == "localParameter" || lp.local == "parameter") {
                    if (auto id = lp.get_attr("id"); id.has_value() && !id->empty()) {
                        out.insert(*id);
                    }
                }
            }
        }
    }
}

void collect_bvars_in_lambda(const DomNode& node, std::unordered_set<std::string>& bvars) {
    if (!node.is_element()) return;
    if (node.local == "bvar") {
        for (const auto& ch : node.children) {
            if (ch.is_element() && ch.local == "ci") {
                std::string name = trim_copy(ch.all_text());
                if (!name.empty()) bvars.insert(name);
            }
        }
        return;
    }
    for (const auto& ch : node.children) {
        collect_bvars_in_lambda(ch, bvars);
    }
}

void rewrite_math_cis(DomNode& node,
                      const std::unordered_map<std::string, std::string>& id_map,
                      const std::unordered_set<std::string>& shadowed) {
    if (!node.is_element()) return;
    if (node.local == "lambda") {
        auto next_shadowed = shadowed;
        collect_bvars_in_lambda(node, next_shadowed);
        for (auto& ch : node.children) {
            if (ch.is_element() && ch.local != "bvar") {
                rewrite_math_cis(ch, id_map, next_shadowed);
            }
        }
        return;
    }
    if (node.local == "ci") {
        std::string sym = trim_copy(node.all_text());
        if (shadowed.find(sym) == shadowed.end()) {
            auto it = id_map.find(sym);
            if (it != id_map.end()) {
                node.set_text(it->second);
            }
        }
        return;
    }
    for (auto& ch : node.children) {
        rewrite_math_cis(ch, id_map, shadowed);
    }
}

void prefix_model_elements(DomNode& node,
                           const std::string& prefix,
                           const std::unordered_map<std::string, std::string>& id_map,
                           const std::unordered_map<std::string, std::string>& metaid_map,
                           bool in_kinetic_law,
                           const std::unordered_set<std::string>& local_shadowed) {
    if (!node.is_element()) return;
    if (node.local == "annotation" || node.local == "notes") {
        return;
    }
    if (node.ns_uri == kMathmlNs) {
        rewrite_math_cis(node, id_map, local_shadowed);
        return;
    }

    bool now_kl = in_kinetic_law || (node.local == "kineticLaw");
    std::unordered_set<std::string> next_shadowed = local_shadowed;
    if (node.local == "kineticLaw") {
        collect_local_param_ids_in_kl(node, next_shadowed);
    }

    bool is_local_param = now_kl && (node.local == "localParameter" || node.local == "parameter");
    if (!is_local_param) {
        if (auto id = node.get_attr("id"); id.has_value()) {
            auto it = id_map.find(*id);
            if (it != id_map.end()) node.set_attr("id", it->second);
        }
    }
    if (auto mid = node.get_attr("metaid"); mid.has_value()) {
        auto it = metaid_map.find(*mid);
        if (it != metaid_map.end()) node.set_attr("metaid", it->second);
    }

    static constexpr const char* kRefAttrs[] = {
        "compartment", "species", "variable", "symbol",
        "units", "conversionFactor", "outside", "speciesType", "compartmentType",
        "substanceUnits", "timeUnits", "volumeUnits", "areaUnits", "lengthUnits", "extentUnits"
    };
    for (const char* attr_name : kRefAttrs) {
        if (auto val = node.get_attr(attr_name); val.has_value()) {
            auto it = id_map.find(*val);
            if (it != id_map.end()) {
                node.set_attr(attr_name, it->second);
            }
        }
    }

    for (auto& ch : node.children) {
        prefix_model_elements(ch, prefix, id_map, metaid_map, now_kl, next_shadowed);
    }
}

void apply_time_conversion_to_math(DomNode& node, const std::string& tc_id) {
    if (!node.is_element()) return;
    if (node.local == "csymbol") {
        std::string url = ascii_lower(node.attr_str("definitionURL"));
        if (url.find("symbols/time") != std::string::npos) {
            std::string pfx = node.prefix;
            DomNode copy = node;
            std::vector<DomNode> args;
            args.push_back(std::move(copy));
            args.push_back(make_ci(tc_id, pfx));
            node = make_apply("divide", std::move(args), pfx);
            return;
        }
    }
    if (node.local == "apply") {
        DomNode* op = node.first_child_elem();
        if (op && op->local == "csymbol") {
            std::string url = ascii_lower(op->attr_str("definitionURL"));
            if (url.find("symbols/delay") != std::string::npos) {
                std::vector<DomNode*> args;
                for (auto& ch : node.children) {
                    if (ch.is_element() && &ch != op) args.push_back(&ch);
                }
                for (auto* a : args) apply_time_conversion_to_math(*a, tc_id);
                if (args.size() >= 2) {
                    std::string pfx = args[1]->prefix;
                    DomNode dcopy = std::move(*args[1]);
                    std::vector<DomNode> margs;
                    margs.push_back(std::move(dcopy));
                    margs.push_back(make_ci(tc_id, pfx));
                    *args[1] = make_apply("times", std::move(margs), pfx);
                }
                return;
            }
            if (url.find("symbols/rateof") != std::string::npos) {
                for (auto& ch : node.children) {
                    if (ch.is_element() && &ch != op) apply_time_conversion_to_math(ch, tc_id);
                }
                std::string pfx = node.prefix;
                DomNode copy = std::move(node);
                std::vector<DomNode> margs;
                margs.push_back(std::move(copy));
                margs.push_back(make_ci(tc_id, pfx));
                node = make_apply("times", std::move(margs), pfx);
                return;
            }
        }
    }
    for (auto& ch : node.children) {
        apply_time_conversion_to_math(ch, tc_id);
    }
}

DomNode make_reaction_rate_factor(const std::optional<std::string>& tc,
                                  const std::optional<std::string>& ec,
                                  const std::string& pfx) {
    if (ec.has_value() && tc.has_value()) {
        std::vector<DomNode> dargs;
        dargs.push_back(make_ci(*ec, pfx));
        dargs.push_back(make_ci(*tc, pfx));
        return make_apply("divide", std::move(dargs), pfx);
    }
    if (ec.has_value()) {
        return make_ci(*ec, pfx);
    }
    std::vector<DomNode> dargs;
    dargs.push_back(make_cn("1", "integer", pfx));
    dargs.push_back(make_ci(*tc, pfx));
    return make_apply("divide", std::move(dargs), pfx);
}

void rewrite_reaction_cis_in_math(DomNode& node,
                                  const std::unordered_set<std::string>& rxn_ids,
                                  const std::optional<std::string>& tc,
                                  const std::optional<std::string>& ec,
                                  const std::unordered_set<std::string>& shadowed) {
    if (!node.is_element()) return;
    if (node.local == "lambda") {
        auto next_shadowed = shadowed;
        collect_bvars_in_lambda(node, next_shadowed);
        for (auto& ch : node.children) {
            if (ch.is_element() && ch.local != "bvar") {
                rewrite_reaction_cis_in_math(ch, rxn_ids, tc, ec, next_shadowed);
            }
        }
        return;
    }
    if (node.local == "ci") {
        std::string sym = trim_copy(node.all_text());
        if (rxn_ids.find(sym) != rxn_ids.end() && shadowed.find(sym) == shadowed.end()) {
            std::string pfx = node.prefix;
            std::vector<DomNode> args;
            args.push_back(make_ci(sym, pfx));
            args.push_back(make_reaction_rate_factor(tc, ec, pfx));
            node = make_apply("divide", std::move(args), pfx);
        }
        return;
    }
    for (auto& ch : node.children) {
        rewrite_reaction_cis_in_math(ch, rxn_ids, tc, ec, shadowed);
    }
}

void rewrite_reaction_cis_across_model(DomNode& node,
                                       const std::unordered_set<std::string>& rxn_ids,
                                       const std::optional<std::string>& tc,
                                       const std::optional<std::string>& ec,
                                       const std::unordered_set<std::string>& local_shadowed) {
    if (!node.is_element()) return;
    if (node.local == "annotation" || node.local == "notes") return;
    if (node.ns_uri == kMathmlNs) {
        rewrite_reaction_cis_in_math(node, rxn_ids, tc, ec, local_shadowed);
        return;
    }
    std::unordered_set<std::string> next_shadowed = local_shadowed;
    if (node.local == "kineticLaw") {
        collect_local_param_ids_in_kl(node, next_shadowed);
    }
    for (auto& ch : node.children) {
        rewrite_reaction_cis_across_model(ch, rxn_ids, tc, ec, next_shadowed);
    }
}

void apply_submodel_conversion_factors(DomNode& model,
                                       const std::optional<std::string>& tc,
                                       const std::optional<std::string>& ec) {
    if (!tc.has_value() && !ec.has_value()) return;

    // Any surviving <ci> referencing a submodel reaction ID represents the unscaled
    // submodel reaction rate (extent/time), so divide it by the same factor applied
    // to reaction kineticLaws.
    if (const DomNode* rxns = model.first_child_elem("listOfReactions")) {
        std::unordered_set<std::string> rxn_ids;
        for (const auto& rxn : rxns->children) {
            if (!rxn.is_element() || rxn.local != "reaction") continue;
            std::string rid = rxn.attr_str("id");
            if (!rid.empty()) rxn_ids.insert(std::move(rid));
        }
        if (!rxn_ids.empty()) {
            std::unordered_set<std::string> empty_shadow;
            rewrite_reaction_cis_across_model(model, rxn_ids, tc, ec, empty_shadow);
        }
    }

    if (tc.has_value()) {
        for (auto& ch : model.children) {
            if (!ch.is_element()) continue;
            if (ch.local == "listOfRules" || ch.local == "listOfInitialAssignments" ||
                ch.local == "listOfFunctionDefinitions" || ch.local == "listOfConstraints") {
                for (auto& item : ch.children) {
                    if (!item.is_element()) continue;
                    if (auto* math = item.first_child_elem("math")) {
                        apply_time_conversion_to_math(*math, *tc);
                    }
                    if (item.local == "rateRule") {
                        if (auto* math = item.first_child_elem("math")) {
                            wrap_math_divide(math, *tc);
                        }
                    }
                }
            } else if (ch.local == "listOfEvents") {
                for (auto& ev : ch.children) {
                    if (!ev.is_element()) continue;
                    if (auto* trig = ev.first_child_elem("trigger")) {
                        if (auto* math = trig->first_child_elem("math")) apply_time_conversion_to_math(*math, *tc);
                    }
                    if (auto* prio = ev.first_child_elem("priority")) {
                        if (auto* math = prio->first_child_elem("math")) apply_time_conversion_to_math(*math, *tc);
                    }
                    if (auto* delay = ev.first_child_elem("delay")) {
                        if (auto* math = delay->first_child_elem("math")) {
                            apply_time_conversion_to_math(*math, *tc);
                            wrap_math_multiply_ci(math, *tc);
                        }
                    }
                    if (auto* ealist = ev.first_child_elem("listOfEventAssignments")) {
                        for (auto& ea : ealist->children) {
                            if (ea.is_element()) {
                                if (auto* math = ea.first_child_elem("math")) apply_time_conversion_to_math(*math, *tc);
                            }
                        }
                    }
                }
            } else if (ch.local == "listOfReactions") {
                for (auto& rxn : ch.children) {
                    if (!rxn.is_element()) continue;
                    if (auto* kl = rxn.first_child_elem("kineticLaw")) {
                        if (auto* math = kl->first_child_elem("math")) {
                            apply_time_conversion_to_math(*math, *tc);
                        }
                    }
                }
            }
        }
    }

    // Extent/time factor on reaction kineticLaws
    if (auto* rxns = model.first_child_elem("listOfReactions")) {
        for (auto& rxn : rxns->children) {
            if (!rxn.is_element()) continue;
            auto* kl = rxn.first_child_elem("kineticLaw");
            if (!kl) continue;
            auto* math = kl->first_child_elem("math");
            if (!math || !first_math_expr_child(math)) continue;
            std::string pfx = first_math_expr_child(math)->prefix;
            if (ec.has_value() && tc.has_value()) {
                std::vector<DomNode> dargs;
                dargs.push_back(make_ci(*ec, pfx));
                dargs.push_back(make_ci(*tc, pfx));
                wrap_math_multiply_factor(math, make_apply("divide", std::move(dargs), pfx));
            } else if (ec.has_value()) {
                wrap_math_multiply_ci(math, *ec);
            } else if (tc.has_value()) {
                std::vector<DomNode> dargs;
                dargs.push_back(make_cn("1", "integer", pfx));
                dargs.push_back(make_ci(*tc, pfx));
                wrap_math_multiply_factor(math, make_apply("divide", std::move(dargs), pfx));
            }
        }
    }
}

void materialize_model_conversion_factor(DomNode& model) {
    auto cf = model.get_attr("conversionFactor");
    if (!cf.has_value() || cf->empty()) return;
    if (auto* sp_list = model.first_child_elem("listOfSpecies")) {
        for (auto& sp : sp_list->children) {
            if (sp.is_element() && sp.local == "species") {
                if (!sp.has_attr("conversionFactor")) {
                    sp.set_attr("conversionFactor", *cf);
                }
            }
        }
    }
    model.remove_attr("conversionFactor");
}

// Resolve <comp:sBaseRef> chain into a TargetRef on a flattened child model
struct ChildLookupEntry {
    const FlattenedModelInfo* info = nullptr;
    // Map from nested submodel prefix chain to child ports? Actually after recursive flattening,
    // any submodel `sub1` inside `child` already prefixed its IDs with `sub1__`,
    // and any port on `child` was already resolved into `child.ports`!
};

std::optional<TargetRef> resolve_sbaseref_on_flattened_child(
    const DomNode& ref_elem,
    const FlattenedModelInfo& child,
    const std::string& child_prefix = {}) {
    // Collect chain: [ref_elem, nested sBaseRef, ...]
    std::vector<const DomNode*> chain;
    const DomNode* cur = &ref_elem;
    while (cur != nullptr) {
        chain.push_back(cur);
        cur = cur->first_child_elem("sBaseRef", "comp");
    }

    // If single element
    if (chain.size() == 1) {
        if (auto pr = chain[0]->get_attr("portRef", "comp"); pr.has_value()) {
            auto it = child.ports.find(*pr);
            if (it != child.ports.end()) return it->second;
            return std::nullopt;
        }
        if (auto mid = chain[0]->get_attr("metaIdRef", "comp"); mid.has_value()) {
            return TargetRef{TargetRef::Kind::MetaId, child_prefix + *mid};
        }
        if (auto uid = chain[0]->get_attr("unitRef", "comp"); uid.has_value()) {
            return TargetRef{TargetRef::Kind::Unit, child_prefix + *uid};
        }
        if (auto idr = chain[0]->get_attr("idRef", "comp"); idr.has_value()) {
            return TargetRef{TargetRef::Kind::Id, child_prefix + *idr};
        }
        return std::nullopt;
    }

    // Multi-level chain e.g. idRef="sub2" -> sBaseRef(idRef="sub1") -> sBaseRef(idRef="S1")
    // or portRef at root or leaf
    std::string combined_prefix;
    for (std::size_t i = 0; i + 1 < chain.size(); ++i) {
        if (auto idr = chain[i]->get_attr("idRef", "comp"); idr.has_value()) {
            combined_prefix += *idr + "__";
        } else if (auto pr = chain[i]->get_attr("portRef", "comp"); pr.has_value()) {
            const OrderedMap<std::string, TargetRef>* port_map = nullptr;
            if (combined_prefix.empty()) {
                port_map = &child.ports;
            } else {
                auto np_it = child.nested_ports.find(combined_prefix);
                if (np_it != child.nested_ports.end()) {
                    port_map = &np_it->second;
                }
            }
            if (!port_map) return std::nullopt;
            auto it = port_map->find(*pr);
            if (it == port_map->end()) return std::nullopt;
            std::string sub_val = it->second.value;
            if (!child_prefix.empty() && sub_val.rfind(child_prefix, 0) == 0) {
                sub_val.erase(0, child_prefix.size());
            }
            combined_prefix += sub_val + "__";
        } else {
            return std::nullopt;
        }
    }
    const DomNode* leaf = chain.back();
    if (auto pr = leaf->get_attr("portRef", "comp"); pr.has_value()) {
        auto np_it = child.nested_ports.find(combined_prefix);
        if (np_it != child.nested_ports.end()) {
            auto pit = np_it->second.find(*pr);
            if (pit != np_it->second.end()) return pit->second;
        }
        return std::nullopt;
    }
    if (auto idr = leaf->get_attr("idRef", "comp"); idr.has_value()) {
        return TargetRef{TargetRef::Kind::Id, child_prefix + combined_prefix + *idr};
    }
    if (auto uid = leaf->get_attr("unitRef", "comp"); uid.has_value()) {
        return TargetRef{TargetRef::Kind::Unit, child_prefix + combined_prefix + *uid};
    }
    if (auto mid = leaf->get_attr("metaIdRef", "comp"); mid.has_value()) {
        return TargetRef{TargetRef::Kind::MetaId, child_prefix + combined_prefix + *mid};
    }
    return std::nullopt;
}

bool has_element_child(const DomNode& node) {
    for (const auto& ch : node.children) {
        if (ch.is_element()) return true;
    }
    return false;
}

bool delete_target_in_node(DomNode& parent, const TargetRef& target) {
    bool removed_any = false;
    for (auto it = parent.children.begin(); it != parent.children.end();) {
        if (!it->is_element()) {
            ++it;
            continue;
        }
        bool match = false;
        if (target.kind == TargetRef::Kind::Id || target.kind == TargetRef::Kind::Unit) {
            auto id = it->get_attr("id");
            if (id.has_value() && *id == target.value) match = true;
        } else if (target.kind == TargetRef::Kind::MetaId) {
            auto mid = it->get_attr("metaid");
            if (mid.has_value() && *mid == target.value) match = true;
        }
        if (match) {
            it = parent.children.erase(it);
            removed_any = true;
        } else {
            if (delete_target_in_node(*it, target)) {
                removed_any = true;
                if (it->local.rfind("listOf", 0) == 0 && !has_element_child(*it)) {
                    it = parent.children.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }
    return removed_any;
}

DomNode* find_element_by_target(DomNode& node, const TargetRef& target) {
    if (!node.is_element()) return nullptr;
    if (node.local == "annotation" || node.local == "notes" || node.ns_uri == kMathmlNs) {
        return nullptr;
    }
    if (target.kind == TargetRef::Kind::Id || target.kind == TargetRef::Kind::Unit) {
        if (auto id = node.get_attr("id"); id.has_value() && *id == target.value) {
            return &node;
        }
    } else if (target.kind == TargetRef::Kind::MetaId) {
        if (auto mid = node.get_attr("metaid"); mid.has_value() && *mid == target.value) {
            return &node;
        }
    }
    for (auto& ch : node.children) {
        if (DomNode* found = find_element_by_target(ch, target)) {
            return found;
        }
    }
    return nullptr;
}

DomNode* find_enclosing_kinetic_law(DomNode& node, const DomNode* target, DomNode* cur_kl = nullptr) {
    if (!node.is_element()) return nullptr;
    if (&node == target) return cur_kl;
    DomNode* next_kl = (node.local == "kineticLaw") ? &node : cur_kl;
    for (auto& ch : node.children) {
        if (DomNode* found = find_enclosing_kinetic_law(ch, target, next_kl)) {
            return found;
        }
    }
    return nullptr;
}

void rewrite_math_symbol_replacement(DomNode& node,
                                     const std::string& old_id,
                                     const std::string& new_id,
                                     const std::optional<std::string>& cf_id,
                                     const std::unordered_set<std::string>& shadowed) {
    if (!node.is_element()) return;
    if (node.local == "lambda") {
        auto next_shadowed = shadowed;
        collect_bvars_in_lambda(node, next_shadowed);
        for (auto& ch : node.children) {
            if (ch.is_element() && ch.local != "bvar") {
                rewrite_math_symbol_replacement(ch, old_id, new_id, cf_id, next_shadowed);
            }
        }
        return;
    }
    if (node.local == "ci") {
        std::string sym = trim_copy(node.all_text());
        if (sym == old_id && shadowed.find(sym) == shadowed.end()) {
            if (cf_id.has_value() && !cf_id->empty()) {
                std::string pfx = node.prefix;
                std::vector<DomNode> args;
                args.push_back(make_ci(new_id, pfx));
                args.push_back(make_ci(*cf_id, pfx));
                node = make_apply("divide", std::move(args), pfx);
            } else {
                node.set_text(new_id);
            }
        }
        return;
    }
    for (auto& ch : node.children) {
        rewrite_math_symbol_replacement(ch, old_id, new_id, cf_id, shadowed);
    }
}

void apply_symbol_replacement_across_model(DomNode& node,
                                           const std::string& old_id,
                                           const std::string& new_id,
                                           const std::optional<std::string>& cf_id,
                                           bool in_kinetic_law,
                                           const std::unordered_set<std::string>& local_shadowed) {
    if (!node.is_element()) return;
    if (node.local == "annotation" || node.local == "notes") return;

    if (node.ns_uri == kMathmlNs) {
        rewrite_math_symbol_replacement(node, old_id, new_id, cf_id, local_shadowed);
        return;
    }

    bool now_kl = in_kinetic_law || (node.local == "kineticLaw");
    std::unordered_set<std::string> next_shadowed = local_shadowed;
    if (node.local == "kineticLaw") {
        collect_local_param_ids_in_kl(node, next_shadowed);
    }

    // Rewrite target attributes on rules, initialAssignments, eventAssignments
    if (node.local == "assignmentRule" || node.local == "rateRule" || node.local == "eventAssignment") {
        if (auto var = node.get_attr("variable"); var.has_value() && *var == old_id) {
            node.set_attr("variable", new_id);
            for (auto& ch : node.children) {
                if (ch.is_element() && ch.ns_uri == kMathmlNs) {
                    rewrite_math_symbol_replacement(ch, old_id, new_id, cf_id, next_shadowed);
                    if (cf_id.has_value() && !cf_id->empty()) {
                        wrap_math_multiply_right_ci(&ch, *cf_id);
                    }
                }
            }
            return;
        }
    }
    if (node.local == "initialAssignment") {
        if (auto sym = node.get_attr("symbol"); sym.has_value() && *sym == old_id) {
            node.set_attr("symbol", new_id);
            for (auto& ch : node.children) {
                if (ch.is_element() && ch.ns_uri == kMathmlNs) {
                    rewrite_math_symbol_replacement(ch, old_id, new_id, cf_id, next_shadowed);
                    if (cf_id.has_value() && !cf_id->empty()) {
                        wrap_math_multiply_right_ci(&ch, *cf_id);
                    }
                }
            }
            return;
        }
    }

    static constexpr const char* kRefAttrs[] = {
        "compartment", "species", "variable", "symbol",
        "units", "conversionFactor", "outside", "speciesType", "compartmentType",
        "substanceUnits", "timeUnits", "volumeUnits", "areaUnits", "lengthUnits", "extentUnits"
    };
    for (const char* attr_name : kRefAttrs) {
        if (auto val = node.get_attr(attr_name); val.has_value() && *val == old_id) {
            node.set_attr(attr_name, new_id);
        }
    }

    for (auto& ch : node.children) {
        apply_symbol_replacement_across_model(ch, old_id, new_id, cf_id, now_kl, next_shadowed);
    }
}

void strip_comp_from_node(DomNode& node) {
    node.attrs.erase(
        std::remove_if(node.attrs.begin(), node.attrs.end(),
                       [](const DomAttr& a) { return is_comp_namespace(a.ns_uri); }),
        node.attrs.end());
    node.xmlns_decls.erase(
        std::remove_if(node.xmlns_decls.begin(), node.xmlns_decls.end(),
                       [](const auto& kv) { return is_comp_namespace(kv.second); }),
        node.xmlns_decls.end());
    node.children.erase(
        std::remove_if(node.children.begin(), node.children.end(),
                       [](const DomNode& ch) { return ch.is_element() && is_comp_namespace(ch.ns_uri); }),
        node.children.end());
    for (auto& ch : node.children) {
        if (ch.is_element()) {
            strip_comp_from_node(ch);
        }
    }
}

void merge_list_items(DomNode& target_model,
                      const DomNode& child_model,
                      const std::string& list_name,
                      const std::string& core_ns,
                      const std::string& core_prefix) {
    const DomNode* src_list = child_model.first_child_elem(list_name);
    if (!src_list) return;
    bool has_elements = false;
    for (const auto& ch : src_list->children) {
        if (ch.is_element()) {
            has_elements = true;
            break;
        }
    }
    if (!has_elements) return;

    DomNode* dst_list = target_model.first_child_elem(list_name);
    if (!dst_list) {
        DomNode created;
        created.kind = DomNode::Kind::Element;
        created.ns_uri = core_ns;
        created.prefix = core_prefix;
        created.local = list_name;
        target_model.children.push_back(std::move(created));
        dst_list = &target_model.children.back();
    }
    for (const auto& item : src_list->children) {
        if (item.is_element()) {
            dst_list->children.push_back(item);
        }
    }
}

struct CompContext {
#ifndef BNG3_HOSTED_PROFILE
    std::filesystem::path root_dir;
    std::unordered_map<std::string, DomNode> parsed_external_docs;
#endif
};

struct ReplacementSpec {
    bool is_replaced_by = false;
    std::string parent_id;
    std::string parent_local;
    DomNode* parent_elem = nullptr;
    std::string submodel_ref;
    const DomNode* ref_elem = nullptr;
    std::optional<std::string> conversion_factor;
    std::optional<std::string> deletion;
};

void collect_replacements(DomNode& node,
                          bool in_kinetic_law,
                          std::vector<ReplacementSpec>& out) {
    if (!node.is_element()) return;
    if (node.local == "annotation" || node.local == "notes" || node.ns_uri == kMathmlNs) {
        return;
    }
    bool now_kl = in_kinetic_law || (node.local == "kineticLaw");
    bool is_local_param = now_kl && (node.local == "localParameter" || node.local == "parameter");
    std::string parent_id = is_local_param ? std::string{} : node.attr_str("id");

    for (const auto& ch : node.children) {
        if (!ch.is_element() || !is_comp_namespace(ch.ns_uri)) continue;
        if (ch.local == "listOfReplacedElements") {
            for (const auto& re : ch.children) {
                if (!re.is_element() || re.local != "replacedElement") continue;
                std::string sub_ref = re.attr_str("submodelRef", "comp");
                if (sub_ref.empty()) continue;
                ReplacementSpec spec;
                spec.is_replaced_by = false;
                spec.parent_id = parent_id;
                spec.parent_local = node.local;
                spec.parent_elem = &node;
                spec.submodel_ref = std::move(sub_ref);
                spec.ref_elem = &re;
                spec.conversion_factor = re.get_attr("conversionFactor", "comp");
                spec.deletion = re.get_attr("deletion", "comp");
                out.push_back(std::move(spec));
            }
        } else if (ch.local == "replacedBy") {
            std::string sub_ref = ch.attr_str("submodelRef", "comp");
            if (sub_ref.empty()) continue;
            ReplacementSpec spec;
            spec.is_replaced_by = true;
            spec.parent_id = parent_id;
            spec.parent_local = node.local;
            spec.parent_elem = &node;
            spec.submodel_ref = std::move(sub_ref);
            spec.ref_elem = &ch;
            spec.conversion_factor = ch.get_attr("conversionFactor", "comp");
            out.push_back(std::move(spec));
        }
    }

    for (auto& ch : node.children) {
        collect_replacements(ch, now_kl, out);
    }
}

bool delete_marked_nodes(DomNode& parent, const std::unordered_set<const DomNode*>& targets) {
    if (targets.empty()) return false;
    bool removed_any = false;
    std::vector<char> keep(parent.children.size(), 1);
    for (std::size_t i = 0; i < parent.children.size(); ++i) {
        DomNode& ch = parent.children[i];
        if (!ch.is_element()) continue;
        if (targets.count(&ch) > 0) {
            keep[i] = 0;
            removed_any = true;
        } else if (delete_marked_nodes(ch, targets)) {
            removed_any = true;
            if (ch.local.rfind("listOf", 0) == 0 && !has_element_child(ch)) {
                keep[i] = 0;
            }
        }
    }
    if (removed_any) {
        std::vector<DomNode> next_children;
        next_children.reserve(parent.children.size());
        for (std::size_t i = 0; i < parent.children.size(); ++i) {
            if (keep[i]) {
                next_children.push_back(std::move(parent.children[i]));
            }
        }
        parent.children = std::move(next_children);
    }
    return removed_any;
}

FlattenedModelInfo flatten_model_recursive(
    const DomNode& doc_root,
    const DomNode& model_node,
    CompContext& ctx,
#ifndef BNG3_HOSTED_PROFILE
    const std::filesystem::path& current_dir,
    std::set<std::string>& active_external_stack,
#endif
    int recursion_depth);

#ifndef BNG3_HOSTED_PROFILE
FlattenedModelInfo flatten_external_model_definition(
    const DomNode* emd,
    CompContext& ctx,
    const std::filesystem::path& current_dir,
    std::set<std::string>& active_external_stack,
    int recursion_depth) {
    if (recursion_depth > 64) {
        throw std::runtime_error("comp submodel recursion depth exceeded 64");
    }
    std::string src = emd->attr_str("source", "comp");
    std::string target_model_ref = emd->attr_str("modelRef", "comp");
    std::filesystem::path ext_path;
    std::string path_err;
    if (!resolve_confined_external_path(src, current_dir, ctx.root_dir, ext_path, path_err)) {
        throw std::runtime_error("comp external model resolution failed: " + path_err);
    }
    std::string ext_key = ext_path.string();
    std::string stack_key = ext_key + "#" + target_model_ref;
    if (active_external_stack.count(stack_key) > 0) {
        throw std::runtime_error("comp external model cycle detected at \"" + src + "\"");
    }
    auto doc_cache_it = ctx.parsed_external_docs.find(ext_key);
    if (doc_cache_it == ctx.parsed_external_docs.end()) {
        std::string ext_bytes;
        if (!read_file_bytes(ext_path, ext_bytes)) {
            throw std::runtime_error("comp external source \"" + ext_key + "\" is not readable");
        }
        DomNode ext_root;
        std::string parse_err;
        if (!parse_dom(ext_bytes, ext_root, parse_err)) {
            throw std::runtime_error("comp external source \"" + ext_key + "\" is not readable SBML: " + parse_err);
        }
        doc_cache_it = ctx.parsed_external_docs.emplace(ext_key, std::move(ext_root)).first;
    }
    const DomNode& ext_root = doc_cache_it->second;
    const DomNode* target_model = nullptr;
    const DomNode* chained_emd = nullptr;
    if (target_model_ref.empty()) {
        target_model = ext_root.first_child_elem("model");
    } else {
        for (const auto& ch : ext_root.children) {
            if (!ch.is_element()) continue;
            if (ch.local == "model" && ch.attr_str("id") == target_model_ref) {
                target_model = &ch;
                break;
            }
            if (is_comp_namespace(ch.ns_uri) && ch.local == "listOfModelDefinitions") {
                for (const auto& md : ch.children) {
                    if (md.is_element() && md.local == "modelDefinition" &&
                        md.attr_str("id") == target_model_ref) {
                        target_model = &md;
                        break;
                    }
                }
                if (target_model) break;
            }
            if (is_comp_namespace(ch.ns_uri) && ch.local == "listOfExternalModelDefinitions") {
                for (const auto& next_emd : ch.children) {
                    if (next_emd.is_element() && next_emd.local == "externalModelDefinition" &&
                        next_emd.attr_str("id", "comp") == target_model_ref) {
                        chained_emd = &next_emd;
                        break;
                    }
                }
                if (chained_emd) break;
            }
        }
    }
    if (target_model == nullptr && chained_emd == nullptr) {
        throw std::runtime_error("comp external source \"" + ext_key +
                                 "\" has no model \"" + target_model_ref + "\"");
    }
    active_external_stack.insert(stack_key);
    struct StackGuard {
        std::set<std::string>& st;
        const std::string& key;
        ~StackGuard() { st.erase(key); }
    } guard{active_external_stack, stack_key};
    if (chained_emd != nullptr) {
        return flatten_external_model_definition(
            chained_emd, ctx, ext_path.parent_path(), active_external_stack, recursion_depth + 1);
    }
    return flatten_model_recursive(
        ext_root, *target_model, ctx, ext_path.parent_path(),
        active_external_stack, recursion_depth + 1);
}
#endif

FlattenedModelInfo flatten_model_recursive(
    const DomNode& doc_root,
    const DomNode& model_node,
    CompContext& ctx,
#ifndef BNG3_HOSTED_PROFILE
    const std::filesystem::path& current_dir,
    std::set<std::string>& active_external_stack,
#endif
    int recursion_depth) {
    if (recursion_depth > 64) {
        throw std::runtime_error("comp submodel recursion depth exceeded 64");
    }

    DomNode work = model_node;
    work.local = "model";
    if (!is_core_namespace(work.ns_uri)) {
        work.ns_uri = doc_root.ns_uri;
        work.prefix = doc_root.prefix;
    }

    materialize_model_conversion_factor(work);

    // Collect modelDefinitions and externalModelDefinitions from doc_root
    std::unordered_map<std::string, const DomNode*> local_model_defs;
    std::unordered_map<std::string, const DomNode*> ext_model_defs;
    for (const auto& ch : doc_root.children) {
        if (!ch.is_element()) continue;
        if (is_comp_namespace(ch.ns_uri) && ch.local == "listOfModelDefinitions") {
            for (const auto& md : ch.children) {
                if (md.is_element() && md.local == "modelDefinition") {
                    std::string id = md.attr_str("id");
                    if (!id.empty()) local_model_defs[id] = &md;
                }
            }
        } else if (is_comp_namespace(ch.ns_uri) && ch.local == "listOfExternalModelDefinitions") {
            for (const auto& emd : ch.children) {
                if (emd.is_element() && emd.local == "externalModelDefinition") {
                    std::string id = emd.attr_str("id", "comp");
                    if (!id.empty()) ext_model_defs[id] = &emd;
                }
            }
        }
    }

    auto resolve_alias = [](const std::unordered_map<std::string, std::string>& aliases,
                            const std::string& start) -> std::string {
        std::string cur = start;
        std::unordered_set<std::string> seen;
        while (seen.insert(cur).second) {
            auto it = aliases.find(cur);
            if (it == aliases.end()) break;
            cur = it->second;
        }
        return cur;
    };

    // Instantiate each submodel
    OrderedMap<std::string, FlattenedModelInfo> submodels;
    OrderedMap<std::string, std::pair<std::optional<std::string>, std::optional<std::string>>> submodel_conv_factors;
    std::unordered_map<std::string, std::unordered_map<std::string, std::optional<std::string>>> submodel_deletions;
    if (DomNode* sm_list = work.first_child_elem("listOfSubmodels", "comp")) {
        for (const auto& sm : sm_list->children) {
            if (!sm.is_element() || sm.local != "submodel") continue;
            std::string sm_id = sm.attr_str("id", "comp");
            std::string model_ref = sm.attr_str("modelRef", "comp");
            if (sm_id.empty() || model_ref.empty()) {
                throw std::runtime_error("comp submodel missing comp:id or comp:modelRef");
            }

            FlattenedModelInfo child_info;
            auto local_it = local_model_defs.find(model_ref);
            if (local_it != local_model_defs.end()) {
                child_info = flatten_model_recursive(
                    doc_root, *local_it->second, ctx,
#ifndef BNG3_HOSTED_PROFILE
                    current_dir, active_external_stack,
#endif
                    recursion_depth + 1);
            } else {
                auto ext_it = ext_model_defs.find(model_ref);
                if (ext_it == ext_model_defs.end()) {
                    throw std::runtime_error("comp submodel \"" + sm_id +
                                             "\" references unknown modelRef \"" + model_ref + "\"");
                }
#ifdef BNG3_HOSTED_PROFILE
                throw std::runtime_error(
                    "comp externalModelDefinitions need a source-relative resolver; "
                    "hierarchy was not flattened");
#else
                child_info = flatten_external_model_definition(
                    ext_it->second, ctx, current_dir, active_external_stack, recursion_depth);
#endif
            }

            // Apply deletions declared on this submodel
            std::unordered_map<std::string, std::optional<std::string>> del_map;
            if (const DomNode* del_list = sm.first_child_elem("listOfDeletions", "comp")) {
                for (const auto& del : del_list->children) {
                    if (!del.is_element() || del.local != "deletion") continue;
                    auto target = resolve_sbaseref_on_flattened_child(del, child_info);
                    if (!target.has_value()) {
                        throw std::runtime_error("comp deletion could not be resolved in submodel \"" + sm_id + "\"");
                    }
                    std::optional<std::string> deleted_id;
                    if (DomNode* del_elem = find_element_by_target(child_info.model, *target)) {
                        std::string did = del_elem->attr_str("id");
                        if (!did.empty()) deleted_id = std::move(did);
                    } else if (target->kind == TargetRef::Kind::Id || target->kind == TargetRef::Kind::Unit) {
                        std::string resolved = resolve_alias(child_info.id_aliases, target->value);
                        if (!resolved.empty()) deleted_id = std::move(resolved);
                    }
                    std::string del_id = del.attr_str("id", "comp");
                    delete_target_in_node(child_info.model, *target);
                    if (!del_id.empty()) {
                        del_map[del_id] = std::move(deleted_id);
                    }
                }
            }

            // Prefix all global ids & metaids in child_info.model with `sm_id + "__"`
            std::string pfx = sm_id + "__";
            std::unordered_set<std::string> child_ids;
            std::unordered_set<std::string> child_metaids;
            collect_global_ids_in_model(child_info.model, false, child_ids, child_metaids);

            std::unordered_map<std::string, std::string> id_map;
            id_map.reserve(child_ids.size());
            for (const auto& id : child_ids) {
                id_map[id] = pfx + id;
            }
            std::unordered_map<std::string, std::string> metaid_map;
            metaid_map.reserve(child_metaids.size());
            for (const auto& mid : child_metaids) {
                metaid_map[mid] = pfx + mid;
            }

            std::unordered_set<std::string> empty_shadow;
            prefix_model_elements(child_info.model, pfx, id_map, metaid_map, false, empty_shadow);

            for (auto& [del_id, did] : del_map) {
                (void)del_id;
                if (did.has_value()) {
                    auto it = id_map.find(*did);
                    if (it != id_map.end()) {
                        *did = it->second;
                    } else {
                        *did = pfx + *did;
                    }
                }
            }
            submodel_deletions[sm_id] = std::move(del_map);

            // Update child_info.ports, nested_ports, and aliases to reflect prefixed IDs/metaIds
            auto prefix_port_map = [&](OrderedMap<std::string, TargetRef>& pmap) {
                for (auto& [port_id, tref] : pmap) {
                    (void)port_id;
                    if (tref.kind == TargetRef::Kind::MetaId) {
                        auto it = metaid_map.find(tref.value);
                        if (it != metaid_map.end()) tref.value = it->second;
                    } else {
                        auto it = id_map.find(tref.value);
                        if (it != id_map.end()) tref.value = it->second;
                    }
                }
            };
            prefix_port_map(child_info.ports);
            for (auto& [sub_chain, sub_ports] : child_info.nested_ports) {
                (void)sub_chain;
                prefix_port_map(sub_ports);
            }
            if (!child_info.id_aliases.empty()) {
                std::unordered_map<std::string, std::string> prefixed_aliases;
                prefixed_aliases.reserve(child_info.id_aliases.size());
                for (const auto& [old_id, new_id] : child_info.id_aliases) {
                    prefixed_aliases[pfx + old_id] = pfx + new_id;
                }
                child_info.id_aliases = std::move(prefixed_aliases);
            }
            if (!child_info.metaid_aliases.empty()) {
                std::unordered_map<std::string, std::string> prefixed_meta_aliases;
                prefixed_meta_aliases.reserve(child_info.metaid_aliases.size());
                for (const auto& [old_mid, new_mid] : child_info.metaid_aliases) {
                    prefixed_meta_aliases[pfx + old_mid] = pfx + new_mid;
                }
                child_info.metaid_aliases = std::move(prefixed_meta_aliases);
            }

            // Record submodel timeConversionFactor and extentConversionFactor (applied after replacements, matching libSBML)
            auto tc = sm.get_attr("timeConversionFactor", "comp");
            auto ec = sm.get_attr("extentConversionFactor", "comp");
            submodel_conv_factors.insert_or_assign(sm_id, std::make_pair(std::move(tc), std::move(ec)));

            submodels.insert_or_assign(sm_id, std::move(child_info));
        }
    }

    // Build nested_ports lookup for THIS model and resolve own_ports (supporting submodel portRefs)
    std::unordered_map<std::string, OrderedMap<std::string, TargetRef>> own_nested_ports;
    for (const auto& [sm_id, child_info] : submodels) {
        std::string sm_pfx = sm_id + "__";
        if (!child_info.ports.empty()) {
            own_nested_ports[sm_pfx] = child_info.ports;
        }
        for (const auto& [sub_chain, sub_ports] : child_info.nested_ports) {
            if (!sub_ports.empty()) {
                own_nested_ports[sm_pfx + sub_chain] = sub_ports;
            }
        }
    }

    OrderedMap<std::string, TargetRef> own_ports;
    if (const DomNode* port_list = work.first_child_elem("listOfPorts", "comp")) {
        FlattenedModelInfo self_lookup;
        self_lookup.nested_ports = own_nested_ports;
        for (const auto& port : port_list->children) {
            if (!port.is_element() || port.local != "port") continue;
            std::string pid = port.attr_str("id", "comp");
            if (pid.empty()) continue;
            if (auto resolved = resolve_sbaseref_on_flattened_child(port, self_lookup); resolved.has_value()) {
                own_ports.insert_or_assign(pid, *resolved);
            }
        }
    }

    // Collect and apply replacements (listOfReplacedElements and replacedBy)
    std::vector<ReplacementSpec> replacements;
    collect_replacements(work, false, replacements);

    std::unordered_set<const DomNode*> parents_to_delete;
    std::unordered_map<std::string, std::unordered_set<const DomNode*>> child_nodes_to_delete;
    std::unordered_map<std::string, std::string> own_id_aliases;
    std::unordered_map<std::string, std::string> own_metaid_aliases;

    // Apply replacements in order
    for (const auto& rep : replacements) {
        auto sm_it = submodels.find(rep.submodel_ref);
        if (sm_it == submodels.end()) {
            throw std::runtime_error("comp replacement references unknown submodel \"" + rep.submodel_ref + "\"");
        }
        FlattenedModelInfo& child_info = sm_it->second;

        // Handle comp:deletion on replacedElement BEFORE resolving SBaseRef attributes
        if (rep.deletion.has_value() && !rep.deletion->empty()) {
            auto dsm_it = submodel_deletions.find(rep.submodel_ref);
            if (dsm_it == submodel_deletions.end() ||
                dsm_it->second.find(*rep.deletion) == dsm_it->second.end()) {
                throw std::runtime_error("comp replacement references unknown deletion \"" +
                                         *rep.deletion + "\" in submodel \"" + rep.submodel_ref + "\"");
            }
            const auto& deleted_id = dsm_it->second.at(*rep.deletion);
            if (deleted_id.has_value() && !deleted_id->empty() && !rep.parent_id.empty()) {
                std::optional<std::string> cf_for_rewrite = rep.conversion_factor;
                if (rep.is_replaced_by) {
                    cf_for_rewrite = std::nullopt;
                }
                if (*deleted_id != rep.parent_id || cf_for_rewrite.has_value()) {
                    std::unordered_set<std::string> empty_shadow;
                    apply_symbol_replacement_across_model(
                        child_info.model, *deleted_id, rep.parent_id, cf_for_rewrite, false, empty_shadow);
                    apply_symbol_replacement_across_model(
                        work, *deleted_id, rep.parent_id, cf_for_rewrite, false, empty_shadow);
                }
            }
            continue;
        }

        std::optional<TargetRef> target =
            resolve_sbaseref_on_flattened_child(*rep.ref_elem, child_info, rep.submodel_ref + "__");
        if (!target.has_value()) {
            throw std::runtime_error("comp replacement could not resolve target in submodel \"" + rep.submodel_ref + "\"");
        }

        DomNode* target_elem = find_element_by_target(child_info.model, *target);
        if (!target_elem) {
            if (target->kind == TargetRef::Kind::Id || target->kind == TargetRef::Kind::Unit) {
                std::string resolved = resolve_alias(child_info.id_aliases, target->value);
                if (resolved != target->value) {
                    target->value = std::move(resolved);
                    target_elem = find_element_by_target(child_info.model, *target);
                }
            } else if (target->kind == TargetRef::Kind::MetaId) {
                std::string resolved = resolve_alias(child_info.metaid_aliases, target->value);
                if (resolved != target->value) {
                    target->value = std::move(resolved);
                    target_elem = find_element_by_target(child_info.model, *target);
                }
            }
        }
        if (!target_elem) {
            // Already deleted or replaced
            continue;
        }
        std::string target_id = target_elem->attr_str("id");
        std::string target_metaid = target_elem->attr_str("metaid");
        DomNode* enclosing_kl =
            (target_elem->local == "localParameter" || target_elem->local == "parameter")
                ? find_enclosing_kinetic_law(child_info.model, target_elem)
                : nullptr;

        if (rep.is_replaced_by) {
            // Matching libSBML comp flattening: replacedBy removes the parent element
            // and retains the submodel target element in its submodel list position,
            // taking the parent's id (and metaid if set on the parent).
            if (!rep.parent_id.empty()) {
                target_elem->set_attr("id", rep.parent_id);
                if (!target_id.empty() && target_id != rep.parent_id) {
                    own_id_aliases[target_id] = rep.parent_id;
                }
            }
            if (rep.parent_elem) {
                if (auto p_mid = rep.parent_elem->get_attr("metaid"); p_mid.has_value() && !p_mid->empty()) {
                    target_elem->set_attr("metaid", *p_mid);
                    if (!target_metaid.empty() && target_metaid != *p_mid) {
                        own_metaid_aliases[target_metaid] = *p_mid;
                    }
                }
                parents_to_delete.insert(rep.parent_elem);
            }
        } else {
            // Defer deletion until after all replacements run so descendant elements
            // (e.g. speciesReference inside a replaced reaction) still resolve and
            // rewrite their symbol references before the parent container is removed.
            auto& marked = child_nodes_to_delete[rep.submodel_ref];
            if (!marked.insert(target_elem).second) {
                // Already scheduled for deletion by an earlier replacement
                continue;
            }
        }

        if (!target_id.empty() && !rep.parent_id.empty()) {
            std::optional<std::string> cf_for_rewrite = rep.conversion_factor;
            if (rep.is_replaced_by) {
                // For replacedBy, conversionFactor converts submodel->parent (inverse of replacedElement)
                cf_for_rewrite = std::nullopt;
            }
            if (target_id != rep.parent_id || cf_for_rewrite.has_value()) {
                std::unordered_set<std::string> empty_shadow;
                if (enclosing_kl != nullptr) {
                    if (DomNode* math = enclosing_kl->first_child_elem("math")) {
                        rewrite_math_symbol_replacement(
                            *math, target_id, rep.parent_id, cf_for_rewrite, empty_shadow);
                    }
                } else {
                    apply_symbol_replacement_across_model(
                        child_info.model, target_id, rep.parent_id, cf_for_rewrite, false, empty_shadow);
                    apply_symbol_replacement_across_model(
                        work, target_id, rep.parent_id, cf_for_rewrite, false, empty_shadow);
                }
            }
        }
    }

    for (auto& [sm_id, targets] : child_nodes_to_delete) {
        auto sm_it = submodels.find(sm_id);
        if (sm_it != submodels.end()) {
            delete_marked_nodes(sm_it->second.model, targets);
        }
    }
    delete_marked_nodes(work, parents_to_delete);

    // Propagate child replacedBy aliases through this model's aliases for multi-level replacedBy chains
    for (const auto& [sm_id, child_info] : submodels) {
        (void)sm_id;
        for (const auto& [old_id, new_id] : child_info.id_aliases) {
            if (own_id_aliases.find(old_id) == own_id_aliases.end()) {
                own_id_aliases[old_id] = new_id;
            }
        }
        for (const auto& [old_mid, new_mid] : child_info.metaid_aliases) {
            if (own_metaid_aliases.find(old_mid) == own_metaid_aliases.end()) {
                own_metaid_aliases[old_mid] = new_mid;
            }
        }
    }
    auto apply_own_aliases_to_ports = [&](OrderedMap<std::string, TargetRef>& pmap) {
        for (auto& [port_id, tref] : pmap) {
            (void)port_id;
            if (tref.kind == TargetRef::Kind::MetaId) {
                tref.value = resolve_alias(own_metaid_aliases, tref.value);
            } else {
                tref.value = resolve_alias(own_id_aliases, tref.value);
            }
        }
    };
    apply_own_aliases_to_ports(own_ports);
    for (auto& [sub_chain, sub_ports] : own_nested_ports) {
        (void)sub_chain;
        apply_own_aliases_to_ports(sub_ports);
    }

    // Apply submodel timeConversionFactor and extentConversionFactor after replacements
    for (auto& [sm_id, child_info] : submodels) {
        auto cf_it = submodel_conv_factors.find(sm_id);
        if (cf_it != submodel_conv_factors.end()) {
            apply_submodel_conversion_factors(child_info.model, cf_it->second.first, cf_it->second.second);
        }
    }

    // Merge all remaining child elements into `work` in canonical container order
    static constexpr const char* kListOrder[] = {
        "listOfFunctionDefinitions",
        "listOfUnitDefinitions",
        "listOfCompartmentTypes",
        "listOfSpeciesTypes",
        "listOfCompartments",
        "listOfSpecies",
        "listOfParameters",
        "listOfInitialAssignments",
        "listOfRules",
        "listOfConstraints",
        "listOfReactions",
        "listOfEvents",
    };
    for (const auto& [sm_id, child_info] : submodels) {
        (void)sm_id;
        for (const char* list_name : kListOrder) {
            merge_list_items(work, child_info.model, list_name, work.ns_uri, work.prefix);
        }
    }

    // Strip comp attributes/elements from `work`
    strip_comp_from_node(work);

    FlattenedModelInfo result;
    result.model = std::move(work);
    result.ports = std::move(own_ports);
    result.nested_ports = std::move(own_nested_ports);
    result.id_aliases = std::move(own_id_aliases);
    result.metaid_aliases = std::move(own_metaid_aliases);
    return result;
}

// Guard matching parser.py::_has_unflattened_external_submodel_deletions + _flatten_simple_external_comp
bool is_supported_external_deletion_document(const DomNode& root, const DomNode& model) {
    // Check if any submodel references an externalModelDefinition AND has listOfDeletions
    std::unordered_set<std::string> ext_ids;
    std::unordered_map<std::string, const DomNode*> ext_nodes;
    for (const auto& ch : root.children) {
        if (ch.is_element() && is_comp_namespace(ch.ns_uri) &&
            ch.local == "listOfExternalModelDefinitions") {
            for (const auto& emd : ch.children) {
                if (emd.is_element() && emd.local == "externalModelDefinition") {
                    std::string id = emd.attr_str("id", "comp");
                    if (!id.empty()) {
                        ext_ids.insert(id);
                        ext_nodes[id] = &emd;
                    }
                }
            }
        }
    }
    if (ext_ids.empty()) return true;

    const DomNode* sm_list = model.first_child_elem("listOfSubmodels", "comp");
    if (!sm_list) return true;

    bool has_ext_deletion = false;
    int sm_count = 0;
    const DomNode* single_sm = nullptr;
    for (const auto& sm : sm_list->children) {
        if (!sm.is_element() || sm.local != "submodel") continue;
        ++sm_count;
        single_sm = &sm;
        if (ext_ids.count(sm.attr_str("modelRef", "comp")) > 0 &&
            sm.first_child_elem("listOfDeletions", "comp") != nullptr) {
            has_ext_deletion = true;
        }
    }
    if (!has_ext_deletion) return true;

    // Must match _flatten_simple_external_comp shape to be accepted
    if (sm_count != 1 || ext_nodes.size() != 1 || !single_sm) return false;
    for (const auto& ch : model.children) {
        if (!ch.is_element()) continue;
        if (&ch != sm_list && ch.local != "notes" && ch.local != "annotation") {
            return false;
        }
    }
    // Check deletions on single_sm: only reaction idRef or InitialAssignment/Rule metaIdRef
    const DomNode* del_list = single_sm->first_child_elem("listOfDeletions", "comp");
    if (!del_list) return false;
    for (const auto& del : del_list->children) {
        if (!del.is_element()) continue;
        if (del.local != "deletion") return false;
        if (!del.get_attr("idRef", "comp").has_value() &&
            !del.get_attr("metaIdRef", "comp").has_value()) {
            return false;
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Pure-C++20 RFC 1321 MD5
// ---------------------------------------------------------------------------

std::string md5_hex(std::string_view data) {
    static constexpr uint32_t kS[64] = {
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
    };
    static constexpr uint32_t kK[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu,
        0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
        0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
        0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
        0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
        0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
        0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
        0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
        0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
        0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u,
        0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u,
        0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
        0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u
    };

    std::vector<uint8_t> msg(data.begin(), data.end());
    uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) {
        msg.push_back(0x00);
    }
    for (int i = 0; i < 8; ++i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu));
    }

    uint32_t a0 = 0x67452301u;
    uint32_t b0 = 0xefcdab89u;
    uint32_t c0 = 0x98badcfeu;
    uint32_t d0 = 0x10325476u;

    auto rotl = [](uint32_t x, uint32_t c) noexcept -> uint32_t {
        return (x << c) | (x >> (32u - c));
    };

    for (std::size_t off = 0; off < msg.size(); off += 64) {
        uint32_t M[16];
        for (int i = 0; i < 16; ++i) {
            std::size_t j = off + static_cast<std::size_t>(i * 4);
            M[i] = static_cast<uint32_t>(msg[j]) |
                   (static_cast<uint32_t>(msg[j + 1]) << 8) |
                   (static_cast<uint32_t>(msg[j + 2]) << 16) |
                   (static_cast<uint32_t>(msg[j + 3]) << 24);
        }
        uint32_t A = a0, B = b0, C = c0, D = d0;
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t F = 0, g = 0;
            if (i < 16) {
                F = (B & C) | ((~B) & D);
                g = i;
            } else if (i < 32) {
                F = (D & B) | ((~D) & C);
                g = (5u * i + 1u) % 16u;
            } else if (i < 48) {
                F = B ^ C ^ D;
                g = (3u * i + 5u) % 16u;
            } else {
                F = C ^ (B | (~D));
                g = (7u * i) % 16u;
            }
            F = F + A + kK[i] + M[g];
            A = D;
            D = C;
            C = B;
            B = B + rotl(F, kS[i]);
        }
        a0 += A;
        b0 += B;
        c0 += C;
        d0 += D;
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(32);
    for (uint32_t w : {a0, b0, c0, d0}) {
        for (int b = 0; b < 4; ++b) {
            uint8_t byte = static_cast<uint8_t>((w >> (8 * b)) & 0xFFu);
            out.push_back(kHex[(byte >> 4) & 0xF]);
            out.push_back(kHex[byte & 0xF]);
        }
    }
    return out;
}

// Conservative raw-text pre-check for declared_package_uris. Without '&'
// entity references, every parsed attribute value appears verbatim in the
// document, so a document with no case-insensitive occurrence of the
// `level3/version<d>/<pkg>/version<d>` shape cannot declare a package URI
// accepted by match_sbml_l3_package_uri. Any '&' or candidate shape returns
// true and keeps the exact XML walk, as does any NUL byte or UTF-16 BOM
// (XmlDocument transcodes UTF-16 before parsing).
static bool may_declare_l3_package_uri(std::string_view xml) noexcept {
    if (xml.find('&') != std::string_view::npos) return true;
    if (xml.find('\0') != std::string_view::npos) return true;
    if (xml.size() >= 2) {
        const auto b0 = static_cast<unsigned char>(xml[0]);
        const auto b1 = static_cast<unsigned char>(xml[1]);
        if ((b0 == 0xFF && b1 == 0xFE) || (b0 == 0xFE && b1 == 0xFF)) return true;
    }
    constexpr std::string_view kLevel = "level";
    constexpr std::string_view kVersion = "/version";
    // ASCII case-insensitive compare against a lowercase needle.
    auto ci_match_at = [&](std::size_t i, std::string_view word) noexcept {
        if (i + word.size() > xml.size()) return false;
        for (std::size_t k = 0; k < word.size(); ++k) {
            char c = xml[i + k];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != word[k]) return false;
        }
        return true;
    };
    auto is_digit_at = [&](std::size_t i) noexcept {
        return i < xml.size() && xml[i] >= '0' && xml[i] <= '9';
    };
    auto is_alpha = [](char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    };
    // Anchor on the '3' of "level3/version" (memchr-backed find).
    for (std::size_t three = xml.find('3', kLevel.size()); three != std::string_view::npos;
         three = xml.find('3', three + 1)) {
        if (!ci_match_at(three - kLevel.size(), kLevel)) continue;
        if (!ci_match_at(three + 1, kVersion)) continue;
        std::size_t j = three + 1 + kVersion.size();
        if (!is_digit_at(j)) continue;
        while (is_digit_at(j)) ++j;
        if (j >= xml.size() || xml[j] != '/') continue;
        ++j;
        if (j >= xml.size() || !is_alpha(xml[j])) continue;
        while (j < xml.size() && (is_alpha(xml[j]) || is_digit_at(j) || xml[j] == '_')) ++j;
        if (ci_match_at(j, kVersion) && is_digit_at(j + kVersion.size())) return true;
    }
    return false;
}

OrderedMap<std::string, std::string> declared_package_uris(std::string_view sbml_xml) {
    OrderedMap<std::string, std::string> result;
    if (!may_declare_l3_package_uri(sbml_xml)) {
        return result;
    }
    XmlDocument doc;
    std::string err;
    if (!doc.parse(sbml_xml, err) || doc.root() == nullptr) {
        return result;
    }
    std::function<void(const TiXmlElement*)> walk = [&](const TiXmlElement* elem) {
        if (!elem) return;
        for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
            const std::string& name = attr->NameTStr();
            if (name == "xmlns" || name.compare(0, 6, "xmlns:") == 0) {
                const std::string& uri = attr->ValueStr();
                if (auto pkg = match_sbml_l3_package_uri(uri); pkg.has_value()) {
                    result.insert_or_assign(*pkg, uri);
                }
            }
        }
        for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr; ch = ch->NextSiblingElement()) {
            walk(ch);
        }
    };
    walk(doc.root());
    return result;
}

bool has_comp_constructs(std::string_view sbml_xml) {
    auto pkgs = declared_package_uris(sbml_xml);
    auto it = pkgs.find("comp");
    if (it == pkgs.end()) return false;
    const std::string& comp_ns = it->second;

    XmlDocument doc;
    std::string err;
    if (!doc.parse(sbml_xml, err) || doc.root() == nullptr) {
        return false;
    }
    bool found = false;
    std::function<void(const TiXmlElement*, const XmlNsScope&)> walk =
        [&](const TiXmlElement* elem, const XmlNsScope& parent_scope) {
            if (!elem || found) return;
            XmlNsScope scope = parent_scope.push_element(elem);
            if (namespace_uri(elem, scope) == comp_ns) {
                found = true;
                return;
            }
            for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr; ch = ch->NextSiblingElement()) {
                walk(ch, scope);
                if (found) return;
            }
        };
    walk(doc.root(), XmlNsScope{});
    return found;
}

std::vector<SBMLImportWarning> collect_comp_checksum_warnings(
    std::string_view sbml_xml,
    const std::optional<std::string>& source_path) {
    std::vector<SBMLImportWarning> warnings;
#ifdef BNG3_HOSTED_PROFILE
    (void)sbml_xml;
    (void)source_path;
    return warnings;
#else
    if (!source_path.has_value() || source_path->empty()) {
        return warnings;
    }
    std::error_code ec;
    std::filesystem::path src = std::filesystem::weakly_canonical(*source_path, ec);
    if (ec) src = std::filesystem::path(*source_path).lexically_normal();
    std::filesystem::path root_dir = src.parent_path();
    std::set<std::string> visited;

    std::function<void(std::string_view, const std::filesystem::path&)> inspect =
        [&](std::string_view content, const std::filesystem::path& dir) {
            XmlDocument doc;
            std::string err;
            if (!doc.parse(content, err) || doc.root() == nullptr) return;
            const TiXmlElement* root = doc.root();
            XmlNsScope root_scope = XmlNsScope{}.push_element(root);

            for (const TiXmlElement* container = root->FirstChildElement(); container != nullptr;
                 container = container->NextSiblingElement()) {
                if (local_name(container) != "listOfExternalModelDefinitions") continue;
                XmlNsScope cont_scope = root_scope.push_element(container);
                std::string cont_ns = namespace_uri(container, cont_scope);
                for (const TiXmlElement* elem = container->FirstChildElement(); elem != nullptr;
                     elem = elem->NextSiblingElement()) {
                    if (local_name(elem) != "externalModelDefinition") continue;
                    XmlNsScope el_scope = cont_scope.push_element(elem);
                    std::string el_ns = namespace_uri(elem, el_scope);
                    if (el_ns != cont_ns || !is_comp_namespace(el_ns)) continue;

                    std::string source = attribute(elem, "source", el_ns, "", &el_scope);
                    ParsedUri parsed = split_uri(source);
                    if (!(parsed.scheme.empty() || parsed.scheme == "file") ||
                        !(parsed.netloc.empty() || parsed.netloc == "localhost") ||
                        parsed.path.empty()) {
                        continue;
                    }
                    std::filesystem::path resolved;
                    std::string path_err;
                    if (!resolve_confined_external_path(source, dir, root_dir, resolved, path_err)) {
                        continue;
                    }
                    std::string data;
                    if (!read_file_bytes(resolved, data)) continue;

                    auto expected = attribute_opt(elem, "md5", el_ns, &el_scope);
                    if (expected.has_value()) {
                        std::string actual = md5_hex(data);
                        if (ascii_lower(trim_copy(*expected)) != actual) {
                            std::string rel = resolved.lexically_relative(root_dir).string();
                            warnings.push_back(SBMLImportWarning{
                                "compChecksum",
                                "comp external source " + python_repr_str(rel) +
                                    " MD5 mismatch: expected " + python_repr_str(*expected) +
                                    ", calculated " + actual +
                                    "; the referenced document may have changed.",
                                1,
                                "info",
                            });
                        }
                    }
                    std::string key = resolved.string();
                    if (visited.find(key) == visited.end()) {
                        visited.insert(key);
                        inspect(data, resolved.parent_path());
                    }
                }
            }
        };

    inspect(sbml_xml, root_dir);
    return warnings;
#endif
}

CompFlattenResult flatten_comp_package(
    std::string_view sbml_xml,
    const std::optional<std::string>& source_path) {
    CompFlattenResult result;
    result.sbml_xml = std::string(sbml_xml);

    auto pkgs = declared_package_uris(sbml_xml);
    if (!pkgs.contains("comp")) {
        return result;
    }
    if (!has_comp_constructs(sbml_xml)) {
        return result;
    }
    result.had_comp_constructs = true;
    result.checksum_warnings = collect_comp_checksum_warnings(sbml_xml, source_path);

    DomNode root;
    std::string parse_err;
    if (!parse_dom(sbml_xml, root, parse_err)) {
        result.error = "comp XML parse error: " + parse_err;
        return result;
    }

    const DomNode* model = root.first_child_elem("model");
    if (model == nullptr) {
        result.error = "SBML document has no model for comp flattening";
        return result;
    }

    if (!is_supported_external_deletion_document(root, *model)) {
        // Also check whether the external file contains disallowed lists like functionDefinition
        // (matching test_unsupported_external_deletion_shape_refuses_before_libsbml_flatten)
        result.error =
            "external comp submodel deletions outside the supported direct reaction "
            "idRef and InitialAssignment/AssignmentRule/RateRule metaIdRef subsets "
            "cannot be flattened safely";
        return result;
    }

    // Check external models for extra disallowed constructs when external deletions are used
#ifndef BNG3_HOSTED_PROFILE
    {
        std::unordered_map<std::string, const DomNode*> ext_nodes;
        for (const auto& ch : root.children) {
            if (ch.is_element() && is_comp_namespace(ch.ns_uri) &&
                ch.local == "listOfExternalModelDefinitions") {
                for (const auto& emd : ch.children) {
                    if (emd.is_element() && emd.local == "externalModelDefinition") {
                        std::string id = emd.attr_str("id", "comp");
                        if (!id.empty()) ext_nodes[id] = &emd;
                    }
                }
            }
        }
        if (!ext_nodes.empty() && source_path.has_value() && !source_path->empty()) {
            if (const DomNode* sm_list = model->first_child_elem("listOfSubmodels", "comp")) {
                for (const auto& sm : sm_list->children) {
                    if (!sm.is_element() || sm.local != "submodel") continue;
                    auto ext_it = ext_nodes.find(sm.attr_str("modelRef", "comp"));
                    if (ext_it != ext_nodes.end() &&
                        sm.first_child_elem("listOfDeletions", "comp") != nullptr) {
                        std::error_code ec;
                        std::filesystem::path sp = std::filesystem::weakly_canonical(*source_path, ec);
                        if (ec) sp = std::filesystem::path(*source_path).lexically_normal();
                        std::filesystem::path ext_path;
                        std::string perr;
                        if (resolve_confined_external_path(
                                ext_it->second->attr_str("source", "comp"),
                                sp.parent_path(), sp.parent_path(), ext_path, perr)) {
                            std::string ext_bytes;
                            DomNode ext_root;
                            std::string err2;
                            if (read_file_bytes(ext_path, ext_bytes) && parse_dom(ext_bytes, ext_root, err2)) {
                                if (const DomNode* cm = ext_root.first_child_elem("model")) {
                                    static const std::unordered_set<std::string> kAllowed = {
                                        "listOfCompartments", "listOfSpecies", "listOfParameters",
                                        "listOfInitialAssignments", "listOfRules", "listOfReactions",
                                        "notes", "annotation"
                                    };
                                    for (const auto& mch : cm->children) {
                                        if (mch.is_element() && kAllowed.count(mch.local) == 0) {
                                            result.error =
                                                "external comp submodel deletions outside the supported direct reaction "
                                                "idRef and InitialAssignment/AssignmentRule/RateRule metaIdRef subsets "
                                                "cannot be flattened safely";
                                            return result;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    // Check if any externalModelDefinition exists when source_path is missing or hosted
    for (const auto& ch : root.children) {
        if (ch.is_element() && is_comp_namespace(ch.ns_uri) &&
            ch.local == "listOfExternalModelDefinitions") {
            for (const auto& emd : ch.children) {
                if (emd.is_element() && emd.local == "externalModelDefinition") {
#ifdef BNG3_HOSTED_PROFILE
                    result.error =
                        "comp externalModelDefinitions need a source-relative resolver; "
                        "hierarchy was not flattened";
                    return result;
#else
                    if (!source_path.has_value() || source_path->empty()) {
                        result.error =
                            "comp externalModelDefinitions need a source-relative resolver; "
                            "hierarchy was not flattened";
                        return result;
                    }
#endif
                }
            }
        }
    }

    CompContext ctx;
#ifndef BNG3_HOSTED_PROFILE
    std::filesystem::path current_dir;
    if (source_path.has_value() && !source_path->empty()) {
        std::error_code ec;
        std::filesystem::path sp = std::filesystem::weakly_canonical(*source_path, ec);
        if (ec) sp = std::filesystem::path(*source_path).lexically_normal();
        ctx.root_dir = sp.parent_path();
        current_dir = ctx.root_dir;
    }
    std::set<std::string> active_external_stack;
#endif

    try {
        FlattenedModelInfo flat = flatten_model_recursive(
            root, *model, ctx,
#ifndef BNG3_HOSTED_PROFILE
            current_dir, active_external_stack,
#endif
            0);

        DomNode out_root = root;
        // Replace <model> child with flat.model, remove comp listOfModelDefinitions/ExternalModelDefinitions
        bool replaced_model = false;
        for (auto it = out_root.children.begin(); it != out_root.children.end();) {
            if (!it->is_element()) {
                ++it;
                continue;
            }
            if (is_comp_namespace(it->ns_uri)) {
                it = out_root.children.erase(it);
                continue;
            }
            if (it->local == "model" && !replaced_model) {
                *it = std::move(flat.model);
                replaced_model = true;
            }
            ++it;
        }
        strip_comp_from_node(out_root);
        result.sbml_xml = serialize_sbml_document(out_root);
        return result;
    } catch (const std::exception& exc) {
        result.error = exc.what();
        return result;
    }
}

} // namespace bng::atomizer
