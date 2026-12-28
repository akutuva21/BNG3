#include "atomizer/metadata.hpp"
#include "atomizer/xml_dom.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include "atomizer/to_chars_compat.hpp"
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <unordered_map>
#include <variant>

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// Compact RFC-8259 JSON DOM for metadata parsing & sorted-key serialization
// ---------------------------------------------------------------------------

struct JsonVal;
using JsonArray = std::vector<JsonVal>;
using JsonObject = std::vector<std::pair<std::string, JsonVal>>; // insertion-ordered

struct JsonVal {
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
    Variant v = nullptr;

    JsonVal(std::nullptr_t) : v(nullptr) {}
    JsonVal(bool b) : v(b) {}
    JsonVal(int i) : v(static_cast<int64_t>(i)) {}
    JsonVal(int64_t i) : v(i) {}
    JsonVal(std::size_t i) : v(static_cast<int64_t>(i)) {}
    JsonVal(double d) : v(d) {}
    JsonVal(const char* s) : v(std::string(s ? s : "")) {}
    JsonVal(std::string s) : v(std::move(s)) {}
    JsonVal(JsonArray arr) : v(std::move(arr)) {}
    JsonVal(JsonObject obj) : v(std::move(obj)) {}

    bool is_string() const noexcept { return std::holds_alternative<std::string>(v); }
    bool is_array() const noexcept { return std::holds_alternative<JsonArray>(v); }
    bool is_object() const noexcept { return std::holds_alternative<JsonObject>(v); }

    const std::string* as_string() const noexcept { return std::get_if<std::string>(&v); }
    const JsonArray* as_array() const noexcept { return std::get_if<JsonArray>(&v); }
    const JsonObject* as_object() const noexcept { return std::get_if<JsonObject>(&v); }

    const JsonVal* get(std::string_view key) const noexcept {
        const auto* obj = as_object();
        if (!obj) return nullptr;
        for (const auto& [k, val] : *obj) {
            if (k == key) return &val;
        }
        return nullptr;
    }

    std::string get_string(std::string_view key, std::string_view def = {}) const {
        const auto* val = get(key);
        if (val && val->is_string()) return *val->as_string();
        return std::string(def);
    }
};

void json_set(JsonObject& obj, std::string key, JsonVal val) {
    for (auto& [k, v] : obj) {
        if (k == key) {
            v = std::move(val);
            return;
        }
    }
    obj.emplace_back(std::move(key), std::move(val));
}

void dump_json_into(const JsonVal& val, std::string& out, bool sort_keys) {
    struct Visitor {
        std::string& out;
        bool sort_keys;

        void operator()(std::nullptr_t) const { out += "null"; }
        void operator()(bool b) const { out += (b ? "true" : "false"); }
        void operator()(int64_t i) const { out += std::to_string(i); }
        void operator()(double d) const {
            if (!std::isfinite(d)) {
                out += "null";
                return;
            }
            if (d == 0.0) {
                out += "0.0";
                return;
            }
            char buf[64];
            auto r = bng::atomizer::double_to_chars_general(buf, buf + sizeof(buf), d);
            out.append(buf, static_cast<std::size_t>(r.ptr - buf));
        }
        void operator()(const std::string& s) const { out += json_escape(s); }
        void operator()(const JsonArray& arr) const {
            out.push_back('[');
            for (std::size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_json_into(arr[i], out, sort_keys);
            }
            out.push_back(']');
        }
        void operator()(const JsonObject& obj) const {
            out.push_back('{');
            if (sort_keys) {
                std::vector<const std::pair<std::string, JsonVal>*> ptrs;
                ptrs.reserve(obj.size());
                for (const auto& kv : obj) ptrs.push_back(&kv);
                std::sort(ptrs.begin(), ptrs.end(),
                          [](const auto* a, const auto* b) { return a->first < b->first; });
                for (std::size_t i = 0; i < ptrs.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += json_escape(ptrs[i]->first);
                    out.push_back(':');
                    dump_json_into(ptrs[i]->second, out, true);
                }
            } else {
                for (std::size_t i = 0; i < obj.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += json_escape(obj[i].first);
                    out.push_back(':');
                    dump_json_into(obj[i].second, out, false);
                }
            }
            out.push_back('}');
        }
    };
    std::visit(Visitor{out, sort_keys}, val.v);
}

std::string dump_json(const JsonVal& val, bool sort_keys = false) {
    std::string out;
    out.reserve(512);
    dump_json_into(val, out, sort_keys);
    return out;
}

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    std::optional<JsonVal> parse() {
        skip_ws();
        auto v = parse_value();
        if (!v.has_value()) return std::nullopt;
        skip_ws();
        if (pos_ != s_.size()) return std::nullopt;
        return v;
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' ||
                s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    std::optional<JsonVal> parse_value() {
        skip_ws();
        if (pos_ >= s_.size()) return std::nullopt;
        char c = s_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            auto str = parse_string();
            if (!str.has_value()) return std::nullopt;
            return JsonVal(std::move(*str));
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonVal(true);
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonVal(false);
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonVal(nullptr);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::nullopt;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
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

    static int hex_digit(char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    std::optional<uint32_t> parse_hex4() {
        if (pos_ + 4 > s_.size()) return std::nullopt;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hex_digit(s_[pos_++]);
            if (d < 0) return std::nullopt;
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        return v;
    }

    std::optional<std::string> parse_string() {
        if (pos_ >= s_.size() || s_[pos_] != '"') return std::nullopt;
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) return std::nullopt;
            if (c == '\\') {
                if (pos_ >= s_.size()) return std::nullopt;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        auto u1 = parse_hex4();
                        if (!u1.has_value()) return std::nullopt;
                        uint32_t cp = *u1;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                auto u2 = parse_hex4();
                                if (!u2.has_value() || *u2 < 0xDC00 || *u2 > 0xDFFF) {
                                    return std::nullopt;
                                }
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (*u2 - 0xDC00));
                            } else {
                                return std::nullopt;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            return std::nullopt;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return std::nullopt;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return std::nullopt;
    }

    std::optional<JsonVal> parse_number() {
        std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return std::nullopt;
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            return std::nullopt;
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return std::nullopt;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return std::nullopt;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string_view num_sv = s_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t iv = 0;
            auto res = std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), iv);
            if (res.ec == std::errc{} && res.ptr == num_sv.data() + num_sv.size()) {
                return JsonVal(iv);
            }
        }
        std::string num_str(num_sv);
        char* end = nullptr;
        errno = 0;
        double dv = std::strtod(num_str.c_str(), &end);
        if (errno == ERANGE || end != num_str.c_str() + num_str.size()) {
            return std::nullopt;
        }
        return JsonVal(dv);
    }

    std::optional<JsonVal> parse_array() {
        ++pos_; // '['
        JsonArray arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return JsonVal(std::move(arr));
        }
        while (true) {
            auto item = parse_value();
            if (!item.has_value()) return std::nullopt;
            arr.push_back(std::move(*item));
            skip_ws();
            if (pos_ >= s_.size()) return std::nullopt;
            if (s_[pos_] == ']') {
                ++pos_;
                return JsonVal(std::move(arr));
            }
            if (s_[pos_] != ',') return std::nullopt;
            ++pos_;
        }
    }

    std::optional<JsonVal> parse_object() {
        ++pos_; // '{'
        JsonObject obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return JsonVal(std::move(obj));
        }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key.has_value()) return std::nullopt;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return std::nullopt;
            ++pos_;
            auto val = parse_value();
            if (!val.has_value()) return std::nullopt;
            json_set(obj, std::move(*key), std::move(*val));
            skip_ws();
            if (pos_ >= s_.size()) return std::nullopt;
            if (s_[pos_] == '}') {
                ++pos_;
                return JsonVal(std::move(obj));
            }
            if (s_[pos_] != ',') return std::nullopt;
            ++pos_;
        }
    }
};

std::optional<JsonVal> parse_json(std::string_view text) {
    if (text.empty()) return std::nullopt;
    return JsonParser(text).parse();
}

// ---------------------------------------------------------------------------
// XML helpers for metadata extraction & namespace-safe subtree serialization
// ---------------------------------------------------------------------------

bool is_metadata_package(std::string_view pkg) noexcept {
    return pkg == "layout" || pkg == "render" || pkg == "groups";
}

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

std::optional<double> parse_float_opt(std::string_view s) {
    std::string trimmed = trim_copy(s);
    if (trimmed.empty()) return std::nullopt;
    char* end = nullptr;
    errno = 0;
    double val = std::strtod(trimmed.c_str(), &end);
    if (errno == ERANGE || end != trimmed.c_str() + trimmed.size()) {
        return std::nullopt;
    }
    return std::isfinite(val) ? std::optional<double>(val) : std::nullopt;
}

void collect_used_prefixes(const TiXmlElement* elem,
                           bool is_root,
                           std::set<std::string>& used_prefixes,
                           std::set<std::string>& root_declared_prefixes) {
    if (!elem) return;
    std::string_view pfx = tag_prefix(raw_name(elem));
    if (!pfx.empty()) used_prefixes.emplace(pfx);

    for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
        const std::string& aname = attr->NameTStr();
        if (aname.size() > 6 && aname.compare(0, 6, "xmlns:") == 0) {
            if (is_root) root_declared_prefixes.emplace(aname.substr(6));
            continue;
        }
        std::string_view apfx = tag_prefix(aname);
        if (!apfx.empty() && apfx != "xml") {
            used_prefixes.emplace(apfx);
        }
    }
    for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
         child = child->NextSiblingElement()) {
        collect_used_prefixes(child, false, used_prefixes, root_declared_prefixes);
    }
}

std::string escape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string serialize_package_element(const TiXmlElement* elem,
                                      const XmlNsScope& parent_scope,
                                      const OrderedMap<std::string, std::string>& declared_packages) {
    std::string xml = trim_copy(serialize_element(elem));
    if (xml.empty()) return xml;

    std::set<std::string> used_prefixes;
    std::set<std::string> root_declared;
    collect_used_prefixes(elem, true, used_prefixes, root_declared);

    std::string additions;
    const auto& defaults = default_package_namespaces();
    for (const auto& pfx : used_prefixes) {
        if (root_declared.count(pfx) > 0) continue;
        std::string uri = parent_scope.resolve_prefix(pfx);
        if (uri.empty()) {
            auto dp = declared_packages.find(pfx);
            if (dp != declared_packages.end()) uri = dp->second;
        }
        if (uri.empty()) {
            auto df = defaults.find(pfx);
            if (df != defaults.end()) uri = df->second;
        }
        if (uri.empty() && pfx == "xsi") {
            uri = "http://www.w3.org/2001/XMLSchema-instance";
        }
        if (!uri.empty()) {
            additions += " xmlns:" + pfx + "=\"" + escape_xml_attr(uri) + "\"";
        }
    }
    if (!additions.empty()) {
        // Insert before first '>' or '/>' of the root opening tag
        std::size_t gt = xml.find('>');
        if (gt != std::string::npos) {
            std::size_t insert_pos = (gt > 0 && xml[gt - 1] == '/') ? (gt - 1) : gt;
            xml.insert(insert_pos, additions);
        }
    }
    return xml;
}

void discover_packages_recursive(const TiXmlElement* elem,
                                 const XmlNsScope& parent_scope,
                                 OrderedMap<std::string, std::string>& declared,
                                 OrderedMap<std::string, int>& counts) {
    if (!elem) return;
    XmlNsScope scope = parent_scope.push_element(elem);
    std::string uri = namespace_uri(elem, scope);
    std::string pkg = package_name(uri);
    if (is_metadata_package(pkg)) {
        if (!declared.contains(pkg)) {
            declared.insert_or_assign(pkg, uri);
        }
        counts[pkg] += 1;
    }
    for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
         child = child->NextSiblingElement()) {
        discover_packages_recursive(child, scope, declared, counts);
    }
}

JsonObject extract_render_information(const TiXmlElement* render_info,
                                      const XmlNsScope& scope,
                                      const std::optional<std::string>& layout_id = std::nullopt) {
    JsonObject record;
    if (layout_id.has_value()) {
        record.emplace_back("layoutId", JsonVal(*layout_id));
    }
    for (const char* attr_name : {"id", "name", "programName", "programVersion",
                                  "referenceRenderInformation", "backgroundColor"}) {
        std::string val = attribute(render_info, attr_name);
        if (!val.empty()) {
            record.emplace_back(attr_name, JsonVal(std::move(val)));
        }
    }

    JsonArray colors;
    for (const auto* color_list : children(render_info, "listOfColorDefinitions", "render", &scope)) {
        XmlNsScope list_scope = scope.push_element(color_list);
        for (const auto* color : children(color_list, "colorDefinition", "render", &list_scope)) {
            JsonObject entry;
            std::string cid = attribute(color, "id");
            std::string cval = attribute(color, "value");
            if (!cid.empty()) entry.emplace_back("id", JsonVal(std::move(cid)));
            if (!cval.empty()) entry.emplace_back("value", JsonVal(std::move(cval)));
            if (!entry.empty()) colors.emplace_back(std::move(entry));
        }
    }
    record.emplace_back("colorDefinitions", JsonVal(std::move(colors)));

    JsonArray gradients;
    for (const auto* grad_list : children(render_info, "listOfGradientDefinitions", "render", &scope)) {
        XmlNsScope list_scope = scope.push_element(grad_list);
        for (const TiXmlElement* grad = grad_list->FirstChildElement(); grad != nullptr;
             grad = grad->NextSiblingElement()) {
            XmlNsScope grad_scope = list_scope.push_element(grad);
            if (element_package(grad, grad_scope) == "render") {
                std::string gid = attribute(grad, "id");
                if (!gid.empty()) gradients.emplace_back(std::move(gid));
            }
        }
    }
    record.emplace_back("gradientDefinitions", JsonVal(std::move(gradients)));

    JsonArray line_endings;
    for (const auto* le_list : children(render_info, "listOfLineEndings", "render", &scope)) {
        XmlNsScope list_scope = scope.push_element(le_list);
        for (const auto* le : children(le_list, "lineEnding", "render", &list_scope)) {
            std::string leid = attribute(le, "id");
            if (!leid.empty()) line_endings.emplace_back(std::move(leid));
        }
    }
    record.emplace_back("lineEndings", JsonVal(std::move(line_endings)));

    int64_t style_count = 0;
    for (const auto* style_list : children(render_info, "listOfStyles", "render", &scope)) {
        XmlNsScope list_scope = scope.push_element(style_list);
        style_count += static_cast<int64_t>(
            children(style_list, "style", "render", &list_scope).size());
    }
    record.emplace_back("styleCount", JsonVal(style_count));
    return record;
}

std::size_t count_raw_resources(std::string_view xml) {
    // Match /(?:[A-Za-z_][A-Za-z0-9_.-]*:)?resource\s*=/
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = xml.find("resource", pos)) != std::string_view::npos) {
        std::size_t after = pos + 8;
        // Check character before `resource` (must be whitespace, '<', or ':')
        bool prefix_ok = false;
        if (pos == 0) {
            prefix_ok = true;
        } else {
            char prev = xml[pos - 1];
            if (std::isspace(static_cast<unsigned char>(prev))) {
                prefix_ok = true;
            } else if (prev == ':') {
                // Verify prefix before ':' is a valid XML NCName [A-Za-z_][A-Za-z0-9_.-]*
                std::size_t p = pos - 1;
                while (p > 0) {
                    char c = xml[p - 1];
                    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-') {
                        --p;
                    } else {
                        break;
                    }
                }
                if (p < pos - 1) {
                    char first = xml[p];
                    if ((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z') ||
                        first == '_') {
                        prefix_ok = (p == 0 || std::isspace(static_cast<unsigned char>(xml[p - 1])));
                    }
                }
            }
        }
        if (prefix_ok) {
            std::size_t eq = after;
            while (eq < xml.size() && std::isspace(static_cast<unsigned char>(xml[eq]))) {
                ++eq;
            }
            if (eq < xml.size() && xml[eq] == '=') {
                ++count;
                pos = eq + 1;
                continue;
            }
        }
        pos = after;
    }
    return count;
}

struct EntityMetaView {
    std::string id;
    const std::optional<std::string>* metaid = nullptr;
    const std::optional<std::string>* sbo_term = nullptr;
    const std::string* notes_xml = nullptr;
    const std::string* annotation_xml = nullptr;

    bool has_any() const noexcept {
        return (metaid && metaid->has_value() && !(*metaid)->empty()) ||
               (sbo_term && sbo_term->has_value() && !(*sbo_term)->empty()) ||
               (notes_xml && !notes_xml->empty()) ||
               (annotation_xml && !annotation_xml->empty());
    }
};

template <typename Fn>
void for_each_collection(const SBMLModel& model, Fn&& fn) {
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.compartments.size());
        for (const auto& [_, c] : model.compartments) {
            items.push_back({c.id, &c.metaid, &c.sbo_term, &c.notes_xml, &c.annotation_xml});
        }
        fn("compartments", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.species.size());
        for (const auto& [_, s] : model.species) {
            items.push_back({s.id, &s.metaid, &s.sbo_term, &s.notes_xml, &s.annotation_xml});
        }
        fn("species", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.parameters.size());
        for (const auto& [_, p] : model.parameters) {
            items.push_back({p.id, &p.metaid, &p.sbo_term, &p.notes_xml, &p.annotation_xml});
        }
        fn("parameters", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.reactions.size());
        for (const auto& [_, r] : model.reactions) {
            items.push_back({r.id, &r.metaid, &r.sbo_term, &r.notes_xml, &r.annotation_xml});
        }
        fn("reactions", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.rules.size());
        for (const auto& r : model.rules) {
            items.push_back({r.variable.value_or(""), &r.metaid, &r.sbo_term, &r.notes_xml, &r.annotation_xml});
        }
        fn("rules", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.function_definitions.size());
        for (const auto& [_, f] : model.function_definitions) {
            items.push_back({f.id, &f.metaid, &f.sbo_term, &f.notes_xml, &f.annotation_xml});
        }
        fn("functionDefinitions", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.events.size());
        for (const auto& e : model.events) {
            items.push_back({e.id, &e.metaid, &e.sbo_term, &e.notes_xml, &e.annotation_xml});
        }
        fn("events", items);
    }
    {
        std::vector<EntityMetaView> items;
        items.reserve(model.initial_assignments.size());
        for (const auto& ia : model.initial_assignments) {
            // Note: metadata.py uses `getattr(item, "id", None) or getattr(item, "variable", None)`,
            // which is empty for SBMLInitialAssignment (uses `symbol`).
            items.push_back({"", &ia.metaid, &ia.sbo_term, &ia.notes_xml, &ia.annotation_xml});
        }
        fn("initialAssignments", items);
    }
}

JsonObject make_metadata_fields_json(const std::optional<std::string>& metaid,
                                     const std::optional<std::string>& sbo_term,
                                     const std::string& notes_xml,
                                     const std::string& annotation_xml) {
    JsonObject obj;
    obj.emplace_back("metaid", metaid.has_value() ? JsonVal(*metaid) : JsonVal(nullptr));
    obj.emplace_back("sboTerm", sbo_term.has_value() ? JsonVal(*sbo_term) : JsonVal(nullptr));
    obj.emplace_back("notesXml", JsonVal(notes_xml));
    obj.emplace_back("annotationXml", JsonVal(annotation_xml));
    return obj;
}

struct SummaryData {
    bool source_present = false;
    JsonObject model_obj;
    JsonObject packages_obj;
    std::vector<std::string> preserved_packages;
    std::optional<JsonVal> parsed_package_metadata;
    int64_t cv_terms = 0;
    int64_t annotation_resources = 0;
    int64_t metadata_entities = 0;
    int64_t notes = 0;
    int64_t annotations = 0;
    int64_t sbo_terms = 0;
    int64_t metaids = 0;
    JsonObject collections_obj;
    bool executable_sbml_payload_preserved = false;
};

SummaryData compute_summary(const SBMLModel& model) {
    SummaryData sd;
    int64_t non_species_annotated = 0;
    std::size_t raw_resource_count = 0;

    for_each_collection(model, [&](std::string_view coll_name, const std::vector<EntityMetaView>& items) {
        int64_t total = static_cast<int64_t>(items.size());
        int64_t c_notes = 0;
        int64_t c_anns = 0;
        int64_t c_sbos = 0;
        int64_t c_metas = 0;
        for (const auto& item : items) {
            bool has_meta = item.metaid && item.metaid->has_value() && !(*item.metaid)->empty();
            bool has_note = item.notes_xml && !item.notes_xml->empty();
            bool has_ann = item.annotation_xml && !item.annotation_xml->empty();
            bool has_sbo = item.sbo_term && item.sbo_term->has_value() && !(*item.sbo_term)->empty();
            c_metas += has_meta ? 1 : 0;
            c_notes += has_note ? 1 : 0;
            c_anns += has_ann ? 1 : 0;
            c_sbos += has_sbo ? 1 : 0;
            if (has_ann) {
                raw_resource_count += count_raw_resources(*item.annotation_xml);
                if (coll_name != "species") {
                    ++non_species_annotated;
                }
            }
        }
        JsonObject col_stats;
        col_stats.emplace_back("total", JsonVal(total));
        col_stats.emplace_back("notes", JsonVal(c_notes));
        col_stats.emplace_back("annotations", JsonVal(c_anns));
        col_stats.emplace_back("sboTerms", JsonVal(c_sbos));
        col_stats.emplace_back("metaids", JsonVal(c_metas));
        sd.collections_obj.emplace_back(std::string(coll_name), JsonVal(std::move(col_stats)));

        sd.metadata_entities += c_notes + c_anns + c_sbos + c_metas;
        sd.notes += c_notes;
        sd.annotations += c_anns;
        sd.sbo_terms += c_sbos;
        sd.metaids += c_metas;
    });

    int64_t species_cvterm_count = 0;
    int64_t species_resource_count = 0;
    for (const auto& [_, sp] : model.species) {
        species_cvterm_count += static_cast<int64_t>(sp.annotations.size());
        for (const auto& ann : sp.annotations) {
            species_resource_count += static_cast<int64_t>(ann.resources.size());
        }
    }
    if (!model.annotation_xml.empty()) {
        raw_resource_count += count_raw_resources(model.annotation_xml);
    }

    sd.annotation_resources = std::max(species_resource_count, static_cast<int64_t>(raw_resource_count));
    sd.cv_terms = species_cvterm_count + non_species_annotated + (!model.annotation_xml.empty() ? 1 : 0);

    bool m_meta = model.metaid.has_value() && !model.metaid->empty();
    bool m_sbo = model.sbo_term.has_value() && !model.sbo_term->empty();
    bool m_notes = !model.notes_xml.empty();
    bool m_ann = !model.annotation_xml.empty();

    sd.metadata_entities += (m_meta ? 1 : 0) + (m_sbo ? 1 : 0) + (m_notes ? 1 : 0) + (m_ann ? 1 : 0);
    sd.notes += m_notes ? 1 : 0;
    sd.annotations += m_ann ? 1 : 0;
    sd.sbo_terms += m_sbo ? 1 : 0;
    sd.metaids += m_meta ? 1 : 0;

    sd.model_obj.emplace_back("metaid", model.metaid.has_value() ? JsonVal(*model.metaid) : JsonVal(nullptr));
    sd.model_obj.emplace_back("sboTerm", model.sbo_term.has_value() ? JsonVal(*model.sbo_term) : JsonVal(nullptr));
    sd.model_obj.emplace_back("notesPresent", JsonVal(m_notes));
    sd.model_obj.emplace_back("annotationPresent", JsonVal(m_ann));

    std::set<std::string> pkg_names;
    for (const auto& [k, _] : model.declared_packages) pkg_names.insert(k);
    for (const auto& [k, _] : model.package_counts) pkg_names.insert(k);
    for (const auto& [k, _] : model.package_required) pkg_names.insert(k);
    for (const auto& pkg : pkg_names) {
        JsonObject pkg_entry;
        auto ns_it = model.declared_packages.find(pkg);
        pkg_entry.emplace_back("namespace", JsonVal(ns_it != model.declared_packages.end() ? ns_it->second : ""));
        auto req_it = model.package_required.find(pkg);
        pkg_entry.emplace_back("required", JsonVal(req_it != model.package_required.end() ? req_it->second : false));
        auto cnt_it = model.package_counts.find(pkg);
        pkg_entry.emplace_back("elementCount", JsonVal(cnt_it != model.package_counts.end() ? cnt_it->second : 0));
        sd.packages_obj.emplace_back(pkg, JsonVal(std::move(pkg_entry)));
    }

    if (!model.package_metadata_json.empty()) {
        sd.parsed_package_metadata = parse_json(model.package_metadata_json);
        if (sd.parsed_package_metadata.has_value() && sd.parsed_package_metadata->is_object()) {
            for (const char* pkg : METADATA_PACKAGE_NAMES) {
                if (sd.parsed_package_metadata->get(pkg) != nullptr) {
                    sd.preserved_packages.emplace_back(pkg);
                }
            }
            std::sort(sd.preserved_packages.begin(), sd.preserved_packages.end());
        }
    }

    sd.source_present = m_notes || m_ann || m_sbo ||
                        sd.metadata_entities > 0 || sd.cv_terms > 0 ||
                        !sd.packages_obj.empty() || !sd.preserved_packages.empty();
    sd.executable_sbml_payload_preserved = !model.source_metadata_payload.empty();
    return sd;
}

bool contains_attr_prefix(std::string_view tag_open, std::string_view attr_name) {
    std::size_t pos = 0;
    while ((pos = tag_open.find(attr_name, pos)) != std::string_view::npos) {
        bool prev_boundary = (pos == 0 || (!std::isalnum(static_cast<unsigned char>(tag_open[pos - 1])) &&
                              tag_open[pos - 1] != '_' && tag_open[pos - 1] != ':'));
        std::size_t after = pos + attr_name.size();
        while (after < tag_open.size() && std::isspace(static_cast<unsigned char>(tag_open[after]))) {
            ++after;
        }
        if (prev_boundary && after < tag_open.size() && tag_open[after] == '=') {
            return true;
        }
        pos += attr_name.size();
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const OrderedMap<std::string, std::string>& default_package_namespaces() {
    static const OrderedMap<std::string, std::string> kNamespaces = {
        {"layout", "http://www.sbml.org/sbml/level3/version1/layout/version1"},
        {"render", "http://www.sbml.org/sbml/level3/version1/render/version1"},
        {"groups", "http://www.sbml.org/sbml/level3/version1/groups/version1"},
    };
    return kNamespaces;
}

std::string base64_encode(std::string_view input) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((input.size() + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 2 < input.size()) {
        uint32_t triple = (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
                          (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8) |
                          static_cast<uint32_t>(static_cast<unsigned char>(input[i + 2]));
        out.push_back(kAlphabet[(triple >> 18) & 0x3F]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3F]);
        out.push_back(kAlphabet[(triple >> 6) & 0x3F]);
        out.push_back(kAlphabet[triple & 0x3F]);
        i += 3;
    }
    if (i < input.size()) {
        uint32_t triple = static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16;
        bool has_second = (i + 1 < input.size());
        if (has_second) {
            triple |= static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8;
        }
        out.push_back(kAlphabet[(triple >> 18) & 0x3F]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3F]);
        out.push_back(has_second ? kAlphabet[(triple >> 6) & 0x3F] : '=');
        out.push_back('=');
    }
    return out;
}

std::optional<std::string> base64_decode(std::string_view input, bool strict) {
    auto decode_char = [](unsigned char c) noexcept -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };

    std::string cleaned;
    cleaned.reserve(input.size());
    for (unsigned char c : input) {
        if (!strict && std::isspace(c)) continue;
        cleaned.push_back(static_cast<char>(c));
    }
    if (cleaned.empty()) return std::string{};
    if (cleaned.size() % 4 != 0) return std::nullopt;

    std::string out;
    out.reserve((cleaned.size() / 4) * 3);
    for (std::size_t i = 0; i < cleaned.size(); i += 4) {
        bool pad2 = (cleaned[i + 2] == '=');
        bool pad3 = (cleaned[i + 3] == '=');
        if (pad2 && !pad3) return std::nullopt;
        if ((pad2 || pad3) && (i + 4 != cleaned.size())) return std::nullopt;

        int v0 = decode_char(static_cast<unsigned char>(cleaned[i]));
        int v1 = decode_char(static_cast<unsigned char>(cleaned[i + 1]));
        int v2 = pad2 ? 0 : decode_char(static_cast<unsigned char>(cleaned[i + 2]));
        int v3 = pad3 ? 0 : decode_char(static_cast<unsigned char>(cleaned[i + 3]));
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return std::nullopt;

        uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                          (static_cast<uint32_t>(v1) << 12) |
                          (static_cast<uint32_t>(v2) << 6) |
                          static_cast<uint32_t>(v3);
        out.push_back(static_cast<char>((triple >> 16) & 0xFF));
        if (!pad2) out.push_back(static_cast<char>((triple >> 8) & 0xFF));
        if (!pad3) out.push_back(static_cast<char>(triple & 0xFF));
    }
    return out;
}

std::string extract_source_metadata_payload(const TiXmlElement* model_elem) {
    if (!model_elem) return {};
    const TiXmlElement* annotation = first_child(model_elem, "annotation");
    if (!annotation) return {};

    XmlNsScope root_scope = resolve_ns_scope(annotation);
    std::string result;
    auto visit = [&](auto& self, const TiXmlElement* elem, const XmlNsScope& scope) -> bool {
        XmlNsScope cur_scope = scope.push_element(elem);
        if (local_name(elem) == "sourceMetadata") {
            std::string ns = namespace_uri(elem, cur_scope);
            if (ns.empty() || ns == "https://bionetgen.org/sbml") {
                std::string value = trim_copy(text_content(elem));
                std::string enc = ascii_lower(attribute(elem, "encoding", {}, "", &cur_scope));
                if (enc == "base64") {
                    auto decoded = base64_decode(value, true);
                    result = decoded.value_or("");
                } else {
                    result = std::move(value);
                }
                return true;
            }
        }
        for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
             child = child->NextSiblingElement()) {
            if (self(self, child, cur_scope)) return true;
        }
        return false;
    };
    visit(visit, annotation, root_scope);
    return result;
}

std::string extract_package_metadata_json(
    const TiXmlElement* root,
    const OrderedMap<std::string, std::string>& declared_packages,
    const OrderedMap<std::string, bool>& package_required,
    const OrderedMap<std::string, int>& package_counts) {
    if (!root) return {};
    const TiXmlElement* model = first_child(root, "model");
    if (!model) return {};

    OrderedMap<std::string, std::string> declared = declared_packages;
    OrderedMap<std::string, int> counts = package_counts;
    OrderedMap<std::string, int> discovered_counts;
    discover_packages_recursive(root, XmlNsScope{}, declared, discovered_counts);
    for (const auto& [pkg, count] : discovered_counts) {
        if (!counts.contains(pkg)) {
            counts.insert_or_assign(pkg, count);
        }
    }

    XmlNsScope root_scope = XmlNsScope{}.push_element(root);
    XmlNsScope model_scope = root_scope.push_element(model);

    JsonObject result;
    const auto& defaults = default_package_namespaces();

    // 1. layout:listOfLayouts (and nested render global/local information)
    auto layout_lists = children(model, "listOfLayouts", "layout", &model_scope);
    JsonArray global_render_records;
    JsonArray local_render_records;
    JsonArray global_render_xml;
    JsonArray standalone_global_render_xml;
    JsonArray local_render_xml;

    if (!layout_lists.empty()) {
        JsonArray layouts;
        JsonArray layout_raw_xml;
        for (const TiXmlElement* lol : layout_lists) {
            XmlNsScope lol_scope = model_scope.push_element(lol);
            layout_raw_xml.emplace_back(serialize_package_element(lol, model_scope, declared));

            for (const TiXmlElement* global_list :
                 children(lol, "listOfGlobalRenderInformation", "render", &lol_scope)) {
                XmlNsScope gl_scope = lol_scope.push_element(global_list);
                global_render_xml.emplace_back(
                    serialize_package_element(global_list, lol_scope, declared));
                for (const TiXmlElement* ri :
                     children(global_list, "renderInformation", "render", &gl_scope)) {
                    XmlNsScope ri_scope = gl_scope.push_element(ri);
                    global_render_records.emplace_back(extract_render_information(ri, ri_scope));
                }
            }

            for (const TiXmlElement* layout_elem :
                 children(lol, "layout", "layout", &lol_scope)) {
                XmlNsScope le_scope = lol_scope.push_element(layout_elem);
                std::string layout_id = attribute(layout_elem, "id");
                JsonObject entry;
                entry.emplace_back("id", JsonVal(layout_id));
                entry.emplace_back("name", JsonVal(attribute(layout_elem, "name")));
                if (std::string metaid = attribute(layout_elem, "metaid"); !metaid.empty()) {
                    entry.emplace_back("metaid", JsonVal(std::move(metaid)));
                }
                if (std::string sbo = attribute(layout_elem, "sboTerm"); !sbo.empty()) {
                    entry.emplace_back("sboTerm", JsonVal(std::move(sbo)));
                }

                auto dims_children = children(layout_elem, "dimensions", "layout", &le_scope);
                if (!dims_children.empty()) {
                    JsonObject dims;
                    for (const char* axis : {"width", "height", "depth"}) {
                        auto v = parse_float_opt(attribute(dims_children[0], axis));
                        if (v.has_value()) dims.emplace_back(axis, JsonVal(*v));
                    }
                    if (!dims.empty()) entry.emplace_back("dimensions", JsonVal(std::move(dims)));
                }

                JsonArray comp_glyphs;
                for (const TiXmlElement* cg_list :
                     children(layout_elem, "listOfCompartmentGlyphs", "layout", &le_scope)) {
                    XmlNsScope cgl_scope = le_scope.push_element(cg_list);
                    for (const TiXmlElement* cg :
                         children(cg_list, "compartmentGlyph", "layout", &cgl_scope)) {
                        JsonObject cg_entry;
                        cg_entry.emplace_back("id", JsonVal(attribute(cg, "id")));
                        cg_entry.emplace_back("compartment", JsonVal(attribute(cg, "compartment")));
                        if (std::string metaid = attribute(cg, "metaid"); !metaid.empty()) {
                            cg_entry.emplace_back("metaid", JsonVal(std::move(metaid)));
                        }
                        comp_glyphs.emplace_back(std::move(cg_entry));
                    }
                }
                entry.emplace_back("compartmentGlyphs", JsonVal(std::move(comp_glyphs)));

                JsonArray species_glyphs;
                for (const TiXmlElement* sg_list :
                     children(layout_elem, "listOfSpeciesGlyphs", "layout", &le_scope)) {
                    XmlNsScope sgl_scope = le_scope.push_element(sg_list);
                    for (const TiXmlElement* sg :
                         children(sg_list, "speciesGlyph", "layout", &sgl_scope)) {
                        JsonObject sg_entry;
                        sg_entry.emplace_back("id", JsonVal(attribute(sg, "id")));
                        sg_entry.emplace_back("species", JsonVal(attribute(sg, "species")));
                        if (std::string metaid = attribute(sg, "metaid"); !metaid.empty()) {
                            sg_entry.emplace_back("metaid", JsonVal(std::move(metaid)));
                        }
                        species_glyphs.emplace_back(std::move(sg_entry));
                    }
                }
                entry.emplace_back("speciesGlyphs", JsonVal(std::move(species_glyphs)));

                JsonArray reaction_glyphs;
                for (const TiXmlElement* rg_list :
                     children(layout_elem, "listOfReactionGlyphs", "layout", &le_scope)) {
                    XmlNsScope rgl_scope = le_scope.push_element(rg_list);
                    for (const TiXmlElement* rg :
                         children(rg_list, "reactionGlyph", "layout", &rgl_scope)) {
                        XmlNsScope rg_scope = rgl_scope.push_element(rg);
                        JsonArray srg_entries;
                        for (const TiXmlElement* srg_list :
                             children(rg, "listOfSpeciesReferenceGlyphs", "layout", &rg_scope)) {
                            XmlNsScope srgl_scope = rg_scope.push_element(srg_list);
                            for (const TiXmlElement* srg :
                                 children(srg_list, "speciesReferenceGlyph", "layout", &srgl_scope)) {
                                JsonObject srg_item;
                                srg_item.emplace_back("id", JsonVal(attribute(srg, "id")));
                                srg_item.emplace_back("speciesGlyph", JsonVal(attribute(srg, "speciesGlyph")));
                                if (std::string sr = attribute(srg, "speciesReference"); !sr.empty()) {
                                    srg_item.emplace_back("speciesReference", JsonVal(std::move(sr)));
                                }
                                if (std::string role = attribute(srg, "role"); !role.empty()) {
                                    srg_item.emplace_back("role", JsonVal(std::move(role)));
                                }
                                srg_entries.emplace_back(std::move(srg_item));
                            }
                        }
                        JsonObject rg_entry;
                        rg_entry.emplace_back("id", JsonVal(attribute(rg, "id")));
                        rg_entry.emplace_back("reaction", JsonVal(attribute(rg, "reaction")));
                        rg_entry.emplace_back("speciesReferenceGlyphs", JsonVal(std::move(srg_entries)));
                        reaction_glyphs.emplace_back(std::move(rg_entry));
                    }
                }
                entry.emplace_back("reactionGlyphs", JsonVal(std::move(reaction_glyphs)));

                JsonArray text_glyphs;
                for (const TiXmlElement* tg_list :
                     children(layout_elem, "listOfTextGlyphs", "layout", &le_scope)) {
                    XmlNsScope tgl_scope = le_scope.push_element(tg_list);
                    for (const TiXmlElement* tg :
                         children(tg_list, "textGlyph", "layout", &tgl_scope)) {
                        JsonObject tg_entry;
                        tg_entry.emplace_back("id", JsonVal(attribute(tg, "id")));
                        for (const char* attr_name : {"graphicalObject", "originOfText", "text"}) {
                            std::string val = attribute(tg, attr_name);
                            if (!val.empty()) {
                                tg_entry.emplace_back(attr_name, JsonVal(std::move(val)));
                            }
                        }
                        text_glyphs.emplace_back(std::move(tg_entry));
                    }
                }
                entry.emplace_back("textGlyphs", JsonVal(std::move(text_glyphs)));

                JsonArray extra_objs;
                for (const TiXmlElement* extra_list :
                     children(layout_elem, "listOfAdditionalGraphicalObjects", "layout", &le_scope)) {
                    XmlNsScope ex_scope = le_scope.push_element(extra_list);
                    for (const TiXmlElement* obj = extra_list->FirstChildElement(); obj != nullptr;
                         obj = obj->NextSiblingElement()) {
                        XmlNsScope obj_scope = ex_scope.push_element(obj);
                        if (element_package(obj, obj_scope) == "layout") {
                            JsonObject obj_entry;
                            obj_entry.emplace_back("id", JsonVal(attribute(obj, "id")));
                            if (std::string metaid = attribute(obj, "metaid"); !metaid.empty()) {
                                obj_entry.emplace_back("metaid", JsonVal(std::move(metaid)));
                            }
                            extra_objs.emplace_back(std::move(obj_entry));
                        }
                    }
                }
                entry.emplace_back("additionalGraphicalObjects", JsonVal(std::move(extra_objs)));

                JsonArray local_ri_ids;
                for (const char* local_tag : {"listOfRenderInformation", "listOfLocalRenderInformation"}) {
                    for (const TiXmlElement* local_list :
                         children(layout_elem, local_tag, "render", &le_scope)) {
                        XmlNsScope ll_scope = le_scope.push_element(local_list);
                        JsonObject lxml_entry;
                        lxml_entry.emplace_back("layoutId", JsonVal(layout_id));
                        lxml_entry.emplace_back(
                            "xml", JsonVal(serialize_package_element(local_list, le_scope, declared)));
                        local_render_xml.emplace_back(std::move(lxml_entry));

                        for (const TiXmlElement* ri :
                             children(local_list, "renderInformation", "render", &ll_scope)) {
                            XmlNsScope ri_scope = ll_scope.push_element(ri);
                            JsonObject rec = extract_render_information(ri, ri_scope, layout_id);
                            std::string rid = JsonVal(rec).get_string("id");
                            local_render_records.emplace_back(std::move(rec));
                            if (!rid.empty()) {
                                local_ri_ids.emplace_back(std::move(rid));
                            }
                        }
                    }
                }
                entry.emplace_back("localRenderInformationIds", JsonVal(std::move(local_ri_ids)));
                layouts.emplace_back(std::move(entry));
            }
        }

        JsonObject layout_obj;
        auto lns = declared.find("layout");
        layout_obj.emplace_back(
            "namespace",
            JsonVal(lns != declared.end() ? lns->second : defaults.at("layout")));
        auto lreq = package_required.find("layout");
        layout_obj.emplace_back("required", JsonVal(lreq != package_required.end() ? lreq->second : false));
        auto lcnt = counts.find("layout");
        layout_obj.emplace_back("elementCount", JsonVal(lcnt != counts.end() ? lcnt->second : 0));
        layout_obj.emplace_back("layouts", JsonVal(std::move(layouts)));
        layout_obj.emplace_back("rawXml", JsonVal(std::move(layout_raw_xml)));
        result.emplace_back("layout", JsonVal(std::move(layout_obj)));
    }

    // 2. Standalone render:listOfGlobalRenderInformation directly under <model>
    for (const TiXmlElement* standalone_global :
         children(model, "listOfGlobalRenderInformation", "render", &model_scope)) {
        XmlNsScope sg_scope = model_scope.push_element(standalone_global);
        std::string serialized = serialize_package_element(standalone_global, model_scope, declared);
        global_render_xml.emplace_back(serialized);
        standalone_global_render_xml.emplace_back(std::move(serialized));
        for (const TiXmlElement* ri :
             children(standalone_global, "renderInformation", "render", &sg_scope)) {
            XmlNsScope ri_scope = sg_scope.push_element(ri);
            global_render_records.emplace_back(extract_render_information(ri, ri_scope));
        }
    }

    if (!global_render_xml.empty() || !local_render_xml.empty()) {
        JsonObject render_raw;
        render_raw.emplace_back("globalXml", JsonVal(std::move(global_render_xml)));
        render_raw.emplace_back("localXml", JsonVal(std::move(local_render_xml)));
        render_raw.emplace_back("standaloneGlobalXml", JsonVal(std::move(standalone_global_render_xml)));

        JsonObject render_obj;
        auto rns = declared.find("render");
        render_obj.emplace_back(
            "namespace",
            JsonVal(rns != declared.end() ? rns->second : defaults.at("render")));
        auto rreq = package_required.find("render");
        render_obj.emplace_back("required", JsonVal(rreq != package_required.end() ? rreq->second : false));
        auto rcnt = counts.find("render");
        render_obj.emplace_back("elementCount", JsonVal(rcnt != counts.end() ? rcnt->second : 0));
        render_obj.emplace_back("globalRenderInformation", JsonVal(std::move(global_render_records)));
        render_obj.emplace_back("localRenderInformation", JsonVal(std::move(local_render_records)));
        render_obj.emplace_back("rawXml", JsonVal(std::move(render_raw)));
        result.emplace_back("render", JsonVal(std::move(render_obj)));
    }

    // 3. groups:listOfGroups
    auto group_lists = children(model, "listOfGroups", "groups", &model_scope);
    if (!group_lists.empty()) {
        JsonArray groups;
        JsonArray group_raw_xml;
        for (const TiXmlElement* log : group_lists) {
            XmlNsScope log_scope = model_scope.push_element(log);
            group_raw_xml.emplace_back(serialize_package_element(log, model_scope, declared));
            for (const TiXmlElement* group_elem :
                 children(log, "group", "groups", &log_scope)) {
                XmlNsScope ge_scope = log_scope.push_element(group_elem);
                JsonObject group_entry;
                group_entry.emplace_back("id", JsonVal(attribute(group_elem, "id")));
                group_entry.emplace_back("name", JsonVal(attribute(group_elem, "name")));
                group_entry.emplace_back("kind", JsonVal(attribute(group_elem, "kind")));
                if (std::string metaid = attribute(group_elem, "metaid"); !metaid.empty()) {
                    group_entry.emplace_back("metaid", JsonVal(std::move(metaid)));
                }
                if (std::string sbo = attribute(group_elem, "sboTerm"); !sbo.empty()) {
                    group_entry.emplace_back("sboTerm", JsonVal(std::move(sbo)));
                }
                JsonArray members;
                for (const TiXmlElement* mem_list :
                     children(group_elem, "listOfMembers", "groups", &ge_scope)) {
                    XmlNsScope ml_scope = ge_scope.push_element(mem_list);
                    for (const TiXmlElement* mem :
                         children(mem_list, "member", "groups", &ml_scope)) {
                        JsonObject mem_entry;
                        for (const char* attr_name : {"id", "name", "idRef", "metaIdRef"}) {
                            std::string val = attribute(mem, attr_name);
                            if (!val.empty()) mem_entry.emplace_back(attr_name, JsonVal(std::move(val)));
                        }
                        members.emplace_back(std::move(mem_entry));
                    }
                }
                group_entry.emplace_back("members", JsonVal(std::move(members)));
                groups.emplace_back(std::move(group_entry));
            }
        }

        JsonObject groups_obj;
        auto gns = declared.find("groups");
        groups_obj.emplace_back(
            "namespace",
            JsonVal(gns != declared.end() ? gns->second : defaults.at("groups")));
        auto greq = package_required.find("groups");
        groups_obj.emplace_back("required", JsonVal(greq != package_required.end() ? greq->second : false));
        auto gcnt = counts.find("groups");
        groups_obj.emplace_back("elementCount", JsonVal(gcnt != counts.end() ? gcnt->second : 0));
        groups_obj.emplace_back("groups", JsonVal(std::move(groups)));
        groups_obj.emplace_back("rawXml", JsonVal(std::move(group_raw_xml)));
        result.emplace_back("groups", JsonVal(std::move(groups_obj)));
    }

    if (result.empty()) return {};
    return dump_json(JsonVal(std::move(result)), false);
}

std::string recover_package_metadata_from_payload(std::string_view payload_text) {
    auto parsed = parse_json(payload_text);
    if (!parsed.has_value() || !parsed->is_object()) return {};
    const JsonVal* raw = parsed->get("packageMetadata");
    if (!raw || !raw->is_object()) return {};

    JsonObject recovered;
    for (const char* name : METADATA_PACKAGE_NAMES) {
        const JsonVal* pkg = raw->get(name);
        if (pkg && pkg->is_object()) {
            recovered.emplace_back(name, *pkg);
        }
    }
    if (recovered.empty()) return {};
    return dump_json(JsonVal(std::move(recovered)), false);
}

std::string attach_preserved_package_metadata(std::string_view sbml_xml,
                                              std::string_view source_metadata_json) {
    if (sbml_xml.empty() || source_metadata_json.empty()) {
        return std::string(sbml_xml);
    }
    auto parsed = parse_json(source_metadata_json);
    if (!parsed.has_value() || !parsed->is_object()) {
        return std::string(sbml_xml);
    }

    const JsonVal* pkg_meta = parsed->get("packageMetadata");
    if (!pkg_meta || !pkg_meta->is_object()) {
        bool has_direct = false;
        for (const char* name : METADATA_PACKAGE_NAMES) {
            if (parsed->get(name) != nullptr) {
                has_direct = true;
                break;
            }
        }
        if (!has_direct) return std::string(sbml_xml);
        pkg_meta = &(*parsed);
    }

    // Locate `<sbml ...>`
    std::size_t sbml_open_start = sbml_xml.find("<sbml");
    while (sbml_open_start != std::string_view::npos) {
        std::size_t after = sbml_open_start + 5;
        if (after < sbml_xml.size() &&
            (std::isspace(static_cast<unsigned char>(sbml_xml[after])) ||
             sbml_xml[after] == '>')) {
            break;
        }
        sbml_open_start = sbml_xml.find("<sbml", after);
    }
    if (sbml_open_start == std::string_view::npos) {
        return std::string(sbml_xml);
    }
    std::size_t sbml_open_end = sbml_open_start + 5;
    char in_quote = '\0';
    while (sbml_open_end < sbml_xml.size()) {
        char c = sbml_xml[sbml_open_end];
        if (in_quote != '\0') {
            if (c == in_quote) in_quote = '\0';
        } else {
            if (c == '"' || c == '\'') in_quote = c;
            else if (c == '>') break;
        }
        ++sbml_open_end;
    }
    if (sbml_open_end >= sbml_xml.size()) {
        return std::string(sbml_xml);
    }
    std::string_view sbml_open =
        sbml_xml.substr(sbml_open_start, sbml_open_end - sbml_open_start + 1);

    // Check `level="..."` < 3
    for (std::size_t pos = 0; (pos = sbml_open.find("level", pos)) != std::string_view::npos; pos += 5) {
        bool prev_b = (pos == 0 || (!std::isalnum(static_cast<unsigned char>(sbml_open[pos - 1])) &&
                                    sbml_open[pos - 1] != '_'));
        if (!prev_b) continue;
        std::size_t j = pos + 5;
        while (j < sbml_open.size() && std::isspace(static_cast<unsigned char>(sbml_open[j]))) ++j;
        if (j < sbml_open.size() && sbml_open[j] == '=') {
            ++j;
            while (j < sbml_open.size() && std::isspace(static_cast<unsigned char>(sbml_open[j]))) ++j;
            if (j < sbml_open.size() && (sbml_open[j] == '"' || sbml_open[j] == '\'')) {
                char q = sbml_open[j++];
                std::size_t end_q = sbml_open.find(q, j);
                if (end_q != std::string_view::npos) {
                    int lvl = 0;
                    auto lr = std::from_chars(sbml_open.data() + j, sbml_open.data() + end_q, lvl);
                    if (lr.ec == std::errc{} && lvl < 3) {
                        return std::string(sbml_xml);
                    }
                }
            }
        }
    }

    std::size_t model_close_idx = sbml_xml.rfind("</model>");
    if (model_close_idx == std::string_view::npos) {
        return std::string(sbml_xml);
    }

    std::vector<std::string> blocks;
    OrderedMap<std::string, std::string> needed_namespaces;
    const auto& defaults = default_package_namespaces();

    if (const JsonVal* layout_info = pkg_meta->get("layout");
        layout_info && layout_info->is_object()) {
        if (const JsonVal* raw_layouts = layout_info->get("rawXml");
            raw_layouts && raw_layouts->is_array() && !raw_layouts->as_array()->empty() &&
            sbml_xml.find("<layout:listOfLayouts") == std::string_view::npos) {
            std::string ns = layout_info->get_string("namespace");
            needed_namespaces.insert_or_assign(
                "layout", ns.empty() ? defaults.at("layout") : ns);
            for (const auto& item : *raw_layouts->as_array()) {
                if (!item.is_string()) continue;
                std::string text = trim_copy(*item.as_string());
                if (!text.empty()) {
                    if (text.find("render:") != std::string::npos ||
                        text.find("/render/") != std::string::npos) {
                        const JsonVal* render_info = pkg_meta->get("render");
                        std::string render_ns =
                            (render_info && render_info->is_object())
                                ? render_info->get_string("namespace")
                                : "";
                        if (!needed_namespaces.contains("render")) {
                            needed_namespaces.insert_or_assign(
                                "render", render_ns.empty() ? defaults.at("render") : render_ns);
                        }
                    }
                    blocks.push_back(std::move(text));
                }
            }
        }
    }

    if (const JsonVal* render_info = pkg_meta->get("render");
        render_info && render_info->is_object()) {
        if (const JsonVal* raw_render = render_info->get("rawXml");
            raw_render && raw_render->is_object()) {
            const JsonVal* standalone = raw_render->get("standaloneGlobalXml");
            if (standalone && standalone->is_array() && !standalone->as_array()->empty() &&
                sbml_xml.find("<render:listOfGlobalRenderInformation") == std::string_view::npos) {
                std::string ns = render_info->get_string("namespace");
                needed_namespaces.insert_or_assign(
                    "render", ns.empty() ? defaults.at("render") : ns);
                for (const auto& item : *standalone->as_array()) {
                    if (!item.is_string()) continue;
                    std::string text = trim_copy(*item.as_string());
                    if (!text.empty()) blocks.push_back(std::move(text));
                }
            }
        }
    }

    if (const JsonVal* groups_info = pkg_meta->get("groups");
        groups_info && groups_info->is_object()) {
        if (const JsonVal* raw_groups = groups_info->get("rawXml");
            raw_groups && raw_groups->is_array() && !raw_groups->as_array()->empty() &&
            sbml_xml.find("<groups:listOfGroups") == std::string_view::npos) {
            std::string ns = groups_info->get_string("namespace");
            needed_namespaces.insert_or_assign(
                "groups", ns.empty() ? defaults.at("groups") : ns);
            for (const auto& item : *raw_groups->as_array()) {
                if (!item.is_string()) continue;
                std::string text = trim_copy(*item.as_string());
                if (!text.empty()) blocks.push_back(std::move(text));
            }
        }
    }

    if (blocks.empty()) {
        return std::string(sbml_xml);
    }

    std::string attr_additions;
    for (const auto& [prefix, uri] : needed_namespaces) {
        if (!contains_attr_prefix(sbml_open, "xmlns:" + prefix)) {
            attr_additions += " xmlns:" + prefix + "=\"" + escape_xml_attr(uri) + "\"";
        }
        if (!contains_attr_prefix(sbml_open, prefix + ":required")) {
            attr_additions += " " + prefix + ":required=\"false\"";
        }
    }

    std::string indented_blocks;
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        if (bi > 0) indented_blocks.push_back('\n');
        std::string_view bsv = blocks[bi];
        std::size_t pos = 0;
        bool first_line = true;
        while (pos <= bsv.size()) {
            std::size_t nl = bsv.find('\n', pos);
            std::string_view line = (nl == std::string_view::npos)
                                        ? bsv.substr(pos)
                                        : bsv.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (!first_line) indented_blocks.push_back('\n');
            first_line = false;
            if (!trim_copy(line).empty()) {
                indented_blocks += "    ";
                indented_blocks.append(line);
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
    }

    std::string updated;
    updated.reserve(sbml_xml.size() + attr_additions.size() + indented_blocks.size() + 4);
    if (!attr_additions.empty()) {
        updated.append(sbml_xml.substr(0, sbml_open_end));
        updated += attr_additions;
        updated.push_back('>');
        updated.append(sbml_xml.substr(sbml_open_end + 1, model_close_idx - (sbml_open_end + 1)));
    } else {
        updated.append(sbml_xml.substr(0, model_close_idx));
    }
    if (!updated.empty() && updated.back() != '\n') {
        updated.push_back('\n');
    }
    updated += indented_blocks;
    updated.push_back('\n');
    updated.append(sbml_xml.substr(model_close_idx));
    return updated;
}

std::string source_metadata_summary_json(const SBMLModel& model) {
    SummaryData sd = compute_summary(model);
    JsonArray preserved_arr;
    for (const auto& p : sd.preserved_packages) {
        preserved_arr.emplace_back(p);
    }

    JsonObject summary;
    summary.emplace_back("schemaVersion", JsonVal(1));
    summary.emplace_back("sourcePresent", JsonVal(sd.source_present));
    summary.emplace_back("model", JsonVal(std::move(sd.model_obj)));
    summary.emplace_back("packages", JsonVal(std::move(sd.packages_obj)));
    summary.emplace_back("preservedMetadataPackages", JsonVal(std::move(preserved_arr)));
    summary.emplace_back("cvTerms", JsonVal(sd.cv_terms));
    summary.emplace_back("annotationResources", JsonVal(sd.annotation_resources));
    summary.emplace_back("metadataEntities", JsonVal(sd.metadata_entities));
    summary.emplace_back("notes", JsonVal(sd.notes));
    summary.emplace_back("annotations", JsonVal(sd.annotations));
    summary.emplace_back("sboTerms", JsonVal(sd.sbo_terms));
    summary.emplace_back("metaids", JsonVal(sd.metaids));
    summary.emplace_back("collections", JsonVal(std::move(sd.collections_obj)));
    summary.emplace_back("intermediateModelPreserved", JsonVal(true));
    summary.emplace_back("executableBnglPreserved", JsonVal(false));
    summary.emplace_back("executableSbmlPayloadPreserved",
                         JsonVal(sd.executable_sbml_payload_preserved));
    summary.emplace_back(
        "classification",
        JsonVal(sd.executable_sbml_payload_preserved
                    ? "opaque source metadata payload preserved in executable SBML "
                      "annotation; executable BNGL remains non-kinetic classification"
                    : "source metadata retained in the intermediate model and "
                      "reported; executable BNGL remains non-kinetic classification"));
    return dump_json(JsonVal(std::move(summary)), false);
}

std::string metadata_payload_json(const SBMLModel& model) {
    SummaryData sd = compute_summary(model);
    JsonObject payload;
    payload.emplace_back("schemaVersion", JsonVal(1));
    payload.emplace_back("modelId", JsonVal(model.id));
    payload.emplace_back("modelName", JsonVal(model.name));
    payload.emplace_back("model", JsonVal(std::move(sd.model_obj)));
    payload.emplace_back("packages", JsonVal(std::move(sd.packages_obj)));
    payload.emplace_back("cvTerms", JsonVal(sd.cv_terms));
    payload.emplace_back("annotationResources", JsonVal(sd.annotation_resources));
    payload.emplace_back("metadataEntities", JsonVal(sd.metadata_entities));
    payload.emplace_back("notes", JsonVal(sd.notes));
    payload.emplace_back("annotations", JsonVal(sd.annotations));
    payload.emplace_back("sboTerms", JsonVal(sd.sbo_terms));
    payload.emplace_back("metaids", JsonVal(sd.metaids));
    payload.emplace_back("executableBnglPreserved", JsonVal(false));

    if (!sd.preserved_packages.empty() && sd.parsed_package_metadata.has_value()) {
        JsonArray preserved_arr;
        for (const auto& p : sd.preserved_packages) preserved_arr.emplace_back(p);
        payload.emplace_back("preservedMetadataPackages", JsonVal(std::move(preserved_arr)));

        JsonObject counts;
        if (const JsonVal* layout = sd.parsed_package_metadata->get("layout");
            layout && layout->is_object()) {
            const JsonVal* arr = layout->get("layouts");
            counts.emplace_back("layouts",
                                JsonVal((arr && arr->is_array()) ? arr->as_array()->size() : 0));
        }
        if (const JsonVal* render = sd.parsed_package_metadata->get("render");
            render && render->is_object()) {
            const JsonVal* garr = render->get("globalRenderInformation");
            const JsonVal* larr = render->get("localRenderInformation");
            counts.emplace_back("globalRenderInformation",
                                JsonVal((garr && garr->is_array()) ? garr->as_array()->size() : 0));
            counts.emplace_back("localRenderInformation",
                                JsonVal((larr && larr->is_array()) ? larr->as_array()->size() : 0));
        }
        if (const JsonVal* groups = sd.parsed_package_metadata->get("groups");
            groups && groups->is_object()) {
            const JsonVal* arr = groups->get("groups");
            counts.emplace_back("groups",
                                JsonVal((arr && arr->is_array()) ? arr->as_array()->size() : 0));
        }
        payload.emplace_back("preservedPackageCounts", JsonVal(std::move(counts)));
    }
    return dump_json(JsonVal(std::move(payload)), false);
}

std::string source_metadata_payload(const SBMLModel& model) {
    JsonArray entities;
    for_each_collection(model, [&](std::string_view coll_name, const std::vector<EntityMetaView>& items) {
        for (const auto& item : items) {
            if (!item.id.empty() && item.has_any()) {
                JsonObject rec = make_metadata_fields_json(
                    *item.metaid, *item.sbo_term, *item.notes_xml, *item.annotation_xml);
                rec.emplace_back("collection", JsonVal(std::string(coll_name)));
                rec.emplace_back("id", JsonVal(item.id));
                entities.emplace_back(std::move(rec));
            }
        }
    });

    bool model_has_meta = model.metaid.has_value() && !model.metaid->empty();
    bool model_has_sbo = model.sbo_term.has_value() && !model.sbo_term->empty();
    bool model_has_any = model_has_meta || model_has_sbo ||
                         !model.notes_xml.empty() || !model.annotation_xml.empty();

    SummaryData sd = compute_summary(model);
    bool has_pkg_meta = sd.parsed_package_metadata.has_value() &&
                        sd.parsed_package_metadata->is_object() &&
                        !sd.parsed_package_metadata->as_object()->empty();

    if (!model_has_any && entities.empty() && sd.packages_obj.empty() && !has_pkg_meta) {
        return {};
    }

    JsonObject model_rec = make_metadata_fields_json(
        model.metaid, model.sbo_term, model.notes_xml, model.annotation_xml);
    model_rec.emplace_back("id", JsonVal(model.id));
    model_rec.emplace_back("name", JsonVal(model.name));

    JsonObject payload;
    payload.emplace_back("schemaVersion", JsonVal(1));
    payload.emplace_back("model", JsonVal(std::move(model_rec)));
    payload.emplace_back("packages", JsonVal(std::move(sd.packages_obj)));
    payload.emplace_back("entities", JsonVal(std::move(entities)));
    if (has_pkg_meta) {
        payload.emplace_back("packageMetadata", *sd.parsed_package_metadata);
    }
    return dump_json(JsonVal(std::move(payload)), true);
}

} // namespace bng::atomizer
