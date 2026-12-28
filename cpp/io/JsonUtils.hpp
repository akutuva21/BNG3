#pragma once

#include <charconv>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <type_traits>

namespace bng::io {
namespace detail {

inline void appendJsonEscaped(std::string& out, std::string_view text) {
    const char* data = text.data();
    const std::size_t len = text.size();
    std::size_t spanStart = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        if (c >= 0x20 && c != '"' && c != '\\') {
            continue;
        }
        if (i > spanStart) {
            out.append(data + spanStart, i - spanStart);
        }
        const char* esc = nullptr;
        switch (c) {
            case '"': esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\b': esc = "\\b"; break;
            case '\f': esc = "\\f"; break;
            case '\n': esc = "\\n"; break;
            case '\r': esc = "\\r"; break;
            case '\t': esc = "\\t"; break;
            default: break;
        }
        if (esc) {
            out.append(esc, 2);
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
            out.append(buf, 6);
        }
        spanStart = i + 1;
    }
    if (len > spanStart) {
        out.append(data + spanStart, len - spanStart);
    }
}

inline void appendGmlEscaped(std::string& out, std::string_view text) {
    const char* data = text.data();
    const std::size_t len = text.size();
    std::size_t spanStart = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        if (c != '"' && c != '&' && c != '\r' && c != '\n' && c != '\0') {
            continue;
        }
        if (i > spanStart) {
            out.append(data + spanStart, i - spanStart);
        }
        if (c == '"') {
            out.append("&quot;", 6);
        } else if (c == '&') {
            out.append("&amp;", 5);
        } else {
            out.push_back(' ');
        }
        spanStart = i + 1;
    }
    if (len > spanStart) {
        out.append(data + spanStart, len - spanStart);
    }
}

template <typename IntT,
          std::enable_if_t<std::is_integral_v<IntT> && !std::is_same_v<IntT, bool>, int> = 0>
inline void appendInt(std::string& out, IntT v) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
    }
}

inline void appendJsonDouble(std::string& out, double val) {
    if (!std::isfinite(val)) {
        out.append("null", 4);
        return;
    }
    char buf[32];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::general, 15);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
        return;
    }
#endif
    const int n = std::snprintf(buf, sizeof(buf), "%.15g", val);
    if (n > 0) {
        out.append(buf, static_cast<std::size_t>(n));
    } else {
        out.push_back('0');
    }
}

inline std::string escapeJsonString(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 4);
    appendJsonEscaped(out, text);
    return out;
}

inline std::string formatJsonDouble(double val) {
    std::string out;
    appendJsonDouble(out, val);
    return out;
}

} // namespace detail

using detail::escapeJsonString;
using detail::formatJsonDouble;

} // namespace bng::io
