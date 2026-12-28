#pragma once

#include <charconv>

#if defined(_LIBCPP_AVAILABILITY_HAS_TO_CHARS_FLOATING_POINT)
#if _LIBCPP_AVAILABILITY_HAS_TO_CHARS_FLOATING_POINT
#define BNG3_ATOMIZER_HAS_FP_TO_CHARS 1
#endif
#elif defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#define BNG3_ATOMIZER_HAS_FP_TO_CHARS 1
#endif

#if !defined(BNG3_ATOMIZER_HAS_FP_TO_CHARS)
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#endif

namespace bng::atomizer {

inline std::to_chars_result double_to_chars_general(char* first, char* last, double value) {
#if defined(BNG3_ATOMIZER_HAS_FP_TO_CHARS)
    return std::to_chars(first, last, value);
#else
    if (!std::isfinite(value)) {
        const char* lit = std::isnan(value) ? "nan" : (value > 0.0 ? "inf" : "-inf");
        const std::size_t n = std::strlen(lit);
        if (static_cast<std::size_t>(last - first) < n) {
            return {last, std::errc::value_too_large};
        }
        std::memcpy(first, lit, n);
        return {first + n, std::errc{}};
    }
    std::string chosen;
    for (int prec = 1; prec <= 17; ++prec) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << std::setprecision(prec) << value;
        chosen = oss.str();
        std::istringstream iss(chosen);
        iss.imbue(std::locale::classic());
        double parsed = 0.0;
        if ((iss >> parsed) && iss.eof() && parsed == value) {
            break;
        }
    }
    if (static_cast<std::size_t>(last - first) < chosen.size()) {
        return {last, std::errc::value_too_large};
    }
    std::memcpy(first, chosen.data(), chosen.size());
    return {first + chosen.size(), std::errc{}};
#endif
}

inline std::to_chars_result double_to_chars_scientific(char* first, char* last, double value) {
#if defined(BNG3_ATOMIZER_HAS_FP_TO_CHARS)
    return std::to_chars(first, last, value, std::chars_format::scientific);
#else
    if (!std::isfinite(value)) {
        const char* lit = std::isnan(value) ? "nan" : (value > 0.0 ? "inf" : "-inf");
        const std::size_t n = std::strlen(lit);
        if (static_cast<std::size_t>(last - first) < n) {
            return {last, std::errc::value_too_large};
        }
        std::memcpy(first, lit, n);
        return {first + n, std::errc{}};
    }
    std::string chosen;
    for (int prec = 0; prec <= 16; ++prec) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << std::scientific << std::setprecision(prec) << value;
        chosen = oss.str();
        std::istringstream iss(chosen);
        iss.imbue(std::locale::classic());
        double parsed = 0.0;
        if ((iss >> parsed) && iss.eof() && parsed == value) {
            break;
        }
    }
    if (static_cast<std::size_t>(last - first) < chosen.size()) {
        return {last, std::errc::value_too_large};
    }
    std::memcpy(first, chosen.data(), chosen.size());
    return {first + chosen.size(), std::errc{}};
#endif
}

}  // namespace bng::atomizer
