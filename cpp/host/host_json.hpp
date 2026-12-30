#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define BNG_HOST_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define BNG_HOST_NOINLINE __declspec(noinline)
#else
#define BNG_HOST_NOINLINE
#endif

namespace bng::host {

namespace detail {

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
inline constexpr bool kHostIsLittleEndian = true;
#elif defined(_WIN32) || defined(__EMSCRIPTEN__) || defined(__LITTLE_ENDIAN__)
inline constexpr bool kHostIsLittleEndian = true;
#else
inline constexpr bool kHostIsLittleEndian = false;
#endif

}  // namespace detail

// ---------------------------------------------------------------------------
// Zero-copy Host ABI response buffer (avoids string->bytes & double->bytes copies)
// ---------------------------------------------------------------------------

class HostBuffer {
public:
    enum class StorageKind : uint8_t {
        Empty,
        StaticView,
        OwnedString,
        OwnedBytes,
        OwnedDoubles,
        OwnedU32s,
    };

    HostBuffer() noexcept : kind_(StorageKind::Empty) {}
    ~HostBuffer() noexcept { destroy(); }

    HostBuffer(HostBuffer&& other) noexcept : kind_(StorageKind::Empty) {
        moveFrom(std::move(other));
    }

    HostBuffer& operator=(HostBuffer&& other) noexcept {
        if (this != &other) {
            destroy();
            moveFrom(std::move(other));
        }
        return *this;
    }

    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    static HostBuffer fromStatic(std::string_view sv) noexcept {
        HostBuffer b;
        b.kind_ = StorageKind::StaticView;
        new (&b.storage_.view) std::string_view(sv);
        return b;
    }

    static HostBuffer fromString(std::string s) noexcept {
        HostBuffer b;
        b.kind_ = StorageKind::OwnedString;
        new (&b.storage_.text) std::string(std::move(s));
        return b;
    }

    static HostBuffer fromBytes(std::vector<uint8_t> bytes) noexcept {
        HostBuffer b;
        b.kind_ = StorageKind::OwnedBytes;
        new (&b.storage_.bytes) std::vector<uint8_t>(std::move(bytes));
        return b;
    }

    static HostBuffer fromDoublesLE(std::vector<double> values) {
        if (values.size() > (std::numeric_limits<std::size_t>::max() / sizeof(double))) {
            throw std::overflow_error("Buffer size overflow");
        }
        HostBuffer b;
        if constexpr (detail::kHostIsLittleEndian) {
            b.kind_ = StorageKind::OwnedDoubles;
            new (&b.storage_.doubles) std::vector<double>(std::move(values));
        } else {
            std::vector<uint8_t> out(values.size() * sizeof(double));
            for (std::size_t i = 0; i < values.size(); ++i) {
                uint64_t bits = 0;
                std::memcpy(&bits, &values[i], sizeof(double));
                for (std::size_t byteIdx = 0; byteIdx < sizeof(double); ++byteIdx) {
                    out[i * sizeof(double) + byteIdx] =
                        static_cast<uint8_t>((bits >> (byteIdx * 8)) & 0xFFu);
                }
            }
            b.kind_ = StorageKind::OwnedBytes;
            new (&b.storage_.bytes) std::vector<uint8_t>(std::move(out));
        }
        return b;
    }

    static HostBuffer fromU32LE(std::vector<uint32_t> values) {
        if (values.size() > (std::numeric_limits<std::size_t>::max() / sizeof(uint32_t))) {
            throw std::overflow_error("Buffer size overflow");
        }
        HostBuffer b;
        if constexpr (detail::kHostIsLittleEndian) {
            b.kind_ = StorageKind::OwnedU32s;
            new (&b.storage_.u32s) std::vector<uint32_t>(std::move(values));
        } else {
            std::vector<uint8_t> out(values.size() * sizeof(uint32_t));
            for (std::size_t i = 0; i < values.size(); ++i) {
                const uint32_t v = values[i];
                out[i * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
                out[i * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                out[i * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                out[i * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
            }
            b.kind_ = StorageKind::OwnedBytes;
            new (&b.storage_.bytes) std::vector<uint8_t>(std::move(out));
        }
        return b;
    }

    const uint8_t* data() const noexcept {
        switch (kind_) {
            case StorageKind::Empty:
                return nullptr;
            case StorageKind::StaticView:
                return reinterpret_cast<const uint8_t*>(storage_.view.data());
            case StorageKind::OwnedString:
                return reinterpret_cast<const uint8_t*>(storage_.text.data());
            case StorageKind::OwnedBytes:
                return storage_.bytes.data();
            case StorageKind::OwnedDoubles:
                return reinterpret_cast<const uint8_t*>(storage_.doubles.data());
            case StorageKind::OwnedU32s:
                return reinterpret_cast<const uint8_t*>(storage_.u32s.data());
        }
        return nullptr;
    }

    std::size_t size() const noexcept {
        switch (kind_) {
            case StorageKind::Empty:
                return 0;
            case StorageKind::StaticView:
                return storage_.view.size();
            case StorageKind::OwnedString:
                return storage_.text.size();
            case StorageKind::OwnedBytes:
                return storage_.bytes.size();
            case StorageKind::OwnedDoubles:
                return storage_.doubles.size() * sizeof(double);
            case StorageKind::OwnedU32s:
                return storage_.u32s.size() * sizeof(uint32_t);
        }
        return 0;
    }

private:
    void destroy() noexcept {
        switch (kind_) {
            case StorageKind::Empty:
            case StorageKind::StaticView:
                break;
            case StorageKind::OwnedString:
                storage_.text.~basic_string();
                break;
            case StorageKind::OwnedBytes:
                storage_.bytes.~vector();
                break;
            case StorageKind::OwnedDoubles:
                storage_.doubles.~vector();
                break;
            case StorageKind::OwnedU32s:
                storage_.u32s.~vector();
                break;
        }
        kind_ = StorageKind::Empty;
    }

    void moveFrom(HostBuffer&& other) noexcept {
        kind_ = other.kind_;
        switch (kind_) {
            case StorageKind::Empty:
                break;
            case StorageKind::StaticView:
                new (&storage_.view) std::string_view(other.storage_.view);
                break;
            case StorageKind::OwnedString:
                new (&storage_.text) std::string(std::move(other.storage_.text));
                break;
            case StorageKind::OwnedBytes:
                new (&storage_.bytes) std::vector<uint8_t>(std::move(other.storage_.bytes));
                break;
            case StorageKind::OwnedDoubles:
                new (&storage_.doubles) std::vector<double>(std::move(other.storage_.doubles));
                break;
            case StorageKind::OwnedU32s:
                new (&storage_.u32s) std::vector<uint32_t>(std::move(other.storage_.u32s));
                break;
        }
        other.destroy();
    }

    StorageKind kind_ = StorageKind::Empty;
    union Storage {
        std::string_view view;
        std::string text;
        std::vector<uint8_t> bytes;
        std::vector<double> doubles;
        std::vector<uint32_t> u32s;
        Storage() noexcept : view() {}
        ~Storage() noexcept {}
    } storage_;
};

// ---------------------------------------------------------------------------
// Zero-allocation single-buffer response object & flat response handle store
// ---------------------------------------------------------------------------

class HostResponse {
public:
    HostResponse() noexcept = default;
    explicit HostResponse(HostBuffer buf0) noexcept
        : buf0_(std::move(buf0)), hasBuf0_(true) {}

    void setBuffer0(HostBuffer buf) noexcept {
        buf0_ = std::move(buf);
        hasBuf0_ = true;
    }

    uint32_t pushBuffer(HostBuffer buf) {
        if (!hasBuf0_) {
            buf0_ = std::move(buf);
            hasBuf0_ = true;
            return 0u;
        }
        const uint32_t idx = static_cast<uint32_t>(1u + extra_.size());
        extra_.push_back(std::move(buf));
        return idx;
    }

    void reserveTotal(std::size_t totalBuffers) {
        if (totalBuffers > 1u) extra_.reserve(totalBuffers - 1u);
    }

    std::size_t bufferCount() const noexcept {
        return hasBuf0_ ? (1u + extra_.size()) : 0u;
    }

    const HostBuffer& bufferAt(std::size_t idx) const noexcept {
        return idx == 0u ? buf0_ : extra_[idx - 1u];
    }

private:
    HostBuffer buf0_;
    bool hasBuf0_ = false;
    std::vector<HostBuffer> extra_;
};

inline HostResponse makeJsonResponse(std::string json) noexcept {
    return HostResponse(HostBuffer::fromString(std::move(json)));
}

inline HostResponse makeStaticJsonResponse(std::string_view json) noexcept {
    return HostResponse(HostBuffer::fromStatic(json));
}

class ResponseStore {
public:
    const HostResponse* find(uint32_t handle) const noexcept {
        for (const auto& entry : entries_) {
            if (entry.first == handle) return &entry.second;
        }
        return nullptr;
    }

    bool contains(uint32_t handle) const noexcept {
        return find(handle) != nullptr;
    }

    void insert(uint32_t handle, HostResponse resp) {
        entries_.emplace_back(handle, std::move(resp));
    }

    bool erase(uint32_t handle) noexcept {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].first == handle) {
                if (i + 1u < entries_.size()) {
                    entries_[i] = std::move(entries_.back());
                }
                entries_.pop_back();
                return true;
            }
        }
        return false;
    }

private:
    std::vector<std::pair<uint32_t, HostResponse>> entries_;
};

template <typename T>
class HandleMap {
public:
    T* find(uint32_t id) const noexcept {
        for (const auto& entry : entries_) {
            if (entry.first == id) return entry.second.get();
        }
        return nullptr;
    }

    bool contains(uint32_t id) const noexcept {
        return find(id) != nullptr;
    }

    void insert(uint32_t id, std::unique_ptr<T> ptr) {
        entries_.emplace_back(id, std::move(ptr));
    }

    bool erase(uint32_t id) noexcept {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].first == id) {
                if (i + 1u < entries_.size()) {
                    entries_[i] = std::move(entries_.back());
                }
                entries_.pop_back();
                return true;
            }
        }
        return false;
    }

private:
    std::vector<std::pair<uint32_t, std::unique_ptr<T>>> entries_;
};

// ---------------------------------------------------------------------------
// Zero-allocation JSON escaping & double formatting helpers
// ---------------------------------------------------------------------------

inline void appendJsonEscaped(std::string& out, std::string_view input) {
    const char* data = input.data();
    const std::size_t len = input.size();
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

inline void appendJsonDouble(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out.append("null", 4);
        return;
    }
    char buf[32];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
        return;
    }
#endif
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", v);
    if (n > 0) {
        out.append(buf, static_cast<std::size_t>(n));
    } else {
        out.append("0", 1);
    }
}

inline std::string jsonDoubleStr(double v) {
    std::string out;
    appendJsonDouble(out, v);
    return out;
}

struct JsonQuoted {
    std::string_view value;
};

struct JsonNullableQuoted {
    std::string_view value;
    bool present;
};

struct JsonNumber {
    double value;
};

struct JsonNullableNumber {
    double value;
    bool present;
};

struct JsonNullableU32 {
    uint32_t value;
    bool present;
};

inline JsonQuoted jsonString(std::string_view s) noexcept { return JsonQuoted{s}; }

inline JsonNullableQuoted jsonNullableString(std::string_view s) noexcept {
    return JsonNullableQuoted{s, !s.empty()};
}

inline JsonNumber jsonDouble(double v) noexcept { return JsonNumber{v}; }

inline JsonNullableNumber jsonNullableDouble(bool present, double v) noexcept {
    return JsonNullableNumber{v, present};
}

inline JsonNullableU32 jsonNullableU32(bool present, uint32_t v) noexcept {
    return JsonNullableU32{v, present};
}

// Lightweight direct-to-string JSON builder (replaces std::ostringstream in
// host ABI modules to avoid iostream/locale overhead and temporary strings).
class JsonWriter {
public:
    explicit JsonWriter(std::size_t reserveBytes = 256) {
        buf_.reserve(reserveBytes);
    }

    JsonWriter& operator<<(const char* s) {
        if (s) buf_.append(s);
        return *this;
    }

    JsonWriter& operator<<(std::string_view s) {
        buf_.append(s.data(), s.size());
        return *this;
    }

    JsonWriter& operator<<(const std::string& s) {
        buf_.append(s);
        return *this;
    }

    JsonWriter& operator<<(char c) {
        buf_.push_back(c);
        return *this;
    }

    JsonWriter& operator<<(JsonQuoted q) {
        buf_.push_back('"');
        appendJsonEscaped(buf_, q.value);
        buf_.push_back('"');
        return *this;
    }

    JsonWriter& operator<<(JsonNullableQuoted q) {
        if (!q.present) {
            buf_.append("null", 4);
        } else {
            buf_.push_back('"');
            appendJsonEscaped(buf_, q.value);
            buf_.push_back('"');
        }
        return *this;
    }

    JsonWriter& operator<<(JsonNumber n) {
        appendJsonDouble(buf_, n.value);
        return *this;
    }

    JsonWriter& operator<<(JsonNullableNumber n) {
        if (!n.present) {
            buf_.append("null", 4);
        } else {
            appendJsonDouble(buf_, n.value);
        }
        return *this;
    }

    JsonWriter& operator<<(JsonNullableU32 u) {
        if (!u.present) {
            buf_.append("null", 4);
        } else {
            (*this) << u.value;
        }
        return *this;
    }

    JsonWriter& operator<<(double v) {
        appendJsonDouble(buf_, v);
        return *this;
    }

    template <typename IntT,
              std::enable_if_t<std::is_integral_v<IntT> && !std::is_same_v<IntT, bool> &&
                                   !std::is_same_v<IntT, char>,
                               int> = 0>
    JsonWriter& operator<<(IntT v) {
        char tmp[32];
        auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) {
            buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        }
        return *this;
    }

    const std::string& str() const noexcept { return buf_; }
    std::string&& takeString() noexcept { return std::move(buf_); }

    HostBuffer takeHostBuffer() noexcept {
        return HostBuffer::fromString(std::move(buf_));
    }

private:
    std::string buf_;
};

// ---------------------------------------------------------------------------
// Compact tagged-union recursive-descent UTF-8 JSON value & parser
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    struct Member;

    Kind kind = Kind::Null;

    union Storage {
        bool boolVal;
        double numVal;
        std::string strVal;
        std::vector<JsonValue> arrVal;
        std::vector<Member> objVal;

        Storage() noexcept : numVal(0.0) {}
        ~Storage() noexcept {}
    } storage_;

    JsonValue() noexcept : kind(Kind::Null) {}
    ~JsonValue() noexcept { destroy(); }
    JsonValue(const JsonValue& other);
    JsonValue& operator=(const JsonValue& other);
    JsonValue(JsonValue&& other) noexcept;
    JsonValue& operator=(JsonValue&& other) noexcept;

    bool isNull() const noexcept { return kind == Kind::Null; }
    bool isBool() const noexcept { return kind == Kind::Bool; }
    bool isNumber() const noexcept { return kind == Kind::Number; }
    bool isString() const noexcept { return kind == Kind::String; }
    bool isArray() const noexcept { return kind == Kind::Array; }
    bool isObject() const noexcept { return kind == Kind::Object; }

    bool asBool() const noexcept {
        return kind == Kind::Bool ? storage_.boolVal : false;
    }

    double asNumber() const noexcept {
        return kind == Kind::Number ? storage_.numVal : 0.0;
    }

    const std::string& asString() const noexcept {
        if (kind == Kind::String) return storage_.strVal;
        static const std::string kEmpty;
        return kEmpty;
    }

    std::string* asMutableString() noexcept {
        return kind == Kind::String ? &storage_.strVal : nullptr;
    }

    const std::vector<JsonValue>& asArray() const noexcept;
    const std::vector<Member>& asObject() const noexcept;
    std::vector<Member>* asMutableObject() noexcept;

    void setNull() noexcept {
        destroy();
        kind = Kind::Null;
    }

    void setBool(bool b) noexcept {
        destroy();
        kind = Kind::Bool;
        storage_.boolVal = b;
    }

    void setNumber(double v) noexcept {
        destroy();
        kind = Kind::Number;
        storage_.numVal = v;
    }

    std::string& setString() {
        if (kind == Kind::String) {
            storage_.strVal.clear();
            return storage_.strVal;
        }
        destroy();
        new (&storage_.strVal) std::string();
        kind = Kind::String;
        return storage_.strVal;
    }

    std::vector<JsonValue>& setArray();
    std::vector<Member>& setObject();

private:
    void destroy() noexcept;
};

struct JsonValue::Member {
    std::string first;
    JsonValue second;
};

inline const std::vector<JsonValue>& JsonValue::asArray() const noexcept {
    if (kind == Kind::Array) return storage_.arrVal;
    static const std::vector<JsonValue> kEmpty;
    return kEmpty;
}

inline const std::vector<JsonValue::Member>& JsonValue::asObject() const noexcept {
    if (kind == Kind::Object) return storage_.objVal;
    static const std::vector<Member> kEmpty;
    return kEmpty;
}

inline std::vector<JsonValue::Member>* JsonValue::asMutableObject() noexcept {
    return kind == Kind::Object ? &storage_.objVal : nullptr;
}

inline std::vector<JsonValue>& JsonValue::setArray() {
    if (kind == Kind::Array) {
        storage_.arrVal.clear();
        return storage_.arrVal;
    }
    destroy();
    new (&storage_.arrVal) std::vector<JsonValue>();
    kind = Kind::Array;
    return storage_.arrVal;
}

inline std::vector<JsonValue::Member>& JsonValue::setObject() {
    if (kind == Kind::Object) {
        storage_.objVal.clear();
        return storage_.objVal;
    }
    destroy();
    new (&storage_.objVal) std::vector<Member>();
    kind = Kind::Object;
    return storage_.objVal;
}

inline void JsonValue::destroy() noexcept {
    switch (kind) {
        case Kind::String:
            storage_.strVal.~basic_string();
            break;
        case Kind::Array:
            storage_.arrVal.~vector();
            break;
        case Kind::Object:
            storage_.objVal.~vector();
            break;
        case Kind::Null:
        case Kind::Bool:
        case Kind::Number:
            break;
    }
    kind = Kind::Null;
}

inline JsonValue::JsonValue(const JsonValue& other) : kind(Kind::Null) {
    switch (other.kind) {
        case Kind::Null:
            break;
        case Kind::Bool:
            storage_.boolVal = other.storage_.boolVal;
            kind = Kind::Bool;
            break;
        case Kind::Number:
            storage_.numVal = other.storage_.numVal;
            kind = Kind::Number;
            break;
        case Kind::String:
            new (&storage_.strVal) std::string(other.storage_.strVal);
            kind = Kind::String;
            break;
        case Kind::Array:
            new (&storage_.arrVal) std::vector<JsonValue>(other.storage_.arrVal);
            kind = Kind::Array;
            break;
        case Kind::Object:
            new (&storage_.objVal) std::vector<Member>(other.storage_.objVal);
            kind = Kind::Object;
            break;
    }
}

inline JsonValue& JsonValue::operator=(const JsonValue& other) {
    if (this == &other) return *this;
    JsonValue copy(other);
    *this = std::move(copy);
    return *this;
}

inline JsonValue::JsonValue(JsonValue&& other) noexcept : kind(Kind::Null) {
    switch (other.kind) {
        case Kind::Null:
            break;
        case Kind::Bool:
            storage_.boolVal = other.storage_.boolVal;
            kind = Kind::Bool;
            break;
        case Kind::Number:
            storage_.numVal = other.storage_.numVal;
            kind = Kind::Number;
            break;
        case Kind::String:
            new (&storage_.strVal) std::string(std::move(other.storage_.strVal));
            kind = Kind::String;
            break;
        case Kind::Array:
            new (&storage_.arrVal) std::vector<JsonValue>(std::move(other.storage_.arrVal));
            kind = Kind::Array;
            break;
        case Kind::Object:
            new (&storage_.objVal) std::vector<Member>(std::move(other.storage_.objVal));
            kind = Kind::Object;
            break;
    }
    other.destroy();
}

inline JsonValue& JsonValue::operator=(JsonValue&& other) noexcept {
    if (this == &other) return *this;
    destroy();
    switch (other.kind) {
        case Kind::Null:
            break;
        case Kind::Bool:
            storage_.boolVal = other.storage_.boolVal;
            kind = Kind::Bool;
            break;
        case Kind::Number:
            storage_.numVal = other.storage_.numVal;
            kind = Kind::Number;
            break;
        case Kind::String:
            new (&storage_.strVal) std::string(std::move(other.storage_.strVal));
            kind = Kind::String;
            break;
        case Kind::Array:
            new (&storage_.arrVal) std::vector<JsonValue>(std::move(other.storage_.arrVal));
            kind = Kind::Array;
            break;
        case Kind::Object:
            new (&storage_.objVal) std::vector<Member>(std::move(other.storage_.objVal));
            kind = Kind::Object;
            break;
    }
    other.destroy();
    return *this;
}

class JsonParser {
public:
    explicit JsonParser(std::string_view s) noexcept : s_(s) {}

    bool parseRootObject(JsonValue& out, std::string& err) {
        skipWs();
        if (!parseObject(out, err, 0)) return false;
        skipWs();
        if (pos_ != s_.size()) {
            err = "Trailing bytes after JSON object";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;

    static bool isDigit(char c) noexcept { return c >= '0' && c <= '9'; }

    char peek() const noexcept { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    bool consume(char c) noexcept {
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    void skipWs() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parseString(std::string& out, std::string& err) {
        if (!consume('"')) {
            err = "Expected '\"' for JSON string";
            return false;
        }
        out.clear();
        std::size_t spanStart = pos_;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                if (pos_ - 1 > spanStart) {
                    out.append(s_.data() + spanStart, (pos_ - 1) - spanStart);
                }
                return true;
            }
            if (c == '\\') {
                if (pos_ - 1 > spanStart) {
                    out.append(s_.data() + spanStart, (pos_ - 1) - spanStart);
                }
                if (pos_ >= s_.size()) {
                    err = "Unterminated JSON string escape";
                    return false;
                }
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            err = "Incomplete \\u escape in JSON string";
                            return false;
                        }
                        unsigned int code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned int>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned int>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned int>(h - 'A' + 10);
                            else {
                                err = "Invalid hex digit in \\u escape";
                                return false;
                            }
                        }
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default:
                        err = "Unknown JSON escape sequence";
                        return false;
                }
                spanStart = pos_;
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    // Own keys and store offsets so vector growth cannot invalidate the index.
    // A duplicate overwrites the value at its original position.
    static JsonValue* indexedMember(std::vector<JsonValue::Member>& obj,
                                    std::unordered_map<std::string, std::size_t>& positions,
                                    const std::string& key) {
        if (positions.empty()) {
            positions.reserve(2 * obj.size());
            for (std::size_t i = 0; i < obj.size(); ++i) {
                positions.emplace(obj[i].first, i);
            }
        }
        const auto [it, inserted] = positions.try_emplace(key, obj.size());
        return inserted ? nullptr : &obj[it->second].second;
    }

    bool parseObject(JsonValue& out, std::string& err, int depth) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        if (!consume('{')) {
            err = "Expected '{' in JSON object";
            return false;
        }
        auto& obj = out.setObject();
        skipWs();
        if (consume('}')) return true;
        obj.reserve(4);
        // Most requests have a handful of fields. Index only wide objects
        // (e.g. parameter overrides), where repeated scans become quadratic.
        constexpr std::size_t kIndexThreshold = 32;
        std::unordered_map<std::string, std::size_t> positions;
        std::string key;
        while (true) {
            skipWs();
            if (!parseString(key, err)) return false;
            skipWs();
            if (!consume(':')) {
                err = "Expected ':' after JSON key '" + key + "'";
                return false;
            }
            skipWs();
            JsonValue* target = nullptr;
            if (obj.size() < kIndexThreshold) {
                for (auto& kv : obj) {
                    if (kv.first == key) {
                        target = &kv.second;
                        break;
                    }
                }
            } else {
                target = indexedMember(obj, positions, key);
            }
            if (!target) {
                obj.push_back(JsonValue::Member{std::move(key), JsonValue{}});
                target = &obj.back().second;
            }
            if (!parseValue(*target, err, depth + 1)) return false;
            skipWs();
            if (consume(',')) continue;
            if (consume('}')) break;
            err = "Expected ',' or '}' in JSON object";
            return false;
        }
        return true;
    }

    bool parseArray(JsonValue& out, std::string& err, int depth) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        if (!consume('[')) {
            err = "Expected '[' in JSON array";
            return false;
        }
        auto& arr = out.setArray();
        skipWs();
        if (consume(']')) return true;
        arr.reserve(4);
        while (true) {
            skipWs();
            arr.emplace_back();
            if (!parseValue(arr.back(), err, depth + 1)) return false;
            skipWs();
            if (consume(',')) continue;
            if (consume(']')) break;
            err = "Expected ',' or ']' in JSON array";
            return false;
        }
        return true;
    }

    bool parseValue(JsonValue& out, std::string& err, int depth) {
        skipWs();
        const char c = peek();
        if (c == '{') return parseObject(out, err, depth);
        if (c == '[') return parseArray(out, err, depth);
        if (c == '"') {
            return parseString(out.setString(), err);
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.setBool(true);
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.setBool(false);
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.setNull();
            return true;
        }
        if (c == '-' || isDigit(c)) {
            const std::size_t start = pos_;
            if (s_[pos_] == '-') ++pos_;
            while (pos_ < s_.size() && isDigit(s_[pos_])) ++pos_;
            if (pos_ < s_.size() && s_[pos_] == '.') {
                ++pos_;
                while (pos_ < s_.size() && isDigit(s_[pos_])) ++pos_;
            }
            if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                ++pos_;
                if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                while (pos_ < s_.size() && isDigit(s_[pos_])) ++pos_;
            }
            const std::size_t tokLen = pos_ - start;
            const char* tokBegin = s_.data() + start;
            const char* tokEnd = tokBegin + tokLen;
            double v = 0.0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
            {
                auto [ptr, ec] = std::from_chars(tokBegin, tokEnd, v);
                if (ec == std::errc{} && ptr == tokEnd) {
                    out.setNumber(v);
                    return true;
                }
            }
#endif
            char stackBuf[64];
            std::string heapBuf;
            const char* cstr = nullptr;
            if (tokLen < sizeof(stackBuf)) {
                std::memcpy(stackBuf, tokBegin, tokLen);
                stackBuf[tokLen] = '\0';
                cstr = stackBuf;
            } else {
                heapBuf.assign(tokBegin, tokLen);
                cstr = heapBuf.c_str();
            }
            char* endPtr = nullptr;
            v = std::strtod(cstr, &endPtr);
            if (!endPtr || static_cast<std::size_t>(endPtr - cstr) != tokLen) {
                err = "Invalid JSON number: " + std::string(tokBegin, tokLen);
                return false;
            }
            out.setNumber(v);
            return true;
        }
        err = "Unsupported or invalid JSON value";
        return false;
    }

    std::string_view s_;
    std::size_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// Zero-allocation string_view field lookup helpers
// ---------------------------------------------------------------------------

inline const JsonValue* getField(const JsonValue& obj, std::string_view key) noexcept {
    if (!obj.isObject()) return nullptr;
    for (const auto& kv : obj.asObject()) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline JsonValue* getField(JsonValue& obj, std::string_view key) noexcept {
    auto* members = obj.asMutableObject();
    if (!members) return nullptr;
    for (auto& kv : *members) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline const std::string* getOptionalStringPtr(const JsonValue& obj, std::string_view key) noexcept {
    const JsonValue* v = getField(obj, key);
    if (!v || !v->isString()) return nullptr;
    return &v->asString();
}

inline std::string* getMutableStringPtr(JsonValue& obj, std::string_view key) noexcept {
    JsonValue* v = getField(obj, key);
    return v ? v->asMutableString() : nullptr;
}

inline bool getOptionalString(const JsonValue& obj, std::string_view key, std::string& out) {
    const std::string* s = getOptionalStringPtr(obj, key);
    if (!s) return false;
    out = *s;
    return true;
}

inline bool getOptionalNumber(const JsonValue& obj, std::string_view key, double& out) noexcept {
    const JsonValue* v = getField(obj, key);
    if (!v || !v->isNumber()) return false;
    out = v->asNumber();
    return true;
}

inline bool getOptionalFiniteNumber(const JsonValue& obj, std::string_view key, double& out) noexcept {
    const JsonValue* v = getField(obj, key);
    if (!v || !v->isNumber() || !std::isfinite(v->asNumber())) return false;
    out = v->asNumber();
    return true;
}

inline bool getOptionalBool(const JsonValue& obj, std::string_view key, bool& out) noexcept {
    const JsonValue* v = getField(obj, key);
    if (!v || !v->isBool()) return false;
    out = v->asBool();
    return true;
}

inline std::vector<std::string> getOptionalStringArray(const JsonValue& obj, std::string_view key) {
    std::vector<std::string> out;
    const JsonValue* v = getField(obj, key);
    if (!v || !v->isArray()) return out;
    const auto& arr = v->asArray();
    out.reserve(arr.size());
    for (const auto& elem : arr) {
        if (elem.isString()) out.push_back(elem.asString());
    }
    return out;
}

inline std::vector<double> getOptionalNumberArray(const JsonValue& obj, std::string_view key) {
    std::vector<double> out;
    const JsonValue* v = getField(obj, key);
    if (!v || !v->isArray()) return out;
    const auto& arr = v->asArray();
    out.reserve(arr.size());
    for (const auto& elem : arr) {
        if (!elem.isNumber() || !std::isfinite(elem.asNumber())) {
            throw std::runtime_error("Expected array of finite numbers for '" + std::string(key) + "'");
        }
        out.push_back(elem.asNumber());
    }
    return out;
}

}  // namespace bng::host
