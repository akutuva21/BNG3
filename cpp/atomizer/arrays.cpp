#include "atomizer/arrays.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <functional>

namespace bng::atomizer {

namespace {

constexpr std::string_view kMathmlNs = "http://www.w3.org/1998/Math/MathML";
constexpr std::size_t kMaxBigUIntLimbs = 2000;

// ---------------------------------------------------------------------------
// String & ASCII helpers (zero std::regex)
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

bool is_digits(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

// Match ^https?://www\.sbml\.org/sbml/level3/version\d+/arrays/version(\d+)$
std::optional<int> parse_arrays_namespace_version(std::string_view uri) {
    if (uri.empty()) return std::nullopt;
    std::string low = ascii_lower(uri);
    std::string_view sv(low);
    if (sv.rfind("https://", 0) == 0) {
        sv.remove_prefix(8);
    } else if (sv.rfind("http://", 0) == 0) {
        sv.remove_prefix(7);
    } else {
        return std::nullopt;
    }
    constexpr std::string_view kPrefix = "www.sbml.org/sbml/level3/version";
    if (sv.rfind(kPrefix, 0) != 0) return std::nullopt;
    sv.remove_prefix(kPrefix.size());

    std::size_t slash1 = sv.find('/');
    if (slash1 == std::string_view::npos || !is_digits(sv.substr(0, slash1))) {
        return std::nullopt;
    }
    sv.remove_prefix(slash1 + 1);

    constexpr std::string_view kArraysMid = "arrays/version";
    if (sv.rfind(kArraysMid, 0) != 0) return std::nullopt;
    sv.remove_prefix(kArraysMid.size());
    if (!is_digits(sv)) return std::nullopt;

    long long ver = 0;
    for (char c : sv) {
        ver = ver * 10 + (c - '0');
        if (ver > 1000000) return 1000000;
    }
    return static_cast<int>(ver);
}

bool is_arrays_namespace(std::string_view uri) {
    return parse_arrays_namespace_version(uri).has_value();
}

// Match ^https?://www\.sbml\.org/sbml/level3/version\d+/core$
bool is_core_l3_namespace(std::string_view uri) {
    if (uri.empty()) return false;
    std::string low = ascii_lower(uri);
    std::string_view sv(low);
    if (sv.rfind("https://", 0) == 0) {
        sv.remove_prefix(8);
    } else if (sv.rfind("http://", 0) == 0) {
        sv.remove_prefix(7);
    } else {
        return false;
    }
    constexpr std::string_view kPrefix = "www.sbml.org/sbml/level3/version";
    if (sv.rfind(kPrefix, 0) != 0) return false;
    sv.remove_prefix(kPrefix.size());
    std::size_t slash = sv.find('/');
    if (slash == std::string_view::npos || !is_digits(sv.substr(0, slash))) {
        return false;
    }
    return sv.substr(slash) == "/core";
}

// ---------------------------------------------------------------------------
// Exact arbitrary-precision BigUInt / BigInt / BigFraction (matching Python Fraction)
// ---------------------------------------------------------------------------

class BigUInt {
public:
    static constexpr uint32_t kBase = 1000000000U; // 10^9

    BigUInt() = default;
    explicit BigUInt(uint64_t v) {
        while (v > 0) {
            limbs_.push_back(static_cast<uint32_t>(v % kBase));
            v /= kBase;
        }
    }

    static BigUInt from_dec_digits(std::string_view digits) {
        BigUInt res;
        for (char c : digits) {
            res.mul_small_add(10U, static_cast<uint32_t>(c - '0'));
        }
        res.trim();
        return res;
    }

    bool is_zero() const noexcept { return limbs_.empty(); }
    bool is_one() const noexcept { return limbs_.size() == 1 && limbs_[0] == 1; }
    std::size_t num_limbs() const noexcept { return limbs_.size(); }

    std::optional<uint64_t> to_uint64() const noexcept {
        if (limbs_.empty()) return 0ULL;
        if (limbs_.size() > 3) return std::nullopt;
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        uint64_t acc = 0;
        for (std::size_t i = limbs_.size(); i-- > 0;) {
            if (acc > (kMax - limbs_[i]) / kBase) return std::nullopt;
            acc = acc * kBase + limbs_[i];
        }
        return acc;
    }

    double to_double() const noexcept {
        double acc = 0.0;
        for (std::size_t i = limbs_.size(); i-- > 0;) {
            acc = acc * static_cast<double>(kBase) + static_cast<double>(limbs_[i]);
        }
        return acc;
    }

    static int cmp(const BigUInt& a, const BigUInt& b) noexcept {
        if (a.limbs_.size() != b.limbs_.size()) {
            return a.limbs_.size() < b.limbs_.size() ? -1 : 1;
        }
        for (std::size_t i = a.limbs_.size(); i-- > 0;) {
            if (a.limbs_[i] != b.limbs_[i]) {
                return a.limbs_[i] < b.limbs_[i] ? -1 : 1;
            }
        }
        return 0;
    }

    static BigUInt add(const BigUInt& a, const BigUInt& b) {
        BigUInt res;
        std::size_t n = std::max(a.limbs_.size(), b.limbs_.size());
        res.limbs_.resize(n, 0);
        uint64_t carry = 0;
        for (std::size_t i = 0; i < n; ++i) {
            uint64_t sum = carry;
            if (i < a.limbs_.size()) sum += a.limbs_[i];
            if (i < b.limbs_.size()) sum += b.limbs_[i];
            res.limbs_[i] = static_cast<uint32_t>(sum % kBase);
            carry = sum / kBase;
        }
        if (carry > 0) res.limbs_.push_back(static_cast<uint32_t>(carry));
        return res;
    }

    // Precondition: a >= b
    static BigUInt sub(const BigUInt& a, const BigUInt& b) {
        BigUInt res;
        res.limbs_.resize(a.limbs_.size(), 0);
        int64_t borrow = 0;
        for (std::size_t i = 0; i < a.limbs_.size(); ++i) {
            int64_t diff = static_cast<int64_t>(a.limbs_[i]) - borrow;
            if (i < b.limbs_.size()) diff -= static_cast<int64_t>(b.limbs_[i]);
            if (diff < 0) {
                diff += static_cast<int64_t>(kBase);
                borrow = 1;
            } else {
                borrow = 0;
            }
            res.limbs_[i] = static_cast<uint32_t>(diff);
        }
        res.trim();
        return res;
    }

    static BigUInt mul(const BigUInt& a, const BigUInt& b) {
        if (a.is_zero() || b.is_zero()) return BigUInt();
        if (a.limbs_.size() + b.limbs_.size() > kMaxBigUIntLimbs) {
            throw ArraysFlatteningError("Numeric magnitude overflow in static array expression.");
        }
        BigUInt res;
        res.limbs_.assign(a.limbs_.size() + b.limbs_.size(), 0);
        for (std::size_t i = 0; i < a.limbs_.size(); ++i) {
            uint64_t carry = 0;
            uint64_t ai = a.limbs_[i];
            for (std::size_t j = 0; j < b.limbs_.size(); ++j) {
                uint64_t cur = res.limbs_[i + j] + ai * b.limbs_[j] + carry;
                res.limbs_[i + j] = static_cast<uint32_t>(cur % kBase);
                carry = cur / kBase;
            }
            if (carry > 0) {
                res.limbs_[i + b.limbs_.size()] += static_cast<uint32_t>(carry);
            }
        }
        res.trim();
        return res;
    }

    static std::pair<BigUInt, BigUInt> divmod(const BigUInt& a, const BigUInt& b) {
        if (b.is_zero()) {
            throw ArraysFlatteningError("Division by zero in static array expression.");
        }
        int c = cmp(a, b);
        if (c < 0) return {BigUInt(), a};
        if (c == 0) return {BigUInt(1), BigUInt()};
        if (b.limbs_.size() == 1) {
            uint64_t d = b.limbs_[0];
            BigUInt q;
            q.limbs_.resize(a.limbs_.size(), 0);
            uint64_t rem = 0;
            for (std::size_t i = a.limbs_.size(); i-- > 0;) {
                uint64_t cur = rem * kBase + a.limbs_[i];
                q.limbs_[i] = static_cast<uint32_t>(cur / d);
                rem = cur % d;
            }
            q.trim();
            return {std::move(q), BigUInt(rem)};
        }

        // Base-10^9 Knuth-style / binary search per limb
        BigUInt q;
        q.limbs_.assign(a.limbs_.size(), 0);
        BigUInt rem;
        for (std::size_t i = a.limbs_.size(); i-- > 0;) {
            rem.mul_small_add(kBase, a.limbs_[i]);
            if (cmp(rem, b) < 0) {
                q.limbs_[i] = 0;
                continue;
            }
            // Binary search quotient digit in [1, kBase - 1]
            uint32_t lo = 1;
            uint32_t hi = kBase - 1;
            uint32_t best = 0;
            while (lo <= hi) {
                uint32_t mid = lo + (hi - lo) / 2;
                BigUInt prod = mul_small(b, mid);
                int mc = cmp(prod, rem);
                if (mc <= 0) {
                    best = mid;
                    lo = mid + 1;
                } else {
                    if (mid == 0) break;
                    hi = mid - 1;
                }
            }
            q.limbs_[i] = best;
            if (best > 0) {
                rem = sub(rem, mul_small(b, best));
            }
        }
        q.trim();
        rem.trim();
        return {std::move(q), std::move(rem)};
    }

    static BigUInt gcd(BigUInt a, BigUInt b) {
        while (!b.is_zero()) {
            auto [q, r] = divmod(a, b);
            (void)q;
            a = std::move(b);
            b = std::move(r);
        }
        return a;
    }

    static BigUInt pow10(uint32_t exp) {
        BigUInt res(1);
        BigUInt base(10);
        while (exp > 0) {
            if (exp & 1U) res = mul(res, base);
            exp >>= 1U;
            if (exp > 0) base = mul(base, base);
        }
        return res;
    }

    static BigUInt pow_u(BigUInt base, uint32_t exp) {
        BigUInt res(1);
        while (exp > 0) {
            if (exp & 1U) res = mul(res, base);
            exp >>= 1U;
            if (exp > 0) base = mul(base, base);
        }
        return res;
    }

private:
    std::vector<uint32_t> limbs_;

    void trim() noexcept {
        while (!limbs_.empty() && limbs_.back() == 0) {
            limbs_.pop_back();
        }
    }

    void mul_small_add(uint32_t m, uint32_t addend) {
        uint64_t carry = addend;
        for (std::size_t i = 0; i < limbs_.size(); ++i) {
            uint64_t cur = static_cast<uint64_t>(limbs_[i]) * m + carry;
            limbs_[i] = static_cast<uint32_t>(cur % kBase);
            carry = cur / kBase;
        }
        while (carry > 0) {
            limbs_.push_back(static_cast<uint32_t>(carry % kBase));
            carry /= kBase;
        }
        trim();
    }

    static BigUInt mul_small(const BigUInt& a, uint32_t m) {
        if (a.is_zero() || m == 0) return BigUInt();
        BigUInt res;
        res.limbs_.resize(a.limbs_.size(), 0);
        uint64_t carry = 0;
        for (std::size_t i = 0; i < a.limbs_.size(); ++i) {
            uint64_t cur = static_cast<uint64_t>(a.limbs_[i]) * m + carry;
            res.limbs_[i] = static_cast<uint32_t>(cur % kBase);
            carry = cur / kBase;
        }
        if (carry > 0) res.limbs_.push_back(static_cast<uint32_t>(carry));
        return res;
    }
};

class BigInt {
public:
    BigInt() = default;
    explicit BigInt(int64_t v) {
        if (v < 0) {
            neg_ = true;
            uint64_t uv = static_cast<uint64_t>(-(v + 1)) + 1ULL;
            mag_ = BigUInt(uv);
        } else if (v > 0) {
            mag_ = BigUInt(static_cast<uint64_t>(v));
        }
    }
    BigInt(bool neg, BigUInt mag) : neg_(neg && !mag.is_zero()), mag_(std::move(mag)) {}

    bool is_zero() const noexcept { return mag_.is_zero(); }
    bool is_neg() const noexcept { return neg_; }
    const BigUInt& mag() const noexcept { return mag_; }

    static std::optional<BigInt> try_from_integer_string(std::string_view s) {
        std::string t = trim_copy(s);
        if (t.empty()) return std::nullopt;
        bool neg = false;
        std::size_t pos = 0;
        if (t[pos] == '+' || t[pos] == '-') {
            neg = (t[pos] == '-');
            ++pos;
        }
        if (pos >= t.size()) return std::nullopt;
        std::string_view digits = std::string_view(t).substr(pos);
        if (!is_digits(digits)) return std::nullopt;
        return BigInt(neg, BigUInt::from_dec_digits(digits));
    }

    std::optional<int64_t> to_int64() const noexcept {
        auto u = mag_.to_uint64();
        if (!u.has_value()) return std::nullopt;
        if (!neg_) {
            if (*u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return std::nullopt;
            }
            return static_cast<int64_t>(*u);
        }
        constexpr uint64_t kMinAbs = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
        if (*u > kMinAbs) return std::nullopt;
        if (*u == kMinAbs) return std::numeric_limits<int64_t>::min();
        return -static_cast<int64_t>(*u);
    }

    double to_double() const noexcept {
        double d = mag_.to_double();
        return neg_ ? -d : d;
    }

    BigInt operator-() const { return BigInt(!neg_, mag_); }
    BigInt abs() const { return BigInt(false, mag_); }

    static int cmp(const BigInt& a, const BigInt& b) noexcept {
        if (a.neg_ != b.neg_) return a.neg_ ? -1 : 1;
        int mc = BigUInt::cmp(a.mag_, b.mag_);
        return a.neg_ ? -mc : mc;
    }

    BigInt operator+(const BigInt& o) const {
        if (neg_ == o.neg_) {
            return BigInt(neg_, BigUInt::add(mag_, o.mag_));
        }
        int c = BigUInt::cmp(mag_, o.mag_);
        if (c == 0) return BigInt();
        if (c > 0) return BigInt(neg_, BigUInt::sub(mag_, o.mag_));
        return BigInt(o.neg_, BigUInt::sub(o.mag_, mag_));
    }

    BigInt operator-(const BigInt& o) const { return *this + (-o); }

    BigInt operator*(const BigInt& o) const {
        return BigInt(neg_ != o.neg_, BigUInt::mul(mag_, o.mag_));
    }

private:
    bool neg_ = false;
    BigUInt mag_;
};

class BigFraction {
public:
    BigFraction() : num_(0), den_(1) {}
    explicit BigFraction(int64_t n) : num_(n), den_(1) {}
    BigFraction(BigInt n, BigUInt d) : num_(std::move(n)), den_(std::move(d)) {
        normalize();
    }

    static std::optional<BigFraction> try_from_decimal_string(std::string_view raw) {
        std::string t = trim_copy(raw);
        if (t.empty()) return std::nullopt;

        // Check IEEE-754 finiteness matching Python float(text) + math.isfinite
        {
            errno = 0;
            char* endptr = nullptr;
            double fval = std::strtod(t.c_str(), &endptr);
            if (endptr != t.c_str() + t.size() || !std::isfinite(fval)) {
                return std::nullopt;
            }
        }

        std::size_t pos = 0;
        bool neg = false;
        if (t[pos] == '+' || t[pos] == '-') {
            neg = (t[pos] == '-');
            ++pos;
        }
        std::string digits;
        digits.reserve(t.size());
        bool seen_digit = false;
        bool seen_dot = false;
        int64_t frac_digits = 0;

        while (pos < t.size()) {
            char c = t[pos];
            if (std::isdigit(static_cast<unsigned char>(c))) {
                seen_digit = true;
                digits.push_back(c);
                if (seen_dot) ++frac_digits;
                ++pos;
            } else if (c == '.' && !seen_dot) {
                seen_dot = true;
                ++pos;
            } else {
                break;
            }
        }
        if (!seen_digit) return std::nullopt;

        int64_t exp = 0;
        if (pos < t.size() && (t[pos] == 'e' || t[pos] == 'E')) {
            ++pos;
            bool exp_neg = false;
            if (pos < t.size() && (t[pos] == '+' || t[pos] == '-')) {
                exp_neg = (t[pos] == '-');
                ++pos;
            }
            if (pos >= t.size() || !is_digits(std::string_view(t).substr(pos))) {
                return std::nullopt;
            }
            for (std::size_t i = pos; i < t.size(); ++i) {
                exp = exp * 10 + (t[i] - '0');
                if (exp > 10000) return std::nullopt;
            }
            if (exp_neg) exp = -exp;
        } else if (pos != t.size()) {
            return std::nullopt;
        }

        int64_t net_exp = exp - frac_digits;
        if (net_exp < -10000 || net_exp > 10000) return std::nullopt;

        BigInt mant(neg, BigUInt::from_dec_digits(digits));
        if (mant.is_zero()) return BigFraction(0);
        if (net_exp >= 0) {
            BigUInt scale = BigUInt::pow10(static_cast<uint32_t>(net_exp));
            return BigFraction(mant * BigInt(false, scale), BigUInt(1));
        }
        BigUInt denom = BigUInt::pow10(static_cast<uint32_t>(-net_exp));
        return BigFraction(std::move(mant), std::move(denom));
    }

    bool is_zero() const noexcept { return num_.is_zero(); }
    bool is_integer() const noexcept { return den_.is_one(); }
    const BigInt& num() const noexcept { return num_; }
    const BigUInt& den() const noexcept { return den_; }

    std::optional<int64_t> to_int64() const noexcept {
        if (!is_integer()) return std::nullopt;
        return num_.to_int64();
    }

    double to_double() const noexcept {
        return num_.to_double() / den_.to_double();
    }

    BigFraction operator-() const { return BigFraction(-num_, den_); }
    BigFraction abs() const { return BigFraction(num_.abs(), den_); }

    BigFraction operator+(const BigFraction& o) const {
        return BigFraction(num_ * BigInt(false, o.den_) + o.num_ * BigInt(false, den_),
                           BigUInt::mul(den_, o.den_));
    }

    BigFraction operator-(const BigFraction& o) const {
        return BigFraction(num_ * BigInt(false, o.den_) - o.num_ * BigInt(false, den_),
                           BigUInt::mul(den_, o.den_));
    }

    BigFraction operator*(const BigFraction& o) const {
        return BigFraction(num_ * o.num_, BigUInt::mul(den_, o.den_));
    }

    BigFraction operator/(const BigFraction& o) const {
        if (o.is_zero()) {
            throw ArraysFlatteningError("Division by zero in static array expression.");
        }
        bool res_neg = num_.is_neg() != o.num_.is_neg();
        BigInt n(res_neg, BigUInt::mul(num_.mag(), o.den_));
        BigUInt d = BigUInt::mul(den_, o.num_.mag());
        return BigFraction(std::move(n), std::move(d));
    }

    BigFraction trunc_div(const BigFraction& o) const {
        BigFraction ratio = *this / o;
        auto [q, r] = BigUInt::divmod(ratio.num_.mag(), ratio.den_);
        (void)r;
        return BigFraction(BigInt(ratio.num_.is_neg(), std::move(q)), BigUInt(1));
    }

    BigFraction floor_val() const {
        auto [q, r] = BigUInt::divmod(num_.mag(), den_);
        if (!num_.is_neg() || r.is_zero()) {
            return BigFraction(BigInt(num_.is_neg(), std::move(q)), BigUInt(1));
        }
        return BigFraction(BigInt(true, BigUInt::add(q, BigUInt(1))), BigUInt(1));
    }

    BigFraction ceil_val() const {
        auto [q, r] = BigUInt::divmod(num_.mag(), den_);
        if (num_.is_neg() || r.is_zero()) {
            return BigFraction(BigInt(num_.is_neg(), std::move(q)), BigUInt(1));
        }
        return BigFraction(BigInt(false, BigUInt::add(q, BigUInt(1))), BigUInt(1));
    }

    BigFraction pow_int(int64_t exp) const {
        if (exp == 0) return BigFraction(1);
        if (exp < 0 && is_zero()) {
            throw ArraysFlatteningError("Zero to negative power in static array math.");
        }
        uint32_t e = static_cast<uint32_t>(exp < 0 ? -exp : exp);
        BigUInt n = BigUInt::pow_u(num_.mag(), e);
        BigUInt d = BigUInt::pow_u(den_, e);
        bool neg = num_.is_neg() && (e % 2U == 1U);
        if (exp < 0) {
            return BigFraction(BigInt(neg, std::move(d)), std::move(n));
        }
        return BigFraction(BigInt(neg, std::move(n)), std::move(d));
    }

    static int cmp(const BigFraction& a, const BigFraction& b) {
        if (a.num_.is_neg() != b.num_.is_neg()) {
            return a.num_.is_neg() ? -1 : 1;
        }
        if (a.den_.is_one() && b.den_.is_one()) {
            return BigInt::cmp(a.num_, b.num_);
        }
        BigInt lhs = a.num_ * BigInt(false, b.den_);
        BigInt rhs = b.num_ * BigInt(false, a.den_);
        return BigInt::cmp(lhs, rhs);
    }

    bool operator==(const BigFraction& o) const { return cmp(*this, o) == 0; }
    bool operator!=(const BigFraction& o) const { return cmp(*this, o) != 0; }
    bool operator<(const BigFraction& o) const { return cmp(*this, o) < 0; }
    bool operator<=(const BigFraction& o) const { return cmp(*this, o) <= 0; }
    bool operator>(const BigFraction& o) const { return cmp(*this, o) > 0; }
    bool operator>=(const BigFraction& o) const { return cmp(*this, o) >= 0; }

private:
    BigInt num_;
    BigUInt den_{1};

    void normalize() {
        if (den_.is_zero()) {
            throw ArraysFlatteningError("Division by zero in static array expression.");
        }
        if (num_.is_zero()) {
            num_ = BigInt(0);
            den_ = BigUInt(1);
            return;
        }
        if (den_.is_one()) return;
        BigUInt g = BigUInt::gcd(num_.mag(), den_);
        if (!g.is_one()) {
            auto [nq, nr] = BigUInt::divmod(num_.mag(), g);
            auto [dq, dr] = BigUInt::divmod(den_, g);
            (void)nr;
            (void)dr;
            num_ = BigInt(num_.is_neg(), std::move(nq));
            den_ = std::move(dq);
        }
    }
};

std::string format_double_g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Mutable DOM representation built from TinyXML
// ---------------------------------------------------------------------------

struct DomAttr {
    std::string ns_uri;
    std::string prefix;
    std::string local;
    std::string value;
};

struct DomNode {
    enum class Kind { Element, Text };

    Kind kind = Kind::Element;
    std::string ns_uri;
    std::string prefix;
    std::string local;
    std::string text;
    std::vector<DomAttr> attrs;
    std::vector<std::pair<std::string, std::string>> xmlns_decls; // (prefix, uri)
    std::vector<DomNode> children;

    bool is_element() const noexcept { return kind == Kind::Element; }
    bool is_text() const noexcept { return kind == Kind::Text; }

    std::optional<std::string> get_core_attr(std::string_view local_name) const {
        for (const auto& a : attrs) {
            if (a.ns_uri.empty() && a.local == local_name) return a.value;
        }
        return std::nullopt;
    }

    std::optional<std::string> get_arrays_attr(std::string_view arrays_ns,
                                               std::string_view local_name) const {
        for (const auto& a : attrs) {
            if (a.ns_uri == arrays_ns && a.local == local_name) return a.value;
        }
        return std::nullopt;
    }

    void set_core_attr(std::string local_name, std::string value) {
        for (auto& a : attrs) {
            if (a.ns_uri.empty() && a.local == local_name) {
                a.value = std::move(value);
                return;
            }
        }
        attrs.push_back(DomAttr{{}, {}, std::move(local_name), std::move(value)});
    }

    std::string all_text() const {
        if (kind == Kind::Text) return text;
        std::string out;
        for (const auto& ch : children) {
            out += ch.all_text();
        }
        return out;
    }

    std::vector<const DomNode*> elem_children() const {
        std::vector<const DomNode*> out;
        for (const auto& ch : children) {
            if (ch.is_element()) out.push_back(&ch);
        }
        return out;
    }

    std::vector<DomNode*> elem_children_mut() {
        std::vector<DomNode*> out;
        for (auto& ch : children) {
            if (ch.is_element()) out.push_back(&ch);
        }
        return out;
    }

    const DomNode* first_elem_child(std::string_view local_name = {}) const {
        for (const auto& ch : children) {
            if (!ch.is_element()) continue;
            if (local_name.empty() || ch.local == local_name) return &ch;
        }
        return nullptr;
    }

    DomNode* first_elem_child_mut(std::string_view local_name = {}) {
        for (auto& ch : children) {
            if (!ch.is_element()) continue;
            if (local_name.empty() || ch.local == local_name) return &ch;
        }
        return nullptr;
    }

    void replace_elem_children(std::vector<DomNode> new_elems) {
        std::vector<DomNode> kept;
        kept.reserve(new_elems.size() + 2);
        for (auto& ch : children) {
            if (!ch.is_element()) {
                kept.push_back(std::move(ch));
            }
        }
        for (auto& e : new_elems) {
            kept.push_back(std::move(e));
        }
        children = std::move(kept);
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
    if (!node.ns_uri.empty()) {
        if (node.prefix.empty()) {
            if (next_default != node.ns_uri) {
                next_default = node.ns_uri;
                bool already = false;
                for (auto& kv : emit_xmlns) {
                    if (kv.first.empty()) {
                        kv.second = node.ns_uri;
                        already = true;
                        break;
                    }
                }
                if (!already) emit_xmlns.emplace_back("", node.ns_uri);
            }
        } else {
            auto it = next_prefixes.find(node.prefix);
            if (it == next_prefixes.end() || it->second != node.ns_uri) {
                next_prefixes[node.prefix] = node.ns_uri;
                bool already = false;
                for (auto& kv : emit_xmlns) {
                    if (kv.first == node.prefix) {
                        kv.second = node.ns_uri;
                        already = true;
                        break;
                    }
                }
                if (!already) emit_xmlns.emplace_back(node.prefix, node.ns_uri);
            }
        }
    }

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
// SBML Arrays data structures & validation tables
// ---------------------------------------------------------------------------

struct DimensionSpec {
    std::optional<std::string> id;
    std::string size_ref;
    std::size_t array_dimension = 0;
    std::size_t size = 0;
};

struct IndexSpec {
    std::string referenced_attribute;
    std::size_t array_dimension = 0;
    DomNode math;
};

struct FunctionDefSpec {
    std::vector<std::string> params;
    DomNode body;
};

using Shape = std::vector<std::size_t>;
using Coords = std::vector<std::size_t>;

struct StaticVal;
using StaticValList = std::vector<StaticVal>;

struct StaticVal {
    std::variant<std::monostate, BigFraction, bool, StaticValList> data;

    bool is_none() const noexcept { return std::holds_alternative<std::monostate>(data); }
    bool is_num() const noexcept { return std::holds_alternative<BigFraction>(data); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
    bool is_list() const noexcept { return std::holds_alternative<StaticValList>(data); }

    const BigFraction& as_num() const { return std::get<BigFraction>(data); }
    bool as_bool() const { return std::get<bool>(data); }
    const StaticValList& as_list() const { return std::get<StaticValList>(data); }
    StaticValList& as_list_mut() { return std::get<StaticValList>(data); }
};

struct MathFlattenVal;
using MathFlattenList = std::vector<MathFlattenVal>;

struct MathFlattenVal {
    std::variant<DomNode, MathFlattenList> data;

    bool is_elem() const noexcept { return std::holds_alternative<DomNode>(data); }
    bool is_list() const noexcept { return std::holds_alternative<MathFlattenList>(data); }

    const DomNode& as_elem() const { return std::get<DomNode>(data); }
    DomNode& as_elem_mut() { return std::get<DomNode>(data); }
    const MathFlattenList& as_list() const { return std::get<MathFlattenList>(data); }
    MathFlattenList& as_list_mut() { return std::get<MathFlattenList>(data); }
};

const std::unordered_set<std::string>& dimensionable_elements() {
    static const std::unordered_set<std::string> kSet = {
        "compartment",
        "species",
        "parameter",
        "initialAssignment",
        "assignmentRule",
        "rateRule",
        "algebraicRule",
        "reaction",
        "speciesReference",
        "modifierSpeciesReference",
        "localParameter",
        "event",
        "eventAssignment",
        "constraint",
    };
    return kSet;
}

const std::unordered_set<std::string>& indexable_attributes_for(std::string_view elem_local) {
    static const std::unordered_map<std::string, std::unordered_set<std::string>> kMap = {
        {"species", {"compartment", "conversionFactor"}},
        {"initialAssignment", {"symbol"}},
        {"assignmentRule", {"variable"}},
        {"rateRule", {"variable"}},
        {"reaction", {"compartment"}},
        {"speciesReference", {"species"}},
        {"modifierSpeciesReference", {"species"}},
        {"eventAssignment", {"variable"}},
    };
    static const std::unordered_set<std::string> kEmpty;
    auto it = kMap.find(std::string(elem_local));
    return it != kMap.end() ? it->second : kEmpty;
}

bool is_allowed_dimension_attr(std::string_view local) noexcept {
    return local == "id" || local == "name" || local == "size" || local == "arrayDimension";
}

bool is_allowed_index_attr(std::string_view local) noexcept {
    return local == "referencedAttribute" || local == "arrayDimension";
}

std::string definition_url_tail(std::string_view url) {
    std::string low = ascii_lower(trim_copy(url));
    while (!low.empty() && low.back() == '/') {
        low.pop_back();
    }
    if (low.empty()) return {};
    std::size_t slash = low.rfind('/');
    return slash == std::string::npos ? low : low.substr(slash + 1);
}

bool is_selector_operator(const DomNode& node) {
    std::string local = ascii_lower(node.local);
    if (local == "selector") return true;
    if (local == "csymbol") {
        std::string text = ascii_lower(trim_copy(node.all_text()));
        std::string tail = definition_url_tail(node.get_core_attr("definitionURL").value_or(""));
        return text == "selector" || tail == "selector";
    }
    return false;
}

std::optional<std::string> sum_or_product_kind(const DomNode& node) {
    std::string local = ascii_lower(node.local);
    if (local == "sum" || local == "product") return local;
    if (local == "csymbol") {
        std::string text = ascii_lower(trim_copy(node.all_text()));
        std::string tail = definition_url_tail(node.get_core_attr("definitionURL").value_or(""));
        if (text == "sum" || tail == "sum") return std::string("sum");
        if (text == "product" || tail == "product") return std::string("product");
    }
    return std::nullopt;
}

DomNode make_math_elem(std::string local) {
    DomNode n;
    n.kind = DomNode::Kind::Element;
    n.ns_uri = std::string(kMathmlNs);
    n.local = std::move(local);
    return n;
}

DomNode make_cn_int(int64_t value) {
    DomNode n = make_math_elem("cn");
    n.set_core_attr("type", "integer");
    DomNode t;
    t.kind = DomNode::Kind::Text;
    t.text = std::to_string(value);
    n.children.push_back(std::move(t));
    return n;
}

DomNode make_ci(std::string name) {
    DomNode n = make_math_elem("ci");
    DomNode t;
    t.kind = DomNode::Kind::Text;
    t.text = std::move(name);
    n.children.push_back(std::move(t));
    return n;
}

std::string flat_id(std::string_view base_id, const Coords& coords) {
    if (coords.empty()) return std::string(base_id);
    std::string out(base_id);
    for (std::size_t c : coords) {
        out.push_back('_');
        out += std::to_string(c);
    }
    return out;
}

std::string shape_to_string(const Shape& shape) {
    std::string out = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    if (shape.size() == 1) out.push_back(',');
    out.push_back(')');
    return out;
}

// ---------------------------------------------------------------------------
// Document scanning helpers (opaque Core containers, namespace detection)
// ---------------------------------------------------------------------------

bool is_opaque_core_container(const DomNode& elem) {
    return (elem.local == "annotation" || elem.local == "notes") &&
           is_core_l3_namespace(elem.ns_uri);
}

bool has_arrays_constructs_dom(const DomNode& elem, bool is_root) {
    if (!is_root && is_opaque_core_container(elem)) {
        return false;
    }
    if (is_arrays_namespace(elem.ns_uri)) {
        return true;
    }
    if (!is_root) {
        for (const auto& a : elem.attrs) {
            if (is_arrays_namespace(a.ns_uri)) {
                return true;
            }
        }
    }
    std::string local = ascii_lower(elem.local);
    if (local == "vector" || is_selector_operator(elem)) {
        return true;
    }
    for (const auto& ch : elem.children) {
        if (ch.is_element() && has_arrays_constructs_dom(ch, false)) {
            return true;
        }
    }
    return false;
}

void collect_arrays_namespaces_dom(const DomNode& elem,
                                   bool is_root,
                                   std::set<std::string>& found) {
    if (!is_root && is_opaque_core_container(elem)) {
        return;
    }
    if (is_arrays_namespace(elem.ns_uri)) {
        found.insert(elem.ns_uri);
    }
    for (const auto& a : elem.attrs) {
        if (is_arrays_namespace(a.ns_uri)) {
            found.insert(a.ns_uri);
        }
    }
    for (const auto& ch : elem.children) {
        if (ch.is_element()) {
            collect_arrays_namespaces_dom(ch, false, found);
        }
    }
}

std::optional<std::string> detect_arrays_namespace(const DomNode& root) {
    std::set<std::string> found;
    collect_arrays_namespaces_dom(root, true, found);
    if (found.empty()) return std::nullopt;
    if (found.size() > 1) {
        std::string msg = "Multiple SBML arrays namespaces declared in one document: [";
        bool first = true;
        for (const auto& u : found) {
            if (!first) msg += ", ";
            first = false;
            msg += python_repr_str(u);
        }
        msg += "].";
        throw ArraysFlatteningError(msg);
    }
    const std::string& uri = *found.begin();
    std::optional<int> ver = parse_arrays_namespace_version(uri);
    if (!ver.has_value() || *ver != 1) {
        throw ArraysFlatteningError(
            "Unsupported SBML arrays package version " +
            (ver.has_value() ? std::to_string(*ver) : std::string("None")) +
            " (" + uri + "); only Level 3 arrays version 1 is supported.");
    }
    return uri;
}

// ---------------------------------------------------------------------------
// Direct arrays children, dimension & index parsing
// ---------------------------------------------------------------------------

std::pair<const DomNode*, const DomNode*> element_array_children(
    const DomNode& element,
    const std::optional<std::string>& arrays_ns) {
    const DomNode* dims_list = nullptr;
    const DomNode* indices_list = nullptr;
    for (const auto& child : element.children) {
        if (!child.is_element()) continue;
        if (!is_arrays_namespace(child.ns_uri)) continue;
        if (arrays_ns.has_value() && child.ns_uri != *arrays_ns) {
            throw ArraysFlatteningError(
                "Mixed or unexpected arrays namespace " + python_repr_str(child.ns_uri) +
                " (expected " + python_repr_str(*arrays_ns) + ").");
        }
        if (child.local == "listOfDimensions") {
            if (dims_list != nullptr) {
                throw ArraysFlatteningError(
                    "Element <" + element.local + "> has multiple arrays:listOfDimensions children.");
            }
            dims_list = &child;
        } else if (child.local == "listOfIndices") {
            if (indices_list != nullptr) {
                throw ArraysFlatteningError(
                    "Element <" + element.local + "> has multiple arrays:listOfIndices children.");
            }
            indices_list = &child;
        } else {
            throw ArraysFlatteningError(
                "Unsupported SBML arrays element <" + child.local + "> under <" + element.local + ">.");
        }
    }
    return {dims_list, indices_list};
}

std::size_t parse_nonneg_int(const std::optional<std::string>& raw, std::string_view context) {
    if (!raw.has_value()) {
        throw ArraysFlatteningError("Missing integer attribute for " + std::string(context) + ".");
    }
    std::string text = trim_copy(*raw);
    if (text.empty()) {
        throw ArraysFlatteningError("Missing integer attribute for " + std::string(context) + ".");
    }
    std::size_t pos = 0;
    bool neg = false;
    if (text[pos] == '+' || text[pos] == '-') {
        neg = (text[pos] == '-');
        ++pos;
    }
    std::string_view digits = std::string_view(text).substr(pos);
    if (!is_digits(digits)) {
        throw ArraysFlatteningError(
            "Attribute for " + std::string(context) + " must be a non-negative integer, got " +
            python_repr_str(*raw) + ".");
    }
    uint64_t val = 0;
    for (char c : digits) {
        val = val * 10 + static_cast<uint64_t>(c - '0');
        if (val > 1000000000ULL) val = 1000000000ULL;
    }
    if (neg && val > 0) {
        throw ArraysFlatteningError(
            "Attribute for " + std::string(context) + " must be non-negative, got -" +
            std::to_string(val) + ".");
    }
    return static_cast<std::size_t>(val);
}

std::vector<DimensionSpec> parse_dimensions_raw(
    const DomNode& element,
    const std::optional<std::string>& arrays_ns,
    const std::unordered_map<std::string, std::size_t>& size_values) {
    auto [dims_list, _] = element_array_children(element, arrays_ns);
    (void)_;
    if (dims_list == nullptr) return {};

    if (dimensionable_elements().count(element.local) == 0) {
        throw ArraysFlatteningError(
            "SBML arrays:listOfDimensions is not supported on <" + element.local + ">.");
    }
    if (!arrays_ns.has_value()) {
        throw ArraysFlatteningError("Missing SBML arrays namespace.");
    }
    const std::string& ans = *arrays_ns;

    std::vector<DimensionSpec> raw_dims;
    std::unordered_set<std::string> seen_ids;
    for (const auto& child : dims_list->children) {
        if (!child.is_element()) continue;
        if (is_opaque_core_container(child)) continue;
        if (child.ns_uri != ans || child.local != "dimension") {
            throw ArraysFlatteningError(
                "Unexpected child <" + child.local + "> inside arrays:listOfDimensions.");
        }
        for (const auto& grand : child.children) {
            if (!grand.is_element()) continue;
            if (!is_opaque_core_container(grand)) {
                throw ArraysFlatteningError(
                    "arrays:dimension cannot contain child element <" + grand.local + ">.");
            }
        }
        for (const auto& attr : child.attrs) {
            if (is_arrays_namespace(attr.ns_uri)) {
                if (!is_allowed_dimension_attr(attr.local)) {
                    throw ArraysFlatteningError(
                        "Unsupported attribute arrays:" + attr.local + " on arrays:dimension.");
                }
            } else if (attr.ns_uri.empty() && attr.local != "metaid" && attr.local != "sboTerm") {
                throw ArraysFlatteningError(
                    "Unqualified or unsupported attribute " + python_repr_str(attr.local) +
                    " on arrays:dimension (expected arrays-namespaced attributes).");
            }
        }
        auto size_opt = child.get_arrays_attr(ans, "size");
        std::string size_ref = size_opt.has_value() ? trim_copy(*size_opt) : std::string{};
        if (size_ref.empty()) {
            throw ArraysFlatteningError(
                "arrays:dimension on <" + element.local + "> is missing required arrays:size.");
        }
        auto sz_it = size_values.find(size_ref);
        if (sz_it == size_values.end()) {
            throw ArraysFlatteningError(
                "arrays:dimension size=" + python_repr_str(size_ref) + " on <" + element.local +
                "> does not reference a valid constant non-negative integer scalar parameter.");
        }
        std::size_t dim_idx = parse_nonneg_int(
            child.get_arrays_attr(ans, "arrayDimension"),
            "arrays:arrayDimension on <" + element.local + ">");
        std::optional<std::string> dim_id = child.get_arrays_attr(ans, "id");
        if (dim_id.has_value()) {
            *dim_id = trim_copy(*dim_id);
            if (dim_id->empty()) {
                throw ArraysFlatteningError(
                    "arrays:dimension on <" + element.local + "> has empty arrays:id.");
            }
            if (!seen_ids.insert(*dim_id).second) {
                throw ArraysFlatteningError(
                    "Duplicate arrays:dimension id=" + python_repr_str(*dim_id) +
                    " on <" + element.local + ">.");
            }
        }
        raw_dims.push_back(DimensionSpec{std::move(dim_id), std::move(size_ref), dim_idx, sz_it->second});
    }

    std::sort(raw_dims.begin(), raw_dims.end(),
              [](const DimensionSpec& a, const DimensionSpec& b) {
                  return a.array_dimension < b.array_dimension;
              });
    for (std::size_t k = 0; k < raw_dims.size(); ++k) {
        if (raw_dims[k].array_dimension != k) {
            throw ArraysFlatteningError(
                "arrays:listOfDimensions on <" + element.local +
                "> must have contiguous arrayDimension values.");
        }
    }
    return raw_dims;
}

std::unordered_map<std::string, std::vector<IndexSpec>> parse_indices(
    const DomNode& element,
    const std::optional<std::string>& arrays_ns) {
    auto [_, indices_list] = element_array_children(element, arrays_ns);
    (void)_;
    std::unordered_map<std::string, std::vector<IndexSpec>> grouped;
    if (indices_list == nullptr) return grouped;

    if (!arrays_ns.has_value()) {
        throw ArraysFlatteningError("Missing SBML arrays namespace.");
    }
    const std::string& ans = *arrays_ns;
    const auto& allowed_attrs = indexable_attributes_for(element.local);

    for (const auto& child : indices_list->children) {
        if (!child.is_element()) continue;
        if (is_opaque_core_container(child)) continue;
        if (child.ns_uri != ans || child.local != "index") {
            throw ArraysFlatteningError(
                "Unexpected child <" + child.local + "> inside arrays:listOfIndices.");
        }
        for (const auto& attr : child.attrs) {
            if (is_arrays_namespace(attr.ns_uri)) {
                if (!is_allowed_index_attr(attr.local)) {
                    throw ArraysFlatteningError(
                        "Unsupported attribute arrays:" + attr.local + " on arrays:index.");
                }
            } else if (attr.ns_uri.empty() && attr.local != "metaid" && attr.local != "sboTerm") {
                throw ArraysFlatteningError(
                    "Unqualified or unsupported attribute " + python_repr_str(attr.local) +
                    " on arrays:index (expected arrays-namespaced attributes).");
            }
        }
        auto ref_opt = child.get_arrays_attr(ans, "referencedAttribute");
        std::string ref_attr = ref_opt.has_value() ? trim_copy(*ref_opt) : std::string{};
        if (ref_attr.empty()) {
            throw ArraysFlatteningError(
                "arrays:index on <" + element.local + "> is missing required arrays:referencedAttribute.");
        }
        if (allowed_attrs.count(ref_attr) == 0) {
            throw ArraysFlatteningError(
                "arrays:index referencedAttribute=" + python_repr_str(ref_attr) +
                " is not allowed on <" + element.local + ">.");
        }
        if (!element.get_core_attr(ref_attr).has_value()) {
            throw ArraysFlatteningError(
                "arrays:index references attribute " + python_repr_str(ref_attr) +
                " which is absent on <" + element.local + ">.");
        }
        std::size_t dim_idx = parse_nonneg_int(
            child.get_arrays_attr(ans, "arrayDimension"),
            "arrays:index arrayDimension on <" + element.local + ">." + ref_attr);

        std::vector<const DomNode*> math_children;
        for (const auto& grand : child.children) {
            if (grand.is_element() && grand.local == "math") {
                math_children.push_back(&grand);
            }
        }
        if (math_children.size() != 1) {
            throw ArraysFlatteningError(
                "arrays:index on <" + element.local + ">." + ref_attr +
                " must contain a single MathML <math> expression.");
        }
        auto expr_children = math_children[0]->elem_children();
        if (expr_children.size() != 1) {
            throw ArraysFlatteningError(
                "arrays:index on <" + element.local + ">." + ref_attr +
                " must contain a single MathML <math> expression.");
        }
        grouped[ref_attr].push_back(IndexSpec{ref_attr, dim_idx, *expr_children[0]});
    }

    for (auto& [ref_attr, specs] : grouped) {
        std::sort(specs.begin(), specs.end(),
                  [](const IndexSpec& a, const IndexSpec& b) {
                      return a.array_dimension < b.array_dimension;
                  });
        for (std::size_t k = 0; k < specs.size(); ++k) {
            if (specs[k].array_dimension != k) {
                throw ArraysFlatteningError(
                    "arrays:listOfIndices for <" + element.local + ">." + ref_attr +
                    " must have contiguous arrayDimension values.");
            }
        }
    }
    return grouped;
}

// ---------------------------------------------------------------------------
// Static MathML evaluator
// ---------------------------------------------------------------------------

BigFraction parse_cn_fraction(const DomNode& node) {
    std::string num_type = ascii_lower(trim_copy(node.get_core_attr("type").value_or("real")));
    if (num_type.empty()) num_type = "real";

    auto elem_ch = node.elem_children();
    if (num_type == "rational") {
        if (elem_ch.size() != 1 || elem_ch[0]->local != "sep") {
            throw ArraysFlatteningError("Malformed rational <cn> in array math.");
        }
        std::string num_text;
        std::string den_text;
        bool after_sep = false;
        for (const auto& ch : node.children) {
            if (ch.is_element()) {
                after_sep = true;
            } else if (ch.is_text()) {
                if (!after_sep) num_text += ch.text;
                else den_text += ch.text;
            }
        }
        auto n = BigInt::try_from_integer_string(num_text);
        auto d = BigInt::try_from_integer_string(den_text);
        if (!n.has_value() || !d.has_value()) {
            throw ArraysFlatteningError("Invalid numeric literal in static array expression.");
        }
        if (d->is_zero()) {
            throw ArraysFlatteningError("Invalid numeric literal in static array expression: division by zero.");
        }
        bool res_neg = n->is_neg() != d->is_neg();
        return BigFraction(BigInt(res_neg, n->mag()), d->mag());
    }

    if (num_type == "e-notation" || num_type == "enotation") {
        if (elem_ch.size() != 1 || elem_ch[0]->local != "sep") {
            throw ArraysFlatteningError("Malformed e-notation <cn> in array math.");
        }
        std::string mant_text;
        std::string exp_text;
        bool after_sep = false;
        for (const auto& ch : node.children) {
            if (ch.is_element()) {
                after_sep = true;
            } else if (ch.is_text()) {
                if (!after_sep) mant_text += ch.text;
                else exp_text += ch.text;
            }
        }
        auto mant = BigFraction::try_from_decimal_string(mant_text);
        auto exp_bi = BigInt::try_from_integer_string(exp_text);
        if (!mant.has_value() || !exp_bi.has_value()) {
            throw ArraysFlatteningError("Invalid numeric literal in static array expression.");
        }
        auto exp_opt = exp_bi->to_int64();
        if (!exp_opt.has_value() || (*exp_opt < -308 || *exp_opt > 308)) {
            throw ArraysFlatteningError("e-notation exponent overflow in array math.");
        }
        if (*exp_opt >= 0) {
            BigUInt scale = BigUInt::pow10(static_cast<uint32_t>(*exp_opt));
            return *mant * BigFraction(BigInt(false, scale), BigUInt(1));
        }
        BigUInt scale = BigUInt::pow10(static_cast<uint32_t>(-*exp_opt));
        return *mant * BigFraction(BigInt(1), scale);
    }

    if ((num_type != "integer" && num_type != "real") || !elem_ch.empty()) {
        throw ArraysFlatteningError(
            "Unsupported <cn type=" + python_repr_str(num_type) + "> in static array expression.");
    }

    std::string text = trim_copy(node.all_text());
    if (text.empty()) {
        throw ArraysFlatteningError("Empty <cn> in static array expression.");
    }
    auto parsed = BigFraction::try_from_decimal_string(text);
    if (!parsed.has_value()) {
        throw ArraysFlatteningError(
            "Invalid or non-finite numeric literal " + python_repr_str(text) +
            " in static array expression.");
    }
    return *parsed;
}

Shape check_rectangular_static(const StaticVal& val) {
    if (!val.is_list()) return {};
    const auto& lst = val.as_list();
    if (lst.empty()) return {0};
    Shape first_shape = check_rectangular_static(lst[0]);
    for (std::size_t i = 1; i < lst.size(); ++i) {
        Shape item_shape = check_rectangular_static(lst[i]);
        if (item_shape != first_shape) {
            throw ArraysFlatteningError(
                "Jagged (non-rectangular) <vector>: shapes " + shape_to_string(first_shape) +
                " vs " + shape_to_string(item_shape) + ".");
        }
    }
    Shape res;
    res.reserve(1 + first_shape.size());
    res.push_back(lst.size());
    res.insert(res.end(), first_shape.begin(), first_shape.end());
    return res;
}

Shape check_rectangular_math(const MathFlattenVal& val) {
    if (val.is_elem()) return {};
    const auto& lst = val.as_list();
    if (lst.empty()) return {0};
    Shape first_shape = check_rectangular_math(lst[0]);
    for (std::size_t i = 1; i < lst.size(); ++i) {
        Shape item_shape = check_rectangular_math(lst[i]);
        if (item_shape != first_shape) {
            throw ArraysFlatteningError(
                "Jagged (non-rectangular) <vector>: shapes " + shape_to_string(first_shape) +
                " vs " + shape_to_string(item_shape) + ".");
        }
    }
    Shape res;
    res.reserve(1 + first_shape.size());
    res.push_back(lst.size());
    res.insert(res.end(), first_shape.begin(), first_shape.end());
    return res;
}

StaticVal eval_static_value(
    const DomNode& node,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    int depth = 0);

int64_t eval_static_int(
    const DomNode& node,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    int depth = 0) {
    StaticVal value = eval_static_value(node, dim_env, const_scalars, const_arrays, func_defs, depth);
    if (!value.is_num()) {
        throw ArraysFlatteningError("Static array index expression did not evaluate to an integer.");
    }
    const BigFraction& frac = value.as_num();
    if (!frac.is_integer()) {
        throw ArraysFlatteningError(
            "Static array index expression evaluated to non-integer " +
            format_double_g(frac.to_double()) + ".");
    }
    auto opt = frac.to_int64();
    if (!opt.has_value()) {
        throw ArraysFlatteningError("Static array index integer overflow.");
    }
    return *opt;
}

StaticVal eval_static_value(
    const DomNode& node,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    int depth) {
    if (depth > 32) {
        throw ArraysFlatteningError("Static array expression exceeded maximum evaluation depth.");
    }
    std::string local = ascii_lower(node.local);
    auto children = node.elem_children();

    if (local == "math" || local == "semantics" || local == "condition") {
        if (children.size() != 1) {
            throw ArraysFlatteningError(
                "Expected single expression inside <" + local + "> in static array math.");
        }
        return eval_static_value(*children[0], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
    }
    if (local == "cn") {
        return StaticVal{parse_cn_fraction(node)};
    }
    if (local == "true") {
        return StaticVal{true};
    }
    if (local == "false") {
        return StaticVal{false};
    }
    if (local == "ci") {
        std::string name = trim_copy(node.all_text());
        if (auto it = dim_env.find(name); it != dim_env.end()) {
            return StaticVal{BigFraction(it->second)};
        }
        if (auto it = const_scalars.find(name); it != const_scalars.end()) {
            return StaticVal{it->second};
        }
        if (auto it = const_arrays.find(name); it != const_arrays.end()) {
            return it->second;
        }
        throw ArraysFlatteningError(
            "Non-constant or unknown symbol " + python_repr_str(name) + " in static array expression.");
    }
    if (local == "vector") {
        StaticValList values;
        values.reserve(children.size());
        for (const auto* ch : children) {
            values.push_back(eval_static_value(*ch, dim_env, const_scalars, const_arrays, func_defs, depth + 1));
        }
        StaticVal out{std::move(values)};
        check_rectangular_static(out);
        return out;
    }
    if (local == "piecewise") {
        const DomNode* otherwise_node = nullptr;
        for (const auto* part : children) {
            std::string part_local = ascii_lower(part->local);
            auto part_children = part->elem_children();
            if (part_local == "piece") {
                if (part_children.size() != 2) {
                    throw ArraysFlatteningError("Malformed <piece> in array math.");
                }
                StaticVal cond_val = eval_static_value(
                    *part_children[1], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
                if (!cond_val.is_bool()) {
                    throw ArraysFlatteningError(
                        "<piece> condition must evaluate to a boolean in static array math.");
                }
                if (cond_val.as_bool()) {
                    return eval_static_value(
                        *part_children[0], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
                }
            } else if (part_local == "otherwise") {
                if (part_children.size() != 1) {
                    throw ArraysFlatteningError("Malformed <otherwise> in array math.");
                }
                otherwise_node = part_children[0];
            } else {
                throw ArraysFlatteningError(
                    "Unexpected child <" + part_local + "> in <piecewise>.");
            }
        }
        if (otherwise_node == nullptr) {
            throw ArraysFlatteningError(
                "No <piece> matched and no <otherwise> in static array expression.");
        }
        return eval_static_value(*otherwise_node, dim_env, const_scalars, const_arrays, func_defs, depth + 1);
    }

    if (local != "apply" || children.empty()) {
        throw ArraysFlatteningError(
            "Unsupported MathML construct <" + local + "> in static array expression.");
    }

    const DomNode& op = *children[0];
    std::string op_local = ascii_lower(op.local);
    std::vector<const DomNode*> args(children.begin() + 1, children.end());

    if (is_selector_operator(op)) {
        if (args.size() < 2) {
            throw ArraysFlatteningError(
                "MathML selector requires a target array and at least one index.");
        }
        StaticVal current = eval_static_value(*args[0], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
        for (std::size_t i = 1; i < args.size(); ++i) {
            if (!current.is_list()) {
                throw ArraysFlatteningError("selector applied to scalar or given too many indices.");
            }
            const auto& lst = current.as_list();
            int64_t idx_val = eval_static_int(*args[i], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
            if (idx_val < 0 || static_cast<std::size_t>(idx_val) >= lst.size()) {
                throw ArraysFlatteningError(
                    "Array selector index " + std::to_string(idx_val) +
                    " out of bounds for size " + std::to_string(lst.size()) + ".");
            }
            StaticVal next = lst[static_cast<std::size_t>(idx_val)];
            current = std::move(next);
        }
        return current;
    }

    if (op_local == "ci") {
        std::string fn_name = trim_copy(op.all_text());
        auto fn_it = func_defs.find(fn_name);
        if (fn_it == func_defs.end()) {
            throw ArraysFlatteningError(
                "Unknown or unsupported function " + python_repr_str(fn_name) +
                " in static array expression.");
        }
        const FunctionDefSpec& fn_spec = fn_it->second;
        if (args.size() != fn_spec.params.size()) {
            throw ArraysFlatteningError(
                "Function " + python_repr_str(fn_name) + " expected " +
                std::to_string(fn_spec.params.size()) + " argument(s), got " +
                std::to_string(args.size()) + ".");
        }
        std::vector<StaticVal> eval_args;
        eval_args.reserve(args.size());
        for (const auto* arg : args) {
            eval_args.push_back(eval_static_value(*arg, dim_env, const_scalars, const_arrays, func_defs, depth + 1));
        }
        auto sub_scalars = const_scalars;
        auto sub_arrays = const_arrays;
        auto sub_dims = dim_env;
        for (std::size_t i = 0; i < fn_spec.params.size(); ++i) {
            const std::string& param_name = fn_spec.params[i];
            sub_dims.erase(param_name);
            if (eval_args[i].is_list()) {
                sub_arrays[param_name] = eval_args[i];
                sub_scalars.erase(param_name);
            } else if (eval_args[i].is_num()) {
                sub_scalars[param_name] = eval_args[i].as_num();
                sub_arrays.erase(param_name);
            } else {
                throw ArraysFlatteningError(
                    "Unsupported argument type passed to " + python_repr_str(fn_name) +
                    " in static array math.");
            }
        }
        return eval_static_value(fn_spec.body, sub_dims, sub_scalars, sub_arrays, func_defs, depth + 1);
    }

    if (op_local == "and" || op_local == "or" || op_local == "implies") {
        if (op_local == "implies") {
            if (args.size() != 2) {
                throw ArraysFlatteningError("<implies> expects 2 operands.");
            }
            StaticVal lhs = eval_static_value(*args[0], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
            if (!lhs.is_bool()) {
                throw ArraysFlatteningError("<implies> requires boolean operands.");
            }
            if (!lhs.as_bool()) return StaticVal{true};
            StaticVal rhs = eval_static_value(*args[1], dim_env, const_scalars, const_arrays, func_defs, depth + 1);
            if (!rhs.is_bool()) {
                throw ArraysFlatteningError("<implies> requires boolean operands.");
            }
            return StaticVal{rhs.as_bool()};
        }
        bool short_val = (op_local == "and") ? false : true;
        for (const auto* arg : args) {
            StaticVal val = eval_static_value(*arg, dim_env, const_scalars, const_arrays, func_defs, depth + 1);
            if (!val.is_bool()) {
                throw ArraysFlatteningError(
                    "Operator <" + op_local + "> requires boolean operands.");
            }
            if (val.as_bool() == short_val) return StaticVal{short_val};
        }
        return StaticVal{!short_val};
    }

    std::vector<StaticVal> eval_args;
    eval_args.reserve(args.size());
    for (const auto* arg : args) {
        eval_args.push_back(eval_static_value(*arg, dim_env, const_scalars, const_arrays, func_defs, depth + 1));
    }

    auto require_nums = [&](const std::vector<StaticVal>& vals) -> std::vector<BigFraction> {
        std::vector<BigFraction> nums;
        nums.reserve(vals.size());
        for (const auto& v : vals) {
            if (!v.is_num()) {
                throw ArraysFlatteningError(
                    "Operator <" + op_local + "> requires numeric scalar operands.");
            }
            nums.push_back(v.as_num());
        }
        return nums;
    };

    auto require_bools = [&](const std::vector<StaticVal>& vals) -> std::vector<bool> {
        std::vector<bool> bools;
        bools.reserve(vals.size());
        for (const auto& v : vals) {
            if (!v.is_bool()) {
                throw ArraysFlatteningError(
                    "Operator <" + op_local + "> requires boolean operands.");
            }
            bools.push_back(v.as_bool());
        }
        return bools;
    };

    if (op_local == "plus") {
        auto nums = require_nums(eval_args);
        BigFraction acc(0);
        for (const auto& n : nums) acc = acc + n;
        return StaticVal{std::move(acc)};
    }
    if (op_local == "times") {
        auto nums = require_nums(eval_args);
        BigFraction acc(1);
        for (const auto& n : nums) acc = acc * n;
        return StaticVal{std::move(acc)};
    }
    if (op_local == "minus") {
        auto nums = require_nums(eval_args);
        if (nums.size() == 1) return StaticVal{-nums[0]};
        if (nums.size() == 2) return StaticVal{nums[0] - nums[1]};
        throw ArraysFlatteningError("<minus> expects 1 or 2 operands.");
    }
    if (op_local == "divide") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 2) throw ArraysFlatteningError("<divide> expects 2 operands.");
        return StaticVal{nums[0] / nums[1]};
    }
    if (op_local == "quotient") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 2 || nums[1].is_zero()) {
            throw ArraysFlatteningError("Invalid <quotient> operands in static array expression.");
        }
        return StaticVal{nums[0].trunc_div(nums[1])};
    }
    if (op_local == "rem") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 2 || nums[1].is_zero()) {
            throw ArraysFlatteningError("Invalid <rem> operands in static array expression.");
        }
        return StaticVal{nums[0] - nums[1] * nums[0].trunc_div(nums[1])};
    }
    if (op_local == "power") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 2) throw ArraysFlatteningError("<power> expects 2 operands.");
        const BigFraction& base = nums[0];
        const BigFraction& exp = nums[1];
        if (!exp.is_integer()) {
            throw ArraysFlatteningError("Non-integer exponent in static array expression.");
        }
        auto exp_opt = exp.to_int64();
        if (!exp_opt.has_value() || (*exp_opt < -1000 || *exp_opt > 1000)) {
            throw ArraysFlatteningError("Exponent too large in static array expression.");
        }
        return StaticVal{base.pow_int(*exp_opt)};
    }
    if (op_local == "abs") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 1) throw ArraysFlatteningError("<abs> expects 1 operand.");
        return StaticVal{nums[0].abs()};
    }
    if (op_local == "floor") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 1) throw ArraysFlatteningError("<floor> expects 1 operand.");
        return StaticVal{nums[0].floor_val()};
    }
    if (op_local == "ceiling") {
        auto nums = require_nums(eval_args);
        if (nums.size() != 1) throw ArraysFlatteningError("<ceiling> expects 1 operand.");
        return StaticVal{nums[0].ceil_val()};
    }
    if (op_local == "min") {
        auto nums = require_nums(eval_args);
        if (nums.empty()) throw ArraysFlatteningError("<min> expects at least 1 operand.");
        return StaticVal{*std::min_element(nums.begin(), nums.end())};
    }
    if (op_local == "max") {
        auto nums = require_nums(eval_args);
        if (nums.empty()) throw ArraysFlatteningError("<max> expects at least 1 operand.");
        return StaticVal{*std::max_element(nums.begin(), nums.end())};
    }
    if (op_local == "not") {
        auto bools = require_bools(eval_args);
        if (bools.size() != 1) throw ArraysFlatteningError("<not> expects 1 operand.");
        return StaticVal{!bools[0]};
    }
    if (op_local == "xor") {
        auto bools = require_bools(eval_args);
        std::size_t trues = 0;
        for (bool b : bools) {
            if (b) ++trues;
        }
        return StaticVal{(trues % 2) == 1};
    }
    if (op_local == "eq" || op_local == "neq" || op_local == "lt" ||
        op_local == "leq" || op_local == "gt" || op_local == "geq") {
        if (eval_args.size() < 2) {
            throw ArraysFlatteningError("<" + op_local + "> expects at least 2 operands.");
        }
        if (op_local == "eq" || op_local == "neq") {
            bool all_bool = std::all_of(eval_args.begin(), eval_args.end(),
                                        [](const StaticVal& v) { return v.is_bool(); });
            if (all_bool) {
                if (op_local == "neq") {
                    if (eval_args.size() != 2) throw ArraysFlatteningError("<neq> expects 2 operands.");
                    return StaticVal{eval_args[0].as_bool() != eval_args[1].as_bool()};
                }
                bool res = true;
                for (std::size_t i = 0; i + 1 < eval_args.size(); ++i) {
                    if (eval_args[i].as_bool() != eval_args[i + 1].as_bool()) {
                        res = false;
                        break;
                    }
                }
                return StaticVal{res};
            }
        }
        auto nums = require_nums(eval_args);
        if (op_local == "neq") {
            if (nums.size() != 2) throw ArraysFlatteningError("<neq> expects 2 operands.");
            return StaticVal{nums[0] != nums[1]};
        }
        bool res = true;
        for (std::size_t i = 0; i + 1 < nums.size(); ++i) {
            bool ok = false;
            if (op_local == "eq") ok = (nums[i] == nums[i + 1]);
            else if (op_local == "lt") ok = (nums[i] < nums[i + 1]);
            else if (op_local == "leq") ok = (nums[i] <= nums[i + 1]);
            else if (op_local == "gt") ok = (nums[i] > nums[i + 1]);
            else ok = (nums[i] >= nums[i + 1]);
            if (!ok) {
                res = false;
                break;
            }
        }
        return StaticVal{res};
    }

    throw ArraysFlatteningError(
        "Unsupported MathML operator <" + op_local + "> in static array expression.");
}

// ---------------------------------------------------------------------------
// MathML flattening (vectors, selectors, sum/product, piecewise, lambda)
// ---------------------------------------------------------------------------

MathFlattenVal nested_ci_array(std::string_view base_id,
                               const Shape& shape,
                               std::size_t depth_idx,
                               Coords& prefix) {
    if (depth_idx >= shape.size()) {
        return MathFlattenVal{make_ci(flat_id(base_id, prefix))};
    }
    MathFlattenList lst;
    lst.reserve(shape[depth_idx]);
    for (std::size_t i = 0; i < shape[depth_idx]; ++i) {
        prefix.push_back(i);
        lst.push_back(nested_ci_array(base_id, shape, depth_idx + 1, prefix));
        prefix.pop_back();
    }
    return MathFlattenVal{std::move(lst)};
}

void flatten_nested_leaves(const MathFlattenVal& val, std::vector<DomNode>& out) {
    if (val.is_elem()) {
        out.push_back(val.as_elem());
        return;
    }
    for (const auto& item : val.as_list()) {
        flatten_nested_leaves(item, out);
    }
}

const DomNode& index_nested(const MathFlattenVal& val, const Coords& coords) {
    const MathFlattenVal* cur = &val;
    for (std::size_t c : coords) {
        cur = &cur->as_list()[c];
    }
    return cur->as_elem();
}

MathFlattenVal push_piecewise_over_arrays(
    const std::vector<std::pair<MathFlattenVal, DomNode>>& branches,
    const MathFlattenVal* otherwise,
    const Shape& shape,
    std::size_t depth_idx) {
    if (depth_idx >= shape.size()) {
        DomNode pw = make_math_elem("piecewise");
        for (const auto& [val, cond] : branches) {
            DomNode piece = make_math_elem("piece");
            piece.children.push_back(val.as_elem());
            piece.children.push_back(cond);
            pw.children.push_back(std::move(piece));
        }
        if (otherwise != nullptr) {
            DomNode ow = make_math_elem("otherwise");
            ow.children.push_back(otherwise->as_elem());
            pw.children.push_back(std::move(ow));
        }
        return MathFlattenVal{std::move(pw)};
    }

    MathFlattenList out;
    out.reserve(shape[depth_idx]);
    for (std::size_t i = 0; i < shape[depth_idx]; ++i) {
        std::vector<std::pair<MathFlattenVal, DomNode>> sub_branches;
        sub_branches.reserve(branches.size());
        for (const auto& [val, cond] : branches) {
            sub_branches.emplace_back(val.as_list()[i], cond);
        }
        const MathFlattenVal* sub_ow = otherwise != nullptr ? &otherwise->as_list()[i] : nullptr;
        out.push_back(push_piecewise_over_arrays(sub_branches, sub_ow, shape, depth_idx + 1));
    }
    return MathFlattenVal{std::move(out)};
}

void collect_bvar_cis(const DomNode& node, std::unordered_set<std::string>& bound) {
    if (ascii_lower(node.local) == "ci") {
        std::string text = trim_copy(node.all_text());
        if (!text.empty()) bound.insert(std::move(text));
    }
    for (const auto& ch : node.children) {
        if (ch.is_element()) collect_bvar_cis(ch, bound);
    }
}

MathFlattenVal flatten_math_node(
    const DomNode& node,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, Shape>& symbol_shapes,
    const std::unordered_map<std::string, Shape>& local_shapes,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    int depth = 0);

DomNode flatten_sum_or_product(
    const std::string& kind,
    const std::vector<const DomNode*>& args,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, Shape>& symbol_shapes,
    const std::unordered_map<std::string, Shape>& local_shapes,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    int depth) {
    int64_t identity = (kind == "sum") ? 0 : 1;
    std::string combine_local = (kind == "sum") ? "plus" : "times";

    auto combine = [&](std::vector<DomNode> terms) -> DomNode {
        if (terms.empty()) return make_cn_int(identity);
        if (terms.size() == 1) return std::move(terms[0]);
        DomNode apply_elem = make_math_elem("apply");
        apply_elem.children.push_back(make_math_elem(combine_local));
        for (auto& t : terms) {
            apply_elem.children.push_back(std::move(t));
        }
        return apply_elem;
    };

    if (args.size() == 1) {
        std::string a0_local = ascii_lower(args[0]->local);
        if (a0_local != "bvar" && a0_local != "lowlimit" && a0_local != "uplimit" &&
            a0_local != "condition" && a0_local != "domainofapplication") {
            MathFlattenVal target = flatten_math_node(
                *args[0], dim_env, symbol_shapes, local_shapes, const_scalars, const_arrays, func_defs, depth + 1);
            if (!target.is_list()) {
                throw ArraysFlatteningError(
                    "Single-argument <" + kind + "> requires a vector or arrayed symbol.");
            }
            std::vector<DomNode> leaves;
            flatten_nested_leaves(target, leaves);
            return combine(std::move(leaves));
        }
    }

    std::vector<std::string> bvars;
    const DomNode* low_node = nullptr;
    const DomNode* up_node = nullptr;
    std::vector<const DomNode*> body_nodes;

    for (const auto* arg : args) {
        std::string arg_local = ascii_lower(arg->local);
        if (arg_local == "bvar") {
            std::vector<std::string> cis;
            std::function<void(const DomNode&)> collect = [&](const DomNode& n) {
                if (ascii_lower(n.local) == "ci") {
                    cis.push_back(trim_copy(n.all_text()));
                }
                for (const auto& ch : n.children) {
                    if (ch.is_element()) collect(ch);
                }
            };
            collect(*arg);
            if (cis.size() != 1 || cis[0].empty()) {
                throw ArraysFlatteningError("Malformed <bvar> in <" + kind + "> expression.");
            }
            bvars.push_back(std::move(cis[0]));
        } else if (arg_local == "lowlimit") {
            auto ec = arg->elem_children();
            if (low_node != nullptr || ec.size() != 1) {
                throw ArraysFlatteningError("Malformed <lowlimit> in <" + kind + "> expression.");
            }
            low_node = ec[0];
        } else if (arg_local == "uplimit") {
            auto ec = arg->elem_children();
            if (up_node != nullptr || ec.size() != 1) {
                throw ArraysFlatteningError("Malformed <uplimit> in <" + kind + "> expression.");
            }
            up_node = ec[0];
        } else if (arg_local == "condition" || arg_local == "domainofapplication") {
            throw ArraysFlatteningError(
                "<" + kind + "> with <" + arg_local + "> is not supported for static flattening.");
        } else {
            body_nodes.push_back(arg);
        }
    }

    if (bvars.size() != 1 || low_node == nullptr || up_node == nullptr || body_nodes.size() != 1) {
        throw ArraysFlatteningError(
            "<" + kind + "> requires a single <bvar>, <lowlimit>, <uplimit>, and body expression.");
    }
    int64_t low = eval_static_int(*low_node, dim_env, const_scalars, const_arrays, func_defs);
    int64_t high = eval_static_int(*up_node, dim_env, const_scalars, const_arrays, func_defs);
    if (high >= low) {
        uint64_t diff = static_cast<uint64_t>(high) - static_cast<uint64_t>(low);
        if (diff >= static_cast<uint64_t>(MAX_FLATTENED_ELEMENTS)) {
            throw ArraysFlatteningError(
                "<" + kind + "> range [" + std::to_string(low) + ", " + std::to_string(high) +
                "] exceeds static flattening limit.");
        }
    }
    const std::string& bvar = bvars[0];
    std::vector<DomNode> terms;
    for (int64_t val = low; val <= high; ++val) {
        auto inner_env = dim_env;
        inner_env[bvar] = val;
        MathFlattenVal term = flatten_math_node(
            *body_nodes[0], inner_env, symbol_shapes, local_shapes, const_scalars, const_arrays, func_defs, depth + 1);
        if (!term.is_elem()) {
            throw ArraysFlatteningError("<" + kind + "> body must evaluate to a scalar expression.");
        }
        terms.push_back(std::move(term.as_elem_mut()));
        if (val == std::numeric_limits<int64_t>::max()) break;
    }
    return combine(std::move(terms));
}

MathFlattenVal flatten_math_node(
    const DomNode& node,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, Shape>& symbol_shapes,
    const std::unordered_map<std::string, Shape>& local_shapes,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    int depth) {
    if (depth > 256) {
        throw ArraysFlatteningError("MathML expression exceeded maximum flattening depth.");
    }
    std::string local = ascii_lower(node.local);
    auto children = node.elem_children();

    if (local == "vector") {
        MathFlattenList items;
        items.reserve(children.size());
        for (const auto* ch : children) {
            items.push_back(flatten_math_node(
                *ch, dim_env, symbol_shapes, local_shapes, const_scalars, const_arrays, func_defs, depth + 1));
        }
        MathFlattenVal out{std::move(items)};
        check_rectangular_math(out);
        return out;
    }

    if (local == "ci") {
        std::string name = trim_copy(node.all_text());
        if (auto it = dim_env.find(name); it != dim_env.end()) {
            return MathFlattenVal{make_cn_int(it->second)};
        }
        if (auto it = local_shapes.find(name); it != local_shapes.end()) {
            if (!it->second.empty()) {
                Coords prefix;
                return nested_ci_array(name, it->second, 0, prefix);
            }
            return MathFlattenVal{node};
        }
        if (auto it = symbol_shapes.find(name); it != symbol_shapes.end() && !it->second.empty()) {
            Coords prefix;
            return nested_ci_array(name, it->second, 0, prefix);
        }
        return MathFlattenVal{node};
    }

    if (local == "lambda") {
        std::unordered_set<std::string> bound;
        DomNode new_lambda = node;
        new_lambda.children.clear();
        for (const auto& ch : node.children) {
            if (!ch.is_element()) {
                new_lambda.children.push_back(ch);
                continue;
            }
            if (ascii_lower(ch.local) == "bvar") {
                collect_bvar_cis(ch, bound);
                new_lambda.children.push_back(ch);
            } else {
                auto sub_dims = dim_env;
                auto sub_syms = symbol_shapes;
                auto sub_locs = local_shapes;
                auto sub_scalars = const_scalars;
                auto sub_arrays = const_arrays;
                for (const auto& b : bound) {
                    sub_dims.erase(b);
                    sub_syms.erase(b);
                    sub_locs.erase(b);
                    sub_scalars.erase(b);
                    sub_arrays.erase(b);
                }
                MathFlattenVal res = flatten_math_node(
                    ch, sub_dims, sub_syms, sub_locs, sub_scalars, sub_arrays, func_defs, depth + 1);
                if (!res.is_elem()) {
                    throw ArraysFlatteningError("Array value inside <lambda> body is not supported.");
                }
                new_lambda.children.push_back(std::move(res.as_elem_mut()));
            }
        }
        return MathFlattenVal{std::move(new_lambda)};
    }

    if (local == "piecewise") {
        std::vector<std::pair<MathFlattenVal, DomNode>> branches;
        std::optional<MathFlattenVal> otherwise_val;
        for (const auto* part : children) {
            std::string part_local = ascii_lower(part->local);
            auto part_children = part->elem_children();
            if (part_local == "piece") {
                if (part_children.size() != 2) {
                    throw ArraysFlatteningError("Malformed <piece> in MathML.");
                }
                MathFlattenVal val = flatten_math_node(
                    *part_children[0], dim_env, symbol_shapes, local_shapes,
                    const_scalars, const_arrays, func_defs, depth + 1);
                MathFlattenVal cond = flatten_math_node(
                    *part_children[1], dim_env, symbol_shapes, local_shapes,
                    const_scalars, const_arrays, func_defs, depth + 1);
                if (!cond.is_elem()) {
                    throw ArraysFlatteningError("Array value cannot be used as a <piece> condition.");
                }
                branches.emplace_back(std::move(val), std::move(cond.as_elem_mut()));
            } else if (part_local == "otherwise") {
                if (part_children.size() != 1) {
                    throw ArraysFlatteningError("Malformed <otherwise> in MathML.");
                }
                otherwise_val = flatten_math_node(
                    *part_children[0], dim_env, symbol_shapes, local_shapes,
                    const_scalars, const_arrays, func_defs, depth + 1);
            } else {
                throw ArraysFlatteningError(
                    "Unexpected child <" + part_local + "> inside <piecewise>.");
            }
        }
        std::vector<Shape> shapes;
        shapes.reserve(branches.size() + (otherwise_val.has_value() ? 1 : 0));
        for (const auto& [val, _] : branches) {
            (void)_;
            shapes.push_back(check_rectangular_math(val));
        }
        if (otherwise_val.has_value()) {
            shapes.push_back(check_rectangular_math(*otherwise_val));
        }
        if (shapes.empty()) {
            return MathFlattenVal{node};
        }
        const Shape& target_shape = shapes[0];
        for (std::size_t i = 1; i < shapes.size(); ++i) {
            if (shapes[i] != target_shape) {
                throw ArraysFlatteningError("<piecewise> branches have mismatched array shapes.");
            }
        }
        return push_piecewise_over_arrays(
            branches, otherwise_val.has_value() ? &(*otherwise_val) : nullptr, target_shape, 0);
    }

    if (local == "apply") {
        if (children.empty()) {
            return MathFlattenVal{node};
        }
        const DomNode& op = *children[0];
        std::string op_local = ascii_lower(op.local);
        std::vector<const DomNode*> args(children.begin() + 1, children.end());

        if (is_selector_operator(op)) {
            if (args.size() < 2) {
                throw ArraysFlatteningError(
                    "MathML selector requires a target array and at least one index.");
            }
            MathFlattenVal current = flatten_math_node(
                *args[0], dim_env, symbol_shapes, local_shapes,
                const_scalars, const_arrays, func_defs, depth + 1);
            for (std::size_t i = 1; i < args.size(); ++i) {
                if (!current.is_list()) {
                    throw ArraysFlatteningError(
                        "MathML selector applied to scalar or given too many indices.");
                }
                const auto& lst = current.as_list();
                int64_t idx_val = eval_static_int(
                    *args[i], dim_env, const_scalars, const_arrays, func_defs);
                if (idx_val < 0 || static_cast<std::size_t>(idx_val) >= lst.size()) {
                    throw ArraysFlatteningError(
                        "MathML selector index " + std::to_string(idx_val) +
                        " out of bounds for dimension of size " + std::to_string(lst.size()) + ".");
                }
                MathFlattenVal next = lst[static_cast<std::size_t>(idx_val)];
                current = std::move(next);
            }
            return current;
        }

        if (auto kind = sum_or_product_kind(op); kind.has_value()) {
            return MathFlattenVal{flatten_sum_or_product(
                *kind, args, dim_env, symbol_shapes, local_shapes,
                const_scalars, const_arrays, func_defs, depth)};
        }

        DomNode new_apply = node;
        new_apply.children.clear();
        if (op_local == "ci") {
            std::string fn_name = trim_copy(op.all_text());
            auto it = symbol_shapes.find(fn_name);
            if (it != symbol_shapes.end() && !it->second.empty()) {
                throw ArraysFlatteningError(
                    "Array symbol " + python_repr_str(fn_name) + " cannot be called as a function.");
            }
            new_apply.children.push_back(op);
        } else {
            MathFlattenVal op_res = flatten_math_node(
                op, dim_env, symbol_shapes, local_shapes,
                const_scalars, const_arrays, func_defs, depth + 1);
            if (!op_res.is_elem()) {
                throw ArraysFlatteningError(
                    "Array value cannot be used as a MathML <apply> operator.");
            }
            new_apply.children.push_back(std::move(op_res.as_elem_mut()));
        }

        for (const auto* arg : args) {
            MathFlattenVal arg_res = flatten_math_node(
                *arg, dim_env, symbol_shapes, local_shapes,
                const_scalars, const_arrays, func_defs, depth + 1);
            if (!arg_res.is_elem()) {
                throw ArraysFlatteningError(
                    "Unindexed array value used in scalar MathML operator <" + op_local + ">.");
            }
            new_apply.children.push_back(std::move(arg_res.as_elem_mut()));
        }
        return MathFlattenVal{std::move(new_apply)};
    }

    DomNode clone = node;
    clone.children.clear();
    for (const auto& ch : node.children) {
        if (!ch.is_element()) {
            clone.children.push_back(ch);
            continue;
        }
        MathFlattenVal ch_res = flatten_math_node(
            ch, dim_env, symbol_shapes, local_shapes,
            const_scalars, const_arrays, func_defs, depth + 1);
        if (!ch_res.is_elem()) {
            throw ArraysFlatteningError(
                "Unindexed array value inside scalar MathML element <" + local + ">.");
        }
        clone.children.push_back(std::move(ch_res.as_elem_mut()));
    }
    return MathFlattenVal{std::move(clone)};
}

// ---------------------------------------------------------------------------
// DOM manipulation & coordinate expansion helpers
// ---------------------------------------------------------------------------

void strip_arrays_from_element(DomNode& element, const std::optional<std::string>& arrays_ns) {
    if (!arrays_ns.has_value()) return;
    element.children.erase(
        std::remove_if(element.children.begin(), element.children.end(),
                       [](const DomNode& ch) {
                           return ch.is_element() && is_arrays_namespace(ch.ns_uri);
                       }),
        element.children.end());
    element.attrs.erase(
        std::remove_if(element.attrs.begin(), element.attrs.end(),
                       [](const DomAttr& a) { return is_arrays_namespace(a.ns_uri); }),
        element.attrs.end());
}

void strip_arrays_xmlns_recursive(DomNode& node, bool is_root) {
    if (!is_root && is_opaque_core_container(node)) return;
    node.xmlns_decls.erase(
        std::remove_if(node.xmlns_decls.begin(), node.xmlns_decls.end(),
                       [](const auto& kv) { return is_arrays_namespace(kv.second); }),
        node.xmlns_decls.end());
    for (auto& ch : node.children) {
        if (ch.is_element()) {
            strip_arrays_xmlns_recursive(ch, false);
        }
    }
}

void rename_cloned_element(DomNode& element, const Coords& coords) {
    if (coords.empty()) return;
    std::string suffix;
    for (std::size_t i = 0; i < coords.size(); ++i) {
        if (i > 0) suffix.push_back('_');
        suffix += std::to_string(coords[i]);
    }
    for (const char* attr : {"id", "metaid", "name"}) {
        auto val = element.get_core_attr(attr);
        if (val.has_value() && !val->empty()) {
            element.set_core_attr(attr, *val + "_" + suffix);
        }
    }
}

void replace_math_child(DomNode& element, DomNode scalar_expr) {
    DomNode* math_elem = element.first_elem_child_mut("math");
    if (math_elem == nullptr) return;
    math_elem->children.clear();
    math_elem->children.push_back(std::move(scalar_expr));
}

template <typename Callback>
void for_each_cartesian(const Shape& shape, Callback&& cb) {
    if (shape.empty()) {
        Coords empty;
        cb(empty);
        return;
    }
    for (std::size_t s : shape) {
        if (s == 0) return;
    }
    Coords coords(shape.size(), 0);
    while (true) {
        cb(coords);
        std::size_t k = shape.size();
        while (k-- > 0) {
            ++coords[k];
            if (coords[k] < shape[k]) break;
            coords[k] = 0;
            if (k == 0) return;
        }
    }
}

template <typename Callback>
void iter_coords(const std::vector<DimensionSpec>& dims,
                 const std::unordered_map<std::string, int64_t>& outer_env,
                 std::size_t& budget,
                 Callback&& cb) {
    for (const auto& dim : dims) {
        if (dim.id.has_value() && outer_env.find(*dim.id) != outer_env.end()) {
            throw ArraysFlatteningError(
                "Nested arrays:dimension id=" + python_repr_str(*dim.id) +
                " shadows an enclosing dimension.");
        }
    }
    if (dims.empty()) {
        Coords empty;
        cb(empty, outer_env);
        return;
    }
    std::size_t product_size = 1;
    Shape shape;
    shape.reserve(dims.size());
    for (const auto& dim : dims) {
        shape.push_back(dim.size);
        if (dim.size == 0) {
            product_size = 0;
        } else if (product_size > MAX_FLATTENED_ELEMENTS / dim.size) {
            throw ArraysFlatteningError(
                "Static array expansion size exceeds limit (" +
                std::to_string(MAX_FLATTENED_ELEMENTS) + ").");
        } else {
            product_size *= dim.size;
        }
    }
    if (product_size > MAX_FLATTENED_ELEMENTS) {
        throw ArraysFlatteningError(
            "Static array expansion size (" + std::to_string(product_size) +
            ") exceeds limit (" + std::to_string(MAX_FLATTENED_ELEMENTS) + ").");
    }
    if (budget + product_size > MAX_FLATTENED_ELEMENTS) {
        throw ArraysFlatteningError(
            "Total flattened array element count exceeds limit (" +
            std::to_string(MAX_FLATTENED_ELEMENTS) + ").");
    }
    budget += product_size;

    for_each_cartesian(shape, [&](const Coords& coords) {
        auto env = outer_env;
        for (std::size_t k = 0; k < dims.size(); ++k) {
            if (dims[k].id.has_value()) {
                env[*dims[k].id] = static_cast<int64_t>(coords[k]);
            }
        }
        cb(coords, env);
    });
}

std::tuple<std::string, Coords, Shape> resolve_indexed_attribute(
    const DomNode& element,
    std::string_view attr_name,
    const std::unordered_map<std::string, std::vector<IndexSpec>>& indices_by_attr,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::unordered_map<std::string, Shape>& symbol_shapes,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    bool allow_partial = false) {
    std::string base_target = trim_copy(element.get_core_attr(attr_name).value_or(""));
    auto idx_it = indices_by_attr.find(std::string(attr_name));
    static const std::vector<IndexSpec> kEmptySpecs;
    const auto& attr_indices = (idx_it != indices_by_attr.end()) ? idx_it->second : kEmptySpecs;

    auto shape_it = symbol_shapes.find(base_target);
    static const Shape kEmptyShape;
    const Shape& target_shape = (shape_it != symbol_shapes.end()) ? shape_it->second : kEmptyShape;

    if (target_shape.empty()) {
        if (!attr_indices.empty()) {
            throw ArraysFlatteningError(
                "arrays:index provided for scalar attribute <" + element.local + " " +
                std::string(attr_name) + "=" + python_repr_str(base_target) + ">.");
        }
        return {base_target, {}, {}};
    }

    if (attr_indices.size() > target_shape.size()) {
        throw ArraysFlatteningError(
            "Too many arrays:index entries (" + std::to_string(attr_indices.size()) +
            ") for " + std::to_string(target_shape.size()) + "D target " +
            python_repr_str(base_target) + " on <" + element.local + ">.");
    }

    Coords idx_vals;
    idx_vals.reserve(attr_indices.size());
    for (std::size_t k = 0; k < attr_indices.size(); ++k) {
        int64_t val = eval_static_int(
            attr_indices[k].math, dim_env, const_scalars, const_arrays, func_defs);
        if (val < 0 || static_cast<std::size_t>(val) >= target_shape[k]) {
            throw ArraysFlatteningError(
                "arrays:index " + std::to_string(val) + " out of bounds for dimension " +
                std::to_string(k) + " (size " + std::to_string(target_shape[k]) + ") of " +
                python_repr_str(base_target) + " on <" + element.local + ">.");
        }
        idx_vals.push_back(static_cast<std::size_t>(val));
    }

    Shape remaining_shape(target_shape.begin() + static_cast<std::ptrdiff_t>(idx_vals.size()),
                          target_shape.end());
    if (!remaining_shape.empty() && !allow_partial) {
        throw ArraysFlatteningError(
            "<" + element.local + " " + std::string(attr_name) + "=" +
            python_repr_str(base_target) + "> references a " +
            std::to_string(target_shape.size()) + "D array, but only " +
            std::to_string(idx_vals.size()) + " index(es) were provided.");
    }
    if (remaining_shape.empty()) {
        return {flat_id(base_target, idx_vals), std::move(idx_vals), {}};
    }
    return {base_target, std::move(idx_vals), std::move(remaining_shape)};
}

// ---------------------------------------------------------------------------
// Collectors & pre-resolution passes
// ---------------------------------------------------------------------------

std::unordered_map<std::string, FunctionDefSpec> collect_function_definitions(
    const DomNode& model,
    const std::optional<std::string>& arrays_ns) {
    std::unordered_map<std::string, FunctionDefSpec> func_defs;
    const DomNode* list_elem = model.first_elem_child("listOfFunctionDefinitions");
    if (list_elem == nullptr) return func_defs;

    if (element_array_children(*list_elem, arrays_ns) != std::pair<const DomNode*, const DomNode*>{nullptr, nullptr}) {
        throw ArraysFlatteningError(
            "arrays constructs are not permitted on <listOfFunctionDefinitions>.");
    }
    for (const auto& fn : list_elem->children) {
        if (!fn.is_element() || fn.local != "functionDefinition") continue;
        if (element_array_children(fn, arrays_ns) != std::pair<const DomNode*, const DomNode*>{nullptr, nullptr}) {
            throw ArraysFlatteningError(
                "SBML arrays dimensions/indices are not supported on <functionDefinition>.");
        }
        std::string fn_id = trim_copy(fn.get_core_attr("id").value_or(""));
        const DomNode* math_elem = fn.first_elem_child("math");
        if (math_elem == nullptr) continue;

        std::function<void(const DomNode&)> check_no_vec_sel = [&](const DomNode& desc) {
            std::string dlocal = ascii_lower(desc.local);
            if (dlocal == "vector" || is_selector_operator(desc)) {
                throw ArraysFlatteningError(
                    "<functionDefinition id=" + python_repr_str(fn_id) +
                    "> contains <vector> or <selector>, which is not supported for static flattening.");
            }
            for (const auto& ch : desc.children) {
                if (ch.is_element()) check_no_vec_sel(ch);
            }
        };
        check_no_vec_sel(*math_elem);

        auto math_ch = math_elem->elem_children();
        if (fn_id.empty() || math_ch.size() != 1) continue;
        const DomNode& lam = *math_ch[0];
        if (ascii_lower(lam.local) != "lambda") continue;

        FunctionDefSpec spec;
        bool has_body = false;
        for (const auto* child : lam.elem_children()) {
            if (ascii_lower(child->local) == "bvar") {
                std::vector<std::string> cis;
                std::function<void(const DomNode&)> collect = [&](const DomNode& n) {
                    if (ascii_lower(n.local) == "ci") {
                        cis.push_back(trim_copy(n.all_text()));
                    }
                    for (const auto& ch : n.children) {
                        if (ch.is_element()) collect(ch);
                    }
                };
                collect(*child);
                if (cis.size() == 1 && !cis[0].empty()) {
                    spec.params.push_back(std::move(cis[0]));
                }
            } else {
                spec.body = *child;
                has_body = true;
            }
        }
        if (has_body) {
            func_defs.emplace(std::move(fn_id), std::move(spec));
        }
    }
    return func_defs;
}

std::unordered_set<std::string> collect_mutated_ids(const DomNode& model) {
    std::unordered_set<std::string> mutated;
    if (const DomNode* rules_list = model.first_elem_child("listOfRules")) {
        for (const auto& rule : rules_list->children) {
            if (!rule.is_element()) continue;
            if (rule.local == "assignmentRule" || rule.local == "rateRule") {
                std::string var = trim_copy(rule.get_core_attr("variable").value_or(""));
                if (!var.empty()) mutated.insert(std::move(var));
            }
        }
    }
    if (const DomNode* events_list = model.first_elem_child("listOfEvents")) {
        for (const auto& ev : events_list->children) {
            if (!ev.is_element()) continue;
            if (const DomNode* ea_list = ev.first_elem_child("listOfEventAssignments")) {
                for (const auto& ea : ea_list->children) {
                    if (!ea.is_element()) continue;
                    std::string var = trim_copy(ea.get_core_attr("variable").value_or(""));
                    if (!var.empty()) mutated.insert(std::move(var));
                }
            }
        }
    }
    return mutated;
}

std::pair<std::unordered_map<std::string, BigFraction>, std::unordered_map<std::string, std::size_t>>
resolve_constant_scalar_parameters(
    const DomNode& model,
    const std::optional<std::string>& arrays_ns,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs) {
    auto mutated_ids = collect_mutated_ids(model);

    std::unordered_map<std::string, DomNode> scalar_init_assigns;
    if (const DomNode* ia_list = model.first_elem_child("listOfInitialAssignments")) {
        for (const auto& ia : ia_list->children) {
            if (!ia.is_element() || ia.local != "initialAssignment") continue;
            auto [dims_el, idx_el] = element_array_children(ia, arrays_ns);
            if (dims_el != nullptr || idx_el != nullptr) continue;
            std::string sym = trim_copy(ia.get_core_attr("symbol").value_or(""));
            const DomNode* math_el = ia.first_elem_child("math");
            if (!sym.empty() && math_el != nullptr) {
                auto ec = math_el->elem_children();
                if (ec.size() == 1) {
                    scalar_init_assigns[sym] = *ec[0];
                }
            }
        }
    }

    std::unordered_map<std::string, BigFraction> const_scalars;
    std::vector<std::string> deferred_const_params;
    if (const DomNode* params_list = model.first_elem_child("listOfParameters")) {
        for (const auto& param : params_list->children) {
            if (!param.is_element() || param.local != "parameter") continue;
            auto [dims_el, _] = element_array_children(param, arrays_ns);
            (void)_;
            if (dims_el != nullptr && !dims_el->elem_children().empty()) continue;
            std::string pid = trim_copy(param.get_core_attr("id").value_or(""));
            if (pid.empty() || mutated_ids.count(pid) > 0) continue;
            if (ascii_lower(trim_copy(param.get_core_attr("constant").value_or(""))) != "true") {
                continue;
            }
            if (scalar_init_assigns.find(pid) != scalar_init_assigns.end()) {
                deferred_const_params.push_back(pid);
                continue;
            }
            auto raw_val = param.get_core_attr("value");
            if (!raw_val.has_value()) continue;
            auto parsed = BigFraction::try_from_decimal_string(*raw_val);
            if (parsed.has_value()) {
                const_scalars[pid] = *parsed;
            }
        }
    }

    std::unordered_map<std::string, int64_t> empty_dims;
    std::unordered_map<std::string, StaticVal> empty_arrays;
    for (std::size_t iter = 0; iter <= deferred_const_params.size(); ++iter) {
        bool progressed = false;
        for (const auto& pid : deferred_const_params) {
            if (const_scalars.find(pid) != const_scalars.end()) continue;
            try {
                StaticVal val = eval_static_value(
                    scalar_init_assigns.at(pid), empty_dims, const_scalars, empty_arrays, func_defs);
                if (val.is_num()) {
                    const_scalars[pid] = val.as_num();
                    progressed = true;
                }
            } catch (const ArraysFlatteningError&) {
                continue;
            }
        }
        if (!progressed) break;
    }

    std::unordered_map<std::string, std::size_t> valid_size_params;
    for (const auto& [pid, frac] : const_scalars) {
        if (frac.is_integer() && !frac.num().is_neg()) {
            auto u_opt = frac.num().mag().to_uint64();
            if (u_opt.has_value() && *u_opt <= static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
                valid_size_params[pid] = static_cast<std::size_t>(*u_opt);
            } else {
                valid_size_params[pid] = MAX_FLATTENED_ELEMENTS + 1;
            }
        }
    }
    return {std::move(const_scalars), std::move(valid_size_params)};
}

StaticVal fill_nested_static(const Shape& shape, std::size_t depth_idx, const StaticVal& fill_val) {
    if (depth_idx >= shape.size()) return fill_val;
    StaticValList lst;
    lst.reserve(shape[depth_idx]);
    for (std::size_t i = 0; i < shape[depth_idx]; ++i) {
        lst.push_back(fill_nested_static(shape, depth_idx + 1, fill_val));
    }
    return StaticVal{std::move(lst)};
}

bool all_fractions_static(const StaticVal& val) {
    if (val.is_num()) return true;
    if (val.is_list()) {
        for (const auto& item : val.as_list()) {
            if (!all_fractions_static(item)) return false;
        }
        return true;
    }
    return false;
}

bool has_none_static(const StaticVal& val) {
    if (val.is_none()) return true;
    if (val.is_list()) {
        for (const auto& item : val.as_list()) {
            if (has_none_static(item)) return true;
        }
    }
    return false;
}

std::size_t shape_product_capped(const Shape& shape) {
    std::size_t prod = 1;
    for (std::size_t s : shape) {
        if (s == 0) return 0;
        if (prod > MAX_FLATTENED_ELEMENTS / s) return MAX_FLATTENED_ELEMENTS + 1;
        prod *= s;
    }
    return prod;
}

std::unordered_map<std::string, StaticVal> resolve_constant_array_parameters(
    const DomNode& model,
    const std::optional<std::string>& arrays_ns,
    const std::unordered_map<std::string, std::size_t>& size_values,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs) {
    std::unordered_map<std::string, StaticVal> const_arrays;
    const DomNode* params_list = model.first_elem_child("listOfParameters");
    if (params_list == nullptr) return const_arrays;

    auto mutated_ids = collect_mutated_ids(model);
    std::unordered_map<std::string, Shape> const_array_shapes;

    for (const auto& param : params_list->children) {
        if (!param.is_element() || param.local != "parameter") continue;
        auto dims = parse_dimensions_raw(param, arrays_ns, size_values);
        if (dims.empty()) continue;
        std::string pid = trim_copy(param.get_core_attr("id").value_or(""));
        if (pid.empty() || mutated_ids.count(pid) > 0) continue;
        if (ascii_lower(trim_copy(param.get_core_attr("constant").value_or(""))) != "true") {
            continue;
        }
        Shape shape;
        shape.reserve(dims.size());
        for (const auto& d : dims) shape.push_back(d.size);
        const_array_shapes[pid] = shape;

        if (shape_product_capped(shape) > MAX_FLATTENED_ELEMENTS) {
            continue;
        }

        auto raw_val = param.get_core_attr("value");
        if (raw_val.has_value()) {
            auto parsed = BigFraction::try_from_decimal_string(*raw_val);
            if (parsed.has_value()) {
                const_arrays[pid] = fill_nested_static(shape, 0, StaticVal{*parsed});
            }
        }
    }

    const DomNode* ia_list = model.first_elem_child("listOfInitialAssignments");
    if (ia_list != nullptr && !const_array_shapes.empty()) {
        std::unordered_map<std::string, int64_t> empty_dims;
        for (const auto& ia : ia_list->children) {
            if (!ia.is_element() || ia.local != "initialAssignment") continue;
            std::string sym = trim_copy(ia.get_core_attr("symbol").value_or(""));
            auto shape_it = const_array_shapes.find(sym);
            if (shape_it == const_array_shapes.end()) continue;
            const Shape& shape = shape_it->second;
            if (shape_product_capped(shape) > MAX_FLATTENED_ELEMENTS) continue;

            auto dims = parse_dimensions_raw(ia, arrays_ns, size_values);
            auto indices = parse_indices(ia, arrays_ns);
            const DomNode* math_el = ia.first_elem_child("math");
            if (math_el == nullptr) continue;
            auto ec = math_el->elem_children();
            if (ec.size() != 1) continue;
            const DomNode& expr = *ec[0];

            if (dims.empty() && indices.empty()) {
                try {
                    StaticVal val = eval_static_value(
                        expr, empty_dims, const_scalars, const_arrays, func_defs);
                    if (val.is_list() && check_rectangular_static(val) == shape && all_fractions_static(val)) {
                        const_arrays[sym] = std::move(val);
                    } else {
                        const_arrays.erase(sym);
                    }
                } catch (const ArraysFlatteningError&) {
                    const_arrays.erase(sym);
                }
            } else {
                auto sym_idx_it = indices.find("symbol");
                if (sym_idx_it != indices.end() &&
                    !sym_idx_it->second.empty() &&
                    sym_idx_it->second.size() <= shape.size()) {
                    const auto& sym_indices = sym_idx_it->second;
                    Shape remaining_shape(
                        shape.begin() + static_cast<std::ptrdiff_t>(sym_indices.size()), shape.end());
                    StaticVal arr;
                    if (auto arr_it = const_arrays.find(sym); arr_it != const_arrays.end()) {
                        arr = arr_it->second;
                    } else {
                        arr = fill_nested_static(shape, 0, StaticVal{std::monostate{}});
                    }

                    Shape dim_shape;
                    dim_shape.reserve(dims.size());
                    for (const auto& d : dims) dim_shape.push_back(d.size);
                    if (shape_product_capped(dim_shape) > MAX_FLATTENED_ELEMENTS) {
                        const_arrays.erase(sym);
                        continue;
                    }

                    bool ok = true;
                    for_each_cartesian(dim_shape, [&](const Coords& coords) {
                        if (!ok) return;
                        std::unordered_map<std::string, int64_t> dim_env;
                        for (std::size_t k = 0; k < dims.size(); ++k) {
                            if (dims[k].id.has_value()) {
                                dim_env[*dims[k].id] = static_cast<int64_t>(coords[k]);
                            }
                        }
                        try {
                            Coords target_coords;
                            target_coords.reserve(sym_indices.size());
                            for (std::size_t k = 0; k < sym_indices.size(); ++k) {
                                int64_t tc = eval_static_int(
                                    sym_indices[k].math, dim_env, const_scalars, const_arrays, func_defs);
                                if (tc < 0 || static_cast<std::size_t>(tc) >= shape[k]) {
                                    ok = false;
                                    return;
                                }
                                target_coords.push_back(static_cast<std::size_t>(tc));
                            }
                            StaticVal val = eval_static_value(
                                expr, dim_env, const_scalars, const_arrays, func_defs);
                            if (remaining_shape.empty()) {
                                if (!val.is_num()) {
                                    ok = false;
                                    return;
                                }
                            } else {
                                if (!val.is_list() ||
                                    check_rectangular_static(val) != remaining_shape ||
                                    !all_fractions_static(val)) {
                                    ok = false;
                                    return;
                                }
                            }
                            StaticVal* cur = &arr;
                            for (std::size_t k = 0; k + 1 < target_coords.size(); ++k) {
                                cur = &cur->as_list_mut()[target_coords[k]];
                            }
                            cur->as_list_mut()[target_coords.back()] = std::move(val);
                        } catch (const ArraysFlatteningError&) {
                            ok = false;
                        }
                    });
                    if (ok) {
                        const_arrays[sym] = std::move(arr);
                    } else {
                        const_arrays.erase(sym);
                    }
                } else {
                    const_arrays.erase(sym);
                }
            }
        }

        for (auto it = const_arrays.begin(); it != const_arrays.end();) {
            if (has_none_static(it->second)) {
                it = const_arrays.erase(it);
            } else {
                ++it;
            }
        }
    }

    return const_arrays;
}

// ---------------------------------------------------------------------------
// Flattening helpers for rules, initialAssignments, eventAssignments & math
// ---------------------------------------------------------------------------

std::vector<DomNode> flatten_assignment_like(
    const DomNode& element,
    std::string_view attr_name,
    const std::unordered_map<std::string, int64_t>& outer_env,
    const std::optional<std::string>& arrays_ns,
    const std::unordered_map<std::string, std::size_t>& size_values,
    const std::unordered_map<std::string, Shape>& symbol_shapes,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs,
    std::unordered_set<std::string>& seen_targets,
    std::size_t& budget) {
    auto dims = parse_dimensions_raw(element, arrays_ns, size_values);
    auto indices = parse_indices(element, arrays_ns);
    const DomNode* math_el = element.first_elem_child("math");

    std::vector<DomNode> emitted;
    iter_coords(dims, outer_env, budget, [&](const Coords& coords, const auto& dim_env) {
        auto resolved_attr = resolve_indexed_attribute(
            element, attr_name, indices, dim_env, symbol_shapes,
            const_scalars, const_arrays, func_defs, /*allow_partial=*/true);
        const auto& base_or_flat = std::get<0>(resolved_attr);
        const auto& idx_vals = std::get<1>(resolved_attr);
        const auto& remaining_shape = std::get<2>(resolved_attr);

        std::vector<const DomNode*> math_children;
        if (math_el != nullptr) math_children = math_el->elem_children();

        if (math_el == nullptr || math_children.empty()) {
            if (!remaining_shape.empty()) {
                throw ArraysFlatteningError(
                    "<" + element.local + " " + std::string(attr_name) + "=" +
                    python_repr_str(base_or_flat) + "> targeting an unindexed array has empty <math>.");
            }
            if (!seen_targets.insert(base_or_flat).second) {
                throw ArraysFlatteningError(
                    "Duplicate <" + element.local + "> target " + python_repr_str(base_or_flat) +
                    " after array flattening.");
            }
            DomNode clone = element;
            strip_arrays_from_element(clone, arrays_ns);
            rename_cloned_element(clone, coords);
            clone.set_core_attr(std::string(attr_name), base_or_flat);
            emitted.push_back(std::move(clone));
            return;
        }

        if (math_children.size() != 1) {
            throw ArraysFlatteningError(
                "Malformed <math> inside <" + element.local + " " + std::string(attr_name) + "=" +
                python_repr_str(base_or_flat) + ">.");
        }

        std::unordered_map<std::string, Shape> empty_local_shapes;
        MathFlattenVal rhs = flatten_math_node(
            *math_children[0], dim_env, symbol_shapes, empty_local_shapes,
            const_scalars, const_arrays, func_defs);
        Shape rhs_shape = check_rectangular_math(rhs);
        if (rhs_shape != remaining_shape) {
            throw ArraysFlatteningError(
                "Shape mismatch on <" + element.local + " " + std::string(attr_name) + "=" +
                python_repr_str(base_or_flat) + ">: target expects shape " +
                shape_to_string(remaining_shape) + ", math produced " +
                shape_to_string(rhs_shape) + ".");
        }

        if (remaining_shape.empty()) {
            if (!seen_targets.insert(base_or_flat).second) {
                throw ArraysFlatteningError(
                    "Duplicate <" + element.local + "> target " + python_repr_str(base_or_flat) +
                    " after array flattening.");
            }
            DomNode clone = element;
            strip_arrays_from_element(clone, arrays_ns);
            rename_cloned_element(clone, coords);
            clone.set_core_attr(std::string(attr_name), base_or_flat);
            replace_math_child(clone, std::move(rhs.as_elem_mut()));
            emitted.push_back(std::move(clone));
        } else {
            for_each_cartesian(remaining_shape, [&](const Coords& sub_coords) {
                Coords combined = idx_vals;
                combined.insert(combined.end(), sub_coords.begin(), sub_coords.end());
                std::string full_target = flat_id(base_or_flat, combined);
                if (!seen_targets.insert(full_target).second) {
                    throw ArraysFlatteningError(
                        "Duplicate <" + element.local + "> target " + python_repr_str(full_target) +
                        " after array flattening.");
                }
                ++budget;
                if (budget > MAX_FLATTENED_ELEMENTS) {
                    throw ArraysFlatteningError(
                        "Total flattened array element count exceeds limit (" +
                        std::to_string(MAX_FLATTENED_ELEMENTS) + ").");
                }
                Coords full_coords = coords;
                full_coords.insert(full_coords.end(), sub_coords.begin(), sub_coords.end());
                DomNode clone = element;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, full_coords);
                clone.set_core_attr(std::string(attr_name), std::move(full_target));
                replace_math_child(clone, index_nested(rhs, sub_coords));
                emitted.push_back(std::move(clone));
            });
        }
    });

    return emitted;
}

void flatten_scalar_math_container(
    DomNode& container,
    const std::unordered_map<std::string, int64_t>& dim_env,
    const std::optional<std::string>& arrays_ns,
    const std::unordered_map<std::string, Shape>& symbol_shapes,
    const std::unordered_map<std::string, Shape>& local_shapes,
    const std::unordered_map<std::string, BigFraction>& const_scalars,
    const std::unordered_map<std::string, StaticVal>& const_arrays,
    const std::unordered_map<std::string, FunctionDefSpec>& func_defs) {
    if (element_array_children(container, arrays_ns) != std::pair<const DomNode*, const DomNode*>{nullptr, nullptr}) {
        throw ArraysFlatteningError(
            "SBML arrays dimensions/indices are not permitted on <" + container.local + ">.");
    }
    const DomNode* math_el = container.first_elem_child("math");
    if (math_el == nullptr) return;
    auto math_children = math_el->elem_children();
    if (math_children.empty()) return;
    if (math_children.size() != 1) {
        throw ArraysFlatteningError("Malformed <math> inside <" + container.local + ">.");
    }
    MathFlattenVal flattened = flatten_math_node(
        *math_children[0], dim_env, symbol_shapes, local_shapes,
        const_scalars, const_arrays, func_defs);
    if (!flattened.is_elem()) {
        throw ArraysFlatteningError(
            "Array value is not allowed in scalar <" + container.local + "> math.");
    }
    replace_math_child(container, std::move(flattened.as_elem_mut()));
}

void validate_dimension_sid_collisions(
    const DomNode& elem,
    const std::string& arrays_ns,
    const std::unordered_set<std::string>& model_base_sids) {
    if (is_opaque_core_container(elem)) return;
    if (elem.ns_uri == arrays_ns && elem.local == "dimension") {
        auto dim_id = elem.get_arrays_attr(arrays_ns, "id");
        if (dim_id.has_value()) {
            std::string trimmed = trim_copy(*dim_id);
            if (!trimmed.empty() && model_base_sids.count(trimmed) > 0) {
                throw ArraysFlatteningError(
                    "arrays:dimension id=" + python_repr_str(trimmed) +
                    " collides with an existing model SId.");
            }
        }
    }
    for (const auto& ch : elem.children) {
        if (ch.is_element()) {
            validate_dimension_sid_collisions(ch, arrays_ns, model_base_sids);
        }
    }
}

void final_safety_sweep(const DomNode& elem, bool is_root) {
    if (!is_root && is_opaque_core_container(elem)) return;
    if (is_arrays_namespace(elem.ns_uri)) {
        throw ArraysFlatteningError(
            "Unflattened SBML arrays element <" + elem.local + "> remained.");
    }
    for (const auto& a : elem.attrs) {
        if (is_arrays_namespace(a.ns_uri)) {
            throw ArraysFlatteningError(
                "Unflattened SBML arrays attribute " + python_repr_str(a.local) + " remained.");
        }
    }
    std::string local = ascii_lower(elem.local);
    if (local == "vector" || is_selector_operator(elem)) {
        throw ArraysFlatteningError(
            "Unflattened MathML <" + local + "> remained outside supported contexts.");
    }
    for (const auto& ch : elem.children) {
        if (ch.is_element()) {
            final_safety_sweep(ch, false);
        }
    }
}

// ---------------------------------------------------------------------------
// Core DOM flattener
// ---------------------------------------------------------------------------

void flatten_arrays_dom_in_place(DomNode& root) {
    std::optional<std::string> arrays_ns = detect_arrays_namespace(root);

    DomNode* model = root.first_elem_child_mut("model");
    if (model == nullptr) {
        throw ArraysFlatteningError("SBML document has no <model> element.");
    }

    const std::pair<const DomNode*, const DomNode*> empty_arr{nullptr, nullptr};
    if (element_array_children(root, arrays_ns) != empty_arr) {
        throw ArraysFlatteningError("SBML arrays dimensions/indices are not permitted on <sbml>.");
    }
    if (element_array_children(*model, arrays_ns) != empty_arr) {
        throw ArraysFlatteningError("SBML arrays dimensions/indices are not permitted on <model>.");
    }
    for (const auto& child : model->children) {
        if (child.is_element() && child.local.rfind("listOf", 0) == 0) {
            if (element_array_children(child, arrays_ns) != empty_arr) {
                throw ArraysFlatteningError(
                    "SBML arrays dimensions/indices are not permitted on <" + child.local + ">.");
            }
        }
    }

    if (const DomNode* unit_defs = model->first_elem_child("listOfUnitDefinitions")) {
        std::function<void(const DomNode&)> check_ud = [&](const DomNode& el) {
            if (is_arrays_namespace(el.ns_uri)) {
                throw ArraysFlatteningError(
                    "SBML arrays constructs are not permitted inside <listOfUnitDefinitions>.");
            }
            for (const auto& ch : el.children) {
                if (ch.is_element()) check_ud(ch);
            }
        };
        check_ud(*unit_defs);
    }

    auto func_defs = collect_function_definitions(*model, arrays_ns);
    auto resolved_scalars = resolve_constant_scalar_parameters(*model, arrays_ns, func_defs);
    const auto& const_scalars = resolved_scalars.first;
    const auto& size_values = resolved_scalars.second;
    auto const_arrays = resolve_constant_array_parameters(*model, arrays_ns, size_values, const_scalars, func_defs);

    // Pass 1: Collect array shapes for all model-level SIds and check collisions.
    std::unordered_map<std::string, Shape> symbol_shapes;
    std::vector<std::pair<std::string, Shape>> all_named_shapes;

    auto register_named = [&](const DomNode& elem, Shape shape, bool in_math) {
        std::string sid = trim_copy(elem.get_core_attr("id").value_or(""));
        if (sid.empty()) return;
        if (in_math) symbol_shapes[sid] = shape;
        all_named_shapes.emplace_back(std::move(sid), std::move(shape));
    };

    const std::tuple<const char*, const char*, bool> named_lists[] = {
        {"listOfCompartments", "compartment", true},
        {"listOfSpecies", "species", true},
        {"listOfParameters", "parameter", true},
        {"listOfEvents", "event", false},
    };
    for (const auto& [list_name, item_name, in_math] : named_lists) {
        if (const DomNode* container = model->first_elem_child(list_name)) {
            for (const auto& item : container->children) {
                if (!item.is_element() || item.local != item_name) continue;
                auto dims = parse_dimensions_raw(item, arrays_ns, size_values);
                Shape s;
                s.reserve(dims.size());
                for (const auto& d : dims) s.push_back(d.size);
                register_named(item, std::move(s), in_math);
            }
        }
    }

    DomNode* reactions_container = model->first_elem_child_mut("listOfReactions");
    if (reactions_container != nullptr) {
        for (const auto& rxn : reactions_container->children) {
            if (!rxn.is_element() || rxn.local != "reaction") continue;
            auto rxn_dims = parse_dimensions_raw(rxn, arrays_ns, size_values);
            Shape rxn_shape;
            rxn_shape.reserve(rxn_dims.size());
            for (const auto& d : rxn_dims) rxn_shape.push_back(d.size);
            register_named(rxn, rxn_shape, true);

            for (const char* ref_list_name : {"listOfReactants", "listOfProducts"}) {
                if (const DomNode* ref_list = rxn.first_elem_child(ref_list_name)) {
                    for (const auto& sr : ref_list->children) {
                        if (!sr.is_element() || sr.local != "speciesReference") continue;
                        auto sr_dims = parse_dimensions_raw(sr, arrays_ns, size_values);
                        Shape sr_shape = rxn_shape;
                        for (const auto& d : sr_dims) sr_shape.push_back(d.size);
                        register_named(sr, std::move(sr_shape), true);
                    }
                }
            }
        }
    }

    for (const auto& [fn_id, _] : func_defs) {
        (void)_;
        all_named_shapes.emplace_back(fn_id, Shape{});
    }

    std::unordered_set<std::string> model_base_sids;
    for (const auto& [base_id, _] : all_named_shapes) {
        (void)_;
        model_base_sids.insert(base_id);
    }

    std::unordered_set<std::string> seen_sids;
    for (const auto& named_entry : all_named_shapes) {
        const auto& base_id = named_entry.first;
        const auto& shape = named_entry.second;
        if (shape.empty()) {
            if (!seen_sids.insert(base_id).second) {
                throw ArraysFlatteningError(
                    "Duplicate model SId " + python_repr_str(base_id) +
                    " encountered during arrays flattening.");
            }
        }
    }
    for (const auto& named_entry : all_named_shapes) {
        const auto& base_id = named_entry.first;
        const auto& shape = named_entry.second;
        if (!shape.empty()) {
            if (shape_product_capped(shape) > MAX_FLATTENED_ELEMENTS) {
                throw ArraysFlatteningError(
                    "Arrayed symbol " + python_repr_str(base_id) + " with shape " +
                    shape_to_string(shape) + " exceeds flattening limit (" +
                    std::to_string(MAX_FLATTENED_ELEMENTS) + ").");
            }
            for_each_cartesian(shape, [&](const Coords& coords) {
                std::string fid = flat_id(base_id, coords);
                if (!seen_sids.insert(fid).second) {
                    throw ArraysFlatteningError(
                        "Flattened array ID " + python_repr_str(fid) + " (from " +
                        python_repr_str(base_id) + ") collides with another model identifier.");
                }
            });
        }
    }

    if (arrays_ns.has_value()) {
        validate_dimension_sid_collisions(*model, *arrays_ns, model_base_sids);
    }

    std::size_t budget = 0;
    std::unordered_map<std::string, int64_t> empty_env;
    std::unordered_map<std::string, Shape> empty_local_shapes;

    // Pass 2: Flatten each model list in place.
    // 2a. Compartments
    if (DomNode* comp_list = model->first_elem_child_mut("listOfCompartments")) {
        std::vector<DomNode> new_comps;
        for (const auto& comp : comp_list->children) {
            if (!comp.is_element()) continue;
            if (comp.local != "compartment") {
                new_comps.push_back(comp);
                continue;
            }
            auto dims = parse_dimensions_raw(comp, arrays_ns, size_values);
            parse_indices(comp, arrays_ns);
            iter_coords(dims, empty_env, budget, [&](const Coords& coords, const auto&) {
                DomNode clone = comp;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, coords);
                new_comps.push_back(std::move(clone));
            });
        }
        comp_list->replace_elem_children(std::move(new_comps));
    }

    // 2b. Species
    if (DomNode* species_list = model->first_elem_child_mut("listOfSpecies")) {
        std::vector<DomNode> new_species;
        for (const auto& sp : species_list->children) {
            if (!sp.is_element()) continue;
            if (sp.local != "species") {
                new_species.push_back(sp);
                continue;
            }
            auto dims = parse_dimensions_raw(sp, arrays_ns, size_values);
            auto indices = parse_indices(sp, arrays_ns);
            iter_coords(dims, empty_env, budget, [&](const Coords& coords, const auto& dim_env) {
                DomNode clone = sp;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, coords);
                if (sp.get_core_attr("compartment").has_value()) {
                    auto [comp_id, _c, _s] = resolve_indexed_attribute(
                        sp, "compartment", indices, dim_env, symbol_shapes,
                        const_scalars, const_arrays, func_defs);
                    (void)_c;
                    (void)_s;
                    clone.set_core_attr("compartment", std::move(comp_id));
                }
                if (sp.get_core_attr("conversionFactor").has_value()) {
                    auto [cf_id, _c, _s] = resolve_indexed_attribute(
                        sp, "conversionFactor", indices, dim_env, symbol_shapes,
                        const_scalars, const_arrays, func_defs);
                    (void)_c;
                    (void)_s;
                    clone.set_core_attr("conversionFactor", std::move(cf_id));
                }
                new_species.push_back(std::move(clone));
            });
        }
        species_list->replace_elem_children(std::move(new_species));
    }

    // 2c. Parameters
    if (DomNode* params_list = model->first_elem_child_mut("listOfParameters")) {
        std::vector<DomNode> new_params;
        for (const auto& param : params_list->children) {
            if (!param.is_element()) continue;
            if (param.local != "parameter") {
                new_params.push_back(param);
                continue;
            }
            auto dims = parse_dimensions_raw(param, arrays_ns, size_values);
            parse_indices(param, arrays_ns);
            iter_coords(dims, empty_env, budget, [&](const Coords& coords, const auto&) {
                DomNode clone = param;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, coords);
                new_params.push_back(std::move(clone));
            });
        }
        params_list->replace_elem_children(std::move(new_params));
    }

    // 2d. InitialAssignments
    if (DomNode* ia_list = model->first_elem_child_mut("listOfInitialAssignments")) {
        std::unordered_set<std::string> seen_ia_symbols;
        std::vector<DomNode> new_ias;
        for (const auto& ia : ia_list->children) {
            if (!ia.is_element()) continue;
            if (ia.local != "initialAssignment") {
                new_ias.push_back(ia);
                continue;
            }
            auto part = flatten_assignment_like(
                ia, "symbol", empty_env, arrays_ns, size_values, symbol_shapes,
                const_scalars, const_arrays, func_defs, seen_ia_symbols, budget);
            for (auto& p : part) new_ias.push_back(std::move(p));
        }
        ia_list->replace_elem_children(std::move(new_ias));
    }

    // 2e. Rules
    if (DomNode* rules_list = model->first_elem_child_mut("listOfRules")) {
        std::unordered_set<std::string> seen_rule_vars;
        std::vector<DomNode> new_rules;
        for (const auto& rule : rules_list->children) {
            if (!rule.is_element()) continue;
            if (rule.local == "assignmentRule" || rule.local == "rateRule") {
                auto part = flatten_assignment_like(
                    rule, "variable", empty_env, arrays_ns, size_values, symbol_shapes,
                    const_scalars, const_arrays, func_defs, seen_rule_vars, budget);
                for (auto& p : part) new_rules.push_back(std::move(p));
            } else if (rule.local == "algebraicRule") {
                auto dims = parse_dimensions_raw(rule, arrays_ns, size_values);
                parse_indices(rule, arrays_ns);
                iter_coords(dims, empty_env, budget, [&](const Coords& coords, const auto& dim_env) {
                    DomNode clone = rule;
                    strip_arrays_from_element(clone, arrays_ns);
                    rename_cloned_element(clone, coords);
                    flatten_scalar_math_container(
                        clone, dim_env, arrays_ns, symbol_shapes, empty_local_shapes,
                        const_scalars, const_arrays, func_defs);
                    new_rules.push_back(std::move(clone));
                });
            } else {
                new_rules.push_back(rule);
            }
        }
        rules_list->replace_elem_children(std::move(new_rules));
    }

    // 2f. Reactions
    if (reactions_container != nullptr) {
        std::vector<DomNode> new_reactions;
        for (const auto& rxn : reactions_container->children) {
            if (!rxn.is_element()) continue;
            if (rxn.local != "reaction") {
                new_reactions.push_back(rxn);
                continue;
            }
            auto rxn_dims = parse_dimensions_raw(rxn, arrays_ns, size_values);
            auto rxn_indices = parse_indices(rxn, arrays_ns);
            iter_coords(rxn_dims, empty_env, budget, [&](const Coords& rxn_coords, const auto& rxn_env) {
                DomNode clone = rxn;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, rxn_coords);
                if (rxn.get_core_attr("compartment").has_value()) {
                    auto [comp_id, _c, _s] = resolve_indexed_attribute(
                        rxn, "compartment", rxn_indices, rxn_env, symbol_shapes,
                        const_scalars, const_arrays, func_defs);
                    (void)_c;
                    (void)_s;
                    clone.set_core_attr("compartment", std::move(comp_id));
                }

                for (const char* ref_list_name : {"listOfReactants", "listOfProducts"}) {
                    DomNode* ref_list = clone.first_elem_child_mut(ref_list_name);
                    if (ref_list == nullptr) continue;
                    if (element_array_children(*ref_list, arrays_ns) != empty_arr) {
                        throw ArraysFlatteningError(
                            std::string("arrays constructs are not permitted on <") +
                            ref_list_name + ">.");
                    }
                    std::vector<DomNode> new_refs;
                    for (const auto& sr : ref_list->children) {
                        if (!sr.is_element()) continue;
                        if (sr.local != "speciesReference") {
                            new_refs.push_back(sr);
                            continue;
                        }
                        auto sr_dims = parse_dimensions_raw(sr, arrays_ns, size_values);
                        auto sr_indices = parse_indices(sr, arrays_ns);
                        iter_coords(sr_dims, rxn_env, budget, [&](const Coords& sr_coords, const auto& sr_env) {
                            DomNode sr_clone = sr;
                            strip_arrays_from_element(sr_clone, arrays_ns);
                            Coords combined_coords = rxn_coords;
                            combined_coords.insert(combined_coords.end(), sr_coords.begin(), sr_coords.end());
                            rename_cloned_element(sr_clone, combined_coords);
                            auto [sp_id, _c, _s] = resolve_indexed_attribute(
                                sr, "species", sr_indices, sr_env, symbol_shapes,
                                const_scalars, const_arrays, func_defs);
                            (void)_c;
                            (void)_s;
                            sr_clone.set_core_attr("species", std::move(sp_id));
                            if (DomNode* stoich_math = sr_clone.first_elem_child_mut("stoichiometryMath")) {
                                flatten_scalar_math_container(
                                    *stoich_math, sr_env, arrays_ns, symbol_shapes,
                                    empty_local_shapes, const_scalars, const_arrays, func_defs);
                            }
                            new_refs.push_back(std::move(sr_clone));
                        });
                    }
                    ref_list->replace_elem_children(std::move(new_refs));
                }

                if (DomNode* mod_list = clone.first_elem_child_mut("listOfModifiers")) {
                    if (element_array_children(*mod_list, arrays_ns) != empty_arr) {
                        throw ArraysFlatteningError(
                            "arrays constructs are not permitted on <listOfModifiers>.");
                    }
                    std::vector<DomNode> new_mods;
                    for (const auto& mod : mod_list->children) {
                        if (!mod.is_element()) continue;
                        if (mod.local != "modifierSpeciesReference") {
                            new_mods.push_back(mod);
                            continue;
                        }
                        auto mod_dims = parse_dimensions_raw(mod, arrays_ns, size_values);
                        auto mod_indices = parse_indices(mod, arrays_ns);
                        iter_coords(mod_dims, rxn_env, budget, [&](const Coords& mod_coords, const auto& mod_env) {
                            DomNode mod_clone = mod;
                            strip_arrays_from_element(mod_clone, arrays_ns);
                            Coords combined_coords = rxn_coords;
                            combined_coords.insert(combined_coords.end(), mod_coords.begin(), mod_coords.end());
                            rename_cloned_element(mod_clone, combined_coords);
                            auto [sp_id, _c, _s] = resolve_indexed_attribute(
                                mod, "species", mod_indices, mod_env, symbol_shapes,
                                const_scalars, const_arrays, func_defs);
                            (void)_c;
                            (void)_s;
                            mod_clone.set_core_attr("species", std::move(sp_id));
                            new_mods.push_back(std::move(mod_clone));
                        });
                    }
                    mod_list->replace_elem_children(std::move(new_mods));
                }

                if (DomNode* kinetic_law = clone.first_elem_child_mut("kineticLaw")) {
                    std::unordered_map<std::string, Shape> local_shapes;
                    std::unordered_set<std::string> local_seen;
                    auto rxn_const_scalars = const_scalars;
                    auto rxn_const_arrays = const_arrays;

                    if (DomNode* lp_list = kinetic_law->first_elem_child_mut("listOfLocalParameters")) {
                        if (element_array_children(*lp_list, arrays_ns) != empty_arr) {
                            throw ArraysFlatteningError(
                                "arrays constructs are not permitted on <listOfLocalParameters>.");
                        }
                        std::vector<DomNode> new_lps;
                        for (const auto& lp : lp_list->children) {
                            if (!lp.is_element()) continue;
                            if (lp.local != "localParameter") {
                                new_lps.push_back(lp);
                                continue;
                            }
                            auto lp_dims = parse_dimensions_raw(lp, arrays_ns, size_values);
                            parse_indices(lp, arrays_ns);
                            Shape lp_shape;
                            lp_shape.reserve(lp_dims.size());
                            for (const auto& d : lp_dims) lp_shape.push_back(d.size);

                            std::string lp_id = trim_copy(lp.get_core_attr("id").value_or(""));
                            if (!lp_id.empty()) {
                                local_shapes[lp_id] = lp_shape;
                                rxn_const_scalars.erase(lp_id);
                                rxn_const_arrays.erase(lp_id);
                                auto raw_lp_val = lp.get_core_attr("value");
                                if (raw_lp_val.has_value()) {
                                    auto lp_frac = BigFraction::try_from_decimal_string(*raw_lp_val);
                                    if (lp_frac.has_value()) {
                                        if (lp_shape.empty()) {
                                            rxn_const_scalars[lp_id] = *lp_frac;
                                        } else if (shape_product_capped(lp_shape) <= MAX_FLATTENED_ELEMENTS) {
                                            rxn_const_arrays[lp_id] = fill_nested_static(
                                                lp_shape, 0, StaticVal{*lp_frac});
                                        }
                                    }
                                }
                            }

                            iter_coords(lp_dims, rxn_env, budget, [&](const Coords& lp_coords, const auto&) {
                                DomNode lp_clone = lp;
                                strip_arrays_from_element(lp_clone, arrays_ns);
                                rename_cloned_element(lp_clone, lp_coords);
                                std::string flat_lp_id = trim_copy(lp_clone.get_core_attr("id").value_or(""));
                                if (!flat_lp_id.empty() && !local_seen.insert(flat_lp_id).second) {
                                    throw ArraysFlatteningError(
                                        "Flattened localParameter ID " + python_repr_str(flat_lp_id) +
                                        " collides within reaction.");
                                }
                                new_lps.push_back(std::move(lp_clone));
                            });
                        }
                        lp_list->replace_elem_children(std::move(new_lps));
                    }

                    flatten_scalar_math_container(
                        *kinetic_law, rxn_env, arrays_ns, symbol_shapes, local_shapes,
                        rxn_const_scalars, rxn_const_arrays, func_defs);
                }

                new_reactions.push_back(std::move(clone));
            });
        }
        reactions_container->replace_elem_children(std::move(new_reactions));
    }

    // 2g. Events
    if (DomNode* events_list = model->first_elem_child_mut("listOfEvents")) {
        std::vector<DomNode> new_events;
        for (const auto& ev : events_list->children) {
            if (!ev.is_element()) continue;
            if (ev.local != "event") {
                new_events.push_back(ev);
                continue;
            }
            auto ev_dims = parse_dimensions_raw(ev, arrays_ns, size_values);
            parse_indices(ev, arrays_ns);
            iter_coords(ev_dims, empty_env, budget, [&](const Coords& ev_coords, const auto& ev_env) {
                DomNode clone = ev;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, ev_coords);

                for (const char* sub_name : {"trigger", "delay", "priority"}) {
                    if (DomNode* sub = clone.first_elem_child_mut(sub_name)) {
                        flatten_scalar_math_container(
                            *sub, ev_env, arrays_ns, symbol_shapes, empty_local_shapes,
                            const_scalars, const_arrays, func_defs);
                    }
                }

                if (DomNode* ea_list = clone.first_elem_child_mut("listOfEventAssignments")) {
                    if (element_array_children(*ea_list, arrays_ns) != empty_arr) {
                        throw ArraysFlatteningError(
                            "arrays constructs are not permitted on <listOfEventAssignments>.");
                    }
                    std::unordered_set<std::string> seen_ea_vars;
                    std::vector<DomNode> new_eas;
                    for (const auto& ea : ea_list->children) {
                        if (!ea.is_element()) continue;
                        if (ea.local != "eventAssignment") {
                            new_eas.push_back(ea);
                            continue;
                        }
                        auto part = flatten_assignment_like(
                            ea, "variable", ev_env, arrays_ns, size_values, symbol_shapes,
                            const_scalars, const_arrays, func_defs, seen_ea_vars, budget);
                        for (auto& p : part) new_eas.push_back(std::move(p));
                    }
                    ea_list->replace_elem_children(std::move(new_eas));
                }

                new_events.push_back(std::move(clone));
            });
        }
        events_list->replace_elem_children(std::move(new_events));
    }

    // 2h. Constraints
    if (DomNode* constraints_list = model->first_elem_child_mut("listOfConstraints")) {
        std::vector<DomNode> new_constraints;
        for (const auto& constraint : constraints_list->children) {
            if (!constraint.is_element()) continue;
            if (constraint.local != "constraint") {
                new_constraints.push_back(constraint);
                continue;
            }
            auto dims = parse_dimensions_raw(constraint, arrays_ns, size_values);
            parse_indices(constraint, arrays_ns);
            iter_coords(dims, empty_env, budget, [&](const Coords& coords, const auto& dim_env) {
                DomNode clone = constraint;
                strip_arrays_from_element(clone, arrays_ns);
                rename_cloned_element(clone, coords);
                flatten_scalar_math_container(
                    clone, dim_env, arrays_ns, symbol_shapes, empty_local_shapes,
                    const_scalars, const_arrays, func_defs);
                new_constraints.push_back(std::move(clone));
            });
        }
        constraints_list->replace_elem_children(std::move(new_constraints));
    }

    // 2i. FunctionDefinitions
    if (DomNode* fns_list = model->first_elem_child_mut("listOfFunctionDefinitions")) {
        for (auto& fn : fns_list->children) {
            if (!fn.is_element() || fn.local != "functionDefinition") continue;
            flatten_scalar_math_container(
                fn, empty_env, arrays_ns, symbol_shapes, empty_local_shapes,
                const_scalars, const_arrays, func_defs);
        }
    }

    // Strip root arrays:* attributes (such as arrays:required) and unused xmlns:arrays declarations.
    root.attrs.erase(
        std::remove_if(root.attrs.begin(), root.attrs.end(),
                       [](const DomAttr& a) { return is_arrays_namespace(a.ns_uri); }),
        root.attrs.end());
    strip_arrays_xmlns_recursive(root, true);

    // Final safety sweep
    final_safety_sweep(root, true);
}

SBMLImportWarning make_arrays_flattened_warning() {
    return SBMLImportWarning{
        "arraysFlattened",
        "SBML arrays package was statically flattened before Atomizer import.",
        1,
        "info",
    };
}

SBMLImportWarning make_arrays_failure_warning(std::string message) {
    return SBMLImportWarning{
        "arraysFlattening",
        std::move(message),
        1,
        "dropped",
    };
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

bool has_arrays_constructs(const TiXmlElement* root) {
    if (root == nullptr) return false;
    XmlNsScope parent_scope;
    if (const TiXmlNode* parent = root->Parent()) {
        if (const TiXmlElement* pe = parent->ToElement()) {
            parent_scope = resolve_ns_scope(pe);
        }
    }
    DomNode dom_root = build_dom_from_tinyxml(root, parent_scope);
    return has_arrays_constructs_dom(dom_root, true);
}

bool has_arrays_constructs(const XmlDocument& doc) {
    return has_arrays_constructs(doc.root());
}

namespace {

bool contains_ascii_ci(std::string_view haystack, std::string_view needle_lower) noexcept {
    if (needle_lower.empty() || haystack.size() < needle_lower.size()) return false;
    const std::size_t limit = haystack.size() - needle_lower.size();
    const char firstLower = needle_lower[0];
    const char firstUpper = (firstLower >= 'a' && firstLower <= 'z')
                                ? static_cast<char>(firstLower - 'a' + 'A')
                                : firstLower;
    for (std::size_t i = 0; i <= limit; ++i) {
        const char ch = haystack[i];
        if (ch != firstLower && ch != firstUpper) continue;
        bool match = true;
        for (std::size_t j = 1; j < needle_lower.size(); ++j) {
            unsigned char hc = static_cast<unsigned char>(haystack[i + j]);
            if (hc >= 'A' && hc <= 'Z') hc = static_cast<unsigned char>(hc - 'A' + 'a');
            if (static_cast<char>(hc) != needle_lower[j]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

} // namespace

bool has_arrays_constructs(std::string_view sbml_xml) {
    if (sbml_xml.find('\0') == std::string_view::npos &&
        !contains_ascii_ci(sbml_xml, "arrays") &&
        !contains_ascii_ci(sbml_xml, "vector") &&
        !contains_ascii_ci(sbml_xml, "selector")) {
        return false;
    }
    XmlDocument doc;
    std::string err;
    if (!doc.parse(sbml_xml, err)) {
        return false;
    }
    return has_arrays_constructs(doc.root());
}

std::string flatten_arrays_sbml(
    std::string_view sbml_xml,
    std::vector<SBMLImportWarning>* warnings) {
    XmlDocument doc;
    std::string xml_err;
    if (!doc.parse(sbml_xml, xml_err)) {
        throw ArraysFlatteningError("Invalid SBML XML: " + xml_err);
    }
    const TiXmlElement* tiny_root = doc.root();
    if (tiny_root == nullptr) {
        throw ArraysFlatteningError("Invalid SBML XML: missing root element");
    }

    DomNode dom_root = build_dom_from_tinyxml(tiny_root, XmlNsScope{});
    (void)detect_arrays_namespace(dom_root);
    if (!has_arrays_constructs_dom(dom_root, true)) {
        return std::string(sbml_xml);
    }

    flatten_arrays_dom_in_place(dom_root);
    if (warnings != nullptr) {
        warnings->push_back(make_arrays_flattened_warning());
    }
    return serialize_sbml_document(dom_root);
}

ArraysFlattenResult flatten_arrays_package(std::string_view sbml_xml) {
    ArraysFlattenResult result;
    result.sbml_xml = std::string(sbml_xml);

    if (!has_arrays_constructs(sbml_xml)) {
        return result;
    }
    try {
        result.sbml_xml = flatten_arrays_sbml(sbml_xml, &result.warnings);
        result.flattened_any = true;
        return result;
    } catch (const ArraysFlatteningError& exc) {
        result.sbml_xml = std::string(sbml_xml);
        result.warnings.clear();
        std::string msg = std::string("SBML arrays flattening failed: ") + exc.what();
        result.error = msg;
        result.warnings.push_back(make_arrays_failure_warning(std::move(msg)));
        return result;
    }
}

ArraysFlattenResult flatten_arrays_package(const TiXmlElement* root) {
    ArraysFlattenResult result;
    if (root == nullptr) {
        std::string msg = "SBML arrays flattening failed: Invalid SBML XML: null root element";
        result.error = msg;
        result.warnings.push_back(make_arrays_failure_warning(std::move(msg)));
        return result;
    }

    XmlNsScope parent_scope;
    if (const TiXmlNode* parent = root->Parent()) {
        if (const TiXmlElement* pe = parent->ToElement()) {
            parent_scope = resolve_ns_scope(pe);
        }
    }
    DomNode dom_root = build_dom_from_tinyxml(root, parent_scope);
    std::string original_xml = serialize_sbml_document(dom_root);
    result.sbml_xml = original_xml;

    if (!has_arrays_constructs_dom(dom_root, true)) {
        return result;
    }
    try {
        (void)detect_arrays_namespace(dom_root);
        flatten_arrays_dom_in_place(dom_root);
        result.sbml_xml = serialize_sbml_document(dom_root);
        result.flattened_any = true;
        result.warnings.push_back(make_arrays_flattened_warning());
        return result;
    } catch (const ArraysFlatteningError& exc) {
        result.sbml_xml = std::move(original_xml);
        result.warnings.clear();
        std::string msg = std::string("SBML arrays flattening failed: ") + exc.what();
        result.error = msg;
        result.warnings.push_back(make_arrays_failure_warning(std::move(msg)));
        return result;
    }
}

ArraysFlattenResult flatten_arrays_package(const XmlDocument& doc) {
    if (!doc.normalized_xml().empty()) {
        return flatten_arrays_package(std::string_view(doc.normalized_xml()));
    }
    return flatten_arrays_package(doc.root());
}

} // namespace bng::atomizer
