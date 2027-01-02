#include "atomizer/archive.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <unordered_map>

#include "atomizer/xml_dom.hpp"

namespace bng::atomizer {

namespace {

constexpr std::size_t kRatioCheckMinBytes = 1024ULL * 1024ULL; // 1 MiB
constexpr uint32_t kSigEocd = 0x06054b50U;
constexpr uint32_t kSigCd = 0x02014b50U;
constexpr uint32_t kSigLfh = 0x04034b50U;

uint16_t read_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32(p)) |
           (static_cast<uint64_t>(read_u32(p + 4)) << 32);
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

bool ends_with_ci(std::string_view s, std::string_view suffix) noexcept {
    if (s.size() < suffix.size()) return false;
    std::size_t off = s.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

int hex_val(char c) noexcept {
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
            int hi = hex_val(s[i + 1]);
            int lo = hex_val(s[i + 2]);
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

std::string posix_normpath_relative(std::string_view raw) {
    std::vector<std::string_view> stack;
    std::size_t i = 0;
    while (i < raw.size()) {
        while (i < raw.size() && raw[i] == '/') ++i;
        if (i >= raw.size()) break;
        std::size_t j = i;
        while (j < raw.size() && raw[j] != '/') ++j;
        std::string_view part = raw.substr(i, j - i);
        if (part == ".") {
            // skip
        } else if (part == "..") {
            if (!stack.empty() && stack.back() != "..") {
                stack.pop_back();
            } else {
                stack.push_back("..");
            }
        } else {
            stack.push_back(part);
        }
        i = j;
    }
    if (stack.empty()) return ".";
    std::string out;
    for (std::size_t k = 0; k < stack.size(); ++k) {
        if (k > 0) out.push_back('/');
        out.append(stack[k]);
    }
    return out;
}

std::string posix_dirname(std::string_view path) {
    std::size_t slash = path.rfind('/');
    if (slash == std::string_view::npos) return {};
    return std::string(path.substr(0, slash));
}

std::string posix_join(std::string_view base, std::string_view rel) {
    if (rel.empty()) return std::string(base);
    if (rel.front() == '/') return std::string(rel);
    if (base.empty()) return std::string(rel);
    if (base.back() == '/') return std::string(base) + std::string(rel);
    return std::string(base) + "/" + std::string(rel);
}

std::string normalise_member_name(std::string_view name) {
    std::string decoded = url_unquote(name);
    for (char& c : decoded) {
        if (c == '\\') c = '/';
    }
    std::string_view sv(decoded);
    while (!sv.empty() && sv.front() == '/') {
        sv.remove_prefix(1);
    }
    std::string normed = posix_normpath_relative(sv);
    if (normed == "." || normed == ".." || normed.compare(0, 3, "../") == 0) {
        return {};
    }
    return normed;
}

std::string format_ratio_error(std::string_view archive_label,
                               std::string_view filename,
                               uint64_t uncomp,
                               uint64_t comp) {
    char buf[32];
    double ratio = static_cast<double>(uncomp) / static_cast<double>(comp);
    std::snprintf(buf, sizeof(buf), "%.1fx", ratio);
    return std::string(archive_label) + " archive member '" + std::string(filename) +
           "' exceeds maximum decompression ratio (" + buf + " > 200x)";
}

// ---------------------------------------------------------------------------
// RFC 1951 DEFLATE Decompressor (mark-adler/puff style canonical Huffman)
// ---------------------------------------------------------------------------

struct HuffmanTable {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<int> symbol;
};

int build_huffman(HuffmanTable& h, const int* lengths, int num_syms) {
    h.count.fill(0);
    h.symbol.assign(static_cast<std::size_t>(num_syms), 0);

    for (int sym = 0; sym < num_syms; ++sym) {
        int len = lengths[sym];
        if (len < 0 || len > HuffmanTable::kMaxBits) {
            return -1;
        }
        h.count[static_cast<std::size_t>(len)] += 1;
    }
    if (h.count[0] == num_syms) {
        return 0; // empty tree (valid for unused distance alphabet)
    }

    int left = 1;
    for (int len = 1; len <= HuffmanTable::kMaxBits; ++len) {
        left <<= 1;
        left -= h.count[static_cast<std::size_t>(len)];
        if (left < 0) {
            return left; // oversubscribed
        }
    }

    std::array<int, HuffmanTable::kMaxBits + 1> offs{};
    for (int len = 1; len < HuffmanTable::kMaxBits; ++len) {
        offs[static_cast<std::size_t>(len + 1)] =
            offs[static_cast<std::size_t>(len)] + h.count[static_cast<std::size_t>(len)];
    }

    for (int sym = 0; sym < num_syms; ++sym) {
        int len = lengths[sym];
        if (len != 0) {
            h.symbol[static_cast<std::size_t>(offs[static_cast<std::size_t>(len)]++)] = sym;
        }
    }
    return left;
}

class BitReader {
public:
    BitReader(const uint8_t* data, std::size_t size) noexcept
        : data_(data), size_(size) {}

    uint32_t read_bits(int need) {
        uint32_t val = bit_buf_;
        while (bit_cnt_ < need) {
            if (pos_ >= size_) {
                throw std::runtime_error("Unexpected end of DEFLATE stream");
            }
            val |= static_cast<uint32_t>(data_[pos_++]) << bit_cnt_;
            bit_cnt_ += 8;
        }
        bit_buf_ = val >> need;
        bit_cnt_ -= need;
        return val & ((1U << need) - 1U);
    }

    int decode(const HuffmanTable& h) {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= HuffmanTable::kMaxBits; ++len) {
            code |= static_cast<int>(read_bits(1));
            int cnt = h.count[static_cast<std::size_t>(len)];
            if (code - cnt < first) {
                return h.symbol[static_cast<std::size_t>(index + (code - first))];
            }
            index += cnt;
            first += cnt;
            first <<= 1;
            code <<= 1;
        }
        throw std::runtime_error("Invalid DEFLATE Huffman code");
    }

    void align_to_byte() noexcept {
        bit_buf_ = 0;
        bit_cnt_ = 0;
    }

    void copy_stored(std::size_t len,
                     std::vector<uint8_t>& out,
                     const std::function<void(std::size_t)>& check_bytes) {
        align_to_byte();
        if (len > size_ - pos_) {
            throw std::runtime_error("Truncated stored DEFLATE block");
        }
        check_bytes(len);
        out.insert(out.end(), data_ + pos_, data_ + pos_ + len);
        pos_ += len;
    }

    uint16_t read_aligned_u16() {
        align_to_byte();
        if (size_ - pos_ < 2) {
            throw std::runtime_error("Truncated stored DEFLATE header");
        }
        uint16_t v = read_u16(data_ + pos_);
        pos_ += 2;
        return v;
    }

    uint16_t read_next_u16_aligned() {
        if (size_ - pos_ < 2) {
            throw std::runtime_error("Truncated stored DEFLATE header");
        }
        uint16_t v = read_u16(data_ + pos_);
        pos_ += 2;
        return v;
    }

private:
    const uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    uint32_t bit_buf_ = 0;
    int bit_cnt_ = 0;
};

const HuffmanTable& fixed_litlen_table() {
    static const HuffmanTable kTable = [] {
        HuffmanTable t;
        int lengths[288];
        for (int i = 0; i <= 143; ++i) lengths[i] = 8;
        for (int i = 144; i <= 255; ++i) lengths[i] = 9;
        for (int i = 256; i <= 279; ++i) lengths[i] = 7;
        for (int i = 280; i <= 287; ++i) lengths[i] = 8;
        build_huffman(t, lengths, 288);
        return t;
    }();
    return kTable;
}

const HuffmanTable& fixed_dist_table() {
    static const HuffmanTable kTable = [] {
        HuffmanTable t;
        int lengths[32];
        for (int i = 0; i < 32; ++i) lengths[i] = 5;
        build_huffman(t, lengths, 32);
        return t;
    }();
    return kTable;
}

std::vector<uint8_t> inflate_bounded(const uint8_t* comp_data,
                                     std::size_t comp_size,
                                     std::size_t declared_uncomp_size,
                                     std::size_t& total_budget,
                                     std::string_view archive_label,
                                     std::string_view filename) {
    static constexpr std::array<int, 29> kLenBase = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static constexpr std::array<int, 29> kLenExtra = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
        2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static constexpr std::array<int, 30> kDistBase = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577};
    static constexpr std::array<int, 30> kDistExtra = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    static constexpr std::array<int, 19> kCodeLenOrder = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

    std::vector<uint8_t> out;
    if (declared_uncomp_size > 0 && declared_uncomp_size <= MAX_MEMBER_BYTES) {
        out.reserve(declared_uncomp_size);
    }

    auto account_bytes = [&](std::size_t add) {
        if (add > MAX_MEMBER_BYTES - out.size()) {
            throw std::runtime_error(
                std::string(archive_label) + " archive member '" + std::string(filename) +
                "' exceeds maximum uncompressed size (" +
                std::to_string(MAX_MEMBER_BYTES) + " bytes)");
        }
        std::size_t next_member = out.size() + add;
        if (add > MAX_TOTAL_UNCOMPRESSED_BYTES - total_budget) {
            throw std::runtime_error(
                std::string(archive_label) +
                " archive exceeds maximum total uncompressed size (" +
                std::to_string(MAX_TOTAL_UNCOMPRESSED_BYTES) + " bytes)");
        }
        if (next_member >= kRatioCheckMinBytes && comp_size > 0 &&
            (static_cast<double>(next_member) / static_cast<double>(comp_size)) >
                MAX_COMPRESSION_RATIO) {
            throw std::runtime_error(
                format_ratio_error(archive_label, filename, next_member, comp_size));
        }
        total_budget += add;
    };

    BitReader br(comp_data, comp_size);
    uint32_t bfinal = 0;
    do {
        bfinal = br.read_bits(1);
        uint32_t btype = br.read_bits(2);
        if (btype == 0) {
            uint16_t len = br.read_aligned_u16();
            uint16_t nlen = br.read_next_u16_aligned();
            if (static_cast<uint16_t>(~len) != nlen) {
                throw std::runtime_error("Corrupt stored DEFLATE block length");
            }
            br.copy_stored(len, out, account_bytes);
        } else if (btype == 1 || btype == 2) {
            HuffmanTable dyn_litlen;
            HuffmanTable dyn_dist;
            const HuffmanTable* litlen = &fixed_litlen_table();
            const HuffmanTable* dist = &fixed_dist_table();

            if (btype == 2) {
                int hlit = static_cast<int>(br.read_bits(5)) + 257;
                int hdist = static_cast<int>(br.read_bits(5)) + 1;
                int hclen = static_cast<int>(br.read_bits(4)) + 4;
                if (hlit > 286 || hdist > 30) {
                    throw std::runtime_error("Invalid dynamic DEFLATE header counts");
                }
                int cl_lengths[19] = {};
                for (int i = 0; i < hclen; ++i) {
                    cl_lengths[kCodeLenOrder[static_cast<std::size_t>(i)]] =
                        static_cast<int>(br.read_bits(3));
                }
                HuffmanTable cl_table;
                if (build_huffman(cl_table, cl_lengths, 19) < 0) {
                    throw std::runtime_error("Oversubscribed DEFLATE code-length Huffman tree");
                }
                std::vector<int> lengths(static_cast<std::size_t>(hlit + hdist), 0);
                int idx = 0;
                while (idx < hlit + hdist) {
                    int sym = br.decode(cl_table);
                    if (sym < 16) {
                        lengths[static_cast<std::size_t>(idx++)] = sym;
                    } else {
                        int rep_len = 0;
                        int rep_cnt = 0;
                        if (sym == 16) {
                            if (idx == 0) {
                                throw std::runtime_error("Invalid DEFLATE repeat code 16");
                            }
                            rep_len = lengths[static_cast<std::size_t>(idx - 1)];
                            rep_cnt = 3 + static_cast<int>(br.read_bits(2));
                        } else if (sym == 17) {
                            rep_cnt = 3 + static_cast<int>(br.read_bits(3));
                        } else {
                            rep_cnt = 11 + static_cast<int>(br.read_bits(7));
                        }
                        if (idx + rep_cnt > hlit + hdist) {
                            throw std::runtime_error("DEFLATE code length repeat overflow");
                        }
                        for (int k = 0; k < rep_cnt; ++k) {
                            lengths[static_cast<std::size_t>(idx++)] = rep_len;
                        }
                    }
                }
                if (lengths[256] == 0) {
                    throw std::runtime_error("DEFLATE block missing end-of-block symbol");
                }
                if (build_huffman(dyn_litlen, lengths.data(), hlit) < 0) {
                    throw std::runtime_error("Oversubscribed DEFLATE literal/length tree");
                }
                if (build_huffman(dyn_dist, lengths.data() + hlit, hdist) < 0) {
                    throw std::runtime_error("Oversubscribed DEFLATE distance tree");
                }
                litlen = &dyn_litlen;
                dist = &dyn_dist;
            }

            while (true) {
                int sym = br.decode(*litlen);
                if (sym < 256) {
                    account_bytes(1);
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    sym -= 257;
                    if (sym >= 29) {
                        throw std::runtime_error("Invalid DEFLATE length symbol");
                    }
                    std::size_t length = static_cast<std::size_t>(
                        kLenBase[static_cast<std::size_t>(sym)] +
                        static_cast<int>(br.read_bits(kLenExtra[static_cast<std::size_t>(sym)])));

                    int dsym = br.decode(*dist);
                    if (dsym >= 30) {
                        throw std::runtime_error("Invalid DEFLATE distance symbol");
                    }
                    std::size_t distance = static_cast<std::size_t>(
                        kDistBase[static_cast<std::size_t>(dsym)] +
                        static_cast<int>(br.read_bits(kDistExtra[static_cast<std::size_t>(dsym)])));

                    if (distance == 0 || distance > out.size()) {
                        throw std::runtime_error("DEFLATE back-reference before start of output");
                    }
                    account_bytes(length);
                    std::size_t copy_from = out.size() - distance;
                    for (std::size_t k = 0; k < length; ++k) {
                        out.push_back(out[copy_from + k]);
                    }
                }
            }
        } else {
            throw std::runtime_error("Invalid DEFLATE block type 3");
        }
    } while (bfinal == 0);

    return out;
}

// ---------------------------------------------------------------------------
// ZIP reader structures & OMEX index selection
// ---------------------------------------------------------------------------

struct ZipMemberInfo {
    std::string raw_filename;
    uint16_t flags = 0;
    uint16_t method = 0;
    uint32_t crc = 0;
    uint64_t comp_size = 0;
    uint64_t uncomp_size = 0;
    uint64_t local_header_offset = 0;
    bool is_dir = false;
};

std::vector<ZipMemberInfo> parse_zip_directory(std::span<const uint8_t> data,
                                               std::string_view archive_label) {
    if (data.size() < 22) {
        throw std::runtime_error("source is not a valid " + std::string(archive_label) + " ZIP archive");
    }

    std::size_t min_eocd = (data.size() > 22 + 65535) ? (data.size() - 22 - 65535) : 0;
    std::size_t eocd_pos = std::string::npos;
    for (std::size_t pos = data.size() - 22;; --pos) {
        if (read_u32(data.data() + pos) == kSigEocd) {
            uint16_t comment_len = read_u16(data.data() + pos + 20);
            if (static_cast<std::size_t>(comment_len) == data.size() - pos - 22) {
                eocd_pos = pos;
                break;
            }
        }
        if (pos == min_eocd) break;
    }
    if (eocd_pos == std::string::npos) {
        throw std::runtime_error("source is not a valid " + std::string(archive_label) + " ZIP archive");
    }

    uint16_t disk_num = read_u16(data.data() + eocd_pos + 4);
    uint16_t cd_disk = read_u16(data.data() + eocd_pos + 6);
    uint16_t entries_disk = read_u16(data.data() + eocd_pos + 8);
    uint16_t total_entries = read_u16(data.data() + eocd_pos + 10);
    uint32_t cd_size = read_u32(data.data() + eocd_pos + 12);
    uint32_t cd_offset = read_u32(data.data() + eocd_pos + 16);

    if (disk_num != 0 || cd_disk != 0 || entries_disk != total_entries) {
        throw std::runtime_error("Multi-disk ZIP archives are not supported for " +
                                 std::string(archive_label));
    }
    if (total_entries > MAX_ARCHIVE_MEMBERS) {
        throw std::runtime_error(
            std::string(archive_label) + " archive contains too many entries (" +
            std::to_string(total_entries) + " > " + std::to_string(MAX_ARCHIVE_MEMBERS) + ")");
    }
    if (static_cast<uint64_t>(cd_offset) + static_cast<uint64_t>(cd_size) >
        static_cast<uint64_t>(eocd_pos)) {
        throw std::runtime_error("source is not a valid " + std::string(archive_label) + " ZIP archive");
    }

    std::vector<ZipMemberInfo> infos;
    infos.reserve(total_entries);
    std::size_t pos = static_cast<std::size_t>(cd_offset);
    const std::size_t cd_end = static_cast<std::size_t>(cd_offset) + static_cast<std::size_t>(cd_size);
    const uint64_t archive_bytes = static_cast<uint64_t>(data.size());

    for (uint16_t idx = 0; idx < total_entries; ++idx) {
        if (cd_end - pos < 46 || read_u32(data.data() + pos) != kSigCd) {
            throw std::runtime_error("source is not a valid " + std::string(archive_label) + " ZIP archive");
        }
        ZipMemberInfo info;
        info.flags = read_u16(data.data() + pos + 8);
        info.method = read_u16(data.data() + pos + 10);
        info.crc = read_u32(data.data() + pos + 16);
        uint32_t csz32 = read_u32(data.data() + pos + 20);
        uint32_t usz32 = read_u32(data.data() + pos + 24);
        uint16_t name_len = read_u16(data.data() + pos + 28);
        uint16_t extra_len = read_u16(data.data() + pos + 30);
        uint16_t comment_len = read_u16(data.data() + pos + 32);
        uint32_t lhf32 = read_u32(data.data() + pos + 42);

        const uint64_t var_len = static_cast<uint64_t>(name_len) +
                                 static_cast<uint64_t>(extra_len) +
                                 static_cast<uint64_t>(comment_len);
        if (var_len > static_cast<uint64_t>(cd_end - pos - 46)) {
            throw std::runtime_error("source is not a valid " + std::string(archive_label) + " ZIP archive");
        }

        info.raw_filename.assign(
            reinterpret_cast<const char*>(data.data() + pos + 46), name_len);
        info.is_dir = !info.raw_filename.empty() && info.raw_filename.back() == '/';
        info.comp_size = csz32;
        info.uncomp_size = usz32;
        info.local_header_offset = lhf32;

        // Parse ZIP64 extra field (0x0001) if any 32-bit field is sentinel 0xFFFFFFFF
        if (csz32 == 0xFFFFFFFFU || usz32 == 0xFFFFFFFFU || lhf32 == 0xFFFFFFFFU) {
            const uint8_t* extra = data.data() + pos + 46 + name_len;
            std::size_t ep = 0;
            while (ep + 4 <= extra_len) {
                uint16_t eid = read_u16(extra + ep);
                uint16_t esz = read_u16(extra + ep + 2);
                if (esz > extra_len - ep - 4) break;
                if (eid == 0x0001U) {
                    std::size_t off = ep + 4;
                    const std::size_t end_off = off + esz;
                    if (usz32 == 0xFFFFFFFFU && end_off - off >= 8) {
                        uint64_t v = read_u64(extra + off);
                        if (v > static_cast<uint64_t>(MAX_MEMBER_BYTES)) {
                            throw std::runtime_error(
                                std::string(archive_label) + " archive member '" +
                                info.raw_filename + "' exceeds maximum uncompressed size (" +
                                std::to_string(v) + " > " + std::to_string(MAX_MEMBER_BYTES) + " bytes)");
                        }
                        info.uncomp_size = v;
                        off += 8;
                    }
                    if (csz32 == 0xFFFFFFFFU && end_off - off >= 8) {
                        info.comp_size = read_u64(extra + off);
                        off += 8;
                    }
                    if (lhf32 == 0xFFFFFFFFU && end_off - off >= 8) {
                        info.local_header_offset = read_u64(extra + off);
                    }
                    break;
                }
                ep += 4 + esz;
            }
        }

        if (info.local_header_offset > archive_bytes) {
            throw std::runtime_error("Invalid ZIP local file header for member '" +
                                     info.raw_filename + "'");
        }
        if (info.comp_size > archive_bytes) {
            throw std::runtime_error("Truncated ZIP payload for member '" +
                                     info.raw_filename + "'");
        }

        infos.push_back(std::move(info));
        pos += 46 + static_cast<std::size_t>(var_len);
    }

    return infos;
}

std::vector<uint8_t> read_member_bounded(std::span<const uint8_t> archive_data,
                                         const ZipMemberInfo& info,
                                         std::size_t& budget,
                                         std::string_view archive_label) {
    if ((info.flags & 1U) != 0U) {
        throw std::runtime_error(
            std::string(archive_label) + " archive member '" + info.raw_filename +
            "' is encrypted (unsupported)");
    }
    if (info.uncomp_size > static_cast<uint64_t>(MAX_MEMBER_BYTES)) {
        throw std::runtime_error(
            std::string(archive_label) + " archive member '" + info.raw_filename +
            "' exceeds maximum uncompressed size (" + std::to_string(info.uncomp_size) +
            " > " + std::to_string(MAX_MEMBER_BYTES) + " bytes)");
    }
    if (info.uncomp_size >= static_cast<uint64_t>(kRatioCheckMinBytes) && info.comp_size > 0 &&
        (static_cast<double>(info.uncomp_size) / static_cast<double>(info.comp_size)) >
            MAX_COMPRESSION_RATIO) {
        throw std::runtime_error(
            format_ratio_error(archive_label, info.raw_filename, info.uncomp_size, info.comp_size));
    }

    const uint64_t archive_size = static_cast<uint64_t>(archive_data.size());
    if (archive_size < 30ULL || info.local_header_offset > archive_size - 30ULL) {
        throw std::runtime_error("Invalid ZIP local file header for member '" +
                                 info.raw_filename + "'");
    }
    const std::size_t lfh_offset = static_cast<std::size_t>(info.local_header_offset);
    if (read_u32(archive_data.data() + lfh_offset) != kSigLfh) {
        throw std::runtime_error("Invalid ZIP local file header for member '" +
                                 info.raw_filename + "'");
    }
    const uint8_t* lfh = archive_data.data() + lfh_offset;
    uint16_t lfh_flags = read_u16(lfh + 6);
    if ((lfh_flags & 1U) != 0U) {
        throw std::runtime_error(
            std::string(archive_label) + " archive member '" + info.raw_filename +
            "' is encrypted (unsupported)");
    }
    uint16_t lfh_name_len = read_u16(lfh + 26);
    uint16_t lfh_extra_len = read_u16(lfh + 28);
    const uint64_t header_bytes =
        30ULL + static_cast<uint64_t>(lfh_name_len) + static_cast<uint64_t>(lfh_extra_len);
    if (header_bytes > archive_size - static_cast<uint64_t>(lfh_offset)) {
        throw std::runtime_error("Truncated ZIP payload for member '" + info.raw_filename + "'");
    }
    const std::size_t data_offset = lfh_offset + static_cast<std::size_t>(header_bytes);
    if (info.comp_size > archive_size - static_cast<uint64_t>(data_offset)) {
        throw std::runtime_error("Truncated ZIP payload for member '" + info.raw_filename + "'");
    }

    const std::size_t comp_size = static_cast<std::size_t>(info.comp_size);
    const std::size_t uncomp_size = static_cast<std::size_t>(info.uncomp_size);
    const uint8_t* payload = archive_data.data() + data_offset;
    std::vector<uint8_t> out;
    if (info.method == 0) {
        if (info.comp_size > static_cast<uint64_t>(MAX_MEMBER_BYTES)) {
            throw std::runtime_error(
                std::string(archive_label) + " archive member '" + info.raw_filename +
                "' exceeds maximum uncompressed size (" + std::to_string(MAX_MEMBER_BYTES) + " bytes)");
        }
        if (comp_size > MAX_TOTAL_UNCOMPRESSED_BYTES - budget) {
            throw std::runtime_error(
                std::string(archive_label) +
                " archive exceeds maximum total uncompressed size (" +
                std::to_string(MAX_TOTAL_UNCOMPRESSED_BYTES) + " bytes)");
        }
        budget += comp_size;
        out.assign(payload, payload + comp_size);
    } else if (info.method == 8) {
        out = inflate_bounded(payload, comp_size, uncomp_size, budget,
                              archive_label, info.raw_filename);
    } else {
        throw std::runtime_error("Unsupported ZIP compression method " +
                                 std::to_string(info.method) + " for member '" +
                                 info.raw_filename + "'");
    }

    if (static_cast<uint64_t>(out.size()) != info.uncomp_size) {
        throw std::runtime_error("Decompressed size mismatch for ZIP member '" +
                                 info.raw_filename + "'");
    }
    uint32_t actual_crc = crc32(out.data(), out.size());
    if (actual_crc != info.crc) {
        throw std::runtime_error("CRC-32 mismatch for ZIP member '" + info.raw_filename + "'");
    }
    return out;
}

std::string decode_utf8_sig(const std::vector<uint8_t>& raw) {
    std::size_t start = 0;
    if (raw.size() >= 3 && raw[0] == 0xEF && raw[1] == 0xBB && raw[2] == 0xBF) {
        start = 3;
    }
    return std::string(reinterpret_cast<const char*>(raw.data() + start), raw.size() - start);
}

void collect_manifest_content_elements(
    const TiXmlElement* elem,
    const std::string& base_dir,
    const OrderedMap<std::string, ZipMemberInfo>& members,
    std::vector<std::map<std::string, std::string>>& entries,
    std::vector<std::string>& master_locations,
    std::vector<std::string>& missing_master_locations,
    std::vector<std::string>& non_master_locations) {
    if (!elem) return;
    if (local_name(elem) == "content") {
        std::string format_value;
        std::string location;
        std::string master_value;
        for (const TiXmlAttribute* attr = elem->FirstAttribute(); attr != nullptr;
             attr = attr->Next()) {
            std::string_view lname = tag_local_name(attr->NameTStr());
            if (lname == "format") {
                if (!format_value.empty()) format_value.push_back(' ');
                format_value += ascii_lower(attr->ValueStr());
            } else if (lname == "location") {
                if (location.empty()) location = attr->ValueStr();
            } else if (lname == "master") {
                if (master_value.empty()) master_value = ascii_lower(trim_copy(attr->ValueStr()));
            }
        }
        std::string normalised_location = normalise_member_name(posix_join(base_dir, location));
        entries.push_back({
            {"location", normalised_location},
            {"format", format_value},
            {"master", master_value},
        });

        if (format_value.find("sbml") != std::string::npos && !location.empty()) {
            bool is_master = (master_value == "true" || master_value == "1");
            if (!members.contains(normalised_location)) {
                if (is_master &&
                    std::find(missing_master_locations.begin(), missing_master_locations.end(),
                              normalised_location) == missing_master_locations.end()) {
                    missing_master_locations.push_back(normalised_location);
                }
            } else if (is_master) {
                if (std::find(master_locations.begin(), master_locations.end(),
                              normalised_location) == master_locations.end()) {
                    master_locations.push_back(normalised_location);
                }
            } else {
                if (std::find(non_master_locations.begin(), non_master_locations.end(),
                              normalised_location) == non_master_locations.end()) {
                    non_master_locations.push_back(normalised_location);
                }
            }
        }
    }
    for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
         child = child->NextSiblingElement()) {
        collect_manifest_content_elements(child, base_dir, members, entries,
                                          master_locations, missing_master_locations,
                                          non_master_locations);
    }
}

std::string join_strings(const std::vector<std::string>& items, std::string_view sep) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.append(sep);
        out += items[i];
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

ArchiveMetadata ArchiveExtractionResult::metadata() const {
    ArchiveMetadata m;
    m.member = member;
    m.candidates = candidates;
    m.manifest_member = manifest_member;
    m.manifest_entries = manifest_entries;
    m.warnings = warnings;
    return m;
}

std::string ArchiveExtractionResult::to_json() const {
    std::string out = "{\"sbml\":";
    out += json_escape(sbml);
    out += ",\"member\":";
    out += json_escape(member);
    out += ",\"candidates\":[";
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += json_escape(candidates[i]);
    }
    out += "],\"manifest_member\":";
    if (manifest_member.has_value()) {
        out += json_escape(*manifest_member);
    } else {
        out += "null";
    }
    out += ",\"manifest_entries\":[";
    for (std::size_t i = 0; i < manifest_entries.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        bool first = true;
        for (const auto& [k, v] : manifest_entries[i]) {
            if (!first) out.push_back(',');
            first = false;
            out += json_escape(k);
            out.push_back(':');
            out += json_escape(v);
        }
        out.push_back('}');
    }
    out += "],\"warnings\":[";
    for (std::size_t i = 0; i < warnings.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += json_escape(warnings[i]);
    }
    out += "]}";
    return out;
}

uint32_t crc32(const uint8_t* data, std::size_t size) noexcept {
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < size; ++i) {
        crc = kTable[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

std::string validate_zip_member_path(std::string_view name,
                                     std::string_view archive_label) {
    std::string raw = url_unquote(name);
    for (char& c : raw) {
        if (c == '\\') c = '/';
    }
    if ((!raw.empty() && raw[0] == '/') ||
        (raw.size() >= 2 && raw[1] == ':' &&
         std::isalpha(static_cast<unsigned char>(raw[0])))) {
        throw std::runtime_error(
            std::string(archive_label) + " archive member '" + std::string(name) +
            "' uses a forbidden absolute path");
    }

    // Check any '..' segment before normpath
    std::size_t i = 0;
    while (i <= raw.size()) {
        std::size_t slash = raw.find('/', i);
        std::string_view part = (slash == std::string_view::npos)
                                    ? std::string_view(raw).substr(i)
                                    : std::string_view(raw).substr(i, slash - i);
        if (part == "..") {
            throw std::runtime_error(
                std::string(archive_label) + " archive member '" + std::string(name) +
                "' contains forbidden '..' traversal");
        }
        if (slash == std::string_view::npos) break;
        i = slash + 1;
    }

    std::string normed = posix_normpath_relative(raw);
    if (normed == "." || normed == ".." || normed.compare(0, 3, "../") == 0) {
        return {};
    }
    return normed;
}

ArchiveExtractionResult extract_sbml_from_archive(
    std::span<const uint8_t> bytes,
    const std::optional<std::string>& member,
    std::string_view archive_label) {
    std::vector<ZipMemberInfo> infos = parse_zip_directory(bytes, archive_label);

    uint64_t declared_total = 0;
    for (const auto& info : infos) {
        if (!info.is_dir) {
            if (info.uncomp_size > static_cast<uint64_t>(MAX_TOTAL_UNCOMPRESSED_BYTES) ||
                declared_total > static_cast<uint64_t>(MAX_TOTAL_UNCOMPRESSED_BYTES) - info.uncomp_size) {
                uint64_t reported =
                    (info.uncomp_size > static_cast<uint64_t>(MAX_TOTAL_UNCOMPRESSED_BYTES) - declared_total)
                        ? info.uncomp_size
                        : (declared_total + info.uncomp_size);
                throw std::runtime_error(
                    std::string(archive_label) +
                    " archive declared uncompressed size exceeds limit (" +
                    std::to_string(reported) + " > " +
                    std::to_string(MAX_TOTAL_UNCOMPRESSED_BYTES) + " bytes)");
            }
            declared_total += info.uncomp_size;
        }
    }

    OrderedMap<std::string, ZipMemberInfo> members;
    for (const auto& info : infos) {
        if (info.is_dir) continue;
        std::string normed = validate_zip_member_path(info.raw_filename, archive_label);
        if (!normed.empty() && !members.contains(normed)) {
            members.insert_or_assign(normed, info);
        }
    }
    if (members.empty()) {
        throw std::runtime_error(std::string(archive_label) + " archive contains no files");
    }

    std::size_t budget = 0;
    std::vector<std::string> candidates;
    std::unordered_map<std::string, std::vector<uint8_t>> cached_bytes;
    for (const auto& [name, info] : members) {
        if (ends_with_ci(name, "mani" "fest.xml") ||
            ends_with_ci(name, "omex-mani" "fest.xml") ||
            ends_with_ci(name, ".sedml") ||
            ends_with_ci(name, ".rdf")) {
            continue;
        }
        if (!ends_with_ci(name, ".xml") && !ends_with_ci(name, ".sbml")) {
            continue;
        }
        std::vector<uint8_t> raw = read_member_bounded(bytes, info, budget, archive_label);
        XmlDocument doc;
        std::string err;
        std::string_view xml_sv(reinterpret_cast<const char*>(raw.data()), raw.size());
        if (!doc.parse(xml_sv, err) || doc.root() == nullptr) {
            continue;
        }
        if (local_name(doc.root()) == "sbml") {
            candidates.push_back(name);
            cached_bytes.emplace(name, std::move(raw));
        }
    }

    if (candidates.empty()) {
        throw std::runtime_error(std::string(archive_label) +
                                 " archive contains no SBML XML document");
    }

    std::string selected;
    std::optional<std::string> manifest_member;
    std::vector<std::map<std::string, std::string>> manifest_entries;
    std::vector<std::string> warnings;

    if (member.has_value()) {
        selected = validate_zip_member_path(*member, archive_label);
        if (std::find(candidates.begin(), candidates.end(), selected) == candidates.end()) {
            throw std::runtime_error(
                "requested archive member '" + *member +
                "' is not an SBML document; candidates: " + join_strings(candidates, ", "));
        }
    } else {
        std::vector<std::string> root_entries;
        std::vector<std::string> nested_entries;
        for (const auto& [name, _] : members) {
            if (ends_with_ci(name, "mani" "fest.xml") ||
                ends_with_ci(name, "omex-mani" "fest.xml")) {
                if (posix_dirname(name).empty()) {
                    root_entries.push_back(name);
                } else {
                    nested_entries.push_back(name);
                }
            }
        }
        std::sort(root_entries.begin(), root_entries.end(),
                  [](const std::string& a, const std::string& b) {
                      if (a.size() != b.size()) return a.size() < b.size();
                      return ascii_lower(a) < ascii_lower(b);
                  });
        std::sort(nested_entries.begin(), nested_entries.end(),
                  [](const std::string& a, const std::string& b) {
                      auto ca = std::count(a.begin(), a.end(), '/');
                      auto cb = std::count(b.begin(), b.end(), '/');
                      if (ca != cb) return ca < cb;
                      return ascii_lower(a) < ascii_lower(b);
                  });
        const auto& ordered_entries = !root_entries.empty() ? root_entries : nested_entries;

        std::vector<std::string> manifest_locations;
        for (const auto& manifest_name : ordered_entries) {
            std::vector<uint8_t> raw_manifest =
                read_member_bounded(bytes, members.at(manifest_name), budget, archive_label);
            XmlDocument mdoc;
            std::string merr;
            std::string_view msv(reinterpret_cast<const char*>(raw_manifest.data()),
                                 raw_manifest.size());
            if (!mdoc.parse(msv, merr) || mdoc.root() == nullptr) {
                continue;
            }
            std::string base = posix_dirname(manifest_name);
            std::vector<std::string> master_locations;
            std::vector<std::string> missing_master_locations;
            std::vector<std::string> non_master_locations;
            collect_manifest_content_elements(
                mdoc.root(), base, members, manifest_entries,
                master_locations, missing_master_locations, non_master_locations);

            if (!missing_master_locations.empty()) {
                throw std::runtime_error(
                    std::string(archive_label) + " descriptor '" + manifest_name +
                    "' declares missing master SBML document(s): " +
                    join_strings(missing_master_locations, ", "));
            }
            if (master_locations.size() > 1) {
                throw std::runtime_error(
                    std::string(archive_label) + " descriptor '" + manifest_name +
                    "' declares ambiguous master SBML documents: " +
                    join_strings(master_locations, ", "));
            }
            manifest_locations = master_locations;
            for (const auto& loc : non_master_locations) {
                if (std::find(manifest_locations.begin(), manifest_locations.end(), loc) ==
                    manifest_locations.end()) {
                    manifest_locations.push_back(loc);
                }
            }
            if (!manifest_locations.empty()) {
                manifest_member = manifest_name;
                break;
            }
        }

        if (!manifest_locations.empty()) {
            selected = manifest_locations[0];
            if (manifest_locations.size() > 1) {
                warnings.push_back(
                    std::string(archive_label) +
                    " mani" "fest lists multiple SBML documents; selected first mani" "fest entry '" +
                    selected + "'.");
            }
        } else if (candidates.size() == 1) {
            selected = candidates[0];
            warnings.push_back(
                std::string(archive_label) +
                " archive has no mani" "fest SBML entry; selected its unique SBML document.");
        } else {
            throw std::runtime_error(
                std::string(archive_label) +
                " archive contains multiple SBML documents without a mani" "fest selection: " +
                join_strings(candidates, ", "));
        }
    }

    auto cached_it = cached_bytes.find(selected);
    std::vector<uint8_t> raw_sbml;
    if (cached_it != cached_bytes.end()) {
        raw_sbml = std::move(cached_it->second);
    } else {
        raw_sbml = read_member_bounded(bytes, members.at(selected), budget, archive_label);
    }

    ArchiveExtractionResult result;
    result.sbml = decode_utf8_sig(raw_sbml);
    result.member = std::move(selected);
    result.candidates = std::move(candidates);
    result.manifest_member = std::move(manifest_member);
    result.manifest_entries = std::move(manifest_entries);
    result.warnings = std::move(warnings);
    return result;
}

ArchiveExtractionResult extract_sbml_from_combine_archive(
    std::span<const uint8_t> bytes,
    const std::optional<std::string>& member) {
    return extract_sbml_from_archive(bytes, member, "COMBINE/OMEX");
}

ArchiveExtractionResult extract_sbml_from_omex(
    std::span<const uint8_t> bytes,
    const std::optional<std::string>& member) {
    return extract_sbml_from_combine_archive(bytes, member);
}

} // namespace bng::atomizer
