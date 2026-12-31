#include "BNGAstVisitor.hpp"

#include "ThermoModelFinalize.hpp"
#include "ThermoSourceNormalization.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "antlr_compat.hpp"
#include <antlr4-runtime.h>

#include "ast/ExpressionBuiltins.hpp"
#include "generated/BNGLexer.h"
#include "generated/BNGParser.h"
#include "PatternGraphBuilder.hpp"

namespace bng::parser {

namespace {

std::string toLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::size_t parseStrictUnsignedIndex(const std::string& raw) {
    if (raw.empty() ||
        !std::all_of(raw.begin(), raw.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        })) {
        throw std::invalid_argument("index");
    }
    std::size_t consumed = 0;
    const auto parsed = std::stoull(raw, &consumed);
    if (consumed != raw.size() ||
        parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
        throw std::out_of_range("index");
    }
    return static_cast<std::size_t>(parsed);
}

std::string stripQuotes(const std::string& value) {
    if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') || (value.front() == '\'' && value.back() == '\''))) {
        return value.substr(1, value.size() - 2);
    }
    return value;
}

std::string trimCopy(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

class LexerErrorFlag final : public antlr4::BaseErrorListener {
public:
    void syntaxError(antlr4::Recognizer*, antlr4::Token*, std::size_t,
                     std::size_t, const std::string&,
                     std::exception_ptr) override {
        ++errorCount_;
    }

    bool hadError() const noexcept { return errorCount_ != 0; }
    std::size_t errorCount() const noexcept { return errorCount_; }

private:
    std::size_t errorCount_ = 0;
};

std::string normalizedBlockHeader(std::string_view line) {
    const auto comment = line.find('#');
    return toLower(trimCopy(std::string(
        comment == std::string_view::npos ? line : line.substr(0, comment))));
}

bool containsAsciiInsensitive(std::string_view haystack, std::string_view needleLower) {
    if (needleLower.empty()) return true;
    if (haystack.size() < needleLower.size()) return false;
    const char firstLower = needleLower[0];
    const char firstUpper = (firstLower >= 'a' && firstLower <= 'z')
                                ? static_cast<char>(firstLower - 'a' + 'A')
                                : firstLower;
    const std::size_t limit = haystack.size() - needleLower.size();
    for (std::size_t i = 0; i <= limit; ++i) {
        const char ch = haystack[i];
        if (ch != firstLower && ch != firstUpper) continue;
        bool match = true;
        for (std::size_t j = 1; j < needleLower.size(); ++j) {
            unsigned char c = static_cast<unsigned char>(haystack[i + j]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
            if (static_cast<char>(c) != needleLower[j]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

std::string joinLines(const std::vector<std::string>& lines, bool hadTrailingNewline) {
    std::size_t total = lines.empty() ? 0 : lines.size() - 1;
    for (const auto& l : lines) total += l.size();
    if (hadTrailingNewline) ++total;
    std::string out;
    out.reserve(total);
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (index != 0) out.push_back('\n');
        out.append(lines[index]);
    }
    if (hadTrailingNewline) out.push_back('\n');
    return out;
}

bool asciiEqualsLower(std::string_view text, std::string_view lowerTarget) {
    if (text.size() != lowerTarget.size()) return false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        if (static_cast<char>(c) != lowerTarget[i]) return false;
    }
    return true;
}

void extractFirstTwoWords(std::string_view line, std::string_view& w1, std::string_view& w2) {
    w1 = {};
    w2 = {};
    const auto isWs = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
    };
    std::size_t i = 0;
    while (i < line.size() && isWs(line[i])) ++i;
    const std::size_t s1 = i;
    while (i < line.size() && !isWs(line[i])) ++i;
    w1 = line.substr(s1, i - s1);
    while (i < line.size() && isWs(line[i])) ++i;
    const std::size_t s2 = i;
    while (i < line.size() && !isWs(line[i])) ++i;
    w2 = line.substr(s2, i - s2);
}


constexpr std::string_view kPopulationRateToken = "__bng3_poprate_";

std::string hexEncode(std::string_view value) {
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string result;
    result.reserve(value.size() * 2);
    for (unsigned char c : value) {
        result.push_back(digits[c >> 4]);
        result.push_back(digits[c & 0x0f]);
    }
    return result;
}

std::string hexDecode(std::string_view value) {
    const auto digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    if (value.size() % 2 != 0) throw std::runtime_error("invalid encoded population-map rate");
    std::string result;
    result.reserve(value.size() / 2);
    for (std::size_t i = 0; i < value.size(); i += 2) {
        const int hi = digit(value[i]);
        const int lo = digit(value[i + 1]);
        if (hi < 0 || lo < 0) throw std::runtime_error("invalid encoded population-map rate");
        result.push_back(static_cast<char>((hi << 4) | lo));
    }
    return result;
}

// The checked-in generated parser historically omitted the trailing mapping
// rate from population-map lines. Preserve the grammar artifact while making
// parsing lossless by encoding the trailing expression as a synthetic RHS
// population argument before ANTLR sees the source; the visitor decodes it.
std::string normalizePopulationMapRates(const std::string& source) {
    if (!containsAsciiInsensitive(source, "population")) return source;
    std::string result;
    bool inside = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto len = lineEnd == std::string::npos ? source.size() - lineStart : lineEnd - lineStart;
        std::string line = source.substr(lineStart, len);
        const std::string header = normalizedBlockHeader(line);
        if (header == "begin population maps") inside = true;
        else if (header == "end population maps") inside = false;
        else if (inside) {
            const auto comment = line.find('#');
            const std::size_t codeEnd = comment == std::string::npos ? line.size() : comment;
            const auto arrow = line.find("->");
            if (arrow != std::string::npos && arrow < codeEnd) {
                const auto open = line.find('(', arrow + 2);
                if (open != std::string::npos && open < codeEnd) {
                    int depth = 0;
                    std::size_t close = std::string::npos;
                    for (std::size_t i = open; i < codeEnd; ++i) {
                        if (line[i] == '(') ++depth;
                        else if (line[i] == ')' && --depth == 0) { close = i; break; }
                    }
                    if (close != std::string::npos) {
                        const std::string rate = trimCopy(line.substr(close + 1, codeEnd - close - 1));
                        if (!rate.empty()) {
                            const std::string token = std::string(kPopulationRateToken) + hexEncode(rate);
                            const std::string args = trimCopy(line.substr(open + 1, close - open - 1));
                            line.insert(close, (args.empty() ? "" : ",") + token);
                            const auto newClose = close + token.size() + (args.empty() ? 0 : 1);
                            const auto newComment = comment == std::string::npos
                                ? line.size() : comment + token.size() + (args.empty() ? 0 : 1);
                            line.erase(newClose + 1, newComment - (newClose + 1));
                        }
                    }
                }
            }
        }
        result += line;
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

// BNG2 keeps population molecule types in a separate block. BNG3's unified
// molecule-type model represents the same construct with the `population`
// tag, so normalize the legacy block into the existing molecule-type syntax
// before ANTLR parsing.
std::string normalizePopulationTypesBlock(const std::string& source) {
    if (!containsAsciiInsensitive(source, "population")) return source;
    constexpr std::string_view populationTag = "population";
    std::string result;
    bool inside = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto length = lineEnd == std::string::npos ? source.size() - lineStart
                                                         : lineEnd - lineStart;
        std::string line = source.substr(lineStart, length);
        const auto header = normalizedBlockHeader(line);
        const auto headerComment = line.find('#');
        const std::string headerSuffix =
            headerComment == std::string::npos ? std::string() : " " + line.substr(headerComment);
        if (header == "begin population types") {
            inside = true;
            line = "begin molecule types" + headerSuffix;
        } else if (header == "end population types") {
            inside = false;
            line = "end molecule types" + headerSuffix;
        } else if (inside) {
            const auto comment = line.find('#');
            const auto codeEnd = comment == std::string::npos ? line.size() : comment;
            const auto definition = trimCopy(line.substr(0, codeEnd));
            const auto lowerDefinition = toLower(definition);
            if (!definition.empty() &&
                (lowerDefinition.size() < populationTag.size() ||
                 lowerDefinition.compare(lowerDefinition.size() - populationTag.size(),
                                         populationTag.size(), populationTag) != 0)) {
                line.insert(codeEnd, " population");
            }
        }
        result += line;
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

// Accept the legacy seed spelling with the fixed marker after a compartment
// prefix (for example, @cell:$A()). Normalize it to the parser's canonical
// form ($@cell:A()) before the grammar sees the source.
std::string normalizeFixedSeedCompartmentMarkers(const std::string& source) {
    if (source.find('$') == std::string::npos || source.find('@') == std::string::npos) {
        return source;
    }
    std::string result;
    bool insideSeedSpecies = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto length = lineEnd == std::string::npos ? source.size() - lineStart
                                                         : lineEnd - lineStart;
        std::string line = source.substr(lineStart, length);
        const auto header = normalizedBlockHeader(line);
        if (header == "begin seed species" || header == "begin species") {
            insideSeedSpecies = true;
        } else if (header == "end seed species" || header == "end species") {
            insideSeedSpecies = false;
        } else if (insideSeedSpecies) {
            const auto comment = line.find('#');
            const auto codeEnd = comment == std::string::npos ? line.size() : comment;
            std::size_t search = 0;
            while (search < codeEnd) {
                const auto at = line.find('@', search);
                if (at == std::string::npos || at >= codeEnd) break;
                const auto colon = line.find(':', at + 1);
                if (colon != std::string::npos && colon + 1 < codeEnd &&
                    line[colon + 1] == '$') {
                    line.insert(at, 1, '$');
                    line.erase(colon + 2, 1);
                    search = at + 2;
                } else {
                    search = at + 1;
                }
            }
        }
        result += line;
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

std::string normalizeLegacyBlockHeaders(const std::string& source) {
    std::string result;
    bool changed = false;

    const auto isSpace = [](char value) {
        return value == ' ' || value == '\t' || value == '\r';
    };
    const auto processLine = [&](std::size_t lineStart, std::string_view line) {
        std::size_t position = 0;
        while (position < line.size() && isSpace(line[position])) {
            ++position;
        }
        const auto matchWord = [&](std::string_view word) {
            if (position + word.size() > line.size()) return false;
            for (std::size_t index = 0; index < word.size(); ++index) {
                if (static_cast<char>(std::tolower(static_cast<unsigned char>(
                        line[position + index]))) != word[index]) {
                    return false;
                }
            }
            position += word.size();
            return true;
        };
        const auto skipSpace = [&]() {
            while (position < line.size() && isSpace(line[position])) ++position;
        };
        const auto hasBoundary = [&]() {
            return position == line.size() || isSpace(line[position]) || line[position] == '#';
        };

        const auto keywordStart = position;
        std::string_view keyword;
        if (matchWord("begin") && position < line.size() && isSpace(line[position])) {
            keyword = "begin";
        } else {
            position = keywordStart;
            if (matchWord("end") && position < line.size() && isSpace(line[position])) {
                keyword = "end";
            }
        }
        if (!keyword.empty()) {
            skipSpace();
            const auto blockStart = position;
            const auto emitNormalizedHeader = [&](std::string_view canonicalBlock) {
                const std::size_t origHeaderLen = position - keywordStart;
                const bool same =
                    origHeaderLen == keyword.size() + 1 + canonicalBlock.size() &&
                    line.compare(keywordStart, keyword.size(), keyword) == 0 &&
                    line[keywordStart + keyword.size()] == ' ' &&
                    line.compare(keywordStart + keyword.size() + 1,
                                 canonicalBlock.size(), canonicalBlock) == 0;
                if (same) {
                    if (changed) result.append(line);
                    return;
                }
                if (!changed) {
                    changed = true;
                    result.reserve(source.size());
                    result.append(source, 0, lineStart);
                }
                result.append(line.substr(0, keywordStart));
                result.append(keyword);
                result.push_back(' ');
                result.append(canonicalBlock);
                result.append(line.substr(position));
            };
            static constexpr std::array<std::pair<std::string_view, std::string_view>, 15> singleWordBlocks{{
                {"molecules", "molecule types"},
                {"molecule_types", "molecule_types"},
                {"function", "functions"},
                {"functions", "functions"},
                {"model", "model"},
                {"parameters", "parameters"},
                {"compartments", "compartments"},
                {"species", "species"},
                {"observables", "observables"},
                {"reaction_rules", "reaction_rules"},
                {"reactions", "reactions"},
                {"groups", "groups"},
                {"actions", "actions"},
                {"units", "units"},
                {"protocol", "protocol"},
            }};
            static constexpr std::array<std::tuple<std::string_view, std::string_view, std::string_view>, 9> twoWordBlocks{{
                {"molecular", "types", "molecule types"},
                {"molecular", "type", "molecule types"},
                {"molecule", "types", "molecule types"},
                {"molecule", "type", "molecule types"},
                {"seed", "species", "seed species"},
                {"reaction", "rules", "reaction rules"},
                {"population", "maps", "population maps"},
                {"population", "types", "population types"},
                {"energy", "patterns", "energy patterns"},
            }};
            for (const auto& [w1, w2, canonical] : twoWordBlocks) {
                position = blockStart;
                if (matchWord(w1) && position < line.size() && isSpace(line[position])) {
                    skipSpace();
                    if (matchWord(w2) && hasBoundary()) {
                        emitNormalizedHeader(canonical);
                        return;
                    }
                }
            }
            position = blockStart;
            if (matchWord("barrier") && position < line.size() && isSpace(line[position])) {
                skipSpace();
                if (matchWord("patterns") && hasBoundary()) {
                    emitNormalizedHeader("barrier patterns");
                    return;
                }
            }
            for (const auto& [word, canonical] : singleWordBlocks) {
                position = blockStart;
                if (matchWord(word) && hasBoundary()) {
                    emitNormalizedHeader(canonical);
                    return;
                }
            }
            position = blockStart;
            if (matchWord("bng3_events") && hasBoundary()) {
                emitNormalizedHeader("bng3_events");
                return;
            }
            position = blockStart;
            if (matchWord("event") && hasBoundary()) {
                emitNormalizedHeader("event");
                return;
            }
        }
        if (changed) result.append(line);
    };

    std::size_t lineStart = 0;
    while (lineStart < source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLength = lineEnd == std::string::npos
                                     ? source.size() - lineStart
                                     : lineEnd - lineStart;
        processLine(lineStart, std::string_view(source.data() + lineStart, lineLength));
        if (lineEnd == std::string::npos) break;
        if (changed) result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return changed ? result : source;
}

std::string normalizeTopLevelProtocolBlocks(const std::string& source) {
    if (!containsAsciiInsensitive(source, "protocol")) return source;
    std::vector<std::string> output;
    std::vector<std::string> protocolLines;
    bool insideModel = false;
    bool insideProtocol = false;
    std::optional<std::size_t> endModelIndex;
    const bool hadTrailingNewline = !source.empty() && source.back() == '\n';

    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLength = lineEnd == std::string::npos
                                    ? source.size() - lineStart
                                    : lineEnd - lineStart;
        const auto line = source.substr(lineStart, lineLength);
        const auto codeEnd = line.find('#');
        const auto header = toLower(trimCopy(line.substr(0, codeEnd)));

        if (insideProtocol) {
            protocolLines.push_back(line);
            if (header == "end protocol") {
                insideProtocol = false;
            }
        } else if (!insideModel && header == "begin protocol") {
            insideProtocol = true;
            protocolLines.push_back(line);
        } else {
            if (header == "begin model") {
                insideModel = true;
            } else if (header == "end model") {
                insideModel = false;
                endModelIndex = output.size();
            }
            output.push_back(line);
        }

        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }

    if (protocolLines.empty() || insideProtocol) {
        return source;
    }
    if (endModelIndex.has_value()) {
        output.insert(output.begin() + static_cast<std::ptrdiff_t>(*endModelIndex),
                      protocolLines.begin(), protocolLines.end());
    } else {
        // No `begin model ... end model` wrapper: keep top-level protocol blocks as-is.
        return source;
    }

    return joinLines(output, hadTrailingNewline);
}

std::string normalizeTrailingCommasInLists(const std::string& source) {
    if (source.find(',') == std::string::npos ||
        (source.find('[') == std::string::npos && source.find('{') == std::string::npos)) {
        return source;
    }
    std::string result;
    result.reserve(source.size());
    char quote = '\0';
    bool escaped = false;
    bool inComment = false;
    std::size_t bracketDepth = 0;
    std::size_t braceDepth = 0;

    for (std::size_t index = 0; index < source.size(); ++index) {
        const char ch = source[index];
        if (inComment) {
            result.push_back(ch);
            if (ch == '\n') inComment = false;
            continue;
        }
        if (quote != '\0') {
            result.push_back(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            continue;
        }
        if (ch == '#') {
            inComment = true;
            result.push_back(ch);
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            result.push_back(ch);
            continue;
        }
        if (ch == '[') {
            ++bracketDepth;
            result.push_back(ch);
            continue;
        }
        if (ch == ']') {
            if (bracketDepth > 0) --bracketDepth;
            result.push_back(ch);
            continue;
        }
        if (ch == '{') {
            ++braceDepth;
            result.push_back(ch);
            continue;
        }
        if (ch == '}') {
            if (braceDepth > 0) --braceDepth;
            result.push_back(ch);
            continue;
        }
        if (ch == ',' && (bracketDepth > 0 || braceDepth > 0)) {
            std::size_t look = index + 1;
            bool skipComment = false;
            while (look < source.size()) {
                const char c = source[look];
                if (skipComment) {
                    if (c == '\n') skipComment = false;
                    ++look;
                } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\\') {
                    ++look;
                } else if (c == '#') {
                    skipComment = true;
                    ++look;
                } else {
                    break;
                }
            }
            if (look < source.size() &&
                ((bracketDepth > 0 && source[look] == ']') ||
                 (braceDepth > 0 && source[look] == '}'))) {
                continue;
            }
        }
        result.push_back(ch);
    }
    return result;
}

constexpr std::string_view kKeywordIdentPrefix = "__bng3_kw_";

std::string unmangleKeywordIdent(std::string name) {
    if (name.rfind(kKeywordIdentPrefix, 0) == 0) {
        return name.substr(kKeywordIdentPrefix.size());
    }
    return name;
}

std::string stripKeywordIdentPrefix(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        const auto found = text.find(kKeywordIdentPrefix, pos);
        if (found == std::string::npos) {
            result.append(text, pos, text.size() - pos);
            break;
        }
        result.append(text, pos, found - pos);
        pos = found + kKeywordIdentPrefix.size();
    }
    return result;
}

bool isIdentChar(char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_';
}

bool isIdentStart(char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_';
}

bool tokenizesAsPlainString(std::string_view ident) {
    if (ident.empty() || !isIdentStart(ident[0])) {
        return false;
    }
    for (std::size_t i = 1; i < ident.size(); ++i) {
        if (!isIdentChar(ident[i])) {
            return false;
        }
    }
    // Sorted list of every BNGLexer.g4 keyword token matching [A-Za-z_][A-Za-z0-9_]*.
    // Any other identifier tokenizes as a single BNGLexer::STRING followed by EOF.
    static constexpr std::array<std::string_view, 198> kReservedLexerKeywords = {
        "Arrhenius", "Counter", "DeleteMolecules", "FunctionProduct", "Hill", "LinearParameterSensitivity", "MM", "MatchOnce",
        "Molecule", "Molecules", "MoveConnected", "NonConsuming", "Sat", "Species", "TFUN", "TextReaction",
        "TextSpecies", "TotalRate", "_e", "_pi", "abs", "acos", "acosh", "actions",
        "addConcentration", "argfile", "asin", "asinh", "atan", "atanh", "atol", "atomize",
        "avg", "background", "bdf", "begin", "bifurcate", "binary_output", "blocks", "check_iso",
        "collapse", "compartments", "complex", "continue", "cos", "cosh", "delay", "end",
        "energy", "equil", "evaluate_expressions", "exclude_products", "exclude_reactants", "execute", "exp", "false",
        "file", "format", "functions", "generate_hybrid_model", "generate_network", "get_final_state", "gml", "groups",
        "if", "include_model", "include_network", "include_products", "include_reactants", "ln", "log10", "log2",
        "log_scale", "maps", "max", "maxOrder", "max_agg", "max_conv_fails", "max_err_test_fails", "max_iter",
        "max_num_steps", "max_sim_steps", "max_step", "max_stoich", "method", "min", "model", "mol_threshold",
        "molecular", "molecule", "molecule_types", "molecules", "mratio", "n_output_steps", "n_scan_pts", "n_steps",
        "netfile", "nf", "nfsim_exec", "nocslf", "notf", "observables", "ode", "opts",
        "output_step_interval", "overwrite", "par_max", "par_min", "param", "parameter", "parameter_scan", "parameters",
        "patterns", "pla", "pla_config", "pla_output", "poplevel", "population", "prefix", "pretty_formatting",
        "print_CDAT", "print_end", "print_functions", "print_iter", "print_net", "print_on_stop", "priority", "protocol",
        "quit", "reaction", "reaction_rules", "reactions", "readFile", "resetConcentrations", "resetParameters", "reset_conc",
        "rint", "rtol", "rules", "safe", "sample_times", "saveConcentrations", "saveParameters", "save_progress",
        "seed", "setConcentration", "setModelName", "setOption", "setParameter", "setVolume", "simulate", "simulate_nf",
        "simulate_ode", "simulate_pla", "simulate_protocol", "simulate_psa", "simulate_rm", "simulate_ssa", "sin", "sinh",
        "skip_actions", "sparse", "species", "sqrt", "ssa", "stats", "steady_state", "stiff",
        "stop_if", "substanceUnits", "suffix", "sum", "t_end", "t_start", "tan", "tanh",
        "time", "true", "type", "types", "utl", "verbose", "version", "visu" "alize",
        "writeCPPfile", "writeCPYfile", "writeFile", "writeLatex", "writeMDL", "writeMexfile", "writeMfile", "writeModel",
        "writeNetwork", "writeSBML", "writeSBMLMulti", "writeSSC", "writeSSCcfg", "writeXML",
    };
    return !std::binary_search(kReservedLexerKeywords.begin(), kReservedLexerKeywords.end(), ident);
}

bool isBuiltinFunctionCallKeyword(const std::string& lowerIdent) {
    static const std::unordered_set<std::string> kBuiltins = {
        "exp", "ln", "log10", "log2", "sqrt", "abs", "sin", "cos", "tan",
        "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
        "atanh", "rint", "min", "max", "sum", "avg", "if", "sat", "mm",
        "hill", "arrhenius", "time", "t_start", "t_end", "mratio", "tfun",
        "functionproduct", "delay", "_pi", "_e", "quotient", "rem", "piecewise_undefined"
    };
    return kBuiltins.find(lowerIdent) != kBuiltins.end();
}

bool isValidParamNameToken(const std::string& ident) {
    antlr4::ANTLRInputStream input(ident);
    BNGLexer lexer(&input);
    lexer.removeErrorListeners();
    antlr4::CommonTokenStream tokens(&lexer);
    BNGParser parser(&tokens);
    parser.removeErrorListeners();
    auto* ctx = parser.param_name();
    return ctx != nullptr && parser.getNumberOfSyntaxErrors() == 0 &&
           tokens.LA(1) == antlr4::Token::EOF;
}

bool needsParamKeywordMangling(const std::string& ident) {
    if (ident == "_pi" || ident == "_e") {
        return false;
    }
    if (tokenizesAsPlainString(ident)) {
        return false;
    }
    return !isValidParamNameToken(ident);
}

std::string rewriteKeywordTokensInSegment(
    std::string_view segment,
    const std::unordered_set<std::string>& keywordParams,
    const std::unordered_set<std::string>& keywordFuncs) {
    std::string out;
    out.reserve(segment.size());
    char quote = '\0';
    bool escaped = false;
    std::size_t i = 0;
    while (i < segment.size()) {
        const char ch = segment[i];
        if (quote != '\0') {
            out.push_back(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            ++i;
            continue;
        }
        if (ch == '#') {
            out.append(segment, i, segment.size() - i);
            break;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (isIdentStart(ch) && (i == 0 || !isIdentChar(segment[i - 1]))) {
            std::size_t j = i + 1;
            while (j < segment.size() && isIdentChar(segment[j])) {
                ++j;
            }
            const std::string ident(segment.substr(i, j - i));
            std::size_t look = j;
            while (look < segment.size() && (segment[look] == ' ' || segment[look] == '\t')) {
                ++look;
            }
            const bool followedByLParen = (look < segment.size() && segment[look] == '(');
            if (followedByLParen && keywordFuncs.find(ident) != keywordFuncs.end()) {
                out.append(kKeywordIdentPrefix);
                out.append(ident);
            } else if (!followedByLParen && keywordParams.find(ident) != keywordParams.end()) {
                out.append(kKeywordIdentPrefix);
                out.append(ident);
            } else {
                out.append(ident);
            }
            i = j;
            continue;
        }
        out.push_back(ch);
        ++i;
    }
    return out;
}

std::size_t findUnquotedComment(std::string_view line) {
    char quote = '\0';
    bool escaped = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            continue;
        }
        if (ch == '#') {
            return i;
        }
    }
    return std::string_view::npos;
}

std::string rewritePatternMolsAndComps(
    std::string_view segment,
    const std::unordered_set<std::string>& keywordMols,
    const std::unordered_set<std::string>& keywordComps) {
    if (keywordMols.empty() && keywordComps.empty()) {
        return std::string(segment);
    }
    std::string out;
    out.reserve(segment.size());
    char quote = '\0';
    bool escaped = false;
    int parenDepth = 0;
    int braceDepth = 0;
    std::size_t i = 0;
    while (i < segment.size()) {
        const char ch = segment[i];
        if (quote != '\0') {
            out.push_back(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            ++i;
            continue;
        }
        if (ch == '#') {
            out.append(segment, i, segment.size() - i);
            break;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '(') {
            ++parenDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == ')') {
            if (parenDepth > 0) --parenDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '{') {
            ++braceDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '}') {
            if (braceDepth > 0) --braceDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '@' && !keywordComps.empty() && i + 1 < segment.size() &&
            isIdentStart(segment[i + 1])) {
            out.push_back('@');
            std::size_t j = i + 2;
            while (j < segment.size() && isIdentChar(segment[j])) ++j;
            const std::string ident(segment.substr(i + 1, j - (i + 1)));
            if (keywordComps.find(ident) != keywordComps.end()) {
                out.append(kKeywordIdentPrefix);
            }
            out.append(ident);
            i = j;
            continue;
        }
        if (parenDepth == 0 && braceDepth == 0 && !keywordMols.empty() && isIdentStart(ch) &&
            (i == 0 || !isIdentChar(segment[i - 1]))) {
            const char prev = (i > 0) ? segment[i - 1] : '\0';
            std::size_t j = i + 1;
            while (j < segment.size() && isIdentChar(segment[j])) ++j;
            const std::string ident(segment.substr(i, j - i));
            const bool isLabel = (j < segment.size() && segment[j] == ':');
            if (!isLabel && prev != '@' && prev != '~' && prev != '!' && prev != '%' &&
                keywordMols.find(ident) != keywordMols.end()) {
                out.append(kKeywordIdentPrefix);
            }
            out.append(ident);
            i = j;
            continue;
        }
        out.push_back(ch);
        ++i;
    }
    return out;
}

std::size_t findReactionArrow(std::string_view line, std::size_t& arrowLen) {
    char quote = '\0';
    bool escaped = false;
    int parenDepth = 0;
    for (std::size_t i = 0; i + 1 < line.size(); ++i) {
        const char ch = line[i];
        if (quote != '\0') {
            if (escaped) escaped = false;
            else if (ch == '\\') escaped = true;
            else if (ch == quote) quote = '\0';
            continue;
        }
        if (ch == '#') break;
        if (ch == '\'' || ch == '"') { quote = ch; continue; }
        if (ch == '(') { ++parenDepth; continue; }
        if (ch == ')') { if (parenDepth > 0) --parenDepth; continue; }
        if (parenDepth == 0) {
            if (ch == '<' && i + 2 < line.size() && line[i + 1] == '-' && line[i + 2] == '>') {
                arrowLen = 3;
                return i;
            }
            if (ch == '-' && line[i + 1] == '>') {
                arrowLen = 2;
                return i;
            }
        }
    }
    arrowLen = 0;
    return std::string_view::npos;
}

std::size_t findSpeciesListEnd(std::string_view text, std::size_t start) {
    auto skipWs = [&](std::size_t p) {
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
        return p;
    };
    auto scanOneTerm = [&](std::size_t p) {
        int parenDepth = 0;
        while (p < text.size()) {
            const char ch = text[p];
            if (ch == '#') break;
            if (ch == '(') { ++parenDepth; ++p; continue; }
            if (ch == ')') { if (parenDepth > 0) --parenDepth; ++p; continue; }
            if (parenDepth == 0 && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '+')) break;
            ++p;
        }
        return p;
    };
    std::size_t p = skipWs(start);
    p = scanOneTerm(p);
    std::size_t end = p;
    while (true) {
        const std::size_t next = skipWs(p);
        if (next < text.size() && text[next] == '+') {
            p = skipWs(next + 1);
            p = scanOneTerm(p);
            end = p;
        } else {
            break;
        }
    }
    return end;
}

std::size_t findRateLawEnd(std::string_view text) {
    auto skipWs = [&](std::size_t p) {
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r')) ++p;
        return p;
    };
    auto skipParenGroup = [&](std::size_t p) {
        int depth = 0;
        while (p < text.size()) {
            if (text[p] == '(') {
                ++depth;
            } else if (text[p] == ')') {
                --depth;
                if (depth == 0) return p + 1;
            }
            ++p;
        }
        return p;
    };
    std::size_t p = 0;
    bool expectOperand = true;
    while (true) {
        p = skipWs(p);
        if (p >= text.size()) return text.size();
        const char ch = text[p];
        if (expectOperand) {
            if (ch == '+' || ch == '-' || ch == '!' || ch == '~') {
                ++p;
                continue;
            }
            if (ch == '(') {
                p = skipParenGroup(p);
                expectOperand = false;
                continue;
            }
            if (std::isdigit(static_cast<unsigned char>(ch)) ||
                (ch == '.' && p + 1 < text.size() &&
                 std::isdigit(static_cast<unsigned char>(text[p + 1])))) {
                while (p < text.size() &&
                       (std::isdigit(static_cast<unsigned char>(text[p])) || text[p] == '.')) {
                    ++p;
                }
                if (p < text.size() && (text[p] == 'e' || text[p] == 'E')) {
                    std::size_t expPos = p + 1;
                    if (expPos < text.size() && (text[expPos] == '+' || text[expPos] == '-')) {
                        ++expPos;
                    }
                    if (expPos < text.size() &&
                        std::isdigit(static_cast<unsigned char>(text[expPos]))) {
                        p = expPos;
                        while (p < text.size() &&
                               std::isdigit(static_cast<unsigned char>(text[p]))) {
                            ++p;
                        }
                    }
                }
                expectOperand = false;
                continue;
            }
            if (isIdentStart(ch)) {
                while (p < text.size() && isIdentChar(text[p])) ++p;
                const std::size_t afterIdent = skipWs(p);
                if (afterIdent < text.size() && text[afterIdent] == '(') {
                    p = skipParenGroup(afterIdent);
                }
                expectOperand = false;
                continue;
            }
            return p;
        } else {
            if (p + 1 < text.size()) {
                const char c2 = text[p + 1];
                if ((ch == '=' && c2 == '=') || (ch == '!' && c2 == '=') ||
                    (ch == '<' && c2 == '=') || (ch == '>' && c2 == '=') ||
                    (ch == '&' && c2 == '&') || (ch == '|' && c2 == '|') ||
                    (ch == '^' && c2 == '^') || (ch == '*' && c2 == '*')) {
                    p += 2;
                    expectOperand = true;
                    continue;
                }
            }
            if (ch == '+' || ch == '-' || ch == '*' || ch == '/' ||
                ch == '^' || ch == '<' || ch == '>' || ch == ',') {
                ++p;
                expectOperand = true;
                continue;
            }
            return p;
        }
    }
}

std::string rewriteRuleModifiersSegment(
    std::string_view modSeg,
    const std::unordered_set<std::string>& exprKeywordSymbols,
    const std::unordered_set<std::string>& keywordFuncs,
    const std::unordered_set<std::string>& keywordMols,
    const std::unordered_set<std::string>& keywordComps) {
    std::string out;
    out.reserve(modSeg.size());
    std::size_t i = 0;
    while (i < modSeg.size()) {
        if (!isIdentStart(modSeg[i])) {
            out.push_back(modSeg[i]);
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        while (j < modSeg.size() && isIdentChar(modSeg[j])) ++j;
        const std::string_view tok = modSeg.substr(i, j - i);
        out.append(tok);
        i = j;
        if (tok == "include_reactants" || tok == "exclude_reactants" ||
            tok == "include_products" || tok == "exclude_products") {
            std::size_t lp = i;
            while (lp < modSeg.size() && (modSeg[lp] == ' ' || modSeg[lp] == '\t')) ++lp;
            if (lp < modSeg.size() && modSeg[lp] == '(') {
                int depth = 0;
                std::size_t rp = lp;
                while (rp < modSeg.size()) {
                    if (modSeg[rp] == '(') ++depth;
                    else if (modSeg[rp] == ')') {
                        --depth;
                        if (depth == 0) break;
                    }
                    ++rp;
                }
                if (rp < modSeg.size()) {
                    out.append(modSeg.substr(i, lp - i + 1));
                    const std::string_view inner = modSeg.substr(lp + 1, rp - lp - 1);
                    const std::size_t comma = inner.find(',');
                    if (comma != std::string_view::npos) {
                        out.append(inner.substr(0, comma + 1));
                        out.append(rewritePatternMolsAndComps(
                            inner.substr(comma + 1), keywordMols, keywordComps));
                    } else {
                        out.append(inner);
                    }
                    out.push_back(')');
                    i = rp + 1;
                }
            }
        } else if (tok == "delay" || tok == "priority") {
            std::size_t eq = i;
            while (eq < modSeg.size() && (modSeg[eq] == ' ' || modSeg[eq] == '\t')) ++eq;
            if (eq < modSeg.size() && modSeg[eq] == '=' &&
                (eq + 1 >= modSeg.size() || modSeg[eq + 1] != '=')) {
                out.append(modSeg.substr(i, eq - i + 1));
                const std::size_t afterEq = eq + 1;
                const std::size_t exprLen = findRateLawEnd(modSeg.substr(afterEq));
                out.append(rewriteKeywordTokensInSegment(
                    modSeg.substr(afterEq, exprLen), exprKeywordSymbols, keywordFuncs));
                i = afterEq + exprLen;
            }
        }
    }
    return out;
}

std::string normalizeKeywordIdentifiersAndFunctions(const std::string& source) {
    std::unordered_set<std::string> keywordParams;
    std::unordered_set<std::string> keywordFuncs;
    std::unordered_set<std::string> keywordMols;
    std::unordered_set<std::string> keywordComps;
    std::unordered_set<std::string> keywordObs;
    std::unordered_map<std::size_t, std::unordered_set<std::string>> functionLineKeywordArgs;

    enum class ScanBlock {
        None,
        Parameters,
        Functions,
        MoleculeTypes,
        Compartments,
        SeedSpecies,
        Observables,
        ReactionRules,
        EnergyPatterns,
        PopulationMaps,
        Events,
    };

    auto parseBlockTransition = [](const std::string& lowerCode, ScanBlock& block) -> bool {
        if (lowerCode == "begin parameters") { block = ScanBlock::Parameters; return true; }
        if (lowerCode == "begin functions") { block = ScanBlock::Functions; return true; }
        if (lowerCode == "begin molecule types" || lowerCode == "begin molecule_types" ||
            lowerCode == "begin molecules" || lowerCode == "begin molecular types") {
            block = ScanBlock::MoleculeTypes;
            return true;
        }
        if (lowerCode == "begin compartments") { block = ScanBlock::Compartments; return true; }
        if (lowerCode == "begin seed species" || lowerCode == "begin species") {
            block = ScanBlock::SeedSpecies;
            return true;
        }
        if (lowerCode == "begin observables") { block = ScanBlock::Observables; return true; }
        if (lowerCode == "begin reaction rules" || lowerCode == "begin reaction_rules" ||
            lowerCode == "begin reactions") {
            block = ScanBlock::ReactionRules;
            return true;
        }
        if (lowerCode == "begin energy patterns") { block = ScanBlock::EnergyPatterns; return true; }
        if (lowerCode == "begin population maps") { block = ScanBlock::PopulationMaps; return true; }
        if (lowerCode.rfind("begin bng3_events", 0) == 0) { block = ScanBlock::Events; return true; }
        if (lowerCode == "end parameters" || lowerCode == "end functions" ||
            lowerCode == "end molecule types" || lowerCode == "end molecule_types" ||
            lowerCode == "end molecules" || lowerCode == "end molecular types" ||
            lowerCode == "end compartments" || lowerCode == "end seed species" ||
            lowerCode == "end species" || lowerCode == "end observables" ||
            lowerCode == "end reaction rules" || lowerCode == "end reaction_rules" ||
            lowerCode == "end reactions" || lowerCode == "end energy patterns" ||
            lowerCode == "end population maps" || lowerCode == "end bng3_events" ||
            lowerCode == "end actions" || lowerCode == "end groups" ||
            lowerCode == "end barrier patterns" || lowerCode == "end units" ||
            lowerCode == "end protocol") {
            block = ScanBlock::None;
            return true;
        }
        return false;
    };

    auto skipOptionalIndexAndLabel = [](std::string_view code, std::size_t start) -> std::size_t {
        while (start < code.size() && (code[start] == ' ' || code[start] == '\t')) ++start;
        if (start < code.size() && std::isdigit(static_cast<unsigned char>(code[start]))) {
            std::size_t digitEnd = start;
            while (digitEnd < code.size() && std::isdigit(static_cast<unsigned char>(code[digitEnd]))) {
                ++digitEnd;
            }
            if (digitEnd < code.size() && (code[digitEnd] == ' ' || code[digitEnd] == '\t')) {
                start = digitEnd;
                while (start < code.size() && (code[start] == ' ' || code[start] == '\t')) ++start;
            }
        }
        if (start < code.size() && isIdentStart(code[start])) {
            std::size_t probe = start + 1;
            while (probe < code.size() && isIdentChar(code[probe])) ++probe;
            if (probe < code.size() && code[probe] == ':') {
                start = probe + 1;
                while (start < code.size() && (code[start] == ' ' || code[start] == '\t')) ++start;
            }
        }
        return start;
    };

    ScanBlock block = ScanBlock::None;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = (lineEnd == std::string::npos)
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string code = trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos)));
        const std::string lowerCode = toLower(code);

        if (parseBlockTransition(lowerCode, block)) {
            // Transition recorded
        } else if (block == ScanBlock::Parameters && !code.empty()) {
            const std::size_t start = skipOptionalIndexAndLabel(code, 0);
            if (start < code.size() && isIdentStart(code[start])) {
                std::size_t pos = start + 1;
                while (pos < code.size() && isIdentChar(code[pos])) ++pos;
                const std::string ident = code.substr(start, pos - start);
                if (needsParamKeywordMangling(ident)) {
                    std::size_t rest = pos;
                    while (rest < code.size() && (code[rest] == ' ' || code[rest] == '\t')) ++rest;
                    if (rest < code.size()) {
                        keywordParams.insert(ident);
                    }
                }
            }
        } else if (block == ScanBlock::Functions && !code.empty()) {
            const std::size_t start = skipOptionalIndexAndLabel(code, 0);
            if (start < code.size() && isIdentStart(code[start])) {
                std::size_t pos = start + 1;
                while (pos < code.size() && isIdentChar(code[pos])) ++pos;
                const std::string ident = code.substr(start, pos - start);
                std::size_t rest = pos;
                while (rest < code.size() && (code[rest] == ' ' || code[rest] == '\t')) ++rest;
                if (rest < code.size() && code[rest] == '(') {
                    if (ident != "priority" &&
                        !isBuiltinFunctionCallKeyword(toLower(ident)) &&
                        !tokenizesAsPlainString(ident)) {
                        keywordFuncs.insert(ident);
                    }
                    const std::size_t closeParen = code.find(')', rest + 1);
                    if (closeParen != std::string::npos) {
                        std::unordered_set<std::string> lineKwArgs;
                        std::size_t aStart = rest + 1;
                        while (aStart <= closeParen) {
                            const std::size_t comma = code.find(',', aStart);
                            const std::size_t aEnd =
                                (comma != std::string::npos && comma < closeParen)
                                    ? comma
                                    : closeParen;
                            const std::string arg = trimCopy(code.substr(aStart, aEnd - aStart));
                            if (!arg.empty() && isIdentStart(arg.front()) &&
                                std::all_of(arg.begin(), arg.end(), isIdentChar) &&
                                !tokenizesAsPlainString(arg)) {
                                lineKwArgs.insert(arg);
                            }
                            if (aEnd == closeParen) break;
                            aStart = comma + 1;
                        }
                        if (!lineKwArgs.empty()) {
                            functionLineKeywordArgs.emplace(lineStart, std::move(lineKwArgs));
                        }
                    }
                }
            }
        } else if (block == ScanBlock::MoleculeTypes && !code.empty()) {
            const std::size_t start = skipOptionalIndexAndLabel(code, 0);
            if (start < code.size() && isIdentStart(code[start])) {
                std::size_t pos = start + 1;
                while (pos < code.size() && isIdentChar(code[pos])) ++pos;
                const std::string ident = code.substr(start, pos - start);
                if (!tokenizesAsPlainString(ident)) {
                    keywordMols.insert(ident);
                }
            }
        } else if (block == ScanBlock::Compartments && !code.empty()) {
            const std::size_t start = skipOptionalIndexAndLabel(code, 0);
            if (start < code.size() && isIdentStart(code[start])) {
                std::size_t pos = start + 1;
                while (pos < code.size() && isIdentChar(code[pos])) ++pos;
                const std::string ident = code.substr(start, pos - start);
                if (!tokenizesAsPlainString(ident)) {
                    keywordComps.insert(ident);
                }
            }
        } else if (block == ScanBlock::Observables && !code.empty()) {
            std::size_t start = skipOptionalIndexAndLabel(code, 0);
            if (start < code.size() && isIdentStart(code[start])) {
                std::size_t pos = start + 1;
                while (pos < code.size() && isIdentChar(code[pos])) ++pos;
                const std::string tok1 = code.substr(start, pos - start);
                std::size_t next = pos;
                while (next < code.size() && (code[next] == ' ' || code[next] == '\t')) ++next;
                std::string obsName = tok1;
                const std::string lowerTok1 = toLower(tok1);
                if ((lowerTok1 == "molecules" || lowerTok1 == "species" || lowerTok1 == "counter") &&
                    next < code.size() && isIdentStart(code[next])) {
                    std::size_t pos2 = next + 1;
                    while (pos2 < code.size() && isIdentChar(code[pos2])) ++pos2;
                    std::size_t after2 = pos2;
                    while (after2 < code.size() && (code[after2] == ' ' || code[after2] == '\t')) ++after2;
                    if (after2 < code.size()) {
                        obsName = code.substr(next, pos2 - next);
                    }
                }
                if (obsName != "priority" && !tokenizesAsPlainString(obsName)) {
                    keywordObs.insert(obsName);
                }
            }
        }

        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }

    if (keywordParams.empty() && keywordFuncs.empty() && functionLineKeywordArgs.empty() &&
        keywordMols.empty() && keywordComps.empty() && keywordObs.empty()) {
        return source;
    }

    // Bare observable names that collide with keywords can be safely mangled
    // in expression positions except `time`, which serves as the simulation clock.
    std::unordered_set<std::string> exprKeywordSymbols = keywordParams;
    for (const auto& obs : keywordObs) {
        if (obs != "time") {
            exprKeywordSymbols.insert(obs);
        }
    }

    std::string result;
    result.reserve(source.size() + 64);
    block = ScanBlock::None;
    lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto afterNewline = (lineEnd == std::string::npos) ? source.size() : (lineEnd + 1);
        const auto lineLen = (lineEnd == std::string::npos)
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string code = trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos)));
        const std::string lowerCode = toLower(code);

        if (parseBlockTransition(lowerCode, block)) {
            result.append(source, lineStart, afterNewline - lineStart);
        } else {
            const bool isBlockBoundary =
                block == ScanBlock::None &&
                (lowerCode.rfind("begin ", 0) == 0 || lowerCode.rfind("end ", 0) == 0 ||
                 lowerCode == "begin" || lowerCode == "end");
            if (isBlockBoundary) {
                result.append(source, lineStart, afterNewline - lineStart);
            } else if (block == ScanBlock::MoleculeTypes) {
                const std::string_view codeSpan = commentPos == std::string_view::npos
                    ? rawLine
                    : rawLine.substr(0, commentPos);
                std::size_t codeTrimEnd = codeSpan.size();
                while (codeTrimEnd > 0 &&
                       (codeSpan[codeTrimEnd - 1] == ' ' ||
                        codeSpan[codeTrimEnd - 1] == '\t' ||
                        codeSpan[codeTrimEnd - 1] == '\r')) {
                    --codeTrimEnd;
                }
                constexpr std::string_view kPopTag = "population";
                bool hasTrailingPopTag = false;
                if (codeTrimEnd > kPopTag.size() &&
                    codeSpan.compare(codeTrimEnd - kPopTag.size(), kPopTag.size(), kPopTag) == 0) {
                    const char beforePop = codeSpan[codeTrimEnd - kPopTag.size() - 1];
                    hasTrailingPopTag = (beforePop == ' ' || beforePop == '\t');
                }
                const std::size_t prefixEnd = hasTrailingPopTag ? (codeTrimEnd - kPopTag.size()) : rawLine.size();
                std::string rewritten = rewritePatternMolsAndComps(
                    rawLine.substr(0, prefixEnd), keywordMols, keywordComps);
                rewritten = rewriteKeywordTokensInSegment(rewritten, keywordParams, keywordFuncs);
                result.append(rewritten);
                if (hasTrailingPopTag) {
                    result.append(rawLine.substr(prefixEnd));
                }
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else if (block == ScanBlock::Compartments && !code.empty()) {
                const std::string_view codeSpan = commentPos == std::string_view::npos
                    ? rawLine : rawLine.substr(0, commentPos);
                const std::string_view commentSpan = commentPos == std::string_view::npos
                    ? std::string_view{} : rawLine.substr(commentPos);
                std::size_t nameStart = skipOptionalIndexAndLabel(codeSpan, 0);
                if (nameStart < codeSpan.size() && isIdentStart(codeSpan[nameStart])) {
                    std::size_t nameEnd = nameStart + 1;
                    while (nameEnd < codeSpan.size() && isIdentChar(codeSpan[nameEnd])) ++nameEnd;
                    const std::string compName(codeSpan.substr(nameStart, nameEnd - nameStart));
                    result.append(codeSpan, 0, nameStart);
                    if (keywordComps.find(compName) != keywordComps.end()) {
                        result.append(kKeywordIdentPrefix);
                    }
                    result.append(compName);
                    // Handle optional parent compartment name at end of line
                    std::string_view tail = codeSpan.substr(nameEnd);
                    std::size_t trimEnd = tail.size();
                    while (trimEnd > 0 && (tail[trimEnd - 1] == ' ' || tail[trimEnd - 1] == '\t' || tail[trimEnd - 1] == '\r')) {
                        --trimEnd;
                    }
                    std::size_t lastTokStart = trimEnd;
                    while (lastTokStart > 0 && isIdentChar(tail[lastTokStart - 1])) --lastTokStart;
                    const std::string lastTok(tail.substr(lastTokStart, trimEnd - lastTokStart));
                    // Check if lastTok is a separate trailing parent token (after dim and vol)
                    bool hasParentToken = !lastTok.empty() && isIdentStart(lastTok.front()) &&
                                          lastTokStart > 0 &&
                                          (tail[lastTokStart - 1] == ' ' || tail[lastTokStart - 1] == '\t') &&
                                          keywordComps.find(lastTok) != keywordComps.end();
                    if (hasParentToken) {
                        // Ensure at least two tokens (dim and vol) precede lastTok
                        std::string_view beforeParent = tail.substr(0, lastTokStart);
                        std::size_t p = 0;
                        int tokCount = 0;
                        while (p < beforeParent.size()) {
                            while (p < beforeParent.size() && (beforeParent[p] == ' ' || beforeParent[p] == '\t')) ++p;
                            if (p >= beforeParent.size()) break;
                            ++tokCount;
                            int pd = 0;
                            while (p < beforeParent.size() && (pd > 0 || (beforeParent[p] != ' ' && beforeParent[p] != '\t'))) {
                                if (beforeParent[p] == '(') ++pd;
                                else if (beforeParent[p] == ')' && pd > 0) --pd;
                                ++p;
                            }
                        }
                        hasParentToken = (tokCount >= 2);
                    }
                    if (hasParentToken) {
                        result.append(rewriteKeywordTokensInSegment(tail.substr(0, lastTokStart), keywordParams, keywordFuncs));
                        result.append(kKeywordIdentPrefix);
                        result.append(lastTok);
                        result.append(tail.substr(trimEnd));
                    } else {
                        result.append(rewriteKeywordTokensInSegment(tail, keywordParams, keywordFuncs));
                    }
                    result.append(commentSpan);
                } else {
                    result.append(rawLine);
                }
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else if (block == ScanBlock::SeedSpecies && !code.empty()) {
                const std::string_view codeSpan = commentPos == std::string_view::npos
                    ? rawLine : rawLine.substr(0, commentPos);
                const std::string_view commentSpan = commentPos == std::string_view::npos
                    ? std::string_view{} : rawLine.substr(commentPos);
                std::size_t p = skipOptionalIndexAndLabel(codeSpan, 0);
                // Scan species pattern (may have leading $ or @comp: followed by molecule pattern)
                const std::size_t patEnd = findSpeciesListEnd(codeSpan, p);
                result.append(codeSpan, 0, p);
                result.append(rewritePatternMolsAndComps(codeSpan.substr(p, patEnd - p), keywordMols, keywordComps));
                result.append(rewriteKeywordTokensInSegment(codeSpan.substr(patEnd), keywordParams, keywordFuncs));
                result.append(commentSpan);
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else if (block == ScanBlock::Observables && !code.empty()) {
                const std::string_view codeSpan = commentPos == std::string_view::npos
                    ? rawLine : rawLine.substr(0, commentPos);
                const std::string_view commentSpan = commentPos == std::string_view::npos
                    ? std::string_view{} : rawLine.substr(commentPos);
                std::size_t p = skipOptionalIndexAndLabel(codeSpan, 0);
                if (p < codeSpan.size() && isIdentStart(codeSpan[p])) {
                    std::size_t tok1End = p + 1;
                    while (tok1End < codeSpan.size() && isIdentChar(codeSpan[tok1End])) ++tok1End;
                    const std::string tok1(codeSpan.substr(p, tok1End - p));
                    const std::string lowerTok1 = toLower(tok1);
                    std::size_t nameStart = p;
                    std::size_t nameEnd = tok1End;
                    if (lowerTok1 == "molecules" || lowerTok1 == "species" || lowerTok1 == "counter") {
                        std::size_t next = tok1End;
                        while (next < codeSpan.size() && (codeSpan[next] == ' ' || codeSpan[next] == '\t')) ++next;
                        if (next < codeSpan.size() && isIdentStart(codeSpan[next])) {
                            std::size_t tok2End = next + 1;
                            while (tok2End < codeSpan.size() && isIdentChar(codeSpan[tok2End])) ++tok2End;
                            std::size_t after2 = tok2End;
                            while (after2 < codeSpan.size() && (codeSpan[after2] == ' ' || codeSpan[after2] == '\t')) ++after2;
                            if (after2 < codeSpan.size()) {
                                nameStart = next;
                                nameEnd = tok2End;
                            }
                        }
                    }
                    const std::string obsName(codeSpan.substr(nameStart, nameEnd - nameStart));
                    result.append(codeSpan, 0, nameStart);
                    if (keywordObs.find(obsName) != keywordObs.end()) {
                        result.append(kKeywordIdentPrefix);
                    }
                    result.append(obsName);
                    result.append(rewritePatternMolsAndComps(codeSpan.substr(nameEnd), keywordMols, keywordComps));
                    result.append(commentSpan);
                } else {
                    result.append(rawLine);
                }
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else if (block == ScanBlock::ReactionRules && !code.empty()) {
                const std::string_view codeSpan = commentPos == std::string_view::npos
                    ? rawLine : rawLine.substr(0, commentPos);
                const std::string_view commentSpan = commentPos == std::string_view::npos
                    ? std::string_view{} : rawLine.substr(commentPos);
                std::size_t arrowLen = 0;
                const std::size_t arrowPos = findReactionArrow(codeSpan, arrowLen);
                if (arrowPos != std::string_view::npos) {
                    const std::size_t prodEnd = findSpeciesListEnd(codeSpan, arrowPos + arrowLen);
                    result.append(rewritePatternMolsAndComps(codeSpan.substr(0, prodEnd), keywordMols, keywordComps));
                    const std::string_view rateAndMods = codeSpan.substr(prodEnd);
                    const std::size_t rateEnd = findRateLawEnd(rateAndMods);
                    result.append(rewriteKeywordTokensInSegment(
                        rateAndMods.substr(0, rateEnd), exprKeywordSymbols, keywordFuncs));
                    if (rateEnd < rateAndMods.size()) {
                        result.append(rewriteRuleModifiersSegment(
                            rateAndMods.substr(rateEnd), exprKeywordSymbols, keywordFuncs,
                            keywordMols, keywordComps));
                    }
                    result.append(commentSpan);
                } else {
                    result.append(rewriteKeywordTokensInSegment(rawLine, exprKeywordSymbols, keywordFuncs));
                }
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else if ((block == ScanBlock::EnergyPatterns || block == ScanBlock::PopulationMaps) && !code.empty()) {
                const std::string_view codeSpan = commentPos == std::string_view::npos
                    ? rawLine : rawLine.substr(0, commentPos);
                const std::string_view commentSpan = commentPos == std::string_view::npos
                    ? std::string_view{} : rawLine.substr(commentPos);
                const std::size_t p = skipOptionalIndexAndLabel(codeSpan, 0);
                const std::size_t patEnd = findSpeciesListEnd(codeSpan, p);
                result.append(codeSpan, 0, p);
                result.append(rewritePatternMolsAndComps(codeSpan.substr(p, patEnd - p), keywordMols, keywordComps));
                result.append(rewriteKeywordTokensInSegment(codeSpan.substr(patEnd), exprKeywordSymbols, keywordFuncs));
                result.append(commentSpan);
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else if (block == ScanBlock::Functions || block == ScanBlock::Events) {
                const auto fnArgsIt = functionLineKeywordArgs.find(lineStart);
                if (fnArgsIt != functionLineKeywordArgs.end()) {
                    auto mergedParams = exprKeywordSymbols;
                    mergedParams.insert(fnArgsIt->second.begin(), fnArgsIt->second.end());
                    result.append(rewriteKeywordTokensInSegment(rawLine, mergedParams, keywordFuncs));
                } else {
                    result.append(rewriteKeywordTokensInSegment(rawLine, exprKeywordSymbols, keywordFuncs));
                }
                if (lineEnd != std::string::npos) result.push_back('\n');
            } else {
                result.append(rewriteKeywordTokensInSegment(rawLine, keywordParams, keywordFuncs));
                if (lineEnd != std::string::npos) result.push_back('\n');
            }
        }

        if (lineEnd == std::string::npos) break;
        lineStart = afterNewline;
    }
    return result;
}

std::string normalizeExpressionKeywords(const std::string& exprText) {
    std::string out;
    out.reserve(exprText.size());
    char quote = '\0';
    bool escaped = false;
    std::size_t i = 0;
    while (i < exprText.size()) {
        const char ch = exprText[i];
        if (quote != '\0') {
            out.push_back(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            ++i;
            continue;
        }
        if (ch == '#') {
            out.append(exprText, i, exprText.size() - i);
            break;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (isIdentStart(ch) && (i == 0 || !isIdentChar(exprText[i - 1]))) {
            std::size_t j = i + 1;
            while (j < exprText.size() && isIdentChar(exprText[j])) ++j;
            const std::string ident = exprText.substr(i, j - i);
            std::size_t look = j;
            while (look < exprText.size() && (exprText[look] == ' ' || exprText[look] == '\t')) {
                ++look;
            }
            const bool followedByLParen = (look < exprText.size() && exprText[look] == '(');
            if (followedByLParen &&
                ident != "priority" &&
                !isBuiltinFunctionCallKeyword(toLower(ident)) &&
                !tokenizesAsPlainString(ident)) {
                out.append(kKeywordIdentPrefix);
                out.append(ident);
            } else if (!followedByLParen && needsParamKeywordMangling(ident)) {
                out.append(kKeywordIdentPrefix);
                out.append(ident);
            } else {
                out.append(ident);
            }
            i = j;
            continue;
        }
        out.push_back(ch);
        ++i;
    }
    return out;
}

bool isEmptyReactantFunctionDeclaration(const std::string& line) {
    const auto comment = line.find('#');
    const auto code = trimCopy(
        comment == std::string::npos ? line : line.substr(0, comment));
    static constexpr std::string_view prefix = "reactant_";
    if (code.size() <= prefix.size() + 2 ||
        code.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }

    std::size_t position = prefix.size();
    if (code[position] < '1' || code[position] > '9') return false;
    ++position;
    while (position < code.size() &&
           std::isspace(static_cast<unsigned char>(code[position]))) {
        ++position;
    }
    return code.compare(position, 2, "()") == 0 && position + 2 == code.size();
}

// The legacy NFsim XML parser accepts empty reactant_N() declarations as
// placeholders.  They carry no user-defined expression; CompositeFunction
// materializes the corresponding mapping count when a reaction evaluates its
// rate.  Keep the generated ANTLR grammar strict for ordinary functions and
// erase only these source-backed placeholders before parsing.
std::string normalizeEmptyReactantFunctionDeclarations(const std::string& source) {
    if (!containsAsciiInsensitive(source, "functions")) return source;
    std::string result;
    result.reserve(source.size());
    bool insideFunctions = false;

    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLength = lineEnd == std::string::npos
                                    ? source.size() - lineStart
                                    : lineEnd - lineStart;
        const auto line = source.substr(lineStart, lineLength);
        const auto normalizedHeader = normalizedBlockHeader(line);
        if (normalizedHeader == "begin functions") {
            insideFunctions = true;
            result.append(line);
        } else if (normalizedHeader == "end functions") {
            insideFunctions = false;
            result.append(line);
        } else if (insideFunctions && isEmptyReactantFunctionDeclaration(line)) {
            result.append("# BNG3: legacy empty reactant-count placeholder");
        } else {
            result.append(line);
        }

        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

std::string normalizeLegacyActionNames(const std::string& source) {
    if (source.find("readNetwork") == std::string::npos &&
        source.find("readModel") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size());

    bool atLineStart = true;
    std::size_t index = 0;
    while (index < source.size()) {
        if (atLineStart) {
            if (source[index] == ' ' || source[index] == '\t' || source[index] == '\r') {
                result.push_back(source[index++]);
                continue;
            }

            if (source[index] == '#') {
                const auto lineEnd = source.find('\n', index);
                const auto end = lineEnd == std::string::npos ? source.size() : lineEnd;
                result.append(source, index, end - index);
                index = end;
                continue;
            }

            constexpr std::array<std::string_view, 2> legacyNames = {
                "readNetwork", "readModel"};
            bool normalized = false;
            for (const auto legacyName : legacyNames) {
                if (source.compare(index, legacyName.size(), legacyName) != 0) continue;
                const auto afterName = index + legacyName.size();
                std::size_t next = afterName;
                while (next < source.size() &&
                       (source[next] == ' ' || source[next] == '\t' || source[next] == '\r')) {
                    ++next;
                }
                if (next < source.size() && source[next] == '(') {
                    result += "readFile";
                    index = afterName;
                    normalized = true;
                    break;
                }
            }
            if (normalized) {
                atLineStart = false;
                continue;
            }

            atLineStart = false;
        }

        const char current = source[index++];
        result.push_back(current);
        if (current == '\n') atLineStart = true;
    }

    return result;
}

// The action argument grammar does not generate an empty list alternative,
// while BNG2 accepts actions=>[] as an explicit request to generate without
// embedding or executing any actions. Rewrite only that source-level option
// value to a quoted sentinel; ActionDispatch converts the sentinel back to an
// empty vector. Quotes and comments are skipped so model text is preserved.
std::string normalizeEmptyHybridActionList(const std::string& source) {
    if (source.find("actions") == std::string::npos ||
        source.find('[') == std::string::npos) {
        return source;
    }
    constexpr std::string_view key = "actions";
    constexpr std::string_view replacement =
        "actions=>[\"__BNG3_EMPTY_HYBRID_ACTION_LIST__\"]";
    std::string result;
    result.reserve(source.size());
    char quote = '\0';
    bool escaped = false;
    bool comment = false;

    for (std::size_t index = 0; index < source.size();) {
        const char current = source[index];
        if (comment) {
            result.push_back(current);
            ++index;
            comment = current != '\n';
            continue;
        }
        if (quote != '\0') {
            result.push_back(current);
            ++index;
            if (escaped) {
                escaped = false;
            } else if (current == '\\') {
                escaped = true;
            } else if (current == quote) {
                quote = '\0';
            }
            continue;
        }
        if (current == '#') {
            comment = true;
            result.push_back(current);
            ++index;
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
            result.push_back(current);
            ++index;
            continue;
        }

        const bool leftBoundary = index == 0 ||
            !(std::isalnum(static_cast<unsigned char>(source[index - 1])) ||
              source[index - 1] == '_');
        if (leftBoundary && source.compare(index, key.size(), key) == 0) {
            auto afterKey = index + key.size();
            const bool rightBoundary = afterKey == source.size() ||
                !(std::isalnum(static_cast<unsigned char>(source[afterKey])) ||
                  source[afterKey] == '_');
            if (rightBoundary) {
                auto valueStart = afterKey;
                while (valueStart < source.size() &&
                       std::isspace(static_cast<unsigned char>(source[valueStart]))) {
                    ++valueStart;
                }
                if (source.compare(valueStart, 2, "=>") == 0) {
                    auto listStart = valueStart + 2;
                    while (listStart < source.size() &&
                           std::isspace(static_cast<unsigned char>(source[listStart]))) {
                        ++listStart;
                    }
                    if (listStart < source.size() && source[listStart] == '[') {
                        auto listEnd = listStart + 1;
                        while (listEnd < source.size() &&
                               std::isspace(static_cast<unsigned char>(source[listEnd]))) {
                            ++listEnd;
                        }
                        if (listEnd < source.size() && source[listEnd] == ']') {
                            result.append(replacement);
                            index = listEnd + 1;
                            continue;
                        }
                    }
                }
            }
        }
        result.push_back(current);
        ++index;
    }
    return result;
}

bool isLooseActionLine(const std::string& line) {
    static constexpr std::array<std::string_view, 29> actionNames = {
        "generate_network", "generatenetwork", "simulate", "simulate_ode",
        "simulate_ssa", "simulate_nf", "simulate_pla", "simulate_ps", "simulate_psa",
        "simulate_rm", "simulate_protocol", "writefile", "writexml",
        "writesbml", "writesbmlmulti", "writenetwork", "writemodel",
        "writemfile", "writemexfile", "writecppfile", "writecpyfile",
        "writelatex", "writemdl", "writessc", "writessccfg",
        "setconcentration", "addconcentration", "setparameter", "setvolume"};

    auto trimmed = trimCopy(line);
    if (trimmed.empty() || trimmed.front() == '#') return false;
    const auto comment = trimmed.find('#');
    if (comment != std::string::npos) trimmed.resize(comment);

    std::size_t nameEnd = 0;
    while (nameEnd < trimmed.size() &&
           (std::isalnum(static_cast<unsigned char>(trimmed[nameEnd])) ||
            trimmed[nameEnd] == '_')) {
        ++nameEnd;
    }
    if (nameEnd == 0) return false;

    auto name = trimmed.substr(0, nameEnd);
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char value) {
        return static_cast<char>(std::tolower(value));
    });
    if (std::find(actionNames.begin(), actionNames.end(), name) == actionNames.end()) {
        return false;
    }
    while (nameEnd < trimmed.size() &&
           std::isspace(static_cast<unsigned char>(trimmed[nameEnd]))) {
        ++nameEnd;
    }
    return nameEnd < trimmed.size() && trimmed[nameEnd] == '(';
}

std::string normalizeLooseActionsInsideModel(const std::string& source) {
    const auto hasTrailingContinuation = [](std::string_view rawLine) {
        const auto comment = rawLine.find('#');
        const auto code = comment == std::string_view::npos ? rawLine : rawLine.substr(0, comment);
        const auto last = code.find_last_not_of(" \t\r");
        return last != std::string_view::npos && code[last] == '\\';
    };

    // Fast zero-allocation scan: check whether any loose action line exists
    // directly inside `begin model ... end model`.
    {
        bool insideModel = false;
        int nestedBlockDepth = 0;
        bool hasLoose = false;
        std::size_t lineStart = 0;
        while (lineStart <= source.size()) {
            const auto lineEnd = source.find('\n', lineStart);
            const auto lineLength = lineEnd == std::string::npos
                                         ? source.size() - lineStart
                                         : lineEnd - lineStart;
            const std::string_view line(source.data() + lineStart, lineLength);
            std::string_view command, block;
            extractFirstTwoWords(line, command, block);
            if (!insideModel) {
                if (asciiEqualsLower(command, "begin") && asciiEqualsLower(block, "model")) {
                    insideModel = true;
                    nestedBlockDepth = 0;
                }
            } else if (asciiEqualsLower(command, "end") && asciiEqualsLower(block, "model")) {
                insideModel = false;
                nestedBlockDepth = 0;
            } else if (nestedBlockDepth == 0 && line.find('(') != std::string_view::npos &&
                       isLooseActionLine(std::string(line))) {
                hasLoose = true;
                break;
            } else if (!block.empty() && isIdentStart(block.front())) {
                if (asciiEqualsLower(command, "begin")) {
                    ++nestedBlockDepth;
                } else if (asciiEqualsLower(command, "end") && nestedBlockDepth > 0) {
                    --nestedBlockDepth;
                }
            }
            if (lineEnd == std::string::npos) break;
            lineStart = lineEnd + 1;
        }
        if (!hasLoose) return source;
    }

    std::vector<std::string> output;
    std::vector<std::string> deferredActions;
    bool insideModel = false;
    bool deferringContinuation = false;
    int nestedBlockDepth = 0;
    const bool hadTrailingNewline = !source.empty() && source.back() == '\n';

    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLength = lineEnd == std::string::npos
                                     ? source.size() - lineStart
                                     : lineEnd - lineStart;
        const std::string_view lineView(source.data() + lineStart, lineLength);
        std::string_view command, block;
        extractFirstTwoWords(lineView, command, block);

        if (!insideModel) {
            output.emplace_back(lineView);
            if (asciiEqualsLower(command, "begin") && asciiEqualsLower(block, "model")) {
                insideModel = true;
                nestedBlockDepth = 0;
                deferringContinuation = false;
            }
        } else if (deferringContinuation) {
            deferredActions.emplace_back(lineView);
            deferringContinuation = hasTrailingContinuation(lineView);
        } else if (asciiEqualsLower(command, "end") && asciiEqualsLower(block, "model")) {
            output.emplace_back(lineView);
            output.insert(output.end(), deferredActions.begin(), deferredActions.end());
            deferredActions.clear();
            insideModel = false;
            nestedBlockDepth = 0;
        } else if (nestedBlockDepth == 0 && isLooseActionLine(std::string(lineView))) {
            deferredActions.emplace_back(lineView);
            deferringContinuation = hasTrailingContinuation(lineView);
        } else {
            output.emplace_back(lineView);
            if (!block.empty() && isIdentStart(block.front())) {
                if (asciiEqualsLower(command, "begin")) {
                    ++nestedBlockDepth;
                } else if (asciiEqualsLower(command, "end") && nestedBlockDepth > 0) {
                    --nestedBlockDepth;
                }
            }
        }

        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }

    output.insert(output.end(), deferredActions.begin(), deferredActions.end());
    return joinLines(output, hadTrailingNewline);
}

std::string normalizeMixedTopLevelActions(const std::string& source) {
    bool hasBeginModel = false;
    std::size_t lastModelBlockEndLine = 0;
    bool sawAnyNonActionBlock = false;
    {
        bool inModel = false;
        int depth = 0;
        std::size_t lineIdx = 0;
        std::size_t lineStart = 0;
        while (lineStart <= source.size()) {
            const auto lineEnd = source.find('\n', lineStart);
            const auto lineLen = (lineEnd == std::string::npos)
                                     ? (source.size() - lineStart)
                                     : (lineEnd - lineStart);
            const std::string_view rawLine(source.data() + lineStart, lineLen);
            const auto comment = rawLine.find('#');
            const auto code = toLower(trimCopy(std::string(
                comment == std::string::npos ? rawLine : rawLine.substr(0, comment))));
            if (code == "begin model") {
                hasBeginModel = true;
                inModel = true;
            } else if (code == "end model") {
                inModel = false;
            } else if (!inModel) {
                if (code.rfind("begin ", 0) == 0 && code != "begin actions") {
                    ++depth;
                    sawAnyNonActionBlock = true;
                } else if (code.rfind("end ", 0) == 0 && code != "end actions") {
                    if (depth > 0) --depth;
                    if (depth == 0) {
                        lastModelBlockEndLine = lineIdx;
                        sawAnyNonActionBlock = true;
                    }
                }
            }
            if (lineEnd == std::string::npos) break;
            lineStart = lineEnd + 1;
            ++lineIdx;
        }
    }

    std::string result;
    result.reserve(source.size());
    bool inModel = false;
    std::size_t lineIdx = 0;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = (lineEnd == std::string::npos)
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto comment = rawLine.find('#');
        const auto code = toLower(trimCopy(std::string(
            comment == std::string::npos ? rawLine : rawLine.substr(0, comment))));
        if (code == "begin model") {
            inModel = true;
            result.append(rawLine);
        } else if (code == "end model") {
            inModel = false;
            result.append(rawLine);
        } else if (!inModel &&
                   (hasBeginModel || !sawAnyNonActionBlock || lineIdx > lastModelBlockEndLine) &&
                   (code == "begin actions" || code == "end actions")) {
            result.append("# BNG3: unwrapped top-level actions delimiter");
        } else {
            result.append(rawLine);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
        ++lineIdx;
    }
    return result;
}

std::string stripLineComments(const std::string& source) {
    std::string result;
    result.reserve(source.size());
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view line(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(line);
        result.append(commentPos == std::string_view::npos ? line : line.substr(0, commentPos));
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

std::map<std::pair<std::string, std::string>, int> parseDeclaredMaxIntegerStates(
    const std::string& codeOnlySource) {
    std::map<std::pair<std::string, std::string>, int> maxByComponent;
    bool inMoleculeTypes = false;
    std::size_t lineStart = 0;
    while (lineStart <= codeOnlySource.size()) {
        const auto lineEnd = codeOnlySource.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (codeOnlySource.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string line = trimCopy(codeOnlySource.substr(lineStart, lineLen));
        const std::string header = toLower(line);
        if (header == "begin molecule types") {
            inMoleculeTypes = true;
        } else if (header == "end molecule types") {
            inMoleculeTypes = false;
        } else if (inMoleculeTypes && !line.empty()) {
            const auto openParen = line.find('(');
            const auto closeParen = openParen != std::string::npos ? line.find(')', openParen + 1) : std::string::npos;
            if (openParen != std::string::npos && closeParen != std::string::npos) {
                const std::string molName = trimCopy(line.substr(0, openParen));
                const std::string compList = line.substr(openParen + 1, closeParen - openParen - 1);
                std::size_t pos = 0;
                while (pos <= compList.size()) {
                    const auto comma = compList.find(',', pos);
                    const std::string entry = trimCopy(
                        comma == std::string::npos
                            ? compList.substr(pos)
                            : compList.substr(pos, comma - pos));
                    if (!entry.empty()) {
                        const auto firstTilde = entry.find('~');
                        if (firstTilde != std::string::npos) {
                            const std::string compName = trimCopy(entry.substr(0, firstTilde));
                            std::size_t stPos = firstTilde + 1;
                            while (stPos <= entry.size()) {
                                const auto nextTilde = entry.find('~', stPos);
                                const std::string stateText = trimCopy(
                                    nextTilde == std::string::npos
                                        ? entry.substr(stPos)
                                        : entry.substr(stPos, nextTilde - stPos));
                                if (!stateText.empty() &&
                                    std::all_of(stateText.begin(), stateText.end(), [](unsigned char c) {
                                        return std::isdigit(c) != 0;
                                    })) {
                                    try {
                                        std::size_t consumed = 0;
                                        const int val = std::stoi(stateText, &consumed);
                                        if (consumed == stateText.size()) {
                                            auto key = std::make_pair(molName, compName);
                                            auto it = maxByComponent.find(key);
                                            if (it == maxByComponent.end() || val > it->second) {
                                                maxByComponent[std::move(key)] = val;
                                            }
                                        }
                                    } catch (const std::exception&) {
                                    }
                                }
                                if (nextTilde == std::string::npos) break;
                                stPos = nextTilde + 1;
                            }
                        }
                    }
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
            }
        }
        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }
    return maxByComponent;
}

int maximumIntegerState(const std::string& codeOnlySource) {
    int maximum = -1;
    for (std::size_t index = 0; index < codeOnlySource.size(); ++index) {
        if (codeOnlySource[index] != '~') continue;
        std::size_t number = index + 1;
        bool isBoundRange = false;
        if (number < codeOnlySource.size() && codeOnlySource[number] == '^') {
            if (number + 1 >= codeOnlySource.size() || codeOnlySource[number + 1] != '[') continue;
            number += 2;
            isBoundRange = true;
        }
        if (number >= codeOnlySource.size() ||
            !std::isdigit(static_cast<unsigned char>(codeOnlySource[number]))) {
            continue;
        }
        int value = 0;
        while (number < codeOnlySource.size() &&
               std::isdigit(static_cast<unsigned char>(codeOnlySource[number]))) {
            const int digit = codeOnlySource[number] - '0';
            if (value > (std::numeric_limits<int>::max() - digit) / 10) {
                value = std::numeric_limits<int>::max();
                break;
            }
            value = value * 10 + digit;
            ++number;
        }
        // Ignore alphanumeric state names like ~2P or ~1e2 that merely start with digits.
        if (!isBoundRange && number < codeOnlySource.size() &&
            (std::isalpha(static_cast<unsigned char>(codeOnlySource[number])) ||
             codeOnlySource[number] == '_')) {
            continue;
        }
        maximum = std::max(maximum, value);
    }
    return maximum;
}

std::pair<std::string, std::string> extractTransitionTarget(
    std::string_view code, std::size_t boundPos) {
    // Extract component name directly preceding `~^[`.
    std::size_t compEnd = boundPos;
    while (compEnd > 0 && std::isspace(static_cast<unsigned char>(code[compEnd - 1]))) {
        --compEnd;
    }
    std::size_t compStart = compEnd;
    while (compStart > 0 &&
           (std::isalnum(static_cast<unsigned char>(code[compStart - 1])) ||
            code[compStart - 1] == '_')) {
        --compStart;
    }
    const std::string compName(code.substr(compStart, compEnd - compStart));

    // Find enclosing '(' for this component list, then extract molecule name.
    int parenDepth = 0;
    std::size_t openParen = std::string_view::npos;
    for (std::size_t i = compStart; i > 0; --i) {
        const char ch = code[i - 1];
        if (ch == ')') {
            ++parenDepth;
        } else if (ch == '(') {
            if (parenDepth == 0) {
                openParen = i - 1;
                break;
            }
            --parenDepth;
        }
    }
    if (openParen == std::string_view::npos) {
        return {{}, compName};
    }

    std::size_t cursor = openParen;
    // Skip whitespace and any molecule suffix tags ($1, %1, @COMP) before '('.
    while (cursor > 0) {
        while (cursor > 0 && std::isspace(static_cast<unsigned char>(code[cursor - 1]))) {
            --cursor;
        }
        std::size_t identEnd = cursor;
        while (cursor > 0 &&
               (std::isalnum(static_cast<unsigned char>(code[cursor - 1])) ||
                code[cursor - 1] == '_')) {
            --cursor;
        }
        if (cursor > 0 && (code[cursor - 1] == '$' || code[cursor - 1] == '%' || code[cursor - 1] == '@')) {
            --cursor;
            continue;
        }
        return {std::string(code.substr(cursor, identEnd - cursor)), compName};
    }
    return {{}, compName};
}

std::vector<std::string> expandIntegerStateTransition(
    const std::string& line,
    int fallbackMaximumState,
    const std::map<std::pair<std::string, std::string>, int>& declaredMax) {
    const auto commentPos = findUnquotedComment(line);
    const std::string_view code = commentPos == std::string_view::npos
                                      ? std::string_view(line)
                                      : std::string_view(line).substr(0, commentPos);

    const auto increment = code.find("~++");
    const auto decrement = code.find("~--");
    const bool isIncrement = increment != std::string_view::npos;
    const bool isDecrement = decrement != std::string_view::npos;
    if (isIncrement == isDecrement) return {line};

    const auto transition = isIncrement ? increment : decrement;
    const std::string transitionText = isIncrement ? "~++" : "~--";
    if (code.find(transitionText, transition + 1) != std::string_view::npos) {
        return {line};
    }

    const auto boundPos = code.rfind("~^[", transition);
    if (boundPos == std::string_view::npos ||
        code.find("~^[", boundPos + 1) != std::string_view::npos) {
        return {line};
    }
    const auto boundEnd = code.find(']', boundPos + 3);
    if (boundEnd == std::string_view::npos || boundEnd >= transition) {
        return {line};
    }

    const std::string boundText(code.substr(boundPos + 3, boundEnd - boundPos - 3));
    if (boundText.empty() ||
        !std::all_of(boundText.begin(), boundText.end(), [](unsigned char value) {
            return std::isdigit(value) != 0;
        })) {
        return {line};
    }

    std::size_t consumed = 0;
    int bound = 0;
    try {
        bound = std::stoi(boundText, &consumed);
    } catch (const std::exception&) {
        return {line};
    }
    if (consumed != boundText.size()) return {line};

    int effectiveMaximum = fallbackMaximumState;
    if (isDecrement) {
        const auto target = extractTransitionTarget(code, boundPos);
        if (!target.first.empty() && !target.second.empty()) {
            const auto it = declaredMax.find(target);
            if (it != declaredMax.end()) {
                effectiveMaximum = it->second;
            }
        }
    }

    const int firstState = isIncrement ? 0 : 1;
    const int lastState = isIncrement ? bound - 1 : effectiveMaximum;
    if (lastState < firstState) return {line};
    constexpr int maxExpandedStates = 10000;
    if (lastState > firstState + maxExpandedStates - 1) return {line};

    std::vector<std::string> expanded;
    expanded.reserve(static_cast<std::size_t>(lastState - firstState + 1));
    for (int state = firstState; state <= lastState; ++state) {
        auto replacement = line;
        replacement.replace(boundPos, boundEnd - boundPos + 1,
                            "~" + std::to_string(state));
        const auto replacementTransition = replacement.find(transitionText);
        if (replacementTransition == std::string::npos) return {line};
        replacement.replace(replacementTransition, transitionText.size(),
                            "~" + std::to_string(state + (isIncrement ? 1 : -1)));
        expanded.push_back(std::move(replacement));
    }
    return expanded;
}

std::string normalizeIntegerStateTransitions(const std::string& source) {
    if (source.find("~++") == std::string::npos && source.find("~--") == std::string::npos) {
        return source;
    }
    const std::string codeOnlySource = stripLineComments(source);
    const auto declaredMax = parseDeclaredMaxIntegerStates(codeOnlySource);
    const int fallbackMaximumState = maximumIntegerState(codeOnlySource);
    std::vector<std::string> output;
    const bool hadTrailingNewline = !source.empty() && source.back() == '\n';

    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLength = lineEnd == std::string::npos
                                     ? source.size() - lineStart
                                     : lineEnd - lineStart;
        const auto line = source.substr(lineStart, lineLength);
        const auto expanded = expandIntegerStateTransition(
            line, fallbackMaximumState, declaredMax);
        output.insert(output.end(), expanded.begin(), expanded.end());
        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }

    return joinLines(output, hadTrailingNewline);
}

std::string quoteSyntheticOption(std::string_view key, std::string_view value) {
    const auto quote = [](std::string_view text) {
        std::string result;
        result.reserve(text.size() + 2);
        result.push_back('"');
        for (const char character : text) {
            if (character == '\\' || character == '"') result.push_back('\\');
            result.push_back(character);
        }
        result.push_back('"');
        return result;
    };
    return "setOption(" + quote(key) + "," + quote(value) + ")";
}

bool removeTrailingUnitAnnotation(std::string& line, std::string& unit) {
    const auto comment = line.find('#');
    const auto codeEnd = comment == std::string::npos ? line.size() : comment;
    const auto code = line.substr(0, codeEnd);
    const auto close = code.find_last_not_of(" \t\r");
    if (close == std::string::npos || code[close] != ']') return false;
    const auto open = code.rfind('[', close);
    if (open == std::string::npos) return false;
    unit = trimCopy(code.substr(open + 1, close - open - 1));
    if (unit.empty()) throw std::runtime_error("empty physical-unit annotation");
    line = line.substr(0, open) + line.substr(close + 1);
    return true;
}

std::string declarationName(const std::string& line, bool stripAssignment) {
    const auto codeEnd = line.find('#');
    const auto code = trimCopy(line.substr(0, codeEnd == std::string::npos ? line.size() : codeEnd));
    std::istringstream words(code);
    std::vector<std::string> tokens;
    std::string token;
    while (words >> token) tokens.push_back(token);
    if (tokens.empty()) return {};
    std::size_t index = 0;
    if (!tokens[index].empty() &&
        std::all_of(tokens[index].begin(), tokens[index].end(), [](unsigned char value) {
            return std::isdigit(value) != 0;
        })) {
        ++index;
    }
    if (index < tokens.size() && !tokens[index].empty() && tokens[index].back() == ':') ++index;
    if (index >= tokens.size()) return {};
    std::string name = tokens[index];
    if (stripAssignment) {
        const auto eq = name.find('=');
        if (eq != std::string::npos) name = name.substr(0, eq);
        const auto colon = name.find(':');
        if (colon != std::string::npos) name = name.substr(colon + 1);
        name = unmangleKeywordIdent(std::move(name));
    }
    return name;
}

std::string normalizeUnitSyntax(const std::string& source) {
    const bool sourceHasBrackets = source.find('[') != std::string::npos;
    if (!sourceHasBrackets && !containsAsciiInsensitive(source, "units")) {
        return source;
    }
    std::vector<std::string> definitions;
    std::vector<std::string> defaults;
    std::vector<std::string> annotations;
    std::vector<std::string> output;
    bool insideUnits = false;
    bool insideParameters = false;
    bool insideCompartments = false;
    bool insideSeeds = false;
    std::size_t seedIndex = 0;

    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLength = lineEnd == std::string::npos
                                    ? source.size() - lineStart
                                    : lineEnd - lineStart;
        std::string line = source.substr(lineStart, lineLength);
        const auto commentPos = findUnquotedComment(line);
        const std::string codeOnly = trimCopy(
            commentPos == std::string_view::npos ? line : line.substr(0, commentPos));
        const std::string header = toLower(codeOnly);

        if (header == "begin units") {
            insideUnits = true;
            output.push_back("# BNG3: unit declarations normalized before ANTLR");
        } else if (header == "end units") {
            insideUnits = false;
            output.push_back("# BNG3: end normalized unit declarations");
        } else if (insideUnits) {
            if (codeOnly.empty()) {
                output.push_back(line);
            } else if (codeOnly.compare(0, 4, "unit") == 0 &&
                       (codeOnly.size() == 4 || std::isspace(static_cast<unsigned char>(codeOnly[4])))) {
                const auto equals = codeOnly.find('=');
                if (equals == std::string::npos) {
                    throw std::runtime_error("unit definitions require 'unit name = expression'");
                }
                const auto left = trimCopy(codeOnly.substr(4, equals - 4));
                const auto expression = trimCopy(codeOnly.substr(equals + 1));
                if (left.empty() || expression.empty()) {
                    throw std::runtime_error("unit definitions require a name and expression");
                }
                definitions.push_back(quoteSyntheticOption("__bng3_unit_define:" + left, expression));
                output.push_back("# BNG3: unit definition normalized");
            } else {
                std::istringstream words(codeOnly);
                std::string role;
                words >> role;
                std::string unit;
                std::getline(words, unit);
                unit = trimCopy(unit);
                if (!unit.empty() && unit.front() == '=') unit = trimCopy(unit.substr(1));
                const auto normalizedRole = toLower(role);
                static const std::map<std::string, std::string> canonicalRoles = {
                    {"timeunits", "timeUnits"},
                    {"substanceunits", "substanceUnits"},
                    {"volumeunits", "volumeUnits"},
                    {"areaunits", "areaUnits"},
                    {"lengthunits", "lengthUnits"},
                    {"extentunits", "extentUnits"},
                };
                const auto canonicalRole = canonicalRoles.find(normalizedRole);
                if (canonicalRole == canonicalRoles.end() || unit.empty()) {
                    throw std::runtime_error("unknown or incomplete unit declaration '" + codeOnly + "'");
                }
                defaults.push_back(quoteSyntheticOption(
                    "__bng3_unit_default:" + canonicalRole->second, unit));
                output.push_back("# BNG3: unit default normalized");
            }
        } else {
            bool isBlockDelimiter = false;
            if (header == "begin parameters") {
                insideParameters = true;
                isBlockDelimiter = true;
            } else if (header == "end parameters") {
                insideParameters = false;
                isBlockDelimiter = true;
            } else if (header == "begin compartments") {
                insideCompartments = true;
                isBlockDelimiter = true;
            } else if (header == "end compartments") {
                insideCompartments = false;
                isBlockDelimiter = true;
            } else if (header == "begin seed species" || header == "begin species") {
                insideSeeds = true;
                isBlockDelimiter = true;
            } else if (header == "end seed species" || header == "end species") {
                insideSeeds = false;
                isBlockDelimiter = true;
            }

            if (!isBlockDelimiter && !codeOnly.empty()) {
                if (insideParameters || insideCompartments) {
                    std::string unit;
                    if (removeTrailingUnitAnnotation(line, unit)) {
                        const auto name = declarationName(line, true);
                        if (name.empty()) throw std::runtime_error("unit annotation has no declaration name");
                        if (insideParameters) {
                            annotations.push_back(quoteSyntheticOption(
                                "__bng3_unit_parameter:" + name, unit));
                        } else {
                            annotations.push_back(quoteSyntheticOption(
                                "__bng3_unit_compartment:" + name, unit));
                        }
                    }
                } else if (insideSeeds && sourceHasBrackets) {
                    const std::string codePart =
                        commentPos == std::string_view::npos ? line : line.substr(0, commentPos);
                    std::string strippedCode = codePart;
                    std::vector<std::pair<std::size_t, std::string>> lineUnits;
                    std::size_t scan = 0;
                    while (scan < codePart.size()) {
                        const auto open = codePart.find('[', scan);
                        if (open == std::string::npos) break;
                        const auto close = codePart.find(']', open + 1);
                        if (close == std::string::npos) break;
                        const std::string unit = trimCopy(codePart.substr(open + 1, close - open - 1));
                        if (unit.empty()) {
                            throw std::runtime_error("empty physical-unit annotation");
                        }
                        lineUnits.emplace_back(open, unit);
                        for (std::size_t idx = open; idx <= close; ++idx) {
                            strippedCode[idx] = ' ';
                        }
                        scan = close + 1;
                    }

                    // Parse the stripped seed line with the real grammar so multiple
                    // seed species definitions on a single line advance seedIndex
                    // accurately and attach each [unit] to its preceding seed.
                    static constexpr std::string_view kSeedProbePrefix = "begin seed species\n";
                    const std::string probeSource =
                        std::string(kSeedProbePrefix) + strippedCode + "\nend seed species\n";
                    antlr4::ANTLRInputStream probeInput(probeSource);
                    BNGLexer probeLexer(&probeInput);
                    LexerErrorFlag probeLexerErrors;
                    probeLexer.removeErrorListeners();
                    probeLexer.addErrorListener(&probeLexerErrors);
                    antlr4::CommonTokenStream probeTokens(&probeLexer);
                    BNGParser probeParser(&probeTokens);
                    probeParser.removeErrorListeners();
                    auto* blockCtx = probeParser.seed_species_block();
                    if (!probeLexerErrors.hadError() &&
                        probeParser.getNumberOfSyntaxErrors() == 0 &&
                        blockCtx != nullptr && !blockCtx->seed_species_def().empty()) {
                        const auto defs = blockCtx->seed_species_def();
                        for (const auto& [openPos, unitText] : lineUnits) {
                            std::optional<std::size_t> matchedDef;
                            for (std::size_t k = 0; k < defs.size(); ++k) {
                                const auto* stopTok = defs[k]->getStop();
                                if (stopTok != nullptr &&
                                    stopTok->getStopIndex() >= kSeedProbePrefix.size() &&
                                    (stopTok->getStopIndex() - kSeedProbePrefix.size()) < openPos) {
                                    matchedDef = k;
                                }
                            }
                            if (!matchedDef.has_value()) {
                                throw std::runtime_error("unit annotation has no declaration name");
                            }
                            annotations.push_back(quoteSyntheticOption(
                                "__bng3_unit_seed:" + std::to_string(seedIndex + *matchedDef),
                                unitText));
                        }
                        seedIndex += defs.size();
                        if (!lineUnits.empty()) {
                            line = strippedCode +
                                   (commentPos == std::string_view::npos
                                        ? std::string()
                                        : line.substr(commentPos));
                        }
                    } else {
                        if (!lineUnits.empty()) {
                            const auto name = declarationName(strippedCode, false);
                            if (name.empty()) {
                                throw std::runtime_error("unit annotation has no declaration name");
                            }
                            annotations.push_back(quoteSyntheticOption(
                                "__bng3_unit_seed:" + std::to_string(seedIndex),
                                lineUnits.back().second));
                            line = strippedCode +
                                   (commentPos == std::string_view::npos
                                        ? std::string()
                                        : line.substr(commentPos));
                        }
                        ++seedIndex;
                    }
                }
            }
            output.push_back(std::move(line));
        }

        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }

    std::string normalized;
    normalized.reserve(source.size() + (definitions.size() + defaults.size() + annotations.size()) * 48);
    for (const auto& metadata : definitions) { normalized.append(metadata); normalized.push_back('\n'); }
    for (const auto& metadata : defaults) { normalized.append(metadata); normalized.push_back('\n'); }
    for (const auto& metadata : annotations) { normalized.append(metadata); normalized.push_back('\n'); }
    const bool hadTrailingNewline = !source.empty() && source.back() == '\n';
    for (std::size_t index = 0; index < output.size(); ++index) {
        normalized.append(output[index]);
        if (index + 1 < output.size() || hadTrailingNewline) normalized.push_back('\n');
    }
    return normalized;
}

std::string spaceModuloInExpressionText(std::string_view text) {
    if (text.find('%') == std::string_view::npos) {
        return std::string(text);
    }
    std::string out;
    out.reserve(text.size() + 8);
    char quote = '\0';
    bool escaped = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (quote != '\0') {
            out.push_back(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            continue;
        }
        if (ch == '#') {
            out.append(text.substr(i));
            break;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            out.push_back(ch);
            continue;
        }
        out.push_back(ch);
        if (ch == '%' && i + 1 < text.size() &&
            std::isalnum(static_cast<unsigned char>(text[i + 1]))) {
            // Insert a space so BNGLexer emits MOD rather than MOLECULE_TAG_TOKEN.
            out.push_back(' ');
        }
    }
    return out;
}

std::string normalizeModuloInExpressionBlocks(const std::string& source) {
    if (source.find('%') == std::string::npos) {
        return source;
    }
    enum class ModuloBlockKind { None, FullExpr, PatternExprTail, ReactionRules };
    auto normalizeTailLine = [](std::string_view rawLine, std::size_t commentPos) -> std::string {
        const std::string_view code =
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos);
        const std::string_view comment =
            commentPos == std::string_view::npos ? std::string_view{} : rawLine.substr(commentPos);
        if (code.find('%') == std::string_view::npos) return std::string(rawLine);

        std::size_t pos = 0;
        auto skipWs = [&]() {
            while (pos < code.size() && (code[pos] == ' ' || code[pos] == '\t')) ++pos;
        };
        skipWs();
        // Skip optional leading integer index (e.g. "1 A() 7%3")
        if (pos < code.size() && std::isdigit(static_cast<unsigned char>(code[pos]))) {
            std::size_t d = pos;
            while (d < code.size() && std::isdigit(static_cast<unsigned char>(code[d]))) ++d;
            if (d < code.size() && (code[d] == ' ' || code[d] == '\t')) {
                pos = d;
                skipWs();
            }
        }
        // Skip optional "label:" (not @comp: or %tag:)
        if (pos < code.size() && isIdentStart(code[pos])) {
            std::size_t probe = pos + 1;
            while (probe < code.size() && isIdentChar(code[probe])) ++probe;
            if (probe < code.size() && code[probe] == ':') {
                pos = probe + 1;
                skipWs();
            }
        }
        // Skip optional '$' and '@COMP:' prefix attached with spaces
        if (pos < code.size() && code[pos] == '$') {
            ++pos;
            skipWs();
        }
        // Advance past the species pattern token (respecting parentheses)
        int parenDepth = 0;
        while (pos < code.size()) {
            const char ch = code[pos];
            if (ch == '(') {
                ++parenDepth;
            } else if (ch == ')') {
                if (parenDepth > 0) --parenDepth;
            } else if ((ch == ' ' || ch == '\t') && parenDepth == 0) {
                break;
            }
            ++pos;
        }
        if (pos >= code.size()) return std::string(rawLine);
        std::string out;
        out.reserve(rawLine.size() + 8);
        out.append(code.substr(0, pos));
        out.append(spaceModuloInExpressionText(code.substr(pos)));
        out.append(comment);
        return out;
    };

    auto normalizeRuleRateModulo = [](std::string_view rawLine, std::size_t commentPos) -> std::string {
        const std::string_view code =
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos);
        const std::string_view comment =
            commentPos == std::string_view::npos ? std::string_view{} : rawLine.substr(commentPos);
        if (code.find('%') == std::string_view::npos) return std::string(rawLine);

        // Locate reaction arrow '->' (covers both '->' and '<->') outside quotes
        std::size_t arrowEnd = std::string_view::npos;
        char quote = '\0';
        bool escaped = false;
        for (std::size_t i = 0; i + 1 < code.size(); ++i) {
            const char ch = code[i];
            if (quote != '\0') {
                if (escaped) escaped = false;
                else if (ch == '\\') escaped = true;
                else if (ch == quote) quote = '\0';
                continue;
            }
            if (ch == '\'' || ch == '"') {
                quote = ch;
                continue;
            }
            if (ch == '-' && code[i + 1] == '>') {
                arrowEnd = i + 2;
                break;
            }
        }
        if (arrowEnd == std::string_view::npos) return std::string(rawLine);

        // Advance past product patterns separated by '+'
        std::size_t pos = arrowEnd;
        auto skipWs = [&]() {
            while (pos < code.size() && (code[pos] == ' ' || code[pos] == '\t')) ++pos;
        };
        skipWs();
        while (pos < code.size()) {
            int parenDepth = 0;
            int braceDepth = 0;
            while (pos < code.size()) {
                const char ch = code[pos];
                if (ch == '(') ++parenDepth;
                else if (ch == ')' && parenDepth > 0) --parenDepth;
                else if (ch == '{') ++braceDepth;
                else if (ch == '}' && braceDepth > 0) --braceDepth;
                else if (parenDepth == 0 && braceDepth == 0 &&
                         (ch == ' ' || ch == '\t' || ch == '+')) {
                    break;
                }
                ++pos;
            }
            skipWs();
            if (pos < code.size() && code[pos] == '+') {
                ++pos;
                skipWs();
                continue;
            }
            break;
        }
        if (pos >= code.size()) return std::string(rawLine);

        // Stop before include_*/exclude_* modifiers so pattern tags inside filters stay intact
        std::size_t rateEnd = code.size();
        static constexpr std::array<std::string_view, 4> filterMods = {
            "include_reactants", "exclude_reactants", "include_products", "exclude_products"};
        for (const auto mod : filterMods) {
            const auto found = code.find(mod, pos);
            if (found != std::string_view::npos && found < rateEnd) {
                rateEnd = found;
            }
        }
        if (code.substr(pos, rateEnd - pos).find('%') == std::string_view::npos) {
            return std::string(rawLine);
        }
        std::string out;
        out.reserve(rawLine.size() + 8);
        out.append(code.substr(0, pos));
        out.append(spaceModuloInExpressionText(code.substr(pos, rateEnd - pos)));
        out.append(code.substr(rateEnd));
        out.append(comment);
        return out;
    };

    std::string result;
    result.reserve(source.size() + 16);
    ModuloBlockKind blockKind = ModuloBlockKind::None;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string header = toLower(trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos))));
        if (header == "begin parameters" || header == "begin functions" ||
            header == "begin compartments" ||
            header.rfind("begin bng3_events", 0) == 0) {
            blockKind = ModuloBlockKind::FullExpr;
            result.append(rawLine);
        } else if (header == "begin seed species" || header == "begin species" ||
                   header == "begin energy patterns" || header == "begin barrier patterns") {
            blockKind = ModuloBlockKind::PatternExprTail;
            result.append(rawLine);
        } else if (header == "begin reaction rules" || header == "begin reaction_rules" ||
                   header == "begin reactions") {
            blockKind = ModuloBlockKind::ReactionRules;
            result.append(rawLine);
        } else if (header == "end parameters" || header == "end functions" ||
                   header == "end compartments" || header == "end bng3_events" ||
                   header == "end seed species" || header == "end species" ||
                   header == "end energy patterns" || header == "end barrier patterns" ||
                   header == "end reaction rules" || header == "end reaction_rules" ||
                   header == "end reactions") {
            blockKind = ModuloBlockKind::None;
            result.append(rawLine);
        } else if (blockKind == ModuloBlockKind::FullExpr) {
            result.append(spaceModuloInExpressionText(rawLine));
        } else if (blockKind == ModuloBlockKind::PatternExprTail) {
            result.append(normalizeTailLine(rawLine, commentPos));
        } else if (blockKind == ModuloBlockKind::ReactionRules) {
            result.append(normalizeRuleRateModulo(rawLine, commentPos));
        } else {
            result.append(rawLine);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

std::string normalizeExplicitUnboundBonds(const std::string& source) {
    if (source.find("!-") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size());
    bool inPatternBlock = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string header = toLower(trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos))));
        const bool isBeginPattern =
            header == "begin seed species" || header == "begin species" ||
            header == "begin observables" || header == "begin reaction rules" ||
            header == "begin reaction_rules" || header == "begin reactions" ||
            header == "begin energy patterns" || header == "begin barrier patterns" ||
            header == "begin population maps";
        const bool isEndPattern =
            header == "end seed species" || header == "end species" ||
            header == "end observables" || header == "end reaction rules" ||
            header == "end reaction_rules" || header == "end reactions" ||
            header == "end energy patterns" || header == "end barrier patterns" ||
            header == "end population maps";

        if (isBeginPattern) {
            inPatternBlock = true;
            result.append(rawLine);
        } else if (isEndPattern) {
            inPatternBlock = false;
            result.append(rawLine);
        } else if (inPatternBlock && rawLine.find("!-") != std::string_view::npos) {
            const std::size_t codeEnd =
                commentPos == std::string_view::npos ? rawLine.size() : commentPos;
            char quote = '\0';
            bool escaped = false;
            int parenDepth = 0;
            for (std::size_t i = 0; i < codeEnd; ++i) {
                const char ch = rawLine[i];
                if (quote != '\0') {
                    result.push_back(ch);
                    if (escaped) escaped = false;
                    else if (ch == '\\') escaped = true;
                    else if (ch == quote) quote = '\0';
                    continue;
                }
                if (ch == '\'' || ch == '"') {
                    quote = ch;
                    result.push_back(ch);
                    continue;
                }
                if (ch == '(') {
                    ++parenDepth;
                    result.push_back(ch);
                    continue;
                }
                if (ch == ')') {
                    if (parenDepth > 0) --parenDepth;
                    result.push_back(ch);
                    continue;
                }
                if (parenDepth > 0 && ch == '!' && i + 1 < codeEnd && rawLine[i + 1] == '-') {
                    const bool validPrev =
                        i > 0 &&
                        (std::isalnum(static_cast<unsigned char>(rawLine[i - 1])) ||
                         rawLine[i - 1] == '_' || rawLine[i - 1] == '?');
                    const bool validNext =
                        (i + 2 >= codeEnd) ||
                        rawLine[i + 2] == ',' || rawLine[i + 2] == ')' ||
                        rawLine[i + 2] == '~' || rawLine[i + 2] == '%' ||
                        rawLine[i + 2] == '!' ||
                        std::isspace(static_cast<unsigned char>(rawLine[i + 2]));
                    if (validPrev && validNext) {
                        // In BNGL component patterns, `!-` denotes an explicitly
                        // unbound site, which is equivalent to omitting the bond spec.
                        ++i; // Skip both '!' and '-'
                        continue;
                    }
                }
                result.push_back(ch);
            }
            if (codeEnd < rawLine.size()) {
                result.append(rawLine.substr(codeEnd));
            }
        } else {
            result.append(rawLine);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

bool isIdentifierStart(char value) {
    return std::isalpha(static_cast<unsigned char>(value)) || value == '_';
}

bool isIdentifierPart(char value) {
    return std::isalnum(static_cast<unsigned char>(value)) || value == '_';
}

std::string encodeHex(const std::string& value) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(value.size() * 2);
    for (const unsigned char byte : value) {
        encoded.push_back(digits[byte >> 4]);
        encoded.push_back(digits[byte & 0x0f]);
    }
    return encoded;
}

std::string decodeHex(const std::string& value) {
    if (value.size() % 2 != 0) throw std::runtime_error("TFUN file marker has odd-length hex");
    std::string decoded;
    decoded.reserve(value.size() / 2);
    for (std::size_t index = 0; index < value.size(); index += 2) {
        const auto high = value[index];
        const auto low = value[index + 1];
        const auto digit = [](char value) -> int {
            if (value >= '0' && value <= '9') return value - '0';
            if (value >= 'a' && value <= 'f') return value - 'a' + 10;
            if (value >= 'A' && value <= 'F') return value - 'A' + 10;
            return -1;
        };
        const int highValue = digit(high);
        const int lowValue = digit(low);
        if (highValue < 0 || lowValue < 0) {
            throw std::runtime_error("TFUN file marker contains invalid hex");
        }
        decoded.push_back(static_cast<char>((highValue << 4) | lowValue));
    }
    return decoded;
}

std::size_t findMatchingParen(const std::string& text, std::size_t open) {
    int depth = 0;
    char quote = '\0';
    bool escaped = false;
    for (std::size_t index = open; index < text.size(); ++index) {
        const char current = text[index];
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (current == '\\') {
                escaped = true;
            } else if (current == quote) {
                quote = '\0';
            }
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
        } else if (current == '(') {
            ++depth;
        } else if (current == ')' && --depth == 0) {
            return index;
        }
    }
    return std::string::npos;
}

std::vector<std::string> splitTopLevel(const std::string& text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    int parenDepth = 0;
    int bracketDepth = 0;
    int braceDepth = 0;
    char quote = '\0';
    bool escaped = false;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char current = text[index];
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (current == '\\') {
                escaped = true;
            } else if (current == quote) {
                quote = '\0';
            }
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
        } else if (current == '(') {
            ++parenDepth;
        } else if (current == ')') {
            --parenDepth;
        } else if (current == '[') {
            ++bracketDepth;
        } else if (current == ']') {
            --bracketDepth;
        } else if (current == '{') {
            ++braceDepth;
        } else if (current == '}') {
            --braceDepth;
        } else if (current == ',' && parenDepth == 0 && bracketDepth == 0 && braceDepth == 0) {
            parts.push_back(trimCopy(text.substr(start, index - start)));
            start = index + 1;
        }
    }
    parts.push_back(trimCopy(text.substr(start)));
    return parts;
}

bool isWholeArray(const std::string& value) {
    const auto trimmed = trimCopy(value);
    if (trimmed.size() < 2 || trimmed.front() != '[' || trimmed.back() != ']') return false;
    int depth = 0;
    char quote = '\0';
    bool escaped = false;
    for (std::size_t index = 0; index < trimmed.size(); ++index) {
        const char current = trimmed[index];
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (current == '\\') {
                escaped = true;
            } else if (current == quote) {
                quote = '\0';
            }
            continue;
        }
        if (current == '\'' || current == '"') quote = current;
        else if (current == '[') ++depth;
        else if (current == ']' && --depth == 0) return index == trimmed.size() - 1;
    }
    return false;
}

constexpr std::size_t kMaxTfunNormalizeDepth = 256;

std::string normalizeTfunSyntaxImpl(const std::string& source, std::size_t depth, bool allowTfunMolecule = false);

std::string normalizeFunctionProductCall(const std::string& body, std::size_t depth) {
    if (depth > kMaxTfunNormalizeDepth) {
        throw std::runtime_error(
            "Maximum expression nesting depth (" +
            std::to_string(kMaxTfunNormalizeDepth) + ") exceeded");
    }
    const auto parts = splitTopLevel(body);
    if (parts.size() != 2) {
        throw std::runtime_error("FunctionProduct requires exactly two operands");
    }

    std::ostringstream result;
    result << "FunctionProduct(";
    for (std::size_t index = 0; index < parts.size(); ++index) {
        const auto operand = trimCopy(parts[index]);
        if (operand.empty()) {
            throw std::runtime_error("FunctionProduct contains an empty operand");
        }
        if (index != 0) result << ",";

        const bool quoted = operand.size() >= 2 &&
                            ((operand.front() == '\'' && operand.back() == '\'') ||
                             (operand.front() == '"' && operand.back() == '"'));
        result << normalizeTfunSyntaxImpl(quoted ? stripQuotes(operand) : operand, depth + 1);
    }
    result << ")";
    return result.str();
}

std::string normalizeTfunArray(const std::string& source, int marker, std::size_t depth) {
    const auto trimmed = trimCopy(source);
    if (!isWholeArray(trimmed)) return {};
    const auto body = trimmed.substr(1, trimmed.size() - 2);
    const auto values = splitTopLevel(body);
    std::ostringstream result;
    result << "FunctionProduct(" << marker;
    if (!(values.size() == 1 && values.front().empty())) {
        for (const auto& value : values) {
            if (value.empty()) throw std::runtime_error("TFUN array contains an empty value");
            result << "," << normalizeTfunSyntaxImpl(value, depth + 1);
        }
    }
    result << ")";
    return result.str();
}

bool isMethodOption(const std::string& source, std::string& method) {
    const auto trimmed = trimCopy(source);
    const auto arrow = trimmed.find("=>");
    if (arrow == std::string::npos) return false;
    std::string name = trimmed.substr(0, arrow);
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (trimCopy(name) != "method") return false;
    method = stripQuotes(trimCopy(trimmed.substr(arrow + 2)));
    std::transform(method.begin(), method.end(), method.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (method != "linear" && method != "step") {
        throw std::runtime_error("TFUN method must be linear or step");
    }
    return true;
}

std::string normalizeTfunCall(const std::string& body, std::size_t depth) {
    if (depth > kMaxTfunNormalizeDepth) {
        throw std::runtime_error(
            "Maximum expression nesting depth (" +
            std::to_string(kMaxTfunNormalizeDepth) + ") exceeded");
    }
    const auto rawParts = splitTopLevel(body);
    std::vector<std::string> parts;
    std::string method = "linear";
    for (const auto& rawPart : rawParts) {
        if (rawPart.empty()) throw std::runtime_error("TFUN contains an empty argument");
        std::string optionMethod;
        if (isMethodOption(rawPart, optionMethod)) {
            method = optionMethod;
        } else {
            parts.push_back(rawPart);
        }
    }
    if (parts.empty()) throw std::runtime_error("TFUN requires a table and counter");

    const auto isQuoted = [](const std::string& value) {
        const auto trimmed = trimCopy(value);
        return trimmed.size() >= 2 &&
               ((trimmed.front() == '\'' && trimmed.back() == '\'') ||
                (trimmed.front() == '"' && trimmed.back() == '"'));
    };
    const auto fileMarker = [&](const std::string& value) {
        const auto trimmed = trimCopy(value);
        return "__bng_tfun_file_hex_" + encodeHex(stripQuotes(trimmed)) + "__";
    };

    std::ostringstream result;
    if (isWholeArray(parts.front())) {
        if (parts.size() != 3) {
            throw std::runtime_error("inline TFUN requires x data, y data, and a counter");
        }
        result << "TFUN(" << normalizeTfunArray(parts[0], 0, depth + 1) << ","
               << normalizeTfunArray(parts[1], 1, depth + 1) << ","
               << normalizeTfunSyntaxImpl(parts[2], depth + 1);
    } else {
        std::string file;
        std::string counter;
        if (isQuoted(parts.front())) {
            file = parts.front();
            counter = parts.size() >= 2 ? parts[1] : "time";
        } else if (parts.size() >= 2 && isQuoted(parts[1])) {
            // Legacy uppercase spelling: TFUN(counter,file).
            counter = parts.front();
            file = parts[1];
        } else {
            throw std::runtime_error(
                "TFUN requires a quoted file, inline arrays, and a counter");
        }
        if (parts.size() > (isQuoted(parts.front()) ? 2u : 2u)) {
            throw std::runtime_error("TFUN has too many non-option arguments");
        }
        result << "TFUN(" << fileMarker(file) << "," << normalizeTfunSyntaxImpl(counter, depth + 1);
    }
    if (method != "linear") result << ",__bng_tfun_method_" << method << "__";
    result << ")";
    return result.str();
}

bool declaresTfunMoleculeType(const std::string& source) {
    bool inMolTypes = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = (lineEnd == std::string::npos)
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string code = trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos)));
        const std::string lowerCode = toLower(code);
        if (lowerCode == "begin molecule types" || lowerCode == "begin molecule_types" ||
            lowerCode == "begin molecules" || lowerCode == "begin molecular types") {
            inMolTypes = true;
        } else if (lowerCode.rfind("end ", 0) == 0) {
            inMolTypes = false;
        } else if (inMolTypes && !code.empty()) {
            std::size_t p = 0;
            while (p < code.size() && isIdentChar(code[p])) ++p;
            if (p < code.size() && code[p] == ':') {
                ++p;
                while (p < code.size() && (code[p] == ' ' || code[p] == '\t')) ++p;
                std::size_t q = p;
                while (q < code.size() && isIdentChar(code[q])) ++q;
                if (toLower(code.substr(p, q - p)) == "tfun") return true;
            } else if (toLower(code.substr(0, p)) == "tfun") {
                return true;
            }
        }
        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }
    return false;
}

std::string normalizeTfunSyntaxImpl(const std::string& source, std::size_t depth, bool allowTfunMolecule) {
    if (depth > kMaxTfunNormalizeDepth) {
        throw std::runtime_error(
            "Maximum expression nesting depth (" +
            std::to_string(kMaxTfunNormalizeDepth) + ") exceeded");
    }
    std::string result;
    result.reserve(source.size());
    std::size_t index = 0;
    while (index < source.size()) {
        if (source[index] == '#') {
            const auto end = source.find('\n', index);
            result.append(source, index,
                          end == std::string::npos ? source.size() - index : end - index);
            if (end == std::string::npos) break;
            index = end;
            continue;
        }
        if (source[index] == '\'' || source[index] == '"') {
            const char quote = source[index++];
            result.push_back(quote);
            bool escaped = false;
            while (index < source.size()) {
                const char current = source[index++];
                result.push_back(current);
                if (escaped) {
                    escaped = false;
                } else if (current == '\\') {
                    escaped = true;
                } else if (current == quote) {
                    break;
                }
            }
            continue;
        }
        if (!isIdentifierStart(source[index])) {
            result.push_back(source[index++]);
            continue;
        }

        const auto start = index++;
        while (index < source.size() && isIdentifierPart(source[index])) ++index;
        const auto name = source.substr(start, index - start);
        std::string lowerName = name;
        std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        std::size_t open = index;
        while (open < source.size() &&
               std::isspace(static_cast<unsigned char>(source[open]))) ++open;
        if ((lowerName != "tfun" && lowerName != "functionproduct") ||
            open >= source.size() || source[open] != '(') {
            result.append(name);
            continue;
        }
        const auto close = findMatchingParen(source, open);
        if (close == std::string::npos) {
            throw std::runtime_error("unbalanced rate-law function call");
        }
        const std::string body = source.substr(open + 1, close - open - 1);
        if (lowerName == "tfun" && allowTfunMolecule &&
            body.find('[') == std::string::npos &&
            body.find('\'') == std::string::npos &&
            body.find('"') == std::string::npos &&
            body.find("=>") == std::string::npos) {
            result.append(source, start, close + 1 - start);
            index = close + 1;
            continue;
        }
        result += lowerName == "tfun"
                      ? normalizeTfunCall(body, depth + 1)
                      : normalizeFunctionProductCall(body, depth + 1);
        index = close + 1;
    }
    return result;
}

std::string normalizeTfunSyntax(const std::string& source) {
    if (!containsAsciiInsensitive(source, "tfun") &&
        !containsAsciiInsensitive(source, "functionproduct")) {
        return source;
    }
    return normalizeTfunSyntaxImpl(source, 0, declaresTfunMoleculeType(source));
}

// Canonical BNG2 syntax and BnglWriter emit two-argument setVolume("comp", val),
// while the checked-in generated parser places SETVOLUME in other_action_cmd
// (which accepts a single action_args hash). Rewrite two-argument positional
// calls to setVolume({target=>arg1,value=>arg2}) outside comments and quotes.
std::string normalizeSetVolumeActions(const std::string& source) {
    if (source.find("setVolume") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size());
    std::size_t index = 0;
    while (index < source.size()) {
        if (source[index] == '#') {
            const auto end = source.find('\n', index);
            result.append(source, index,
                          end == std::string::npos ? source.size() - index : end - index);
            if (end == std::string::npos) break;
            index = end;
            continue;
        }
        if (source[index] == '\'' || source[index] == '"') {
            const char quote = source[index++];
            result.push_back(quote);
            bool escaped = false;
            while (index < source.size()) {
                const char current = source[index++];
                result.push_back(current);
                if (escaped) {
                    escaped = false;
                } else if (current == '\\') {
                    escaped = true;
                } else if (current == quote) {
                    break;
                }
            }
            continue;
        }
        if (!isIdentifierStart(source[index])) {
            result.push_back(source[index++]);
            continue;
        }

        const auto start = index++;
        while (index < source.size() && isIdentifierPart(source[index])) ++index;
        const auto name = source.substr(start, index - start);
        if (name != "setVolume") {
            result.append(name);
            continue;
        }
        std::size_t open = index;
        while (open < source.size() &&
               (source[open] == ' ' || source[open] == '\t')) {
            ++open;
        }
        if (open >= source.size() || source[open] != '(') {
            result.append(name);
            continue;
        }
        const auto close = findMatchingParen(source, open);
        if (close == std::string::npos) {
            result.append(name);
            continue;
        }
        const auto body = source.substr(open + 1, close - open - 1);
        const auto trimmedBody = trimCopy(body);
        if (!trimmedBody.empty() && trimmedBody.front() != '{') {
            const auto parts = splitTopLevel(body);
            if (parts.size() == 2 && !parts[0].empty() && !parts[1].empty()) {
                result += "setVolume({target=>";
                result += parts[0];
                result += ",value=>";
                result += parts[1];
                result += "})";
                index = close + 1;
                continue;
            }
        }
        result.append(name);
    }
    return result;
}

std::string breakUnanchoredSeparators(std::string_view text) {
    if (text.find("---") == std::string_view::npos &&
        text.find("===") == std::string_view::npos) {
        return std::string(text);
    }
    std::string out;
    out.reserve(text.size() + 8);
    char quote = '\0';
    bool escaped = false;
    std::size_t i = 0;
    while (i < text.size()) {
        const char ch = text[i];
        if (quote != '\0') {
            out.push_back(ch);
            if (escaped) escaped = false;
            else if (ch == '\\') escaped = true;
            else if (ch == quote) quote = '\0';
            ++i;
            continue;
        }
        if (ch == '#') {
            out.append(text.substr(i));
            break;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '-' || ch == '=') {
            std::size_t j = i + 1;
            while (j < text.size() && text[j] == ch) ++j;
            if (j - i >= 3) {
                for (std::size_t k = i; k < j; ++k) {
                    if (k > i) out.push_back(' ');
                    out.push_back(ch);
                }
            } else {
                out.append(text.substr(i, j - i));
            }
            i = j;
            continue;
        }
        out.push_back(ch);
        ++i;
    }
    return out;
}

// BNGLexer's SEPARATOR_LINE ('===' '='*) and MINUS_SEPARATOR_LINE ('---' '-'*)
// skip rules are unanchored, so '---' inside expressions would otherwise be
// silently erased ('---5' -> '+5'). Strip standalone separator lines here and
// break up any inline '---'/'===' runs outside quotes/comments so the parser
// diagnoses them as syntax errors (matching BNG2.pl).
std::string normalizeSeparatorLines(const std::string& source) {
    if (source.find("---") == std::string::npos &&
        source.find("===") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size() + 16);
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string_view code =
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos);
        const std::string_view comment =
            commentPos == std::string_view::npos ? std::string_view{} : rawLine.substr(commentPos);
        const std::string trimmed = trimCopy(std::string(code));
        const bool isStandaloneSep =
            trimmed.size() >= 3 &&
            (std::all_of(trimmed.begin(), trimmed.end(), [](char c) { return c == '-'; }) ||
             std::all_of(trimmed.begin(), trimmed.end(), [](char c) { return c == '='; }));
        if (isStandaloneSep) {
            result.append(comment);
        } else {
            result.append(breakUnanchoredSeparators(code));
            result.append(comment);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

// Normalize standard BNG2 double-colon species compartment prefixes (@COMP::)
// to single-colon (@COMP:) in pattern blocks before the ANTLR grammar sees them.
std::string normalizeDoubleColonCompartmentPrefix(const std::string& source) {
    if (source.find("::") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size());
    bool inPatternBlock = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string header = toLower(trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos))));
        const bool isBeginPattern =
            header == "begin seed species" || header == "begin species" ||
            header == "begin observables" || header == "begin reaction rules" ||
            header == "begin reaction_rules" || header == "begin reactions" ||
            header == "begin energy patterns" || header == "begin barrier patterns" ||
            header == "begin population maps";
        const bool isEndPattern =
            header == "end seed species" || header == "end species" ||
            header == "end observables" || header == "end reaction rules" ||
            header == "end reaction_rules" || header == "end reactions" ||
            header == "end energy patterns" || header == "end barrier patterns" ||
            header == "end population maps";

        if (isBeginPattern) {
            inPatternBlock = true;
            result.append(rawLine);
        } else if (isEndPattern) {
            inPatternBlock = false;
            result.append(rawLine);
        } else if (inPatternBlock && rawLine.find("::") != std::string_view::npos) {
            const std::size_t codeEnd =
                commentPos == std::string_view::npos ? rawLine.size() : commentPos;
            char quote = '\0';
            bool escaped = false;
            std::size_t i = 0;
            while (i < codeEnd) {
                const char ch = rawLine[i];
                if (quote != '\0') {
                    result.push_back(ch);
                    if (escaped) escaped = false;
                    else if (ch == '\\') escaped = true;
                    else if (ch == quote) quote = '\0';
                    ++i;
                    continue;
                }
                if (ch == '\'' || ch == '"') {
                    quote = ch;
                    result.push_back(ch);
                    ++i;
                    continue;
                }
                if (ch == '@' && i + 1 < codeEnd && isIdentStart(rawLine[i + 1])) {
                    std::size_t j = i + 2;
                    while (j < codeEnd && isIdentChar(rawLine[j])) ++j;
                    if (j + 1 < codeEnd && rawLine[j] == ':' && rawLine[j + 1] == ':') {
                        result.append(rawLine.substr(i, j - i + 1));
                        i = j + 2;
                        continue;
                    }
                }
                result.push_back(ch);
                ++i;
            }
            if (codeEnd < rawLine.size()) {
                result.append(rawLine.substr(codeEnd));
            }
        } else {
            result.append(rawLine);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

// Allow setOption, setModelName, and substanceUnits in action positions
// (begin actions, begin protocol, after end model, and console commands) by
// mangling their call names to plain STRING tokens accepted by other_action_cmd
// and unmangling them in visitOther_action_cmd.
std::string normalizeHeaderActionsInActionPositions(const std::string& source) {
    if (source.find("setOption") == std::string::npos &&
        source.find("setModelName") == std::string::npos &&
        source.find("substanceUnits") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size() + 32);
    bool inActionsBlock = false;
    bool afterEndModel = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string header = toLower(trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos))));

        if (header == "begin actions" || header == "begin protocol") {
            inActionsBlock = true;
            result.append(rawLine);
        } else if (header == "end actions" || header == "end protocol") {
            inActionsBlock = false;
            result.append(rawLine);
        } else if (header == "begin model") {
            afterEndModel = false;
            result.append(rawLine);
        } else if (header == "end model") {
            afterEndModel = true;
            result.append(rawLine);
        } else if (inActionsBlock || afterEndModel) {
            const std::string codeStr(
                commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos));
            const std::string_view comment =
                commentPos == std::string_view::npos ? std::string_view{} : rawLine.substr(commentPos);
            std::string rewritten;
            rewritten.reserve(codeStr.size() + 16);
            std::size_t idx = 0;
            while (idx < codeStr.size()) {
                if (codeStr[idx] == '\'' || codeStr[idx] == '"') {
                    const char q = codeStr[idx++];
                    rewritten.push_back(q);
                    bool escaped = false;
                    while (idx < codeStr.size()) {
                        const char c = codeStr[idx++];
                        rewritten.push_back(c);
                        if (escaped) escaped = false;
                        else if (c == '\\') escaped = true;
                        else if (c == q) break;
                    }
                    continue;
                }
                if (!isIdentStart(codeStr[idx])) {
                    rewritten.push_back(codeStr[idx++]);
                    continue;
                }
                const std::size_t start = idx++;
                while (idx < codeStr.size() && isIdentChar(codeStr[idx])) ++idx;
                const std::string name = codeStr.substr(start, idx - start);
                if (name != "setOption" && name != "setModelName" && name != "substanceUnits") {
                    rewritten.append(name);
                    continue;
                }
                std::size_t open = idx;
                while (open < codeStr.size() &&
                       (codeStr[open] == ' ' || codeStr[open] == '\t')) {
                    ++open;
                }
                if (open >= codeStr.size() || codeStr[open] != '(') {
                    rewritten.append(name);
                    continue;
                }
                const std::size_t close = findMatchingParen(codeStr, open);
                if (close == std::string::npos) {
                    rewritten.append(name);
                    continue;
                }
                const std::string body = codeStr.substr(open + 1, close - open - 1);
                const std::string trimmedBody = trimCopy(body);
                if (name == "setOption") {
                    if (!trimmedBody.empty() && trimmedBody.front() == '{') {
                        rewritten.append(kKeywordIdentPrefix);
                        rewritten.append(name);
                        rewritten.push_back('(');
                        rewritten.append(body);
                        rewritten.push_back(')');
                        idx = close + 1;
                        continue;
                    }
                    const auto parts = splitTopLevel(body);
                    if (parts.size() >= 2 && (parts.size() % 2 == 0)) {
                        for (std::size_t p = 0; p < parts.size(); p += 2) {
                            if (p > 0) rewritten.push_back('\n');
                            rewritten.append(kKeywordIdentPrefix);
                            rewritten.append("setOption({target=>");
                            rewritten.append(parts[p]);
                            rewritten.append(",value=>");
                            rewritten.append(parts[p + 1]);
                            rewritten.append("})");
                        }
                        idx = close + 1;
                        continue;
                    }
                } else {
                    rewritten.append(kKeywordIdentPrefix);
                    rewritten.append(name);
                    rewritten.push_back('(');
                    rewritten.append(body);
                    rewritten.push_back(')');
                    idx = close + 1;
                    continue;
                }
                rewritten.append(name);
            }
            result.append(rewritten);
            result.append(comment);
        } else {
            result.append(rawLine);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

// Allow reserved lexer keywords such as `version` as action hash option keys
// (e.g. writeSBML({level=>3, version=>2})) by mangling `<kw>` immediately
// before `=>` outside comments and string literals.
std::string normalizeKeywordActionArgNames(const std::string& source) {
    if (source.find("version") == std::string::npos ||
        source.find("=>") == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size() + 16);
    char quote = '\0';
    bool escaped = false;
    bool inComment = false;
    std::size_t i = 0;
    while (i < source.size()) {
        const char ch = source[i];
        if (inComment) {
            result.push_back(ch);
            if (ch == '\n') inComment = false;
            ++i;
            continue;
        }
        if (quote != '\0') {
            result.push_back(ch);
            if (escaped) escaped = false;
            else if (ch == '\\') escaped = true;
            else if (ch == quote) quote = '\0';
            ++i;
            continue;
        }
        if (ch == '#') {
            inComment = true;
            result.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            result.push_back(ch);
            ++i;
            continue;
        }
        if (isIdentStart(ch) && (i == 0 || !isIdentChar(source[i - 1]))) {
            std::size_t j = i + 1;
            while (j < source.size() && isIdentChar(source[j])) ++j;
            const std::string_view ident(source.data() + i, j - i);
            if (ident == "version") {
                std::size_t look = j;
                while (look < source.size() &&
                       (source[look] == ' ' || source[look] == '\t')) {
                    ++look;
                }
                if (look + 1 < source.size() &&
                    source[look] == '=' && source[look + 1] == '>') {
                    result.append(kKeywordIdentPrefix);
                    result.append(ident);
                    i = j;
                    continue;
                }
            }
            result.append(ident);
            i = j;
            continue;
        }
        result.push_back(ch);
        ++i;
    }
    return result;
}

// Allow pure-alphanumeric component state names that collide with BNGLexer's
// FLOAT/EXPONENT_ALL token (e.g. ~1e2, ~1d2, ~1f2, ~1g2) by mangling them with
// kKeywordIdentPrefix inside component lists; PatternGraphBuilder and
// collectStateNames unmangle them cleanly.
std::string normalizeFloatLikeStateNames(const std::string& source) {
    if (source.find('~') == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size() + 16);
    bool inStateBlock = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        const std::string_view rawLine(source.data() + lineStart, lineLen);
        const auto commentPos = findUnquotedComment(rawLine);
        const std::string header = toLower(trimCopy(std::string(
            commentPos == std::string_view::npos ? rawLine : rawLine.substr(0, commentPos))));
        const bool isBegin =
            header == "begin molecule types" || header == "begin molecule_types" ||
            header == "begin seed species" || header == "begin species" ||
            header == "begin observables" || header == "begin reaction rules" ||
            header == "begin reaction_rules" || header == "begin reactions" ||
            header == "begin energy patterns" || header == "begin barrier patterns" ||
            header == "begin population maps";
        const bool isEnd =
            header == "end molecule types" || header == "end molecule_types" ||
            header == "end seed species" || header == "end species" ||
            header == "end observables" || header == "end reaction rules" ||
            header == "end reaction_rules" || header == "end reactions" ||
            header == "end energy patterns" || header == "end barrier patterns" ||
            header == "end population maps";

        if (isBegin) {
            inStateBlock = true;
            result.append(rawLine);
        } else if (isEnd) {
            inStateBlock = false;
            result.append(rawLine);
        } else if (inStateBlock && rawLine.find('~') != std::string_view::npos) {
            const std::size_t codeEnd =
                commentPos == std::string_view::npos ? rawLine.size() : commentPos;
            char quote = '\0';
            bool escaped = false;
            int parenDepth = 0;
            std::size_t i = 0;
            while (i < codeEnd) {
                const char ch = rawLine[i];
                if (quote != '\0') {
                    result.push_back(ch);
                    if (escaped) escaped = false;
                    else if (ch == '\\') escaped = true;
                    else if (ch == quote) quote = '\0';
                    ++i;
                    continue;
                }
                if (ch == '\'' || ch == '"') {
                    quote = ch;
                    result.push_back(ch);
                    ++i;
                    continue;
                }
                if (ch == '(') {
                    ++parenDepth;
                    result.push_back(ch);
                    ++i;
                    continue;
                }
                if (ch == ')') {
                    if (parenDepth > 0) --parenDepth;
                    result.push_back(ch);
                    ++i;
                    continue;
                }
                if (parenDepth > 0 && ch == '~' && i > 0 && isIdentChar(rawLine[i - 1])) {
                    std::size_t p = i + 1;
                    std::size_t d1 = p;
                    while (d1 < codeEnd && std::isdigit(static_cast<unsigned char>(rawLine[d1]))) {
                        ++d1;
                    }
                    if (d1 > p && d1 < codeEnd) {
                        const char expCh = rawLine[d1];
                        if (expCh == 'e' || expCh == 'E' || expCh == 'd' || expCh == 'D' ||
                            expCh == 'f' || expCh == 'F' || expCh == 'g' || expCh == 'G') {
                            std::size_t d2 = d1 + 1;
                            while (d2 < codeEnd &&
                                   std::isdigit(static_cast<unsigned char>(rawLine[d2]))) {
                                ++d2;
                            }
                            const bool validEnd =
                                d2 > d1 + 1 &&
                                (d2 == codeEnd || rawLine[d2] == ',' || rawLine[d2] == ')' ||
                                 rawLine[d2] == '~' || rawLine[d2] == '!' || rawLine[d2] == '%' ||
                                 rawLine[d2] == '.' ||
                                 std::isspace(static_cast<unsigned char>(rawLine[d2])));
                            if (validEnd) {
                                result.push_back('~');
                                result.append(kKeywordIdentPrefix);
                                result.append(rawLine.substr(p, d2 - p));
                                i = d2;
                                continue;
                            }
                        }
                    }
                }
                result.push_back(ch);
                ++i;
            }
            if (codeEnd < rawLine.size()) {
                result.append(rawLine.substr(codeEnd));
            }
        } else {
            result.append(rawLine);
        }
        if (lineEnd == std::string::npos) break;
        result.push_back('\n');
        lineStart = lineEnd + 1;
    }
    return result;
}

constexpr std::string_view kRuleMatchOnceOptionPrefix = "__bng3_matchonce_rule:";
constexpr std::string_view kObservableMatchOnceOptionPrefix = "__bng3_matchonce_obs:";

// Support per-pattern {MatchOnce} on any reactant pattern (1st, 2nd, ...),
// product pattern, and observable pattern without collapsing it into a
// rule-level modifier. Strips {MatchOnce} before ANTLR parsing and passes exact
// pattern indices through synthetic header setOption channels.
std::string normalizePerPatternMatchOnce(const std::string& source) {
    if (source.find('{') == std::string::npos) {
        return source;
    }
    auto lineHasBraceMatchOnce = [](std::string_view text) -> bool {
        if (text.find('{') == std::string_view::npos) return false;
        const std::string lower = toLower(std::string(text));
        return lower.find("matchonce") != std::string::npos;
    };
    auto matchBraceMatchOnceAt = [](std::string_view text, std::size_t pos) -> std::size_t {
        if (pos >= text.size() || text[pos] != '{') return std::string_view::npos;
        std::size_t p = pos + 1;
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
        if (p + 9 > text.size()) return std::string_view::npos;
        std::string word(text.substr(p, 9));
        if (toLower(word) != "matchonce") return std::string_view::npos;
        p += 9;
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
        if (p < text.size() && text[p] == '}') return p + 1;
        return std::string_view::npos;
    };
    auto stripBraceMatchOnce = [&](std::string& text) -> bool {
        bool found = false;
        char quote = '\0';
        bool escaped = false;
        std::size_t i = 0;
        while (i < text.size()) {
            const char ch = text[i];
            if (quote != '\0') {
                if (escaped) escaped = false;
                else if (ch == '\\') escaped = true;
                else if (ch == quote) quote = '\0';
                ++i;
                continue;
            }
            if (ch == '\'' || ch == '"') {
                quote = ch;
                ++i;
                continue;
            }
            if (ch == '{') {
                const std::size_t end = matchBraceMatchOnceAt(text, i);
                if (end != std::string_view::npos) {
                    text.erase(i, end - i);
                    found = true;
                    continue;
                }
            }
            ++i;
        }
        return found;
    };

    std::vector<std::string> metadataOptions;
    std::vector<std::string> outputLines;
    const bool hadTrailingNewline = !source.empty() && source.back() == '\n';
    bool inRules = false;
    bool inBarriers = false;
    bool inObservables = false;
    std::size_t ruleIdx = 0;
    std::size_t obsIdx = 0;

    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos
                                 ? (source.size() - lineStart)
                                 : (lineEnd - lineStart);
        std::string line = source.substr(lineStart, lineLen);
        const auto commentPos = findUnquotedComment(line);
        const std::string code =
            commentPos == std::string_view::npos ? line : line.substr(0, commentPos);
        const std::string comment =
            commentPos == std::string_view::npos ? std::string() : line.substr(commentPos);
        const std::string trimmed = trimCopy(code);
        const std::string header = toLower(trimmed);

        if (header == "begin reaction rules" || header == "begin reaction_rules" ||
            header == "begin reactions") {
            inRules = true;
            outputLines.push_back(std::move(line));
        } else if (header == "end reaction rules" || header == "end reaction_rules" ||
                   header == "end reactions") {
            inRules = false;
            outputLines.push_back(std::move(line));
        } else if (header == "begin barrier patterns") {
            inBarriers = true;
            outputLines.push_back(std::move(line));
        } else if (header == "end barrier patterns") {
            inBarriers = false;
            outputLines.push_back(std::move(line));
        } else if (header == "begin observables") {
            inObservables = true;
            outputLines.push_back(std::move(line));
        } else if (header == "end observables") {
            inObservables = false;
            outputLines.push_back(std::move(line));
        } else if (inBarriers && !trimmed.empty()) {
            // Barrier patterns normalize into reaction rules visited in source
            // order before/after authored rules; count each barrier rule so
            // ruleIdx matches visitReaction_rule_def indices.
            ++ruleIdx;
            outputLines.push_back(std::move(line));
        } else if (inRules && !trimmed.empty()) {
            const std::size_t curRuleIdx = ruleIdx++;
            if (lineHasBraceMatchOnce(code)) {
                // Find reaction arrow (<-> or ->) outside quotes
                std::size_t arrowPos = std::string::npos;
                std::size_t arrowLen = 0;
                char quote = '\0';
                bool escaped = false;
                for (std::size_t i = 0; i + 1 < code.size(); ++i) {
                    const char ch = code[i];
                    if (quote != '\0') {
                        if (escaped) escaped = false;
                        else if (ch == '\\') escaped = true;
                        else if (ch == quote) quote = '\0';
                        continue;
                    }
                    if (ch == '\'' || ch == '"') {
                        quote = ch;
                        continue;
                    }
                    if (ch == '<' && i + 2 < code.size() &&
                        code[i + 1] == '-' && code[i + 2] == '>') {
                        arrowPos = i;
                        arrowLen = 3;
                        break;
                    }
                    if (ch == '-' && code[i + 1] == '>') {
                        arrowPos = i;
                        arrowLen = 2;
                        break;
                    }
                }
                if (arrowPos != std::string::npos) {
                    const std::string lhsRaw = code.substr(0, arrowPos);
                    const std::string arrowStr = code.substr(arrowPos, arrowLen);
                    const std::string rhsRaw = code.substr(arrowPos + arrowLen);

                    std::vector<std::string> tags;

                    // Split LHS into optional label prefix + reactant pattern list
                    std::size_t patStart = 0;
                    while (patStart < lhsRaw.size() &&
                           (lhsRaw[patStart] == ' ' || lhsRaw[patStart] == '\t')) {
                        ++patStart;
                    }
                    if (patStart < lhsRaw.size() &&
                        lhsRaw[patStart] != '@' && lhsRaw[patStart] != '%' &&
                        lhsRaw[patStart] != '{') {
                        // Look for rule label ending in ':' before any '(', '+', '.'
                        std::size_t scan = patStart;
                        char lq = '\0';
                        bool lesc = false;
                        std::size_t labelColon = std::string::npos;
                        while (scan < lhsRaw.size()) {
                            const char c = lhsRaw[scan];
                            if (lq != '\0') {
                                if (lesc) lesc = false;
                                else if (c == '\\') lesc = true;
                                else if (c == lq) lq = '\0';
                                ++scan;
                                continue;
                            }
                            if (c == '\'' || c == '"') {
                                lq = c;
                                ++scan;
                                continue;
                            }
                            if (c == ':' ) {
                                labelColon = scan;
                                break;
                            }
                            if (c == '(' || c == '+' || c == '.' || c == '@' || c == '%' || c == '{') {
                                break;
                            }
                            ++scan;
                        }
                        if (labelColon != std::string::npos) {
                            patStart = labelColon + 1;
                        } else if (std::isdigit(static_cast<unsigned char>(lhsRaw[patStart]))) {
                            // Optional bare integer rule index (not standalone '0')
                            std::size_t dEnd = patStart;
                            while (dEnd < lhsRaw.size() &&
                                   std::isdigit(static_cast<unsigned char>(lhsRaw[dEnd]))) {
                                ++dEnd;
                            }
                            std::size_t afterD = dEnd;
                            while (afterD < lhsRaw.size() &&
                                   (lhsRaw[afterD] == ' ' || lhsRaw[afterD] == '\t')) {
                                ++afterD;
                            }
                            if (afterD > dEnd && afterD < lhsRaw.size() && lhsRaw[afterD] != '+') {
                                patStart = afterD;
                            }
                        }
                    }

                    const std::string labelPrefix = lhsRaw.substr(0, patStart);
                    const std::string reactantsPart = lhsRaw.substr(patStart);
                    std::vector<std::string> reactantSegs;
                    {
                        int pDepth = 0;
                        int bDepth = 0;
                        std::size_t segStart = 0;
                        for (std::size_t i = 0; i <= reactantsPart.size(); ++i) {
                            if (i < reactantsPart.size()) {
                                const char c = reactantsPart[i];
                                if (c == '(') ++pDepth;
                                else if (c == ')' && pDepth > 0) --pDepth;
                                else if (c == '{') ++bDepth;
                                else if (c == '}' && bDepth > 0) --bDepth;
                                else if (c == '+' && pDepth == 0 && bDepth == 0) {
                                    reactantSegs.push_back(reactantsPart.substr(segStart, i - segStart));
                                    segStart = i + 1;
                                }
                            } else {
                                reactantSegs.push_back(reactantsPart.substr(segStart));
                            }
                        }
                    }
                    std::size_t rSpeciesIdx = 0;
                    for (auto& seg : reactantSegs) {
                        const bool hadMO = stripBraceMatchOnce(seg);
                        if (trimCopy(seg) != "0" && !trimCopy(seg).empty()) {
                            if (hadMO) tags.push_back("R" + std::to_string(rSpeciesIdx));
                            ++rSpeciesIdx;
                        }
                    }
                    std::string rebuiltLhs = labelPrefix;
                    for (std::size_t i = 0; i < reactantSegs.size(); ++i) {
                        if (i > 0) rebuiltLhs += "+";
                        rebuiltLhs += reactantSegs[i];
                    }

                    // Scan RHS product patterns separated by '+' until rate law begins
                    std::string rebuiltRhs;
                    std::size_t rPos = 0;
                    auto skipRhsWs = [&]() {
                        while (rPos < rhsRaw.size() &&
                               (rhsRaw[rPos] == ' ' || rhsRaw[rPos] == '\t')) {
                            ++rPos;
                        }
                    };
                    std::size_t pSpeciesIdx = 0;
                    bool firstProd = true;
                    while (rPos < rhsRaw.size()) {
                        skipRhsWs();
                        bool hadMO = false;
                        if (rPos < rhsRaw.size() && rhsRaw[rPos] == '{') {
                            const std::size_t moEnd = matchBraceMatchOnceAt(rhsRaw, rPos);
                            if (moEnd != std::string_view::npos) {
                                hadMO = true;
                                rPos = moEnd;
                                skipRhsWs();
                            }
                        }
                        const std::size_t tokStart = rPos;
                        int pDepth = 0;
                        int bDepth = 0;
                        while (rPos < rhsRaw.size()) {
                            const char c = rhsRaw[rPos];
                            if (c == '(') ++pDepth;
                            else if (c == ')' && pDepth > 0) --pDepth;
                            else if (c == '{') ++bDepth;
                            else if (c == '}' && bDepth > 0) --bDepth;
                            else if (pDepth == 0 && bDepth == 0 &&
                                     (c == ' ' || c == '\t' || c == '+')) {
                                break;
                            }
                            ++rPos;
                        }
                        std::string prodTok = rhsRaw.substr(tokStart, rPos - tokStart);
                        if (stripBraceMatchOnce(prodTok)) hadMO = true;
                        skipRhsWs();
                        if (rPos < rhsRaw.size() && rhsRaw[rPos] == '{') {
                            const std::size_t moEnd = matchBraceMatchOnceAt(rhsRaw, rPos);
                            if (moEnd != std::string_view::npos) {
                                hadMO = true;
                                rPos = moEnd;
                                skipRhsWs();
                            }
                        }
                        if (!firstProd) rebuiltRhs += " + ";
                        else rebuiltRhs += " ";
                        firstProd = false;
                        rebuiltRhs += prodTok;
                        if (trimCopy(prodTok) != "0" && !trimCopy(prodTok).empty()) {
                            if (hadMO) tags.push_back("P" + std::to_string(pSpeciesIdx));
                            ++pSpeciesIdx;
                        }
                        if (rPos < rhsRaw.size() && rhsRaw[rPos] == '+') {
                            ++rPos;
                            continue;
                        }
                        if (rPos < rhsRaw.size()) {
                            rebuiltRhs += " ";
                            rebuiltRhs += rhsRaw.substr(rPos);
                        }
                        break;
                    }

                    if (!tags.empty()) {
                        std::string joined;
                        for (std::size_t i = 0; i < tags.size(); ++i) {
                            if (i > 0) joined.push_back(',');
                            joined += tags[i];
                        }
                        metadataOptions.push_back(quoteSyntheticOption(
                            std::string(kRuleMatchOnceOptionPrefix) + std::to_string(curRuleIdx),
                            joined));
                        line = rebuiltLhs + arrowStr + rebuiltRhs + comment;
                    }
                }
            }
            outputLines.push_back(std::move(line));
        } else if (inObservables && !trimmed.empty()) {
            const std::size_t curObsIdx = obsIdx++;
            if (lineHasBraceMatchOnce(code)) {
                // Skip optional label:, optional type (Molecules/Species/Counter), and name
                std::size_t pos = 0;
                auto skipWs = [&]() {
                    while (pos < code.size() && (code[pos] == ' ' || code[pos] == '\t')) ++pos;
                };
                auto readWord = [&]() -> std::string {
                    skipWs();
                    const std::size_t s = pos;
                    while (pos < code.size() && code[pos] != ' ' && code[pos] != '\t') ++pos;
                    return code.substr(s, pos - s);
                };
                skipWs();
                const std::size_t saved = pos;
                std::string w1 = readWord();
                if (!w1.empty() && w1.back() == ':' && w1.front() != '@' && w1.front() != '%') {
                    w1 = readWord();
                }
                const std::string lowerW1 = toLower(w1);
                if (lowerW1 == "molecules" || lowerW1 == "species" || lowerW1 == "counter") {
                    (void)readWord(); // observable name
                } else if (w1.empty()) {
                    pos = saved;
                }
                const std::string headerPrefix = code.substr(0, pos);
                const std::string patList = code.substr(pos);

                std::vector<std::string> obsTags;
                std::string rebuiltPats;
                std::size_t pPos = 0;
                std::size_t patIdx = 0;
                auto skipPatWs = [&]() {
                    while (pPos < patList.size() &&
                           (patList[pPos] == ' ' || patList[pPos] == '\t' || patList[pPos] == ',')) {
                        ++pPos;
                    }
                };
                while (pPos < patList.size()) {
                    skipPatWs();
                    if (pPos >= patList.size()) break;
                    bool hadMO = false;
                    if (patList[pPos] == '{') {
                        const std::size_t moEnd = matchBraceMatchOnceAt(patList, pPos);
                        if (moEnd != std::string_view::npos) {
                            hadMO = true;
                            pPos = moEnd;
                            while (pPos < patList.size() &&
                                   (patList[pPos] == ' ' || patList[pPos] == '\t')) {
                                ++pPos;
                            }
                        }
                    }
                    const std::size_t tokStart = pPos;
                    int pDepth = 0;
                    int bDepth = 0;
                    while (pPos < patList.size()) {
                        const char c = patList[pPos];
                        if (c == '(') ++pDepth;
                        else if (c == ')' && pDepth > 0) --pDepth;
                        else if (c == '{') ++bDepth;
                        else if (c == '}' && bDepth > 0) --bDepth;
                        else if (pDepth == 0 && bDepth == 0 &&
                                 (c == ' ' || c == '\t' || c == ',')) {
                            break;
                        }
                        ++pPos;
                    }
                    std::string tok = patList.substr(tokStart, pPos - tokStart);
                    if (stripBraceMatchOnce(tok)) hadMO = true;
                    // Check trailing whitespace-separated {MatchOnce} (e.g. A(b!+) {MatchOnce})
                    std::size_t look = pPos;
                    while (look < patList.size() &&
                           (patList[look] == ' ' || patList[look] == '\t')) {
                        ++look;
                    }
                    if (look < patList.size() && patList[look] == '{') {
                        const std::size_t moEnd = matchBraceMatchOnceAt(patList, look);
                        if (moEnd != std::string_view::npos) {
                            hadMO = true;
                            pPos = moEnd;
                        }
                    }
                    if (!tok.empty()) {
                        rebuiltPats += " ";
                        rebuiltPats += tok;
                        if (hadMO) obsTags.push_back(std::to_string(patIdx));
                        ++patIdx;
                    }
                }
                if (!obsTags.empty()) {
                    std::string joined;
                    for (std::size_t i = 0; i < obsTags.size(); ++i) {
                        if (i > 0) joined.push_back(',');
                        joined += obsTags[i];
                    }
                    metadataOptions.push_back(quoteSyntheticOption(
                        std::string(kObservableMatchOnceOptionPrefix) + std::to_string(curObsIdx),
                        joined));
                    line = headerPrefix + rebuiltPats + comment;
                }
            }
            outputLines.push_back(std::move(line));
        } else {
            outputLines.push_back(std::move(line));
        }

        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }

    if (metadataOptions.empty()) {
        return source;
    }
    std::ostringstream normalized;
    for (const auto& meta : metadataOptions) {
        normalized << meta << '\n';
    }
    for (std::size_t i = 0; i < outputLines.size(); ++i) {
        normalized << outputLines[i];
        if (i + 1 < outputLines.size() || hadTrailingNewline) normalized << '\n';
    }
    return normalized.str();
}

std::string extractTrailingCompartment(BNGParser::Species_defContext* ctx) {
    if (ctx == nullptr) {
        return {};
    }
    const std::string text = ctx->getText();
    const auto at = text.rfind('@');
    if (at == std::string::npos || at + 1 >= text.size()) {
        return {};
    }
    const auto scope = text.find("::", at + 1);
    if (scope != std::string::npos) {
        return text.substr(at + 1, scope - (at + 1));
    }
    return text.substr(at + 1);
}

double parseNumberLiteral(std::string text) {
    for (char& ch : text) {
        if (ch == 'D' || ch == 'F' || ch == 'G') {
            ch = 'E';
        } else if (ch == 'd' || ch == 'f' || ch == 'g') {
            ch = 'e';
        }
    }
    std::size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument(
            "Numeric literal '" + text + "' is out of range for double precision");
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("Invalid numeric literal '" + text + "'");
    }
    if (consumed != text.size()) {
        throw std::invalid_argument("Invalid numeric literal '" + text + "'");
    }
    return value;
}

constexpr std::size_t kMaxExpressionNestingDepth = 256;
constexpr std::size_t kMaxExpressionChainDepth = 512;
constexpr std::size_t kMaxIfChainNestingDepth = 1024;

bool isPrecededByIfKeyword(std::string_view text, std::size_t parenIndex) {
    std::size_t pos = parenIndex;
    while (pos > 0 && (text[pos - 1] == ' ' || text[pos - 1] == '\t')) {
        --pos;
    }
    if (pos < 2) return false;
    const char c0 = text[pos - 2];
    const char c1 = text[pos - 1];
    if ((c0 != 'i' && c0 != 'I') || (c1 != 'f' && c1 != 'F')) return false;
    if (pos > 2) {
        const unsigned char prev = static_cast<unsigned char>(text[pos - 3]);
        if (std::isalnum(prev) != 0 || prev == '_') return false;
    }
    return true;
}

void validateNestingDepth(std::string_view text) {
    std::vector<bool> parenIsIf;
    std::size_t nonIfDepth = 0;
    char quote = '\0';
    bool escaped = false;
    bool inComment = false;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char ch = text[index];
        if (inComment) {
            if (ch == '\n') inComment = false;
            continue;
        }
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == quote) {
                quote = '\0';
            }
            continue;
        }
        if (ch == '#') {
            inComment = true;
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            continue;
        }
        if (ch == '(' || ch == '[' || ch == '{') {
            const bool isIfOpen = (ch == '(') && isPrecededByIfKeyword(text, index);
            parenIsIf.push_back(isIfOpen);
            if (!isIfOpen && ++nonIfDepth > kMaxExpressionNestingDepth) {
                throw std::runtime_error(
                    "Maximum expression nesting depth (" +
                    std::to_string(kMaxExpressionNestingDepth) + ") exceeded");
            }
            if (parenIsIf.size() > kMaxIfChainNestingDepth) {
                throw std::runtime_error(
                    "Maximum expression nesting depth (" +
                    std::to_string(kMaxIfChainNestingDepth) + ") exceeded");
            }
        } else if (ch == ')' || ch == ']' || ch == '}') {
            if (!parenIsIf.empty()) {
                if (!parenIsIf.back() && nonIfDepth > 0) {
                    --nonIfDepth;
                }
                parenIsIf.pop_back();
            }
        }
    }
}

thread_local std::size_t g_expressionBuildDepth = 0;
thread_local std::size_t g_expressionTotalDepth = 0;
thread_local const std::unordered_set<std::string>* g_declaredUserCallables = nullptr;

struct ExpressionDepthGuard {
    ExpressionDepthGuard() {
        if (g_expressionBuildDepth + 1 > kMaxExpressionNestingDepth) {
            throw std::runtime_error(
                "Maximum expression nesting depth (" +
                std::to_string(kMaxExpressionNestingDepth) + ") exceeded");
        }
        if (g_expressionTotalDepth + 1 > kMaxExpressionChainDepth) {
            throw std::runtime_error(
                "Maximum expression nesting depth (" +
                std::to_string(kMaxExpressionChainDepth) + ") exceeded");
        }
        ++g_expressionBuildDepth;
        ++g_expressionTotalDepth;
    }
    ~ExpressionDepthGuard() {
        --g_expressionBuildDepth;
        --g_expressionTotalDepth;
    }
};

struct DeclaredUserCallablesGuard {
    const std::unordered_set<std::string>* previous;
    explicit DeclaredUserCallablesGuard(const std::unordered_set<std::string>& names)
        : previous(g_declaredUserCallables) {
        g_declaredUserCallables = &names;
    }
    ~DeclaredUserCallablesGuard() {
        g_declaredUserCallables = previous;
    }
};

std::vector<std::string> collectParamNames(BNGParser::Param_listContext* ctx) {
    std::vector<std::string> names;
    if (ctx == nullptr) {
        return names;
    }
    for (auto* token : ctx->STRING()) {
        names.push_back(unmangleKeywordIdent(token->getText()));
    }
    return names;
}

std::vector<std::string> collectStateNames(BNGParser::State_listContext* ctx) {
    std::vector<std::string> names;
    if (ctx == nullptr) {
        return names;
    }
    for (auto* state : ctx->state_name()) {
        names.push_back(unmangleKeywordIdent(state->getText()));
    }
    return names;
}

std::string getMoleculeName(BNGParser::Molecule_defContext* ctx) {
    if (ctx->STRING() != nullptr) {
        return unmangleKeywordIdent(ctx->STRING()->getText());
    }
    if (ctx->keyword_as_mol_name() != nullptr) {
        return unmangleKeywordIdent(ctx->keyword_as_mol_name()->getText());
    }
    return unmangleKeywordIdent(ctx->getText());
}

std::string getComponentName(BNGParser::Component_defContext* ctx) {
    if (ctx->STRING() != nullptr) {
        return unmangleKeywordIdent(ctx->STRING()->getText());
    }
    if (ctx->INT() != nullptr) {
        return ctx->INT()->getText();
    }
    if (ctx->keyword_as_component_name() != nullptr) {
        return unmangleKeywordIdent(ctx->keyword_as_component_name()->getText());
    }
    return unmangleKeywordIdent(ctx->getText());
}

struct ProgPrescan {
    std::vector<BNGParser::Function_defContext*> functions;
    std::vector<BNGParser::Observable_defContext*> observables;
    std::vector<BNGParser::Compartment_defContext*> compartments;
    std::vector<BNGParser::Molecule_type_defContext*> explicitMoleculeTypes;
    std::vector<BNGParser::Molecule_patternContext*> moleculePatterns;
};

void prescanProgTree(antlr4::tree::ParseTree* node, ProgPrescan& out) {
    if (node == nullptr || node->getTreeType() != antlr4::tree::ParseTreeType::RULE) {
        return;
    }
    auto* rule = static_cast<antlr4::ParserRuleContext*>(node);
    switch (rule->getRuleIndex()) {
        case BNGParser::RuleFunction_def:
            out.functions.push_back(static_cast<BNGParser::Function_defContext*>(rule));
            return;
        case BNGParser::RuleObservable_def:
            out.observables.push_back(static_cast<BNGParser::Observable_defContext*>(rule));
            break;
        case BNGParser::RuleCompartment_def:
            out.compartments.push_back(static_cast<BNGParser::Compartment_defContext*>(rule));
            return;
        case BNGParser::RuleMolecule_type_def:
            out.explicitMoleculeTypes.push_back(
                static_cast<BNGParser::Molecule_type_defContext*>(rule));
            return;
        case BNGParser::RuleMolecule_pattern:
            out.moleculePatterns.push_back(static_cast<BNGParser::Molecule_patternContext*>(rule));
            return;
        case BNGParser::RuleParameters_block:
        case BNGParser::RuleActions_block:
        case BNGParser::RuleWrapped_actions_block:
        case BNGParser::RuleBegin_actions_block:
        case BNGParser::RuleProtocol_block:
        case BNGParser::RuleVersion_def:
        case BNGParser::RuleSubstance_def:
        case BNGParser::RuleSet_option:
        case BNGParser::RuleSet_model_name:
        case BNGParser::RuleBng3_events_block:
        case BNGParser::RuleExpression:
        case BNGParser::RuleRate_law:
            return;
        default:
            break;
    }
    for (auto* child : node->children) {
        prescanProgTree(child, out);
    }
}

std::string getMoleculePatternName(BNGParser::Molecule_patternContext* ctx) {
    if (ctx->STRING() != nullptr) {
        return unmangleKeywordIdent(ctx->STRING()->getText());
    }
    if (ctx->keyword_as_mol_name() != nullptr) {
        return unmangleKeywordIdent(ctx->keyword_as_mol_name()->getText());
    }
    return unmangleKeywordIdent(ctx->getText());
}

void collectDirectRuleChildren(const std::vector<antlr4::tree::ParseTree*>& rawChildren,
                               std::size_t ruleIndex,
                               std::vector<antlr4::ParserRuleContext*>& out) {
    out.clear();
    out.reserve((rawChildren.size() + 1) / 2);
    for (auto* node : rawChildren) {
        if (node != nullptr && node->getTreeType() == antlr4::tree::ParseTreeType::RULE) {
            auto* rule = static_cast<antlr4::ParserRuleContext*>(node);
            if (rule->getRuleIndex() == ruleIndex) {
                out.push_back(rule);
            }
        }
    }
}

template <std::size_t ChildRuleIndex, typename ContextT, typename ChildT>
ast::Expression buildLeftAssociativeExpression(
    ContextT* ctx,
    ast::Expression (*buildChild)(ChildT*)) {

    const auto& rawChildren = ctx->children;
    if (rawChildren.size() == 1) {
        auto* node = rawChildren[0];
        if (node != nullptr && node->getTreeType() == antlr4::tree::ParseTreeType::RULE &&
            static_cast<antlr4::ParserRuleContext*>(node)->getRuleIndex() == ChildRuleIndex) {
            return buildChild(static_cast<ChildT*>(node));
        }
        throw std::runtime_error("Empty binary expression");
    }

    std::vector<antlr4::ParserRuleContext*> children;
    collectDirectRuleChildren(rawChildren, ChildRuleIndex, children);
    if (children.empty()) {
        throw std::runtime_error("Empty binary expression");
    }
    const std::size_t opCount = children.size() - 1;
    if (opCount > kMaxExpressionChainDepth ||
        g_expressionTotalDepth + opCount > kMaxExpressionChainDepth) {
        throw std::runtime_error(
            "Maximum expression nesting depth (" +
            std::to_string(kMaxExpressionChainDepth) + ") exceeded");
    }
    struct ChainDepthGuard {
        std::size_t delta;
        explicit ChainDepthGuard(std::size_t d) : delta(d) {
            g_expressionTotalDepth += delta;
        }
        ~ChainDepthGuard() {
            g_expressionTotalDepth -= delta;
        }
    } chainGuard(opCount);

    ast::Expression expr = buildChild(static_cast<ChildT*>(children.front()));
    for (std::size_t childIndex = 1, opIndex = 1; childIndex < rawChildren.size(); childIndex += 2, ++opIndex) {
        const std::string op = rawChildren[childIndex]->getText();
        expr = ast::Expression::binary(op, std::move(expr), buildChild(static_cast<ChildT*>(children[opIndex])));
    }
    return expr;
}

// BNGParser.g4 parses relational (<, <=, >, >=) and equality (==, !=, ~=)
// operators in a single flat tier. Fold relational operators tighter than
// equality operators here so expressions like `0 == 1 < 0` group as
// `0 == (1 < 0)` without requiring ANTLR grammar regeneration.
template <std::size_t ChildRuleIndex, typename ContextT, typename ChildT>
ast::Expression buildEqualityWithRelationalPrecedence(
    ContextT* ctx,
    ast::Expression (*buildChild)(ChildT*)) {

    const auto& rawChildren = ctx->children;
    if (rawChildren.size() == 1) {
        auto* node = rawChildren[0];
        if (node != nullptr && node->getTreeType() == antlr4::tree::ParseTreeType::RULE &&
            static_cast<antlr4::ParserRuleContext*>(node)->getRuleIndex() == ChildRuleIndex) {
            return buildChild(static_cast<ChildT*>(node));
        }
        throw std::runtime_error("Empty binary expression");
    }

    std::vector<antlr4::ParserRuleContext*> children;
    collectDirectRuleChildren(rawChildren, ChildRuleIndex, children);
    if (children.empty()) {
        throw std::runtime_error("Empty binary expression");
    }
    const std::size_t opCount = children.size() - 1;
    if (opCount > kMaxExpressionChainDepth ||
        g_expressionTotalDepth + opCount > kMaxExpressionChainDepth) {
        throw std::runtime_error(
            "Maximum expression nesting depth (" +
            std::to_string(kMaxExpressionChainDepth) + ") exceeded");
    }
    struct ChainDepthGuard {
        std::size_t delta;
        explicit ChainDepthGuard(std::size_t d) : delta(d) {
            g_expressionTotalDepth += delta;
        }
        ~ChainDepthGuard() {
            g_expressionTotalDepth -= delta;
        }
    } chainGuard(opCount);

    std::vector<ast::Expression> eqOperands;
    std::vector<std::string> eqOps;
    ast::Expression current = buildChild(static_cast<ChildT*>(children.front()));
    for (std::size_t childIndex = 1, opIndex = 1;
         childIndex < rawChildren.size();
         childIndex += 2, ++opIndex) {
        const std::string op = rawChildren[childIndex]->getText();
        ast::Expression rhs = buildChild(static_cast<ChildT*>(children[opIndex]));
        if (op == "<" || op == "<=" || op == ">" || op == ">=") {
            current = ast::Expression::binary(op, std::move(current), std::move(rhs));
        } else {
            eqOperands.push_back(std::move(current));
            eqOps.push_back(op);
            current = std::move(rhs);
        }
    }
    eqOperands.push_back(std::move(current));

    ast::Expression result = std::move(eqOperands.front());
    for (std::size_t i = 0; i < eqOps.size(); ++i) {
        result = ast::Expression::binary(eqOps[i], std::move(result), std::move(eqOperands[i + 1]));
    }
    return result;
}

ast::Expression buildExpression(BNGParser::ExpressionContext* ctx);
ast::Expression buildRateLawExpression(BNGParser::Rate_law_exprContext* ctx);

ast::Expression buildPrimary(BNGParser::Primary_exprContext* ctx);

bool decodeTfunArray(const ast::Expression& expression,
                     double marker,
                     std::vector<double>& values) {
    if (expression.kind() != ast::ExpressionKind::Function ||
        toLower(expression.name()) != "functionproduct" || expression.args().empty() ||
        expression.args().front().kind() != ast::ExpressionKind::Number ||
        expression.args().front().numberValue() != marker) {
        return false;
    }
    for (std::size_t index = 1; index < expression.args().size(); ++index) {
        const auto& valueExpression = expression.args()[index];
        double value = 0.0;
        if (valueExpression.kind() == ast::ExpressionKind::Number) {
            value = valueExpression.numberValue();
        } else if (valueExpression.kind() == ast::ExpressionKind::Unary &&
                   valueExpression.args().size() == 1 &&
                   valueExpression.args().front().kind() == ast::ExpressionKind::Number &&
                   (valueExpression.name() == "+" || valueExpression.name() == "-")) {
            value = valueExpression.args().front().numberValue();
            if (valueExpression.name() == "-") value = -value;
        } else {
            throw std::runtime_error("TFUN arrays must contain finite numeric values");
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("TFUN arrays must contain finite numeric values");
        }
        values.push_back(value);
    }
    return !values.empty();
}

bool decodeTfunFileMarker(const ast::Expression& expression, std::string& path) {
    if (expression.kind() != ast::ExpressionKind::Identifier) return false;
    static constexpr std::string_view prefix = "__bng_tfun_file_hex_";
    static constexpr std::string_view suffix = "__";
    const auto& name = expression.name();
    if (name.size() <= prefix.size() + suffix.size() ||
        name.compare(0, prefix.size(), prefix) != 0 ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    path = decodeHex(name.substr(prefix.size(), name.size() - prefix.size() - suffix.size()));
    if (path.empty()) throw std::runtime_error("TFUN file path cannot be empty");
    return true;
}

bool decodeTfunMethodMarker(const ast::Expression& expression, std::string& method) {
    if (expression.kind() != ast::ExpressionKind::Identifier) return false;
    static constexpr std::string_view prefix = "__bng_tfun_method_";
    static constexpr std::string_view suffix = "__";
    const auto& name = expression.name();
    if (name.size() <= prefix.size() + suffix.size() ||
        name.compare(0, prefix.size(), prefix) != 0 ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    method = toLower(name.substr(prefix.size(), name.size() - prefix.size() - suffix.size()));
    if (method != "linear" && method != "step") {
        throw std::runtime_error("TFUN method must be linear or step");
    }
    return true;
}

ast::Expression buildTableFunction(std::vector<ast::Expression> args) {
    if (args.size() < 2) {
        throw std::runtime_error("TFUN requires a table and counter");
    }

    std::string method = "linear";
    if (decodeTfunMethodMarker(args.back(), method)) args.pop_back();

    std::vector<double> xValues;
    std::vector<double> yValues;
    if (args.size() == 3 && decodeTfunArray(args[0], 0.0, xValues) &&
        decodeTfunArray(args[1], 1.0, yValues)) {
        if (xValues.size() != yValues.size() || xValues.empty()) {
            throw std::runtime_error("TFUN arrays must have equal, non-zero lengths");
        }
        for (std::size_t i = 1; i < xValues.size(); ++i) {
            if (xValues[i] < xValues[i - 1]) {
                throw std::runtime_error("TFUN x-values must be monotonically non-decreasing");
            }
        }
        return ast::Expression::tableFunction(
            std::move(xValues), std::move(yValues), {}, std::move(args[2]), std::move(method));
    }

    std::string filePath;
    if (args.size() == 2 && decodeTfunFileMarker(args[0], filePath)) {
        return ast::Expression::tableFunction(
            {}, {}, std::move(filePath), std::move(args[1]), std::move(method));
    }

    throw std::runtime_error(
        "TFUN requires inline numeric arrays or a quoted file path, plus a counter");
}

BNGParser::Function_callContext* unwrapNestedIfCall(BNGParser::ExpressionContext* exprCtx) {
    while (exprCtx != nullptr) {
        if (!exprCtx->conditional_expr()) return nullptr;
        auto* orExpr = exprCtx->conditional_expr()->or_expr();
        if (!orExpr || orExpr->xor_expr().size() != 1 || orExpr->children.size() != 1) return nullptr;
        auto* xorExpr = orExpr->xor_expr(0);
        if (!xorExpr || xorExpr->and_expr().size() != 1 || xorExpr->children.size() != 1) return nullptr;
        auto* andExpr = xorExpr->and_expr(0);
        if (!andExpr || andExpr->equality_expr().size() != 1 || andExpr->children.size() != 1) return nullptr;
        auto* eqExpr = andExpr->equality_expr(0);
        if (!eqExpr || eqExpr->relational_expr().size() != 1 || eqExpr->children.size() != 1) return nullptr;
        auto* relExpr = eqExpr->relational_expr(0);
        if (!relExpr || !relExpr->additive_expr()) return nullptr;
        auto* addExpr = relExpr->additive_expr();
        if (!addExpr || addExpr->multiplicative_expr().size() != 1 || addExpr->children.size() != 1) return nullptr;
        auto* mulExpr = addExpr->multiplicative_expr(0);
        if (!mulExpr || mulExpr->power_expr().size() != 1 || mulExpr->children.size() != 1) return nullptr;
        auto* powExpr = mulExpr->power_expr(0);
        if (!powExpr || powExpr->unary_expr().size() != 1 || powExpr->children.size() != 1) return nullptr;
        auto* unaryExpr = powExpr->unary_expr(0);
        if (!unaryExpr || unaryExpr->children.size() != 1 || !unaryExpr->primary_expr()) return nullptr;
        auto* primExpr = unaryExpr->primary_expr();
        if (primExpr->expression() != nullptr) {
            exprCtx = primExpr->expression();
            continue;
        }
        auto* fn = primExpr->function_call();
        if (!fn || fn->children.empty() || toLower(fn->children.front()->getText()) != "if") return nullptr;
        auto* list = fn->expression_list();
        if (!list || list->expression().size() != 3) return nullptr;
        return fn;
    }
    return nullptr;
}

ast::Expression buildFunction(BNGParser::Function_callContext* ctx) {
    const std::string lowerName = toLower(unmangleKeywordIdent(ctx->children.front()->getText()));
    if (lowerName == "if" && ctx->expression_list() != nullptr &&
        ctx->expression_list()->expression().size() == 3) {
        std::vector<std::pair<ast::Expression, ast::Expression>> branches;
        BNGParser::Function_callContext* cur = ctx;
        BNGParser::ExpressionContext* tailExpr = nullptr;
        while (cur != nullptr) {
            auto exprs = cur->expression_list()->expression();
            branches.emplace_back(buildExpression(exprs[0]), buildExpression(exprs[1]));
            if (auto* nextIf = unwrapNestedIfCall(exprs[2])) {
                cur = nextIf;
            } else {
                tailExpr = exprs[2];
                cur = nullptr;
            }
        }
        ast::Expression result = buildExpression(tailExpr);
        for (auto it = branches.rbegin(); it != branches.rend(); ++it) {
            std::vector<ast::Expression> ifArgs;
            ifArgs.reserve(3);
            ifArgs.push_back(std::move(it->first));
            ifArgs.push_back(std::move(it->second));
            ifArgs.push_back(std::move(result));
            result = ast::Expression::function("if", std::move(ifArgs));
        }
        return result;
    }

    std::vector<ast::Expression> args;
    if (auto* list = ctx->expression_list()) {
        for (auto* expr : list->expression()) {
            args.push_back(buildExpression(expr));
        }
    }
    if (lowerName == "tfun") {
        return buildTableFunction(std::move(args));
    }
    return ast::Expression::function(lowerName, std::move(args));
}

ast::Expression buildObservableRef(BNGParser::Observable_refContext* ctx) {
    std::vector<ast::Expression> args;
    if (auto* list = ctx->expression_list()) {
        for (auto* expr : list->expression()) {
            args.push_back(buildExpression(expr));
        }
    }
    const auto name = unmangleKeywordIdent(ctx->observable_name()->getText());
    // User-defined functions and observables take precedence over non-keyword
    // builtin names, and builtin lookup is strictly case-sensitive (matching
    // ast::builtins::find / ExprTk) so user identifiers like Max(x) or Sign()
    // are never silently hijacked.
    const bool isDeclaredUserSymbol =
        g_declaredUserCallables != nullptr &&
        g_declaredUserCallables->find(name) != g_declaredUserCallables->end();
    if (!isDeclaredUserSymbol &&
        (name == "floor" || name == "ceil" || name == "ceiling" ||
         name == "factorial" || name == "sign" || name.rfind("distrib_", 0) == 0 ||
         ast::builtins::isBuiltin(name) ||
         !ast::builtins::rejectionHint(name).empty())) {
        return ast::Expression::function(
            name == "ceiling" ? "ceil" : name, std::move(args));
    }
    return ast::Expression::observableRef(name, std::move(args));
}

ast::Expression buildLiteral(BNGParser::LiteralContext* ctx) {
    if (ctx->INT() != nullptr) {
        return ast::Expression::number(parseNumberLiteral(ctx->INT()->getText()));
    }
    if (ctx->FLOAT() != nullptr) {
        return ast::Expression::number(parseNumberLiteral(ctx->FLOAT()->getText()));
    }
    if (ctx->PI() != nullptr) {
        return ast::Expression::number(std::acos(-1.0));
    }
    if (ctx->EULERIAN() != nullptr) {
        return ast::Expression::number(std::exp(1.0));
    }
    throw std::runtime_error("Unsupported literal expression");
}

ast::Expression buildPrimary(BNGParser::Primary_exprContext* ctx) {
    if (ctx->expression() != nullptr) {
        return buildExpression(ctx->expression());
    }
    if (ctx->function_call() != nullptr) {
        return buildFunction(ctx->function_call());
    }
    if (ctx->observable_ref() != nullptr) {
        return buildObservableRef(ctx->observable_ref());
    }
    if (ctx->literal() != nullptr) {
        return buildLiteral(ctx->literal());
    }
    if (ctx->arg_name() != nullptr) {
        return ast::Expression::identifier(unmangleKeywordIdent(ctx->arg_name()->getText()));
    }
    throw std::runtime_error("Unsupported primary expression");
}

ast::Expression buildUnary(BNGParser::Unary_exprContext* ctx) {
    auto expr = buildPrimary(ctx->primary_expr());
    if (ctx->PLUS() != nullptr) {
        return ast::Expression::unary("+", std::move(expr));
    }
    if (ctx->MINUS() != nullptr) {
        return ast::Expression::unary("-", std::move(expr));
    }
    if (ctx->EMARK() != nullptr) {
        return ast::Expression::unary("!", std::move(expr));
    }
    if (ctx->TILDE() != nullptr) {
        return ast::Expression::unary("~", std::move(expr));
    }
    return expr;
}

ast::Expression buildPower(BNGParser::Power_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleUnary_expr, BNGParser::Power_exprContext, BNGParser::Unary_exprContext>(
        ctx, &buildUnary);
}

ast::Expression buildMultiplicative(BNGParser::Multiplicative_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RulePower_expr, BNGParser::Multiplicative_exprContext, BNGParser::Power_exprContext>(
        ctx, &buildPower);
}

ast::Expression buildAdditive(BNGParser::Additive_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleMultiplicative_expr, BNGParser::Additive_exprContext, BNGParser::Multiplicative_exprContext>(
        ctx, &buildMultiplicative);
}

ast::Expression buildRelationalChild(BNGParser::Relational_exprContext* child) {
    return buildAdditive(child->additive_expr());
}

ast::Expression buildEquality(BNGParser::Equality_exprContext* ctx) {
    return buildEqualityWithRelationalPrecedence<BNGParser::RuleRelational_expr, BNGParser::Equality_exprContext, BNGParser::Relational_exprContext>(
        ctx, &buildRelationalChild);
}

ast::Expression buildAnd(BNGParser::And_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleEquality_expr, BNGParser::And_exprContext, BNGParser::Equality_exprContext>(
        ctx, &buildEquality);
}

ast::Expression buildXor(BNGParser::Xor_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleAnd_expr, BNGParser::Xor_exprContext, BNGParser::And_exprContext>(
        ctx, &buildAnd);
}

ast::Expression buildOr(BNGParser::Or_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleXor_expr, BNGParser::Or_exprContext, BNGParser::Xor_exprContext>(
        ctx, &buildXor);
}

ast::Expression buildExpression(BNGParser::ExpressionContext* ctx) {
    ExpressionDepthGuard guard;
    return buildOr(ctx->conditional_expr()->or_expr());
}

// Rate law expression builders — mirror the expression builders but use rate_law_* contexts
// The only difference is that rate_law_mul_expr excludes MOD (%) to avoid conflict with molecule tags
ast::Expression buildRateLawPrimary(BNGParser::Rate_law_primary_exprContext* ctx) {
    if (ctx->rate_law_expr() != nullptr) {
        // Parenthesized expression
        return buildRateLawExpression(ctx->rate_law_expr());
    }
    if (ctx->function_call() != nullptr) {
        return buildFunction(ctx->function_call());
    }
    if (ctx->observable_ref() != nullptr) {
        return buildObservableRef(ctx->observable_ref());
    }
    if (ctx->literal() != nullptr) {
        return buildLiteral(ctx->literal());
    }
    if (ctx->arg_name() != nullptr) {
        return ast::Expression::identifier(unmangleKeywordIdent(ctx->arg_name()->getText()));
    }
    throw std::runtime_error("Unsupported rate law primary expression");
}

ast::Expression buildRateLawUnary(BNGParser::Rate_law_unary_exprContext* ctx) {
    auto expr = buildRateLawPrimary(ctx->rate_law_primary_expr());
    if (ctx->MINUS() != nullptr) return ast::Expression::unary("-", std::move(expr));
    if (ctx->PLUS() != nullptr) return ast::Expression::unary("+", std::move(expr));
    if (ctx->EMARK() != nullptr) return ast::Expression::unary("!", std::move(expr));
    if (ctx->TILDE() != nullptr) return ast::Expression::unary("~", std::move(expr));
    return expr;
}

ast::Expression buildRateLawPower(BNGParser::Rate_law_pow_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleRate_law_unary_expr, BNGParser::Rate_law_pow_exprContext, BNGParser::Rate_law_unary_exprContext>(
        ctx, &buildRateLawUnary);
}

ast::Expression buildRateLawMul(BNGParser::Rate_law_mul_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleRate_law_pow_expr, BNGParser::Rate_law_mul_exprContext, BNGParser::Rate_law_pow_exprContext>(
        ctx, &buildRateLawPower);
}

ast::Expression buildRateLawAdd(BNGParser::Rate_law_add_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleRate_law_mul_expr, BNGParser::Rate_law_add_exprContext, BNGParser::Rate_law_mul_exprContext>(
        ctx, &buildRateLawMul);
}

ast::Expression buildRateLawEq(BNGParser::Rate_law_eq_exprContext* ctx) {
    return buildEqualityWithRelationalPrecedence<BNGParser::RuleRate_law_add_expr, BNGParser::Rate_law_eq_exprContext, BNGParser::Rate_law_add_exprContext>(
        ctx, &buildRateLawAdd);
}

ast::Expression buildRateLawAnd(BNGParser::Rate_law_and_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleRate_law_eq_expr, BNGParser::Rate_law_and_exprContext, BNGParser::Rate_law_eq_exprContext>(
        ctx, &buildRateLawEq);
}

ast::Expression buildRateLawXor(BNGParser::Rate_law_xor_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleRate_law_and_expr, BNGParser::Rate_law_xor_exprContext, BNGParser::Rate_law_and_exprContext>(
        ctx, &buildRateLawAnd);
}

ast::Expression buildRateLawOr(BNGParser::Rate_law_or_exprContext* ctx) {
    return buildLeftAssociativeExpression<BNGParser::RuleRate_law_xor_expr, BNGParser::Rate_law_or_exprContext, BNGParser::Rate_law_xor_exprContext>(
        ctx, &buildRateLawXor);
}

ast::Expression buildRateLawExpression(BNGParser::Rate_law_exprContext* ctx) {
    ExpressionDepthGuard guard;
    return buildRateLawOr(ctx->rate_law_or_expr());
}

ast::Action buildActionFromArgs(const std::string& name, BNGParser::Action_argsContext* args) {
    ast::Action action;
    action.name = name;
    if (args == nullptr || args->action_arg_list() == nullptr) {
        return action;
    }

    for (auto* arg : args->action_arg_list()->action_arg()) {
        action.arguments[unmangleKeywordIdent(arg->arg_name()->getText())] =
            stripKeywordIdentPrefix(arg->action_arg_value()->getText());
    }
    return action;
}

std::optional<ast::Expression> tryFastParseArithmeticExpression(
    std::string_view text) {
    struct FastExprParser {
        std::string_view s;
        std::size_t pos = 0;
        std::size_t opCount = 0;

        void skipWs() noexcept {
            while (pos < s.size()) {
                const char c = s[pos];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    ++pos;
                } else {
                    break;
                }
            }
        }

        std::optional<ast::Expression> parseAdditive(int depth) {
            auto lhs = parseMultiplicative(depth);
            if (!lhs) return std::nullopt;
            while (true) {
                skipWs();
                if (pos >= s.size()) break;
                const char op = s[pos];
                if (op != '+' && op != '-') break;
                if (++opCount > 128) return std::nullopt;
                ++pos;
                auto rhs = parseMultiplicative(depth);
                if (!rhs) return std::nullopt;
                lhs = ast::Expression::binary(
                    op == '+' ? "+" : "-", std::move(*lhs), std::move(*rhs));
            }
            return lhs;
        }

        std::optional<ast::Expression> parseMultiplicative(int depth) {
            auto lhs = parseUnary(depth);
            if (!lhs) return std::nullopt;
            while (true) {
                skipWs();
                if (pos >= s.size()) break;
                const char op = s[pos];
                if (op == '*') {
                    if (pos + 1 < s.size() && s[pos + 1] == '*') {
                        return std::nullopt;
                    }
                } else if (op != '/') {
                    break;
                }
                if (++opCount > 128) return std::nullopt;
                ++pos;
                auto rhs = parseUnary(depth);
                if (!rhs) return std::nullopt;
                lhs = ast::Expression::binary(
                    op == '*' ? "*" : "/", std::move(*lhs), std::move(*rhs));
            }
            return lhs;
        }

        std::optional<ast::Expression> parseUnary(int depth) {
            skipWs();
            if (pos >= s.size()) return std::nullopt;
            const char ch = s[pos];
            if (ch == '+' || ch == '-') {
                ++pos;
                auto inner = parsePrimary(depth);
                if (!inner) return std::nullopt;
                return ast::Expression::unary(
                    ch == '+' ? "+" : "-", std::move(*inner));
            }
            return parsePrimary(depth);
        }

        std::optional<ast::Expression> parsePrimary(int depth) {
            skipWs();
            if (pos >= s.size()) return std::nullopt;
            const char ch = s[pos];
            if (ch == '(') {
                if (depth >= 64) return std::nullopt;
                ++pos;
                auto inner = parseAdditive(depth + 1);
                if (!inner) return std::nullopt;
                skipWs();
                if (pos >= s.size() || s[pos] != ')') return std::nullopt;
                ++pos;
                return inner;
            }
            if (ch >= '0' && ch <= '9') {
                const std::size_t start = pos;
                while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
                if (pos < s.size() && s[pos] == '.') {
                    ++pos;
                    const std::size_t fracStart = pos;
                    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
                    if (pos == fracStart) return std::nullopt;
                }
                if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                    ++pos;
                    if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                    const std::size_t expStart = pos;
                    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
                    if (pos == expStart) return std::nullopt;
                }
                if (pos < s.size() && (isIdentChar(s[pos]) || s[pos] == '.')) {
                    return std::nullopt;
                }
                const char* begin = s.data() + start;
                const char* end = s.data() + pos;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
                double val = 0.0;
                const auto [ptr, ec] = std::from_chars(begin, end, val);
                if (ec == std::errc{} && ptr == end) {
                    return ast::Expression::number(val);
                }
                return std::nullopt;
#else
                return ast::Expression::number(
                    parseNumberLiteral(std::string(begin, end)));
#endif
            }
            if (isIdentStart(ch)) {
                const std::size_t start = pos;
                ++pos;
                while (pos < s.size() && isIdentChar(s[pos])) ++pos;
                const std::string_view ident = s.substr(start, pos - start);
                if (ident.rfind(kKeywordIdentPrefix, 0) == 0 ||
                    !tokenizesAsPlainString(ident)) {
                    return std::nullopt;
                }
                skipWs();
                if (pos < s.size() && s[pos] == '(') {
                    return std::nullopt;
                }
                return ast::Expression::identifier(std::string(ident));
            }
            return std::nullopt;
        }
    };

    FastExprParser fp{text, 0, 0};
    auto expr = fp.parseAdditive(0);
    if (!expr) return std::nullopt;
    fp.skipWs();
    if (fp.pos != text.size()) return std::nullopt;
    return expr;
}

ast::Expression parseExpressionImpl(const std::string& exprText) {
    // Fast-path empty/whitespace-only expressions and pure arithmetic/identifier
    // expressions without constructing an ANTLR4 lexer/parser/token stream.
    std::size_t trimStart = 0;
    while (trimStart < exprText.size() &&
           (exprText[trimStart] == ' ' || exprText[trimStart] == '\t' ||
            exprText[trimStart] == '\r' || exprText[trimStart] == '\n')) {
        ++trimStart;
    }
    std::size_t trimEnd = exprText.size();
    while (trimEnd > trimStart &&
           (exprText[trimEnd - 1] == ' ' || exprText[trimEnd - 1] == '\t' ||
            exprText[trimEnd - 1] == '\r' || exprText[trimEnd - 1] == '\n')) {
        --trimEnd;
    }
    if (trimStart == trimEnd) {
        throw std::runtime_error("Failed to parse expression: " + exprText);
    }
    if (auto fast = tryFastParseArithmeticExpression(
            std::string_view(exprText.data() + trimStart, trimEnd - trimStart))) {
        return std::move(*fast);
    }

    const std::string normalizedExpr = spaceModuloInExpressionText(
        normalizeExpressionKeywords(
            normalizeTfunSyntax(
                normalizeTrailingCommasInLists(
                    breakUnanchoredSeparators(exprText)))));
    validateNestingDepth(normalizedExpr);
    antlr4::ANTLRInputStream input(normalizedExpr);
    BNGLexer lexer(&input);
    LexerErrorFlag lexerErrors;
    lexer.removeErrorListeners();
    lexer.addErrorListener(&lexerErrors);
    antlr4::CommonTokenStream tokens(&lexer);
    BNGParser parser(&tokens);
    parser.removeErrorListeners();

    BNGParser::ExpressionContext* exprCtx = nullptr;
    auto* interp = parser.getInterpreter<antlr4::atn::ParserATNSimulator>();
    if (interp != nullptr) {
        auto savedStrategy = parser.getErrorHandler();
        parser.setErrorHandler(std::make_shared<antlr4::BailErrorStrategy>());
        interp->setPredictionMode(antlr4::atn::PredictionMode::SLL);
        try {
            exprCtx = parser.expression();
        } catch (const antlr4::ParseCancellationException&) {
            exprCtx = nullptr;
        }
        const auto* sllCur = parser.getCurrentToken();
        if (exprCtx == nullptr || lexerErrors.hadError() ||
            parser.getNumberOfSyntaxErrors() != 0 ||
            sllCur == nullptr || sllCur->getType() != antlr4::Token::EOF) {
            tokens.reset();
            parser.reset();
            parser.setErrorHandler(std::move(savedStrategy));
            interp->setPredictionMode(antlr4::atn::PredictionMode::LL);
            exprCtx = parser.expression();
        }
    } else {
        exprCtx = parser.expression();
    }
    const auto* currentToken = parser.getCurrentToken();
    if (lexerErrors.hadError() || parser.getNumberOfSyntaxErrors() != 0 ||
        exprCtx == nullptr || currentToken == nullptr ||
        currentToken->getType() != antlr4::Token::EOF) {
        throw std::runtime_error("Failed to parse expression: " + exprText);
    }

    return buildExpression(exprCtx);
}

} // namespace

namespace {

// BNG2 drops a commented simulate line before checking for a trailing
// backslash, then warns on and ignores its following physical input line.
// BNG3's strict grammar rejects that same line, so mask only the explicitly
// continued physical lines after this commented action. Leave later input to
// the grammar so unrelated malformed source still fails.
std::string normalizeCommentedSimulateContinuations(const std::string& source) {
    if (source.find('#') == std::string::npos || source.find('\\') == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size());
    const auto lineEnd = [&source](std::size_t start) {
        const auto end = source.find_first_of("\r\n", start);
        return end == std::string::npos ? source.size() : end;
    };
    const auto newlineEnd = [&source](std::size_t end) {
        if (end == source.size()) return end;
        if (source[end] == '\r' && end + 1 < source.size() && source[end + 1] == '\n') {
            return end + 2;
        }
        return end + 1;
    };
    const auto appendMasked = [&result, &source](std::size_t start, std::size_t end,
                                                  std::size_t after) {
        result.append(end - start, ' ');
        result.append(source, end, after - end);
    };
    const auto hasTrailingContinuation = [](std::string_view line) {
        if (const auto comment = line.find('#'); comment != std::string_view::npos) {
            line = line.substr(0, comment);
        }
        const auto last = line.find_last_not_of(" \t");
        return last != std::string_view::npos && line[last] == '\\';
    };

    std::size_t start = 0;
    bool skipContinuation = false;
    while (start < source.size()) {
        const auto end = lineEnd(start);
        const auto after = newlineEnd(end);
        const std::string_view line(source.data() + start, end - start);
        if (skipContinuation) {
            appendMasked(start, end, after);
            skipContinuation = hasTrailingContinuation(line);
        } else {
            result.append(source, start, after - start);
            const auto first = line.find_first_not_of(" \t");
            if (first != std::string_view::npos && line[first] == '#') {
                const auto action = line.find_first_not_of(" \t", first + 1);
                if (action != std::string_view::npos && line.substr(action, 8) == "simulate") {
                    const auto afterAction = action + 8;
                    const bool tokenBoundary = afterAction < line.size() &&
                                               (line[afterAction] == '(' ||
                                                line[afterAction] == ' ' ||
                                                line[afterAction] == '\t');
                    const auto openParen = line.find_first_not_of(" \t", afterAction);
                    const auto last = line.find_last_not_of(" \t");
                    skipContinuation = tokenBoundary && openParen != std::string_view::npos &&
                                       line[openParen] == '(' && last != std::string_view::npos &&
                                       line[last] == '\\';
                }
            }
        }
        start = after;
    }
    return result;
}

std::string joinLineContinuations(const std::string& source) {
    if (source.find('\\') == std::string::npos && source.find('\r') == std::string::npos) {
        return source;
    }
    std::string result;
    result.reserve(source.size());
    const bool hadTrailingNewline = !source.empty() && source.back() == '\n';

    auto findContinuationSlash = [](std::string_view line) -> std::size_t {
        char quote = '\0';
        bool escaped = false;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const char ch = line[i];
            if (quote != '\0') {
                if (escaped) {
                    escaped = false;
                } else if (ch == '\\') {
                    escaped = true;
                } else if (ch == quote) {
                    quote = '\0';
                }
                continue;
            }
            if (ch == '\'' || ch == '"') {
                quote = ch;
                continue;
            }
            if (ch == '#') {
                return std::string_view::npos;
            }
            if (ch == '\\') {
                std::size_t j = i + 1;
                while (j < line.size() &&
                       (line[j] == ' ' || line[j] == '\t' || line[j] == '\r')) {
                    ++j;
                }
                if (j == line.size() || line[j] == '#') {
                    return i;
                }
            }
        }
        return std::string_view::npos;
    };

    std::size_t lineStart = 0;
    bool firstOutputLine = true;
    while (lineStart <= source.size()) {
        auto lineEnd = source.find('\n', lineStart);
        auto lineLen = (lineEnd == std::string::npos)
                           ? (source.size() - lineStart)
                           : (lineEnd - lineStart);
        if (lineLen > 0 && source[lineStart + lineLen - 1] == '\r') {
            --lineLen;
        }
        std::string logicalLine(source.data() + lineStart, lineLen);
        while (lineEnd != std::string::npos) {
            const auto slashPos = findContinuationSlash(logicalLine);
            if (slashPos == std::string_view::npos) break;

            logicalLine.resize(slashPos);
            const auto nextStart = lineEnd + 1;
            if (nextStart > source.size()) break;
            lineEnd = source.find('\n', nextStart);
            auto nextLen = (lineEnd == std::string::npos)
                               ? (source.size() - nextStart)
                               : (lineEnd - nextStart);
            if (nextLen > 0 && source[nextStart + nextLen - 1] == '\r') {
                --nextLen;
            }
            std::string_view nextLine(source.data() + nextStart, nextLen);
            const auto firstNonWs = nextLine.find_first_not_of(" \t");
            if (firstNonWs != std::string_view::npos) {
                if (!logicalLine.empty() &&
                    !std::isspace(static_cast<unsigned char>(logicalLine.back()))) {
                    logicalLine.push_back(' ');
                }
                logicalLine.append(nextLine.substr(firstNonWs));
            }
        }
        if (!firstOutputLine) result.push_back('\n');
        firstOutputLine = false;
        result.append(logicalLine);
        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }
    if (hadTrailingNewline && (result.empty() || result.back() != '\n')) {
        result.push_back('\n');
    }
    return result;
}

} // namespace

namespace {

thread_local const std::vector<ast::Compartment>* g_predeclaredCompartments = nullptr;

struct PredeclaredCompartmentsGuard {
    const std::vector<ast::Compartment>* previous;
    explicit PredeclaredCompartmentsGuard(const std::vector<ast::Compartment>& compartments)
        : previous(g_predeclaredCompartments) {
        g_predeclaredCompartments = &compartments;
    }
    ~PredeclaredCompartmentsGuard() {
        g_predeclaredCompartments = previous;
    }
};

struct CompartmentHeader {
    std::string name;
    std::string parent;
    int dimension = 3;
};

std::optional<CompartmentHeader> extractCompartmentHeader(
    BNGParser::Compartment_defContext* ctx, bool strictValidation) {
    if (ctx == nullptr || ctx->INT() == nullptr || ctx->expression() == nullptr) {
        return std::nullopt;
    }
    const auto names = ctx->STRING();
    const std::size_t nameOffset = (ctx->COLON() != nullptr) ? 1u : 0u;
    if (names.size() <= nameOffset) {
        return std::nullopt;
    }
    const std::string compName = unmangleKeywordIdent(names[nameOffset]->getText());
    const std::string parentName =
        names.size() > nameOffset + 1
            ? unmangleKeywordIdent(names[nameOffset + 1]->getText())
            : std::string {};
    const std::string dimText = ctx->INT()->getText();
    long long dimension = -1;
    try {
        std::size_t consumed = 0;
        dimension = std::stoll(dimText, &consumed);
        if (consumed != dimText.size()) {
            dimension = -1;
        }
    } catch (const std::exception&) {
        dimension = -1;
    }
    if (dimension < 0 || dimension > static_cast<long long>(std::numeric_limits<int>::max())) {
        if (strictValidation) {
            throw std::runtime_error(
                "Invalid spatial dimension '" + dimText + "' for compartment '" +
                compName + "': must be a finite non-negative integer");
        }
        return std::nullopt;
    }
    if (!parentName.empty() && parentName == compName) {
        if (strictValidation) {
            throw std::runtime_error(
                "Cyclic compartment parent hierarchy: compartment '" + compName +
                "' cannot be its own parent");
        }
        return std::nullopt;
    }
    return CompartmentHeader{compName, parentName, static_cast<int>(dimension)};
}

void validateReactionDelays(const ast::Model& model) {
    const auto& parameters = model.getParameters();
    const auto isStaticDelayFunction = [](std::string_view name) {
        return ast::builtins::isSharedEvaluable(name) ||
               name == "log" || name == "factorial" || name == "mratio" ||
               name == "ceiling" || name == "round" || name == "pow" ||
               name == "_pi" || name == "_PI" || name == "_e";
    };
    const auto isStaticParameterExpression = [&](const auto& self,
                                                 const ast::Expression& expression) -> bool {
        using K = ast::ExpressionKind;
        if (expression.kind() == K::Number) return true;
        if (expression.kind() == K::Identifier) {
            return parameters.contains(expression.name());
        }
        if (expression.kind() == K::Unary || expression.kind() == K::Binary) {
            return std::all_of(expression.args().begin(), expression.args().end(),
                [&](const auto& child) { return self(self, child); });
        }
        if (expression.kind() == K::Function) {
            return isStaticDelayFunction(expression.name()) &&
                std::all_of(expression.args().begin(), expression.args().end(),
                    [&](const auto& child) { return self(self, child); });
        }
        return false;
    };

    for (const auto& rule : model.getReactionRules()) {
        const auto& delayExpression = rule.getDelayExpression();
        if (!delayExpression) continue;

        const auto delayDependencies = delayExpression->getDependencies();
        if (std::any_of(delayDependencies.begin(), delayDependencies.end(),
                        [&](const std::string& name) {
                            return (name == "time" && !parameters.contains("time")) ||
                                   (name == "t" && !parameters.contains("t"));
                        })) {
            throw std::runtime_error("Reaction delay must be constant during a run and cannot depend on time");
        }
        if (!isStaticParameterExpression(isStaticParameterExpression, *delayExpression)) {
            throw std::runtime_error("Reaction delay must be a parameter expression (no state, observable, or delayed-function dependencies)");
        }
        if (parameters.expressionIsTimeDependent(*delayExpression)) {
            throw std::runtime_error("Reaction delay must be constant during a run and cannot depend on time");
        }
        const double delay = delayExpression->evaluate(
            [&](const std::string& name) { return parameters.evaluate(name); });
        if (!std::isfinite(delay) || delay < 0.0) {
            throw std::runtime_error("Reaction delay must evaluate to a finite nonnegative value");
        }
    }
}

std::string appendUtf8CodePoint(std::string& out, char32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

std::size_t validUtf8SeqLen(const std::string& s, std::size_t i) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) return 1;
    if ((b0 & 0xE0) == 0xC0) {
        if (i + 1 >= s.size()) return 0;
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0) != 0x80) return 0;
        const char32_t cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        return cp >= 0x80 ? 2 : 0;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (i + 2 >= s.size()) return 0;
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return 0;
        const char32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        return (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) ? 3 : 0;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (i + 3 >= s.size()) return 0;
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        const auto b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return 0;
        const char32_t cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        return (cp >= 0x10000 && cp <= 0x10FFFF) ? 4 : 0;
    }
    return 0;
}

// Transcode non-UTF-8 bytes (typically Windows-1252 / Latin-1 in legacy BNGL
// comments) into valid UTF-8, and strip a leading UTF-8 BOM if present.
std::string normalizeToValidUtf8(const std::string& sourceText) {
    static constexpr char32_t kCp1252Table[32] = {
        0x20AC, 0xFFFD, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
        0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0xFFFD, 0x017D, 0xFFFD,
        0xFFFD, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
        0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0xFFFD, 0x017E, 0x0178,
    };
    std::size_t start = 0;
    const bool hasBom = sourceText.size() >= 3 &&
        static_cast<unsigned char>(sourceText[0]) == 0xEF &&
        static_cast<unsigned char>(sourceText[1]) == 0xBB &&
        static_cast<unsigned char>(sourceText[2]) == 0xBF;
    if (hasBom) {
        start = 3;
    }
    bool allValid = !hasBom;
    if (allValid) {
        for (std::size_t i = start; i < sourceText.size(); ) {
            const std::size_t len = validUtf8SeqLen(sourceText, i);
            if (len == 0) {
                allValid = false;
                break;
            }
            i += len;
        }
    }
    if (allValid) {
        return sourceText;
    }
    std::string out;
    out.reserve(sourceText.size() + 16);
    for (std::size_t i = start; i < sourceText.size(); ) {
        const std::size_t len = validUtf8SeqLen(sourceText, i);
        if (len > 0) {
            out.append(sourceText, i, len);
            i += len;
        } else {
            const auto b = static_cast<unsigned char>(sourceText[i]);
            const char32_t cp = (b >= 0x80 && b <= 0x9F)
                ? kCp1252Table[b - 0x80]
                : static_cast<char32_t>(b);
            appendUtf8CodePoint(out, cp);
            ++i;
        }
    }
    return out;
}

} // namespace

std::string normalizeBNGLSource(const std::string& sourceText) {
    auto normalized = normalizeToValidUtf8(sourceText);
    normalized = normalizeCommentedSimulateContinuations(normalized);
    normalized = joinLineContinuations(normalized);
    normalized = normalizeSeparatorLines(normalized);
    normalized = normalizeTrailingCommasInLists(normalized);
    normalized = normalizeTfunSyntax(normalized);
    normalized = normalizeLegacyBlockHeaders(normalized);
    normalized = normalizeTopLevelProtocolBlocks(normalized);
    normalized = normalizeDoubleColonCompartmentPrefix(normalized);
    normalized = normalizeFixedSeedCompartmentMarkers(normalized);
    normalized = normalizePopulationTypesBlock(normalized);
    normalized = normalizePopulationMapRates(normalized);
    normalized = normalizeEmptyReactantFunctionDeclarations(normalized);
    normalized = normalizeLegacyActionNames(normalized);
    normalized = normalizeHeaderActionsInActionPositions(normalized);
    normalized = normalizeSetVolumeActions(normalized);
    normalized = normalizeEmptyHybridActionList(normalized);
    normalized = normalizeKeywordActionArgNames(normalized);
    normalized = normalizeIntegerStateTransitions(normalized);
    normalized = normalizeExplicitUnboundBonds(normalized);
    normalized = normalizeFloatLikeStateNames(normalized);
    normalized = normalizePerPatternMatchOnce(normalized);
    normalized = normalizeLooseActionsInsideModel(normalized);
    normalized = normalizeMixedTopLevelActions(normalized);
    normalized = normalizeKeywordIdentifiersAndFunctions(normalized);
    normalized = normalizeModuloInExpressionBlocks(normalized);
    normalized = normalizeUnitSyntax(normalized);
    // Runs last so that `begin barrier patterns` has already survived legacy
    // header canonicalization, and so the synthetic setOption lines it emits
    // are not re-scanned by the earlier passes.
    return normalizeThermodynamicSyntax(normalized);
}

BNGAstVisitor::BNGAstVisitor()
    : currentModel_(std::make_unique<ast::Model>()) {}

std::unique_ptr<ast::Model> BNGAstVisitor::takeModel() {
    return std::move(currentModel_);
}

void BNGAstVisitor::dispatchSubtree(antlr4::tree::ParseTree* node) {
    if (node == nullptr || node->getTreeType() != antlr4::tree::ParseTreeType::RULE) {
        return;
    }
    auto* rule = static_cast<antlr4::ParserRuleContext*>(node);
    switch (rule->getRuleIndex()) {
        case BNGParser::RuleVersion_def:
            visitVersion_def(static_cast<BNGParser::Version_defContext*>(rule));
            return;
        case BNGParser::RuleSubstance_def:
            visitSubstance_def(static_cast<BNGParser::Substance_defContext*>(rule));
            return;
        case BNGParser::RuleSet_option:
            visitSet_option(static_cast<BNGParser::Set_optionContext*>(rule));
            return;
        case BNGParser::RuleSet_model_name:
            visitSet_model_name(static_cast<BNGParser::Set_model_nameContext*>(rule));
            return;
        case BNGParser::RuleParameter_def:
            visitParameter_def(static_cast<BNGParser::Parameter_defContext*>(rule));
            return;
        case BNGParser::RuleFunction_def:
            visitFunction_def(static_cast<BNGParser::Function_defContext*>(rule));
            return;
        case BNGParser::RuleCompartment_def:
            visitCompartment_def(static_cast<BNGParser::Compartment_defContext*>(rule));
            return;
        case BNGParser::RuleMolecule_type_def:
            visitMolecule_type_def(static_cast<BNGParser::Molecule_type_defContext*>(rule));
            return;
        case BNGParser::RuleSeed_species_def:
            visitSeed_species_def(static_cast<BNGParser::Seed_species_defContext*>(rule));
            return;
        case BNGParser::RuleEnergy_pattern_def:
            visitEnergy_pattern_def(static_cast<BNGParser::Energy_pattern_defContext*>(rule));
            return;
        case BNGParser::RuleObservable_def:
            visitObservable_def(static_cast<BNGParser::Observable_defContext*>(rule));
            return;
        case BNGParser::RuleReaction_rule_def:
            visitReaction_rule_def(static_cast<BNGParser::Reaction_rule_defContext*>(rule));
            return;
        case BNGParser::RuleGenerate_network_cmd:
            visitGenerate_network_cmd(static_cast<BNGParser::Generate_network_cmdContext*>(rule));
            return;
        case BNGParser::RuleSimulate_cmd:
            visitSimulate_cmd(static_cast<BNGParser::Simulate_cmdContext*>(rule));
            return;
        case BNGParser::RuleWrite_cmd:
            visitWrite_cmd(static_cast<BNGParser::Write_cmdContext*>(rule));
            return;
        case BNGParser::RuleSet_cmd:
            visitSet_cmd(static_cast<BNGParser::Set_cmdContext*>(rule));
            return;
        case BNGParser::RuleOther_action_cmd:
            visitOther_action_cmd(static_cast<BNGParser::Other_action_cmdContext*>(rule));
            return;
        case BNGParser::RuleSimulate_protocol_cmd:
            visitSimulate_protocol_cmd(static_cast<BNGParser::Simulate_protocol_cmdContext*>(rule));
            return;
        case BNGParser::RuleProtocol_block:
            visitProtocol_block(static_cast<BNGParser::Protocol_blockContext*>(rule));
            return;
        case BNGParser::RulePopulation_map_def:
            visitPopulation_map_def(static_cast<BNGParser::Population_map_defContext*>(rule));
            return;
        case BNGParser::RuleBng3_events_block:
            visitBng3_events_block(static_cast<BNGParser::Bng3_events_blockContext*>(rule));
            return;
        case BNGParser::RuleEvent_def:
            visitEvent_def(static_cast<BNGParser::Event_defContext*>(rule));
            return;
        default:
            for (auto* child : node->children) {
                dispatchSubtree(child);
            }
            return;
    }
}

std::any BNGAstVisitor::visitProg(BNGParser::ProgContext* ctx) {
    seedUnitIndex_ = 0;
    ProgPrescan scan;
    prescanProgTree(ctx, scan);

    std::unordered_set<std::string> declaredUserCallables;
    declaredUserCallables.reserve(scan.functions.size() + scan.observables.size());
    for (auto* fn : scan.functions) {
        if (fn != nullptr && fn->function_name() != nullptr) {
            declaredUserCallables.insert(unmangleKeywordIdent(fn->function_name()->getText()));
        }
    }
    for (auto* obs : scan.observables) {
        if (obs != nullptr && obs->observable_name() != nullptr) {
            declaredUserCallables.insert(unmangleKeywordIdent(obs->observable_name()->getText()));
        }
    }

    std::vector<ast::Compartment> predeclaredCompartments;
    predeclaredCompartments.reserve(scan.compartments.size());
    for (auto* compDef : scan.compartments) {
        if (const auto header = extractCompartmentHeader(compDef, false)) {
            predeclaredCompartments.emplace_back(
                header->name, 1.0, header->dimension, header->parent);
        }
    }
    DeclaredUserCallablesGuard callablesGuard(declaredUserCallables);
    PredeclaredCompartmentsGuard compartmentsGuard(predeclaredCompartments);
    predeclareMoleculeTypesFromScan(scan.explicitMoleculeTypes, scan.moleculePatterns);
    for (auto* child : ctx->children) {
        dispatchSubtree(child);
    }
    // Reject invalid same-dimension 2D-inside-2D compartment nesting.
    // (3D inside 3D is intentionally allowed for SBML/BioModels hierarchies.)
    {
        std::map<std::string, int> dimByComp;
        for (const auto& comp : currentModel_->getCompartments()) {
            dimByComp[comp.getName()] = comp.getDimension();
        }
        for (const auto& comp : currentModel_->getCompartments()) {
            if (!comp.getParent().empty()) {
                const auto it = dimByComp.find(comp.getParent());
                if (it != dimByComp.end() && comp.getDimension() == 2 && it->second == 2) {
                    throw std::runtime_error(
                        "Invalid compartment hierarchy: 2D surface compartment '" +
                        comp.getName() + "' cannot be nested inside 2D surface compartment '" +
                        comp.getParent() + "'");
                }
            }
        }
    }
    currentModel_->refreshParameterDependentCompartments();
    for (auto& compartment : currentModel_->getCompartments()) {
        if (!std::isfinite(compartment.getVolume())) {
            throw std::runtime_error(
                "Compartment '" + compartment.getName() + "' volume must be finite");
        }
        if (!compartment.hasUnit() && compartment.getVolumeExpression().has_value()) {
            const auto& expr = *compartment.getVolumeExpression();
            if (expr.kind() == ast::ExpressionKind::Identifier &&
                currentModel_->getParameters().contains(expr.name()) &&
                currentModel_->getParameters().get(expr.name()).hasUnit()) {
                const auto& unitName =
                    currentModel_->getParameters().get(expr.name()).getUnitName();
                const auto parsed = currentModel_->getUnitSystem().parse(unitName);
                if (!parsed) {
                    throw std::runtime_error(
                        "unknown compartment unit '" + unitName + "': " + parsed.error);
                }
                compartment.setUnit(*parsed.unit, unitName);
            }
        }
    }
    validateReactionDelays(*currentModel_);
    currentModel_->validateAbsoluteFluxRuleMetadata();
    return {};
}

std::any BNGAstVisitor::visitBng3_events_block(BNGParser::Bng3_events_blockContext* ctx) {
    const auto blockNames = ctx->STRING();
    if (blockNames.size() != 2 || blockNames.front()->getText() != "bng3_events" ||
        blockNames.back()->getText() != "bng3_events") {
        throw std::runtime_error("Malformed BNG3 event block delimiters");
    }
    const auto version = std::stoul(ctx->INT()->getText());
    if (version != 1) {
        throw std::runtime_error("Unsupported BNG3 event format version: " + std::to_string(version));
    }
    if (currentModel_->getEventFormatVersion().has_value()) {
        throw std::runtime_error("A model may contain only one bng3_events block");
    }
    currentModel_->setEventFormatVersion(static_cast<unsigned>(version));
    for (auto* child : ctx->children) {
        dispatchSubtree(child);
    }
    return {};
}

std::any BNGAstVisitor::visitEvent_def(BNGParser::Event_defContext* ctx) {
    const auto keys = ctx->STRING();
    const auto assignments = ctx->event_assignment();
    const bool hasDelay = ctx->event_delay() != nullptr;
    const bool hasPriority = ctx->event_priority() != nullptr;
    const std::vector<std::string> expectedKeys{
        "event", "trigger", "initial_value", "persistent", "use_values_from_trigger_time", "event"};
    if (keys.size() != expectedKeys.size()) {
        throw std::runtime_error("Malformed BNG3 event fields");
    }
    for (std::size_t index = 0; index < keys.size(); ++index) {
        if (keys[index]->getText() != expectedKeys[index]) {
            throw std::runtime_error("Unexpected BNG3 event field '" + keys[index]->getText() + "'");
        }
    }
    if (hasDelay && ctx->event_delay()->DELAY() == nullptr &&
        ctx->event_delay()->STRING()->getText() != "delay") {
        throw std::runtime_error("Unexpected BNG3 event delay field");
    }
    for (auto* assignment : assignments) {
        if (assignment->STRING()->getText() != "assignment") {
            throw std::runtime_error("Unexpected BNG3 event assignment field");
        }
    }
    ast::Event event;
    event.id = stripQuotes(ctx->quoted_string()->getText());
    event.trigger = buildExpression(ctx->expression());

    const auto bools = ctx->boolean_literal();
    event.initialValue = bools.at(0)->TRUE() != nullptr;
    event.persistent = bools.at(1)->TRUE() != nullptr;
    event.useValuesFromTriggerTime = bools.at(2)->TRUE() != nullptr;

    if (hasDelay) {
        event.delay = buildExpression(ctx->event_delay()->expression());
    }
    if (hasPriority) {
        event.priority = buildExpression(ctx->event_priority()->expression());
    }
    for (auto* assignment : assignments) {
        event.assignments.push_back(
            {unmangleKeywordIdent(assignment->param_name()->getText()),
             buildExpression(assignment->expression())});
    }
    currentModel_->addEvent(std::move(event));
    return {};
}

void BNGAstVisitor::predeclareMoleculeTypes(BNGParser::ProgContext* ctx) {
    ProgPrescan scan;
    prescanProgTree(ctx, scan);
    predeclareMoleculeTypesFromScan(scan.explicitMoleculeTypes, scan.moleculePatterns);
}

void BNGAstVisitor::predeclareMoleculeTypesFromScan(
    const std::vector<BNGParser::Molecule_type_defContext*>& explicitDefinitions,
    const std::vector<BNGParser::Molecule_patternContext*>& patterns) {
    std::unordered_set<std::string> explicitNames;
    explicitNames.reserve(explicitDefinitions.size());
    for (auto* definition : explicitDefinitions) {
        if (definition == nullptr || definition->molecule_def() == nullptr) continue;
        const auto name = getMoleculeName(definition->molecule_def());
        if (!explicitNames.insert(name).second) {
            throw std::runtime_error("Molecule type " + name + " previously defined.");
        }
        visitMolecule_type_def(definition);
        predeclaredMoleculeTypes_.insert(definition);
    }

    for (auto* pattern : patterns) {
        if (!explicitNames.empty() &&
            explicitNames.find(getMoleculePatternName(pattern)) != explicitNames.end()) {
            continue;
        }
        auto fragment = inferMoleculeTypeFromPattern(pattern);
        if (explicitNames.find(fragment.getName()) != explicitNames.end()) {
            continue;
        }
        if (auto* existing = currentModel_->findMoleculeType(fragment.getName())) {
            existing->mergeInferredComponents(fragment.getComponents());
        } else {
            currentModel_->addMoleculeType(std::move(fragment));
        }
    }
}

std::any BNGAstVisitor::visitVersion_def(BNGParser::Version_defContext* ctx) {
    currentModel_->setVersion(stripQuotes(ctx->quoted_string()->getText()));
    return {};
}

std::any BNGAstVisitor::visitSubstance_def(BNGParser::Substance_defContext* ctx) {
    currentModel_->setSubstanceUnits(stripQuotes(ctx->quoted_string()->getText()));
    return {};
}

std::any BNGAstVisitor::visitSet_option(BNGParser::Set_optionContext* ctx) {
    const auto strings = ctx->quoted_string();
    const auto values = ctx->action_arg_value();
    for (std::size_t i = 0; i < strings.size() && i < values.size(); ++i) {
        const auto key = stripQuotes(strings[i]->getText());
        const auto value = stripQuotes(values[i]->getText());
        constexpr std::string_view definitionPrefix = "__bng3_unit_define:";
        constexpr std::string_view defaultPrefix = "__bng3_unit_default:";
        constexpr std::string_view parameterPrefix = "__bng3_unit_parameter:";
        constexpr std::string_view compartmentPrefix = "__bng3_unit_compartment:";
        constexpr std::string_view seedPrefix = "__bng3_unit_seed:";
        if (key.compare(0, definitionPrefix.size(), definitionPrefix) == 0) {
            currentModel_->defineUnit(key.substr(definitionPrefix.size()), value);
        } else if (key.compare(0, defaultPrefix.size(), defaultPrefix) == 0) {
            currentModel_->setUnitDefault(key.substr(defaultPrefix.size()), value);
        } else if (key.compare(0, parameterPrefix.size(), parameterPrefix) == 0) {
            currentModel_->setParameterUnit(key.substr(parameterPrefix.size()), value);
        } else if (key.compare(0, compartmentPrefix.size(), compartmentPrefix) == 0) {
            currentModel_->setCompartmentUnit(key.substr(compartmentPrefix.size()), value);
        } else if (key.compare(0, std::string_view(kBarrierLabelOptionPrefix).size(),
                               kBarrierLabelOptionPrefix) == 0) {
            try {
                pendingBarrierLabels_[parseStrictUnsignedIndex(
                    key.substr(std::string_view(kBarrierLabelOptionPrefix).size()))] = value;
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic barrier-pattern label annotation");
            }
        } else if (key.compare(0, std::string_view(kDrivingWorkOptionPrefix).size(),
                               kDrivingWorkOptionPrefix) == 0) {
            try {
                pendingDrivingWork_[parseStrictUnsignedIndex(
                    key.substr(std::string_view(kDrivingWorkOptionPrefix).size()))] = value;
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic driving-work annotation");
            }
        } else if (key.compare(0, kRuleMatchOnceOptionPrefix.size(),
                               kRuleMatchOnceOptionPrefix) == 0) {
            try {
                pendingRuleMatchOnce_[parseStrictUnsignedIndex(
                    key.substr(kRuleMatchOnceOptionPrefix.size()))] = value;
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic rule MatchOnce annotation");
            }
        } else if (key.compare(0, kObservableMatchOnceOptionPrefix.size(),
                               kObservableMatchOnceOptionPrefix) == 0) {
            try {
                pendingObservableMatchOnce_[parseStrictUnsignedIndex(
                    key.substr(kObservableMatchOnceOptionPrefix.size()))] = value;
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic observable MatchOnce annotation");
            }
        } else if (key.compare(0, seedPrefix.size(), seedPrefix) == 0) {
            try {
                currentModel_->setSeedUnit(
                    parseStrictUnsignedIndex(key.substr(seedPrefix.size())), value);
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic seed unit annotation");
            }
        } else {
            currentModel_->setOption(key, value);
        }
    }
    return {};
}

std::any BNGAstVisitor::visitSet_model_name(BNGParser::Set_model_nameContext* ctx) {
    currentModel_->setModelName(stripQuotes(ctx->quoted_string()->getText()));
    return {};
}

std::any BNGAstVisitor::visitParameter_def(BNGParser::Parameter_defContext* ctx) {
    const auto names = ctx->param_name();
    if (names.empty()) {
        return {};
    }
    if (ctx->expression() == nullptr) {
        throw std::runtime_error(
            "Invalid parameter declaration '" + names.back()->getText() +
            "': missing value expression");
    }

    ast::Parameter parameter(unmangleKeywordIdent(names.back()->getText()), buildExpression(ctx->expression()));
    if (const auto* unitName = currentModel_->findParameterUnit(parameter.getName())) {
        const auto parsed = currentModel_->getUnitSystem().parse(*unitName);
        if (!parsed) throw std::runtime_error("unknown parameter unit '" + *unitName + "': " + parsed.error);
        parameter.setUnit(*parsed.unit, *unitName);
    }
    currentModel_->addParameter(std::move(parameter));
    return {};
}

std::any BNGAstVisitor::visitFunction_def(BNGParser::Function_defContext* ctx) {
    if (ctx->expression() == nullptr || ctx->function_name() == nullptr) {
        return {};
    }

    currentModel_->addFunction(ast::Function(
        unmangleKeywordIdent(ctx->function_name()->getText()),
        collectParamNames(ctx->param_list()),
        buildExpression(ctx->expression())));
    return {};
}

std::any BNGAstVisitor::visitCompartment_def(BNGParser::Compartment_defContext* ctx) {
    const auto header = extractCompartmentHeader(ctx, true);
    if (!header.has_value()) {
        return {};
    }
    const std::string& compName = header->name;
    const std::string& parentName = header->parent;

    const auto expr = buildExpression(ctx->expression());
    // Volume evaluation and parameter-unit inheritance are deferred to
    // visitProg() after all parameter blocks have been visited so block order
    // (e.g. `begin compartments` before `begin parameters`) never causes
    // spurious "Unknown parameter" errors.
    currentModel_->addCompartment(ast::Compartment(
        compName,
        1.0,
        header->dimension,
        parentName));
    {
        std::map<std::string, std::string> parentOf;
        for (const auto& existing : currentModel_->getCompartments()) {
            parentOf[existing.getName()] = existing.getParent();
        }
        std::unordered_set<std::string> visited;
        std::string cursor = compName;
        while (!cursor.empty()) {
            if (!visited.insert(cursor).second) {
                throw std::runtime_error(
                    "Cyclic compartment parent hierarchy detected involving compartment '" +
                    cursor + "'");
            }
            const auto it = parentOf.find(cursor);
            if (it == parentOf.end()) {
                break;
            }
            cursor = it->second;
        }
    }
    auto& compartment = currentModel_->getCompartments().back();
    compartment.setVolumeExpression(expr);
    if (const auto* unitName = currentModel_->findCompartmentUnit(compartment.getName())) {
        const auto parsed = currentModel_->getUnitSystem().parse(*unitName);
        if (!parsed) throw std::runtime_error("unknown compartment unit '" + *unitName + "': " + parsed.error);
        compartment.setUnit(*parsed.unit, *unitName);
    }
    return {};
}

std::any BNGAstVisitor::visitMolecule_type_def(BNGParser::Molecule_type_defContext* ctx) {
    if (predeclaredMoleculeTypes_.find(ctx) != predeclaredMoleculeTypes_.end()) {
        return {};
    }
    if (ctx->molecule_def() == nullptr) {
        return {};
    }

    std::vector<ast::ComponentType> components;
    if (auto* componentList = ctx->molecule_def()->component_def_list()) {
        for (auto* component : componentList->component_def()) {
            if (component == nullptr) {
                continue;
            }
            components.push_back(ast::ComponentType {
                getComponentName(component),
                collectStateNames(component->state_list()),
            });
        }
    }

    currentModel_->addMoleculeType(ast::MoleculeType(
        getMoleculeName(ctx->molecule_def()),
        std::move(components),
        ctx->POPULATION() != nullptr));
    return {};
}

std::any BNGAstVisitor::visitSeed_species_def(BNGParser::Seed_species_defContext* ctx) {
    if (ctx->species_def() == nullptr) {
        return {};
    }

    auto graph = buildPatternGraph(
        ctx->species_def(), *currentModel_, false, /*validateExplicitBondDegree=*/true);

    std::string compartment;
    bool hasExplicitPrefix = false;
    if (ctx->seed_species_prefix() != nullptr &&
        ctx->seed_species_prefix()->species_compartment_prefix() != nullptr &&
        ctx->seed_species_prefix()->species_compartment_prefix()->STRING() != nullptr) {
        compartment = unmangleKeywordIdent(
            ctx->seed_species_prefix()->species_compartment_prefix()->STRING()->getText());
        hasExplicitPrefix = true;
    } else if (isSpeciesCompartmentPrefix(ctx->species_def())) {
        compartment = extractSpeciesCompartment(ctx->species_def());
        hasExplicitPrefix = true;
    }
    const auto& compartmentsForInference =
        (g_predeclaredCompartments != nullptr && !g_predeclaredCompartments->empty())
            ? *g_predeclaredCompartments
            : currentModel_->getCompartments();
    if (hasExplicitPrefix && !compartment.empty()) {
        std::vector<std::string> explicitMolComps;
        bool allMolsExplicit = true;
        std::size_t molCount = 0;
        for (auto it = graph.begin(); it != graph.end(); ++it) {
            const auto* node = *it;
            if (node->get_type().get_type_name() == BNGcore::BOND_NODE_TYPE.get_type_name()) {
                continue;
            }
            if (node->edges_in_begin() != node->edges_in_end()) {
                continue;
            }
            ++molCount;
            if (node->get_compartment().empty()) {
                allMolsExplicit = false;
            } else {
                explicitMolComps.push_back(node->get_compartment());
            }
        }
        if (molCount > 0 && allMolsExplicit && !explicitMolComps.empty()) {
            const bool directMatch = std::any_of(
                explicitMolComps.begin(), explicitMolComps.end(),
                [&](const std::string& mc) { return mc == compartment; });
            if (!directMatch) {
                const ast::Compartment* prefixInfo = nullptr;
                for (const auto& c : compartmentsForInference) {
                    if (c.getName() == compartment) {
                        prefixInfo = &c;
                        break;
                    }
                }
                bool validSurfaceAnchor = false;
                if (prefixInfo != nullptr && prefixInfo->getDimension() == 2) {
                    validSurfaceAnchor = true;
                    for (const auto& mc : explicitMolComps) {
                        bool adj = (mc == prefixInfo->getParent());
                        if (!adj) {
                            for (const auto& c : compartmentsForInference) {
                                if (c.getName() == mc && c.getParent() == compartment) {
                                    adj = true;
                                    break;
                                }
                            }
                        }
                        if (!adj) {
                            validSurfaceAnchor = false;
                            break;
                        }
                    }
                }
                if (!validSurfaceAnchor) {
                    throw std::runtime_error(
                        "Contradictory seed species compartment prefix '@" + compartment +
                        ":' does not match explicit molecule compartment(s)");
                }
            }
        }
    }
    if (compartment.empty()) {
        ast::SpeciesGraph tempGraph(graph);
        compartment = tempGraph.inferCompartment(compartmentsForInference);
    }
    if (compartment.empty()) {
        compartment = unmangleKeywordIdent(extractTrailingCompartment(ctx->species_def()));
    }

    ast::SeedSpecies seed(
        stripKeywordIdentPrefix(ctx->species_def()->getText()),
        ctx->expression() != nullptr ? buildExpression(ctx->expression()) : ast::Expression::number(0.0),
        ctx->seed_species_prefix() != nullptr && ctx->seed_species_prefix()->DOLLAR() != nullptr,
        std::move(compartment),
        std::move(graph));
    if (const auto* unitName = currentModel_->findSeedUnit(seedUnitIndex_)) {
        const auto parsed = currentModel_->getUnitSystem().parse(*unitName);
        if (!parsed) throw std::runtime_error("unknown seed unit '" + *unitName + "': " + parsed.error);
        seed.setUnit(*parsed.unit, *unitName);
    }
    ++seedUnitIndex_;
    currentModel_->addSeedSpecies(std::move(seed));
    return {};
}

std::any BNGAstVisitor::visitEnergy_pattern_def(BNGParser::Energy_pattern_defContext* ctx) {
    if (ctx->species_def() == nullptr || ctx->expression() == nullptr) {
        return {};
    }

    ast::SpeciesGraph sg(buildPatternGraph(ctx->species_def(), *currentModel_, false));
    if (isSpeciesCompartmentPrefix(ctx->species_def())) {
        sg.setCompartment(extractSpeciesCompartment(ctx->species_def()));
        sg.setCompartmentIsPrefix(true);
    }
    currentModel_->addEnergyPattern(ast::EnergyPattern(
        ctx->STRING() != nullptr ? unmangleKeywordIdent(ctx->STRING()->getText()) : std::string(),
        stripKeywordIdentPrefix(ctx->species_def()->getText()),
        buildExpression(ctx->expression()),
        std::move(sg)));
    return {};
}

std::any BNGAstVisitor::visitObservable_def(BNGParser::Observable_defContext* ctx) {
    if (ctx->observable_pattern_list() == nullptr || ctx->observable_name() == nullptr) {
        return {};
    }

    std::vector<std::string> patterns;
    for (auto* pattern : ctx->observable_pattern_list()->observable_pattern()) {
        patterns.push_back(stripKeywordIdentPrefix(pattern->getText()));
    }

    const std::string name = unmangleKeywordIdent(ctx->observable_name()->getText());
    const std::string type = ctx->observable_type() != nullptr
        ? unmangleKeywordIdent(ctx->observable_type()->getText())
        : "Molecules";
    if (toLower(type) == "concentration") {
        // BNG2 refuses this type ("Observable type is not valid") and so must
        // we: BNG3 never applies the compartment volume to an observable, so
        // accepting it would hand the caller a molecule count under the name of
        // a concentration, with nothing to say so.  `Molecules` is not a
        // concentration either -- it reports the raw simulation state, which
        // is a concentration under method=>"ode" and a molecule count under
        // method=>"ssa".  To get a molecule count from an ODE run, multiply
        // the `Molecules` observable by the compartment's volume; under
        // `ssa` the observable is already the count.
        throw std::runtime_error(
            "observable type 'Concentration' is not supported: BNG3 does not "
            "apply compartment volumes to observables, so no observable type "
            "yields a concentration. Use 'Molecules' and multiply by the "
            "compartment volume to get a molecule count under method=>\"ode\"; "
            "under method=>\"ssa\" 'Molecules' is already a molecule count.");
    }

    const std::size_t obsIndex = currentModel_->getObservables().size();
    std::vector<bool> patMatchOnce(patterns.size(), false);
    if (const auto moIt = pendingObservableMatchOnce_.find(obsIndex);
        moIt != pendingObservableMatchOnce_.end()) {
        std::istringstream ss(moIt->second);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            std::size_t pIdx = 0;
            try {
                pIdx = parseStrictUnsignedIndex(item);
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic observable MatchOnce annotation");
            }
            if (pIdx < patMatchOnce.size()) patMatchOnce[pIdx] = true;
        }
    }
    // For a single-pattern Molecules observable annotated with {MatchOnce},
    // counting at most once per species is mathematically identical to Species
    // group weighting across ODE, SSA, NetWriter, and NFsim.
    std::string effectiveType = type;
    if (toLower(type) == "molecules" && patterns.size() == 1 && patMatchOnce[0]) {
        effectiveType = "Species";
    }
    ast::Observable obs(name, effectiveType, std::move(patterns));
    if (std::any_of(patMatchOnce.begin(), patMatchOnce.end(), [](bool f) { return f; })) {
        obs.setPatternMatchOnce(std::move(patMatchOnce));
    }
    currentModel_->addObservable(std::move(obs));
    return {};
}

std::any BNGAstVisitor::visitReaction_rule_def(BNGParser::Reaction_rule_defContext* ctx) {
    std::vector<std::string> reactants;
    std::vector<std::string> products;
    std::vector<ast::Expression> rates;
    std::vector<std::string> modifiers;

    auto* reactantPatternsCtx = ctx->reactant_patterns();
    auto* productPatternsCtx = ctx->product_patterns();
    for (auto* intToken : reactantPatternsCtx->INT()) {
        if (intToken != nullptr && intToken->getText() != "0") {
            throw std::runtime_error(
                "Invalid integer '" + intToken->getText() +
                "' in reaction rule reactants: only '0' is allowed as the null species");
        }
    }
    for (auto* intToken : productPatternsCtx->INT()) {
        if (intToken != nullptr && intToken->getText() != "0") {
            throw std::runtime_error(
                "Invalid integer '" + intToken->getText() +
                "' in reaction rule products: only '0' is allowed as the null species");
        }
    }
    const auto reactantSpeciesDefs = reactantPatternsCtx->species_def();
    const auto productSpeciesDefs = productPatternsCtx->species_def();
    reactants.reserve(reactantSpeciesDefs.size());
    for (auto* species : reactantSpeciesDefs) {
        reactants.push_back(stripKeywordIdentPrefix(species->getText()));
    }
    products.reserve(productSpeciesDefs.size());
    for (auto* species : productSpeciesDefs) {
        products.push_back(stripKeywordIdentPrefix(species->getText()));
    }
    for (auto* rateExpr : ctx->rate_law()->rate_law_expr()) {
        // rate_law_expr has the same structure as expression but without MOD operator
        // Drill down to the primary_expr which contains function_call, observable_ref, literal, etc.
        rates.push_back(buildRateLawExpression(rateExpr));
    }
    const auto ruleModifiers = ctx->rule_modifiers();
    for (auto* modifier : ruleModifiers) {
        // Delay metadata has dedicated fields; keeping it in the generic
        // modifier list makes filter parsing treat expressions such as
        // `sqrt(tau)+1` as malformed reaction filters.
        if (modifier->DELAY() == nullptr && modifier->NONCONSUMING() == nullptr) {
            modifiers.push_back(modifier->getText());
        }
    }

    // A unidirectional arrow carries one rate law.  A second law on `->` was
    // previously accepted and then silently discarded, because the reverse
    // direction is only ever built for a bidirectional rule: `A -> B ka, kb`
    // ran as `A -> B ka`, so a two-state phosphorylation pair equilibrated
    // nowhere and the substrate drained to the product.  BNG2 refuses this
    // spelling ("Unidirection reaction may have only one rate law"), and the
    // same diagnostic already guards population mapping rules.  Fail closed.
    const bool bidirectional = ctx->reaction_sign()->BI_REACTION_SIGN() != nullptr;
    if (!bidirectional && rates.size() > 1) {
        throw std::runtime_error("Unidirection reaction may have only one rate law");
    }

    std::optional<ast::Expression> delayExpression;
    bool nonConsuming = false;
    bool sawNonConsuming = false;
    for (auto* modifier : ruleModifiers) {
        if (modifier->DELAY() != nullptr) {
            if (delayExpression) throw std::runtime_error("A reaction rule may have only one delay modifier");
            delayExpression = buildExpression(modifier->expression());
        }
        if (modifier->NONCONSUMING() != nullptr) {
            if (sawNonConsuming) throw std::runtime_error("A reaction rule may have only one NonConsuming modifier");
            sawNonConsuming = true;
            nonConsuming = true;
        }
    }
    if (nonConsuming && !delayExpression) {
        throw std::runtime_error("NonConsuming is valid only with delay=<expr>");
    }
    if (delayExpression && bidirectional) {
        throw std::runtime_error("Delayed reversible rules are unsupported; write two unidirectional rules");
    }

    // Check if any molecule in reactant/product patterns has a scope prefix (%x::)
    const auto speciesHasScopePrefix = [](BNGParser::Species_defContext* speciesDef) -> bool {
        if (speciesDef == nullptr) return false;
        for (auto* child : speciesDef->children) {
            if (child == nullptr || child->getTreeType() != antlr4::tree::ParseTreeType::RULE) continue;
            auto* ruleChild = static_cast<antlr4::ParserRuleContext*>(child);
            if (ruleChild->getRuleIndex() != BNGParser::RuleMolecule_pattern) continue;
            for (auto* mChild : ruleChild->children) {
                if (mChild != nullptr && mChild->getTreeType() == antlr4::tree::ParseTreeType::RULE &&
                    static_cast<antlr4::ParserRuleContext*>(mChild)->getRuleIndex() == BNGParser::RuleScope_prefix) {
                    return true;
                }
            }
        }
        return false;
    };
    bool hasScopePrefix = false;
    for (auto* speciesDef : reactantSpeciesDefs) {
        if (speciesHasScopePrefix(speciesDef)) {
            hasScopePrefix = true;
            break;
        }
    }
    if (!hasScopePrefix) {
        for (auto* speciesDef : productSpeciesDefs) {
            if (speciesHasScopePrefix(speciesDef)) {
                hasScopePrefix = true;
                break;
            }
        }
    }

    const std::size_t ruleIndex = currentModel_->getReactionRules().size();
    std::vector<ast::SpeciesGraph> reactantPatterns;
    reactantPatterns.reserve(reactantSpeciesDefs.size());
    for (auto* species : reactantSpeciesDefs) {
        auto sg = ast::SpeciesGraph(buildPatternGraph(species, *currentModel_, false));
        sg.setCompartment(extractSpeciesCompartment(species));
        sg.setCompartmentIsPrefix(isSpeciesCompartmentPrefix(species));
        reactantPatterns.emplace_back(std::move(sg));
    }
    std::vector<ast::SpeciesGraph> productPatterns;
    productPatterns.reserve(productSpeciesDefs.size());
    for (auto* species : productSpeciesDefs) {
        auto sg = ast::SpeciesGraph(buildPatternGraph(species, *currentModel_, false));
        sg.setCompartment(extractSpeciesCompartment(species));
        sg.setCompartmentIsPrefix(isSpeciesCompartmentPrefix(species));
        productPatterns.emplace_back(std::move(sg));
    }
    if (const auto moIt = pendingRuleMatchOnce_.find(ruleIndex);
        moIt != pendingRuleMatchOnce_.end()) {
        std::istringstream ss(moIt->second);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            if (item.size() < 2 || (item[0] != 'R' && item[0] != 'P')) {
                throw std::runtime_error("invalid synthetic rule MatchOnce annotation");
            }
            const char side = item[0];
            std::size_t idx = 0;
            try {
                idx = parseStrictUnsignedIndex(item.substr(1));
            } catch (const std::exception&) {
                throw std::runtime_error("invalid synthetic rule MatchOnce annotation");
            }
            if (side == 'R' && idx < reactantPatterns.size()) {
                reactantPatterns[idx].setMatchOnce(true);
            } else if (side == 'P' && idx < productPatterns.size()) {
                productPatterns[idx].setMatchOnce(true);
            }
        }
        // Preserve rule-level "MatchOnce" modifier ONLY when every reactant of
        // a unidirectional rule carries {MatchOnce}, maintaining compatibility
        // with legacy XmlWriter/NFcore tests without smearing MatchOnce onto
        // unannotated partner reactants or the reverse direction of <-> rules.
        if (!bidirectional && !reactantPatterns.empty() &&
            std::all_of(reactantPatterns.begin(), reactantPatterns.end(),
                        [](const ast::SpeciesGraph& sg) { return sg.isMatchOnce(); })) {
            const bool alreadyHas = std::any_of(
                modifiers.begin(), modifiers.end(),
                [](const std::string& m) { return toLower(m) == "matchonce"; });
            if (!alreadyHas) {
                modifiers.push_back("MatchOnce");
            }
        }
    }

    ast::ReactionRule rule(
        "R" + std::to_string(ruleIndex + 1),
        ctx->label_def() != nullptr ? stripKeywordIdentPrefix(ctx->label_def()->getText()) : std::string(),
        std::move(reactants),
        std::move(products),
        std::move(rates),
        std::move(modifiers),
        bidirectional,
        std::move(reactantPatterns),
        std::move(productPatterns));
    if (delayExpression) rule.setDelay(*delayExpression, nonConsuming);
    rule.validateSynthesizedProducts(currentModel_->getMoleculeTypes());
    currentModel_->addReactionRule(std::move(rule));
    if (hasScopePrefix) {
        auto& rules = currentModel_->getReactionRules();
        if (!rules.empty()) {
            rules.back().setHasScopePrefix(true);
        }
    }
    return {};
}

void BNGAstVisitor::addAction(const std::string& name, BNGParser::Action_argsContext* args) {
    const std::string normalizedName = (name == "simulate_ps") ? "simulate_pla" : name;
    currentModel_->addAction(buildActionFromArgs(normalizedName, args));
}

std::any BNGAstVisitor::visitGenerate_network_cmd(BNGParser::Generate_network_cmdContext* ctx) {
    addAction("generate_network", ctx->action_args());
    return {};
}

std::any BNGAstVisitor::visitSimulate_cmd(BNGParser::Simulate_cmdContext* ctx) {
    std::string name = toLower(ctx->children.front()->getText());
    if (name == "simulate_ps") name = "simulate_pla";
    addAction(name, ctx->action_args());
    return {};
}

std::any BNGAstVisitor::visitWrite_cmd(BNGParser::Write_cmdContext* ctx) {
    addAction(toLower(ctx->children.front()->getText()), ctx->action_args());
    return {};
}

std::any BNGAstVisitor::visitSet_cmd(BNGParser::Set_cmdContext* ctx) {
    ast::Action action;
    action.name = toLower(ctx->children.front()->getText());
    action.arguments["target"] = stripQuotes(ctx->quoted_string()->getText());
    action.arguments["value"] = stripKeywordIdentPrefix(ctx->action_arg_value()->getText());
    currentModel_->addAction(std::move(action));
    return {};
}

std::any BNGAstVisitor::visitOther_action_cmd(BNGParser::Other_action_cmdContext* ctx) {
    const std::string actionName =
        toLower(unmangleKeywordIdent(ctx->children.front()->getText()));
    if (ctx->action_args() != nullptr) {
        addAction(actionName, ctx->action_args());
    } else {
        ast::Action action;
        action.name = actionName;
        if (ctx->action_arg_value() != nullptr) {
            action.arguments["value"] = stripKeywordIdentPrefix(ctx->action_arg_value()->getText());
        }
        currentModel_->addAction(std::move(action));
    }
    return {};
}

std::any BNGAstVisitor::visitSimulate_protocol_cmd(BNGParser::Simulate_protocol_cmdContext* ctx) {
    addAction("simulate_protocol", ctx->action_args());
    return {};
}

std::any BNGAstVisitor::visitProtocol_block(BNGParser::Protocol_blockContext* ctx) {
    for (auto* actionCmd : ctx->action_command()) {
        dispatchSubtree(actionCmd);
        // Move the last added action from actions_ to simulationProtocol_
        auto& actions = currentModel_->getActions();
        if (!actions.empty()) {
            currentModel_->addProtocolAction(std::move(actions.back()));
            actions.pop_back();
        }
    }
    return {};
}

std::any BNGAstVisitor::visitPopulation_map_def(BNGParser::Population_map_defContext* ctx) {
    if (ctx->species_def() == nullptr) return {};

    ast::PopulationMap pm;
    const auto strings = ctx->STRING();
    if (strings.size() >= 2) {
        pm.label = unmangleKeywordIdent(strings[0]->getText());
        pm.populationName = unmangleKeywordIdent(strings[1]->getText());
    } else if (strings.size() == 1) {
        pm.populationName = unmangleKeywordIdent(strings[0]->getText());
    }
    pm.populationFunction = pm.populationName; // compatibility alias
    pm.patternText = stripKeywordIdentPrefix(ctx->species_def()->getText());

    if (ctx->param_list() != nullptr) {
        for (auto* token : ctx->param_list()->STRING()) {
            const std::string text = token->getText();
            if (text.compare(0, kPopulationRateToken.size(), kPopulationRateToken) == 0) {
                pm.rateText = hexDecode(text.substr(kPopulationRateToken.size()));
                constexpr std::string_view modifier = "TotalRate";
                if (pm.rateText.size() > modifier.size()) {
                    const auto start = pm.rateText.size() - modifier.size();
                    if (pm.rateText.compare(start, modifier.size(), modifier) == 0 &&
                        std::isspace(static_cast<unsigned char>(pm.rateText[start - 1]))) {
                        pm.rateText = trimCopy(pm.rateText.substr(0, start));
                        pm.totalRate = true;
                    }
                }
                pm.rateExpression = parseExpressionImpl(pm.rateText);
                pm.hasExplicitRate = true;
            } else {
                pm.populationArgs.push_back(unmangleKeywordIdent(text));
            }
        }
    }
    pm.functionArgs = pm.populationArgs; // compatibility alias
    currentModel_->addPopulationMap(std::move(pm));
    return {};
}

void BNGAstVisitor::finalizeThermodynamicMetadata() {
    std::unordered_set<std::string> declaredUserCallables;
    for (const auto& fn : currentModel_->getFunctions()) {
        declaredUserCallables.insert(fn.getName());
    }
    for (const auto& obs : currentModel_->getObservables()) {
        declaredUserCallables.insert(obs.getName());
    }
    DeclaredUserCallablesGuard callablesGuard(declaredUserCallables);
    // The lowering itself lives in ThermoModelFinalize so it can be exercised
    // without the generated parser; only expression parsing is supplied here.
    const bool rewritten = ::bng::parser::finalizeThermodynamicMetadata(
        *currentModel_, pendingBarrierLabels_, pendingDrivingWork_,
        [](const std::string& text) { return parseExpressionImpl(text); });
    (void)rewritten;
    pendingBarrierLabels_.clear();
    pendingDrivingWork_.clear();

    // Rule modifiers are parsed before the event block may be visited. A
    // parameter referenced by a delay must remain constant during the run,
    // including through aliases that an event can assign later.
    std::unordered_set<std::string> eventTargets;
    for (const auto& event : currentModel_->getEvents()) {
        for (const auto& assignment : event.assignments) eventTargets.insert(assignment.target);
    }
    const auto& parameters = currentModel_->getParameters();
    const auto rejectEventAssignedDelayDependencies = [&](const ast::Expression& delay) {
        const auto directDependencies = delay.getDependencies();
        std::unordered_set<std::string> dependencies(directDependencies.begin(),
                                                     directDependencies.end());
        std::vector<std::string> pending(dependencies.begin(), dependencies.end());
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto& name = pending[i];
            if (eventTargets.count(name) != 0) {
                throw std::runtime_error(
                    "Delay duration depends on event-assigned parameter '" + name + "'");
            }
            if (!parameters.contains(name)) continue;
            for (const auto& dependency : parameters.get(name).getExpression().getDependencies()) {
                if (dependencies.insert(dependency).second) pending.push_back(dependency);
            }
        }
    };
    for (const auto& rule : currentModel_->getReactionRules()) {
        if (rule.getDelayExpression()) {
            rejectEventAssignedDelayDependencies(*rule.getDelayExpression());
        }
        for (const auto& rate : rule.getRates()) {
            std::function<void(const ast::Expression&)> visit;
            visit = [&](const ast::Expression& expression) {
                if (expression.kind() == ast::ExpressionKind::Function &&
                    expression.name() == "delay" && expression.args().size() == 2) {
                    rejectEventAssignedDelayDependencies(expression.args()[1]);
                }
                for (const auto& child : expression.args()) visit(child);
            };
            visit(rate);
        }
    }
    for (const auto& function : currentModel_->getFunctions()) {
        std::function<void(const ast::Expression&)> visit;
        visit = [&](const ast::Expression& expression) {
            if (expression.kind() == ast::ExpressionKind::Function &&
                expression.name() == "delay" && expression.args().size() == 2) {
                rejectEventAssignedDelayDependencies(expression.args()[1]);
            }
            for (const auto& child : expression.args()) visit(child);
        };
        visit(function.getExpression());
    }
}

namespace {

void captureParameterComments(const std::string& source, ast::Model& model) {
    if (source.find('#') == std::string::npos) return;
    bool inParameters = false;
    std::size_t lineStart = 0;
    while (lineStart <= source.size()) {
        const auto lineEnd = source.find('\n', lineStart);
        const auto lineLen = lineEnd == std::string::npos ? source.size() - lineStart : lineEnd - lineStart;
        const std::string_view line(source.data() + lineStart, lineLen);
        const auto commentStart = findUnquotedComment(line);
        const std::string_view rawCode = commentStart == std::string_view::npos ? line : line.substr(0, commentStart);
        std::string_view w1, w2;
        extractFirstTwoWords(rawCode, w1, w2);
        if (asciiEqualsLower(w1, "begin") && asciiEqualsLower(w2, "parameters")) {
            const auto afterW2 = static_cast<std::size_t>((w2.data() + w2.size()) - rawCode.data());
            if (rawCode.find_first_not_of(" \t\r", afterW2) == std::string_view::npos) {
                inParameters = true;
                if (lineEnd == std::string::npos) break;
                lineStart = lineEnd + 1;
                continue;
            }
        } else if (asciiEqualsLower(w1, "end") && asciiEqualsLower(w2, "parameters")) {
            const auto afterW2 = static_cast<std::size_t>((w2.data() + w2.size()) - rawCode.data());
            if (rawCode.find_first_not_of(" \t\r", afterW2) == std::string_view::npos) {
                inParameters = false;
                if (lineEnd == std::string::npos) break;
                lineStart = lineEnd + 1;
                continue;
            }
        }
        if (inParameters && commentStart != std::string_view::npos && !w1.empty()) {
            std::string_view nameView = w1;
            const bool isLabelOrIndex =
                w1.back() == ':' ||
                std::all_of(w1.begin(), w1.end(), [](unsigned char c) {
                    return std::isdigit(c) != 0;
                });
            if (isLabelOrIndex) {
                nameView = w2;
            }
            if (!nameView.empty()) {
                const std::string name(nameView);
                if (model.getParameters().contains(name)) {
                    const auto comment = trimCopy(std::string(line.substr(commentStart)));
                    if (!comment.empty()) model.setParameterComment(name, comment);
                }
            }
        }
        if (lineEnd == std::string::npos) break;
        lineStart = lineEnd + 1;
    }
}

} // namespace

BNGSyntaxError::BNGSyntaxError(std::size_t errorCount, std::string sourceName)
    : std::runtime_error("BNGL syntax errors in " + sourceName + ": " +
                         std::to_string(errorCount) + " error(s)"),
      errorCount_(errorCount),
      sourceName_(std::move(sourceName)) {}

// SCRATCH INSTRUMENTATION (parse-hot lane): stage timing, enabled only when
// BNG3_PARSE_TIMING=1; removed from the final diff.
namespace {
struct StageTimer {
    bool on;
    std::chrono::steady_clock::time_point t0;
    explicit StageTimer(bool enabled)
        : on(enabled), t0(std::chrono::steady_clock::now()) {}
    double lap(const char* name) {
        if (!on) return 0.0;
        const auto now = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(now - t0).count();
        t0 = now;
        std::fprintf(stderr, "BNG3_PARSE_TIMING %s %.3f ms\n", name, ms);
        return ms;
    }
};
bool timingEnabled() {
    static const bool on = [] {
        const char* v = std::getenv("BNG3_PARSE_TIMING");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
} // namespace

std::unique_ptr<ast::Model> parseModelSource(const std::string& sourceText,
                                             const std::string& sourceName) {
    StageTimer timer(timingEnabled());
    const std::string normalized = normalizeBNGLSource(sourceText);
    validateNestingDepth(normalized);
    timer.lap("normalize");
    antlr4::ANTLRInputStream input(normalized);
    BNGLexer lexer(&input);
    LexerErrorFlag lexerErrors;
    lexer.addErrorListener(&lexerErrors);
    antlr4::CommonTokenStream tokens(&lexer);
    if (timingEnabled()) tokens.fill();
    timer.lap("antlr_lex_only");
    BNGParser parser(&tokens);
    BNGParser::ProgContext* tree = nullptr;
    auto* interp = parser.getInterpreter<antlr4::atn::ParserATNSimulator>();
    if (interp != nullptr && !lexerErrors.hadError()) {
        auto savedStrategy = parser.getErrorHandler();
        parser.removeErrorListeners();
        parser.setErrorHandler(std::make_shared<antlr4::BailErrorStrategy>());
        interp->setPredictionMode(antlr4::atn::PredictionMode::SLL);
        try {
            tree = parser.prog();
        } catch (const antlr4::ParseCancellationException&) {
            tree = nullptr;
        }
        const auto* sllCur = parser.getCurrentToken();
        if (tree == nullptr || lexerErrors.hadError() ||
            parser.getNumberOfSyntaxErrors() != 0 ||
            sllCur == nullptr || sllCur->getType() != antlr4::Token::EOF) {
            tokens.reset();
            parser.reset();
            parser.addErrorListener(&antlr4::ConsoleErrorListener::INSTANCE);
            parser.setErrorHandler(std::move(savedStrategy));
            interp->setPredictionMode(antlr4::atn::PredictionMode::LL);
            tree = parser.prog();
        }
    } else {
        tree = parser.prog();
    }
    timer.lap("antlr_parse_only");
    const std::size_t totalSyntaxErrors =
        lexerErrors.errorCount() + static_cast<std::size_t>(parser.getNumberOfSyntaxErrors());
    if (totalSyntaxErrors != 0) {
        throw BNGSyntaxError(totalSyntaxErrors, sourceName);
    }

    BNGAstVisitor visitor;
    visitor.visitProg(tree);
    timer.lap("visitor");
    // Post-visit lowering of the synthetic `begin barrier patterns` /
    // `driven_by()` metadata. Omitting it here is not a simplification: the
    // barrier stays in the rule list and the driving work never reaches the
    // model, with no diagnostic.
    visitor.finalizeThermodynamicMetadata();
    auto model = visitor.takeModel();
    if (!sourceName.empty() && sourceName != "<string>") {
        model->setSourcePath(sourceName);
    }
    timer.lap("finalize");
    captureParameterComments(normalizeToValidUtf8(sourceText), *model);
    timer.lap("param_comments");
    return model;
}

std::string normalizeSpeciesPatternForParser(std::string_view patternText) {
    std::string out;
    out.reserve(patternText.size() + 16);
    int parenDepth = 0;
    int braceDepth = 0;
    std::size_t i = 0;
    while (i < patternText.size()) {
        const char ch = patternText[i];
        if (ch == '(') {
            ++parenDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == ')') {
            if (parenDepth > 0) --parenDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '{') {
            ++braceDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '}') {
            if (braceDepth > 0) --braceDepth;
            out.push_back(ch);
            ++i;
            continue;
        }
        if (ch == '@' && i + 1 < patternText.size() && isIdentStart(patternText[i + 1])) {
            out.push_back('@');
            std::size_t j = i + 2;
            while (j < patternText.size() && isIdentChar(patternText[j])) ++j;
            const std::string_view ident = patternText.substr(i + 1, j - (i + 1));
            if (ident.rfind(kKeywordIdentPrefix, 0) != 0 && !tokenizesAsPlainString(ident)) {
                out.append(kKeywordIdentPrefix);
            }
            out.append(ident);
            i = j;
            continue;
        }
        if (parenDepth == 0 && braceDepth == 0 && isIdentStart(ch) &&
            (i == 0 || !isIdentChar(patternText[i - 1]))) {
            const char prev = (i > 0) ? patternText[i - 1] : '\0';
            std::size_t j = i + 1;
            while (j < patternText.size() && isIdentChar(patternText[j])) ++j;
            const std::string_view ident = patternText.substr(i, j - i);
            const bool isLabel = (j < patternText.size() && patternText[j] == ':');
            if (!isLabel && prev != '@' && prev != '~' && prev != '!' && prev != '%' &&
                ident.rfind(kKeywordIdentPrefix, 0) != 0 && !tokenizesAsPlainString(ident)) {
                out.append(kKeywordIdentPrefix);
            }
            out.append(ident);
            i = j;
            continue;
        }
        out.push_back(ch);
        ++i;
    }
    return out;
}

std::string unmangleKeywordIdentifier(std::string name) {
    return unmangleKeywordIdent(std::move(name));
}

std::string stripKeywordIdentifierPrefix(const std::string& text) {
    return stripKeywordIdentPrefix(text);
}

std::unique_ptr<ast::Model> parseModel(const std::string& sourceText) {
    try {
        return parseModelSource(sourceText, "<string>");
    } catch (const BNGSyntaxError&) {
        throw std::runtime_error("Cannot build model from source with syntax errors");
    }
}

std::unique_ptr<ast::Model> parseModelFromFile(const std::string& filePath) {
    std::ifstream inputStream(filePath);
    if (!inputStream) {
        throw std::runtime_error("Could not open BNGL file: " + filePath);
    }
    std::string content((std::istreambuf_iterator<char>(inputStream)),
                         std::istreambuf_iterator<char>());
    try {
        return parseModelSource(content, filePath);
    } catch (const BNGSyntaxError&) {
        throw std::runtime_error("Cannot build model from source with syntax errors");
    }
}

ast::Expression parseExpression(const std::string& exprText) {
    return parseExpressionImpl(exprText);
}

std::vector<std::pair<std::string, std::string>> parseNestedHashEntries(
    const std::string& sourceText) {
    validateNestingDepth(sourceText);
    antlr4::ANTLRInputStream input(sourceText);
    BNGLexer lexer(&input);
    LexerErrorFlag lexerErrors;
    lexer.removeErrorListeners();
    lexer.addErrorListener(&lexerErrors);
    antlr4::CommonTokenStream tokens(&lexer);
    tokens.fill();
    BNGParser parser(&tokens);

    auto* value = parser.action_arg_value();
    if (lexerErrors.hadError() || parser.getNumberOfSyntaxErrors() != 0 || value == nullptr ||
        value->LBRACKET() == nullptr || value->RBRACKET() == nullptr ||
        parser.getCurrentToken() == nullptr ||
        parser.getCurrentToken()->getType() != antlr4::Token::EOF) {
        throw std::runtime_error("Failed to parse nested action map: " + sourceText);
    }

    std::vector<std::pair<std::string, std::string>> entries;
    auto* hash = value->nested_hash_list();
    if (hash == nullptr) {
        return entries;
    }

    entries.reserve(hash->nested_hash_item().size());
    for (auto* item : hash->nested_hash_item()) {
        std::string key;
        if (item->STRING() != nullptr) {
            key = unmangleKeywordIdent(item->STRING()->getText());
        } else if (item->quoted_string() != nullptr) {
            key = item->quoted_string()->getText();
        } else if (item->arg_name() != nullptr) {
            key = unmangleKeywordIdent(item->arg_name()->getText());
        } else {
            throw std::runtime_error("Failed to parse nested action map key: " + sourceText);
        }
        entries.emplace_back(key, item->action_arg_value()->getText());
    }
    return entries;
}

} // namespace bng::parser
