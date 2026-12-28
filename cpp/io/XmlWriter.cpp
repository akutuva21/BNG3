#include "compile/Capabilities.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "XmlWriter.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/DelayedSemanticsGuard.hpp"

#include "compile/energy/BarrierCompiler.hpp"
#include "compile/CompiledRule.hpp"
#include "compile/SymbolTable.hpp"
#include "core/PatternMatching.hpp"
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <deque>
#include <map>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace bng::io {

std::string XmlWriter::escapeXml(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    for (char c : text) {
        switch (c) {
            case '&': result += "&amp;"; break;
            case '<': result += "&lt;"; break;
            case '>': result += "&gt;"; break;
            case '"': result += "&quot;"; break;
            case '\'': result += "&apos;"; break;
            default: result += c; break;
        }
    }
    return result;
}

// Parse a BNGL pattern string into structured molecule/component/bond data
// for XML serialization. This is a lightweight parser that handles:
//   Mol(comp1~state!bond,comp2~state)
//   Mol1(c!1).Mol2(c!1)
//   @Compartment::Mol(c)
namespace {

struct ParsedComponent {
    std::string name;
    std::string state;         // empty if no state
    std::string label;         // empty if no label
    std::vector<int> bonds;    // bond indices, -1 for ?, -2 for +
    std::string compartment;
};

struct ParsedMolecule {
    std::string name;
    std::string compartment;   // per-molecule compartment
    std::string label;
    std::vector<ParsedComponent> components;
};

struct ParsedBond {
    int id;
    int mol1, comp1;  // indices into molecule/component arrays
    int mol2, comp2;
};

struct ParsedPattern {
    std::string compartment;  // species-level compartment
    std::string scopeLabel;   // leading %x: / %x:: species-graph label
    std::vector<ParsedMolecule> molecules;
    std::vector<ParsedBond> bonds;
};

struct ParsedReactionFilter {
    bool include = false;
    bool products = false;
    std::size_t patternIndex = 0;
    std::vector<std::string> patterns;
};

bool isReactantCountReference(const std::string& name) {
    return name.size() == 10 && name.compare(0, 9, "reactant_") == 0 &&
           name.back() >= '1' && name.back() <= '9';
}

std::string trimText(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

// Split a trailing observable quantifier (R==1, EGFR>20) from a pattern
// string. BNG2 stores the quantifier on the pattern and serializes it as
// relation/quantity attributes on <Pattern>, leaving the molecule name bare.
bool stripPatternQuantifier(std::string& text, std::string& relation,
                            std::string& quantity) {
    static const std::regex quantifier(R"((==|<=|>=|=|<|>)(\d+)\s*$)");
    std::smatch match;
    if (!std::regex_search(text, match, quantifier)) return false;
    const std::size_t relationPos =
        static_cast<std::size_t>(match.position(1));
    // Reject `!=`: the `=` of a not-equal test is not a quantifier.
    if (relationPos > 0 && text[relationPos - 1] == '!') return false;
    // The quantifier must sit outside any parentheses.
    int depth = 0;
    for (std::size_t i = 0; i < relationPos; ++i) {
        if (text[i] == '(') ++depth;
        else if (text[i] == ')') --depth;
    }
    if (depth != 0) return false;
    relation = match[1].str();
    if (relation == "=") relation = "==";
    quantity = match[2].str();
    text.erase(static_cast<std::size_t>(match.position(0)));
    const auto last = text.find_last_not_of(" \t\r\n");
    text.erase(last == std::string::npos ? 0 : last + 1);
    return true;
}

std::vector<std::string> splitTopLevelComma(const std::string& text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    int parentheses = 0;
    int brackets = 0;
    int braces = 0;
    char quote = '\0';
    bool escaped = false;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char c = text[index];
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == quote) {
                quote = '\0';
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            continue;
        }
        if (c == '(') ++parentheses;
        else if (c == ')') --parentheses;
        else if (c == '[') ++brackets;
        else if (c == ']') --brackets;
        else if (c == '{') ++braces;
        else if (c == '}') --braces;
        else if (c == ',' && parentheses == 0 && brackets == 0 && braces == 0) {
            parts.push_back(trimText(text.substr(start, index - start)));
            start = index + 1;
        }
    }
    parts.push_back(trimText(text.substr(start)));
    return parts;
}

bool isReactionFilterModifier(const std::string& modifier) {
    const auto open = modifier.find('(');
    const auto name = trimText(
        modifier.substr(0, open == std::string::npos ? modifier.size() : open));
    std::string lowerName = name;
    std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lowerName == "include_reactants" || lowerName == "exclude_reactants" ||
           lowerName == "include_products" || lowerName == "exclude_products";
}

bool parseReactionFilterModifier(const std::string& modifier,
                                 ParsedReactionFilter& result,
                                 std::string& diagnostic) {
    const auto open = modifier.find('(');
    const auto close = modifier.rfind(')');
    if (open == std::string::npos || close <= open || close != modifier.size() - 1) {
        diagnostic = "malformed reaction filter modifier '" + modifier + "'";
        return false;
    }

    std::string name = trimText(modifier.substr(0, open));
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (name != "include_reactants" && name != "exclude_reactants" &&
        name != "include_products" && name != "exclude_products") {
        diagnostic = "unknown reaction filter modifier '" + modifier + "'";
        return false;
    }
    result.include = name.rfind("include_", 0) == 0;
    result.products = name.rfind("include_products", 0) == 0 ||
                      name.rfind("exclude_products", 0) == 0;

    const auto parts = splitTopLevelComma(
        modifier.substr(open + 1, close - open - 1));
    if (parts.size() < 2 || parts.front().empty()) {
        diagnostic = "reaction filter modifier needs a pattern index and pattern: '" +
                     modifier + "'";
        return false;
    }
    try {
        if (!std::all_of(parts.front().begin(), parts.front().end(), [](unsigned char c) {
                return std::isdigit(c) != 0;
            })) {
            diagnostic = "reaction filter index must be a positive integer: '" +
                         modifier + "'";
            return false;
        }
        std::size_t consumed = 0;
        const auto rawIndex = std::stoull(parts.front(), &consumed);
        if (consumed != parts.front().size() || rawIndex == 0 ||
            rawIndex > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
            diagnostic = "reaction filter index must be a positive integer: '" +
                         modifier + "'";
            return false;
        }
        result.patternIndex = static_cast<std::size_t>(rawIndex - 1);
    } catch (const std::exception&) {
        diagnostic = "reaction filter index must be a positive integer: '" +
                     modifier + "'";
        return false;
    }

    result.patterns.clear();
    for (std::size_t index = 1; index < parts.size(); ++index) {
        if (parts[index].empty()) {
            diagnostic = "reaction filter contains an empty pattern: '" + modifier + "'";
            return false;
        }
        result.patterns.push_back(parts[index]);
    }
    return true;
}

// Minimal BNGL pattern parser
ParsedPattern parsePattern(const std::string& text) {
    ParsedPattern pattern;
    std::string input = text;
    bool hadLeadingCompartmentPrefix = false;

    // Strip a leading compartment prefix. BNGL source spells this either with
    // the legacy double-colon '@Comp::M()' or the source single-colon
    // '@Comp:M()'. Find the first ':' right after @Comp so a later '%x::'
    // molecule scope is never mistaken for the compartment delimiter.
    if (!input.empty() && input[0] == '@') {
        const auto colonPos = input.find(':');
        if (colonPos != std::string::npos && colonPos > 1) {
            const std::string candidate = input.substr(1, colonPos - 1);
            const bool plausible = std::all_of(
                candidate.begin(), candidate.end(),
                [](unsigned char ch) {
                    return std::isalnum(ch) || ch == '_';
                });
            if (plausible) {
                const std::size_t separatorLength =
                    (colonPos + 1 < input.size() && input[colonPos + 1] == ':') ? 2 : 1;
                pattern.compartment = candidate;
                input = input.substr(colonPos + separatorLength);
                hadLeadingCompartmentPrefix = true;
            }
        }
    }

    // Keep recognized leading %label: / %label:: scope labels on ParsedPattern
    // (including after a leading @COMP: compartment prefix) so XML places them
    // on ReactantPattern or ProductPattern rather than on the first molecule.
    (void)hadLeadingCompartmentPrefix;
    const auto leading = input.find_first_not_of(" \t\r\n");
    if (leading != std::string::npos && input[leading] == '%') {
        std::size_t labelEnd = leading + 1;
        if (labelEnd < input.size() &&
            (std::isalpha(static_cast<unsigned char>(input[labelEnd])) ||
             input[labelEnd] == '_')) {
            ++labelEnd;
            while (labelEnd < input.size() &&
                   (std::isalnum(static_cast<unsigned char>(input[labelEnd])) ||
                    input[labelEnd] == '_')) {
                ++labelEnd;
            }
            const bool doubleColon = labelEnd + 1 < input.size() &&
                                     input[labelEnd + 1] == ':';
            if (labelEnd < input.size() && input[labelEnd] == ':') {
                const auto colonEnd = labelEnd + (doubleColon ? 2 : 1);
                pattern.scopeLabel = input.substr(leading + 1, labelEnd - leading - 1);
                input.erase(leading, colonEnd - leading);
            }
        }
    }

    // Track bond endpoints: bondToken -> list of (molIdx, compIdx)
    struct RawBondEndpoint {
        int molIdx = 0;
        int compIdx = 0;
        std::size_t bondPos = 0;
        std::string token;
    };
    std::vector<RawBondEndpoint> rawBondEndpoints;
    std::map<int, std::vector<std::pair<int, int>>> bondEndpoints;

    // Split by '.' at top level (not inside parentheses)
    std::vector<std::string> molStrings;
    int depth = 0;
    std::string current;
    for (char c : input) {
        if (c == '(') depth++;
        else if (c == ')') depth--;

        if (c == '.' && depth == 0) {
            if (!current.empty()) molStrings.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    if (!current.empty()) molStrings.push_back(current);

    for (const auto& molStr : molStrings) {
        ParsedMolecule mol;

        // Check for per-molecule compartment: @Comp before the name
        std::string remaining = molStr;

        // Parse molecule name and optional compartment
        auto parenPos = remaining.find('(');
        std::string namepart = (parenPos != std::string::npos)
            ? remaining.substr(0, parenPos) : remaining;

        // Preserve legacy molecule-local %scope::Molecule(...) spellings in
        // non-leading molecule positions. A leading scope was already
        // promoted to ParsedPattern::scopeLabel above.
        const auto percentPos = namepart.find('%');
        if (percentPos != std::string::npos) {
            const auto scopePos = namepart.find("::", percentPos + 1);
            if (scopePos != std::string::npos && scopePos > percentPos + 1) {
                mol.label = namepart.substr(percentPos + 1, scopePos - percentPos - 1);
                namepart = namepart.substr(0, percentPos) +
                           namepart.substr(scopePos + 2);
            }
        }

        // Check for @compartment suffix on molecule name
        auto atPos = namepart.find('@');
        if (atPos != std::string::npos) {
            mol.name = namepart.substr(0, atPos);
            mol.compartment = namepart.substr(atPos + 1);
        } else {
            mol.name = namepart;
        }

        // Strip $ prefix for constant species
        if (!mol.name.empty() && mol.name[0] == '$') {
            mol.name = mol.name.substr(1);
        }

        // Check for legacy suffix molecule labels such as A%scope.
        auto pctPos = mol.name.find('%');
        if (pctPos != std::string::npos) {
            mol.label = mol.name.substr(pctPos + 1);
            mol.name = mol.name.substr(0, pctPos);
        }

        // Parse components inside parentheses
        if (parenPos != std::string::npos) {
            auto closePos = remaining.rfind(')');
            if (closePos != std::string::npos && closePos > parenPos) {
                std::string compStr = remaining.substr(parenPos + 1, closePos - parenPos - 1);

                // Split components by ','
                std::vector<std::string> compParts;
                std::string part;
                for (char c : compStr) {
                    if (c == ',') {
                        if (!part.empty()) compParts.push_back(part);
                        part.clear();
                    } else {
                        part += c;
                    }
                }
                if (!part.empty()) compParts.push_back(part);

                for (const auto& cp : compParts) {
                    ParsedComponent comp;

                    std::string rem = cp;
                    // Parse bonds (!) - can have multiple
                    while (true) {
                        auto bangPos = rem.find('!');
                        if (bangPos == std::string::npos) break;

                        std::string beforeBang = rem.substr(0, bangPos);
                        std::string afterBang = rem.substr(bangPos + 1);

                        // Get bond part
                        std::string bondStr;
                        std::size_t bondEnd = 0;
                        for (std::size_t i = 0; i < afterBang.size(); ++i) {
                            if (afterBang[i] == '!' || afterBang[i] == '~' || afterBang[i] == '%') {
                                bondEnd = i;
                                break;
                            }
                            bondEnd = i + 1;
                        }
                        bondStr = afterBang.substr(0, bondEnd);
                        rem = beforeBang + afterBang.substr(bondEnd);

                        if (bondStr.empty()) {
                            throw std::runtime_error(
                                "Invalid empty bond specification in pattern '" + text + "'");
                        }
                        if (bondStr == "-") {
                            // Explicit unbound marker (!-) leaves zero bonds on this site.
                        } else if (bondStr == "?") {
                            comp.bonds.push_back(-1);
                        } else if (bondStr == "+") {
                            comp.bonds.push_back(-2);
                        } else {
                            const bool isDigits = std::all_of(
                                bondStr.begin(), bondStr.end(),
                                [](unsigned char ch) { return std::isdigit(ch) != 0; });
                            if (isDigits) {
                                comp.bonds.push_back(std::stoi(bondStr));
                            } else {
                                const std::size_t placeholderIdx = comp.bonds.size();
                                comp.bonds.push_back(0);
                                rawBondEndpoints.push_back(RawBondEndpoint{
                                    static_cast<int>(pattern.molecules.size()),
                                    static_cast<int>(mol.components.size()),
                                    placeholderIdx,
                                    bondStr});
                            }
                        }
                    }

                    // Strip unbound DOT markers (e.g., A(b.) -> component name 'b').
                    rem.erase(std::remove(rem.begin(), rem.end(), '.'), rem.end());

                    // Parse state (~)
                    auto tildePos = rem.find('~');
                    if (tildePos != std::string::npos) {
                        comp.name = rem.substr(0, tildePos);

                        // Find end of state (before % if present)
                        std::string stateRem = rem.substr(tildePos + 1);
                        auto pctPos2 = stateRem.find('%');
                        if (pctPos2 != std::string::npos) {
                            comp.state = stateRem.substr(0, pctPos2);
                            comp.label = stateRem.substr(pctPos2 + 1);
                        } else {
                            comp.state = stateRem;
                        }
                    } else {
                        auto pctPos2 = rem.find('%');
                        if (pctPos2 != std::string::npos) {
                            comp.name = rem.substr(0, pctPos2);
                            comp.label = rem.substr(pctPos2 + 1);
                        } else {
                            comp.name = rem;
                        }
                    }

                    // Record numeric bond endpoints immediately; named bonds are
                    // assigned collision-free integer IDs below.
                    int molIdx = static_cast<int>(pattern.molecules.size());
                    int compIdx = static_cast<int>(mol.components.size());
                    for (std::size_t bIdx = 0; bIdx < comp.bonds.size(); ++bIdx) {
                        const int bondId = comp.bonds[bIdx];
                        if (bondId >= 0) {
                            const bool isNamedPlaceholder = std::any_of(
                                rawBondEndpoints.begin(), rawBondEndpoints.end(),
                                [&](const RawBondEndpoint& ep) {
                                    return ep.molIdx == molIdx &&
                                           ep.compIdx == compIdx &&
                                           ep.bondPos == bIdx;
                                });
                            if (!isNamedPlaceholder) {
                                bondEndpoints[bondId].push_back({molIdx, compIdx});
                            }
                        }
                    }

                    mol.components.push_back(std::move(comp));
                }

                // Legacy molecule labels may follow the component list:
                // X()%scope.  They carry the same molecule-local scope as
                // the prefix spelling %scope::X().
                const auto trailingAt = remaining.find('@', closePos + 1);
                if (trailingAt != std::string::npos && mol.compartment.empty()) {
                    const auto compartmentEnd = remaining.find('%', trailingAt + 1);
                    const auto end = compartmentEnd == std::string::npos
                                         ? remaining.size()
                                         : compartmentEnd;
                    if (end > trailingAt + 1) {
                        mol.compartment = remaining.substr(
                            trailingAt + 1, end - trailingAt - 1);
                    }
                }

                const auto trailingPercent = remaining.find('%', closePos + 1);
                if (trailingPercent != std::string::npos && mol.label.empty()) {
                    std::size_t labelEnd = trailingPercent + 1;
                    while (labelEnd < remaining.size() &&
                           (std::isalnum(static_cast<unsigned char>(remaining[labelEnd])) ||
                            remaining[labelEnd] == '_')) {
                        ++labelEnd;
                    }
                    if (labelEnd > trailingPercent + 1) {
                        mol.label = remaining.substr(
                            trailingPercent + 1, labelEnd - trailingPercent - 1);
                    }
                }
            }
        }

        pattern.molecules.push_back(std::move(mol));
    }

    // Assign deterministic collision-free integer IDs for named bonds (e.g. !x)
    if (!rawBondEndpoints.empty()) {
        int nextBondId = bondEndpoints.empty() ? 1 : (bondEndpoints.rbegin()->first + 1);
        if (nextBondId < 0) nextBondId = 0;
        std::unordered_map<std::string, int> namedBondIds;
        for (const auto& ep : rawBondEndpoints) {
            auto [it, inserted] = namedBondIds.emplace(ep.token, nextBondId);
            if (inserted) {
                while (bondEndpoints.count(nextBondId) != 0) ++nextBondId;
                it->second = nextBondId++;
            }
            const int assignedId = it->second;
            pattern.molecules[ep.molIdx].components[ep.compIdx].bonds[ep.bondPos] = assignedId;
            bondEndpoints[assignedId].push_back({ep.molIdx, ep.compIdx});
        }
    }

    // Build bond list from endpoints
    for (auto& [bondId, endpoints] : bondEndpoints) {
        if (endpoints.size() == 2) {
            ParsedBond bond;
            bond.id = bondId;
            bond.mol1 = endpoints[0].first;
            bond.comp1 = endpoints[0].second;
            bond.mol2 = endpoints[1].first;
            bond.comp2 = endpoints[1].second;
            pattern.bonds.push_back(bond);
        }
    }

    return pattern;
}

bool parsedComponentLess(const ParsedComponent& left,
                         const ParsedComponent& right) {
    if (left.name != right.name) return left.name < right.name;

    const bool leftHasState = !left.state.empty();
    const bool rightHasState = !right.state.empty();
    if (leftHasState != rightHasState) return !leftHasState;
    if (leftHasState && left.state != right.state) {
        return left.state < right.state;
    }

    // BNG2's cmp_component puts components with more edges first after
    // comparing name and state.  Labels are deliberately not compared: they
    // are attributes, not part of the quasi-canonical ordering contract.
    if (left.bonds.size() != right.bonds.size()) {
        return left.bonds.size() > right.bonds.size();
    }
    return false;
}

bool parsedMoleculeLess(const ParsedMolecule& left,
                        const ParsedMolecule& right) {
    if (left.name != right.name) return left.name < right.name;
    if (left.components.size() != right.components.size()) {
        return left.components.size() < right.components.size();
    }

    // BNG2 puts an explicitly compartmented molecule after an unassigned one,
    // then compares compartment names lexically.
    const bool leftHasCompartment = !left.compartment.empty();
    const bool rightHasCompartment = !right.compartment.empty();
    if (leftHasCompartment != rightHasCompartment) return !leftHasCompartment;
    if (leftHasCompartment && left.compartment != right.compartment) {
        return left.compartment < right.compartment;
    }

    for (std::size_t index = 0; index < left.components.size(); ++index) {
        const auto& leftComponent = left.components[index];
        const auto& rightComponent = right.components[index];
        if (parsedComponentLess(leftComponent, rightComponent)) return true;
        if (parsedComponentLess(rightComponent, leftComponent)) return false;
    }
    return false;
}

void canonicalizeParsedPattern(ParsedPattern& pattern) {
    if (pattern.molecules.empty()) return;

    // Keep old component indices long enough to remap ParsedBond endpoints
    // after BNG2's component and molecule sorts.
    auto sourceMolecules = std::move(pattern.molecules);
    std::vector<std::vector<int>> componentOrder(sourceMolecules.size());
    std::vector<std::vector<int>> componentMap(sourceMolecules.size());
    for (std::size_t moleculeIndex = 0;
         moleculeIndex < sourceMolecules.size(); ++moleculeIndex) {
        auto& order = componentOrder[moleculeIndex];
        order.resize(sourceMolecules[moleculeIndex].components.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
            const auto& leftComponent = sourceMolecules[moleculeIndex].components[left];
            const auto& rightComponent = sourceMolecules[moleculeIndex].components[right];
            if (parsedComponentLess(leftComponent, rightComponent)) return true;
            if (parsedComponentLess(rightComponent, leftComponent)) return false;
            return left < right;
        });

        auto& map = componentMap[moleculeIndex];
        map.resize(order.size());
        std::vector<ParsedComponent> sortedComponents;
        sortedComponents.reserve(order.size());
        for (std::size_t newIndex = 0; newIndex < order.size(); ++newIndex) {
            map[order[newIndex]] = static_cast<int>(newIndex);
            sortedComponents.push_back(
                std::move(sourceMolecules[moleculeIndex].components[order[newIndex]]));
        }
        sourceMolecules[moleculeIndex].components = std::move(sortedComponents);
    }

    std::vector<int> moleculeOrder(sourceMolecules.size());
    std::iota(moleculeOrder.begin(), moleculeOrder.end(), 0);
    std::stable_sort(moleculeOrder.begin(), moleculeOrder.end(),
                     [&](int left, int right) {
        if (parsedMoleculeLess(sourceMolecules[left], sourceMolecules[right])) return true;
        if (parsedMoleculeLess(sourceMolecules[right], sourceMolecules[left])) return false;
        return left < right;
    });

    std::vector<int> moleculeMap(sourceMolecules.size());
    pattern.molecules.reserve(sourceMolecules.size());
    for (std::size_t newIndex = 0; newIndex < moleculeOrder.size(); ++newIndex) {
        const auto oldIndex = moleculeOrder[newIndex];
        moleculeMap[oldIndex] = static_cast<int>(newIndex);
        pattern.molecules.push_back(std::move(sourceMolecules[oldIndex]));
    }

    std::vector<ParsedBond> remappedBonds;
    remappedBonds.reserve(pattern.bonds.size());
    for (const auto& bond : pattern.bonds) {
        if (bond.mol1 < 0 || bond.mol2 < 0 ||
            static_cast<std::size_t>(bond.mol1) >= moleculeMap.size() ||
            static_cast<std::size_t>(bond.mol2) >= moleculeMap.size() ||
            bond.comp1 < 0 || bond.comp2 < 0 ||
            static_cast<std::size_t>(bond.comp1) >= componentMap[bond.mol1].size() ||
            static_cast<std::size_t>(bond.comp2) >= componentMap[bond.mol2].size()) {
            continue;
        }

        ParsedBond remapped = bond;
        remapped.mol1 = moleculeMap[bond.mol1];
        remapped.comp1 = componentMap[bond.mol1][bond.comp1];
        remapped.mol2 = moleculeMap[bond.mol2];
        remapped.comp2 = componentMap[bond.mol2][bond.comp2];
        if (remapped.mol2 < remapped.mol1 ||
            (remapped.mol2 == remapped.mol1 && remapped.comp2 < remapped.comp1)) {
            std::swap(remapped.mol1, remapped.mol2);
            std::swap(remapped.comp1, remapped.comp2);
        }
        remappedBonds.push_back(remapped);
    }
    std::sort(remappedBonds.begin(), remappedBonds.end(), [](const ParsedBond& left,
                                                              const ParsedBond& right) {
        if (left.mol1 != right.mol1) return left.mol1 < right.mol1;
        if (left.comp1 != right.comp1) return left.comp1 < right.comp1;
        if (left.mol2 != right.mol2) return left.mol2 < right.mol2;
        if (left.comp2 != right.comp2) return left.comp2 < right.comp2;
        return left.id < right.id;
    });

    // BNG2 rebuilds complete edge IDs in endpoint order.  Map any dangling
    // numeric edge labels after complete bonds so their XML bond counts remain
    // visible without inventing a second endpoint.
    std::map<int, int> canonicalBondIds;
    int nextBondId = 1;
    for (const auto& bond : remappedBonds) {
        canonicalBondIds.emplace(bond.id, nextBondId++);
    }
    for (auto& molecule : pattern.molecules) {
        for (auto& component : molecule.components) {
            for (auto& bondId : component.bonds) {
                if (bondId < 0) continue;
                auto [it, inserted] = canonicalBondIds.emplace(bondId, nextBondId);
                if (inserted) ++nextBondId;
                bondId = it->second;
            }
        }
    }

    for (auto& bond : remappedBonds) {
        bond.id = canonicalBondIds.at(bond.id);
    }
    pattern.bonds = std::move(remappedBonds);
}

std::string patternToBngl(const ParsedPattern& pattern, bool constant) {
    std::ostringstream result;
    if (!pattern.compartment.empty()) {
        result << "@" << pattern.compartment << "::";
    }
    if (constant) result << "$";

    for (std::size_t moleculeIndex = 0;
         moleculeIndex < pattern.molecules.size(); ++moleculeIndex) {
        if (moleculeIndex != 0) result << ".";
        const auto& molecule = pattern.molecules[moleculeIndex];
        result << molecule.name;
        if (!molecule.label.empty()) result << "%" << molecule.label;
        if (!molecule.components.empty()) {
            result << "(";
            for (std::size_t componentIndex = 0;
                 componentIndex < molecule.components.size(); ++componentIndex) {
                if (componentIndex != 0) result << ",";
                const auto& component = molecule.components[componentIndex];
                result << component.name;
                if (!component.state.empty()) result << "~" << component.state;
                if (!component.label.empty()) result << "%" << component.label;
                for (const int bondId : component.bonds) {
                    if (bondId == -1) result << "!?";
                    else if (bondId == -2) result << "!+";
                    else result << "!" << bondId;
                }
            }
            result << ")";
        }
        if (!molecule.compartment.empty() &&
            molecule.compartment != pattern.compartment) {
            result << "@" << molecule.compartment;
        }
    }
    return result.str();
}

std::string patternToXml(const ParsedPattern& pattern, const std::string& idPrefix,
                         const std::string& indent) {
    std::ostringstream xml;

    // ListOfMolecules
    xml << indent << "<ListOfMolecules>\n";
    for (std::size_t m = 0; m < pattern.molecules.size(); ++m) {
        const auto& mol = pattern.molecules[m];
        std::string molId = idPrefix + "_M" + std::to_string(m + 1);
        xml << indent << "  <Molecule id=\"" << molId << "\" name=\"" << mol.name << "\"";
        if (!mol.compartment.empty()) {
            xml << " compartment=\"" << mol.compartment << "\"";
        }
        if (!mol.label.empty()) {
            xml << " label=\"" << mol.label << "\"";
        }
        xml << ">\n";

        if (!mol.components.empty()) {
            xml << indent << "    <ListOfComponents>\n";
            for (std::size_t c = 0; c < mol.components.size(); ++c) {
                const auto& comp = mol.components[c];
                std::string compId = molId + "_C" + std::to_string(c + 1);
                xml << indent << "      <Component id=\"" << compId
                    << "\" name=\"" << comp.name << "\"";
                if (!comp.state.empty()) {
                    xml << " state=\"" << comp.state << "\"";
                }
                if (!comp.label.empty()) {
                    xml << " label=\"" << comp.label << "\"";
                }
                // numberOfBonds (preserving explicit bond counts alongside wildcards, e.g. b!1!? -> "1?")
                int nBonds = 0;
                bool hasAny = false;
                bool hasPlus = false;
                for (int b : comp.bonds) {
                    if (b == -1) hasAny = true;
                    else if (b == -2) hasPlus = true;
                    else ++nBonds;
                }
                std::string bondStr;
                if (hasAny) {
                    bondStr = (nBonds > 0 ? std::to_string(nBonds) : "") + "?";
                } else if (hasPlus) {
                    bondStr = (nBonds > 0 ? std::to_string(nBonds) : "") + "+";
                } else {
                    bondStr = std::to_string(nBonds);
                }
                xml << " numberOfBonds=\"" << bondStr << "\"";
                xml << "/>\n";
            }
            xml << indent << "    </ListOfComponents>\n";
        }

        xml << indent << "  </Molecule>\n";
    }
    xml << indent << "</ListOfMolecules>\n";

    // ListOfBonds
    if (!pattern.bonds.empty()) {
        xml << indent << "<ListOfBonds>\n";
        for (std::size_t b = 0; b < pattern.bonds.size(); ++b) {
            const auto& bond = pattern.bonds[b];
            std::string bondId = idPrefix + "_B" + std::to_string(b + 1);
            std::string site1 = idPrefix + "_M" + std::to_string(bond.mol1 + 1) +
                               "_C" + std::to_string(bond.comp1 + 1);
            std::string site2 = idPrefix + "_M" + std::to_string(bond.mol2 + 1) +
                               "_C" + std::to_string(bond.comp2 + 1);
            xml << indent << "  <Bond id=\"" << bondId
                << "\" site1=\"" << site1 << "\" site2=\"" << site2 << "\"/>\n";
        }
        xml << indent << "</ListOfBonds>\n";
    }

    return xml.str();
}

bool modelHasFunction(const ast::Model& model, const std::string& name) {
    return std::any_of(model.getFunctions().begin(), model.getFunctions().end(),
                       [&](const auto& function) { return function.getName() == name; });
}

const ast::Function* findModelFunction(const ast::Model& model,
                                       const std::string& name) {
    const auto found = std::find_if(
        model.getFunctions().begin(), model.getFunctions().end(),
        [&](const auto& function) { return function.getName() == name; });
    return found == model.getFunctions().end() ? nullptr : &*found;
}

bool isBoundedLocalFunctionCall(const ast::Model& model,
                                const ast::Expression& expression) {
    using ast::ExpressionKind;
    if (expression.kind() != ExpressionKind::Function &&
        expression.kind() != ExpressionKind::ObservableRef) {
        return false;
    }
    const auto* function = findModelFunction(model, expression.name());
    return function != nullptr && function->getArgs().size() == 1 &&
           expression.args().size() == 1 &&
           expression.args().front().kind() == ExpressionKind::Identifier;
}

bool isBoundedRawLocalFunctionProduct(const ast::Model& model,
                                      const ast::Expression& expression) {
    return expression.kind() == ast::ExpressionKind::Binary &&
           expression.name() == "*" && expression.args().size() == 2 &&
           isBoundedLocalFunctionCall(model, expression.args()[0]) &&
           isBoundedLocalFunctionCall(model, expression.args()[1]);
}

struct GeneratedRateFunction {
    std::string name;
    const ast::Expression* expression = nullptr;
    std::vector<std::string> arguments;
    std::string expandedExpression;
    std::map<std::string, std::string> references;
    std::optional<ast::Expression> tableFunction;
    std::map<std::string, std::string> observableAliases;
};

ast::Expression substituteXmlFunctionParams(
    const ast::Expression& expr,
    const std::unordered_map<std::string, ast::Expression>& subs,
    int depth = 0) {
    if (depth > 64) return expr;
    using ast::ExpressionKind;
    switch (expr.kind()) {
    case ExpressionKind::Number:
        return expr;
    case ExpressionKind::Identifier: {
        const auto it = subs.find(expr.name());
        return it != subs.end() ? it->second : expr;
    }
    case ExpressionKind::Unary:
        return ast::Expression::unary(
            expr.name(),
            substituteXmlFunctionParams(expr.args().front(), subs, depth + 1));
    case ExpressionKind::Binary:
        return ast::Expression::binary(
            expr.name(),
            substituteXmlFunctionParams(expr.args()[0], subs, depth + 1),
            substituteXmlFunctionParams(expr.args()[1], subs, depth + 1));
    case ExpressionKind::Function:
    case ExpressionKind::ObservableRef: {
        std::vector<ast::Expression> newArgs;
        newArgs.reserve(expr.args().size());
        for (const auto& arg : expr.args()) {
            newArgs.push_back(substituteXmlFunctionParams(arg, subs, depth + 1));
        }
        return expr.kind() == ExpressionKind::Function
            ? ast::Expression::function(expr.name(), std::move(newArgs))
            : ast::Expression::observableRef(expr.name(), std::move(newArgs));
    }
    case ExpressionKind::TableFunction: {
        if (expr.args().empty()) return expr;
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            substituteXmlFunctionParams(expr.args().front(), subs, depth + 1),
            expr.tableMethod());
    }
    }
    return expr;
}

ast::Expression inlineNonLocalFunctionCalls(
    const ast::Expression& expr,
    const ast::Model& model,
    const compile::CompiledRuleDirection* direction,
    int depth = 0) {
    if (depth > 32) return expr;
    using ast::ExpressionKind;
    switch (expr.kind()) {
    case ExpressionKind::Number:
    case ExpressionKind::Identifier:
        return expr;
    case ExpressionKind::Unary:
        return ast::Expression::unary(
            expr.name(),
            inlineNonLocalFunctionCalls(expr.args().front(), model, direction, depth + 1));
    case ExpressionKind::Binary:
        return ast::Expression::binary(
            expr.name(),
            inlineNonLocalFunctionCalls(expr.args()[0], model, direction, depth + 1),
            inlineNonLocalFunctionCalls(expr.args()[1], model, direction, depth + 1));
    case ExpressionKind::TableFunction: {
        if (expr.args().empty()) return expr;
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            inlineNonLocalFunctionCalls(expr.args().front(), model, direction, depth + 1),
            expr.tableMethod());
    }
    case ExpressionKind::Function:
    case ExpressionKind::ObservableRef: {
        std::vector<ast::Expression> newArgs;
        newArgs.reserve(expr.args().size());
        for (const auto& arg : expr.args()) {
            newArgs.push_back(inlineNonLocalFunctionCalls(arg, model, direction, depth + 1));
        }
        const auto* function = findModelFunction(model, expr.name());
        if (function != nullptr && !function->getArgs().empty() &&
            function->getArgs().size() == newArgs.size()) {
            const bool allLocalScopes = direction != nullptr && std::all_of(
                newArgs.begin(), newArgs.end(), [&](const auto& arg) {
                    if (arg.kind() != ExpressionKind::Identifier) return false;
                    const auto* scope = direction->findLocalScope(arg.name());
                    return scope != nullptr && scope->side == compile::PatternSide::Reactant;
                });
            if (!allLocalScopes) {
                std::unordered_map<std::string, ast::Expression> subs;
                for (std::size_t i = 0; i < newArgs.size(); ++i) {
                    subs.emplace(function->getArgs()[i], newArgs[i]);
                }
                return inlineNonLocalFunctionCalls(
                    substituteXmlFunctionParams(function->getExpression(), subs),
                    model, direction, depth + 1);
            }
        }
        return expr.kind() == ExpressionKind::Function
            ? ast::Expression::function(expr.name(), std::move(newArgs))
            : ast::Expression::observableRef(expr.name(), std::move(newArgs));
    }
    }
    return expr;
}

bool collectDynamicRateArguments(const ast::Expression& expression,
                                 const ast::Model& model,
                                 std::vector<std::string>& arguments,
                                 std::set<std::string>& seen,
                                 std::string& diagnostic) {
    using ast::ExpressionKind;

    if (expression.kind() == ExpressionKind::Function ||
        expression.kind() == ExpressionKind::ObservableRef) {
        const auto* function = findModelFunction(model, expression.name());
        if (function != nullptr && !expression.args().empty()) {
            if (function->getArgs().size() != expression.args().size()) {
                diagnostic = "dynamic reaction rate function '" + expression.name() +
                             "' received the wrong number of arguments";
                return false;
            }
            for (const auto& argument : expression.args()) {
                if (argument.kind() != ExpressionKind::Identifier) {
                    diagnostic = "dynamic reaction rate local function arguments must be identifiers";
                    return false;
                }
                if (seen.insert(argument.name()).second) {
                    arguments.push_back(argument.name());
                }
            }
        } else if (function == nullptr && expression.args().size() == 1 &&
                   std::any_of(model.getObservables().begin(), model.getObservables().end(),
                               [&](const auto& obs) { return obs.getName() == expression.name(); })) {
            const auto& argument = expression.args().front();
            if (argument.kind() != ExpressionKind::Identifier) {
                diagnostic = "dynamic reaction rate observable scope argument must be an identifier";
                return false;
            }
            if (seen.insert(argument.name()).second) {
                arguments.push_back(argument.name());
            }
        }
    }

    for (const auto& child : expression.args()) {
        if (!collectDynamicRateArguments(
                child, model, arguments, seen, diagnostic)) {
            return false;
        }
    }
    return true;
}

std::string lowercaseName(std::string value);

std::string replaceNamedReferences(
    const std::string& expression,
    const std::map<std::string, std::string>& replacements) {
    if (replacements.empty()) return expression;

    std::string result;
    result.reserve(expression.size());
    std::size_t index = 0;
    while (index < expression.size()) {
        const unsigned char first = static_cast<unsigned char>(expression[index]);
        if (!std::isalpha(first) && expression[index] != '_') {
            result.push_back(expression[index++]);
            continue;
        }

        const std::size_t start = index++;
        while (index < expression.size()) {
            const unsigned char current = static_cast<unsigned char>(expression[index]);
            if (!std::isalnum(current) && expression[index] != '_') break;
            ++index;
        }
        const std::string token = expression.substr(start, index - start);
        const auto replacement = replacements.find(token);
        if (replacement == replacements.end()) {
            result.append(expression, start, index - start);
            continue;
        }

        std::size_t lookahead = index;
        while (lookahead < expression.size() &&
               std::isspace(static_cast<unsigned char>(expression[lookahead]))) {
            ++lookahead;
        }
        if (lookahead < expression.size() && expression[lookahead] == '(') {
            std::size_t close = lookahead + 1;
            while (close < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[close]))) {
                ++close;
            }
            if (close < expression.size() && expression[close] == ')') {
                result += replacement->second;
                result += "()";
                index = close + 1;
                continue;
            }
        }
        result += replacement->second;
    }
    return result;
}

void addFunctionReference(std::map<std::string, std::string>& references,
                          const std::string& name, const std::string& type) {
    if (name.empty()) return;

    const auto existing = references.find(name);
    if (existing == references.end()) {
        references.emplace(name, type);
        return;
    }

    // Function arguments shadow parameters with the same spelling.  Keep the
    // most local semantic type if malformed/ambiguous input reaches the writer.
    if (type == "Local" || (type == "Time" && existing->second != "Local")) {
        existing->second = type;
    }
}

bool isTimeSymbolReference(const std::string& name, const ast::Model& model) {
    if (name == "time") {
        return true;
    }
    if (name == "t") {
        if (model.getParameters().contains(name)) return false;
        if (modelHasFunction(model, name)) return false;
        const bool isObs = std::any_of(
            model.getObservables().begin(), model.getObservables().end(),
            [&](const auto& obs) { return obs.getName() == name; });
        return !isObs;
    }
    return false;
}

std::string formatXmlUnary(const std::string& op, const ast::Expression& child,
                           const std::string& operand) {
    if (op == "!" || op == "~") {
        return "((" + operand + ")==0)";
    }
    if ((op == "-" || op == "+") &&
        (child.kind() == ast::ExpressionKind::Unary ||
         (child.kind() == ast::ExpressionKind::Number &&
          (child.numberValue() < 0.0 || std::signbit(child.numberValue()))))) {
        return op + "(" + operand + ")";
    }
    return op + operand;
}

std::string formatXmlBinary(const std::string& op, const ast::Expression& lhsExpr,
                            std::string lhs, const std::string& rhs) {
    if (op == "&&" || op == "||") {
        const char* xmlOp = (op == "&&") ? " and " : " or ";
        return "((" + lhs + "!=0)" + xmlOp + "(" + rhs + "!=0))";
    }
    if (op == "^^") {
        return "(((" + lhs + "!=0) and (" + rhs + "==0)) or ((" + lhs +
               "==0) and (" + rhs + "!=0)))";
    }
    if (op == "%") {
        // Native NFsim (muParser) provides rint() but not floor()/ceil().
        // Exact truncation via rint(), invariant under half-rounding mode:
        //   floor(q) = if(rint(q) > q, rint(q) - 1, rint(q))
        //   ceil(q)  = if(rint(q) < q, rint(q) + 1, rint(q))
        const std::string q = "((" + lhs + ") / (" + rhs + "))";
        const std::string floorQ =
            "if(rint(" + q + ") > " + q + ", rint(" + q + ") - 1, rint(" + q + "))";
        const std::string ceilQ =
            "if(rint(" + q + ") < " + q + ", rint(" + q + ") + 1, rint(" + q + "))";
        return "((" + lhs + ") - (" + rhs + ") * if(" + q + " >= 0, " + floorQ +
               ", " + ceilQ + "))";
    }
    const std::string xmlOp =
        (op == "**") ? "^" : ((op == "~=") ? "!=" : op);
    if ((xmlOp == "^") &&
        (lhsExpr.kind() == ast::ExpressionKind::Unary ||
         (lhsExpr.kind() == ast::ExpressionKind::Number &&
          (lhsExpr.numberValue() < 0.0 || std::signbit(lhsExpr.numberValue()))))) {
        lhs = "(" + lhs + ")";
    }
    return "(" + lhs + " " + xmlOp + " " + rhs + ")";
}

void collectFunctionReferences(const ast::Expression& expression,
                               const ast::Model& model,
                               const std::set<std::string>& localNames,
                               std::map<std::string, std::string>& references) {
    using ast::ExpressionKind;

    switch (expression.kind()) {
    case ExpressionKind::Number:
        return;
    case ExpressionKind::Identifier: {
        const auto& name = expression.name();
        if (localNames.count(name) != 0) {
            addFunctionReference(references, name, "Local");
        } else if (isReactantCountReference(name)) {
            addFunctionReference(references, name, "Function");
        } else if (model.getParameters().contains(name)) {
            addFunctionReference(references, name, "Constant");
        } else if (modelHasFunction(model, name)) {
            addFunctionReference(references, name, "Function");
        } else {
            const auto isObservable = std::any_of(
                model.getObservables().begin(), model.getObservables().end(),
                [&](const auto& observable) { return observable.getName() == name; });
            if (isObservable) {
                addFunctionReference(references, name, "Observable");
            } else if (isTimeSymbolReference(name, model)) {
                addFunctionReference(references, name, "Time");
            }
        }
        return;
    }
    case ExpressionKind::Function:
        if (isReactantCountReference(expression.name()) &&
            expression.args().empty()) {
            addFunctionReference(references, expression.name(), "Function");
        } else if (modelHasFunction(model, expression.name())) {
            addFunctionReference(references, expression.name(), "Function");
        } else if (expression.args().size() <= 1 &&
                   std::any_of(model.getObservables().begin(), model.getObservables().end(),
                               [&](const auto& observable) {
                                   return observable.getName() == expression.name();
                               })) {
            addFunctionReference(references, expression.name(), "Observable");
        } else if (expression.args().empty() &&
                   isTimeSymbolReference(expression.name(), model)) {
            addFunctionReference(references, expression.name(), "Time");
        }
        for (const auto& child : expression.args()) {
            collectFunctionReferences(child, model, localNames, references);
        }
        return;
    case ExpressionKind::ObservableRef:
        if (isReactantCountReference(expression.name()) && expression.args().empty()) {
            addFunctionReference(references, expression.name(), "Function");
        } else if (modelHasFunction(model, expression.name())) {
            addFunctionReference(references, expression.name(), "Function");
        } else {
            addFunctionReference(references, expression.name(), "Observable");
        }
        for (const auto& child : expression.args()) {
            collectFunctionReferences(child, model, localNames, references);
        }
        return;
    case ExpressionKind::TableFunction:
        if (!expression.args().empty()) {
            collectFunctionReferences(expression.args().front(), model, localNames,
                                      references);
        }
        return;
    case ExpressionKind::Unary:
    case ExpressionKind::Binary:
        for (const auto& child : expression.args()) {
            collectFunctionReferences(child, model, localNames, references);
        }
        return;
    }
}

void collectTableFunctions(const ast::Expression& expression,
                           std::vector<ast::Expression>& tables) {
    if (expression.kind() == ast::ExpressionKind::TableFunction) {
        tables.push_back(expression);
    }
    for (const auto& child : expression.args()) {
        collectTableFunctions(child, tables);
    }
}

std::string expressionForXml(const ast::Expression& expression) {
    using ast::ExpressionKind;
    switch (expression.kind()) {
    case ExpressionKind::Number:
    case ExpressionKind::Identifier:
        return expression.toString();
    case ExpressionKind::Unary:
        return formatXmlUnary(
            expression.name(), expression.args().front(),
            expressionForXml(expression.args().front()));
    case ExpressionKind::Binary:
        return formatXmlBinary(
            expression.name(), expression.args()[0],
            expressionForXml(expression.args()[0]),
            expressionForXml(expression.args()[1]));
    case ExpressionKind::Function:
        if (expression.args().empty() &&
            (expression.name() == "time" || expression.name() == "_pi" ||
             expression.name() == "_e")) {
            return expression.name();
        }
        [[fallthrough]];
    case ExpressionKind::ObservableRef: {
        std::ostringstream output;
        output << expression.name() << '(';
        for (std::size_t index = 0; index < expression.args().size(); ++index) {
            if (index != 0) output << ',';
            output << expressionForXml(expression.args()[index]);
        }
        output << ')';
        return output.str();
    }
    case ExpressionKind::TableFunction:
        return "__TFUN_VAL__";
    }
    return {};
}

ast::Expression expandTimeDependentParameters(
    const ast::Expression& expression,
    const ast::Model& model,
    const std::set<std::string>& localNames,
    std::set<std::string>& visiting) {
    using ast::ExpressionKind;
    switch (expression.kind()) {
    case ExpressionKind::Number:
        return expression;
    case ExpressionKind::Identifier: {
        const auto& name = expression.name();
        if (localNames.count(name) == 0 &&
            model.getParameters().contains(name) &&
            model.getParameters().isTimeDependent(name)) {
            if (!visiting.insert(name).second) {
                throw std::runtime_error(
                    "dynamic rate references recursive time-dependent parameter '" +
                    name + "'");
            }
            auto expanded = expandTimeDependentParameters(
                model.getParameters().get(name).getExpression(),
                model, localNames, visiting);
            visiting.erase(name);
            return expanded;
        }
        return expression;
    }
    case ExpressionKind::Unary:
        return ast::Expression::unary(
            expression.name(),
            expandTimeDependentParameters(
                expression.args().front(), model, localNames, visiting));
    case ExpressionKind::Binary:
        return ast::Expression::binary(
            expression.name(),
            expandTimeDependentParameters(
                expression.args()[0], model, localNames, visiting),
            expandTimeDependentParameters(
                expression.args()[1], model, localNames, visiting));
    case ExpressionKind::Function:
    case ExpressionKind::ObservableRef: {
        std::vector<ast::Expression> newArgs;
        newArgs.reserve(expression.args().size());
        for (const auto& arg : expression.args()) {
            newArgs.push_back(
                expandTimeDependentParameters(arg, model, localNames, visiting));
        }
        return expression.kind() == ExpressionKind::Function
            ? ast::Expression::function(expression.name(), std::move(newArgs))
            : ast::Expression::observableRef(expression.name(), std::move(newArgs));
    }
    case ExpressionKind::TableFunction: {
        if (expression.args().empty()) return expression;
        return ast::Expression::tableFunction(
            expression.tableXValues(), expression.tableYValues(),
            expression.tableFilePath(),
            expandTimeDependentParameters(
                expression.args().front(), model, localNames, visiting),
            expression.tableMethod());
    }
    }
    return expression;
}

bool expandDynamicRateExpression(
    const ast::Expression& expression,
    const ast::Model& model,
    std::map<std::string, std::string>& references,
    std::vector<ast::Expression>& tableFunctions,
    std::set<std::string>& activeFunctions,
    std::string& expanded,
    std::string& diagnostic) {
    using ast::ExpressionKind;

    const auto findFunction = [&](const std::string& name) -> const ast::Function* {
        const auto found = std::find_if(
            model.getFunctions().begin(), model.getFunctions().end(),
            [&](const auto& function) { return function.getName() == name; });
        return found == model.getFunctions().end() ? nullptr : &*found;
    };
    const auto hasObservable = [&](const std::string& name) {
        return std::any_of(
            model.getObservables().begin(), model.getObservables().end(),
            [&](const auto& observable) { return observable.getName() == name; });
    };
    const auto expandModelFunction = [&](const ast::Function& function,
                                         const std::vector<ast::Expression>& callArgs,
                                         std::string& result) {
        if (function.getArgs().size() != callArgs.size()) {
            diagnostic = "dynamic rates called model function '" + function.getName() +
                         "' with the wrong number of arguments";
            return false;
        }
        if (!activeFunctions.insert(function.getName()).second) {
            diagnostic = "dynamic rate references recursive model function '" +
                         function.getName() + "'";
            return false;
        }
        ast::Expression targetExpr = function.getExpression();
        if (!callArgs.empty()) {
            std::unordered_map<std::string, ast::Expression> subs;
            for (std::size_t i = 0; i < callArgs.size(); ++i) {
                subs.emplace(function.getArgs()[i], callArgs[i]);
            }
            targetExpr = substituteXmlFunctionParams(targetExpr, subs);
        }
        std::string body;
        const bool ok = expandDynamicRateExpression(
            targetExpr, model, references, tableFunctions,
            activeFunctions, body, diagnostic);
        activeFunctions.erase(function.getName());
        if (ok) result = "(" + body + ")";
        return ok;
    };
    const auto expressionHasModelFunctionReference =
        [&](const auto& node, const auto& self) -> bool {
        if ((node.kind() == ExpressionKind::Identifier ||
             node.kind() == ExpressionKind::Function ||
             node.kind() == ExpressionKind::ObservableRef) &&
            findFunction(node.name()) != nullptr) {
            return true;
        }
        return std::any_of(node.args().begin(), node.args().end(),
                           [&](const auto& child) { return self(child, self); });
    };

    switch (expression.kind()) {
    case ExpressionKind::Number:
    case ExpressionKind::Identifier: {
        if (expression.kind() == ExpressionKind::Number) {
            expanded = expression.toString();
            return true;
        }
        const auto& name = expression.name();
        if (model.getParameters().contains(name)) {
            if (model.getParameters().isTimeDependent(name)) {
                const std::string paramGuard = "__param__:" + name;
                if (!activeFunctions.insert(paramGuard).second) {
                    diagnostic = "dynamic rate references recursive time-dependent parameter '" +
                                 name + "'";
                    return false;
                }
                std::string body;
                const bool ok = expandDynamicRateExpression(
                    model.getParameters().get(name).getExpression(), model,
                    references, tableFunctions, activeFunctions, body, diagnostic);
                activeFunctions.erase(paramGuard);
                if (!ok) return false;
                expanded = "(" + body + ")";
                return true;
            }
            addFunctionReference(references, name, "Constant");
            expanded = name;
            return true;
        }
        if (name == "_PI" || name == "_pi" || name == "_e" || name == "_Na") {
            expanded = name;
            return true;
        }
        if (const auto* function = findFunction(name)) {
            if (!expressionHasModelFunctionReference(
                    function->getExpression(), expressionHasModelFunctionReference)) {
                addFunctionReference(references, name, "Function");
                expanded = name;
                return true;
            }
            return expandModelFunction(*function, {}, expanded);
        }
        if (hasObservable(name)) {
            addFunctionReference(references, name, "Observable");
            expanded = name;
            return true;
        }
        if (isTimeSymbolReference(name, model)) {
            addFunctionReference(references, name, "Time");
            expanded = name;
            return true;
        }
        diagnostic = "unknown identifier '" + name + "' in dynamic reaction rate";
        return false;
    }
    case ExpressionKind::Unary: {
        if (expression.args().size() != 1) {
            diagnostic = "malformed unary dynamic reaction rate expression";
            return false;
        }
        std::string operand;
        if (!expandDynamicRateExpression(
                expression.args().front(), model, references, tableFunctions,
                activeFunctions, operand, diagnostic)) {
            return false;
        }
        expanded = formatXmlUnary(expression.name(), expression.args().front(), operand);
        return true;
    }
    case ExpressionKind::Binary: {
        if (expression.args().size() != 2) {
            diagnostic = "malformed binary dynamic reaction rate expression";
            return false;
        }
        std::string lhs;
        std::string rhs;
        if (!expandDynamicRateExpression(
                expression.args()[0], model, references, tableFunctions,
                activeFunctions, lhs, diagnostic) ||
            !expandDynamicRateExpression(
                expression.args()[1], model, references, tableFunctions,
                activeFunctions, rhs, diagnostic)) {
            return false;
        }
        expanded = formatXmlBinary(expression.name(), expression.args()[0], std::move(lhs), rhs);
        return true;
    }
    case ExpressionKind::Function: {
        const auto& name = expression.name();
        if (isReactantCountReference(name)) {
            if (!expression.args().empty()) {
                diagnostic = name + "() takes no arguments";
                return false;
            }
            addFunctionReference(references, name, "Function");
            expanded = name + "()";
            return true;
        }
        if (const auto* function = findFunction(name)) {
            if (expression.args().empty()) {
                if (!expressionHasModelFunctionReference(
                        function->getExpression(), expressionHasModelFunctionReference)) {
                    addFunctionReference(references, name, "Function");
                    expanded = name + "()";
                    return true;
                }
                return expandModelFunction(*function, {}, expanded);
            }
            return expandModelFunction(*function, expression.args(), expanded);
        }
        if (isTimeSymbolReference(name, model)) {
            if (!expression.args().empty()) {
                diagnostic = name + "() takes no arguments";
                return false;
            }
            addFunctionReference(references, name, "Time");
            expanded = name;
            return true;
        }
        if (expression.args().empty() &&
            (name == "_pi" || name == "_e")) {
            expanded = name;
            return true;
        }
        if (expression.args().empty() && hasObservable(name)) {
            addFunctionReference(references, name, "Observable");
            expanded = name + "()";
            return true;
        }
        std::ostringstream output;
        output << name << '(';
        for (std::size_t index = 0; index < expression.args().size(); ++index) {
            if (index != 0) output << ',';
            std::string argument;
            if (!expandDynamicRateExpression(
                    expression.args()[index], model, references, tableFunctions,
                    activeFunctions, argument, diagnostic)) {
                return false;
            }
            output << argument;
        }
        output << ')';
        expanded = output.str();
        return true;
    }
    case ExpressionKind::ObservableRef: {
        const auto& name = expression.name();
        if (isReactantCountReference(name)) {
            if (!expression.args().empty()) {
                diagnostic = name + "() takes no arguments";
                return false;
            }
            addFunctionReference(references, name, "Function");
            expanded = name + "()";
            return true;
        }
        if (const auto* function = findFunction(name)) {
            if (expression.args().empty()) {
                if (!expressionHasModelFunctionReference(
                        function->getExpression(), expressionHasModelFunctionReference)) {
                    addFunctionReference(references, name, "Function");
                    expanded = name + "()";
                    return true;
                }
                return expandModelFunction(*function, {}, expanded);
            }
            return expandModelFunction(*function, expression.args(), expanded);
        }
        if (!expression.args().empty() || !hasObservable(name)) {
            diagnostic = "observable reference '" + name +
                         "' is missing or has unsupported arguments";
            return false;
        }
        addFunctionReference(references, name, "Observable");
        expanded = name + "()";
        return true;
    }
    case ExpressionKind::TableFunction: {
        if (expression.args().size() != 1 ||
            (expression.tableFilePath().empty() &&
             (expression.tableXValues().empty() ||
              expression.tableXValues().size() != expression.tableYValues().size())) ||
            (!expression.tableFilePath().empty() &&
             (!expression.tableXValues().empty() || !expression.tableYValues().empty()))) {
            diagnostic = "malformed TFUN metadata";
            return false;
        }
        const auto& counter = expression.args().front();
        if (counter.kind() != ExpressionKind::Identifier &&
            counter.kind() != ExpressionKind::Function &&
            counter.kind() != ExpressionKind::ObservableRef) {
            diagnostic = "TFUN counter must be time, a parameter, observable, or function name";
            return false;
        }
        const auto counterName = counter.name();
        if (counter.kind() == ExpressionKind::Identifier &&
            model.getParameters().contains(counterName)) {
            if (model.getParameters().isTimeDependent(counterName)) {
                diagnostic = "TFUN counter cannot be a time-dependent parameter '" +
                             counterName + "'";
                return false;
            }
            addFunctionReference(references, counterName, "Constant");
        } else if (counter.args().empty() && hasObservable(counterName)) {
            addFunctionReference(references, counterName, "Observable");
        } else if (counter.args().empty() && findFunction(counterName) != nullptr) {
            addFunctionReference(references, counterName, "Function");
        } else if (isTimeSymbolReference(counterName, model)) {
            if (!counter.args().empty()) {
                diagnostic = "TFUN time counter cannot take arguments";
                return false;
            }
            addFunctionReference(references, counterName, "Time");
        } else {
            diagnostic = "unsupported TFUN counter '" + counterName + "'";
            return false;
        }
        tableFunctions.push_back(expression);
        expanded = "__TFUN_VAL__";
        return true;
    }
    }

    diagnostic = "unrecognized dynamic reaction rate expression";
    return false;
}

std::string tableCounterName(const ast::Expression& table) {
    if (table.args().empty()) return {};
    const auto& counter = table.args().front();
    if (counter.kind() == ast::ExpressionKind::ObservableRef &&
        !counter.args().empty()) {
        return expressionForXml(counter);
    }
    if (counter.kind() == ast::ExpressionKind::Identifier ||
        counter.kind() == ast::ExpressionKind::Function ||
        counter.kind() == ast::ExpressionKind::ObservableRef) {
        return counter.name();
    }
    return {};
}

std::string tableDataCsv(const std::vector<double>& values) {
    std::ostringstream output;
    output << std::setprecision(17);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) output << ',';
        output << values[index];
    }
    return output.str();
}

std::string lowercaseName(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool expressionHasDynamicDependency(const ast::Expression& expression,
                                    const ast::Model& model) {
    using ast::ExpressionKind;
    if (expression.kind() == ExpressionKind::TableFunction) {
        return true;
    }
    if (expression.kind() == ExpressionKind::Identifier) {
        if (model.getParameters().contains(expression.name()) &&
            model.getParameters().isTimeDependent(expression.name())) {
            return true;
        }
        if (isTimeSymbolReference(expression.name(), model)) {
            return true;
        }
    } else if (expression.kind() == ExpressionKind::Function &&
               expression.args().empty() &&
               isTimeSymbolReference(expression.name(), model)) {
        return true;
    }
    return std::any_of(expression.args().begin(), expression.args().end(),
                       [&](const auto& child) {
                           return expressionHasDynamicDependency(child, model);
                       });
}

bool expressionCanEvaluateStatically(const ast::Expression& expression,
                                      const ast::Model& model,
                                      double& value) {
    if (expressionHasDynamicDependency(expression, model)) return false;
    for (const auto& dependency : expression.getDependencies()) {
        if (!model.getParameters().contains(dependency)) return false;
        if (model.getParameters().isTimeDependent(dependency)) return false;
    }
    try {
        value = expression.evaluate([&](const std::string& name) {
            return model.getParameters().evaluate(name);
        });
    } catch (...) {
        return false;
    }
    return std::isfinite(value);
}

bool modelContainsFunction(const ast::Model& model, const std::string& name) {
    return std::any_of(model.getFunctions().begin(), model.getFunctions().end(),
                       [&](const auto& function) { return function.getName() == name; });
}

bool expressionContainsModelFunctionReference(const ast::Expression& expression,
                                               const ast::Model& model) {
    const bool namedExpression =
        expression.kind() == ast::ExpressionKind::Identifier ||
        expression.kind() == ast::ExpressionKind::Function ||
        expression.kind() == ast::ExpressionKind::ObservableRef;
    if (namedExpression && modelContainsFunction(model, expression.name())) return true;
    return std::any_of(
        expression.args().begin(), expression.args().end(),
        [&](const auto& child) {
            return expressionContainsModelFunctionReference(child, model);
        });
}

bool needsGeneratedDynamicRateFunction(const ast::Model& model,
                                       const ast::Expression& rate) {
    if (isBoundedRawLocalFunctionProduct(model, rate)) return false;
    const bool isCall = rate.kind() == ast::ExpressionKind::Function ||
                        rate.kind() == ast::ExpressionKind::ObservableRef;
    if (isCall && modelContainsFunction(model, rate.name())) {
        // NFsim's XML loader represents a plain scoped LocalFunction rate
        // through a composite wrapper (see nfsim/test/testSuite/t3.xml).
        // Keep the direct AST path on the declared local function, but
        // generate the compatibility wrapper for serialized XML when the
        // function takes local scope arguments.  Nested model functions are
        // already represented as CompositeFunctions and cannot be referenced
        // from another composite wrapper, so retain their direct name.
        // Zero-argument model functions are valid global function rates and
        // need no wrapper.
        const auto* function = findModelFunction(model, rate.name());
        return function != nullptr && !function->getArgs().empty() &&
               !expressionContainsModelFunctionReference(function->getExpression(), model);
    }
    if (isCall) {
        const auto name = lowercaseName(rate.name());
        if ((name == "functionproduct" && rate.args().size() == 2) ||
            (name == "mm" && rate.args().size() == 2) ||
            (name == "arrhenius" && rate.args().size() >= 2) ||
            (name == "sat" && rate.args().size() >= 2) ||
            (name == "hill" && rate.args().size() == 3)) {
            return false;
        }
    }
    double unused = 0.0;
    return !expressionCanEvaluateStatically(rate, model, unused);
}

std::string generatedDynamicRateFunctionName(const std::string& reactionId) {
    return "__bng3_reaction_rate_" + reactionId;
}

// Keep RateLaw type selection shared between serialization and the TotalRate
// compatibility wrapper check below.
std::string xmlRateLawType(const ast::Model& model, const ast::Expression& rate) {
    const bool isCall = rate.kind() == ast::ExpressionKind::Function ||
                        rate.kind() == ast::ExpressionKind::ObservableRef;
    const bool explicitFunctionProduct =
        isCall && lowercaseName(rate.name()) == "functionproduct" && rate.args().size() == 2;
    const bool rawLocalFunctionProduct =
        isBoundedRawLocalFunctionProduct(model, rate);
    if (needsGeneratedDynamicRateFunction(model, rate)) return "Function";
    if (explicitFunctionProduct || rawLocalFunctionProduct) return "FunctionProduct";
    if (findModelFunction(model, rate.name()) != nullptr) return "Function";
    if (isCall && lowercaseName(rate.name()) == "mm" && rate.args().size() == 2) {
        return "MM";
    }
    if (isCall && lowercaseName(rate.name()) == "arrhenius" &&
        rate.args().size() >= 2) {
        return "Arrhenius";
    }
    if (isCall && lowercaseName(rate.name()) == "sat" && rate.args().size() >= 2) {
        return "Sat";
    }
    if (isCall && lowercaseName(rate.name()) == "hill" && rate.args().size() == 3) {
        return "Hill";
    }
    return "Ele";
}

// The TotalRate modifier's spelling belongs to the shared capability owner,
// so this writer cannot disagree with the engine about which rules state a
// complete macroscopic rate.
bool ruleIsTotalRate(const ast::ReactionRule& rule) {
    return bng::compile::hasTotalRateModifier(rule.getModifiers());
}

// BNG2 forces an elementary rate into a generated zero-argument function when
// TotalRate is present. Rates already represented by another XML type need no
// wrapper.
bool needsTotalRateFunctionWrapper(const ast::Model& model,
                                   const ast::ReactionRule& rule,
                                   const ast::Expression& rate) {
    return ruleIsTotalRate(rule) &&
           xmlRateLawType(model, rate) == "Ele";
}

} // anonymous namespace

std::string XmlWriter::write(const ast::Model& model, const engine::GeneratedNetwork* network,
                             bool retainRateExpressions) {
    if (network) {
        engine::requireNoDelayedSemantics(model, *network, "BNG-XML export");
    } else {
        engine::requireNoDelayedRuleSemantics(model, "BNG-XML export");
    }
    compile::requireNoNativeEvents(model, "BNG-XML export");
    if (compile::featuresUsed(model).contains(compile::Feature::Units)) {
        throw std::runtime_error(
            "BNG-XML export cannot preserve physical unit annotations; "
            "unit-aware models are unsupported by BNG-XML");
    }
    std::ostringstream xml;

    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    xml << "<!-- Created by BioNetGen C++ -->\n";
    xml << "<sbml xmlns=\"http://www.sbml.org/sbml/level3\" level=\"3\" version=\"1\">\n";
    xml << "  <model id=\"" << escapeXml(model.getModelName()) << "\"";
    const auto numberPerQuantity = model.getOptions().find("NumberPerQuantityUnit");
    if (numberPerQuantity != model.getOptions().end()) {
        xml << " NumberPerQuantityUnit=\"" << escapeXml(numberPerQuantity->second) << "\"";
    }
    xml << ">\n";

    xml << writeParameters(model);
    xml << writeMoleculeTypes(model);
    xml << writeCompartments(model);
    xml << writeSpecies(model, network);
    xml << writeReactionRules(model, retainRateExpressions);
    xml << writeObservables(model);
    xml << writeFunctions(model);
    xml << writeEnergyPatterns(model);
    xml << writeBarrierPatterns(model);

    xml << "  </model>\n";
    xml << "</sbml>\n";

    return xml.str();
}

std::string XmlWriter::writeStructural(const ast::Model& model, const engine::GeneratedNetwork* network) {
    // Allow delayed semantics to pass for structural consumers (modelapi).
    // Delay metadata is not represented in this XML form; execution must use
    // the native parsed/compiled model paths.
    compile::requireNoNativeEvents(model, "BNG-XML export");
    std::ostringstream xml;

    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    xml << "<!-- Created by BioNetGen C++ -->\n";
    xml << "<sbml xmlns=\"http://www.sbml.org/sbml/level3\" level=\"3\" version=\"1\">\n";
    xml << "  <model id=\"" << escapeXml(model.getModelName()) << "\"";
    const auto numberPerQuantity = model.getOptions().find("NumberPerQuantityUnit");
    if (numberPerQuantity != model.getOptions().end()) {
        xml << " NumberPerQuantityUnit=\"" << escapeXml(numberPerQuantity->second) << "\"";
    }
    xml << ">\n";

    xml << writeParameters(model);
    xml << writeMoleculeTypes(model);
    xml << writeCompartments(model);
    xml << writeSpecies(model, network);
    xml << writeReactionRules(model, false);
    xml << writeObservables(model);
    xml << writeFunctions(model);
    xml << writeEnergyPatterns(model);
    xml << writeBarrierPatterns(model);

    xml << "  </model>\n";
    xml << "</sbml>\n";

    return xml.str();
}

std::string XmlWriter::writeParameters(const ast::Model& model) {
    std::ostringstream xml;
    xml << std::setprecision(17);
    xml << "    <ListOfParameters>\n";

    for (const auto& param : model.getParameters().all()) {
        double value = param.getValue();
        if (model.getParameters().isTimeDependent(param.getName())) {
            try {
                value = model.getParameters().evaluate(param.getName(), 0.0);
            } catch (...) {
                value = param.getValue();
            }
        }
        xml << "      <Parameter id=\"" << escapeXml(param.getName())
            << "\" type=\"Constant\""
            << " value=\"" << value
            << "\" expr=\"" << escapeXml(param.getExpression().toString()) << "\"/>\n";
    }

    xml << "    </ListOfParameters>\n";
    return xml.str();
}

std::string XmlWriter::writeMoleculeTypes(const ast::Model& model) {
    std::ostringstream xml;
    xml << "    <ListOfMoleculeTypes>\n";

    std::vector<const ast::MoleculeType*> moleculeTypes;
    moleculeTypes.reserve(model.getMoleculeTypes().size());
    for (const auto& mt : model.getMoleculeTypes()) {
        moleculeTypes.push_back(&mt);
    }
    std::sort(moleculeTypes.begin(), moleculeTypes.end(),
              [](const auto* left, const auto* right) {
                  return left->getName() < right->getName();
              });

    for (const auto* mtPtr : moleculeTypes) {
        const auto& mt = *mtPtr;
        xml << "      <MoleculeType id=\"" << escapeXml(mt.getName()) << "\"";
        if (mt.isPopulation()) {
            xml << " population=\"1\"/>\n";
            continue;
        }
        xml << ">\n";
        xml << "        <ListOfComponentTypes>\n";

        for (const auto& comp : mt.getComponents()) {
            xml << "          <ComponentType id=\"" << escapeXml(comp.name) << "\"";
            if (!comp.allowedStates.empty()) {
                xml << ">\n";
                xml << "            <ListOfAllowedStates>\n";
                for (const auto& state : comp.allowedStates) {
                    // `?` is a pattern wildcard, not a constructible state.
                    // NFinput::initMoleculeTypes ignores PLUS/MINUS while
                    // classifying numeric sites, but treats an emitted `?`
                    // as a string state and therefore changes the runtime
                    // representation of inferred integer components.
                    if (state == "?") {
                        continue;
                    }
                    xml << "              <AllowedState id=\"" << escapeXml(state) << "\"/>\n";
                }
                xml << "            </ListOfAllowedStates>\n";
                xml << "          </ComponentType>\n";
            } else {
                xml << "/>\n";
            }
        }

        xml << "        </ListOfComponentTypes>\n";
        xml << "      </MoleculeType>\n";
    }

    xml << "    </ListOfMoleculeTypes>\n";
    return xml.str();
}

std::string XmlWriter::writeCompartments(const ast::Model& model) {
    std::ostringstream xml;
    if (model.getCompartments().empty()) return {};

    xml << std::setprecision(17);
    xml << "    <ListOfCompartments>\n";

    for (const auto& comp : model.getCompartments()) {
        xml << "      <Compartment id=\"" << escapeXml(comp.getName())
            << "\" spatialDimensions=\"" << comp.getDimension()
            << "\" size=\"" << comp.getVolume() << "\"";
        if (const auto& expression = comp.getVolumeExpression();
            expression.has_value()) {
            if (expression->kind() == ast::ExpressionKind::Identifier &&
                model.getParameters().contains(expression->name())) {
                // Plain parameter-backed volume: the attribute names a real
                // System parameter, which native NFsim already understands.
                xml << " sizeParameter=\"" << escapeXml(expression->name()) << "\"";
            } else if (!expression->getDependencies().empty()) {
                // General arithmetic volume expression with parameter
                // dependencies: keep the provenance so a reader can refresh the
                // size when any referenced parameter changes instead of
                // snapshotting the numeric size attribute.  A constant
                // expression stays a plain numeric size.
                xml << " sizeExpression=\"" << escapeXml(expression->toString()) << "\"";
            }
        }
        if (!comp.getParent().empty()) {
            xml << " outside=\"" << escapeXml(comp.getParent()) << "\"";
        }
        xml << "/>\n";
    }

    xml << "    </ListOfCompartments>\n";
    return xml.str();
}

std::string XmlWriter::writeSpecies(const ast::Model& model, const engine::GeneratedNetwork* network) {
    std::ostringstream xml;
    xml << std::setprecision(17);
    xml << "    <ListOfSpecies>\n";

    const auto markPopulationName = [&](std::string name, const ParsedPattern& pattern) {
        if (pattern.molecules.size() != 1 || !pattern.molecules.front().components.empty()) {
            return name;
        }
        const auto type = std::find_if(
            model.getMoleculeTypes().begin(), model.getMoleculeTypes().end(),
            [&](const auto& moleculeType) {
                return moleculeType.getName() == pattern.molecules.front().name;
            });
        if (type != model.getMoleculeTypes().end() && type->isPopulation() &&
            (name.size() < 2 || name.compare(name.size() - 2, 2, "()") != 0)) {
            name += "()";
        }
        return name;
    };

    if (network) {
        for (std::size_t i = 0; i < network->species.size(); ++i) {
            const auto& species = network->species.get(i);
            std::string spId = "S" + std::to_string(i + 1);
            std::string patternStr = species.getSpeciesGraph().toString();
            auto parsed = parsePattern(patternStr);
            if (!species.getCompartment().empty()) {
                parsed.compartment = species.getCompartment();
            }
            if (!parsed.compartment.empty()) {
                patternStr = patternToBngl(parsed, species.isConstant());
            }
            patternStr = markPopulationName(std::move(patternStr), parsed);

            xml << "      <Species id=\"" << spId
                << "\" concentration=\"" << species.getAmount()
                << "\" name=\"" << escapeXml(patternStr) << "\"";
            if (species.isConstant()) {
                xml << " Fixed=\"1\"";
            }
            if (!parsed.compartment.empty()) {
                xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
            }
            xml << ">\n";

            // Serialize species pattern
            xml << patternToXml(parsed, spId, "        ");

            xml << "      </Species>\n";
        }
    } else {
        for (std::size_t i = 0; i < model.getSeedSpecies().size(); ++i) {
            const auto& seed = model.getSeedSpecies()[i];
            std::string spId = "S" + std::to_string(i + 1);

            // BNG2 parses seed species as concrete SpeciesGraphs and applies
            // its quasi-canonical molecule/component ordering before XML
            // serialization.  Canonicalize the parsed raw seed rather than
            // serializing the AST graph directly: pattern graphs retain
            // wildcard states for omitted seed states and their molecule
            // nodes do not carry every source-level compartment spelling.
            auto parsed = parsePattern(seed.getPattern());
            if (!seed.getCompartment().empty()) {
                parsed.compartment = seed.getCompartment();
            }
            canonicalizeParsedPattern(parsed);
            const std::string patternStr = markPopulationName(
                patternToBngl(parsed, seed.isConstant()), parsed);

            auto amountValue = seed.getAmount().evaluate([&](const std::string& name) {
                return model.getParameters().evaluate(name);
            }, 0.0);

            xml << "      <Species id=\"" << spId
                << "\" concentration=\"" << amountValue
                << "\" name=\"" << escapeXml(patternStr) << "\"";
            if (seed.isConstant()) {
                xml << " Fixed=\"1\"";
            }
            // NFsim seeds molecules into this compartment unless a Molecule
            // carries its own; BNG2 emits the species-level compartment here.
            if (!parsed.compartment.empty()) {
                xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
            }
            xml << ">\n";

            xml << patternToXml(parsed, spId, "        ");

            xml << "      </Species>\n";
        }
    }

    xml << "    </ListOfSpecies>\n";
    return xml.str();
}

std::string XmlWriter::writeReactionRules(const ast::Model& model, bool retainRateExpressions) {
    std::ostringstream xml;
    xml << "    <ListOfReactionRules>\n";

    const auto lowercase = [](std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return value;
    };
    const auto hasModifier = [&](const std::vector<std::string>& modifiers,
                                 const std::string& wanted) {
        const auto needle = lowercase(wanted);
        return std::any_of(modifiers.begin(), modifiers.end(), [&](const auto& modifier) {
            return lowercase(modifier) == needle;
        });
    };
    const auto modelFunction = [&](const std::string& name) -> const ast::Function* {
        const auto found = std::find_if(
            model.getFunctions().begin(), model.getFunctions().end(),
            [&](const auto& function) { return function.getName() == name; });
        return found == model.getFunctions().end() ? nullptr : &*found;
    };
    const auto moleculeId = [](const std::string& rrId, bool product,
                               const ast::ReactionRule::ComponentRef& ref) {
        return rrId + (product ? "_PP" : "_RP") +
               std::to_string(ref.patternIndex + 1) + "_M" +
               std::to_string(ref.moleculeIndex + 1);
    };
    const auto componentId = [&](const std::string& rrId, bool product,
                                 const ast::ReactionRule::ComponentRef& ref) {
        return moleculeId(rrId, product, ref) + "_C" +
               std::to_string(ref.componentIndex + 1);
    };
    const auto symbolTable = compile::SymbolTable::fromModel(model);
    const auto scopedObjectId = [&](const ast::ReactionRule& rule,
                                    const std::string& diagnosticRuleName,
                                    const std::string& rrId,
                                    const std::string& argument,
                                    const compile::CompiledRuleDirection& direction,
                                    const std::vector<compile::Diagnostic>& diagnostics) {
        const auto ambiguous = std::any_of(
            diagnostics.begin(), diagnostics.end(), [&](const auto& diagnostic) {
                return diagnostic.category == compile::ValidationCategory::Rules &&
                       diagnostic.entity == diagnosticRuleName &&
                       diagnostic.message == "local scope identifier '" + argument +
                                                 "' is ambiguous across reactant patterns/molecules";
            });
        if (ambiguous) {
            throw std::runtime_error("dynamic rate argument '" + argument +
                                     "' has an ambiguous scoped reactant");
        }

        const auto* scope = direction.findLocalScope(argument);
        if (scope == nullptr || scope->side != compile::PatternSide::Reactant ||
            scope->patternIndex >= rule.getReactants().size()) {
            throw std::runtime_error("dynamic rate argument '" + argument +
                                     "' has no scoped reactant");
        }
        const auto parsed = parsePattern(rule.getReactants()[scope->patternIndex]);
        if (scope->kind == compile::LocalScopeKind::Species) {
            if (parsed.scopeLabel != argument) {
                throw std::runtime_error("species-scoped rate argument '" + argument +
                                         "' has no XML species-pattern label");
            }
            return rrId + "_RP" + std::to_string(scope->patternIndex + 1);
        }
        if (!scope->moleculeOccurrence.has_value() ||
            *scope->moleculeOccurrence >= parsed.molecules.size() ||
            parsed.molecules[*scope->moleculeOccurrence].label != argument) {
            throw std::runtime_error("molecule-scoped rate argument '" + argument +
                                     "' has no XML molecule anchor");
        }
        return rrId + "_RP" + std::to_string(scope->patternIndex + 1) + "_M" +
               std::to_string(*scope->moleculeOccurrence + 1);
    };

    const auto writeRateLaw = [&](const ast::ReactionRule& rule,
                                  const std::string& diagnosticRuleName,
                                  const std::string& rrId,
                                  const ast::Expression& rawRate,
                                  const compile::CompiledRuleDirection& direction,
                                  const std::vector<compile::Diagnostic>& diagnostics) {
        const ast::Expression rate =
            inlineNonLocalFunctionCalls(rawRate, model, &direction);
        const bool totalRateFunctionWrapper =
            needsTotalRateFunctionWrapper(model, rule, rate);
        const bool generatedRateFunction =
            needsGeneratedDynamicRateFunction(model, rate) || totalRateFunctionWrapper;
        const auto* declaredFunction = modelFunction(rate.name());
        std::vector<std::string> generatedArguments;
        if (generatedRateFunction && !totalRateFunctionWrapper) {
            std::set<std::string> seenArguments;
            std::string diagnostic;
            if (!collectDynamicRateArguments(
                    rate, model, generatedArguments, seenArguments, diagnostic)) {
                throw std::runtime_error(diagnostic);
            }
        }
        std::string type = xmlRateLawType(model, rate);
        if (totalRateFunctionWrapper) type = "Function";

        xml << "        <RateLaw id=\"" << rrId << "_RateLaw\" type=\"" << type
            << "\" totalrate=\""
            << (ruleIsTotalRate(rule) ? "1" : "0") << "\"";
        // Signed reservoir work travels with the rate law because it modifies
        // dG rather than the rule's structure. Emitted only when present, so
        // ordinary models produce byte-identical XML.
        if (rule.hasDrivingWork()) {
            xml << " drivingWork=\"" << escapeXml(rule.drivingWorkExpression().toString())
                << "\"";
        }
        if (type == "FunctionProduct") {
            const auto writeOperand = [&](const ast::Expression& operand,
                                           const char* functionAttribute,
                                           const char* argumentListName) {
                if (operand.kind() != ast::ExpressionKind::Function &&
                    operand.kind() != ast::ExpressionKind::ObservableRef) {
                    throw std::runtime_error(
                        "FunctionProduct XML operands must be function calls");
                }
                const auto* function = modelFunction(operand.name());
                if (function == nullptr || function->getArgs().size() != 1 ||
                    operand.args().size() != 1 ||
                    operand.args().front().kind() != ast::ExpressionKind::Identifier) {
                    throw std::runtime_error(
                        "FunctionProduct XML operands must call one-argument local functions");
                }
                xml << " " << functionAttribute << "=\""
                    << escapeXml(operand.name()) << "\"";
                return std::make_pair(operand.args().front().name(), argumentListName);
            };
            const auto argument1 = writeOperand(rate.args()[0], "name1", "ListOfArguments1");
            const auto argument2 = writeOperand(rate.args()[1], "name2", "ListOfArguments2");
            xml << ">\n";
            const auto writeArguments = [&](const std::pair<std::string, const char*>& argument) {
                const auto value = scopedObjectId(
                    rule, diagnosticRuleName, rrId, argument.first, direction, diagnostics);
                xml << "          <" << argument.second << ">\n"
                    << "            <Argument id=\"" << escapeXml(argument.first)
                    << "\" type=\"ObjectReference\" value=\""
                    << escapeXml(value) << "\"/>\n"
                    << "          </" << argument.second << ">\n";
            };
            writeArguments(argument1);
            writeArguments(argument2);
            xml << "        </RateLaw>\n";
            return;
        }
        if (type == "Function") {
            const auto functionName = generatedRateFunction
                                           ? generatedDynamicRateFunctionName(rrId)
                                           : rate.name();
            xml << " name=\"" << escapeXml(functionName) << "\">\n";
            xml << "          <ListOfArguments>\n";
            // The RateLaw binds the call-site tags, while the Function
            // definition declares its own formal argument names.
            std::vector<std::string> callSiteArguments;
            if (!generatedRateFunction &&
                (rate.kind() == ast::ExpressionKind::Function ||
                 rate.kind() == ast::ExpressionKind::ObservableRef)) {
                for (const auto& arg : rate.args()) {
                    if (arg.kind() == ast::ExpressionKind::Identifier) {
                        callSiteArguments.push_back(arg.name());
                    }
                }
            }
            const std::vector<std::string>& arguments = generatedRateFunction
                ? generatedArguments
                : (!callSiteArguments.empty()
                       ? callSiteArguments
                       : (declaredFunction != nullptr ? declaredFunction->getArgs()
                                                      : generatedArguments));
            for (const auto& argument : arguments) {
                const auto value = scopedObjectId(
                    rule, diagnosticRuleName, rrId, argument, direction, diagnostics);
                xml << "            <Argument id=\"" << escapeXml(argument)
                    << "\" type=\"ObjectReference\" value=\""
                    << escapeXml(value) << "\"/>\n";
            }
            xml << "          </ListOfArguments>\n";
            xml << "        </RateLaw>\n";
            return;
        }

        xml << ">\n";
        xml << "          <ListOfRateConstants>\n";
        if (type == "MM" || type == "Arrhenius" || type == "Sat" || type == "Hill") {
            for (const auto& argument : rate.args()) {
                if (type != "Arrhenius") {
                    double staticValue = 0.0;
                    const bool staticallyEvaluable =
                        expressionCanEvaluateStatically(argument, model, staticValue);
                    if (!staticallyEvaluable) {
                        throw std::runtime_error(
                            "BNG-XML export cannot represent non-static " + type +
                            " rate law argument '" + argument.toString() +
                            "' in rule '" + diagnosticRuleName + "'");
                    }
                    const bool numericConstant =
                        argument.kind() != ast::ExpressionKind::Identifier &&
                        staticallyEvaluable;
                    std::string value = argument.toString();
                    if (numericConstant) {
                        std::ostringstream numeric;
                        numeric << std::setprecision(17) << staticValue;
                        value = numeric.str();
                    }
                    xml << "            <RateConstant value=\"" << escapeXml(value) << "\"";
                    if (retainRateExpressions && numericConstant &&
                        !argument.getDependencies().empty()) {
                        xml << " bng3Expression=\"" << escapeXml(argument.toString()) << "\"";
                    }
                    xml << "/>\n";
                } else {
                    xml << "            <RateConstant value=\""
                        << escapeXml(argument.toString()) << "\"/>\n";
                }
            }
        } else {
            double staticValue = 0.0;
            const bool staticallyEvaluable =
                expressionCanEvaluateStatically(rate, model, staticValue);
            const bool numericConstant =
                rate.kind() != ast::ExpressionKind::Identifier &&
                staticallyEvaluable;
            std::string value = rate.toString();
            if (numericConstant) {
                std::ostringstream numeric;
                numeric << std::setprecision(17) << staticValue;
                value = numeric.str();
            }

            // Native NFsim reads the numeric snapshot. Embedded NFcore
            // also retains parameter-dependent expressions for stage updates.
            xml << "            <RateConstant value=\"" << escapeXml(value) << "\"";
            if (retainRateExpressions && numericConstant && !rate.getDependencies().empty()) {
                xml << " bng3Expression=\"" << escapeXml(rate.toString()) << "\"";
            }
            xml << "/>\n";
        }
        xml << "          </ListOfRateConstants>\n";
        xml << "        </RateLaw>\n";
    };

    const auto writeRule = [&](const ast::ReactionRule& rule,
                               const std::string& diagnosticRuleName,
                               const std::string& rrId,
                               const ast::Expression* rate,
                               const compile::CompiledRuleDirection& direction,
                               const std::vector<compile::Diagnostic>& diagnostics,
                               bool isReverse = false) {
        const bool isArrheniusRate =
            rate != nullptr && rate->kind() == ast::ExpressionKind::Function &&
            lowercase(rate->name()) == "arrhenius" && rate->args().size() >= 2;
        std::string xmlRuleName = rule.getLabel().empty()
            ? rule.getRuleName() : rule.getLabel();
        if (!xmlRuleName.empty() && xmlRuleName.back() == ':') xmlRuleName.pop_back();
        xml << "      <ReactionRule id=\"" << rrId
            << "\" name=\"" << escapeXml(xmlRuleName) << "\"";
        const bool isTotalRate = compile::isTotalRateRule(rule);
        bool hasAsymmetricReactantFilter = false;
        if (!isTotalRate && direction.reactantPatterns.size() > 1) {
            std::map<std::size_t, std::set<std::pair<bool, std::string>>> reactantFilterSets;
            for (const auto& modifier : rule.getModifiers()) {
                if (!isReactionFilterModifier(modifier)) continue;
                ParsedReactionFilter filter;
                std::string diag;
                if (parseReactionFilterModifier(modifier, filter, diag) && !filter.products) {
                    for (const auto& pat : filter.patterns) {
                        reactantFilterSets[filter.patternIndex].emplace(filter.include, pat);
                    }
                }
            }
            for (std::size_t i = 0; i < direction.reactantPatterns.size(); ++i) {
                for (std::size_t j = i + 1; j < direction.reactantPatterns.size(); ++j) {
                    if (direction.reactantPatterns[i] == direction.reactantPatterns[j]) {
                        if (rule.isReactantMatchOnce(i) != rule.isReactantMatchOnce(j)) {
                            hasAsymmetricReactantFilter = true;
                        }
                        if (!reactantFilterSets.empty()) {
                            const auto itI = reactantFilterSets.find(i);
                            const auto itJ = reactantFilterSets.find(j);
                            const bool emptyI = itI == reactantFilterSets.end();
                            const bool emptyJ = itJ == reactantFilterSets.end();
                            if (emptyI != emptyJ || (!emptyI && itI->second != itJ->second)) {
                                hasAsymmetricReactantFilter = true;
                            }
                        }
                    }
                }
            }
        }
        // Compute exact intra-pattern rule automorphism symmetry factor
        // |Stab(RxnCenter)| / |RuleGroup| across all mutation kinds
        // (multi-bond cleavage, cyclic rings, symmetric DeleteMolecules,
        // disjoint homodimerization/state-change, and identical-site mutations).
        const auto computeIntraPatternSymmetryFactor =
            [&](const compile::CompiledRuleDirection& dir, std::size_t pi) -> double {
                if (pi >= dir.reactantPatterns.size()) return 1.0;
                const auto& pattern = dir.reactantPatterns[pi];
                const std::size_t n = pattern.molecules().size();
                if (n == 0 || n > 8) return 1.0;

                using SiteCoord = std::pair<std::size_t, std::size_t>;
                using SiteSig = std::tuple<std::string, std::string, int>;
                using SiteEdge = std::pair<SiteCoord, SiteCoord>;
                using ExtRef = std::tuple<int, std::size_t, std::size_t, std::size_t>;
                using CrossEdge = std::pair<SiteCoord, ExtRef>;
                using StateMut = std::tuple<std::size_t, std::size_t, std::string>;
                using CompMut = std::pair<std::size_t, std::string>;

                auto canonEdge = [](SiteCoord a, SiteCoord b) -> SiteEdge {
                    return a <= b ? SiteEdge{a, b} : SiteEdge{b, a};
                };

                std::set<std::size_t> rxnCenterMols;
                std::set<SiteCoord> rxnCenterSites;
                std::vector<SiteEdge> baseAddBonds;
                std::vector<SiteEdge> baseDeleteBonds;
                std::vector<CrossEdge> baseCrossAddBonds;
                std::vector<CrossEdge> baseCrossDeleteBonds;
                std::vector<StateMut> baseStateMuts;
                std::set<std::size_t> baseDeletedMols;
                std::vector<CompMut> baseCompMuts;

                auto inThisPattern = [&](const compile::PatternSiteRef& ref) {
                    return ref.side == compile::PatternSide::Reactant &&
                           ref.patternIndex == pi &&
                           ref.moleculeIndex < n &&
                           ref.siteIndex < pattern.molecules()[ref.moleculeIndex].sites.size();
                };
                auto makeExtRef = [](const compile::PatternSiteRef& ref) -> ExtRef {
                    return ExtRef{static_cast<int>(ref.side), ref.patternIndex,
                                  ref.moleculeIndex, ref.siteIndex};
                };

                for (const auto& mut : dir.mutations) {
                    switch (mut.kind) {
                    case compile::MutationKind::AddBond: {
                        const bool srcIn = inThisPattern(mut.source);
                        const bool dstIn = inThisPattern(mut.partner);
                        if (srcIn && dstIn) {
                            const SiteCoord a{mut.source.moleculeIndex, mut.source.siteIndex};
                            const SiteCoord b{mut.partner.moleculeIndex, mut.partner.siteIndex};
                            baseAddBonds.push_back(canonEdge(a, b));
                            rxnCenterSites.insert(a);
                            rxnCenterSites.insert(b);
                        } else if (srcIn) {
                            const SiteCoord a{mut.source.moleculeIndex, mut.source.siteIndex};
                            baseCrossAddBonds.emplace_back(a, makeExtRef(mut.partner));
                            rxnCenterSites.insert(a);
                        } else if (dstIn) {
                            const SiteCoord b{mut.partner.moleculeIndex, mut.partner.siteIndex};
                            baseCrossAddBonds.emplace_back(b, makeExtRef(mut.source));
                            rxnCenterSites.insert(b);
                        }
                        break;
                    }
                    case compile::MutationKind::DeleteBond: {
                        const bool srcIn = inThisPattern(mut.source);
                        const bool dstIn = inThisPattern(mut.partner);
                        if (srcIn && dstIn) {
                            const SiteCoord a{mut.source.moleculeIndex, mut.source.siteIndex};
                            const SiteCoord b{mut.partner.moleculeIndex, mut.partner.siteIndex};
                            baseDeleteBonds.push_back(canonEdge(a, b));
                            rxnCenterSites.insert(a);
                            rxnCenterSites.insert(b);
                        } else if (srcIn) {
                            const SiteCoord a{mut.source.moleculeIndex, mut.source.siteIndex};
                            baseCrossDeleteBonds.emplace_back(a, makeExtRef(mut.partner));
                            rxnCenterSites.insert(a);
                        } else if (dstIn) {
                            const SiteCoord b{mut.partner.moleculeIndex, mut.partner.siteIndex};
                            baseCrossDeleteBonds.emplace_back(b, makeExtRef(mut.source));
                            rxnCenterSites.insert(b);
                        }
                        break;
                    }
                    case compile::MutationKind::ChangeState: {
                        if (inThisPattern(mut.source)) {
                            const SiteCoord a{mut.source.moleculeIndex, mut.source.siteIndex};
                            baseStateMuts.emplace_back(a.first, a.second, mut.newState);
                            rxnCenterSites.insert(a);
                        }
                        break;
                    }
                    case compile::MutationKind::DeleteMolecule: {
                        if (mut.source.side == compile::PatternSide::Reactant &&
                            mut.source.patternIndex == pi &&
                            mut.source.moleculeIndex < n) {
                            baseDeletedMols.insert(mut.source.moleculeIndex);
                            rxnCenterMols.insert(mut.source.moleculeIndex);
                        }
                        break;
                    }
                    default:
                        break;
                    }
                }
                // Pure degradation with DeleteMolecules deletes every molecule
                // in the pattern even though ReactionRule::initialize() leaves
                // mutations empty.
                if (rule.getProducts().empty() && dir.mutations.empty() &&
                    hasModifier(rule.getModifiers(), "DeleteMolecules")) {
                    for (std::size_t m = 0; m < n; ++m) {
                        baseDeletedMols.insert(m);
                        rxnCenterMols.insert(m);
                    }
                }
                // Cross-bonds between reactant sites and newly synthesized
                // product molecules also pin their reactant endpoint.
                for (const auto& [rRef, pRef] : rule.getCrossBonds()) {
                    if (rRef.patternIndex == pi && rRef.moleculeIndex < n &&
                        rRef.componentIndex < pattern.molecules()[rRef.moleculeIndex].sites.size()) {
                        const SiteCoord a{rRef.moleculeIndex, rRef.componentIndex};
                        baseCrossAddBonds.emplace_back(
                            a, ExtRef{static_cast<int>(compile::PatternSide::Product),
                                      pRef.patternIndex, pRef.moleculeIndex, pRef.componentIndex});
                        rxnCenterSites.insert(a);
                    }
                }
                // Molecule compartment transport.
                if (pi < rule.getReactants().size()) {
                    const auto parsedReact = parsePattern(rule.getReactants()[pi]);
                    for (const auto& [pRef, rRef] : rule.getMoleculeMappings()) {
                        if (rRef.patternIndex != pi || rRef.moleculeIndex >= n) continue;
                        if (pRef.patternIndex >= rule.getProducts().size()) continue;
                        const auto parsedProd = parsePattern(rule.getProducts()[pRef.patternIndex]);
                        const auto getComp = [](const ParsedPattern& p, std::size_t mi) {
                            if (mi < p.molecules.size() && !p.molecules[mi].compartment.empty()) {
                                return p.molecules[mi].compartment;
                            }
                            return p.compartment;
                        };
                        const std::string fromC = getComp(parsedReact, rRef.moleculeIndex);
                        const std::string toC = getComp(parsedProd, pRef.moleculeIndex);
                        if (!toC.empty() && fromC != toC) {
                            baseCompMuts.emplace_back(rRef.moleculeIndex, toC);
                            rxnCenterMols.insert(rRef.moleculeIndex);
                        }
                    }
                }
                if (rxnCenterMols.empty() && rxnCenterSites.empty()) return 1.0;

                // Preserve per-molecule scope labels if present.
                std::vector<std::string> molLabels(n);
                if (pi < rule.getReactants().size()) {
                    const auto parsedReact = parsePattern(rule.getReactants()[pi]);
                    for (std::size_t m = 0; m < n && m < parsedReact.molecules.size(); ++m) {
                        molLabels[m] = parsedReact.molecules[m].label;
                    }
                }

                // Partition each molecule's sites into active (bonded or in
                // rxnCenterSites) vs pure-context unbonded sites. Pure-context
                // unbonded sites permute identically in RuleGroup and
                // Stab(RxnCenter), so they cancel in the ratio and only need
                // multiset equality across mapped molecules.
                std::map<std::size_t, std::vector<SiteCoord>> bondGroups;
                std::vector<std::vector<SiteSig>> pureContextSigs(n);
                std::vector<std::vector<std::size_t>> activeSites(n);
                std::vector<std::vector<SiteSig>> activeSiteSigs(n);
                for (std::size_t m = 0; m < n; ++m) {
                    const auto& mol = pattern.molecules()[m];
                    for (std::size_t s = 0; s < mol.sites.size(); ++s) {
                        const auto& site = mol.sites[s];
                        const SiteSig sig{site.componentName, site.stateConstraint,
                                          static_cast<int>(site.bondKind)};
                        if (site.bondKind == compile::BondConstraintKind::Exact) {
                            bondGroups[site.bondGroup.value].emplace_back(m, s);
                            activeSites[m].push_back(s);
                            activeSiteSigs[m].push_back(sig);
                        } else if (rxnCenterSites.count({m, s}) != 0) {
                            activeSites[m].push_back(s);
                            activeSiteSigs[m].push_back(sig);
                        } else {
                            pureContextSigs[m].push_back(sig);
                        }
                    }
                    std::sort(pureContextSigs[m].begin(), pureContextSigs[m].end());
                }
                std::vector<SiteEdge> baseBonds;
                for (const auto& [group, eps] : bondGroups) {
                    (void)group;
                    if (eps.size() != 2) continue;
                    baseBonds.push_back(canonEdge(eps[0], eps[1]));
                }
                std::sort(baseBonds.begin(), baseBonds.end());
                std::sort(baseAddBonds.begin(), baseAddBonds.end());
                std::sort(baseDeleteBonds.begin(), baseDeleteBonds.end());
                std::sort(baseCrossAddBonds.begin(), baseCrossAddBonds.end());
                std::sort(baseCrossDeleteBonds.begin(), baseCrossDeleteBonds.end());
                std::sort(baseStateMuts.begin(), baseStateMuts.end());
                std::sort(baseCompMuts.begin(), baseCompMuts.end());

                // Safety bound on total active site permutations.
                std::size_t maxSiteBranches = 1;
                for (std::size_t m = 0; m < n; ++m) {
                    std::map<SiteSig, std::size_t> counts;
                    for (const auto& sig : activeSiteSigs[m]) ++counts[sig];
                    for (const auto& [sig, c] : counts) {
                        (void)sig;
                        for (std::size_t k = 2; k <= c; ++k) {
                            maxSiteBranches *= k;
                            if (maxSiteBranches > 4096) return 1.0;
                        }
                    }
                }

                std::size_t ruleGroupCount = 0;
                std::size_t stabCount = 0;
                std::vector<std::size_t> molPerm(n);
                std::iota(molPerm.begin(), molPerm.end(), 0);
                std::vector<std::vector<std::size_t>> siteMap(n);

                auto checkCompleteAutomorphism = [&]() {
                    auto mapCoord = [&](SiteCoord c) -> SiteCoord {
                        return {molPerm[c.first], siteMap[c.first][c.second]};
                    };
                    if (!baseBonds.empty()) {
                        std::vector<SiteEdge> mapped;
                        mapped.reserve(baseBonds.size());
                        for (const auto& e : baseBonds) {
                            mapped.push_back(canonEdge(mapCoord(e.first), mapCoord(e.second)));
                        }
                        std::sort(mapped.begin(), mapped.end());
                        if (mapped != baseBonds) return;
                    }
                    if (!baseAddBonds.empty()) {
                        std::vector<SiteEdge> mapped;
                        mapped.reserve(baseAddBonds.size());
                        for (const auto& e : baseAddBonds) {
                            mapped.push_back(canonEdge(mapCoord(e.first), mapCoord(e.second)));
                        }
                        std::sort(mapped.begin(), mapped.end());
                        if (mapped != baseAddBonds) return;
                    }
                    if (!baseDeleteBonds.empty()) {
                        std::vector<SiteEdge> mapped;
                        mapped.reserve(baseDeleteBonds.size());
                        for (const auto& e : baseDeleteBonds) {
                            mapped.push_back(canonEdge(mapCoord(e.first), mapCoord(e.second)));
                        }
                        std::sort(mapped.begin(), mapped.end());
                        if (mapped != baseDeleteBonds) return;
                    }
                    if (!baseCrossAddBonds.empty()) {
                        std::vector<CrossEdge> mapped;
                        mapped.reserve(baseCrossAddBonds.size());
                        for (const auto& ce : baseCrossAddBonds) {
                            mapped.emplace_back(mapCoord(ce.first), ce.second);
                        }
                        std::sort(mapped.begin(), mapped.end());
                        if (mapped != baseCrossAddBonds) return;
                    }
                    if (!baseCrossDeleteBonds.empty()) {
                        std::vector<CrossEdge> mapped;
                        mapped.reserve(baseCrossDeleteBonds.size());
                        for (const auto& ce : baseCrossDeleteBonds) {
                            mapped.emplace_back(mapCoord(ce.first), ce.second);
                        }
                        std::sort(mapped.begin(), mapped.end());
                        if (mapped != baseCrossDeleteBonds) return;
                    }
                    if (!baseStateMuts.empty()) {
                        std::vector<StateMut> mapped;
                        mapped.reserve(baseStateMuts.size());
                        for (const auto& sm : baseStateMuts) {
                            const auto mc = mapCoord({std::get<0>(sm), std::get<1>(sm)});
                            mapped.emplace_back(mc.first, mc.second, std::get<2>(sm));
                        }
                        std::sort(mapped.begin(), mapped.end());
                        if (mapped != baseStateMuts) return;
                    }
                    ++ruleGroupCount;
                    bool fixesCenter = true;
                    for (const std::size_t m : rxnCenterMols) {
                        if (molPerm[m] != m) {
                            fixesCenter = false;
                            break;
                        }
                    }
                    if (fixesCenter) {
                        for (const auto& sc : rxnCenterSites) {
                            if (molPerm[sc.first] != sc.first ||
                                siteMap[sc.first][sc.second] != sc.second) {
                                fixesCenter = false;
                                break;
                            }
                        }
                    }
                    if (fixesCenter) ++stabCount;
                };

                std::function<void(std::size_t)> enumerateSiteMappings = [&](std::size_t m) {
                    if (m == n) {
                        checkCompleteAutomorphism();
                        return;
                    }
                    const std::size_t tm = molPerm[m];
                    const auto& srcActive = activeSites[m];
                    const auto& dstActive = activeSites[tm];
                    if (srcActive.size() != dstActive.size()) return;
                    if (srcActive.empty()) {
                        enumerateSiteMappings(m + 1);
                        return;
                    }
                    // Group active sites on m and tm by SiteSig and enumerate
                    // all signature-preserving bijections between them.
                    std::map<SiteSig, std::vector<std::size_t>> srcBySig;
                    std::map<SiteSig, std::vector<std::size_t>> dstBySig;
                    for (std::size_t i = 0; i < srcActive.size(); ++i) {
                        srcBySig[activeSiteSigs[m][i]].push_back(srcActive[i]);
                    }
                    for (std::size_t i = 0; i < dstActive.size(); ++i) {
                        dstBySig[activeSiteSigs[tm][i]].push_back(dstActive[i]);
                    }
                    if (srcBySig.size() != dstBySig.size()) return;
                    std::vector<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>> groups;
                    for (const auto& [sig, sVec] : srcBySig) {
                        const auto dIt = dstBySig.find(sig);
                        if (dIt == dstBySig.end() || dIt->second.size() != sVec.size()) return;
                        auto dSorted = dIt->second;
                        std::sort(dSorted.begin(), dSorted.end());
                        groups.emplace_back(sVec, std::move(dSorted));
                    }
                    siteMap[m].assign(pattern.molecules()[m].sites.size(), 0);
                    std::function<void(std::size_t)> enumGroup = [&](std::size_t gi) {
                        if (gi == groups.size()) {
                            enumerateSiteMappings(m + 1);
                            return;
                        }
                        const auto& sVec = groups[gi].first;
                        auto dPerm = groups[gi].second;
                        do {
                            for (std::size_t k = 0; k < sVec.size(); ++k) {
                                siteMap[m][sVec[k]] = dPerm[k];
                            }
                            enumGroup(gi + 1);
                        } while (std::next_permutation(dPerm.begin(), dPerm.end()));
                    };
                    enumGroup(0);
                };

                do {
                    bool ok = true;
                    for (std::size_t m = 0; m < n; ++m) {
                        const auto& a = pattern.molecules()[m];
                        const auto& b = pattern.molecules()[molPerm[m]];
                        if (a.moleculeType != b.moleculeType ||
                            a.compartment != b.compartment ||
                            molLabels[m] != molLabels[molPerm[m]] ||
                            pureContextSigs[m] != pureContextSigs[molPerm[m]] ||
                            activeSites[m].size() != activeSites[molPerm[m]].size()) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    if (!baseDeletedMols.empty()) {
                        std::set<std::size_t> mappedDel;
                        for (const std::size_t m : baseDeletedMols) mappedDel.insert(molPerm[m]);
                        if (mappedDel != baseDeletedMols) continue;
                    }
                    if (!baseCompMuts.empty()) {
                        std::vector<CompMut> mappedComp;
                        mappedComp.reserve(baseCompMuts.size());
                        for (const auto& cm : baseCompMuts) {
                            mappedComp.emplace_back(molPerm[cm.first], cm.second);
                        }
                        std::sort(mappedComp.begin(), mappedComp.end());
                        if (mappedComp != baseCompMuts) continue;
                    }
                    enumerateSiteMappings(0);
                } while (std::next_permutation(molPerm.begin(), molPerm.end()));

                if (ruleGroupCount == 0 || stabCount == 0 || stabCount == ruleGroupCount) {
                    return 1.0;
                }
                return static_cast<double>(stabCount) / static_cast<double>(ruleGroupCount);
            };
        const double wholeFactor = (!isTotalRate && !hasAsymmetricReactantFilter)
            ? direction.wholeReactantPermutationFactor() : 1.0;
        double intraPatternFactor = 1.0;
        if (!isTotalRate) {
            for (std::size_t pi = 0; pi < direction.reactantPatterns.size(); ++pi) {
                intraPatternFactor *= computeIntraPatternSymmetryFactor(direction, pi);
            }
        }
        const double permutationFactor = wholeFactor * intraPatternFactor;
        // Emit explicit symmetry_factor="1" only when an asymmetric multi-reactant
        // rule has an AddBond connecting the same moleculeType and componentName
        // across two reactant patterns (where NFsim's legacy TemplateMolecule::checkSymmetry
        // could falsely apply 0.5, e.g. A(a) + A(a,b!?) -> A(a!1).A(a!1,b!?)).
        bool emitExplicitUnitSymmetry = false;
        if (!isTotalRate && permutationFactor == 1.0 &&
            direction.reactantPatterns.size() >= 2) {
            for (const auto& mut : direction.mutations) {
                if (mut.kind != compile::MutationKind::AddBond) continue;
                if (mut.source.side != compile::PatternSide::Reactant ||
                    mut.partner.side != compile::PatternSide::Reactant ||
                    mut.source.patternIndex == mut.partner.patternIndex) {
                    continue;
                }
                const auto pi1 = mut.source.patternIndex;
                const auto pi2 = mut.partner.patternIndex;
                if (pi1 >= direction.reactantPatterns.size() ||
                    pi2 >= direction.reactantPatterns.size()) {
                    continue;
                }
                const auto& pat1 = direction.reactantPatterns[pi1];
                const auto& pat2 = direction.reactantPatterns[pi2];
                if (mut.source.moleculeIndex >= pat1.molecules().size() ||
                    mut.partner.moleculeIndex >= pat2.molecules().size()) {
                    continue;
                }
                const auto& m1 = pat1.molecules()[mut.source.moleculeIndex];
                const auto& m2 = pat2.molecules()[mut.partner.moleculeIndex];
                if (m1.moleculeType != m2.moleculeType ||
                    m1.compartment != m2.compartment ||
                    mut.source.siteIndex >= m1.sites.size() ||
                    mut.partner.siteIndex >= m2.sites.size()) {
                    continue;
                }
                if (m1.sites[mut.source.siteIndex].componentName ==
                    m2.sites[mut.partner.siteIndex].componentName) {
                    emitExplicitUnitSymmetry = true;
                    break;
                }
            }
        }
        if (isReverse) {
            xml << " direction=\"-1\"";
        }
        if (permutationFactor != 1.0) {
            xml << " symmetry_factor=\"" << std::setprecision(17)
                << permutationFactor << "\"";
        } else if (emitExplicitUnitSymmetry) {
            xml << " symmetry_factor=\"1\"";
        }
        const bool matchOnceRule = hasModifier(rule.getModifiers(), "MatchOnce");
        const bool hasPerPatternMatchOnce = rule.hasAnyPatternMatchOnce();
        bool allReactantsMatchOnce = false;
        if (hasPerPatternMatchOnce && !rule.getReactants().empty()) {
            allReactantsMatchOnce = true;
            for (std::size_t idx = 0; idx < rule.getReactants().size(); ++idx) {
                if (!rule.isReactantMatchOnce(idx)) {
                    allReactantsMatchOnce = false;
                    break;
                }
            }
        }
        if ((matchOnceRule && !hasPerPatternMatchOnce) || allReactantsMatchOnce) {
            xml << " matchOnce=\"1\"";
        }
        if (isArrheniusRate) {
            // BNG2 represents a bidirectional Arrhenius rule with one rate
            // law; retain the directionality explicitly for BNG3's XML
            // compatibility loader while leaving older XML unchanged.
            xml << " energyIncludeReverse=\""
                << (rule.isBidirectional() ? "1" : "0") << "\"";
        }
        xml << ">\n";

        xml << "        <ListOfReactantPatterns>\n";
        for (std::size_t index = 0; index < rule.getReactants().size(); ++index) {
            const auto patternId = rrId + "_RP" + std::to_string(index + 1);
            const auto parsed = parsePattern(rule.getReactants()[index]);
            xml << "          <ReactantPattern id=\"" << patternId << "\"";
            if (!parsed.scopeLabel.empty()) {
                xml << " label=\"" << escapeXml(parsed.scopeLabel) << "\"";
            }
            if (!parsed.compartment.empty()) {
                xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
            }
            const bool reactantMatchOnce = hasPerPatternMatchOnce
                ? rule.isReactantMatchOnce(index)
                : matchOnceRule;
            if (reactantMatchOnce) {
                xml << " matchOnce=\"1\"";
            }
            xml << ">\n" << patternToXml(parsed, patternId, "            ")
                << "          </ReactantPattern>\n";
        }
        xml << "        </ListOfReactantPatterns>\n";

        xml << "        <ListOfProductPatterns>\n";
        for (std::size_t index = 0; index < rule.getProducts().size(); ++index) {
            const auto patternId = rrId + "_PP" + std::to_string(index + 1);
            const auto parsed = parsePattern(rule.getProducts()[index]);
            xml << "          <ProductPattern id=\"" << patternId << "\"";
            if (!parsed.scopeLabel.empty()) {
                xml << " label=\"" << escapeXml(parsed.scopeLabel) << "\"";
            }
            if (!parsed.compartment.empty()) {
                xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
            }
            xml << ">\n" << patternToXml(parsed, patternId, "            ")
                << "          </ProductPattern>\n";
        }
        xml << "        </ListOfProductPatterns>\n";

        using FilterKey = std::tuple<bool, bool, std::size_t>;
        std::vector<FilterKey> filterOrder;
        std::map<FilterKey, std::vector<std::string>> groupedFilters;
        for (const auto& modifier : rule.getModifiers()) {
            if (!isReactionFilterModifier(modifier)) continue;
            ParsedReactionFilter filter;
            std::string diagnostic;
            if (!parseReactionFilterModifier(modifier, filter, diagnostic)) {
                throw std::runtime_error(diagnostic);
            }
            const std::size_t patternCount = filter.products
                                                 ? rule.getProducts().size()
                                                 : rule.getReactants().size();
            if (filter.patternIndex >= patternCount) {
                throw std::runtime_error(
                    "reaction filter refers to an unknown pattern index: '" + modifier + "'");
            }
            const FilterKey key{filter.include, filter.products, filter.patternIndex};
            if (groupedFilters.find(key) == groupedFilters.end()) {
                filterOrder.push_back(key);
            }
            auto& bucket = groupedFilters[key];
            bucket.insert(bucket.end(), filter.patterns.begin(), filter.patterns.end());
        }

        for (const auto& key : filterOrder) {
            const auto [include, products, patternIndex] = key;
            const char* listName = include
                                       ? (products ? "ListOfIncludeProducts"
                                                   : "ListOfIncludeReactants")
                                       : (products ? "ListOfExcludeProducts"
                                                   : "ListOfExcludeReactants");
            const auto prefix = products ? "_PP" : "_RP";
            const auto listId = rrId + prefix + std::to_string(patternIndex + 1);
            const char* idKind = include ? "_IncP" : "_P";
            const auto& patterns = groupedFilters[key];
            xml << "        <" << listName << " id=\"" << escapeXml(listId) << "\">\n";
            for (std::size_t index = 0; index < patterns.size(); ++index) {
                const auto parsed = parsePattern(patterns[index]);
                if (parsed.molecules.empty()) {
                    throw std::runtime_error(
                        "reaction filter pattern contains no molecule: '" +
                        patterns[index] + "'");
                }
                const auto patternId = listId + idKind + std::to_string(index + 1);
                xml << "          <Pattern id=\"" << escapeXml(patternId) << "\"";
                if (!parsed.compartment.empty()) {
                    xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
                }
                xml << ">\n"
                    << patternToXml(parsed, patternId, "            ")
                    << "          </Pattern>\n";
            }
            xml << "        </" << listName << ">\n";
        }

        if (rate != nullptr) {
            writeRateLaw(rule, diagnosticRuleName, rrId, *rate, direction, diagnostics);
        }

        xml << "        <Map>\n";
        std::set<std::pair<std::size_t, std::size_t>> mappedReactants;
        for (const auto& [product, reactant] : rule.getMoleculeMappings()) {
            mappedReactants.emplace(reactant.patternIndex, reactant.moleculeIndex);
            xml << "          <MapItem sourceID=\"" << moleculeId(rrId, false, reactant)
                << "\" targetID=\"" << moleculeId(rrId, true, product) << "\"/>\n";
        }
        for (std::size_t patternIndex = 0;
             patternIndex < rule.getReactants().size(); ++patternIndex) {
            const auto pattern = parsePattern(rule.getReactants()[patternIndex]);
            for (std::size_t moleculeIndex = 0;
                 moleculeIndex < pattern.molecules.size(); ++moleculeIndex) {
                if (mappedReactants.count({patternIndex, moleculeIndex}) != 0) continue;
                xml << "          <MapItem sourceID=\"" << rrId << "_RP"
                    << patternIndex + 1 << "_M" << moleculeIndex + 1 << "\"/>\n";
                for (std::size_t componentIndex = 0;
                     componentIndex < pattern.molecules[moleculeIndex].components.size();
                     ++componentIndex) {
                    xml << "          <MapItem sourceID=\""
                        << rrId << "_RP" << patternIndex + 1 << "_M"
                        << moleculeIndex + 1 << "_C" << componentIndex + 1
                        << "\"/>\n";
                }
            }
        }
        for (const auto& [product, reactant] : rule.getComponentMappings()) {
            xml << "          <MapItem sourceID=\"" << componentId(rrId, false, reactant)
                << "\" targetID=\"" << componentId(rrId, true, product) << "\"/>\n";
        }
        xml << "        </Map>\n";

        xml << "        <ListOfOperations>\n";

        // Preserve BNG2's operation order: state changes, bond deletions,
        // molecule additions, bond additions, then molecule deletions.
        using Type = ast::ReactionRule::TransformOp::Type;
        const bool deleteMoleculesKeyword =
            hasModifier(rule.getModifiers(), "DeleteMolecules");

        for (const auto& operation : rule.getOperations()) {
            if (operation.type != Type::ChangeState) continue;
            xml << "          <StateChange site=\""
                << componentId(rrId, false, operation.source)
                << "\" finalState=\"" << escapeXml(operation.newState) << "\"/>\n";
        }
        // Never emit DeleteBond when either endpoint molecule is deleted
        // (matching canonical BNG2 RxnRule.pm:2161).
        std::set<std::pair<std::size_t, std::size_t>> deletedMoleculeKeys;
        for (const auto& operation : rule.getOperations()) {
            if (operation.type == Type::DeleteMolecule) {
                deletedMoleculeKeys.insert({operation.patternIndex, operation.moleculeIndex});
            }
        }
        for (const auto& operation : rule.getOperations()) {
            if (operation.type != Type::DeleteBond) continue;
            // Keep whole-species deletion connected until the XML loader
            // traverses it; removing these bonds first strands context.
            if (rule.deletesWholeReactantPattern(operation.source.patternIndex) ||
                rule.deletesWholeReactantPattern(operation.partner.patternIndex))
                continue;
            if (deletedMoleculeKeys.count({operation.source.patternIndex, operation.source.moleculeIndex}) != 0 ||
                deletedMoleculeKeys.count({operation.partner.patternIndex, operation.partner.moleculeIndex}) != 0)
                continue;
            xml << "          <DeleteBond site1=\""
                << componentId(rrId, false, operation.source)
                << "\" site2=\"" << componentId(rrId, false, operation.partner)
                << "\"/>\n";
        }
        for (const auto& operation : rule.getOperations()) {
            if (operation.type != Type::AddMolecule) continue;
            xml << "          <Add id=\""
                << moleculeId(rrId, true,
                              {operation.patternIndex, operation.moleculeIndex, 0})
                << "\"/>\n";
        }
        for (const auto& operation : rule.getOperations()) {
            if (operation.type != Type::AddBond) continue;
            xml << "          <AddBond site1=\""
                << componentId(rrId, false, operation.source)
                << "\" site2=\"" << componentId(rrId, false, operation.partner)
                << "\"/>\n";
        }

        // Cross-bonds and bonds between newly-created molecules are not
        // represented as TransformOp entries because their product endpoints
        // have no reactant mapping.  They still belong in BNG-XML operations.
        for (const auto& [reactant, product] : rule.getCrossBonds()) {
            xml << "          <AddBond site1=\"" << componentId(rrId, false, reactant)
                << "\" site2=\"" << componentId(rrId, true, product) << "\"/>\n";
        }
        for (const auto& [product1, product2] : rule.getNewMoleculeBonds()) {
            xml << "          <AddBond site1=\"" << componentId(rrId, true, product1)
                << "\" site2=\"" << componentId(rrId, true, product2) << "\"/>\n";
        }

        // Zero-order synthesis returns from ReactionRule::initialize() before
        // the bond diff runs, so bonds wholly inside the product patterns have
        // no TransformOp or cross/new-molecule record.  BNG2 emits them as
        // product-side AddBonds.
        if (rule.getReactants().empty()) {
            for (std::size_t index = 0; index < rule.getProducts().size(); ++index) {
                const auto patternId = rrId + "_PP" + std::to_string(index + 1);
                const auto parsed = parsePattern(rule.getProducts()[index]);
                for (const auto& bond : parsed.bonds) {
                    xml << "          <AddBond site1=\"" << patternId << "_M"
                        << (bond.mol1 + 1) << "_C" << (bond.comp1 + 1)
                        << "\" site2=\"" << patternId << "_M"
                        << (bond.mol2 + 1) << "_C" << (bond.comp2 + 1)
                        << "\"/>\n";
                }
            }
        }

        // BNG2 deletes a whole reactant pattern only when every molecule in it
        // is deleted and DeleteMolecules is absent; otherwise emit each deleted
        // molecule separately after the bond operations above.
        std::vector<bool> wholePatternWritten(rule.getReactants().size(), false);
        for (const auto& operation : rule.getOperations()) {
            if (operation.type != Type::DeleteMolecule) continue;
            const bool wholePattern =
                rule.deletesWholeReactantPattern(operation.patternIndex);
            if (!wholePattern) {
                xml << "          <Delete id=\""
                    << moleculeId(rrId, false,
                                  {operation.patternIndex, operation.moleculeIndex, 0})
                    << "\" DeleteMolecules=\""
                    << (deleteMoleculesKeyword ? "1" : "0") << "\"/>\n";
            } else if (!wholePatternWritten[operation.patternIndex]) {
                wholePatternWritten[operation.patternIndex] = true;
                xml << "          <Delete id=\"" << rrId << "_RP"
                    << (operation.patternIndex + 1)
                    << "\" DeleteMolecules=\"0\"/>\n";
            }
        }

        // Pure degradation has no product graph and therefore no TransformOp
        // from ReactionRule::initialize().  Preserve its species-removal
        // operation for the XML compatibility loader.
        // As above, every molecule goes: with DeleteMolecules BNG2 deletes the
        // molecules one by one (flag 1), otherwise the whole species.
        if (rule.getProducts().empty() && rule.getOperations().empty()) {
            for (std::size_t index = 0; index < rule.getReactants().size(); ++index) {
                if (deleteMoleculesKeyword) {
                    const std::size_t patternMolecules =
                        parsePattern(rule.getReactants()[index]).molecules.size();
                    for (std::size_t molecule = 0; molecule < patternMolecules; ++molecule) {
                        xml << "          <Delete id=\""
                            << moleculeId(rrId, false, {index, molecule, 0})
                            << "\" DeleteMolecules=\"1\"/>\n";
                    }
                } else {
                    xml << "          <Delete id=\"" << rrId << "_RP" << (index + 1)
                        << "\" DeleteMolecules=\"0\"/>\n";
                }
            }
        }

        // Preserve explicit compartment transport for mapped molecules.  The
        // pattern-level compartment is the fallback when no molecule suffix is
        // present in the source spelling.
        for (const auto& [product, reactant] : rule.getMoleculeMappings()) {
            const auto reactantPattern = parsePattern(rule.getReactants()[reactant.patternIndex]);
            const auto productPattern = parsePattern(rule.getProducts()[product.patternIndex]);
            const auto compartment = [&](const auto& parsed,
                                         const ast::ReactionRule::ComponentRef& ref) {
                if (ref.moleculeIndex < parsed.molecules.size() &&
                    !parsed.molecules[ref.moleculeIndex].compartment.empty()) {
                    return parsed.molecules[ref.moleculeIndex].compartment;
                }
                return parsed.compartment;
            };
            const auto from = compartment(reactantPattern, reactant);
            const auto to = compartment(productPattern, product);
            if (!to.empty() && from != to) {
                xml << "          <ChangeCompartment id=\""
                    << moleculeId(rrId, false, reactant) << "\" destination=\""
                    << escapeXml(to) << "\" moveConnected=\""
                    << (hasModifier(rule.getModifiers(), "MoveConnected") ? "1" : "0")
                    << "\"/>\n";
            }
        }

        xml << "        </ListOfOperations>\n";
        xml << "      </ReactionRule>\n";
    };

    std::unordered_set<std::string> usedRuleNames;
    for (const auto& r : model.getReactionRules()) {
        std::string xmlName = r.getLabel().empty() ? r.getRuleName() : r.getLabel();
        if (!xmlName.empty() && xmlName.back() == ':') xmlName.pop_back();
        usedRuleNames.insert(xmlName);
    }

    for (std::size_t i = 0; i < model.getReactionRules().size(); ++i) {
        const auto& rule = model.getReactionRules()[i];
        const auto rrId = "RR" + std::to_string(i + 1);
        std::vector<compile::Diagnostic> scopeDiagnostics;
        const auto compiledRule = compile::CompiledRule::compile(
            rule, model, symbolTable, &scopeDiagnostics);
        const auto* forwardRate = rule.getRates().empty() ? nullptr : &rule.getRates().front();
        writeRule(rule, rule.getRuleName(), rrId, forwardRate,
                  compiledRule.forward(), scopeDiagnostics);

        const bool forwardIsArrhenius =
            forwardRate != nullptr &&
            forwardRate->kind() == ast::ExpressionKind::Function &&
            lowercase(forwardRate->name()) == "arrhenius" &&
            forwardRate->args().size() >= 2;
        const bool identicalDuplicateArrhenius =
            forwardIsArrhenius && rule.getRates().size() >= 2 &&
            rule.getRates()[0].toBnglString() == rule.getRates()[1].toBnglString();

        if (rule.isBidirectional() && rule.getRates().size() >= 2 &&
            !identicalDuplicateArrhenius) {
            if (!compiledRule.reverse().has_value()) {
                throw std::runtime_error(
                    "bidirectional reaction rule has no compiled reverse direction");
            }
            std::vector<std::string> reverseModifiers;
            for (const auto& modifier : rule.getModifiers()) {
                std::string transformed = modifier;
                if (transformed.find("exclude_reactants") == 0) {
                    transformed.replace(0, 17, "exclude_products");
                } else if (transformed.find("include_reactants") == 0) {
                    transformed.replace(0, 17, "include_products");
                } else if (transformed.find("exclude_products") == 0) {
                    transformed.replace(0, 16, "exclude_reactants");
                } else if (transformed.find("include_products") == 0) {
                    transformed.replace(0, 16, "include_reactants");
                }
                reverseModifiers.push_back(std::move(transformed));
            }
            std::string revRuleName = "_reverse__" + rule.getRuleName();
            std::string revLabel = rule.getLabel().empty()
                ? ""
                : "_reverse__" + rule.getLabel();
            auto stripColon = [](std::string s) {
                if (!s.empty() && s.back() == ':') s.pop_back();
                return s;
            };
            std::string effectiveRevXmlName =
                stripColon(revLabel.empty() ? revRuleName : revLabel);
            if (usedRuleNames.count(effectiveRevXmlName) != 0) {
                std::size_t suffix = 2;
                std::string candidate;
                do {
                    candidate = effectiveRevXmlName + "_" + std::to_string(suffix++);
                } while (usedRuleNames.count(candidate) != 0);
                if (!revLabel.empty()) {
                    revLabel = candidate;
                } else {
                    revRuleName = candidate;
                }
                effectiveRevXmlName = candidate;
            }
            usedRuleNames.insert(effectiveRevXmlName);
            ast::ReactionRule reverse(
                std::move(revRuleName),
                std::move(revLabel),
                rule.getProducts(), rule.getReactants(),
                std::vector<ast::Expression>{rule.getRates()[1]},
                std::move(reverseModifiers), false,
                rule.getProductPatterns(), rule.getReactantPatterns());
            // The reverse direction is a freshly constructed rule, so rule-level
            // metadata does not come along automatically. Negate drivingWork on
            // the reverse direction so k_f / k_r = exp[-(dG - W)/RT] holds.
            if (rule.hasDrivingWork()) {
                reverse.setDrivingWorkExpression(
                    ast::Expression::unary("-", rule.drivingWorkExpression()));
            }
            writeRule(reverse, rule.getRuleName(), rrId + "r",
                      &reverse.getRates().front(), *compiledRule.reverse(),
                      scopeDiagnostics, /*isReverse=*/true);
        }
    }

    xml << "    </ListOfReactionRules>\n";
    return xml.str();
}

std::string XmlWriter::writeObservables(const ast::Model& model) {
    std::ostringstream xml;
    xml << "    <ListOfObservables>\n";

    const auto isCountUnique = [&](const std::string& type) {
        const std::string key = (type == "Species")
            ? "SpeciesObservables"
            : "MoleculesObservables";
        const auto found = model.getOptions().find(key);
        return found != model.getOptions().end() && found->second == "CountUnique";
    };

    for (std::size_t i = 0; i < model.getObservables().size(); ++i) {
        const auto& obs = model.getObservables()[i];
        xml << "      <Observable id=\"O" << (i + 1)
            << "\" name=\"" << escapeXml(obs.getName())
            << "\" type=\"" << obs.getType() << "\"";
        if (isCountUnique(obs.getType())) {
            xml << " countUnique=\"1\"";
        }
        xml << ">\n";
        xml << "        <ListOfPatterns>\n";

        for (std::size_t p = 0; p < obs.getPatterns().size(); ++p) {
            std::string patId = "O" + std::to_string(i + 1) + "_P" + std::to_string(p + 1);
            std::string patternText = obs.getPatterns()[p];
            std::string relation;
            std::string quantity;
            const bool hasQuantifier =
                stripPatternQuantifier(patternText, relation, quantity);
            auto parsed = parsePattern(patternText);
            auto patternGraph = bng::compile::Pattern::parse(patternText).toPatternGraph(
                const_cast<ast::Model&>(model));
            const auto automorphisms =
                bng::core::countPatternMatches(patternGraph, patternGraph);
            if (automorphisms == 0) {
                throw std::runtime_error(
                    "Observable pattern has no self-embedding for XML: " + patternText);
            }
            xml << "          <Pattern id=\"" << patId << "\"";
            xml << " automorphisms=\"" << automorphisms << "\"";
            if (!parsed.compartment.empty()) {
                xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
            }
            if (hasQuantifier) {
                xml << " relation=\"" << escapeXml(relation) << "\" quantity=\""
                    << escapeXml(quantity) << "\"";
            }
            xml << ">\n";
            xml << patternToXml(parsed, patId, "            ");
            xml << "          </Pattern>\n";
        }

        xml << "        </ListOfPatterns>\n";
        xml << "      </Observable>\n";
    }

    xml << "    </ListOfObservables>\n";
    return xml.str();
}

std::string XmlWriter::writeFunctions(const ast::Model& model) {
    std::ostringstream xml;
    std::vector<GeneratedRateFunction> generatedRateFunctions;
    std::set<std::string> reservedFunctionNames;
    for (const auto& function : model.getFunctions()) {
        reservedFunctionNames.insert(function.getName());
    }

    const auto collectGlobalObservables = [&](
        const ast::Expression& expr,
        const std::set<std::string>& localNames,
        std::set<std::string>& out,
        const auto& self) -> void {
        using ast::ExpressionKind;
        switch (expr.kind()) {
        case ExpressionKind::Number:
            return;
        case ExpressionKind::Identifier: {
            const auto& n = expr.name();
            if (localNames.count(n) == 0 &&
                !model.getParameters().contains(n) &&
                !modelHasFunction(model, n) &&
                std::any_of(model.getObservables().begin(), model.getObservables().end(),
                            [&](const auto& obs) { return obs.getName() == n; })) {
                out.insert(n);
            }
            return;
        }
        case ExpressionKind::Function:
        case ExpressionKind::ObservableRef:
            if (expr.args().empty() &&
                localNames.count(expr.name()) == 0 &&
                !model.getParameters().contains(expr.name()) &&
                !modelHasFunction(model, expr.name()) &&
                std::any_of(model.getObservables().begin(), model.getObservables().end(),
                            [&](const auto& obs) { return obs.getName() == expr.name(); })) {
                out.insert(expr.name());
            }
            for (const auto& child : expr.args()) {
                self(child, localNames, out, self);
            }
            return;
        default:
            for (const auto& child : expr.args()) {
                self(child, localNames, out, self);
            }
            return;
        }
    };

    const auto addGeneratedRateFunction = [&](const std::string& name,
                                               const ast::Expression& expression) {
        GeneratedRateFunction generated;
        generated.name = name;
        generated.expression = &expression;
        const std::string generatedPrefix = "__bng3_reaction_rate_";
        const std::string rateId = name.rfind(generatedPrefix, 0) == 0
                                       ? name.substr(generatedPrefix.size())
                                       : name;
        std::string diagnostic;
        std::set<std::string> localArguments;
        if (!collectDynamicRateArguments(
                expression, model, generated.arguments, localArguments,
                diagnostic)) {
            throw std::runtime_error(diagnostic);
        }
        std::set<std::string> activeFunctions;
        std::vector<ast::Expression> tableFunctions;
        const std::set<std::string> localNames(
            generated.arguments.begin(), generated.arguments.end());
        ast::Expression expandedLocalExpr = expression;
        if (generated.arguments.empty()) {
            if (!expandDynamicRateExpression(
                    expression, model, generated.references, tableFunctions,
                    activeFunctions, generated.expandedExpression, diagnostic)) {
                throw std::runtime_error(diagnostic);
            }
        } else {
            std::set<std::string> visitingParams;
            expandedLocalExpr = expandTimeDependentParameters(
                expression, model, localNames, visitingParams);
            collectTableFunctions(expandedLocalExpr, tableFunctions);
            for (const auto& argument : generated.arguments) {
                addFunctionReference(generated.references, argument, "Local");
            }
            collectFunctionReferences(
                expandedLocalExpr, model, localNames, generated.references);
            generated.expandedExpression = expressionForXml(expandedLocalExpr);
        }
        if (tableFunctions.size() > 1) {
            throw std::runtime_error(
                "dynamic reaction rates support at most one TFUN expression");
        }
        if (!tableFunctions.empty()) {
            generated.tableFunction = std::move(tableFunctions.front());
        } else {
            generated.tableFunction.reset();
        }
        const bool hasModelFunctionReference = std::any_of(
            generated.references.begin(), generated.references.end(),
            [](const auto& reference) { return reference.second == "Function"; });
        if (hasModelFunctionReference) {
            std::set<std::string> globalObs;
            if (generated.arguments.empty()) {
                for (const auto& [referenceName, referenceType] : generated.references) {
                    if (referenceType == "Observable") globalObs.insert(referenceName);
                }
            } else {
                collectGlobalObservables(expandedLocalExpr, localNames, globalObs, collectGlobalObservables);
            }
            std::size_t aliasIndex = 1;
            for (const auto& obsName : globalObs) {
                const std::string aliasBase =
                    "__bng3_reaction_observable_" + rateId + "_" +
                    std::to_string(aliasIndex++);
                std::string aliasName = aliasBase;
                std::size_t aliasSuffix = 1;
                while (reservedFunctionNames.count(aliasName) != 0) {
                    aliasName = aliasBase + "_" + std::to_string(aliasSuffix++);
                }
                reservedFunctionNames.insert(aliasName);
                generated.observableAliases.emplace(obsName, aliasName);
            }
        }

        reservedFunctionNames.insert(name);
        generatedRateFunctions.push_back(std::move(generated));
    };

    std::deque<ast::Expression> ownedRateExpressions;
    const auto symbolTable = compile::SymbolTable::fromModel(model);
    for (std::size_t index = 0; index < model.getReactionRules().size(); ++index) {
        const auto& rule = model.getReactionRules()[index];
        const auto& rates = rule.getRates();
        const auto forwardId = "RR" + std::to_string(index + 1);
        std::vector<compile::Diagnostic> scopeDiagnostics;
        const auto compiledRule = compile::CompiledRule::compile(
            rule, model, symbolTable, &scopeDiagnostics);
        if (!rates.empty()) {
            ownedRateExpressions.push_back(inlineNonLocalFunctionCalls(
                rates.front(), model, &compiledRule.forward()));
            const ast::Expression& effectiveForward = ownedRateExpressions.back();
            if (needsGeneratedDynamicRateFunction(model, effectiveForward) ||
                needsTotalRateFunctionWrapper(model, rule, effectiveForward)) {
                addGeneratedRateFunction(
                    generatedDynamicRateFunctionName(forwardId), effectiveForward);
            }
        }
        if (rule.isBidirectional() && rates.size() >= 2 &&
            compiledRule.reverse().has_value()) {
            ownedRateExpressions.push_back(inlineNonLocalFunctionCalls(
                rates[1], model, &(*compiledRule.reverse())));
            const ast::Expression& effectiveReverse = ownedRateExpressions.back();
            if (needsGeneratedDynamicRateFunction(model, effectiveReverse) ||
                needsTotalRateFunctionWrapper(model, rule, effectiveReverse)) {
                addGeneratedRateFunction(
                    generatedDynamicRateFunctionName(forwardId + "r"), effectiveReverse);
            }
        }
    }
    if (model.getFunctions().empty() && generatedRateFunctions.empty()) return {};

    xml << "    <ListOfFunctions>\n";

    std::size_t modelFuncIndex = 0;
    for (const auto& func : model.getFunctions()) {
        ++modelFuncIndex;
        std::vector<ast::Expression> tableFunctions;
        std::map<std::string, std::string> references;
        std::map<std::string, std::string> observableAliases;
        std::string functionExpression;
        if (func.getArgs().empty()) {
            std::set<std::string> activeFunctions;
            std::string diagnostic;
            if (!expandDynamicRateExpression(
                    func.getExpression(), model, references, tableFunctions,
                    activeFunctions, functionExpression, diagnostic)) {
                throw std::runtime_error(diagnostic);
            }
        } else {
            const std::set<std::string> localNames(func.getArgs().begin(), func.getArgs().end());
            std::set<std::string> visitingParams;
            const ast::Expression expandedFuncExpr = expandTimeDependentParameters(
                func.getExpression(), model, localNames, visitingParams);
            collectTableFunctions(expandedFuncExpr, tableFunctions);
            for (const auto& argument : func.getArgs()) {
                addFunctionReference(references, argument, "Local");
            }
            collectFunctionReferences(expandedFuncExpr, model, localNames, references);
            functionExpression = expressionForXml(expandedFuncExpr);
            const bool hasModelFunctionRef = std::any_of(
                references.begin(), references.end(),
                [](const auto& ref) { return ref.second == "Function"; });
            if (hasModelFunctionRef) {
                std::set<std::string> globalObs;
                collectGlobalObservables(
                    expandedFuncExpr, localNames, globalObs, collectGlobalObservables);
                std::size_t aliasIndex = 1;
                for (const auto& obsName : globalObs) {
                    const std::string aliasBase =
                        "__bng3_function_observable_" + std::to_string(modelFuncIndex) +
                        "_" + std::to_string(aliasIndex++);
                    std::string aliasName = aliasBase;
                    std::size_t aliasSuffix = 1;
                    while (reservedFunctionNames.count(aliasName) != 0) {
                        aliasName = aliasBase + "_" + std::to_string(aliasSuffix++);
                    }
                    reservedFunctionNames.insert(aliasName);
                    observableAliases.emplace(obsName, aliasName);
                }
                for (const auto& [obsName, aliasName] : observableAliases) {
                    references.erase(obsName);
                    addFunctionReference(references, aliasName, "Function");
                }
                functionExpression = replaceNamedReferences(functionExpression, observableAliases);
            }
        }
        for (const auto& [obsName, aliasName] : observableAliases) {
            xml << "      <Function id=\"" << escapeXml(aliasName) << "\">\n"
                << "        <ListOfReferences>\n"
                << "          <Reference name=\"" << escapeXml(obsName)
                << "\" type=\"Observable\"/>\n"
                << "        </ListOfReferences>\n"
                << "        <Expression>" << escapeXml(obsName)
                << "</Expression>\n"
                << "      </Function>\n";
        }
        if (tableFunctions.size() > 1) {
            throw std::runtime_error(
                "function '" + func.getName() +
                "' has more than one TFUN expression; XML supports one table per function");
        }
        const ast::Expression* table = tableFunctions.empty() ? nullptr : &tableFunctions.front();
        xml << "      <Function id=\"" << escapeXml(func.getName()) << "\"";
        if (table != nullptr) {
            xml << " type=\"TFUN\" mode=\""
                << (table->tableFilePath().empty() ? "inline" : "file")
                << "\" method=\"" << escapeXml(table->tableMethod()) << "\"";
            const auto counterName = tableCounterName(*table);
            if (!counterName.empty()) {
                xml << " ctrName=\"" << escapeXml(counterName) << "\"";
            }
            if (table->tableFilePath().empty()) {
                xml << " xData=\"" << escapeXml(tableDataCsv(table->tableXValues()))
                    << "\" yData=\"" << escapeXml(tableDataCsv(table->tableYValues()))
                    << "\"";
            } else {
                xml << " file=\"" << escapeXml(table->tableFilePath()) << "\"";
            }
        }
        if (!func.getArgs().empty()) {
            xml << " args=\"";
            for (std::size_t a = 0; a < func.getArgs().size(); ++a) {
                if (a > 0) xml << ",";
                xml << escapeXml(func.getArgs()[a]);
            }
            xml << "\"";
        }
        xml << ">\n";
        if (!func.getArgs().empty()) {
            xml << "        <ListOfArguments>\n";
            for (const auto& arg : func.getArgs()) {
                xml << "          <Argument id=\"" << escapeXml(arg) << "\"/>\n";
            }
            xml << "        </ListOfArguments>\n";
        }

        xml << "        <ListOfReferences>\n";
        for (const auto& [name, type] : references) {
            xml << "          <Reference name=\"" << escapeXml(name)
                << "\" type=\"" << escapeXml(type) << "\"/>\n";
        }
        xml << "        </ListOfReferences>\n";
        xml << "        <Expression>" << escapeXml(functionExpression)
            << "</Expression>\n";
        xml << "      </Function>\n";
    }

    // CompositeFunction cannot directly reference observables in the legacy
    // XML loader.  Emit zero-argument global aliases first when a generated
    // dynamic rate mixes an observable with a model function.
    for (const auto& generated : generatedRateFunctions) {
        for (const auto& [observableName, aliasName] : generated.observableAliases) {
            xml << "      <Function id=\"" << escapeXml(aliasName) << "\">\n";
            xml << "        <ListOfReferences>\n"
                << "          <Reference name=\"" << escapeXml(observableName)
                << "\" type=\"Observable\"/>\n"
                << "        </ListOfReferences>\n";
            xml << "        <Expression>" << escapeXml(observableName)
                << "</Expression>\n";
            xml << "      </Function>\n";
        }
    }

    // NFsim's legacy XML schema represents an arbitrary dynamic reaction rate
    // as a zero-argument global function.  Keep the reaction rule readable,
    // but emit the generated function here so the XML compatibility path has
    // the same live observable/time dependencies as the direct adapter.
    for (const auto& generated : generatedRateFunctions) {
        const auto& name = generated.name;
        const ast::Expression* table =
            generated.tableFunction.has_value() ? &(*generated.tableFunction) : nullptr;
        xml << "      <Function id=\"" << escapeXml(name) << "\"";
        if (table != nullptr) {
            xml << " type=\"TFUN\" mode=\""
                << (table->tableFilePath().empty() ? "inline" : "file")
                << "\" method=\"" << escapeXml(table->tableMethod()) << "\"";
            const auto counterName = tableCounterName(*table);
            if (!counterName.empty()) {
                xml << " ctrName=\"" << escapeXml(counterName) << "\"";
            }
            if (table->tableFilePath().empty()) {
                xml << " xData=\"" << escapeXml(tableDataCsv(table->tableXValues()))
                    << "\" yData=\"" << escapeXml(tableDataCsv(table->tableYValues()))
                    << "\"";
            } else {
                xml << " file=\"" << escapeXml(table->tableFilePath()) << "\"";
            }
        }
        if (!generated.arguments.empty()) {
            xml << " args=\"";
            for (std::size_t index = 0; index < generated.arguments.size(); ++index) {
                if (index != 0) xml << ",";
                xml << escapeXml(generated.arguments[index]);
            }
            xml << "\"";
        }
        xml << ">\n";
        auto references = generated.references;
        for (const auto& [observableName, aliasName] : generated.observableAliases) {
            references.erase(observableName);
            addFunctionReference(references, aliasName, "Function");
        }
        if (!generated.arguments.empty()) {
            xml << "        <ListOfArguments>\n";
            for (const auto& argument : generated.arguments) {
                xml << "          <Argument id=\"" << escapeXml(argument)
                    << "\"/>\n";
            }
            xml << "        </ListOfArguments>\n";
        }
        xml << "        <ListOfReferences>\n";
        for (const auto& [referenceName, referenceType] : references) {
            xml << "          <Reference name=\"" << escapeXml(referenceName)
                << "\" type=\"" << escapeXml(referenceType) << "\"/>\n";
        }
        xml << "        </ListOfReferences>\n";
        const auto expressionWithAliases = replaceNamedReferences(
            generated.expandedExpression, generated.observableAliases);
        xml << "        <Expression>" << escapeXml(expressionWithAliases)
            << "</Expression>\n";
        xml << "      </Function>\n";
    }

    xml << "    </ListOfFunctions>\n";
    return xml.str();
}

std::string XmlWriter::writeBarrierPatterns(const ast::Model& model) {
    if (model.getBarrierPatterns().empty()) return {};

    // Validate all barrier patterns with the same unconditional-transition
    // rules enforced by native execution backends before serializing XML.
    {
        compile::energy::BarrierTable validatedTable;
        std::vector<std::string> diagnostics;
        const auto resolveEnergy = [&](const ast::BarrierPattern& bp,
                                       double& outVal,
                                       std::string& outDiag) -> bool {
            if (!bp.hasExpression()) {
                outVal = 0.0;
                return true;
            }
            if (!expressionCanEvaluateStatically(bp.expression(), model, outVal)) {
                outDiag = "barrier pattern expression is not statically evaluable";
                return false;
            }
            return true;
        };
        if (!compile::energy::buildBarrierTable(
                model, resolveEnergy, validatedTable, diagnostics)) {
            throw std::runtime_error(
                "cannot serialize barrier patterns: " +
                (diagnostics.empty() ? std::string("invalid barrier transition")
                                     : diagnostics.front()));
        }
    }

    std::ostringstream xml;
    xml << "    <ListOfBarrierPatterns>\n";

    for (std::size_t index = 0; index < model.getBarrierPatterns().size(); ++index) {
        const auto& barrier = model.getBarrierPatterns()[index];
        const auto id = "BP" + std::to_string(index + 1);
        const auto& transition = barrier.transition();

        xml << "      <BarrierPattern id=\"" << id << "\"";
        if (!barrier.getLabel().empty()) {
            xml << " name=\"" << escapeXml(barrier.getLabel()) << "\"";
        }
        xml << " expression=\""
            << escapeXml(barrier.hasExpression() ? barrier.expression().toString() : "0")
            << "\"";
        // The canonical reaction-center key is emitted so a reader does not
        // have to re-derive the graph diff, and is produced by the same
        // compileBarrierCenter() the native backends use, so the XML and
        // direct paths cannot disagree about which center a barrier hits.
        compile::energy::ReactionCenterKey center;
        std::string centerDiagnostic;
        if (!compile::energy::compileBarrierCenter(
                transition, center, centerDiagnostic) ||
            !compile::energy::validateUnconditionalBarrierTransition(
                transition, centerDiagnostic)) {
            throw std::runtime_error("cannot serialize barrier pattern '" + id +
                                     "': " + centerDiagnostic);
        }
        xml << " reactionCenter=\"" << escapeXml(center.toString()) << "\">\n";

        // Reactant and product sides are written as patterns so a reader can
        // recompute the reaction center with its own graph diff rather than
        // trusting a pre-derived key.
        const auto writeSide = [&](const char* listName,
                                   const std::vector<std::string>& patterns) {
            xml << "        <" << listName << ">\n";
            for (std::size_t side = 0; side < patterns.size(); ++side) {
                const auto patternId =
                    id + "_" + listName + "_P" + std::to_string(side + 1);
                auto parsed = parsePattern(patterns[side]);
                canonicalizeParsedPattern(parsed);
                xml << "          <Pattern id=\"" << patternId << "\" pattern=\""
                    << escapeXml(patternToBngl(parsed, false)) << "\">\n";
                xml << patternToXml(parsed, patternId, "            ");
                xml << "          </Pattern>\n";
            }
            xml << "        </" << listName << ">\n";
        };
        writeSide("ListOfReactantPatterns", transition.getReactants());
        writeSide("ListOfProductPatterns", transition.getProducts());

        xml << "      </BarrierPattern>\n";
    }

    xml << "    </ListOfBarrierPatterns>\n";
    return xml.str();
}

std::string XmlWriter::writeEnergyPatterns(const ast::Model& model) {
    if (model.getEnergyPatterns().empty()) return {};

    std::ostringstream xml;
    xml << "    <ListOfEnergyPatterns>\n";

    for (std::size_t index = 0; index < model.getEnergyPatterns().size(); ++index) {
        const auto& energyPattern = model.getEnergyPatterns()[index];
        const auto id = "EP" + std::to_string(index + 1);
        const auto patternId = id + "_P1";
        // The AST graph marks an omitted bond as a wildcard for matching, but
        // its legacy string serializer cannot preserve that distinction.  The
        // source pattern retains BNG2's XML-facing 0/?/+ bond semantics.
        auto parsed = parsePattern(energyPattern.getPattern());
        canonicalizeParsedPattern(parsed);
        const auto patternText = patternToBngl(parsed, false);

        xml << "      <EnergyPattern id=\"" << id
            << "\" pattern=\"" << escapeXml(patternText)
            << "\" expression=\"" << escapeXml(energyPattern.getExpression().toString())
            << "\">\n";
        xml << "        <Pattern id=\"" << patternId << "\"";
        if (!parsed.compartment.empty()) {
            xml << " compartment=\"" << escapeXml(parsed.compartment) << "\"";
        }
        xml << ">\n";
        xml << patternToXml(parsed, patternId, "          ");
        xml << "        </Pattern>\n";
        xml << "      </EnergyPattern>\n";
    }

    xml << "    </ListOfEnergyPatterns>\n";
    return xml.str();
}

} // namespace bng::io
