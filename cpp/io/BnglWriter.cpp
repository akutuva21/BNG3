#include "BnglWriter.hpp"
#include "engine/NetworkGenerator.hpp"

#include <charconv>
#include <cstdio>
#include <cctype>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "compile/RuleUnitConversion.hpp"
#include "compile/TotalRate.hpp"
#include "compile/UnitAnalysis.hpp"
#include "units/Unit.hpp"

namespace bng::io {

namespace {

// BNGLexer terminates QUOTED_STRING at the first matching quote character
// without recognizing backslash escapes, so `\"` closes a double-quoted
// string and allows trailing text/newlines to inject top-level BNGL actions.
// Always pick a quote delimiter not present in `text` and reject control
// newlines or strings containing both quote delimiters.
std::string quoteBnglString(const std::string& text) {
    for (const char c : text) {
        if (c == '\r' || c == '\n' || c == '\0') {
            throw std::runtime_error(
                "BNGL string literal cannot contain newline or NUL characters");
        }
    }
    if (text.find('"') == std::string::npos) {
        return "\"" + text + "\"";
    }
    if (text.find('\'') == std::string::npos) {
        return "'" + text + "'";
    }
    throw std::runtime_error(
        "BNGL string literal cannot contain both single and double quotes");
}

std::string stripOuterQuotes(const std::string& text) {
    if (text.size() >= 2 &&
        ((text.front() == '"' && text.back() == '"') ||
         (text.front() == '\'' && text.back() == '\''))) {
        return text.substr(1, text.size() - 2);
    }
    return text;
}

bool isNumericOrStructuredActionValue(const std::string& value) {
    if (value.empty()) return false;
    const char first = value.front();
    const char last = value.back();
    if ((first == '"' && last == '"') || (first == '\'' && last == '\'')) {
        if (value.size() < 2) return false;
        const std::string inner = value.substr(1, value.size() - 2);
        for (const char c : inner) {
            if (c == first || c == '\r' || c == '\n' || c == '\0') {
                return false;
            }
        }
        return true;
    }
    if ((first == '[' && last == ']') || (first == '{' && last == '}')) {
        return value.find('\r') == std::string::npos &&
               value.find('\n') == std::string::npos;
    }
    try {
        std::size_t consumed = 0;
        (void)std::stod(value, &consumed);
        return consumed == value.size();
    } catch (...) {
        return false;
    }
}

class BnglTextWriter {
public:
    explicit BnglTextWriter(std::size_t reserveBytes = 256) {
        buf_.reserve(reserveBytes);
    }

    BnglTextWriter& operator<<(const char* s) {
        if (s) buf_.append(s);
        return *this;
    }

    BnglTextWriter& operator<<(std::string_view s) {
        buf_.append(s.data(), s.size());
        return *this;
    }

    BnglTextWriter& operator<<(const std::string& s) {
        buf_.append(s);
        return *this;
    }

    BnglTextWriter& operator<<(char c) {
        buf_.push_back(c);
        return *this;
    }

    template <typename IntT,
              std::enable_if_t<std::is_integral_v<IntT> && !std::is_same_v<IntT, bool> &&
                                   !std::is_same_v<IntT, char>,
                               int> = 0>
    BnglTextWriter& operator<<(IntT v) {
        char tmp[32];
        auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) {
            buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        }
        return *this;
    }

    std::string&& takeString() noexcept { return std::move(buf_); }

private:
    std::string buf_;
};

std::string formatNetworkSpeciesPattern(const ast::Species& sp, bool includeConstantMarker = true) {
    std::string pat = sp.getSpeciesGraph().toString();
    if (!pat.empty() && pat.front() == '$') {
        pat.erase(pat.begin());
    }
    const bool hasPrefix = !pat.empty() && pat.front() == '@' && pat.find(':') != std::string::npos;
    std::string out;
    out.reserve(pat.size() + sp.getCompartment().size() + 4);
    if (!sp.getCompartment().empty() && !hasPrefix) {
        out.push_back('@');
        out.append(sp.getCompartment());
        out.push_back(':');
        if (includeConstantMarker && sp.isConstant()) out.push_back('$');
        out.append(pat);
    } else if (includeConstantMarker && sp.isConstant() && hasPrefix) {
        const auto colon = pat.find(':');
        std::size_t insertPos = colon + 1;
        if (insertPos < pat.size() && pat[insertPos] == ':') ++insertPos;
        out.append(pat.data(), insertPos);
        out.push_back('$');
        out.append(pat.data() + insertPos, pat.size() - insertPos);
    } else {
        if (includeConstantMarker && sp.isConstant()) out.push_back('$');
        out.append(pat);
    }
    return out;
}

std::string canonicalActionName(const std::string& name) {
    if (name == "setparameter") return "setParameter";
    if (name == "setconcentration") return "setConcentration";
    if (name == "addconcentration") return "addConcentration";
    if (name == "saveconcentrations") return "saveConcentrations";
    if (name == "resetconcentrations") return "resetConcentrations";
    if (name == "saveparameters") return "saveParameters";
    if (name == "resetparameters") return "resetParameters";
    if (name == "setvolume") return "setVolume";
    if (name == "writexml") return "writeXML";
    if (name == "writesbml") return "writeSBML";
    if (name == "writesbmlmulti") return "writeSBMLMulti";
    if (name == "writemodel") return "writeModel";
    if (name == "writenetwork") return "writeNetwork";
    if (name == "writefile") return "writeFile";
    if (name == "writemfile") return "writeMfile";
    if (name == "writemexfile") return "writeMexfile";
    if (name == "writecppfile") return "writeCPPfile";
    if (name == "writecpyfile") return "writeCPYfile";
    if (name == "writelatex") return "writeLatex";
    if (name == "writemdl") return "writeMDL";
    if (name == "writessc") return "writeSSC";
    if (name == "writessccfg") return "writeSSCcfg";
    if (name == "readfile") return "readFile";
    if (name == "linearparametersensitivity") return "LinearParameterSensitivity";
    return name;
}

std::string sanitizeSingleLineComment(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        if (c == '\r' || c == '\n') {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void appendObservablesWithNetwork(BnglTextWriter& bngl,
                                  const ast::Model& model,
                                  const engine::GeneratedNetwork* network) {
    bngl << "begin observables\n";

    for (const auto& obs : model.getObservables()) {
        std::vector<std::string> patterns = obs.getPatterns();
        std::string obsType = obs.getType();
        if (patterns.empty() && obs.getIndexedSpeciesWeights().has_value() && network != nullptr) {
            if (const auto& indexed = obs.getIndexedSpeciesWeights(); indexed.has_value()) {
                bool hasMultiWeight = false;
                for (const auto& [speciesIndex, weight] : *indexed) {
                    if (speciesIndex >= network->species.size() || weight <= 0.0) continue;
                    const auto& sp = network->species.get(speciesIndex);
                    const std::string pat = formatNetworkSpeciesPattern(sp, false);
                    if (pat.empty()) continue;
                    const double rounded = std::round(weight);
                    if (std::abs(weight - rounded) > 1e-9 || rounded < 1.0) {
                        throw std::runtime_error(
                            "Cannot losslessly export non-integer indexed observable weight (" +
                            std::to_string(weight) + ") for observable '" + obs.getName() + "' to BNGL");
                    }
                    const std::size_t count = static_cast<std::size_t>(rounded);
                    if (count > 1) {
                        hasMultiWeight = true;
                    }
                    for (std::size_t rep = 0; rep < count; ++rep) {
                        patterns.push_back(pat);
                    }
                }
                if (hasMultiWeight) {
                    obsType = "Molecules";
                }
            }
        }
        if (patterns.empty()) {
            bngl << "  # " << obsType << " " << obs.getName() << " (no patterns)\n";
            continue;
        }
        bngl << "  " << obsType
             << " " << obs.getName() << " ";
        for (std::size_t i = 0; i < patterns.size(); ++i) {
            if (i > 0) bngl << ",";
            bngl << patterns[i];
        }
        bngl << "\n";
    }

    bngl << "end observables\n\n";
}

std::string writeObservablesWithNetwork(const ast::Model& model,
                                        const engine::GeneratedNetwork* network) {
    BnglTextWriter bngl(512);
    appendObservablesWithNetwork(bngl, model, network);
    return bngl.takeString();
}

bool rateNeedsParenthesesForScaling(const std::string& raw) {
    const auto first = raw.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    const auto last = raw.find_last_not_of(" \t\r\n");
    const std::string_view expr(raw.data() + first, last - first + 1);

    // Already wrapped in a single matching outer pair of parentheses.
    if (expr.front() == '(' && expr.back() == ')') {
        int depth = 0;
        bool singleOuter = true;
        for (std::size_t i = 0; i < expr.size(); ++i) {
            if (expr[i] == '(') ++depth;
            else if (expr[i] == ')') {
                --depth;
                if (depth == 0 && i + 1 < expr.size()) {
                    singleOuter = false;
                    break;
                }
            }
        }
        if (singleOuter && depth == 0) return false;
    }

    if (expr.front() == '+' || expr.front() == '-' ||
        expr.front() == '!' || expr.front() == '~') {
        return true;
    }

    int parenDepth = 0;
    int bracketDepth = 0;
    char quote = '\0';
    for (std::size_t i = 0; i < expr.size(); ++i) {
        const char ch = expr[i];
        if (quote != '\0') {
            if (ch == '\\' && i + 1 < expr.size()) {
                ++i;
            } else if (ch == quote) {
                quote = '\0';
            }
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            continue;
        }
        if (ch == '(') { ++parenDepth; continue; }
        if (ch == ')') { if (parenDepth > 0) --parenDepth; continue; }
        if (ch == '[') { ++bracketDepth; continue; }
        if (ch == ']') { if (bracketDepth > 0) --bracketDepth; continue; }
        if (parenDepth != 0 || bracketDepth != 0) continue;

        // Skip numeric literals (including scientific notation like 1e-5 or 2.5E+3)
        // so the exponent sign is not mistaken for a binary +/- operator.
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (std::isdigit(uch) != 0 ||
            (ch == '.' && i + 1 < expr.size() &&
             std::isdigit(static_cast<unsigned char>(expr[i + 1])) != 0)) {
            while (i + 1 < expr.size() &&
                   (std::isdigit(static_cast<unsigned char>(expr[i + 1])) != 0 ||
                    expr[i + 1] == '.')) {
                ++i;
            }
            if (i + 1 < expr.size() && (expr[i + 1] == 'e' || expr[i + 1] == 'E')) {
                std::size_t expPos = i + 2;
                if (expPos < expr.size() && (expr[expPos] == '+' || expr[expPos] == '-')) {
                    ++expPos;
                }
                if (expPos < expr.size() &&
                    std::isdigit(static_cast<unsigned char>(expr[expPos])) != 0) {
                    i = expPos;
                    while (i + 1 < expr.size() &&
                           std::isdigit(static_cast<unsigned char>(expr[i + 1])) != 0) {
                        ++i;
                    }
                }
            }
            continue;
        }
        if (std::isalpha(uch) != 0 || ch == '_') {
            while (i + 1 < expr.size() &&
                   (std::isalnum(static_cast<unsigned char>(expr[i + 1])) != 0 ||
                    expr[i + 1] == '_')) {
                ++i;
            }
            continue;
        }
        if (ch == '+' || ch == '-' || ch == '%' || ch == '=' || ch == '<' ||
            ch == '>' || ch == '&' || ch == '|' || ch == '!' || ch == '~' ||
            ch == ',' || ch == '?') {
            return true;
        }
    }
    return false;
}

} // namespace

std::string BnglWriter::formatNumber(double value) {
    if (!std::isfinite(value)) return "0";
    if (value == 0.0) return "0";

    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", value);
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string("0");
}

std::string BnglWriter::write(const ast::Model& model, const engine::GeneratedNetwork* network) {
    Options options;
    options.includeComments = true;
    options.includeActions = false;
    options.evaluateExpressions = false;
    return write(model, network, options);
}

std::string BnglWriter::write(const ast::Model& model, const engine::GeneratedNetwork* network, const Options& options) {
    BnglTextWriter bngl(
        model.getParameters().all().size() * 24 +
        model.getMoleculeTypes().size() * 24 +
        model.getSeedSpecies().size() * 32 +
        model.getObservables().size() * 32 +
        model.getReactionRules().size() * 64 + 512);

    if (options.includeComments) {
        bngl << "# Generated by BioNetGen C++\n";
        bngl << "# Model: " << sanitizeSingleLineComment(model.getModelName()) << "\n\n";
    }

    bool emittedHeaderDirective = false;
    if (!model.getVersion().empty()) {
        bngl << "version(" << quoteBnglString(model.getVersion()) << ")\n";
        emittedHeaderDirective = true;
    }
    if (!model.getSubstanceUnits().empty()) {
        bngl << "substanceUnits(" << quoteBnglString(model.getSubstanceUnits()) << ")\n";
        emittedHeaderDirective = true;
    }
    for (const auto& [key, value] : model.getOptions()) {
        if (key == "BNG3AbsoluteFluxRules") continue;
        bngl << "setOption(" << quoteBnglString(key) << ","
             << quoteBnglString(value) << ")\n";
        emittedHeaderDirective = true;
    }
    // Preserve source-law provenance across BNGL export/reparse. BNG2 stores
    // the unknown option without changing authored TotalRate semantics.
    const auto absoluteFluxRules = compile::absoluteFluxRuleNames(model);
    if (!absoluteFluxRules.empty()) {
        bngl << "setOption(\"BNG3AbsoluteFluxRules\","
             << quoteBnglString(absoluteFluxRules) << ")\n";
        emittedHeaderDirective = true;
    }
    if (emittedHeaderDirective) {
        bngl << "\n";
    }

    bngl << "begin model\n\n";

    const bool hasUnitMetadata = !model.getUnitDefaults().empty() ||
        std::any_of(model.getUnitSystem().definitions().begin(),
                    model.getUnitSystem().definitions().end(),
                    [](const auto& definition) { return !definition.builtin; }) ||
        std::any_of(model.getParameters().all().begin(), model.getParameters().all().end(),
                    [](const auto& parameter) { return parameter.hasUnit(); }) ||
        std::any_of(model.getCompartments().begin(), model.getCompartments().end(),
                    [](const auto& compartment) { return compartment.hasUnit(); }) ||
        std::any_of(model.getSeedSpecies().begin(), model.getSeedSpecies().end(),
                    [](const auto& seed) { return seed.hasUnit(); });
    if (hasUnitMetadata) {
        bngl << "begin units\n";
        for (const auto& [role, unit] : model.getUnitDefaults()) {
            bngl << "  " << role << " = " << unit << "\n";
        }
        for (const auto& definition : model.getUnitSystem().definitions()) {
            if (!definition.builtin) {
                bngl << "  unit " << definition.id << " = "
                     << definition.expression << "\n";
            }
        }
        bngl << "end units\n\n";
    }

    // Parameters
    bngl << writeParameters(model, options);

    // Compartments
    if (!model.getCompartments().empty()) {
        bngl << writeCompartments(model, options);
    }

    // Molecule types
    if (!model.getMoleculeTypes().empty()) {
        bngl << writeMoleculeTypes(model, network);
    }

    // Seed species
    if (!model.getSeedSpecies().empty() ||
        (network != nullptr && network->species.size() > 0)) {
        bngl << writeSeedSpecies(model, network, options);
    }

    // Observables
    if (!model.getObservables().empty()) {
        bngl << writeObservablesWithNetwork(model, network);
    }

    // Functions
    if (!model.getFunctions().empty()) {
        bngl << writeFunctions(model);
    }

    // Energy patterns, then barrier patterns: a barrier modifies the
    // transition state of an Arrhenius rule, so it is only meaningful once the
    // ground-state energies exist. Both precede the rules that reference them.
    if (!model.getEnergyPatterns().empty()) {
        bngl << writeEnergyPatterns(model);
    }
    if (!model.getBarrierPatterns().empty()) {
        bngl << writeBarrierPatterns(model);
    }

    // Reaction rules
    if (!model.getReactionRules().empty() ||
        (network != nullptr && network->reactions.size() > 0)) {
        bngl << writeReactionRules(model, network);
    }
    if (!model.getPopulationMaps().empty()) {
        bngl << "begin population maps\n";
        for (const auto& pm : model.getPopulationMaps()) {
            bngl << "  ";
            if (!pm.label.empty()) {
                bngl << pm.label;
                if (pm.label.back() != ':') bngl << ":";
                bngl << " ";
            }
            const auto& popName = !pm.populationName.empty() ? pm.populationName : pm.populationFunction;
            const auto& popArgs = !pm.populationArgs.empty() ? pm.populationArgs : pm.functionArgs;
            bngl << pm.patternText << " -> " << popName << "(";
            for (std::size_t i = 0; i < popArgs.size(); ++i) {
                if (i > 0) bngl << ",";
                bngl << popArgs[i];
            }
            bngl << ")";
            if (pm.hasExplicitRate) {
                if (!pm.rateText.empty()) {
                    bngl << " " << pm.rateText;
                } else {
                    bngl << " " << pm.rateExpression.toBnglString();
                }
            }
            if (pm.totalRate) {
                bngl << " TotalRate";
            }
            bngl << "\n";
        }
        bngl << "end population maps\n\n";
    }
    if (model.getEventFormatVersion().has_value()) {
        bngl << writeEvents(model);
    }
    if (!model.getSimulationProtocol().empty()) {
        bngl << writeProtocol(model);
    }

    bngl << "end model\n";

    // Actions
    if (options.includeActions && !model.getActions().empty()) {
        bngl << "\n" << writeActions(model);
    }

    return bngl.takeString();
}

std::string BnglWriter::writeParameters(const ast::Model& model, const Options& opts) {
    BnglTextWriter bngl(model.getParameters().all().size() * 24 + 64);
    bngl << "begin parameters\n";

    for (const auto& param : model.getParameters().all()) {
        bngl << "  " << param.getName() << " ";

        const bool isTimeDep = model.getParameters().isTimeDependent(param.getName());
        if (opts.evaluateExpressions && !isTimeDep) {
            const double val = param.hasValue()
                ? param.getValue()
                : model.getParameters().evaluate(param.getName(), 0.0);
            bngl << formatNumber(val);
        } else {
            bngl << param.getExpression().toBnglString();
        }

        if (param.hasUnit()) bngl << " [" << param.getUnitName() << "]";
        bngl << "\n";
    }

    bngl << "end parameters\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeCompartments(const ast::Model& model,
                                           const Options& opts) {
    BnglTextWriter bngl(model.getCompartments().size() * 32 + 64);
    bngl << "begin compartments\n";

    for (const auto& comp : model.getCompartments()) {
        bngl << "  " << comp.getName()
             << " " << comp.getDimension() << " ";

        if (comp.getVolumeExpression().has_value() &&
            (!opts.evaluateExpressions || comp.isVolumeTimeDependent())) {
            bngl << comp.getVolumeExpression()->toBnglString();
        } else {
            bngl << formatNumber(comp.getVolume());
        }

        if (!comp.getParent().empty()) {
            bngl << " " << comp.getParent();
        }

        if (comp.hasUnit()) bngl << " [" << comp.getUnitName() << "]";

        bngl << "\n";
    }

    bngl << "end compartments\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeMoleculeTypes(const ast::Model& model,
                                           const engine::GeneratedNetwork* network) {
    BnglTextWriter bngl(model.getMoleculeTypes().size() * 32 + 64);
    bngl << "begin molecule types\n";

    // When exporting a model loaded from a .net file, collect any component
    // states present across network species so none are omitted from the
    // molecule type declaration.
    std::map<std::pair<std::string, std::string>, std::vector<std::string>> observedStates;
    if (network != nullptr) {
        auto recordState = [&](const std::string& molName,
                               const std::string& compName,
                               const std::string& stateName) {
            if (molName.empty() || compName.empty() || stateName.empty()) return;
            auto& vec = observedStates[{molName, compName}];
            if (std::find(vec.begin(), vec.end(), stateName) == vec.end()) {
                vec.push_back(stateName);
            }
        };
        for (const auto& sp : network->species.all()) {
            const std::string text = sp.getSpeciesGraph().toString();
            std::size_t pos = 0;
            // Strip optional prefix compartment and '$'
            if (pos < text.size() && text[pos] == '@') {
                const auto colon = text.find(':', pos + 1);
                if (colon != std::string::npos) {
                    pos = colon + 1;
                    if (pos < text.size() && text[pos] == ':') ++pos;
                }
            }
            if (pos < text.size() && text[pos] == '$') ++pos;
            while (pos < text.size()) {
                const std::size_t molStart = pos;
                while (pos < text.size() && text[pos] != '(' && text[pos] != '.' && text[pos] != '@') {
                    ++pos;
                }
                const std::string molName = text.substr(molStart, pos - molStart);
                if (pos < text.size() && text[pos] == '(') {
                    ++pos;
                    const std::size_t closePos = text.find(')', pos);
                    if (closePos == std::string::npos) break;
                    const std::string comps = text.substr(pos, closePos - pos);
                    std::size_t cPos = 0;
                    while (cPos < comps.size()) {
                        const std::size_t comma = comps.find(',', cPos);
                        const std::string tok = (comma == std::string::npos)
                            ? comps.substr(cPos)
                            : comps.substr(cPos, comma - cPos);
                        const std::size_t tilde = tok.find('~');
                        if (tilde != std::string::npos) {
                            const std::string compName = tok.substr(0, tilde);
                            const std::size_t bang = tok.find('!', tilde + 1);
                            const std::string stateName = (bang == std::string::npos)
                                ? tok.substr(tilde + 1)
                                : tok.substr(tilde + 1, bang - tilde - 1);
                            recordState(molName, compName, stateName);
                        }
                        if (comma == std::string::npos) break;
                        cPos = comma + 1;
                    }
                    pos = closePos + 1;
                }
                if (pos < text.size() && text[pos] == '@') {
                    while (pos < text.size() && text[pos] != '.') ++pos;
                }
                if (pos < text.size() && text[pos] == '.') ++pos;
            }
        }
    }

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
        bngl << "  " << mt.getName();

        const auto& components = mt.getComponents();
        if (!components.empty()) {
            bngl << "(";
            for (std::size_t i = 0; i < components.size(); ++i) {
                if (i > 0) bngl << ",";
                bngl << components[i].name;  // ComponentType is a struct with public fields

                std::vector<std::string> mergedStates = components[i].allowedStates;
                if (const auto it = observedStates.find({mt.getName(), components[i].name});
                    it != observedStates.end()) {
                    for (const auto& st : it->second) {
                        if (std::find(mergedStates.begin(), mergedStates.end(), st) == mergedStates.end()) {
                            mergedStates.push_back(st);
                        }
                    }
                }
                if (!mergedStates.empty()) {
                    for (const auto& state : mergedStates) {
                        bngl << "~" << state;
                    }
                }
            }
            bngl << ")";
        }

        if (mt.isPopulation()) bngl << " population";

        bngl << "\n";
    }

    bngl << "end molecule types\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeSeedSpecies(const ast::Model& model,
                                         const engine::GeneratedNetwork* network,
                                         const Options& opts) {
    BnglTextWriter bngl(model.getSeedSpecies().size() * 32 + 64);
    bngl << "begin seed species\n";

    auto evalSeedAmount = [&](const ast::Expression& expr) -> std::optional<double> {
        try {
            const double val = expr.evaluate(
                [&](const std::string& dep) {
                    return model.getParameters().evaluate(dep, 0.0);
                },
                0.0);
            if (std::isfinite(val)) return val;
        } catch (...) {
        }
        return std::nullopt;
    };

    const bool unitsActive = compile::unitMode(model) != compile::UnitMode::Off ||
        !model.getUnitDefaults().empty();

    if (model.getSeedSpecies().empty() && network != nullptr) {
        for (const auto& sp : network->species.all()) {
            bngl << "  " << formatNetworkSpeciesPattern(sp, true)
                 << " " << formatNumber(sp.getAmount())
                 << (unitsActive ? " [item]" : "")
                 << "\n";
        }
        bngl << "end seed species\n\n";
        return bngl.takeString();
    }

    std::vector<bool> matchedNetworkSpecies(
        network != nullptr ? network->species.size() : 0, false);

    for (const auto& seed : model.getSeedSpecies()) {
        // Prefix compartments are stored separately from the seed pattern.
        // Emit compartment prefix before '$' (canonical BNGL: @EC:$L(r)).
        bngl << "  ";
        const std::string& pattern = seed.getPattern();
        const bool hasSpeciesPrefix = [&]() {
            std::size_t pos = 0;
            if (pos < pattern.size() && pattern[pos] == '$') ++pos;
            if (pos >= pattern.size() || pattern[pos] != '@') return false;
            const auto colon = pattern.find(':', pos + 1);
            if (colon == std::string::npos || colon <= pos + 1) return false;
            const auto delim = pattern.find_first_of(".(", pos + 1);
            return delim == std::string::npos || colon < delim;
        }();
        if (!seed.getCompartment().empty() && !hasSpeciesPrefix) {
            bngl << "@" << seed.getCompartment() << ":";
            if (seed.isConstant()) bngl << "$";
            bngl << pattern;
        } else if (seed.isConstant() && !pattern.empty() && pattern.front() == '@') {
            const auto colon = pattern.find(':');
            if (colon != std::string::npos) {
                std::size_t insertPos = colon + 1;
                if (insertPos < pattern.size() && pattern[insertPos] == ':') {
                    ++insertPos;
                }
                bngl << pattern.substr(0, insertPos) << "$" << pattern.substr(insertPos);
            } else {
                bngl << "$" << pattern;
            }
        } else {
            if (seed.isConstant()) bngl << "$";
            bngl << pattern;
        }

        // Reflect live network species concentrations (e.g. from setConcentration())
        // when a network is active, and honor evaluateExpressions.
        std::optional<double> liveAmount;
        if (network != nullptr) {
            for (std::size_t si = 0; si < network->species.size(); ++si) {
                if (matchedNetworkSpecies[si]) continue;
                const auto& sp = network->species.get(si);
                if (seed.getCanonicalLabel() == sp.getSpeciesGraph().canonicalLabel() &&
                    seed.isConstant() == sp.isConstant() &&
                    seed.getCompartment() == sp.getCompartment() &&
                    sp.getSpeciesGraph().graphIsomorphicTo(seed.getGraph())) {
                    matchedNetworkSpecies[si] = true;
                    liveAmount = sp.getAmount();
                    break;
                }
            }
        }
        const std::optional<double> origEvaluated =
            (liveAmount.has_value() || opts.evaluateExpressions)
                ? evalSeedAmount(seed.getAmount())
                : std::nullopt;
        std::string amountText;
        std::string unitSuffix;
        if (liveAmount.has_value() &&
            (!origEvaluated.has_value() || *liveAmount != *origEvaluated)) {
            amountText = formatNumber(*liveAmount);
            if (unitsActive) {
                unitSuffix = " [item]";
            }
        } else if (opts.evaluateExpressions) {
            if (liveAmount.has_value()) {
                amountText = formatNumber(*liveAmount);
                if (unitsActive) {
                    unitSuffix = " [item]";
                }
            } else if (origEvaluated.has_value()) {
                amountText = formatNumber(*origEvaluated);
                if (seed.hasUnit()) {
                    unitSuffix = " [" + seed.getUnitName() + "]";
                } else if (unitsActive) {
                    if (const auto inferredUnit = compile::inferExpressionUnit(model, seed.getAmount())) {
                        unitSuffix = " [" + units::formatUnit(*inferredUnit) + "]";
                    }
                }
            } else {
                amountText = seed.getAmount().toBnglString();
                if (seed.hasUnit()) {
                    unitSuffix = " [" + seed.getUnitName() + "]";
                }
            }
        } else {
            amountText = seed.getAmount().toBnglString();
            if (seed.hasUnit()) {
                unitSuffix = " [" + seed.getUnitName() + "]";
            }
        }
        bngl << " " << amountText << unitSuffix << "\n";
    }

    bngl << "end seed species\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeObservables(const ast::Model& model) {
    return writeObservablesWithNetwork(model, nullptr);
}

std::string BnglWriter::writeFunctions(const ast::Model& model) {
    BnglTextWriter bngl(model.getFunctions().size() * 48 + 64);
    bngl << "begin functions\n";

    for (const auto& func : model.getFunctions()) {
        bngl << "  " << func.getName() << "(";
        const auto& args = func.getArgs();
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i > 0) bngl << ", ";
            bngl << args[i];
        }
        bngl << ") = " << func.getExpression().toBnglString();
        bngl << "\n";
    }

    bngl << "end functions\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeEnergyPatterns(const ast::Model& model) {
    BnglTextWriter bngl(model.getEnergyPatterns().size() * 48 + 64);
    bngl << "begin energy patterns\n";
    for (const auto& pattern : model.getEnergyPatterns()) {
        bngl << "  ";
        if (!pattern.getLabel().empty()) bngl << pattern.getLabel() << ": ";
        bngl << pattern.getPattern() << " " << pattern.getExpression().toBnglString()
             << "\n";
    }
    bngl << "end energy patterns\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeBarrierPatterns(const ast::Model& model) {
    BnglTextWriter bngl(model.getBarrierPatterns().size() * 64 + 64);
    bngl << "begin barrier patterns\n";
    for (const auto& barrier : model.getBarrierPatterns()) {
        bngl << "  ";
        if (!barrier.getLabel().empty()) bngl << barrier.getLabel() << ": ";

        // Re-emit the backing transition. The energy occupies the rate-law
        // position, which is what normalizeThermodynamicSyntax() expects on
        // read-back, so this round-trips.
        const auto& transition = barrier.transition();
        const auto& reactants = transition.getReactants();
        if (reactants.empty()) {
            bngl << "0";
        } else {
            for (std::size_t index = 0; index < reactants.size(); ++index) {
                if (index != 0) bngl << " + ";
                bngl << reactants[index];
            }
        }
        bngl << (transition.isBidirectional() ? " <-> " : " -> ");
        const auto& products = transition.getProducts();
        if (products.empty()) {
            bngl << "0";
        } else {
            for (std::size_t index = 0; index < products.size(); ++index) {
                if (index != 0) bngl << " + ";
                bngl << products[index];
            }
        }
        if (barrier.hasExpression()) {
            bngl << " " << barrier.expression().toBnglString();
        }
        bngl << "\n";
    }
    bngl << "end barrier patterns\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeReactionRules(const ast::Model& model,
                                           const engine::GeneratedNetwork* network) {
    BnglTextWriter bngl(model.getReactionRules().size() * 64 + 128);
    bngl << "begin reaction rules\n";

    if (model.getReactionRules().empty() && network != nullptr) {
        std::size_t idx = 1;
        for (const auto& rxn : network->reactions.all()) {
            bngl << "  _R" << idx++ << ": ";
            if (rxn.getReactants().empty()) {
                bngl << "0";
            } else {
                for (std::size_t i = 0; i < rxn.getReactants().size(); ++i) {
                    if (i > 0) bngl << " + ";
                    bngl << formatNetworkSpeciesPattern(
                        network->species.get(rxn.getReactants()[i]), false);
                }
            }
            bngl << " -> ";
            if (rxn.getProducts().empty()) {
                bngl << "0";
            } else {
                for (std::size_t i = 0; i < rxn.getProducts().size(); ++i) {
                    if (i > 0) bngl << " + ";
                    bngl << formatNetworkSpeciesPattern(
                        network->species.get(rxn.getProducts()[i]), false);
                }
            }
            bngl << " ";
            const std::string rateStr = rxn.getRateExpression().has_value()
                ? rxn.getRateExpression()->toBnglString()
                : rxn.getRateLaw();
            double combinedFactor = rxn.getFactor();
            if (!rxn.isTotalRate() && !rxn.isAbsoluteFlux()) {
                // Invert repeated-reactant symmetry factor (prod_s c_s!) so
                // re-expanding the exported BNGL rule does not apply it twice.
                std::map<std::size_t, std::size_t> reactantCounts;
                for (const auto rIdx : rxn.getReactants()) {
                    ++reactantCounts[rIdx];
                }
                for (const auto& [rIdx, count] : reactantCounts) {
                    (void)rIdx;
                    for (std::size_t k = 2; k <= count; ++k) {
                        combinedFactor *= static_cast<double>(k);
                    }
                }
                // Invert baked compartment volume scaling on .net-loaded networks
                // so re-expansion produces the same effective rate.
                if (network->ratesIncludeUnitConversion && !model.getCompartments().empty()) {
                    std::unordered_map<std::string, int> compDim;
                    std::unordered_map<std::string, double> compSize;
                    for (const auto& c : model.getCompartments()) {
                        compDim[c.getName()] = c.getDimension();
                        compSize[c.getName()] = c.getVolume();
                    }
                    const auto npq = compile::resolveNumberPerQuantityUnit(model);
                    if (rxn.getReactants().size() >= 2) {
                        std::vector<compile::ReactantCompartment> rc;
                        for (const auto rIdx : rxn.getReactants()) {
                            const auto& comp = network->species.get(rIdx).getCompartment();
                            if (comp.empty()) continue;
                            const auto dIt = compDim.find(comp);
                            if (dIt == compDim.end()) continue;
                            double sz = compSize[comp];
                            if (npq) sz *= *npq;
                            rc.push_back({dIt->second, sz});
                        }
                        if (const auto uf = compile::reactantUnitConversionFactor(rc);
                            uf.has_value() && *uf > 0.0) {
                            combinedFactor /= *uf;
                        }
                    } else if (rxn.getReactants().empty() && !rxn.getProducts().empty()) {
                        std::string prodComp;
                        bool allSame = true;
                        for (const auto pIdx : rxn.getProducts()) {
                            const auto& comp = network->species.get(pIdx).getCompartment();
                            if (comp.empty()) {
                                allSame = false;
                                break;
                            }
                            if (prodComp.empty()) prodComp = comp;
                            else if (prodComp != comp) {
                                allSame = false;
                                break;
                            }
                        }
                        if (allSame && !prodComp.empty()) {
                            const auto sIt = compSize.find(prodComp);
                            if (sIt != compSize.end() && sIt->second > 0.0) {
                                double sz = sIt->second;
                                if (npq) sz *= *npq;
                                combinedFactor /= sz;
                            }
                        }
                    }
                }
            }
            const bool emitFactor = !std::isfinite(combinedFactor) || std::abs(combinedFactor - 1.0) >= 1e-12;
            if (emitFactor) {
                bngl << formatNumber(combinedFactor) << "*";
                if (rateNeedsParenthesesForScaling(rateStr)) {
                    bngl << "(" << rateStr << ")";
                } else {
                    bngl << rateStr;
                }
            } else {
                bngl << rateStr;
            }
            if (rxn.getDelayExpression().has_value()) {
                const std::string delayStr = rxn.getDelayExpression()->toBnglString();
                if (!delayStr.empty()) {
                    bngl << " delay=" << delayStr;
                }
            }
            if (rxn.isNonConsuming()) {
                bngl << " NonConsuming";
            }
            if (rxn.isTotalRate()) {
                bngl << " TotalRate";
            }
            bngl << "\n";
        }
        bngl << "end reaction rules\n\n";
        return bngl.takeString();
    }

    auto isMatchOnceModifier = [](std::string_view mod) noexcept {
        if (mod.size() != 9) return false;
        static constexpr char kTarget[9] = {'m','a','t','c','h','o','n','c','e'};
        for (std::size_t i = 0; i < 9; ++i) {
            unsigned char c = static_cast<unsigned char>(mod[i]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
            if (static_cast<char>(c) != kTarget[i]) return false;
        }
        return true;
    };

    for (const auto& rule : model.getReactionRules()) {
        bngl << "  ";

        // ruleName is an internal generated identity; the parsed label includes
        // its colon. Emitting the generated name replaces user labels on reload.
        if (!rule.getLabel().empty()) {
            bngl << rule.getLabel();
            if (rule.getLabel().back() != ':') bngl << ":";
            bngl << " ";
        }

        const bool hasLegacyRuleMatchOnce =
            !rule.hasAnyPatternMatchOnce() &&
            std::any_of(rule.getModifiers().begin(), rule.getModifiers().end(),
                        isMatchOnceModifier);

        // Reactants (emit per-pattern {MatchOnce} prefix when annotated)
        const auto& reactants = rule.getReactants();
        if (reactants.empty()) {
            bngl << "0";
        } else {
            for (std::size_t i = 0; i < reactants.size(); ++i) {
                if (i > 0) bngl << " + ";
                if (rule.isReactantMatchOnce(i) || hasLegacyRuleMatchOnce) {
                    bngl << "{MatchOnce}";
                }
                bngl << reactants[i];  // Already strings
            }
        }

        // Arrow
        if (rule.isBidirectional()) {
            bngl << " <-> ";
        } else {
            bngl << " -> ";
        }

        // Products (emit per-pattern {MatchOnce} prefix when annotated)
        const auto& products = rule.getProducts();
        if (products.empty()) {
            bngl << "0";
        } else {
            for (std::size_t i = 0; i < products.size(); ++i) {
                if (i > 0) bngl << " + ";
                if (rule.isProductMatchOnce(i)) {
                    bngl << "{MatchOnce}";
                }
                bngl << products[i];  // Already strings
            }
        }

        // Rates
        const auto& rates = rule.getRates();
        if (!rates.empty()) {
            bngl << " " << rates[0].toBnglString();
            if (rule.isBidirectional() && rates.size() > 1) {
                bngl << ", " << rates[1].toBnglString();
            }
        }

        for (const auto& modifier : rule.getModifiers()) {
            // {MatchOnce} is serialized as a per-pattern prefix above, never
            // as an invalid trailing rule modifier.
            if (isMatchOnceModifier(modifier)) continue;
            bngl << " " << modifier;
        }

        // Reservoir work is part of the rule's kinetics, not a comment: losing
        // it here would silently turn a driven model into an equilibrium one.
        if (rule.hasDrivingWork()) {
            bngl << " driven_by(" << rule.drivingWorkExpression().toBnglString() << ")";
        }

        if (rule.getDelayExpression()) {
            bngl << " delay=" << rule.getDelayExpression()->toBnglString();
            if (rule.isNonConsuming()) bngl << " NonConsuming";
        }

        bngl << "\n";
    }

    bngl << "end reaction rules\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeActions(const ast::Model& model) {
    BnglTextWriter bngl(model.getActions().size() * 48 + 64);
    bngl << "begin actions\n";

    for (const auto& action : model.getActions()) {
        const std::string actionName = canonicalActionName(action.name);
        if (action.name == "setparameter" || action.name == "setconcentration" ||
            action.name == "addconcentration" || action.name == "setvolume") {
            const auto target = action.arguments.find("target");
            const auto value = action.arguments.find("value");
            if (target != action.arguments.end() && value != action.arguments.end()) {
                if (value->second.find('\r') != std::string::npos ||
                    value->second.find('\n') != std::string::npos ||
                    value->second.find('\0') != std::string::npos) {
                    throw std::runtime_error(
                        "BNGL action value cannot contain newline or NUL characters");
                }
                bngl << "  " << actionName << "("
                     << quoteBnglString(stripOuterQuotes(target->second))
                     << ", " << value->second << ")\n";
                continue;
            }
        }
        if (action.arguments.empty()) {
            bngl << "  " << actionName << "()\n";
            continue;
        }
        bngl << "  " << actionName << "({";
        bool first = true;
        for (const auto& [key, value] : action.arguments) {
            if (!first) bngl << ", ";
            first = false;
            bngl << key << "=>";
            if (isNumericOrStructuredActionValue(value)) {
                bngl << value;
            } else {
                bngl << quoteBnglString(value);
            }
        }
        bngl << "})\n";
    }

    bngl << "end actions\n";
    return bngl.takeString();
}

std::string BnglWriter::writeEvents(const ast::Model& model) {
    BnglTextWriter bngl(model.getEvents().size() * 128 + 64);
    bngl << "begin bng3_events version " << *model.getEventFormatVersion() << "\n";
    for (const auto& event : model.getEvents()) {
        bngl << "  event " << quoteBnglString(event.id) << "\n"
             << "    trigger: " << event.trigger.toBnglString() << "\n"
             << "    initial_value: " << (event.initialValue ? "true" : "false") << "\n"
             << "    persistent: " << (event.persistent ? "true" : "false") << "\n"
             << "    use_values_from_trigger_time: "
             << (event.useValuesFromTriggerTime ? "true" : "false") << "\n";
        if (event.delay.has_value()) {
            bngl << "    delay: " << event.delay->toBnglString() << "\n";
        }
        if (event.priority.has_value()) {
            bngl << "    priority: " << event.priority->toBnglString() << "\n";
        }
        for (const auto& assignment : event.assignments) {
            bngl << "    assignment: " << assignment.target << " = "
                 << assignment.value.toBnglString() << "\n";
        }
        bngl << "  end event\n";
    }
    bngl << "end bng3_events\n\n";
    return bngl.takeString();
}

std::string BnglWriter::writeProtocol(const ast::Model& model) {
    BnglTextWriter bngl(model.getSimulationProtocol().size() * 48 + 64);
    bngl << "begin protocol\n";
    for (const auto& action : model.getSimulationProtocol()) {
        const auto protocolActionName = [&] {
            if (action.name == "setparameter") return std::string("setParameter");
            if (action.name == "setconcentration") return std::string("setConcentration");
            if (action.name == "addconcentration") return std::string("addConcentration");
            if (action.name == "saveconcentrations") return std::string("saveConcentrations");
            if (action.name == "resetconcentrations") return std::string("resetConcentrations");
            if (action.name == "saveparameters") return std::string("saveParameters");
            if (action.name == "resetparameters") return std::string("resetParameters");
            if (action.name == "setvolume") return std::string("setVolume");
            if (action.name == "writexml") return std::string("writeXML");
            if (action.name == "writesbml") return std::string("writeSBML");
            if (action.name == "writesbmlmulti") return std::string("writeSBMLMulti");
            if (action.name == "writemodel") return std::string("writeModel");
            if (action.name == "writenetwork") return std::string("writeNetwork");
            if (action.name == "readfile") return std::string("readFile");
            if (action.name == "linearparametersensitivity") {
                return std::string("LinearParameterSensitivity");
            }
            return action.name;
        }();
        if (action.name == "setparameter" || action.name == "setconcentration" ||
            action.name == "addconcentration" || action.name == "setvolume") {
            const auto target = action.arguments.find("target");
            const auto value = action.arguments.find("value");
            if (target == action.arguments.end() || value == action.arguments.end()) {
                throw std::runtime_error(
                    "Cannot serialize protocol action without target and value: " +
                    action.name);
            }
            if (value->second.find('\r') != std::string::npos ||
                value->second.find('\n') != std::string::npos ||
                value->second.find('\0') != std::string::npos) {
                throw std::runtime_error(
                    "BNGL action value cannot contain newline or NUL characters");
            }
            bngl << "  " << protocolActionName << "("
                 << quoteBnglString(stripOuterQuotes(target->second)) << ", "
                 << value->second << ")\n";
            continue;
        }
        if (action.arguments.empty()) {
            bngl << "  " << protocolActionName << "()\n";
            continue;
        }
        bngl << "  " << protocolActionName << "({";
        bool first = true;
        for (const auto& [key, value] : action.arguments) {
            if (!first) bngl << ", ";
            first = false;
            bngl << key << "=>";
            if (isNumericOrStructuredActionValue(value)) {
                bngl << value;
            } else {
                bngl << quoteBnglString(value);
            }
        }
        bngl << "})\n";
    }
    bngl << "end protocol\n\n";
    return bngl.takeString();
}

namespace {

std::string trimLeft(std::string_view s) {
    std::size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return std::string(s.substr(i));
}

std::string trimRight(std::string_view s) {
    std::size_t n = s.size();
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r')) --n;
    return std::string(s.substr(0, n));
}

std::string trimBoth(std::string_view s) {
    return trimRight(trimLeft(s));
}

std::string toLowerAscii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::pair<std::string, std::string> splitCodeAndComment(const std::string& line) {
    bool inSingle = false;
    bool inDouble = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '\'' && !inDouble) {
            inSingle = !inSingle;
        } else if (c == '"' && !inSingle) {
            inDouble = !inDouble;
        } else if (c == '#' && !inSingle && !inDouble) {
            return {trimRight(line.substr(0, i)), trimRight(line.substr(i))};
        }
    }
    return {trimRight(line), std::string()};
}

std::vector<std::string> splitTopLevelTokens(const std::string& code) {
    std::vector<std::string> tokens;
    std::string cur;
    bool inSingle = false;
    bool inDouble = false;
    int parenDepth = 0;
    int bracketDepth = 0;
    int braceDepth = 0;

    for (std::size_t i = 0; i < code.size(); ++i) {
        const char c = code[i];
        if (c == '\'' && !inDouble) {
            inSingle = !inSingle;
            cur.push_back(c);
        } else if (c == '"' && !inSingle) {
            inDouble = !inDouble;
            cur.push_back(c);
        } else if (!inSingle && !inDouble) {
            if (c == '(') { ++parenDepth; cur.push_back(c); }
            else if (c == ')') { if (parenDepth > 0) --parenDepth; cur.push_back(c); }
            else if (c == '[') { ++bracketDepth; cur.push_back(c); }
            else if (c == ']') { if (bracketDepth > 0) --bracketDepth; cur.push_back(c); }
            else if (c == '{') { ++braceDepth; cur.push_back(c); }
            else if (c == '}') { if (braceDepth > 0) --braceDepth; cur.push_back(c); }
            else if ((c == ' ' || c == '\t') && parenDepth == 0 && bracketDepth == 0 && braceDepth == 0) {
                if (!cur.empty()) {
                    tokens.push_back(std::move(cur));
                    cur.clear();
                }
            } else {
                cur.push_back(c);
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        tokens.push_back(std::move(cur));
    }
    return tokens;
}

std::string joinTokens(const std::vector<std::string>& toks, std::size_t from, std::size_t to) {
    std::string out;
    for (std::size_t i = from; i < to && i < toks.size(); ++i) {
        if (i > from) out.push_back(' ');
        out += toks[i];
    }
    return out;
}

bool isAllDigits(const std::string& s) {
    if (s.empty()) return false;
    for (const char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

struct AlignedRow {
    std::vector<std::string> cols;
    std::string comment;
};

void flushAlignedBlock(
    std::vector<AlignedRow>& block,
    const std::string& indent,
    bool alignColumns,
    std::vector<std::string>& outLines) {
    if (block.empty()) return;

    std::size_t maxCols = 0;
    for (const auto& r : block) {
        maxCols = std::max(maxCols, r.cols.size());
    }

    std::vector<std::size_t> colWidths(maxCols, 0);
    if (alignColumns) {
        for (const auto& r : block) {
            for (std::size_t c = 0; c + 1 < r.cols.size(); ++c) {
                colWidths[c] = std::max(colWidths[c], r.cols[c].size());
            }
        }
    }

    std::vector<std::string> codeLines;
    codeLines.reserve(block.size());
    std::size_t maxCodeWidth = 0;
    bool anyComment = false;

    for (const auto& r : block) {
        std::string line = indent;
        for (std::size_t c = 0; c < r.cols.size(); ++c) {
            if (c > 0) {
                if (alignColumns) {
                    const std::size_t pad = (colWidths[c - 1] >= r.cols[c - 1].size())
                        ? (colWidths[c - 1] - r.cols[c - 1].size() + 2)
                        : 2;
                    line.append(pad, ' ');
                } else {
                    line.push_back(' ');
                }
            }
            line += r.cols[c];
        }
        if (!r.comment.empty()) {
            anyComment = true;
            maxCodeWidth = std::max(maxCodeWidth, line.size());
        }
        codeLines.push_back(std::move(line));
    }

    for (std::size_t i = 0; i < block.size(); ++i) {
        std::string line = std::move(codeLines[i]);
        if (!block[i].comment.empty()) {
            if (alignColumns && anyComment && maxCodeWidth >= line.size()) {
                line.append(maxCodeWidth - line.size() + 2, ' ');
            } else {
                line += "  ";
            }
            line += block[i].comment;
        }
        outLines.push_back(trimRight(line));
    }
    block.clear();
}

std::vector<std::string> splitSectionColumns(
    const std::string& section,
    const std::vector<std::string>& toks) {
    if (toks.empty()) return {};

    if (section == "parameters" || section == "seed species" || section == "species") {
        if (toks.size() >= 3 && isAllDigits(toks[0])) {
            return {toks[0], toks[1], joinTokens(toks, 2, toks.size())};
        }
        if (toks.size() >= 2) {
            return {toks[0], joinTokens(toks, 1, toks.size())};
        }
        return {toks[0]};
    }

    if (section == "compartments") {
        if (toks.size() >= 4) {
            return {toks[0], toks[1], toks[2], joinTokens(toks, 3, toks.size())};
        }
        return toks;
    }

    if (section == "observables") {
        if (toks.size() >= 3) {
            return {toks[0], toks[1], joinTokens(toks, 2, toks.size())};
        }
        return toks;
    }

    if (section == "reaction rules") {
        std::size_t startIdx = 0;
        std::string label;
        if (toks.size() >= 2 && !toks[0].empty() && toks[0].back() == ':') {
            label = toks[0];
            startIdx = 1;
        }
        std::size_t arrowIdx = toks.size();
        for (std::size_t i = startIdx; i < toks.size(); ++i) {
            if (toks[i] == "->" || toks[i] == "<->" || toks[i] == "<-") {
                arrowIdx = i;
                break;
            }
        }
        if (arrowIdx < toks.size()) {
            const std::string lhs = joinTokens(toks, startIdx, arrowIdx);
            const std::string arrow = toks[arrowIdx];
            const std::string rhs = joinTokens(toks, arrowIdx + 1, toks.size());
            if (!label.empty()) {
                return {label, lhs, arrow, rhs};
            }
            return {lhs, arrow, rhs};
        }
        return {joinTokens(toks, 0, toks.size())};
    }

    return {joinTokens(toks, 0, toks.size())};
}

} // namespace

std::string BnglWriter::formatSource(const std::string& bnglSource) {
    return formatSource(bnglSource, FormatOptions{});
}

std::string BnglWriter::formatSource(
    const std::string& bnglSource,
    const FormatOptions& options) {
    // Normalize line endings (\r\n and \r -> \n)
    std::vector<std::string> rawLines;
    {
        std::string cur;
        for (std::size_t i = 0; i < bnglSource.size(); ++i) {
            const char c = bnglSource[i];
            if (c == '\r') {
                rawLines.push_back(std::move(cur));
                cur.clear();
                if (i + 1 < bnglSource.size() && bnglSource[i + 1] == '\n') {
                    ++i;
                }
            } else if (c == '\n') {
                rawLines.push_back(std::move(cur));
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        if (!cur.empty() || (!bnglSource.empty() && bnglSource.back() == '\n')) {
            rawLines.push_back(std::move(cur));
        }
    }

    const std::string unitIndent(options.indentSize, ' ');
    std::vector<std::string> outLines;
    std::vector<AlignedRow> pendingBlock;

    std::string currentSection;
    bool inModel = false;
    bool inContinuation = false;

    auto activeIndent = [&]() -> std::string {
        if (!currentSection.empty()) {
            return unitIndent;
        }
        return std::string();
    };

    for (const auto& rawLine : rawLines) {
        auto [rawCode, comment] = splitCodeAndComment(rawLine);
        if (!options.preserveComments) {
            comment.clear();
        }
        const std::string trimmedCode = trimBoth(rawCode);

        // Pure blank line
        if (trimmedCode.empty() && comment.empty()) {
            flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);
            inContinuation = false;
            if (!outLines.empty()) {
                if (!options.collapseBlankLines || !outLines.back().empty()) {
                    outLines.push_back("");
                }
            }
            continue;
        }

        // Pure comment line
        if (trimmedCode.empty()) {
            flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);
            outLines.push_back(activeIndent() + comment);
            continue;
        }

        const bool endsWithContinuation = !trimmedCode.empty() && trimmedCode.back() == '\\';

        // Check for begin/end directives when not in a line continuation
        if (!inContinuation) {
            const auto toks = splitTopLevelTokens(trimmedCode);
            if (toks.size() >= 2) {
                const std::string kw = toLowerAscii(toks[0]);
                const std::string blockName = toLowerAscii(joinTokens(toks, 1, toks.size()));
                if (kw == "begin") {
                    flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);
                    if (blockName == "model") {
                        inModel = true;
                        currentSection.clear();
                    } else {
                        currentSection = blockName;
                    }
                    std::string header = "begin " + joinTokens(toks, 1, toks.size());
                    if (!comment.empty()) {
                        header += "  " + comment;
                    }
                    outLines.push_back(header);
                    continue;
                }
                if (kw == "end") {
                    flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);
                    if (blockName == "model") {
                        inModel = false;
                        currentSection.clear();
                    } else {
                        currentSection.clear();
                    }
                    std::string footer = "end " + joinTokens(toks, 1, toks.size());
                    if (!comment.empty()) {
                        footer += "  " + comment;
                    }
                    outLines.push_back(footer);
                    continue;
                }
            }
        }

        // Handle line continuation lines verbatim (normalized indentation only)
        if (inContinuation || endsWithContinuation) {
            flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);
            std::string ind = activeIndent();
            if (inContinuation) {
                ind += unitIndent;
            }
            std::string line = ind + trimmedCode;
            if (!comment.empty()) {
                line += "  " + comment;
            }
            outLines.push_back(trimRight(line));
            inContinuation = endsWithContinuation;
            continue;
        }

        // Top-level action or statement outside any inner section
        if (currentSection.empty()) {
            flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);
            std::string line = (inModel ? unitIndent : std::string()) + trimmedCode;
            if (!comment.empty()) {
                line += "  " + comment;
            }
            outLines.push_back(trimRight(line));
            continue;
        }

        // Section entry: queue for optional column alignment
        const auto toks = splitTopLevelTokens(trimmedCode);
        AlignedRow row;
        row.cols = splitSectionColumns(currentSection, toks);
        row.comment = comment;
        pendingBlock.push_back(std::move(row));
    }

    flushAlignedBlock(pendingBlock, activeIndent(), options.alignColumns, outLines);

    // Strip leading/trailing blank lines
    while (!outLines.empty() && outLines.front().empty()) {
        outLines.erase(outLines.begin());
    }
    while (!outLines.empty() && outLines.back().empty()) {
        outLines.pop_back();
    }
    if (outLines.empty()) {
        return std::string();
    }

    std::size_t totalBytes = 0;
    for (const auto& l : outLines) {
        totalBytes += l.size() + 1;
    }
    std::string out;
    out.reserve(totalBytes);
    for (const auto& l : outLines) {
        out.append(l);
        out.push_back('\n');
    }
    return out;
}

} // namespace bng::io
