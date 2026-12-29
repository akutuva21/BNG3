#include "actions/ActionDispatch.hpp"
#include "actions/InMemoryActionExecutor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "atomizer/atomizer.hpp"
#include "ast/Parameter.hpp"
#include "compile/Capabilities.hpp"
#include "compile/Document.hpp"
#include "compile/UnitAnalysis.hpp"
#include "engine/FiniteBackend.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "engine/PlaSimulator.hpp"
#include "engine/PsaSimulator.hpp"
#include "engine/HybridModelGenerator.hpp"
#include "io/NetWriter.hpp"
#include "io/XmlWriter.hpp"
#include "io/BnglWriter.hpp"
#include "io/NetReader.hpp"
#include "io/SbmlReader.hpp"
#include "io/SbmlWriter.hpp"
#include "io/SbmlMultiWriter.hpp"
#include "parser/ParseBngl.hpp"
#include "io/MatlabWriter.hpp"
#include "io/CppExportWriter.hpp"
#include "io/PythonExportWriter.hpp"
#include "io/ContactMapWriter.hpp"
#include "io/MexWriter.hpp"
#include "io/RegulatoryGraphWriter.hpp"
#include "io/ReactionNetworkGraphWriter.hpp"
#include "io/LatexWriter.hpp"
#include "io/MdlWriter.hpp"
#include "io/SscWriter.hpp"
#include "io/RulevizPatternWriter.hpp"
#include "io/RulevizOperationWriter.hpp"
#include "io/ProcessGraphWriter.hpp"
#include "io/RuleInfluenceGraphWriter.hpp"
#include "parser/PatternGraphBuilder.hpp"
#include "parser/antlr_compat.hpp"
#include <antlr4-runtime.h>
#include "generated/BNGLexer.h"
#include "generated/BNGParser.h"

// NFsim in-process invocation
#include "nfsim/NFinput/NFinput.hh"
#include "nfsim/NFinput/NFinput_fromAst.hh"
#include "nfsim/NFcore/NFcore.hh"
#include "nfnext/from_bng.hpp"

#if defined(_WIN32) || defined(__WIN32__) || defined(__CYGWIN__)
#include <process.h>
#else
#include <unistd.h>
#include <sys/wait.h>
#endif

namespace bng::actions {

namespace {

std::string trim(std::string value) {
    auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char c) {
        return std::isspace(c) != 0;
    });
    auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char c) {
        return std::isspace(c) != 0;
    }).base();
    if (first >= last) {
        return {};
    }
    return std::string(first, last);
}

std::string stripQuotes(const std::string& text) {
    if (text.size() >= 2 &&
        ((text.front() == '"' && text.back() == '"') || (text.front() == '\'' && text.back() == '\''))) {
        return text.substr(1, text.size() - 2);
    }
    return text;
}

std::string lowercase(std::string value);

/// The action name of a `generate_hybrid_model` action string.
///
/// The option carries the action source text (`writeXML()`), so the leading
/// identifier is the action name the dispatcher will use.
std::string hybridActionName(const std::string& action) {
    std::size_t length = 0;
    while (length < action.size() &&
           (std::isalnum(static_cast<unsigned char>(action[length])) ||
            action[length] == '_')) {
        ++length;
    }
    return lowercase(action.substr(0, length));
}

/// Whether an action uses a backend that cannot execute a hybrid model.
/// NFsim has a population store and population-aware event execution;
/// finite-network solvers do not.
bool isHybridSimulationAction(const std::string& name) {
    static const std::set<std::string> simulationActions = {
        "simulate",     "simulate_ode", "simulate_ssa",         "simulate_pla",
        "simulate_ps",  "simulate_nf",  "simulate_rm",          "simulate_psa",
        "simulate_protocol", "parameter_scan", "bifurcate",     "linearparametersensitivity"};
    return simulationActions.find(name) != simulationActions.end();
}

/// `simulate({method=>"nf"})` is the long-form alias of `simulate_nf()`.
/// It reaches the same population-aware event loop and is supported on HPP
/// models for the same reason.
bool isHybridNfsimAction(const std::string& requested) {
    const auto actionName = hybridActionName(requested);
    if (actionName == "simulate_nf" || actionName == "simulate_rm") return true;
    if (actionName != "simulate") return false;

    std::string compact;
    compact.reserve(requested.size());
    for (const unsigned char character : requested) {
        if (!std::isspace(character))
            compact.push_back(static_cast<char>(std::tolower(character)));
    }
    for (const std::string option : {
             "method=>nf", "method=>\"nf\"", "method=>'nf'",
             "method=>nfnext", "method=>\"nfnext\"", "method=>'nfnext'",
             "method=>nfcore", "method=>\"nfcore\"", "method=>'nfcore'",
             "method=>rm", "method=>\"rm\"", "method=>'rm'",
             "method=>rulemonkey", "method=>\"rulemonkey\"", "method=>'rulemonkey'"}) {
        std::size_t position = compact.find(option);
        while (position != std::string::npos && position != 0 &&
               compact[position - 1] != '{' && compact[position - 1] != ',') {
            position = compact.find(option, position + 1);
        }
        if (position == std::string::npos) continue;
        const auto end = position + option.size();
        if (end == compact.size() || compact[end] == ',' || compact[end] == '}' ||
            compact[end] == ')') return true;
    }
    return false;
}

bool isHybridNfsimProtocol(const ast::Model& model) {
    const auto& protocol = model.getSimulationProtocol();
    if (protocol.empty()) return false;
    for (const auto& action : protocol) {
        if (!isHybridSimulationAction(lowercase(action.name))) continue;
        std::string requested = action.name + "({";
        bool first = true;
        for (const auto& [key, value] : action.arguments) {
            if (!first) requested += ",";
            first = false;
            requested += key + "=>" + value;
        }
        requested += "})";
        if (!isHybridNfsimAction(requested)) return false;
    }
    return true;
}


ast::SpeciesGraph parseNetSpeciesGraph(const std::string& pattern,
                                       ast::Model& model) {
    auto cleanPattern = trim(pattern);
    // NET uses a double colon for the outer species compartment, while the
    // BNGL species_def grammar accepts one colon in that position. Normalize
    // only the leading outer prefix; molecule-local compartments stay intact.
    if (!cleanPattern.empty() && cleanPattern.front() == '@') {
        const auto separator = cleanPattern.find("::");
        const auto firstMoleculeToken = cleanPattern.find_first_of(".(", 1);
        if (separator != std::string::npos && separator > 1 &&
            (firstMoleculeToken == std::string::npos ||
             separator < firstMoleculeToken)) {
            cleanPattern.replace(separator, 2, ":");
        }
    }
    const std::string normalizedPattern =
        bng::parser::normalizeSpeciesPatternForParser(cleanPattern);
    antlr4::ANTLRInputStream input(normalizedPattern);
    BNGLexer lexer(&input);
    antlr4::CommonTokenStream tokens(&lexer);
    BNGParser parser(&tokens);
    auto* species = parser.species_def();
    if (species == nullptr || parser.getNumberOfSyntaxErrors() != 0) {
        throw std::runtime_error("Could not parse .net species pattern: " +
                                 cleanPattern);
    }

    auto graph = bng::parser::buildPatternGraph(species, model, false);
    auto compartment = bng::parser::extractSpeciesCompartment(species);
    return ast::SpeciesGraph(std::move(graph), std::move(compartment));
}

std::vector<std::string> splitCommaSeparated(const std::string& text) {
    std::vector<std::string> result;
    std::istringstream input(text);
    std::string item;
    while (std::getline(input, item, ',')) {
        item = trim(std::move(item));
        if (!item.empty()) result.push_back(std::move(item));
    }
    return result;
}

void addNetObservables(const io::NetReader::ParseResult& netData,
                       ast::Model& model) {
    std::set<std::string> importedNames;

    for (const auto& line : netData.rawGroupLines) {
        std::istringstream input(line);
        std::vector<std::string> fields;
        std::string field;
        while (input >> field) fields.push_back(std::move(field));
        if (fields.size() < 2) continue;

        const auto& name = fields[1];
        if (!importedNames.insert(name).second) {
            throw std::runtime_error(
                "Duplicate observable name in .net groups: " + name);
        }

        std::vector<std::string> patterns;
        std::string type = "Species";
        if (fields.size() == 2) {
            // An engaged empty weight list is distinct from an ordinary
            // pattern observable with no terms: it records the empty NET group.
            ast::Observable observable(name, type, std::move(patterns));
            observable.setIndexedSpeciesWeights({});
            model.upsertObservable(std::move(observable));
            continue;
        }
        if (fields.size() >= 3 &&
            (lowercase(fields[2]) == "molecules" ||
             lowercase(fields[2]) == "species")) {
            type = fields[2];
            patterns.assign(fields.begin() + 3, fields.end());
            model.upsertObservable(
                ast::Observable(name, type, std::move(patterns)));
        } else {
            std::vector<std::pair<std::size_t, double>> indexedWeights;
            for (std::size_t fieldIndex = 2; fieldIndex < fields.size(); ++fieldIndex) {
                for (const auto& entry : splitCommaSeparated(fields[fieldIndex])) {
                    const auto star = entry.find('*');
                    const auto weightText = star == std::string::npos
                        ? std::string("1") : entry.substr(0, star);
                    const auto speciesIndexText = star == std::string::npos
                        ? entry : entry.substr(star + 1);

                    const auto isUnsignedInteger = [](const std::string& value) {
                        return !value.empty() && std::all_of(
                            value.begin(), value.end(), [](unsigned char c) {
                                return std::isdigit(c) != 0;
                            });
                    };
                    if (!isUnsignedInteger(weightText) ||
                        !isUnsignedInteger(speciesIndexText)) {
                        throw std::runtime_error(
                            "Invalid weighted species reference in .net group '" +
                            name + "': " + entry);
                    }

                    std::size_t weightConsumed = 0;
                    const auto weight = std::stoull(weightText, &weightConsumed);
                    std::size_t indexConsumed = 0;
                    const auto speciesIndex = std::stoull(
                        speciesIndexText, &indexConsumed);
                    if (weightConsumed != weightText.size() || weight == 0 ||
                        weight > static_cast<unsigned long long>(
                                     std::numeric_limits<int>::max()) ||
                        indexConsumed != speciesIndexText.size() ||
                        speciesIndex == 0 || speciesIndex > netData.species.size()) {
                        throw std::runtime_error(
                            "Invalid weighted species reference in .net group '" +
                            name + "': " + entry);
                    }
                    indexedWeights.emplace_back(
                        speciesIndex - 1, static_cast<double>(weight));
                }
            }
            ast::Observable observable(name, type, std::move(patterns));
            observable.setIndexedSpeciesWeights(std::move(indexedWeights));
            model.upsertObservable(std::move(observable));
        }
    }
}

void addNetFunctions(const io::NetReader::ParseResult& netData,
                     ast::Model& model) {
    for (const auto& [signature, expressionText] : netData.functions) {
        const auto open = signature.find('(');
        const auto close = signature.rfind(')');
        if (open == std::string::npos || close == std::string::npos ||
            close < open || !trim(signature.substr(close + 1)).empty()) {
            throw std::runtime_error("Invalid function signature in .net file: " +
                                     signature);
        }

        const auto name = trim(signature.substr(0, open));
        if (name.empty()) {
            throw std::runtime_error("Invalid function signature in .net file: " +
                                     signature);
        }
        std::vector<std::string> arguments;
        const auto argumentsText = trim(signature.substr(open + 1, close - open - 1));
        if (!argumentsText.empty()) {
            arguments = splitCommaSeparated(argumentsText);
        }
        const auto expression = bng::parser::parseExpression(expressionText);

        const auto existing = std::find_if(
            model.getFunctions().begin(), model.getFunctions().end(),
            [&](const auto& function) { return function.getName() == name; });
        if (existing != model.getFunctions().end()) {
            if (existing->getArgs() != arguments ||
                existing->getExpression().toString() != expression.toString()) {
                throw std::runtime_error(
                    "Conflicting function definition while reading .net file: " + name);
            }
            continue;
        }

        model.addFunction(ast::Function(name, std::move(arguments), expression));
    }
}

std::size_t parseNetReactionIndex(const std::string& text,
                                  const std::string& line) {
    if (text.empty() || !std::all_of(text.begin(), text.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        })) {
        throw std::runtime_error("Invalid reaction index '" + text +
                                 "' in .net reaction: " + line);
    }
    try {
        std::size_t consumed = 0;
        const unsigned long long parsed = std::stoull(text, &consumed);
        if (consumed != text.size() || parsed == 0 ||
            parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("out of range");
        }
        return static_cast<std::size_t>(parsed);
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid reaction index '" + text +
                                 "' in .net reaction: " + line);
    }
}

std::vector<std::size_t> parseNetSpeciesIndices(const std::string& text,
                                                std::size_t speciesCount,
                                                const char* role,
                                                const std::string& line) {
    std::vector<std::size_t> indices;
    if (text == "0") {
        return indices;
    }
    if (text.empty() || text.back() == ',') {
        throw std::runtime_error(std::string("Invalid ") + role +
                                 " species index list '" + text +
                                 "' in .net reaction: " + line);
    }
    std::istringstream items(text);
    std::string item;
    while (std::getline(items, item, ',')) {
        if (item.empty() || !std::all_of(item.begin(), item.end(), [](unsigned char c) {
                return std::isdigit(c) != 0;
            })) {
            throw std::runtime_error(std::string("Invalid ") + role +
                                     " species index '" + item +
                                     "' in .net reaction: " + line);
        }
        unsigned long long parsed = 0;
        try {
            std::size_t consumed = 0;
            parsed = std::stoull(item, &consumed);
            if (consumed != item.size()) {
                throw std::runtime_error("trailing characters");
            }
        } catch (const std::exception&) {
            throw std::runtime_error(std::string("Invalid ") + role +
                                     " species index '" + item +
                                     "' in .net reaction: " + line);
        }
        if (parsed == 0 || parsed > static_cast<unsigned long long>(speciesCount)) {
            throw std::runtime_error(std::string("Out-of-bounds ") + role +
                                     " species index '" + item +
                                     "' (valid range 1.." + std::to_string(speciesCount) +
                                     ") in .net reaction: " + line);
        }
        indices.push_back(static_cast<std::size_t>(parsed - 1));
    }
    return indices;
}

void addNetCompartments(const io::NetReader::ParseResult& netData, ast::Model& model) {
    if (!netData.parsedCompartments.empty()) {
        for (const auto& parsed : netData.parsedCompartments) {
            double volume = parsed.getVolume();
            std::optional<ast::Expression> volExpr = parsed.getVolumeExpression();
            if (volExpr.has_value()) {
                try {
                    volume = volExpr->evaluate([&](const std::string& paramName) {
                        return model.getParameters().evaluate(paramName);
                    });
                } catch (...) {
                    volume = parsed.getVolume();
                }
            }
            bool updated = false;
            for (auto& existing : model.getCompartments()) {
                if (existing.getName() == parsed.getName()) {
                    existing.setVolume(volume);
                    if (volExpr.has_value()) {
                        existing.setVolumeExpression(*volExpr);
                    }
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                ast::Compartment comp(
                    parsed.getName(), volume, parsed.getDimension(), parsed.getParent());
                if (volExpr.has_value()) {
                    comp.setVolumeExpression(*volExpr);
                }
                model.addCompartment(std::move(comp));
            }
        }
        return;
    }
    for (const auto& rawLine : netData.compartments) {
        std::string line = rawLine;
        const auto hashPos = line.find('#');
        if (hashPos != std::string::npos) {
            line.erase(hashPos);
        }
        std::istringstream iss(line);
        std::vector<std::string> tokens;
        std::string tok;
        while (iss >> tok) {
            tokens.push_back(tok);
        }
        if (tokens.size() < 3) {
            continue;
        }
        std::size_t offset = 0;
        const bool firstIsDigits = !tokens[0].empty() &&
            std::all_of(tokens[0].begin(), tokens[0].end(), [](unsigned char ch) {
                return std::isdigit(ch) != 0;
            });
        if (firstIsDigits && tokens.size() >= 4) {
            offset = 1;
        }
        if (offset + 3 > tokens.size()) {
            continue;
        }
        const std::string& name = tokens[offset];
        int dimension = 3;
        try {
            dimension = std::stoi(tokens[offset + 1]);
        } catch (...) {
            continue;
        }
        const auto isCompartmentIdentifier = [](const std::string& token) {
            if (token.empty()) return false;
            const unsigned char first = static_cast<unsigned char>(token.front());
            if (!(std::isalpha(first) != 0 || first == '_')) return false;
            if (!std::all_of(token.begin() + 1, token.end(), [](unsigned char ch) {
                    return std::isalnum(ch) != 0 || ch == '_';
                })) {
                return false;
            }
            const auto lowered = lowercase(token);
            return lowered != "and" && lowered != "or" &&
                   lowered != "xor" && lowered != "not";
        };
        const auto endsWithExpressionOperator = [](const std::string& token) {
            if (token.empty()) return false;
            const char back = token.back();
            if (back == '+' || back == '-' || back == '*' || back == '/' ||
                back == '^' || back == '%' || back == ',' || back == '(' ||
                back == '=' || back == '<' || back == '>' || back == '&' ||
                back == '|' || back == '!' || back == '~') {
                return true;
            }
            const auto lowered = lowercase(token);
            return lowered == "and" || lowered == "or" ||
                   lowered == "xor" || lowered == "not";
        };

        std::size_t volEnd = tokens.size();
        std::string parent;
        if (tokens.size() > offset + 3 && isCompartmentIdentifier(tokens.back())) {
            int parenDepth = 0;
            bool balanced = true;
            for (std::size_t idx = offset + 2; idx + 1 < tokens.size(); ++idx) {
                for (const char ch : tokens[idx]) {
                    if (ch == '(') {
                        ++parenDepth;
                    } else if (ch == ')') {
                        --parenDepth;
                        if (parenDepth < 0) {
                            balanced = false;
                            break;
                        }
                    }
                }
                if (!balanced) break;
            }
            if (balanced && parenDepth == 0 &&
                !endsWithExpressionOperator(tokens[tokens.size() - 2])) {
                parent = tokens.back();
                volEnd = tokens.size() - 1;
            }
        }
        std::string volText;
        for (std::size_t idx = offset + 2; idx < volEnd; ++idx) {
            if (idx > offset + 2) volText.push_back(' ');
            volText += tokens[idx];
        }
        double volume = 1.0;
        std::optional<ast::Expression> volExpr;
        try {
            volExpr = parser::parseExpression(volText);
            volume = volExpr->evaluate([&](const std::string& paramName) {
                return model.getParameters().evaluate(paramName);
            });
        } catch (...) {
            try {
                volume = std::stod(volText);
            } catch (...) {
                volume = 1.0;
            }
        }
        bool updated = false;
        for (auto& existing : model.getCompartments()) {
            if (existing.getName() == name) {
                existing.setVolume(volume);
                if (volExpr.has_value()) {
                    existing.setVolumeExpression(*volExpr);
                }
                updated = true;
                break;
            }
        }
        if (!updated) {
            ast::Compartment comp(name, volume, dimension, parent);
            if (volExpr.has_value()) {
                comp.setVolumeExpression(*volExpr);
            }
            model.addCompartment(std::move(comp));
        }
    }
}

void loadNetParameters(const std::filesystem::path& netPath,
                       const io::NetReader::ParseResult& parseResult,
                       const std::function<void(ast::Parameter)>& replaceFn) {
    std::set<std::string> loaded;
    std::ifstream in(netPath);
    if (in) {
        std::string line;
        bool inParameters = false;
        while (std::getline(in, line)) {
            const auto hashPos = line.find('#');
            if (hashPos != std::string::npos) {
                line.erase(hashPos);
            }
            const auto trimmed = trim(line);
            if (trimmed.empty()) {
                continue;
            }
            std::istringstream header(trimmed);
            std::string firstWord, secondWord;
            header >> firstWord >> secondWord;
            const auto firstLower = lowercase(firstWord);
            const auto secondLower = lowercase(secondWord);
            if (firstLower == "begin") {
                inParameters = (secondLower == "parameters");
                continue;
            }
            if (firstLower == "end") {
                if (inParameters) {
                    inParameters = false;
                }
                continue;
            }
            if (!inParameters) {
                continue;
            }
            std::istringstream pss(trimmed);
            std::string tok1;
            if (!(pss >> tok1)) {
                continue;
            }
            std::string paramName;
            std::string exprText;
            const bool firstIsIndex = !tok1.empty() &&
                std::all_of(tok1.begin(), tok1.end(), [](unsigned char ch) {
                    return std::isdigit(ch) != 0;
                });
            if (firstIsIndex) {
                if (!(pss >> paramName)) {
                    continue;
                }
                std::getline(pss, exprText);
            } else {
                paramName = tok1;
                std::getline(pss, exprText);
            }
            exprText = trim(exprText);
            if (paramName.empty() || exprText.empty()) {
                continue;
            }
            try {
                auto expr = parser::parseExpression(exprText);
                replaceFn(ast::Parameter(paramName, std::move(expr)));
                loaded.insert(paramName);
            } catch (...) {
                const auto it = parseResult.parameters.find(paramName);
                if (it != parseResult.parameters.end()) {
                    replaceFn(ast::Parameter(paramName, ast::Expression::number(it->second)));
                    loaded.insert(paramName);
                }
            }
        }
    }
    for (const auto& [name, value] : parseResult.parameters) {
        if (loaded.find(name) == loaded.end()) {
            replaceFn(ast::Parameter(name, ast::Expression::number(value)));
        }
    }
}

engine::GeneratedNetwork networkFromNetData(
    const io::NetReader::ParseResult& netData, ast::Model& model) {
    engine::GeneratedNetwork network;
    network.ratesIncludeUnitConversion = true;
    // NET reaction and group references use stable 1-based species rows.
    // Preserve duplicate rows while rebuilding the imported network.
    network.species.setCheckIso(false);

    // Pre-pass: collect all component states observed across every .net species
    // so MoleculeType definitions include all states (e.g. both ~0 and ~P)
    // before any PatternGraph is materialized.
    for (const auto& [pattern, amountText] : netData.species) {
        (void)amountText;
        std::string cleanPattern = trim(pattern);
        if (!cleanPattern.empty() && cleanPattern.front() == '@') {
            const auto separator = cleanPattern.find("::");
            const auto firstMoleculeToken = cleanPattern.find_first_of(".(", 1);
            if (separator != std::string::npos && separator > 1 &&
                (firstMoleculeToken == std::string::npos ||
                 separator < firstMoleculeToken)) {
                if (separator + 2 < cleanPattern.size() &&
                    cleanPattern[separator + 2] == '$') {
                    cleanPattern.erase(separator + 2, 1);
                }
                cleanPattern.replace(separator, 2, ":");
            }
        }
        if (!cleanPattern.empty() && cleanPattern.front() == '$') {
            cleanPattern.erase(cleanPattern.begin());
        }
        try {
            const std::string normalizedPattern =
                bng::parser::normalizeSpeciesPatternForParser(cleanPattern);
            antlr4::ANTLRInputStream input(normalizedPattern);
            BNGLexer lexer(&input);
            antlr4::CommonTokenStream tokens(&lexer);
            BNGParser parser(&tokens);
            auto* speciesCtx = parser.species_def();
            if (speciesCtx != nullptr && parser.getNumberOfSyntaxErrors() == 0) {
                for (auto* mp : speciesCtx->molecule_pattern()) {
                    if (mp == nullptr) continue;
                    auto fragment = bng::parser::inferMoleculeTypeFromPattern(mp);
                    if (auto* existing = model.findMoleculeType(fragment.getName())) {
                        existing->mergeInferredComponents(fragment.getComponents());
                    } else {
                        model.addMoleculeType(std::move(fragment));
                    }
                }
            }
        } catch (...) {
            // Defer parse errors to the main loop below for contextual diagnostics.
        }
    }

    for (const auto& [pattern, amountText] : netData.species) {
        bool isConstant = false;
        std::string cleanPattern = pattern;
        if (!cleanPattern.empty() && cleanPattern.front() == '@') {
            const auto separator = cleanPattern.find("::");
            const auto firstMoleculeToken = cleanPattern.find_first_of(".(", 1);
            if (separator != std::string::npos && separator > 1 &&
                (firstMoleculeToken == std::string::npos ||
                 separator < firstMoleculeToken) &&
                separator + 2 < cleanPattern.size() &&
                cleanPattern[separator + 2] == '$') {
                isConstant = true;
                cleanPattern.erase(separator + 2, 1);
            }
        }
        if (!cleanPattern.empty() && cleanPattern.front() == '$') {
            isConstant = true;
            cleanPattern.erase(cleanPattern.begin());
        }

        auto graph = parseNetSpeciesGraph(cleanPattern, model);
        double amount = 0.0;
        bool parsedNumericLiteral = false;
        try {
            std::size_t parsedCharacters = 0;
            const double numericValue = std::stod(amountText, &parsedCharacters);
            if (parsedCharacters == amountText.size()) {
                amount = numericValue;
                parsedNumericLiteral = true;
            }
        } catch (const std::invalid_argument&) {
            // Non-literal amounts are BNGL expressions evaluated against the
            // parameter context loaded with the network.
        } catch (const std::out_of_range&) {
            // Parse as an expression below so overflow receives a contextual
            // diagnostic instead of being replaced by zero.
        }
        if (!parsedNumericLiteral) {
            try {
                const auto amountExpression = bng::parser::parseExpression(amountText);
                amount = amountExpression.evaluate(
                    [&model](const std::string& name) {
                        return model.getParameters().evaluate(name);
                    });
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    "Failed to evaluate .net initial amount '" + amountText +
                    "' for species '" + pattern + "': " + error.what());
            }
        }
        if (!std::isfinite(amount)) {
            throw std::runtime_error(
                ".net initial amount for species '" + pattern +
                "' is not finite: " + amountText);
        }
        const auto speciesCompartment = graph.getCompartment();
        network.species.add(ast::Species(
            std::move(graph), amount, isConstant, speciesCompartment));
    }

    for (const auto& line : netData.reactions) {
        std::istringstream input(line);
        std::string index, reactantsText, productsText, rate;
        if (!(input >> index >> reactantsText >> productsText)) {
            throw std::runtime_error("Malformed .net reaction line: " + line);
        }
        std::getline(input, rate);
        const auto rateStart = rate.find_first_not_of(" \t");
        if (rateStart != std::string::npos) rate = rate.substr(rateStart);
        const auto comment = rate.find('#');
        if (comment != std::string::npos) rate = rate.substr(0, comment);
        while (!rate.empty() && std::isspace(static_cast<unsigned char>(rate.back()))) {
            rate.pop_back();
        }

        std::optional<ast::Expression> delayExpression;
        bool nonConsuming = false;
        const auto delayStart = rate.find(" delay=");
        if (delayStart != std::string::npos) {
            auto metadata = rate.substr(delayStart + 1);
            rate.erase(delayStart);
            const auto nonConsumingAt = metadata.find(" NonConsuming");
            if (nonConsumingAt != std::string::npos) {
                nonConsuming = true;
                metadata.erase(nonConsumingAt);
            }
            if (metadata.rfind("delay=", 0) != 0 || metadata.size() == 6) {
                throw std::runtime_error("Invalid delayed reaction metadata in .net reaction: " + line);
            }
            delayExpression = parser::parseExpression(metadata.substr(6));
        }
        if (nonConsuming && !delayExpression) {
            throw std::runtime_error("NonConsuming requires delay=<expr> in .net reaction: " + line);
        }

        const auto reactionIndex = parseNetReactionIndex(index, line);
        const auto reactants = parseNetSpeciesIndices(
            reactantsText, network.species.size(), "reactant", line);
        const auto products = parseNetSpeciesIndices(
            productsText, network.species.size(), "product", line);
        const bool absoluteFlux =
            netData.absoluteFluxReactionIndices.count(reactionIndex) != 0;
        network.reactions.add(ast::Rxn(
            index, reactants, products, rate, 1.0, {}, std::nullopt,
            std::move(delayExpression), nonConsuming, absoluteFlux));
    }

    addNetCompartments(netData, model);
    addNetObservables(netData, model);
    addNetFunctions(netData, model);
    return network;
}

std::vector<std::string> parseQuotedStringList(const std::string& text,
                                               const std::string& name) {
    auto value = trim(text);
    if (value.size() < 2 || value.front() != '[' || value.back() != ']') {
        throw std::runtime_error(name + " must be a comma-separated list in square brackets");
    }

    value = value.substr(1, value.size() - 2);
    std::vector<std::string> entries;
    std::size_t start = 0;
    char quote = '\0';
    for (std::size_t i = 0; i <= value.size(); ++i) {
        const char current = i < value.size() ? value[i] : ',';
        if (quote != '\0') {
            if (current == quote) {
                quote = '\0';
            }
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
            continue;
        }
        if (current != ',') {
            continue;
        }

        const auto token = trim(value.substr(start, i - start));
        if (!token.empty()) {
            if (token.size() < 2 ||
                !((token.front() == '"' && token.back() == '"') ||
                  (token.front() == '\'' && token.back() == '\''))) {
                throw std::runtime_error(name + " entries must be quoted strings");
            }
            entries.push_back(stripQuotes(token));
        } else if (!entries.empty() || i != value.size()) {
            throw std::runtime_error(name + " must not contain empty entries");
        }
        start = i + 1;
    }
    if (quote != '\0') {
        throw std::runtime_error(name + " contains an unterminated quoted string");
    }
    return entries;
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

double parseScalarValue(const std::string& text, ast::Model& model) {
    const std::string raw = stripQuotes(trim(text));
    if (raw.empty()) {
        throw std::runtime_error("Unsupported scalar action value: '" + text + "'");
    }

    // Keep identifiers intact while parsing expressions. The lexer recognizes
    // Fortran D exponents as numeric tokens, and parseNumberLiteral normalizes
    // only those tokens before passing them to std::stod.
    if (model.getParameters().contains(raw)) {
        if (model.getParameters().expressionIsTimeDependent(
                ast::Expression::identifier(raw))) {
            throw std::runtime_error(
                "Unsupported time-dependent scalar action value: '" + text + "'");
        }
        return model.getParameters().evaluate(raw);
    }

    std::size_t consumed = 0;
    try {
        const double parsed = std::stod(raw, &consumed);
        if (consumed == raw.size()) {
            return parsed;
        }
    } catch (const std::exception&) {
        // Fall through to full expression parsing below.
    }

    std::optional<ast::Expression> parsedExpr;
    try {
        parsedExpr = bng::parser::parseExpression(raw);
    } catch (const std::exception&) {
        // Report contextual scalar error below.
    }
    if (parsedExpr.has_value()) {
        if (model.getParameters().expressionIsTimeDependent(*parsedExpr)) {
            throw std::runtime_error(
                "Unsupported time-dependent scalar action value: '" + text + "'");
        }
        try {
            return parsedExpr->evaluate([&](const std::string& name) {
                return model.getParameters().evaluate(name);
            });
        } catch (const std::exception&) {
            // Report contextual scalar error below.
        }
    }

    throw std::runtime_error("Unsupported scalar action value: '" + text + "'");
}

std::vector<double> parseSampleTimes(const std::string& text, ast::Model& model) {
    std::string value = trim(stripQuotes(text));
    if (value.size() < 2 || value.front() != '[' || value.back() != ']') {
        throw std::runtime_error(
            "sample_times must be a comma-separated list enclosed in square brackets");
    }
    value = value.substr(1, value.size() - 2);
    std::vector<double> times;
    std::size_t start = 0;
    while (start <= value.size()) {
        const auto comma = value.find(',', start);
        const auto token = trim(value.substr(start, comma == std::string::npos
                                                       ? std::string::npos
                                                       : comma - start));
        if (token.empty()) {
            throw std::runtime_error("sample_times must not contain empty entries");
        }
        const double time = parseScalarValue(token, model);
        if (!std::isfinite(time)) {
            throw std::runtime_error("sample_times must contain only finite values");
        }
        times.push_back(time);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (times.empty()) {
        throw std::runtime_error("sample_times must not be empty");
    }
    for (std::size_t i = 1; i < times.size(); ++i) {
        if (times[i] <= times[i - 1]) {
            throw std::runtime_error(
                "sample_times must be strictly increasing");
        }
    }
    return times;
}

struct LegacyNfParamOptions {
    bool verbose = false;
    bool complex = false;
    bool explicitlyStrictMolecularity = false;
    bool disableMolecularity = false;
    bool noComplexScopedLocalFunctions = false;
    bool noOnTheFlyObservables = false;
    bool binaryOutput = false;
    bool printFunctions = false;
    bool connectivity = false;
    std::optional<int> globalMoleculeLimit;
    std::optional<int> traversalLimit;
    std::optional<unsigned long> seed;
    std::optional<double> equilibration;
    std::optional<std::string> rnfFile;
    bool useRuleMonkey = false;
};

std::vector<std::string> tokenizeLegacyNfParams(const std::string& raw) {
    std::vector<std::string> tokens;
    std::string token;
    char quote = '\0';
    bool escaped = false;

    for (const char current : raw) {
        if (escaped) {
            token.push_back(current);
            escaped = false;
            continue;
        }
        if (current == '\\' && quote != '\'') {
            escaped = true;
            continue;
        }
        if (quote != '\0') {
            if (current == quote) {
                quote = '\0';
            } else {
                token.push_back(current);
            }
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
        } else if (std::isspace(static_cast<unsigned char>(current))) {
            if (!token.empty()) {
                tokens.push_back(std::move(token));
                token.clear();
            }
        } else {
            token.push_back(current);
        }
    }

    if (escaped || quote != '\0') {
        throw std::runtime_error("NFsim param contains an unterminated quote or escape");
    }
    if (!token.empty()) tokens.push_back(std::move(token));
    return tokens;
}

int parseLegacyNfInt(const std::string& value,
                     const std::string& flag,
                     ast::Model& model) {
    const std::string trimmed = trim(value);
    if (!trimmed.empty()) {
        std::size_t consumed = 0;
        try {
            const long long parsed = std::stoll(trimmed, &consumed);
            if (consumed == trimmed.size() &&
                parsed >= std::numeric_limits<int>::min() &&
                parsed <= std::numeric_limits<int>::max()) {
                return static_cast<int>(parsed);
            }
        } catch (const std::exception&) {
        }
        try {
            const double scalar =
                InMemoryActionExecutor::parseScalarValue(trimmed, model);
            if (std::isfinite(scalar) && std::floor(scalar) == scalar &&
                scalar >= static_cast<double>(std::numeric_limits<int>::min()) &&
                scalar <= static_cast<double>(std::numeric_limits<int>::max())) {
                return static_cast<int>(scalar);
            }
        } catch (const std::exception&) {
        }
    }
    throw std::runtime_error(
        "NFsim param flag '" + flag + "' requires an integer value");
}

unsigned long parseLegacyNfSeed(const std::string& value) {
    const std::string trimmed = trim(value);
    if (trimmed.empty() || !std::all_of(trimmed.begin(), trimmed.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        })) {
        throw std::runtime_error("NFsim param flag '-seed' requires a non-negative integer");
    }
    std::size_t consumed = 0;
    try {
        const unsigned long parsed = std::stoul(trimmed, &consumed);
        if (consumed != trimmed.size()) throw std::runtime_error("trailing");
        return parsed;
    } catch (const std::exception&) {
        throw std::runtime_error("NFsim param flag '-seed' requires a non-negative integer");
    }
}

LegacyNfParamOptions parseLegacyNfParams(const std::string& raw, ast::Model& model) {
    LegacyNfParamOptions options;
    const auto tokens = tokenizeLegacyNfParams(raw);
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::string& token = tokens[index];
        std::string flag = token;
        std::string inlineValue;
        if (const auto equals = token.find('='); equals != std::string::npos) {
            flag = token.substr(0, equals);
            inlineValue = token.substr(equals + 1);
        }
        flag = lowercase(flag);

        const auto readValue = [&](const std::string& name) -> std::string {
            if (!inlineValue.empty()) return inlineValue;
            if (index + 1 >= tokens.size() ||
                tokens[index + 1].rfind("-", 0) == 0) {
                throw std::runtime_error(
                    "NFsim param flag '" + name + "' requires a value");
            }
            return tokens[++index];
        };

        if (flag == "-v" || flag == "--verbose") {
            options.verbose = true;
        } else if (flag == "-cb" || flag == "--complex" || flag == "-complex") {
            options.complex = true;
            if (flag == "-cb") options.explicitlyStrictMolecularity = true;
        } else if (flag == "-bscb" || flag == "--bscb") {
            options.explicitlyStrictMolecularity = true;
            options.complex = true;
        } else if (flag == "-no-bscb" || flag == "--no-bscb") {
            options.disableMolecularity = true;
        } else if (flag == "-nocslf" || flag == "--nocslf") {
            options.noComplexScopedLocalFunctions = true;
        } else if (flag == "-notf" || flag == "--notf") {
            options.noOnTheFlyObservables = true;
        } else if (flag == "-b" || flag == "--binary" || flag == "-binary_output") {
            options.binaryOutput = true;
        } else if (flag == "-ogf" || flag == "--print-functions" ||
                   flag == "-print_functions") {
            options.printFunctions = true;
        } else if (flag == "-connect" || flag == "-pcg" || flag == "--connect") {
            options.connectivity = true;
        } else if (flag == "-gml" || flag == "--gml") {
            const auto value = lowercase(readValue(flag));
            if (value == "auto" || value == "none" || value == "nolimit") {
                options.globalMoleculeLimit = -1;
            } else {
                const int parsed = parseLegacyNfInt(value, flag, model);
                if (parsed < 0) {
                    throw std::runtime_error(
                        "NFsim param flag '-gml' requires a non-negative integer or auto");
                }
                options.globalMoleculeLimit = parsed;
            }
        } else if (flag == "-utl" || flag == "--utl") {
            options.traversalLimit = parseLegacyNfInt(readValue(flag), flag, model);
        } else if (flag == "-seed" || flag == "--seed") {
            options.seed = parseLegacyNfSeed(readValue(flag));
        } else if (flag == "-eq" || flag == "--equil") {
            const auto value = readValue(flag);
            const double parsed = parseScalarValue(value, model);
            if (!std::isfinite(parsed) || parsed < 0.0) {
                throw std::runtime_error(
                    "NFsim param flag '-eq' requires a finite non-negative value");
            }
            options.equilibration = parsed;
        } else if (flag == "-rnf" || flag == "--rnf") {
            options.rnfFile = readValue(flag);
        } else if (flag == "-rm" || flag == "--rm" ||
                   flag == "-rulemonkey" || flag == "--rulemonkey") {
            options.useRuleMonkey = true;
        } else {
            throw std::runtime_error(
                "NFsim param flag '" + token +
                "' is not supported by the in-process adapter");
        }
    }
    return options;
}

std::filesystem::path normalizedDir(std::filesystem::path dir) {
    if (dir.empty()) {
        dir = std::filesystem::current_path();
    } else {
        dir = std::filesystem::absolute(dir);
    }
    dir = dir.lexically_normal();
    while (dir.has_relative_path() &&
           (dir.filename().empty() || dir.filename() == ".")) {
        dir = dir.parent_path();
    }
    return dir;
}

std::filesystem::path normalizedOutputBaseDir(const std::filesystem::path& sourcePath) {
    return normalizedDir(sourcePath.parent_path());
}

std::filesystem::path resolveConfinedPath(
    const std::filesystem::path& confinementBaseDir,
    const std::filesystem::path& relativeResolveDir,
    const std::filesystem::path& rawPath,
    const std::string& contextLabel,
    const char* directionLabel,
    const char* dirRoleLabel,
    bool allowCanonicalPrefixMatch) {
    if (rawPath.empty()) {
        throw std::runtime_error(
            contextLabel + ": " + directionLabel + " path must not be empty");
    }
    const auto baseDir = normalizedDir(confinementBaseDir);
    const auto resolveDir = normalizedDir(relativeResolveDir);
    const auto combined = rawPath.is_absolute() ? rawPath : (resolveDir / rawPath);
    const auto normalized = combined.lexically_normal();

    // Resolve symlinks on both the root and every traversed component
    // (including dangling symlinks) so symlinks cannot escape confinement.
    std::error_code baseEc;
    auto canonicalBase = std::filesystem::weakly_canonical(baseDir, baseEc);
    if (baseEc || canonicalBase.empty()) {
        canonicalBase = baseDir;
    }
    while (canonicalBase.has_relative_path() &&
           (canonicalBase.filename().empty() || canonicalBase.filename() == ".")) {
        canonicalBase = canonicalBase.parent_path();
    }

    auto relative = normalized.lexically_relative(baseDir);
    auto isValidRelative = [](const std::filesystem::path& rel) {
        if (rel.empty() || rel.is_absolute() || rel == ".") return false;
        return *rel.begin() != "..";
    };
    std::filesystem::path walkRelative = relative;
    if (!isValidRelative(relative)) {
        bool matchedCanonical = false;
        if (allowCanonicalPrefixMatch && rawPath.is_absolute()) {
            std::error_code canonEc;
            auto canonicalNormalized = std::filesystem::weakly_canonical(normalized, canonEc);
            if (!canonEc && !canonicalNormalized.empty()) {
                const auto canonRel = canonicalNormalized.lexically_relative(canonicalBase);
                if (isValidRelative(canonRel)) {
                    walkRelative = canonRel;
                    matchedCanonical = true;
                }
            }
        }
        if (!matchedCanonical) {
            throw std::runtime_error(
                contextLabel + ": " + directionLabel + " path '" + rawPath.string() +
                "' escapes " + dirRoleLabel + " directory '" + baseDir.string() + "'");
        }
    }

    std::filesystem::path probe = canonicalBase;
    for (const auto& part : walkRelative) {
        probe /= part;
        int hops = 0;
        for (; hops < 16; ++hops) {
            std::error_code symEc;
            const auto st = std::filesystem::symlink_status(probe, symEc);
            if (symEc || !std::filesystem::is_symlink(st)) {
                break;
            }
            auto linkTarget = std::filesystem::read_symlink(probe, symEc);
            if (symEc) {
                throw std::runtime_error(
                    contextLabel + ": " + directionLabel + " path '" + rawPath.string() +
                    "' contains unreadable symlink inside '" + baseDir.string() + "'");
            }
            if (!linkTarget.is_absolute()) {
                linkTarget = probe.parent_path() / linkTarget;
            }
            std::error_code targetEc;
            auto resolvedLink = std::filesystem::weakly_canonical(linkTarget, targetEc);
            if (targetEc || resolvedLink.empty()) {
                resolvedLink = linkTarget.lexically_normal();
            }
            const auto linkRel = resolvedLink.lexically_relative(canonicalBase);
            if (linkRel.empty() || linkRel.is_absolute() ||
                *linkRel.begin() == "..") {
                throw std::runtime_error(
                    contextLabel + ": " + directionLabel + " path '" + rawPath.string() +
                    "' escapes " + dirRoleLabel + " directory '" + baseDir.string() + "' via symlink");
            }
            probe = resolvedLink;
        }
        if (hops == 16) {
            throw std::runtime_error(
                contextLabel + ": " + directionLabel + " path '" + rawPath.string() +
                "' exceeds symlink depth limit inside '" + baseDir.string() + "'");
        }
    }

    std::error_code targetEc;
    auto canonicalTarget = std::filesystem::weakly_canonical(normalized, targetEc);
    if (!targetEc && !canonicalTarget.empty()) {
        const auto canonRel = canonicalTarget.lexically_relative(canonicalBase);
        if (!isValidRelative(canonRel)) {
            throw std::runtime_error(
                contextLabel + ": " + directionLabel + " path '" + rawPath.string() +
                "' escapes " + dirRoleLabel + " directory '" + baseDir.string() + "' via symlink");
        }
    }
    return normalized;
}

std::filesystem::path resolveConfinedOutputPath(
    const std::filesystem::path& sourcePath,
    const std::filesystem::path& rawPath,
    const std::string& contextLabel) {
    const auto baseDir = sourcePath.parent_path();
    return resolveConfinedPath(
        baseDir, baseDir, rawPath, contextLabel, "output", "output", false);
}

struct InputReadPolicy {
    bool allowExternalReads = false;
    bool confineExternalAbsolute = true;
};

std::filesystem::path resolveConfinedInputPath(
    const std::filesystem::path& inputRootDir,
    const std::filesystem::path& currentInputSourcePath,
    const std::filesystem::path& rawPath,
    const std::string& contextLabel,
    const InputReadPolicy& policy) {
    if (rawPath.empty()) {
        throw std::runtime_error(contextLabel + ": input path must not be empty");
    }
    if (policy.allowExternalReads) {
        if (rawPath.is_absolute()) {
            return rawPath.lexically_normal();
        }
        return (normalizedOutputBaseDir(currentInputSourcePath) / rawPath).lexically_normal();
    }
    if (rawPath.is_absolute() && !policy.confineExternalAbsolute) {
        const bool hasParentTraversal = std::any_of(
            rawPath.begin(), rawPath.end(),
            [](const std::filesystem::path& part) { return part == ".."; });
        if (hasParentTraversal) {
            throw std::runtime_error(
                contextLabel + ": input path '" + rawPath.string() +
                "' must not contain '..' path traversal");
        }
        return rawPath.lexically_normal();
    }
    return resolveConfinedPath(
        inputRootDir, currentInputSourcePath.parent_path(), rawPath,
        contextLabel, "input", "model", true);
}

std::filesystem::path resolveRnfPath(const std::string& rawPath,
                                     const std::filesystem::path& inputRootDir,
                                     const std::filesystem::path& currentInputSourcePath,
                                     const InputReadPolicy& policy) {
    return resolveConfinedInputPath(
        inputRootDir, currentInputSourcePath, rawPath, "simulate_nf -rnf", policy);
}

LegacyNfParamOptions mergeRnfHeaderParams(
    const LegacyNfParamOptions& explicitOpts,
    const std::map<std::string, std::string>& rnfArgMap,
    ast::Model& model) {
    std::string headerRaw;
    for (const auto& [key, val] : rnfArgMap) {
        if (key == "rnf" || key == "xml" || key == "o") continue;
        if (!headerRaw.empty()) headerRaw.push_back(' ');
        headerRaw += "-" + key;
        if (!val.empty()) {
            headerRaw += " \"" + val + "\"";
        }
    }
    if (headerRaw.empty()) return explicitOpts;
    LegacyNfParamOptions merged = parseLegacyNfParams(headerRaw, model);
    merged.verbose = merged.verbose || explicitOpts.verbose;
    merged.complex = merged.complex || explicitOpts.complex;
    merged.explicitlyStrictMolecularity =
        merged.explicitlyStrictMolecularity || explicitOpts.explicitlyStrictMolecularity;
    merged.disableMolecularity =
        merged.disableMolecularity || explicitOpts.disableMolecularity;
    merged.noComplexScopedLocalFunctions =
        merged.noComplexScopedLocalFunctions || explicitOpts.noComplexScopedLocalFunctions;
    merged.noOnTheFlyObservables =
        merged.noOnTheFlyObservables || explicitOpts.noOnTheFlyObservables;
    merged.binaryOutput = merged.binaryOutput || explicitOpts.binaryOutput;
    merged.printFunctions = merged.printFunctions || explicitOpts.printFunctions;
    merged.useRuleMonkey = merged.useRuleMonkey || explicitOpts.useRuleMonkey;
    merged.connectivity = merged.connectivity || explicitOpts.connectivity;
    if (explicitOpts.globalMoleculeLimit.has_value()) {
        merged.globalMoleculeLimit = explicitOpts.globalMoleculeLimit;
    }
    if (explicitOpts.traversalLimit.has_value()) {
        merged.traversalLimit = explicitOpts.traversalLimit;
    }
    if (explicitOpts.seed.has_value()) {
        merged.seed = explicitOpts.seed;
    }
    if (explicitOpts.equilibration.has_value()) {
        merged.equilibration = explicitOpts.equilibration;
    }
    merged.rnfFile = explicitOpts.rnfFile;
    return merged;
}

std::vector<double> parseScalarList(const std::string& text,
                                    ast::Model& model,
                                    const std::string& name) {
    std::string value = trim(stripQuotes(text));
    if (value.size() < 2 || value.front() != '[' || value.back() != ']') {
        throw std::runtime_error(
            name + " must be a comma-separated list enclosed in square brackets");
    }

    value = value.substr(1, value.size() - 2);
    std::vector<double> values;
    std::size_t tokenStart = 0;
    int parentheses = 0;
    int brackets = 0;
    char quote = '\0';

    const auto appendToken = [&](std::size_t tokenEnd) {
        const auto token = trim(value.substr(tokenStart, tokenEnd - tokenStart));
        if (token.empty()) {
            throw std::runtime_error(name + " must not contain empty entries");
        }
        const double parsed = parseScalarValue(token, model);
        if (!std::isfinite(parsed)) {
            throw std::runtime_error(name + " must contain only finite values");
        }
        values.push_back(parsed);
    };

    for (std::size_t i = 0; i < value.size(); ++i) {
        const char current = value[i];
        if (quote != '\0') {
            if (current == quote && (i == 0 || value[i - 1] != '\\')) {
                quote = '\0';
            }
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
        } else if (current == '(') {
            ++parentheses;
        } else if (current == ')') {
            if (--parentheses < 0) {
                throw std::runtime_error(name + " contains unbalanced parentheses");
            }
        } else if (current == '[') {
            ++brackets;
        } else if (current == ']') {
            if (--brackets < 0) {
                throw std::runtime_error(name + " contains unbalanced brackets");
            }
        } else if (current == ',' && parentheses == 0 && brackets == 0) {
            appendToken(i);
            tokenStart = i + 1;
        }
    }

    if (quote != '\0' || parentheses != 0 || brackets != 0) {
        throw std::runtime_error(name + " contains an unbalanced expression");
    }
    if (tokenStart < value.size() || !value.empty()) {
        appendToken(value.size());
    }
    if (values.empty()) {
        throw std::runtime_error(name + " must not be empty");
    }
    return values;
}

template <typename IntT>
IntT parseBoundedInt(const std::string& text,
                     ast::Model& model,
                     IntT minVal,
                     IntT maxVal,
                     const std::string& name) {
    const double value = parseScalarValue(text, model);
    if (!std::isfinite(value) || std::floor(value) != value) {
        throw std::runtime_error(
            name + " must be a finite integer (got '" + text + "')");
    }
    if constexpr (std::is_unsigned_v<IntT>) {
        const double limit = std::ldexp(1.0, std::numeric_limits<IntT>::digits);
        const double maxDouble = static_cast<double>(maxVal);
        if (value < static_cast<double>(minVal) ||
            (maxDouble < limit && value > maxDouble)) {
            throw std::runtime_error(
                name + " must be in range [" + std::to_string(minVal) + ", " +
                std::to_string(maxVal) + "] (got '" + text + "')");
        }
        if (value < 0.0 || value >= limit) {
            throw std::runtime_error(
                name + " is out of supported integer range (got '" + text + "')");
        }
        const auto castVal = static_cast<IntT>(value);
        if (castVal < minVal || castVal > maxVal) {
            throw std::runtime_error(
                name + " must be in range [" + std::to_string(minVal) + ", " +
                std::to_string(maxVal) + "] (got '" + text + "')");
        }
        return castVal;
    } else {
        const double maxLimit = std::ldexp(1.0, std::numeric_limits<IntT>::digits);
        const double minLimit = -maxLimit;
        const double minDouble = static_cast<double>(minVal);
        const double maxDouble = static_cast<double>(maxVal);
        if ((minDouble >= minLimit && value < minDouble) ||
            (maxDouble < maxLimit && value > maxDouble)) {
            throw std::runtime_error(
                name + " must be in range [" + std::to_string(minVal) + ", " +
                std::to_string(maxVal) + "] (got '" + text + "')");
        }
        if (value < minLimit || value >= maxLimit) {
            throw std::runtime_error(
                name + " is out of supported integer range (got '" + text + "')");
        }
        const auto castVal = static_cast<IntT>(value);
        if (castVal < minVal || castVal > maxVal) {
            throw std::runtime_error(
                name + " must be in range [" + std::to_string(minVal) + ", " +
                std::to_string(maxVal) + "] (got '" + text + "')");
        }
        return castVal;
    }
}

constexpr std::size_t kMaxSimSteps = 10000000;
constexpr std::size_t kMaxScanPts = 1000000;

// Remove duplicate standalone resolveConfinedOutputPath/normalizedOutputBaseDir block now unified above.

std::size_t parseNonNegativeCount(const std::string& text,
                                  ast::Model& model,
                                  const std::string& name) {
    const double value = parseScalarValue(text, model);
    const double limit = std::ldexp(1.0, std::numeric_limits<std::size_t>::digits);
    if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value ||
        value >= limit) {
        throw std::runtime_error(name + " must be a non-negative integer");
    }
    return static_cast<std::size_t>(value);
}

bool parseBoolean(const std::string& text, bool defaultValue = false) {
    const auto value = lowercase(stripQuotes(trim(text)));
    if (value.empty()) {
        return defaultValue;
    }
    if (value == "1" || value == "true" || value == "yes" || value == "on") {
        return true;
    }
    if (value == "0" || value == "false" || value == "no" || value == "off") {
        return false;
    }
    throw std::runtime_error("Expected a boolean value, got '" + text + "'");
}

struct ScanData {
    std::vector<std::string> columns;
    std::vector<double> values;
};

struct TrajectoryData {
    std::vector<std::string> columns;
    std::vector<std::vector<double>> rows;
};

TrajectoryData readDat(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("sensitivity could not open data file: " + path.string());
    }

    TrajectoryData data;
    std::string line;
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        if (line.front() == '#') {
            std::istringstream header(line.substr(1));
            header >> std::ws;
            std::string column;
            while (header >> column) {
                data.columns.push_back(column);
            }
            continue;
        }

        std::istringstream rowStream(line);
        std::vector<double> row;
        double value = 0.0;
        while (rowStream >> value) {
            if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "sensitivity found a non-finite value in " + path.string());
            }
            row.push_back(value);
        }
        if (!row.empty()) {
            data.rows.push_back(std::move(row));
        }
    }

    if (data.columns.size() < 2 || data.rows.empty()) {
        throw std::runtime_error("sensitivity found an invalid data file: " + path.string());
    }
    for (const auto& row : data.rows) {
        if (row.size() != data.columns.size()) {
            throw std::runtime_error(
                "sensitivity found an inconsistent row in " + path.string());
        }
    }
    return data;
}

void writeSensitivityFile(const std::filesystem::path& baselinePath,
                          const std::filesystem::path& perturbedPath,
                          const std::filesystem::path& outputPath,
                          double parameterDelta) {
    const auto baseline = readDat(baselinePath);
    const auto perturbed = readDat(perturbedPath);
    if (baseline.columns != perturbed.columns ||
        baseline.rows.size() != perturbed.rows.size()) {
        throw std::runtime_error(
            "sensitivity baseline and perturbed trajectories have different shapes");
    }
    for (std::size_t row = 0; row < baseline.rows.size(); ++row) {
        const double tBase = baseline.rows[row][0];
        const double tPert = perturbed.rows[row][0];
        if (!std::isfinite(tBase) || !std::isfinite(tPert) ||
            std::abs(tBase - tPert) >
                1e-12 * std::max({1.0, std::abs(tBase), std::abs(tPert)})) {
            throw std::runtime_error(
                "sensitivity baseline and perturbed trajectories use different time grids");
        }
    }

    std::ofstream output(outputPath);
    if (!output) {
        throw std::runtime_error("sensitivity could not open output file: " + outputPath.string());
    }
    output << std::setw(16) << "# time";
    for (const auto& row : baseline.rows) {
        output << " " << std::setw(16) << std::setprecision(8) << std::scientific
               << row[0];
    }
    output << '\n';

    for (std::size_t column = 1; column < baseline.columns.size(); ++column) {
        output << std::setw(16) << baseline.columns[column];
        for (std::size_t row = 0; row < baseline.rows.size(); ++row) {
            const double sensitivity = parameterDelta == 0.0
                ? 0.0
                : (perturbed.rows[row][column] - baseline.rows[row][column]) /
                      parameterDelta;
            output << " " << std::setw(16) << std::setprecision(8)
                   << std::scientific << sensitivity;
        }
        output << '\n';
    }
}

ScanData readLastGdat(const std::filesystem::path& path, const ast::Model& model) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("parameter_scan could not open observable file: " + path.string());
    }

    std::vector<std::string> columns;
    std::vector<double> lastValues;
    std::string line;
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        if (line.front() == '#') {
            std::istringstream header(line.substr(1));
            header >> std::ws;
            std::string column;
            while (header >> column) {
                columns.push_back(column);
            }
            continue;
        }

        std::istringstream data(line);
        std::vector<double> values;
        double value = 0.0;
        while (data >> value) {
            if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "parameter_scan found a non-finite value in " + path.string());
            }
            values.push_back(value);
        }
        if (!values.empty()) {
            lastValues = std::move(values);
        }
    }

    // Native NFsim output is intentionally headerless.  Recover the stable
    // column contract from the model rather than inventing names or dropping
    // the data from an NF parameter scan.
    if (columns.empty()) {
        columns.push_back("time");
        for (const auto& observable : model.getObservables()) {
            columns.push_back(observable.getName());
        }
    }
    if (columns.size() < 2 || lastValues.size() != columns.size()) {
        throw std::runtime_error(
            "parameter_scan found an invalid observable file: " + path.string());
    }
    columns.erase(columns.begin()); // drop the time column
    lastValues.erase(lastValues.begin());
    return {std::move(columns), std::move(lastValues)};
}

void writeScanFile(const std::filesystem::path& path,
                   const std::string& parameterName,
                   const std::vector<double>& parameterValues,
                   const std::vector<ScanData>& data) {
    if (parameterValues.size() != data.size() || data.empty()) {
        throw std::runtime_error("parameter_scan has no complete scan data");
    }
    for (std::size_t i = 1; i < data.size(); ++i) {
        if (data[i].columns != data[0].columns ||
            data[i].values.size() != data[0].values.size()) {
            throw std::runtime_error(
                "parameter_scan observable columns changed between scan points");
        }
    }

    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("parameter_scan could not open output file: " + path.string());
    }
    output << "#" << std::setw(15) << parameterName;
    for (const auto& column : data[0].columns) {
        output << " " << std::setw(16) << column;
    }
    output << '\n';
    for (std::size_t i = 0; i < parameterValues.size(); ++i) {
        output << std::setw(16) << std::setprecision(8) << std::scientific
               << parameterValues[i];
        for (const auto value : data[i].values) {
            output << " " << std::setw(16) << std::setprecision(8) << std::scientific
                   << value;
        }
        output << '\n';
    }
}

std::string formatScalar(double value) {
    std::ostringstream output;
    output << std::setprecision(17) << value;
    return output.str();
}

void applySbmlUnitMetadata(const io::NetReader::ParseResult& parsed,
                           ast::Model& model,
                           ast::ParameterList& parameters) {
    const bool hasSpeciesInitConc = std::any_of(
        parsed.speciesInitialConcentrations.begin(),
        parsed.speciesInitialConcentrations.end(),
        [](bool value) { return value; });
    const bool hasSpeciesUnits = std::any_of(
        parsed.speciesUnits.begin(),
        parsed.speciesUnits.end(),
        [](const std::string& unit) { return !unit.empty(); });
    const bool hasNonDefaultSubstanceUnit = [&]() {
        for (const auto& [id, expression] : parsed.unitDefinitions) {
            if (id != "substance" || expression != "item") return true;
        }
        for (const auto& [role, unit] : parsed.unitDefaults) {
            if (role != "substanceUnits" ||
                (unit != "substance" && unit != "item")) {
                return true;
            }
        }
        return false;
    }();
    const bool hasSubstantiveUnitMetadata =
        !parsed.parameterUnits.empty() ||
        !parsed.compartmentUnits.empty() ||
        hasSpeciesInitConc ||
        hasSpeciesUnits ||
        hasNonDefaultSubstanceUnit;
    if (hasSubstantiveUnitMetadata) {
        for (const auto& [id, expression] : parsed.unitDefinitions) {
            if (model.getUnitSystem().find(id) == nullptr) {
                model.defineUnit(id, expression);
            } else {
                const auto existing = model.getUnitSystem().parse(id);
                const auto incoming = model.getUnitSystem().parse(expression);
                if (!existing || !incoming ||
                    existing.unit->dimension != incoming.unit->dimension ||
                    existing.unit->baseExponents != incoming.unit->baseExponents ||
                    std::abs(existing.unit->factor - incoming.unit->factor) > 1e-15) {
                    throw std::runtime_error(
                        "SBML unit definition conflicts with existing unit '" + id + "'");
                }
            }
        }
        for (const auto& [role, unit] : parsed.unitDefaults) {
            model.setUnitDefault(role, unit);
            if (role == "substanceUnits") model.setSubstanceUnits(unit);
        }
    }
    for (const auto& [name, unitName] : parsed.parameterUnits) {
        if (!parameters.contains(name)) continue;
        const auto parameterName = name;
        const auto parsedUnit = model.getUnitSystem().parse(unitName);
        if (!parsedUnit) {
            throw std::runtime_error(
                "SBML parameter '" + name + "' has invalid units: " + parsedUnit.error);
        }
        auto& parameter = *std::find_if(
            parameters.all().begin(), parameters.all().end(),
            [&](const auto& candidate) { return candidate.getName() == parameterName; });
        parameter.setUnit(*parsedUnit.unit, unitName);
    }
    for (const auto& name : parsed.compartments) {
        if (name.empty()) continue;
        auto existing = std::find_if(
            model.getCompartments().begin(), model.getCompartments().end(),
            [&](const auto& compartment) { return compartment.getName() == name; });
        if (existing == model.getCompartments().end()) {
            const auto size = parsed.compartmentSizes.find(name);
            const auto dimension = parsed.compartmentDimensions.find(name);
            model.addCompartment(ast::Compartment(
                name,
                size == parsed.compartmentSizes.end() ? 1.0 : size->second,
                dimension == parsed.compartmentDimensions.end() ? 3 : dimension->second));
            existing = std::prev(model.getCompartments().end());
        }
        const auto unit = parsed.compartmentUnits.find(name);
        if (unit != parsed.compartmentUnits.end()) {
            const auto parsedUnit = model.getUnitSystem().parse(unit->second);
            if (!parsedUnit) {
                throw std::runtime_error(
                    "SBML compartment '" + name + "' has invalid units: " + parsedUnit.error);
            }
            existing->setUnit(*parsedUnit.unit, unit->second);
        }
    }
}

units::Unit networkItemUnit() {
    units::Unit item;
    item.name = "item";
    item.dimension.substance = 1;
    item.baseExponents[units::BaseUnit::Item] = 1;
    return item;
}

std::optional<double> networkNumberPerQuantity(const ast::Model& model) {
    std::string error;
    const auto resolved = compile::resolveNumberPerQuantityUnit(model, &error);
    if (!error.empty()) {
        throw std::runtime_error(
            error + " (for SBML species conversion)");
    }
    return resolved;
}

struct ParsedSpeciesPrefix {
    std::string pattern;
    std::string compartment;
    bool constant = false;
};

ParsedSpeciesPrefix splitSpeciesPrefix(std::string pattern) {
    ParsedSpeciesPrefix result;
    if (!pattern.empty() && pattern.front() == '@') {
        const auto separator = pattern.find("::");
        if (separator != std::string::npos) {
            result.compartment = pattern.substr(1, separator - 1);
            pattern.erase(0, separator + 2);
        }
    }
    if (!pattern.empty() && pattern.front() == '$') {
        result.constant = true;
        pattern.erase(pattern.begin());
    }
    result.pattern = std::move(pattern);
    return result;
}

double normalizeSbmlSpeciesValue(const io::NetReader::ParseResult& parsed,
                                 std::size_t index,
                                 const ast::Model& model,
                                 const ParsedSpeciesPrefix& species,
                                 double value) {
    const bool initialConcentration = index < parsed.speciesInitialConcentrations.size() &&
        parsed.speciesInitialConcentrations[index];
    std::string resolvedUnit;
    if (index < parsed.speciesUnits.size()) resolvedUnit = parsed.speciesUnits[index];

    if (resolvedUnit.empty() && !model.getUnitDefaults().empty()) {
        const auto substance = model.getUnitDefaults().find("substanceUnits");
        const auto volume = model.getUnitDefaults().find("volumeUnits");
        if (initialConcentration && substance != model.getUnitDefaults().end()) {
            if (volume != model.getUnitDefaults().end()) {
                resolvedUnit = substance->second + "/" + volume->second;
            } else {
                // Compartment-local units will supply the volume denominator below.
                resolvedUnit = substance->second;
            }
        } else if (!initialConcentration && substance != model.getUnitDefaults().end()) {
            resolvedUnit = substance->second;
        }
    }
    if (resolvedUnit.empty()) return value;

    const auto parsedUnit = model.getUnitSystem().parse(resolvedUnit);
    if (!parsedUnit) {
        throw std::runtime_error("SBML species has invalid units '" + resolvedUnit + "': " +
                                 parsedUnit.error);
    }

    units::ConversionContext context;
    context.numberPerQuantityUnit = networkNumberPerQuantity(model);
    if (initialConcentration || parsedUnit.unit->dimension.length == -3) {
        const auto compartment = std::find_if(
            model.getCompartments().begin(), model.getCompartments().end(),
            [&](const auto& candidate) { return candidate.getName() == species.compartment; });
        if (compartment == model.getCompartments().end()) {
            throw std::runtime_error(
                "SBML concentration species requires a declared compartment");
        }
        std::optional<units::Unit> volumeUnit;
        if (compartment->hasUnit()) {
            volumeUnit = compartment->getUnit();
        } else {
            const auto defaultVolume = model.getUnitDefaults().find("volumeUnits");
            if (defaultVolume != model.getUnitDefaults().end()) {
                const auto parsedVolume = model.getUnitSystem().parse(defaultVolume->second);
                if (!parsedVolume) throw std::runtime_error(
                    "invalid SBML volumeUnits default: " + parsedVolume.error);
                volumeUnit = parsedVolume.unit;
            }
        }
        if (!volumeUnit.has_value()) {
            throw std::runtime_error(
                "SBML concentration species requires a volume unit");
        }
        context.compartmentVolume = compartment->getVolume();
        context.volumeUnit = *volumeUnit;
        units::Unit concentrationUnit = *parsedUnit.unit;
        if (initialConcentration &&
            concentrationUnit.dimension.substance == 1 &&
            concentrationUnit.dimension.length == 0) {
            concentrationUnit = units::divideUnits(concentrationUnit, *volumeUnit);
        }
        const auto converted = units::concentrationToItemAmount(
            value, concentrationUnit, *context.compartmentVolume,
            *context.volumeUnit, context);
        if (!converted) throw std::runtime_error(
            "SBML concentration species conversion failed: " + converted.error);
        return *converted.factor;
    }

    const auto converted = units::convertValue(
        value, *parsedUnit.unit, networkItemUnit(), context);
    if (!converted) throw std::runtime_error(
        "SBML amount species conversion failed: " + converted.error);
    return *converted.factor;
}

std::string readArgument(const ast::Action& action, const std::string& key, const std::string& fallback = {}) {
    const auto found = action.arguments.find(key);
    if (found == action.arguments.end()) {
        return fallback;
    }
    return found->second;
}

engine::GeneratedNetwork networkFromParsedData(
    const io::NetReader::ParseResult& parseResult, ast::Model& model,
    bool importStructuredObservables) {
    engine::GeneratedNetwork loadedNetwork;
    for (std::size_t index = 0; index < parseResult.species.size(); ++index) {
        const auto& [pattern, concStr] = parseResult.species[index];
        const auto speciesPrefix = splitSpeciesPrefix(pattern);
        BNGcore::PatternGraph pg;
        pg.set_raw_string(speciesPrefix.pattern);
        ast::SpeciesGraph sg(std::move(pg), speciesPrefix.compartment);
        double concentration = 0.0;
        try {
            concentration = std::stod(concStr);
        } catch (...) {
            try {
                concentration = model.getParameters().evaluate(concStr);
            } catch (...) {
                concentration = 0.0;
            }
        }
        concentration = normalizeSbmlSpeciesValue(
            parseResult, index, model, speciesPrefix, concentration);
        ast::Species sp(std::move(sg), concentration, speciesPrefix.constant,
                        speciesPrefix.compartment);
        loadedNetwork.species.add(std::move(sp));
        if (loadedNetwork.species.size() != index + 1) {
            throw std::runtime_error(
                "Species index map collapsed duplicate normalized species pattern '" +
                pattern + "' at index " + std::to_string(index + 1));
        }
    }

    for (const auto& rxnLine : parseResult.reactions) {
        std::istringstream iss(rxnLine);
        std::string idxStr, reactantsStr, productsStr, rateStr;
        if (!(iss >> idxStr >> reactantsStr >> productsStr)) {
            throw std::runtime_error("Malformed .net reaction line: " + rxnLine);
        }
        std::getline(iss, rateStr);
        auto rateStart = rateStr.find_first_not_of(" \t");
        if (rateStart != std::string::npos) {
            rateStr = rateStr.substr(rateStart);
        }
        const auto commentPos = rateStr.find('#');
        if (commentPos != std::string::npos) {
            rateStr = rateStr.substr(0, commentPos);
        }
        while (!rateStr.empty() && std::isspace(static_cast<unsigned char>(rateStr.back()))) {
            rateStr.pop_back();
        }

        const auto reactants = parseNetSpeciesIndices(
            reactantsStr, loadedNetwork.species.size(), "reactant", rxnLine);
        const auto products = parseNetSpeciesIndices(
            productsStr, loadedNetwork.species.size(), "product", rxnLine);
        const auto reactionIndex = parseNetReactionIndex(idxStr, rxnLine);
        const bool absoluteFlux =
            parseResult.absoluteFluxReactionIndices.count(reactionIndex) != 0;
        loadedNetwork.reactions.add(ast::Rxn(
            idxStr, reactants, products, rateStr, 1.0, {}, std::nullopt,
            std::nullopt, false, absoluteFlux));
    }
    // Import indexed groups from SBML reader parse result into model observables.
    if (importStructuredObservables || !parseResult.rawGroupLines.empty()) {
        addNetObservables(parseResult, model);
    }
    return loadedNetwork;
}

std::string resolveSimulationMethod(const ast::Action& action) {
    std::string name = lowercase(action.name);
    if (name == "simulate_ode") {
        return "cvode";
    }
    if (name == "simulate_ssa") {
        return "ssa";
    }
    if (name == "simulate_rm") {
        return "rm";
    }

    std::string method = lowercase(stripQuotes(readArgument(action, "method", "ode")));
    if (method == "ode") {
        return "cvode";
    }
    if (method == "pla") {
        return "pla";
    }
    if (method == "nf" || method == "nfnext" || method == "nfcore" ||
        method == "rm") {
        return method;
    }
    if (method == "rulemonkey") {
        return "rm";
    }
    if (method == "nfcore2") {
        throw std::runtime_error(
            "simulate: method='nfcore2' is an unpromoted prototype engine; "
            "use method='nfcore' for NFcore or method='nf'/'nfnext' for NFnext");
    }
    if (method == "cvode" || method == "ssa" || method == "euler" ||
        method == "rk4" || method == "psa") {
        return method;
    }
    throw std::runtime_error("simulate: unsupported simulation method: " + method);
}

bool isNetworkFreeMethod(const std::string& method) {
    return method == "nf" || method == "nfnext" || method == "nfcore" ||
           method == "rm";
}

std::optional<std::size_t> findSpeciesIndex(
    const engine::GeneratedNetwork& network,
    const std::string& target,
    ast::Model& model) {
    const std::string needle = stripQuotes(trim(target));
    // Pass 1: exact match on canonical string or full string (with compartment/constant prefix)
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& species = network.species.get(i);
        const auto canonical = species.getSpeciesGraph().toString();
        // Build two full-string variants:
        //   @comp::pattern  (internal .net format, double colon)
        //   @comp:pattern   (BNGL action format, single colon used by Perl)
        std::string fullDouble, fullSingle;
        if (!species.getCompartment().empty()) {
            fullDouble += "@" + species.getCompartment() + "::";
            fullSingle += "@" + species.getCompartment() + ":";
        }
        if (species.isConstant()) {
            fullDouble += "$";
            fullSingle += "$";
        }
        fullDouble += canonical;
        fullSingle += canonical;

        if (needle == canonical || needle == fullDouble || needle == fullSingle) {
            return i;
        }
    }
    // Pass 1b: the "$" marker is a property of the seed declaration, not of
    // the species' identity.  BNG2's setConcentration looks the species up by
    // its SpeciesGraph (legacy/perl/Perl2/BNGModel.pm), and the engine's own
    // observable matching already ignores the marker, so a target that names
    // the species without the marker resolves to the constant species.  An
    // explicit "$" target still wins, because pass 1 has already run.
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& species = network.species.get(i);
        if (!species.isConstant()) {
            continue;
        }
        const auto canonical = species.getSpeciesGraph().toString();
        std::string fullDouble, fullSingle;
        if (!species.getCompartment().empty()) {
            fullDouble += "@" + species.getCompartment() + "::";
            fullSingle += "@" + species.getCompartment() + ":";
        }
        fullDouble += canonical;
        fullSingle += canonical;

        if (needle == fullDouble || needle == fullSingle) {
            return i;
        }
    }
    // Pass 1c: canonical SpeciesGraph isomorphism / canonical-label match.
    // Handles non-alphabetical component ordering (e.g. X(b,a) vs X(a,b)),
    // reordered molecules in complexes, renumbered bonds, and compartment
    // suffix/prefix spelling differences (An_2009, Mitra2019/24-jnk).
    if (needle.find('(') != std::string::npos) {
        try {
            bool explicitConstant = false;
            std::string cleanPattern = needle;
            if (!cleanPattern.empty() && cleanPattern.front() == '@') {
                const auto doubleColon = cleanPattern.find("::");
                const auto singleColon = cleanPattern.find(':');
                const auto firstMolToken = cleanPattern.find_first_of(".(", 1);
                if (doubleColon != std::string::npos && doubleColon > 1 &&
                    (firstMolToken == std::string::npos || doubleColon < firstMolToken)) {
                    if (doubleColon + 2 < cleanPattern.size() && cleanPattern[doubleColon + 2] == '$') {
                        explicitConstant = true;
                        cleanPattern.erase(doubleColon + 2, 1);
                    }
                    cleanPattern.replace(doubleColon, 2, ":");
                } else if (singleColon != std::string::npos && singleColon > 1 &&
                           (firstMolToken == std::string::npos || singleColon < firstMolToken)) {
                    if (singleColon + 1 < cleanPattern.size() && cleanPattern[singleColon + 1] == '$') {
                        explicitConstant = true;
                        cleanPattern.erase(singleColon + 1, 1);
                    }
                }
            }
            if (!cleanPattern.empty() && cleanPattern.front() == '$') {
                explicitConstant = true;
                cleanPattern.erase(cleanPattern.begin());
            }

            const std::string normalizedPattern =
                bng::parser::normalizeSpeciesPatternForParser(cleanPattern);
            antlr4::ANTLRInputStream input(normalizedPattern);
            BNGLexer lexer(&input);
            lexer.removeErrorListeners();
            antlr4::CommonTokenStream tokens(&lexer);
            BNGParser parser(&tokens);
            parser.removeErrorListeners();
            auto* speciesCtx = parser.species_def();
            if (speciesCtx != nullptr && parser.getNumberOfSyntaxErrors() == 0 &&
                tokens.LA(1) == antlr4::Token::EOF) {
                auto parsedGraph = bng::parser::buildPatternGraph(speciesCtx, model, false);
                auto parsedComp = bng::parser::extractSpeciesCompartment(speciesCtx);
                ast::SpeciesGraph targetSg(std::move(parsedGraph), parsedComp);
                std::string targetComp = parsedComp;
                if (targetComp.empty() && !model.getCompartments().empty()) {
                    targetComp = targetSg.inferCompartment(model.getCompartments());
                }
                const auto targetCanonical = targetSg.toString();

                const auto matchLoop = [&](bool requireExactConst, bool allowUnscopedComp) -> std::optional<std::size_t> {
                    for (std::size_t i = 0; i < network.species.size(); ++i) {
                        const auto& sp = network.species.get(i);
                        if (requireExactConst && sp.isConstant() != explicitConstant) {
                            continue;
                        }
                        if (!targetComp.empty()) {
                            if (sp.getCompartment() != targetComp) continue;
                        } else if (!allowUnscopedComp && !sp.getCompartment().empty()) {
                            continue;
                        }
                        if (sp.getSpeciesGraph().toString() == targetCanonical ||
                            sp.getSpeciesGraph().graphIsomorphicTo(targetSg.getGraph())) {
                            return i;
                        }
                    }
                    return std::nullopt;
                };

                if (const auto idx = matchLoop(/*requireExactConst=*/explicitConstant, /*allowUnscopedComp=*/false);
                    idx.has_value()) {
                    return idx;
                }
                if (targetComp.empty()) {
                    if (const auto idx = matchLoop(/*requireExactConst=*/explicitConstant, /*allowUnscopedComp=*/true);
                        idx.has_value()) {
                        return idx;
                    }
                }
            }
        } catch (...) {
            // Fall through to Pass 2 bare-name fallback.
        }
    }
    // Pass 2: bare monomer name matching only for zero-component monomers
    // (e.g., "A" matches "A()"), never silently mutating an arbitrary first
    // complex or one state of a multi-state molecule.
    std::optional<std::size_t> exactZeroComponentMatch;
    std::size_t prefixMatchCount = 0;
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& species = network.species.get(i);
        const auto canonical = species.getSpeciesGraph().toString();
        if (canonical == needle || canonical == needle + "()") {
            if (exactZeroComponentMatch.has_value()) {
                throw std::runtime_error(
                    "Ambiguous species target '" + needle +
                    "': multiple species match; specify full compartment/state");
            }
            exactZeroComponentMatch = i;
        } else if (canonical.rfind(needle, 0) == 0 &&
                   canonical.size() > needle.size() &&
                   canonical[needle.size()] == '(' &&
                   canonical.find('.') == std::string::npos) {
            ++prefixMatchCount;
        }
    }
    if (exactZeroComponentMatch.has_value()) {
        return exactZeroComponentMatch;
    }
    if (prefixMatchCount > 0) {
        throw std::runtime_error(
            "Component(s) missing from species target '" + needle +
            "'; specify full molecule components and states");
    }
    return std::nullopt;
}

std::vector<double> snapshotConcentrations(const engine::GeneratedNetwork& network) {
    std::vector<double> values;
    values.reserve(network.species.size());
    for (const auto& species : network.species.all()) {
        values.push_back(species.getAmount());
    }
    return values;
}

void restoreConcentrations(engine::GeneratedNetwork& network, const std::vector<double>& values) {
    const auto count = std::min(network.species.size(), values.size());
    for (std::size_t i = 0; i < count; ++i) {
        network.species.get(i).setAmount(values[i]);
    }
}

using ConcentrationSnapshot = InMemoryConcentrationSnapshot;

std::optional<ast::Expression> tryParseParameterExpression(
    const std::string& text, const ast::Model& model) {
    const std::string raw = stripQuotes(trim(text));
    if (raw.empty()) {
        return std::nullopt;
    }
    try {
        auto expr = bng::parser::parseExpression(raw);
        const auto deps = expr.getDependencies();
        if (deps.empty()) {
            return std::nullopt;
        }
        for (const auto& dep : deps) {
            if (!model.getParameters().contains(dep)) {
                return std::nullopt;
            }
        }
        return expr;
    } catch (...) {
        return std::nullopt;
    }
}

double evaluateNetSpeciesAmount(const io::NetReader::ParseResult& netData,
                                std::size_t index,
                                const ast::Model& model,
                                bool fromSbml) {
    const auto& [pattern, amountText] = netData.species[index];
    double amount = 0.0;
    bool parsedNumericLiteral = false;
    try {
        std::size_t parsedCharacters = 0;
        const double numericValue = std::stod(amountText, &parsedCharacters);
        if (parsedCharacters == amountText.size()) {
            amount = numericValue;
            parsedNumericLiteral = true;
        }
    } catch (const std::exception&) {
        // Parse as an expression below.
    }
    if (!parsedNumericLiteral) {
        try {
            const auto amountExpression = bng::parser::parseExpression(amountText);
            amount = amountExpression.evaluate(
                [&model](const std::string& name) {
                    return model.getParameters().evaluate(name);
                });
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "Failed to evaluate .net initial amount '" + amountText +
                "' for species '" + pattern + "': " + error.what());
        }
    }
    if (!std::isfinite(amount)) {
        throw std::runtime_error(
            ".net initial amount for species '" + pattern +
            "' is not finite: " + amountText);
    }
    if (fromSbml) {
        const auto speciesPrefix = splitSpeciesPrefix(pattern);
        amount = normalizeSbmlSpeciesValue(
            netData, index, model, speciesPrefix, amount);
    }
    return amount;
}

struct NfSeedEntry {
    std::string pattern;
    std::string compartment;
    bool constant = false;
    double amount = 0.0;
    std::optional<ast::Expression> symbolicAmount;
    bool modifiedByConcAction = false;
};

struct ParsedTargetSpecies {
    ast::SpeciesGraph graph;
    std::string compartment;
    bool explicitConstant = false;
    std::string cleanPattern;
};

std::optional<ParsedTargetSpecies> tryParseTargetSpeciesGraph(
    const std::string& rawTarget, ast::Model& model) {
    const std::string needle = stripQuotes(trim(rawTarget));
    if (needle.empty() || needle.find('(') == std::string::npos) {
        return std::nullopt;
    }
    try {
        bool explicitConstant = false;
        std::string cleanPattern = needle;
        if (!cleanPattern.empty() && cleanPattern.front() == '@') {
            const auto doubleColon = cleanPattern.find("::");
            const auto singleColon = cleanPattern.find(':');
            const auto firstMolToken = cleanPattern.find_first_of(".(", 1);
            if (doubleColon != std::string::npos && doubleColon > 1 &&
                (firstMolToken == std::string::npos || doubleColon < firstMolToken)) {
                if (doubleColon + 2 < cleanPattern.size() &&
                    cleanPattern[doubleColon + 2] == '$') {
                    explicitConstant = true;
                    cleanPattern.erase(doubleColon + 2, 1);
                }
                cleanPattern.replace(doubleColon, 2, ":");
            } else if (singleColon != std::string::npos && singleColon > 1 &&
                       (firstMolToken == std::string::npos || singleColon < firstMolToken)) {
                if (singleColon + 1 < cleanPattern.size() &&
                    cleanPattern[singleColon + 1] == '$') {
                    explicitConstant = true;
                    cleanPattern.erase(singleColon + 1, 1);
                }
            }
        }
        if (!cleanPattern.empty() && cleanPattern.front() == '$') {
            explicitConstant = true;
            cleanPattern.erase(cleanPattern.begin());
        }

        const std::string normalizedPattern =
            bng::parser::normalizeSpeciesPatternForParser(cleanPattern);
        antlr4::ANTLRInputStream input(normalizedPattern);
        BNGLexer lexer(&input);
        lexer.removeErrorListeners();
        antlr4::CommonTokenStream tokens(&lexer);
        BNGParser parser(&tokens);
        parser.removeErrorListeners();
        auto* speciesCtx = parser.species_def();
        if (speciesCtx == nullptr || parser.getNumberOfSyntaxErrors() != 0 ||
            tokens.LA(1) != antlr4::Token::EOF) {
            return std::nullopt;
        }
        auto parsedGraph = bng::parser::buildPatternGraph(speciesCtx, model, false);
        auto parsedComp = bng::parser::extractSpeciesCompartment(speciesCtx);
        ast::SpeciesGraph targetSg(std::move(parsedGraph), parsedComp);
        std::string targetComp = parsedComp;
        if (targetComp.empty() && !model.getCompartments().empty()) {
            targetComp = targetSg.inferCompartment(model.getCompartments());
        }
        std::string strippedPattern = cleanPattern;
        if (!parsedComp.empty()) {
            const std::string prefix = "@" + parsedComp + ":";
            if (strippedPattern.rfind(prefix, 0) == 0) {
                strippedPattern.erase(0, prefix.size());
            }
        }
        return ParsedTargetSpecies{
            std::move(targetSg), std::move(targetComp), explicitConstant,
            std::move(strippedPattern)};
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<std::size_t> findNfSeedIndex(
    const std::vector<NfSeedEntry>& entries,
    const std::string& target,
    ast::Model& model) {
    const std::string needle = stripQuotes(trim(target));
    // Pass 1: exact string match with/without compartment and constant markers
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        std::string fullDouble, fullSingle, plainDouble, plainSingle;
        if (!e.compartment.empty()) {
            fullDouble += "@" + e.compartment + "::";
            fullSingle += "@" + e.compartment + ":";
            plainDouble += "@" + e.compartment + "::";
            plainSingle += "@" + e.compartment + ":";
        }
        if (e.constant) {
            fullDouble += "$";
            fullSingle += "$";
        }
        fullDouble += e.pattern;
        fullSingle += e.pattern;
        plainDouble += e.pattern;
        plainSingle += e.pattern;
        if (needle == e.pattern || needle == fullDouble || needle == fullSingle ||
            needle == plainDouble || needle == plainSingle) {
            return i;
        }
    }
    // Pass 1c: canonical SpeciesGraph isomorphism match
    if (const auto parsedTarget = tryParseTargetSpeciesGraph(needle, model);
        parsedTarget.has_value()) {
        const auto targetCanonical = parsedTarget->graph.toString();
        const auto matchLoop = [&](bool allowUnscopedComp) -> std::optional<std::size_t> {
            for (std::size_t i = 0; i < entries.size(); ++i) {
                const auto& e = entries[i];
                if (!parsedTarget->compartment.empty()) {
                    if (!e.compartment.empty() && e.compartment != parsedTarget->compartment) {
                        continue;
                    }
                } else if (!allowUnscopedComp && !e.compartment.empty()) {
                    continue;
                }
                const std::string entryStr = e.compartment.empty()
                    ? e.pattern
                    : ("@" + e.compartment + ":" + e.pattern);
                if (const auto parsedEntry = tryParseTargetSpeciesGraph(entryStr, model);
                    parsedEntry.has_value()) {
                    if (!parsedTarget->compartment.empty() &&
                        parsedEntry->compartment != parsedTarget->compartment) {
                        continue;
                    }
                    if (parsedEntry->graph.toString() == targetCanonical ||
                        parsedEntry->graph.graphIsomorphicTo(parsedTarget->graph.getGraph())) {
                        return i;
                    }
                }
            }
            return std::nullopt;
        };
        if (const auto idx = matchLoop(false); idx.has_value()) {
            return idx;
        }
        if (parsedTarget->compartment.empty()) {
            if (const auto idx = matchLoop(true); idx.has_value()) {
                return idx;
            }
        }
    }
    // Pass 2: bare monomer name matching only for zero-component monomers
    std::optional<std::size_t> exactZeroComponentMatch;
    std::size_t prefixMatchCount = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& p = entries[i].pattern;
        if (p == needle || p == needle + "()") {
            if (exactZeroComponentMatch.has_value()) {
                throw std::runtime_error(
                    "Ambiguous species target '" + needle +
                    "': multiple species match; specify full compartment/state");
            }
            exactZeroComponentMatch = i;
        } else if (p.rfind(needle, 0) == 0 &&
                   p.size() > needle.size() &&
                   p[needle.size()] == '(' &&
                   p.find('.') == std::string::npos) {
            ++prefixMatchCount;
        }
    }
    if (exactZeroComponentMatch.has_value()) {
        return exactZeroComponentMatch;
    }
    if (prefixMatchCount > 0) {
        throw std::runtime_error(
            "Component(s) missing from species target '" + needle +
            "'; specify full molecule components and states");
    }
    return std::nullopt;
}

std::vector<NfSeedEntry> parseSpeciesTextToNfEntries(
    const std::string& speciesText, ast::Model& model) {
    std::vector<NfSeedEntry> entries;
    std::istringstream input(speciesText);
    std::string line;
    while (std::getline(input, line)) {
        const auto hashPos = line.find('#');
        if (hashPos != std::string::npos) {
            line = line.substr(0, hashPos);
        }
        line = trim(line);
        if (line.empty()) continue;

        std::istringstream lss(line);
        std::string spToken, countToken;
        if (!(lss >> spToken >> countToken)) continue;
        double count = 0.0;
        try {
            std::size_t consumed = 0;
            count = std::stod(countToken, &consumed);
            if (consumed != countToken.size() || !std::isfinite(count)) continue;
        } catch (...) {
            continue;
        }

        std::string comp;
        bool isConst = false;
        std::string pat = spToken;
        if (!pat.empty() && pat.front() == '@') {
            const auto doubleColon = pat.find("::");
            const auto singleColon = pat.find(':');
            const auto firstMolToken = pat.find_first_of(".(", 1);
            if (doubleColon != std::string::npos && doubleColon > 1 &&
                (firstMolToken == std::string::npos || doubleColon < firstMolToken)) {
                comp = pat.substr(1, doubleColon - 1);
                pat.erase(0, doubleColon + 2);
            } else if (singleColon != std::string::npos && singleColon > 1 &&
                       (firstMolToken == std::string::npos || singleColon < firstMolToken)) {
                comp = pat.substr(1, singleColon - 1);
                pat.erase(0, singleColon + 1);
            }
        }
        if (!pat.empty() && pat.front() == '$') {
            isConst = true;
            pat.erase(pat.begin());
        }

        bool merged = false;
        for (auto& existing : entries) {
            if (existing.pattern == pat && existing.compartment == comp) {
                existing.amount += count;
                existing.constant = existing.constant || isConst;
                merged = true;
                break;
            }
        }
        if (!merged) {
            entries.push_back(NfSeedEntry{
                std::move(pat), std::move(comp), isConst, count, std::nullopt});
        }
    }

    // Reconcile with original seed species so constant flags are preserved and
    // depleted (0-copy) seed species remain addressable by setConcentration.
    for (const auto& seed : model.getSeedSpecies()) {
        std::string seedLookup = seed.getPattern();
        if (!seed.getCompartment().empty() &&
            seedLookup.find('@') == std::string::npos) {
            seedLookup = "@" + seed.getCompartment() + ":" + seedLookup;
        }
        if (const auto idx = findNfSeedIndex(entries, seedLookup, model);
            idx.has_value()) {
            if (seed.isConstant()) {
                entries[*idx].constant = true;
            }
        } else {
            entries.push_back(NfSeedEntry{
                seed.getPattern(),
                seed.getCompartment(),
                seed.isConstant(),
                0.0,
                std::nullopt});
        }
    }
    return entries;
}

std::unique_ptr<ast::Model> buildModelWithSeedSpecies(
    const ast::Model& baseModel,
    const std::vector<NfSeedEntry>& entries) {
    io::BnglWriter::Options opts;
    opts.includeComments = false;
    opts.includeActions = false;
    opts.evaluateExpressions = false;
    std::string bngl = io::BnglWriter::write(baseModel, nullptr, opts);

    std::ostringstream seedBlock;
    seedBlock << "begin seed species\n";
    for (const auto& entry : entries) {
        double amount = entry.amount;
        if (entry.symbolicAmount.has_value()) {
            amount = entry.symbolicAmount->evaluate(
                [&baseModel](const std::string& name) {
                    return baseModel.getParameters().evaluate(name);
                });
        }
        if (!std::isfinite(amount) || amount < 0.0) {
            throw std::runtime_error(
                "Invalid species count for '" + entry.pattern + "'");
        }
        seedBlock << "  ";
        if (!entry.compartment.empty() &&
            entry.pattern.find('@') == std::string::npos) {
            seedBlock << "@" << entry.compartment << ":";
        }
        if (entry.constant) {
            seedBlock << "$";
        }
        seedBlock << entry.pattern << " ";
        if (std::floor(amount) == amount &&
            amount <= 9007199254740992.0) {
            seedBlock << static_cast<long long>(amount);
        } else {
            seedBlock << std::setprecision(17) << amount;
        }
        seedBlock << "\n";
    }
    seedBlock << "end seed species\n";

    const std::string beginSeed = "begin seed species";
    const std::string endSeed = "end seed species";
    const auto beginPos = bngl.find(beginSeed);
    if (beginPos != std::string::npos) {
        const auto endPos = bngl.find(endSeed, beginPos);
        if (endPos != std::string::npos) {
            auto afterEnd = endPos + endSeed.size();
            if (afterEnd < bngl.size() && bngl[afterEnd] == '\n') {
                ++afterEnd;
            }
            bngl.replace(beginPos, afterEnd - beginPos, seedBlock.str());
        }
    } else {
        const std::string endModel = "end model";
        const auto endModelPos = bngl.rfind(endModel);
        if (endModelPos != std::string::npos) {
            bngl.insert(endModelPos, "\n" + seedBlock.str() + "\n");
        }
    }

    auto rebuilt = bng::parser::parseModel(bngl);
    rebuilt->updateParameters(baseModel.getParameters());
    return rebuilt;
}

std::string normalizeBlockName(const std::string& raw) {
    std::string collapsed;
    bool inSpace = false;
    for (const unsigned char ch : trim(raw)) {
        if (std::isspace(ch) != 0) {
            if (!inSpace) {
                collapsed.push_back(' ');
                inSpace = true;
            }
        } else {
            collapsed.push_back(static_cast<char>(std::tolower(ch)));
            inSpace = false;
        }
    }
    return collapsed;
}

std::unique_ptr<ast::Model> filterIncludedModelBlocks(
    ast::Model& included, const std::set<std::string>& requestedBlocks) {
    static const std::set<std::string> knownBlocks = {
        "parameters", "compartments", "molecule types", "species",
        "seed species", "observables", "functions", "energy patterns",
        "barrier patterns", "population types", "population maps",
        "reaction rules", "reactions", "groups", "actions", "protocol"};
    for (const auto& name : requestedBlocks) {
        if (knownBlocks.find(name) == knownBlocks.end()) {
            throw std::runtime_error("readFile: unknown block name '" + name + "'");
        }
    }

    auto filtered = std::make_unique<ast::Model>();
    const bool wantsGraphBlocks =
        requestedBlocks.count("seed species") > 0 ||
        requestedBlocks.count("species") > 0 ||
        requestedBlocks.count("reaction rules") > 0 ||
        requestedBlocks.count("energy patterns") > 0 ||
        requestedBlocks.count("barrier patterns") > 0;
    if (wantsGraphBlocks) {
        filtered->getGraphTypeRegistry().mergeFrom(included.getGraphTypeRegistry());
    }

    if (requestedBlocks.count("parameters") > 0) {
        for (const auto& def : included.getUnitSystem().definitions()) {
            if (!def.builtin && filtered->getUnitSystem().find(def.id) == nullptr) {
                filtered->defineUnit(def.id, def.expression);
            }
        }
        for (const auto& [role, unit] : included.getUnitDefaults()) {
            filtered->setUnitDefault(role, unit);
        }
        for (const auto& param : included.getParameters().all()) {
            filtered->addParameter(param);
            if (const auto* comment = included.findParameterComment(param.getName())) {
                filtered->setParameterComment(param.getName(), *comment);
            }
        }
    }
    if (requestedBlocks.count("compartments") > 0) {
        for (const auto& comp : included.getCompartments()) {
            filtered->addCompartment(comp);
        }
    }
    const bool wantsMolTypes = requestedBlocks.count("molecule types") > 0;
    const bool wantsPopTypes = requestedBlocks.count("population types") > 0;
    if (wantsMolTypes || wantsPopTypes) {
        for (const auto& mt : included.getMoleculeTypes()) {
            if ((mt.isPopulation() && wantsPopTypes) ||
                (!mt.isPopulation() && wantsMolTypes)) {
                filtered->addMoleculeType(mt);
            }
        }
    }
    if (requestedBlocks.count("seed species") > 0 ||
        requestedBlocks.count("species") > 0) {
        for (const auto& seed : included.getSeedSpecies()) {
            filtered->addSeedSpecies(seed);
        }
    }
    if (requestedBlocks.count("observables") > 0) {
        for (const auto& obs : included.getObservables()) {
            filtered->addObservable(obs);
        }
    }
    if (requestedBlocks.count("functions") > 0) {
        for (const auto& fn : included.getFunctions()) {
            filtered->addFunction(fn);
        }
    }
    if (requestedBlocks.count("energy patterns") > 0) {
        for (const auto& ep : included.getEnergyPatterns()) {
            filtered->addEnergyPattern(ep);
        }
    }
    if (requestedBlocks.count("barrier patterns") > 0) {
        for (auto& bp : included.getBarrierPatterns()) {
            filtered->addBarrierPattern(std::move(bp));
        }
    }
    if (requestedBlocks.count("reaction rules") > 0) {
        for (auto& rule : included.getReactionRules()) {
            filtered->addReactionRule(std::move(rule));
        }
    }
    if (requestedBlocks.count("population maps") > 0) {
        for (const auto& pm : included.getPopulationMaps()) {
            filtered->addPopulationMap(pm);
        }
    }
    if (requestedBlocks.count("protocol") > 0) {
        for (const auto& act : included.getSimulationProtocol()) {
            filtered->addProtocolAction(act);
        }
    }
    return filtered;
}

using SpeciesAmountBucketKey =
    std::tuple<std::string, std::string, std::string, bool>;

struct SpeciesAmountSnapshot {
    ast::SpeciesGraph graph;
    double amount = 0.0;
    bool restored = false;
};

struct SpeciesAmountBuckets {
    // SpeciesGraph copies retain BNGcore type pointers owned by the generated
    // network's lowering context. Keep that context alive until restoration
    // has compared every copied graph against the regenerated network.
    std::shared_ptr<compile::BNGcoreLoweringContext> loweringContext;
    std::map<SpeciesAmountBucketKey, std::vector<SpeciesAmountSnapshot>> byKey;

    bool empty() const noexcept { return byKey.empty(); }
};

SpeciesAmountBucketKey speciesAmountBucketKey(const ast::Species& species) {
    const auto& graph = species.getSpeciesGraph();
    // The fingerprint includes node compartments and structural labels. Keep
    // the outer graph/species compartments and constant flag in the bucket as
    // well; graph isomorphism below remains the final identity check.
    return {graph.fingerprint(), graph.getCompartment(),
            species.getCompartment(), species.isConstant()};
}

SpeciesAmountBuckets snapshotAmountsBySpecies(
    const engine::GeneratedNetwork& network) {
    SpeciesAmountBuckets result;
    result.loweringContext = network.loweringContext;
    for (const auto& species : network.species.all()) {
        const auto& graph = species.getSpeciesGraph();
        // PatternGraph's copy constructor deep-copies molecule nodes, states,
        // bonds, and per-molecule compartments for identity matching later.
        result.byKey[speciesAmountBucketKey(species)].push_back(
            {graph, species.getAmount(), false});
    }
    return result;
}

void restoreAmountsBySpecies(engine::GeneratedNetwork& network,
                             SpeciesAmountBuckets& saved) {
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        auto& species = network.species.get(i);
        const auto& graph = species.getSpeciesGraph();
        const auto bucket = saved.byKey.find(speciesAmountBucketKey(species));
        if (bucket == saved.byKey.end()) continue;
        for (auto& candidate : bucket->second) {
            if (!candidate.restored &&
                graph.graphIsomorphicTo(candidate.graph.getGraph())) {
                species.setAmount(candidate.amount);
                candidate.restored = true;
                break;
            }
        }
    }
}

struct TfunFileReference {
    std::string key;
    std::string path;
    std::string method;
};

void collectTfunFiles(const ast::Expression& expr,
                      std::vector<TfunFileReference>& references) {
    if (expr.kind() == ast::ExpressionKind::TableFunction &&
        !expr.tableFilePath().empty()) {
        references.push_back({expr.tableFileKey(), expr.tableFilePath(), expr.tableMethod()});
    } else if (expr.kind() == ast::ExpressionKind::Function &&
               lowercase(expr.name()) == "tfun") {
        // Preserve support for hand-built legacy AST nodes while parsed BNGL
        // now uses the explicit TableFunction node.
        std::string name;
        if (expr.args().size() == 1 &&
            expr.args()[0].kind() == ast::ExpressionKind::Identifier) {
            name = expr.args()[0].name();
        } else if (expr.args().size() >= 2 &&
                   expr.args()[1].kind() == ast::ExpressionKind::Identifier) {
            name = expr.args()[1].name();
        }
        if (!name.empty()) references.push_back({name, name + ".tfun", "linear"});
    }
    for (const auto& child : expr.args()) {
        collectTfunFiles(child, references);
    }
}

std::vector<TfunFileReference> findTfunReferences(const ast::Model& model) {
    std::vector<TfunFileReference> references;
    for (const auto& fn : model.getFunctions()) {
        collectTfunFiles(fn.getExpression(), references);
    }
    for (const auto& param : model.getParameters().all()) {
        collectTfunFiles(param.getExpression(), references);
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& rate : rule.getRates()) {
            collectTfunFiles(rate, references);
        }
        if (rule.getDelayExpression().has_value()) {
            collectTfunFiles(*rule.getDelayExpression(), references);
        }
    }
    for (const auto& ep : model.getEnergyPatterns()) {
        collectTfunFiles(ep.getExpression(), references);
    }
    for (const auto& ev : model.getEvents()) {
        collectTfunFiles(ev.trigger, references);
        if (ev.delay.has_value()) {
            collectTfunFiles(*ev.delay, references);
        }
        if (ev.priority.has_value()) {
            collectTfunFiles(*ev.priority, references);
        }
        for (const auto& assign : ev.assignments) {
            collectTfunFiles(assign.value, references);
        }
    }
    return references;
}

void validateTfunInputPaths(
    const ast::Model& model,
    const std::filesystem::path& inputRootDir,
    const std::filesystem::path& inputSourcePath,
    const InputReadPolicy& policy,
    bool requireResolvedExists = false) {
    for (const auto& reference : findTfunReferences(model)) {
        const auto resolved = resolveConfinedInputPath(
            inputRootDir, inputSourcePath, reference.path, "tfun", policy);
        if (!policy.allowExternalReads) {
            std::error_code ec;
            const bool resolvedExists = std::filesystem::exists(resolved, ec) && !ec;
            if (!resolvedExists) {
                std::error_code cwdEc;
                const bool cwdExists = std::filesystem::exists(reference.path, cwdEc) && !cwdEc;
                if (requireResolvedExists || cwdExists) {
                    throw std::runtime_error(
                        "tfun: input file '" + reference.path +
                        "' not found at confined path '" + resolved.string() + "'");
                }
            }
        }
    }
}

void loadTfunFiles(
    engine::OdeIntegrator& integrator,
    const ast::Model& model,
    const std::filesystem::path& inputRootDir,
    const std::filesystem::path& inputSourcePath,
    const InputReadPolicy& policy) {
    const auto references = findTfunReferences(model);
    std::set<std::string> loaded;
    for (const auto& reference : references) {
        const auto tfunPath = resolveConfinedInputPath(
            inputRootDir, inputSourcePath, reference.path, "tfun", policy);
        if (!loaded.insert(reference.key).second) continue;
        if (std::filesystem::exists(tfunPath)) {
            integrator.loadTfun(reference.key, tfunPath.string(), reference.method);
        }
    }
}

std::string defaultModelPrefix(const ast::Model& model, const std::filesystem::path& sourcePath) {
    if (!model.getModelName().empty()) {
        return model.getModelName();
    }
    return sourcePath.stem().string();
}

std::string simulationPrefix(
    const ast::Action& action,
    const std::filesystem::path& sourcePath,
    std::optional<std::size_t> scanIndex = std::nullopt,
    const ast::Model* model = nullptr) {
    const std::string fallback = model != nullptr
        ? defaultModelPrefix(*model, sourcePath)
        : sourcePath.stem().string();
    std::string prefix = stripQuotes(readArgument(action, "prefix", fallback));
    if (prefix.empty()) {
        prefix = fallback;
    }
    const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
    if (!suffix.empty()) {
        prefix += "_" + suffix;
    }
    if (scanIndex.has_value()) {
        prefix += "_scan" + std::to_string(*scanIndex + 1);
    }
    return prefix;
}

bool runSimulation(
    ast::Model& model,
    const ast::Action& actionOrig,
    const std::filesystem::path& sourcePath,
    const std::filesystem::path& inputSourcePath,
    const std::filesystem::path& inputRootDir,
    const InputReadPolicy& inputReadPolicy,
    InMemoryExecutionState& memState,
    bool verbose,
    const compile::ProtocolAction::SimulationOptions* compiledOptions = nullptr) {

    InMemoryActionExecutor executor(model, memState);
    InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = false;
    execOpts.yieldOnNetworkFree = false;
    execOpts.yieldOnInterchange = false;

    execOpts.onPrepareSimulateAction = [&](const ast::Action& orig, ast::Action& outAction) {
        const auto argfileText = stripQuotes(readArgument(orig, "argfile", ""));
        if (!argfileText.empty()) {
            const auto argfilePath = resolveConfinedInputPath(
                inputRootDir, inputSourcePath, argfileText, "simulate argfile",
                inputReadPolicy);
            std::ifstream argfile(argfilePath);
            if (!argfile) {
                throw std::runtime_error("Could not open argfile: " + argfilePath.string());
            }
            std::string line;
            while (std::getline(argfile, line)) {
                line = trim(line);
                if (line.empty() || line[0] == '#') continue;
                std::string key, value;
                auto eqPos = line.find('=');
                if (eqPos != std::string::npos) {
                    key = trim(line.substr(0, eqPos));
                    value = trim(line.substr(eqPos + 1));
                } else {
                    std::istringstream iss(line);
                    iss >> key;
                    std::getline(iss, value);
                    value = trim(value);
                }
                if (!key.empty() && outAction.arguments.find(key) == outAction.arguments.end()) {
                    outAction.arguments[key] = value;
                }
            }
            if (verbose) {
                std::cerr << "[bng_cpp] Loaded arguments from argfile: " << argfilePath.string() << "\n";
            }
        }
    };

    execOpts.onWarning = [&](const std::string& warning) {
        std::cerr << warning << "\n";
    };

    execOpts.onValidateTfun = [&](const ast::Model& targetModel) {
        validateTfunInputPaths(targetModel, inputRootDir, inputSourcePath, inputReadPolicy);
    };

    execOpts.onPrepareIntegrator = [&](const ast::Model& targetModel, engine::OdeIntegrator& integrator) {
        loadTfunFiles(integrator, targetModel, inputRootDir, inputSourcePath, inputReadPolicy);
    };

    execOpts.onSimulateBackend = [&](const ast::Action& /*action*/,
                                     const engine::OdeOptions& opts,
                                     const std::string& backendArgRaw,
                                     engine::OdeResult& outResult,
                                     double poplevel,
                                     bool pScaleChecker) -> bool {
        std::string backendArg = backendArgRaw;
        if (backendArg.empty()) {
            if (const char* envBackend = std::getenv("BIONETGEN_FINITE_BACKEND")) {
                backendArg = envBackend;
            }
        }
        const engine::FiniteBackend requestedBackend =
            engine::finiteBackendFromString(backendArg);
        if (requestedBackend != engine::FiniteBackend::Bngsim) {
            return false;
        }
        if (opts.method == "pla" || opts.method == "euler" || opts.method == "rk4") {
            throw std::runtime_error(
                "BNGsim backend does not support method='" + opts.method +
                "'; use backend='native' or 'auto'");
        }
        if (opts.continueSimulation) {
            throw std::runtime_error(
                "BNGsim backend does not support continue=>1; use backend='native' or 'auto'");
        }
        if ((opts.method == "ssa" || opts.method == "psa") && opts.batchSize > 0) {
            throw std::runtime_error(
                "BNGsim backend does not support batch_size; use backend='native' or 'auto'");
        }
        if (!engine::isBngsimAvailable()) {
            throw std::runtime_error(
                "BNGsim backend unavailable: build without BUILD_BNGSIM_ADAPTER");
        }
        auto& network = *memState.network;
        if (opts.method == "ssa") {
            outResult = engine::simulateFiniteSsa(
                model, network, opts, engine::FiniteBackend::Bngsim);
        } else if (opts.method == "psa") {
            outResult = engine::simulateFinitePsa(
                model, network, opts, poplevel, engine::FiniteBackend::Bngsim, pScaleChecker);
        } else {
            outResult = engine::simulateFiniteOde(
                model, network, opts, engine::FiniteBackend::Bngsim);
        }
        return true;
    };

    execOpts.onSimulatePlaPsa = [&](const std::string& method,
                                    const engine::OdeOptions& opts,
                                    const std::string& plaConfigStr,
                                    double poplevel,
                                    bool pScaleChecker) -> engine::OdeResult {
        auto& network = *memState.network;
        if (method == "pla") {
            auto plaConfig = engine::PlaConfig::parse(plaConfigStr);
            engine::PlaSimulator simulator(model, network, inputSourcePath.parent_path());
            return simulator.simulate(opts, plaConfig);
        }
        engine::PsaSimulator simulator(model, network, inputSourcePath.parent_path());
        return simulator.simulate(opts, poplevel, pScaleChecker);
    };

    execOpts.onSimulationOutput = [&](const ast::Action& action,
                                      const engine::OdeOptions& opts,
                                      const engine::OdeResult& result,
                                      bool continueSimulation,
                                      bool printActiveSpecies) {
        auto& network = *memState.network;
        if (verbose) {
            std::cerr << "[bng_cpp] Simulating with method=" << opts.method
                      << " t_end=" << opts.tEnd
                      << " n_steps=" << opts.nSteps
                      << " atol=" << opts.atol
                      << " rtol=" << opts.rtol;
            if (opts.steadyState) std::cerr << " steady_state=1";
            if (!opts.stopIf.empty()) std::cerr << " stop_if=\"" << opts.stopIf << "\"";
            if (continueSimulation) std::cerr << " continue=1";
            if (opts.saveProgress) std::cerr << " save_progress=1";
            if (opts.printNet) std::cerr << " print_net=1";
            if (opts.outputStepInterval > 0) {
                std::cerr << " output_step_interval=" << opts.outputStepInterval;
            }
            std::cerr << "\n";
        }

        const auto prefix = simulationPrefix(action, sourcePath, std::nullopt, &model);
        const auto outputPrefix = resolveConfinedOutputPath(sourcePath, prefix, "simulate");
        if (opts.printCDAT) {
            (void)resolveConfinedOutputPath(sourcePath, prefix + ".cdat", "simulate");
        }
        (void)resolveConfinedOutputPath(sourcePath, prefix + ".gdat", "simulate");
        if (printActiveSpecies) {
            (void)resolveConfinedOutputPath(sourcePath, prefix + ".jdat", "simulate");
        }
        if (result.batchSize > 0 && !opts.binaryOutput) {
            (void)resolveConfinedOutputPath(sourcePath, prefix + ".bdat", "simulate");
        }

        validateTfunInputPaths(model, inputRootDir, inputSourcePath, inputReadPolicy);
        engine::OdeIntegrator integrator(model, network);
        loadTfunFiles(integrator, model, inputRootDir, inputSourcePath, inputReadPolicy);
        if (opts.binaryOutput) {
            integrator.writeBinaryOutputFiles(
                outputPrefix.string(), result, opts.printCDAT, continueSimulation);
        } else {
            integrator.writeOutputFiles(
                outputPrefix.string(), result, opts.printCDAT, opts.printFunctions, continueSimulation);
        }
        if (printActiveSpecies) {
            integrator.writeSpeciesStatsFile(
                outputPrefix.string(), result, continueSimulation);
        }
        if (result.batchSize > 0 && !opts.binaryOutput) {
            integrator.writeBatchStdDevsFile(outputPrefix.string(), result);
        }

        if (verbose) {
            if (result.batchSize > 0) {
                std::cerr << "[bng_cpp] Batch SSA (" << result.batchSize << " trajectories"
                          << ", " << result.eventCount << " total events): wrote "
                          << outputPrefix.string() << ".gdat (mean) and "
                          << outputPrefix.string() << ".bdat (std dev)\n";
            } else if (opts.printCDAT) {
                std::cerr << "[bng_cpp] Wrote " << outputPrefix.string() << ".cdat and "
                          << outputPrefix.string() << ".gdat\n";
            } else {
                std::cerr << "[bng_cpp] Wrote " << outputPrefix.string() << ".gdat (print_CDAT=0)\n";
            }
        }

        if (opts.saveProgress && !result.concentrations.empty()) {
            for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
                for (std::size_t i = 0; i < network.species.size() && i < result.concentrations[step].size(); ++i) {
                    network.species.get(i).setAmount(result.concentrations[step][i]);
                }
                std::ostringstream timeTag;
                timeTag << std::setprecision(15) << result.timePoints[step];
                const auto checkpointPath = resolveConfinedOutputPath(
                    sourcePath, prefix + "_t" + timeTag.str() + ".net", "simulate");
                io::NetWriter::write(checkpointPath, model, network);
                if (verbose) {
                    std::cerr << "[bng_cpp] save_progress: wrote " << checkpointPath.string() << "\n";
                }
            }
            for (std::size_t i = 0; i < network.species.size() && i < result.concentrations.back().size(); ++i) {
                network.species.get(i).setAmount(result.concentrations.back()[i]);
            }
        }

        if (opts.printNet && !result.concentrations.empty()) {
            for (std::size_t i = 0; i < network.species.size() && i < result.concentrations.back().size(); ++i) {
                network.species.get(i).setAmount(result.concentrations.back()[i]);
            }
            const auto netPath = resolveConfinedOutputPath(
                sourcePath, prefix + "_save.net", "simulate");
            io::NetWriter::write(netPath, model, network);
            if (verbose) {
                std::cerr << "[bng_cpp] print_net: wrote " << netPath.string() << "\n";
            }
        }

        if (opts.printEnd && !result.concentrations.empty()) {
            for (std::size_t i = 0;
                 i < network.species.size() &&
                 i < result.concentrations.back().size();
                 ++i) {
                network.species.get(i).setAmount(result.concentrations.back()[i]);
            }
            const auto endNetPath = resolveConfinedOutputPath(
                sourcePath, prefix + "_end.net", "simulate");
            io::NetWriter::write(endNetPath, model, network);
            if (verbose) {
                std::cerr << "[bng_cpp] print_end: wrote " << endNetPath.string()
                          << "\n";
            }
        }
    };

    const auto phase = executor.runFiniteSimulationAction(
        actionOrig, 0, 0, compiledOptions, execOpts);
    return phase.odeResult.truncated && phase.odeResult.batchSize == 0;
}


struct SavedNfSnapshot {
    std::shared_ptr<const nfnext::BngExecutionState> nfnextStage;
    std::optional<std::vector<NfSeedEntry>> nfSpeciesState;
    bool nfStateModifiedByConcAction = false;
    double nfnextTimeOffset = 0.0;
    std::optional<double> lastSimulationEndTime;
};

struct NfCoreSystemDeleter {
    void operator()(NFcore::System* ptr) const noexcept {
        if (ptr != nullptr) {
            std::lock_guard<std::recursive_mutex> lock(bng::actions::nfsimGlobalMutex());
            delete ptr;
        }
    }
};
using NfCoreSystemPtr = std::unique_ptr<NFcore::System, NfCoreSystemDeleter>;

struct ActionExecutionState {
    InMemoryExecutionState mem;
    std::unordered_map<std::string, SavedNfSnapshot> savedNfConcentrations;
    std::optional<io::NetReader::ParseResult> loadedNetData;
    bool loadedNetFromSbml = false;
    std::unordered_map<std::string, double> loadedNetCompartmentVolumes;
    NfCoreSystemPtr hybridStage;
    std::shared_ptr<const nfnext::BngExecutionState> nfnextStage;
    std::optional<std::vector<NfSeedEntry>> nfSpeciesState;
    bool nfStateModifiedByConcAction = false;
    bool pendingPreNetworkConcOverrides = false;
    double nfnextTimeOffset = 0.0;
    std::filesystem::path outputBaseSourcePath;
    std::filesystem::path inputRootBaseDir;
    InputReadPolicy inputReadPolicy;
};

void executeActionsWithState(ast::Model& model,
                             const std::filesystem::path& inputSourcePath,
                             bool verbose,
                             ActionExecutionState& state) {
    const std::filesystem::path& sourcePath = state.outputBaseSourcePath;
    engine::NetworkGenerator generator(model);
    InMemoryActionExecutor memExecutor(model, state.mem);
    auto& network = state.mem.network;
    auto& savedConcentrations = state.mem.savedConcentrations;
    auto& savedNfConcentrations = state.savedNfConcentrations;
    auto& savedParameters = state.mem.savedParameters;
    auto& activeConcExpressions = state.mem.activeConcExpressions;
    auto& activeNumericOverrides = state.mem.activeNumericOverrides;

    // For continue simulation: track last simulation state
    auto& lastSimulationState = state.mem.lastSimulationState;
    auto& lastSimulationEndTime = state.mem.lastSimulationEndTime;

    // Store loaded .net / flat-SBML data for passthrough writing & in-place refresh
    auto& loadedNetData = state.loadedNetData;
    auto& loadedNetFromSbml = state.loadedNetFromSbml;
    auto& retainedSetParameterTargets = state.mem.retainedSetParameterTargets;
    auto& stagedParameters = state.mem.stagedParameters;

    const auto resetActiveConcentrationTracking = [&](std::size_t speciesCount) {
        activeConcExpressions.clear();
        activeNumericOverrides.assign(speciesCount, false);
    };

    const auto markPostSimulationConcentrations = [&]() {
        if (!network.has_value()) {
            return;
        }
        activeConcExpressions.clear();
        activeNumericOverrides.assign(network->species.size(), true);
    };

    const ast::ParameterList preActionParameters = model.getParameters();
    struct PreFirstSimulateSnapshot {
        ast::ParameterList parameters;
        std::vector<ast::Compartment> compartments;
        std::vector<double> speciesAmounts;
    };
    std::optional<PreFirstSimulateSnapshot> preFirstSimSnapshot;
    const auto capturePreFirstSimSnapshot = [&]() {
        if (preFirstSimSnapshot.has_value()) {
            return;
        }
        PreFirstSimulateSnapshot snap;
        snap.parameters = stagedParameters.has_value()
            ? *stagedParameters
            : model.getParameters();
        snap.compartments = model.getCompartments();
        if (network.has_value()) {
            snap.speciesAmounts.reserve(network->species.size());
            for (std::size_t i = 0; i < network->species.size(); ++i) {
                snap.speciesAmounts.push_back(network->species.get(i).getAmount());
            }
        }
        preFirstSimSnapshot = std::move(snap);
    };

    const auto captureConcentrationSnapshot = [&]() -> ConcentrationSnapshot {
        ConcentrationSnapshot snap;
        if (network.has_value()) {
            snap.numeric = snapshotConcentrations(*network);
            snap.symbolic = activeConcExpressions;
            snap.hasNumericOverride = activeNumericOverrides;
            if (snap.hasNumericOverride.size() < snap.numeric.size()) {
                snap.hasNumericOverride.resize(snap.numeric.size(), false);
            }
            const auto session = network->snapshotSimulationSession();
            if (session.initialized) {
                snap.simulationSession = session;
            }
            snap.lastSimulationEndTime = lastSimulationEndTime;
            snap.lastSimulationState = lastSimulationState;
        }
        return snap;
    };

    const auto normalizedSeedAmount = [](const compile::CompiledModel& compiled,
                                         std::size_t index) {
        if (index >= compiled.seeds().size()) return 0.0;
        return engine::NetworkGenerator::normalizeSeedAmount(
            compiled, compiled.seeds()[index]);
    };

    const auto refreshLoadedNetSeedAmounts = [&](engine::GeneratedNetwork& net) {
        if (!loadedNetData.has_value()) {
            return;
        }
        const auto count = std::min(net.species.size(), loadedNetData->species.size());
        for (std::size_t i = 0; i < count; ++i) {
            net.species.get(i).setAmount(
                evaluateNetSpeciesAmount(*loadedNetData, i, model, loadedNetFromSbml));
        }
    };

    const auto applyConcentrationSnapshot = [&](engine::GeneratedNetwork& net,
                                                const ConcentrationSnapshot& snap,
                                                bool reevaluateSeedsIfNotRegenerated) {
        activeConcExpressions = snap.symbolic;
        activeNumericOverrides = snap.hasNumericOverride;
        if (activeNumericOverrides.size() < net.species.size()) {
            activeNumericOverrides.resize(net.species.size(), false);
        }
        if (reevaluateSeedsIfNotRegenerated) {
            if (loadedNetData.has_value()) {
                refreshLoadedNetSeedAmounts(net);
            } else {
                const auto& currentModel = generator.document().model();
                for (std::size_t i = 0; i < net.species.size(); ++i) {
                    if (i < currentModel.seeds().size()) {
                        try {
                            net.species.get(i).setAmount(
                                normalizedSeedAmount(currentModel, i));
                        } catch (const std::exception&) {
                            net.species.get(i).setAmount(0.0);
                        }
                    } else {
                        net.species.get(i).setAmount(0.0);
                    }
                }
            }
        }
        for (std::size_t i = 0; i < net.species.size(); ++i) {
            if (const auto sym = snap.symbolic.find(i); sym != snap.symbolic.end()) {
                const double val = sym->second.evaluate(
                    [&](const std::string& name) {
                        return model.getParameters().evaluate(name);
                    });
                net.species.get(i).setAmount(val);
            } else if (i < snap.hasNumericOverride.size() &&
                       snap.hasNumericOverride[i] &&
                       i < snap.numeric.size()) {
                net.species.get(i).setAmount(snap.numeric[i]);
            }
        }
    };

    const auto networkPrunesEmptyRates = [&]() -> bool {
        for (const auto& act : model.getActions()) {
            if (lowercase(act.name) != "generate_network") {
                continue;
            }
            const auto found = act.arguments.find("prune_zero_rates");
            if (found != act.arguments.end()) {
                return parseBoolean(found->second);
            }
        }
        return false;
    };

    const auto refreshModelSeedAmounts = [&](engine::GeneratedNetwork& net) {
        const auto& currentModel = generator.document().model();
        const auto& seeds = currentModel.seeds();
        for (std::size_t i = 0; i < net.species.size(); ++i) {
            if (i < seeds.size()) {
                try {
                    net.species.get(i).setAmount(
                        normalizedSeedAmount(currentModel, i));
                } catch (const std::exception&) {
                    net.species.get(i).setAmount(0.0);
                }
            } else {
                net.species.get(i).setAmount(0.0);
            }
        }
    };

    const auto writeSbmlWithPreSimSnapshot = [&](const io::SbmlWriter::Options& sbmlOpts) -> std::string {
        io::SbmlWriter::Options effectiveOpts = sbmlOpts;
        if (effectiveOpts.initialParameters == nullptr) {
            effectiveOpts.initialParameters = &preActionParameters;
        }
        if (!preFirstSimSnapshot.has_value() ||
            !io::SbmlWriter::hasActionPhaseEvents(model, effectiveOpts)) {
            return io::SbmlWriter::write(model, &(*network), effectiveOpts);
        }
        const auto liveParams = model.getParameters();
        const auto liveComps = model.getCompartments();
        std::vector<double> liveAmounts;
        liveAmounts.reserve(network->species.size());
        for (std::size_t i = 0; i < network->species.size(); ++i) {
            liveAmounts.push_back(network->species.get(i).getAmount());
        }
        struct RestoreGuard {
            ast::Model& m;
            engine::GeneratedNetwork& n;
            const ast::ParameterList& p;
            const std::vector<ast::Compartment>& c;
            const std::vector<double>& a;
            ~RestoreGuard() {
                m.updateParameters(p);
                m.getCompartments() = c;
                for (std::size_t i = 0; i < a.size() && i < n.species.size(); ++i) {
                    n.species.get(i).setAmount(a[i]);
                }
            }
        } guard{model, *network, liveParams, liveComps, liveAmounts};
        model.updateParameters(preFirstSimSnapshot->parameters);
        model.getCompartments() = preFirstSimSnapshot->compartments;
        if (preFirstSimSnapshot->speciesAmounts.size() == network->species.size()) {
            for (std::size_t i = 0; i < network->species.size(); ++i) {
                network->species.get(i).setAmount(preFirstSimSnapshot->speciesAmounts[i]);
            }
        } else if (preFirstSimSnapshot->speciesAmounts.empty()) {
            const compile::CompiledModel currentModel(model);
            for (std::size_t i = 0; i < network->species.size(); ++i) {
                if (i < currentModel.seeds().size()) {
                    try {
                        network->species.get(i).setAmount(
                            normalizedSeedAmount(currentModel, i));
                    } catch (const std::exception&) {
                        network->species.get(i).setAmount(0.0);
                    }
                } else {
                    network->species.get(i).setAmount(0.0);
                }
            }
        }
        return io::SbmlWriter::write(model, &(*network), effectiveOpts);
    };

    const auto captureLoadedNetCompartmentVolumes = [&]() {
        state.loadedNetCompartmentVolumes.clear();
        for (const auto& comp : model.getCompartments()) {
            state.loadedNetCompartmentVolumes[comp.getName()] = comp.getVolume();
        }
    };

    const auto rescaleLoadedNetForVolumeChanges = [&]() {
        if (!loadedNetData.has_value() || !network.has_value() ||
            !network->ratesIncludeUnitConversion ||
            state.loadedNetCompartmentVolumes.empty()) {
            return;
        }
        std::unordered_map<std::string, std::pair<double, double>> changedVolumes;
        std::unordered_map<std::string, int> compartmentDimensions;
        for (const auto& comp : model.getCompartments()) {
            compartmentDimensions[comp.getName()] = comp.getDimension();
            const auto it = state.loadedNetCompartmentVolumes.find(comp.getName());
            if (it != state.loadedNetCompartmentVolumes.end() &&
                std::abs(comp.getVolume() - it->second) > 0.0) {
                changedVolumes[comp.getName()] = {it->second, comp.getVolume()};
            }
        }
        if (changedVolumes.empty()) {
            return;
        }

        ast::RxnList rescaledReactions;
        for (const auto& rxn : network->reactions.all()) {
            const auto& reactants = rxn.getReactants();
            double volumeScale = 1.0;
            if (reactants.size() >= 2) {
                std::set<std::string> reactantComps;
                bool touchesChangedComp = false;
                for (const std::size_t idx : reactants) {
                    if (idx < network->species.size()) {
                        const auto& c = network->species.get(idx).getCompartment();
                        if (!c.empty()) {
                            reactantComps.insert(c);
                            if (changedVolumes.count(c) > 0) {
                                touchesChangedComp = true;
                            }
                        }
                    }
                }
                if (touchesChangedComp) {
                    std::string reactionComp;
                    if (reactantComps.size() == 1) {
                        reactionComp = *reactantComps.begin();
                    } else {
                        // Surface + adjacent volume: unique 2D surface defines reaction volume.
                        std::string surfaceComp;
                        int surfaceCount = 0;
                        for (const auto& c : reactantComps) {
                            const auto dimIt = compartmentDimensions.find(c);
                            if (dimIt != compartmentDimensions.end() && dimIt->second == 2) {
                                surfaceComp = c;
                                ++surfaceCount;
                            }
                        }
                        if (surfaceCount == 1) {
                            reactionComp = surfaceComp;
                        } else {
                            throw std::runtime_error(
                                "Cannot safely rescale baked compartment volumes on .net-loaded "
                                "multi-compartment reaction '" + rxn.getLabel() + "'");
                        }
                    }
                    const auto changedIt = changedVolumes.find(reactionComp);
                    if (changedIt != changedVolumes.end()) {
                        const auto rateLower = lowercase(trim(rxn.getRateLaw()));
                        if (rxn.isAbsoluteFlux() || rxn.isTotalRate() ||
                            rateLower.rfind("sat(", 0) == 0 ||
                            rateLower.rfind("mm(", 0) == 0 ||
                            rateLower.rfind("hill(", 0) == 0) {
                            throw std::runtime_error(
                                "Cannot safely rescale baked compartment volume on .net-loaded "
                                "non-elementary reaction '" + rxn.getLabel() + "'");
                        }
                        const double oldVol = changedIt->second.first;
                        const double newVol = changedIt->second.second;
                        if (!(oldVol > 0.0) || !(newVol > 0.0)) {
                            throw std::runtime_error(
                                "Invalid compartment volume for .net rate rescaling");
                        }
                        volumeScale = std::pow(
                            oldVol / newVol,
                            static_cast<double>(reactants.size() - 1));
                    }
                }
            } else if (reactants.empty() && !rxn.getProducts().empty()) {
                // Zero-order synthesis: rate was scaled by product compartment volume V,
                // so changing V from oldVol to newVol scales the baked rate by newVol / oldVol.
                std::string prodComp;
                bool allSame = true;
                for (const std::size_t idx : rxn.getProducts()) {
                    if (idx >= network->species.size()) {
                        allSame = false;
                        break;
                    }
                    const auto& c = network->species.get(idx).getCompartment();
                    if (c.empty()) {
                        allSame = false;
                        break;
                    }
                    if (prodComp.empty()) prodComp = c;
                    else if (prodComp != c) {
                        allSame = false;
                        break;
                    }
                }
                if (allSame && !prodComp.empty()) {
                    const auto changedIt = changedVolumes.find(prodComp);
                    if (changedIt != changedVolumes.end()) {
                        const auto rateLower = lowercase(trim(rxn.getRateLaw()));
                        if (rxn.isAbsoluteFlux() || rxn.isTotalRate() ||
                            rateLower.rfind("sat(", 0) == 0 ||
                            rateLower.rfind("mm(", 0) == 0 ||
                            rateLower.rfind("hill(", 0) == 0) {
                            throw std::runtime_error(
                                "Cannot safely rescale baked compartment volume on .net-loaded "
                                "non-elementary reaction '" + rxn.getLabel() + "'");
                        }
                        const double oldVol = changedIt->second.first;
                        const double newVol = changedIt->second.second;
                        if (!(oldVol > 0.0) || !(newVol > 0.0)) {
                            throw std::runtime_error(
                                "Invalid compartment volume for .net rate rescaling");
                        }
                        volumeScale = newVol / oldVol;
                    }
                }
            }
            if (volumeScale != 1.0) {
                std::ostringstream scaledRate;
                scaledRate << "(" << std::setprecision(17) << volumeScale
                           << ")*(" << rxn.getRateLaw() << ")";
                rescaledReactions.add(ast::Rxn(
                    rxn.getLabel(), rxn.getReactants(), rxn.getProducts(),
                    scaledRate.str(), rxn.getFactor(), rxn.getOriginRuleName(),
                    std::nullopt, rxn.getDelayExpression(),
                    rxn.isNonConsuming(), rxn.isAbsoluteFlux(), rxn.isTotalRate()));
            } else {
                rescaledReactions.add(rxn);
            }
        }
        network->reactions = std::move(rescaledReactions);
        // Keep loadedNetData->reactions synchronized with rescaled in-memory rates
        // so writeNetwork() and subsequent .net reloads observe the updated volume.
        if (loadedNetData.has_value()) {
            loadedNetData->reactions.clear();
            loadedNetData->reactions.reserve(network->reactions.size());
            std::size_t rIdx = 1;
            for (const auto& rxn : network->reactions.all()) {
                std::ostringstream line;
                line << rIdx++ << " ";
                if (rxn.getReactants().empty()) {
                    line << "0";
                } else {
                    for (std::size_t i = 0; i < rxn.getReactants().size(); ++i) {
                        if (i > 0) line << ",";
                        line << (rxn.getReactants()[i] + 1);
                    }
                }
                line << " ";
                if (rxn.getProducts().empty()) {
                    line << "0";
                } else {
                    for (std::size_t i = 0; i < rxn.getProducts().size(); ++i) {
                        if (i > 0) line << ",";
                        line << (rxn.getProducts()[i] + 1);
                    }
                }
                line << " " << rxn.getRateLaw();
                loadedNetData->reactions.push_back(line.str());
            }
        }
        captureLoadedNetCompartmentVolumes();
    };

    const auto refreshNetworkForParameterChange = [&](const std::filesystem::path& genPath,
                                                      bool preserveCurrentAmounts) {
        if (!network.has_value()) {
            return;
        }
        if (loadedNetData.has_value()) {
            rescaleLoadedNetForVolumeChanges();
            if (!preserveCurrentAmounts) {
                refreshLoadedNetSeedAmounts(*network);
                return;
            }
            const auto snap = captureConcentrationSnapshot();
            applyConcentrationSnapshot(*network, snap, /*reevaluateSeedsIfNotRegenerated=*/true);
            return;
        }
        if (networkPrunesEmptyRates()) {
            if (preserveCurrentAmounts) {
                const auto snap = captureConcentrationSnapshot();
                const auto savedSession = network->snapshotSimulationSession();
                network = generator.generate(genPath);
                network->replaceSimulationSession(savedSession);
                applyConcentrationSnapshot(*network, snap, /*reevaluateSeedsIfNotRegenerated=*/false);
            } else {
                network = generator.generate(genPath);
            }
            return;
        }
        // In-place refresh: network topology does not depend on parameter
        // values because reaction rate expressions and compartment volumes are
        // evaluated symbolically against the live model by integrators and
        // writers. Update seed amounts in-place without regenerating the
        // entire reaction network from scratch.
        if (preserveCurrentAmounts) {
            const auto snap = captureConcentrationSnapshot();
            applyConcentrationSnapshot(*network, snap, /*reevaluateSeedsIfNotRegenerated=*/true);
        } else {
            refreshModelSeedAmounts(*network);
        }
        if (!genPath.empty() && !model.getEventFormatVersion()) {
            const auto outputPath = resolveConfinedOutputPath(
                genPath, defaultModelPrefix(model, genPath) + ".net", "generate_network");
            io::NetWriter::write(outputPath, model, *network);
        }
    };

    const auto parameterCandidate = [&]() -> ast::ParameterList& {
        if (!stagedParameters.has_value()) {
            stagedParameters = model.getParameters();
        }
        return *stagedParameters;
    };

    const auto replaceParameterIn = [](ast::ParameterList& parameters,
                                       ast::Parameter replacement) {
        const auto& name = replacement.getName();
        if (parameters.contains(name) && !replacement.hasUnit()) {
            const auto& previous = parameters.get(name);
            if (previous.hasUnit()) {
                replacement.setUnit(*previous.getUnit(), previous.getUnitName());
            }
        }
        parameters.add(std::move(replacement));
    };

    const auto replaceParameter = [&](ast::Parameter replacement) {
        replaceParameterIn(parameterCandidate(), std::move(replacement));
    };

    const auto evaluateParametersAndRefresh = [&]() {
        if (stagedParameters.has_value()) {
            model.updateParameters(std::move(*stagedParameters));
            stagedParameters.reset();
        } else {
            model.updateParameters(model.getParameters());
        }
        generator.refreshCompiledModel(model);
    };

    const auto mergeModelAndRefresh = [&](ast::Model& incoming) {
        auto candidateParameters = model.getParameters();
        for (const auto& parameter : incoming.getParameters().all()) {
            candidateParameters.add(parameter);
        }
        candidateParameters.evaluateAll();

        const auto validateCompartmentVolumes = [&](const auto& compartments) {
            for (const auto& compartment : compartments) {
                const auto& expression = compartment.getVolumeExpression();
                if (!expression.has_value()) continue;
                expression->evaluate([&candidateParameters](const std::string& name) {
                    return candidateParameters.evaluate(name);
                });
            }
        };
        validateCompartmentVolumes(model.getCompartments());
        validateCompartmentVolumes(incoming.getCompartments());

        model.merge(incoming);
        evaluateParametersAndRefresh();
        generator = engine::NetworkGenerator(model);
        network.reset();
        loadedNetData.reset();
        loadedNetFromSbml = false;
        state.loadedNetCompartmentVolumes.clear();
        resetActiveConcentrationTracking(0);
        lastSimulationState.clear();
        lastSimulationEndTime.reset();
    };

    // Implicit generation and refresh must keep native events in memory.
    // Explicit NET export still checks whether the format can preserve them.
    const auto implicitNetworkPath = [&]() {
        return model.getEvents().empty() ? sourcePath : std::filesystem::path{};
    };
    const auto buildNfSeedEntriesFromModel = [&]() {
        std::vector<NfSeedEntry> entries;
        entries.reserve(model.getSeedSpecies().size());
        const compile::CompiledModel compiled(model);
        for (std::size_t i = 0; i < model.getSeedSpecies().size(); ++i) {
            const auto& seed = model.getSeedSpecies()[i];
            double amount = 0.0;
            if (i < compiled.seeds().size()) {
                amount = normalizedSeedAmount(compiled, i);
            } else {
                amount = seed.getAmount().evaluate(
                    [&model](const std::string& name) {
                        return model.getParameters().evaluate(name);
                    });
            }
            entries.push_back(NfSeedEntry{
                seed.getPattern(),
                seed.getCompartment(),
                seed.isConstant(),
                amount,
                std::nullopt});
        }
        return entries;
    };
    const auto applyPendingPreNetworkOverridesToNetwork = [&]() {
        if (!state.pendingPreNetworkConcOverrides ||
            !state.nfSpeciesState.has_value() ||
            !network.has_value()) {
            return;
        }
        if (activeNumericOverrides.size() < network->species.size()) {
            activeNumericOverrides.resize(network->species.size(), false);
        }
        for (const auto& entry : *state.nfSpeciesState) {
            if (!entry.modifiedByConcAction) {
                continue;
            }
            std::string lookup = entry.pattern;
            if (!entry.compartment.empty() && lookup.find('@') == std::string::npos) {
                lookup = "@" + entry.compartment + ":" + lookup;
            }
            if (const auto idx = findSpeciesIndex(*network, lookup, model);
                idx.has_value()) {
                double val = entry.amount;
                if (entry.symbolicAmount.has_value()) {
                    val = entry.symbolicAmount->evaluate(
                        [&model](const std::string& name) {
                            return model.getParameters().evaluate(name);
                        });
                    activeConcExpressions[*idx] = *entry.symbolicAmount;
                    activeNumericOverrides[*idx] = false;
                } else {
                    activeConcExpressions.erase(*idx);
                    activeNumericOverrides[*idx] = true;
                }
                network->species.get(*idx).setAmount(val);
            }
        }
        state.pendingPreNetworkConcOverrides = false;
        if (state.nfnextStage == nullptr) {
            state.nfSpeciesState.reset();
            state.nfStateModifiedByConcAction = false;
        }
    };
    const auto ensureNetwork = [&]() {
        if (!network.has_value()) {
            network = generator.generate(implicitNetworkPath());
            resetActiveConcentrationTracking(network->species.size());
            applyPendingPreNetworkOverridesToNetwork();
        }
    };
    const auto loadExplicitNetfileIfSpecified = [&](const ast::Action& action) -> bool {
        const auto netfileArg = stripQuotes(trim(readArgument(action, "netfile", "")));
        if (netfileArg.empty()) {
            return false;
        }
        const auto extension = lowercase(
            std::filesystem::path(netfileArg).extension().string());
        if (extension != ".net") {
            throw std::runtime_error(
                "File " + netfileArg + " does not have .net suffix");
        }
        const auto netPath = resolveConfinedInputPath(
            state.inputRootBaseDir, inputSourcePath, netfileArg,
            "simulate netfile", state.inputReadPolicy);
        auto parseResult = io::NetReader::parse(netPath);
        if (!parseResult.success) {
            throw std::runtime_error(
                "Failed to read netfile '" + netfileArg + "': " + parseResult.error);
        }
        loadNetParameters(netPath, parseResult, replaceParameter);
        evaluateParametersAndRefresh();
        network = networkFromNetData(parseResult, model);
        loadedNetData = std::move(parseResult);
        loadedNetFromSbml = false;
        captureLoadedNetCompartmentVolumes();
        resetActiveConcentrationTracking(network->species.size());
        return true;
    };

    const auto simulationOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::SimulationOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].simulationOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].simulationOptions;
    };

    const auto setParameterOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::SetParameterOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].setParameterOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].setParameterOptions;
    };

    const auto setConcentrationOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::SetConcentrationOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].setConcentrationOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].setConcentrationOptions;
    };

    const auto addConcentrationOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::AddConcentrationOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].addConcentrationOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].addConcentrationOptions;
    };

    const auto setVolumeOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::SetVolumeOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].setVolumeOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].setVolumeOptions;
    };

    const auto saveParametersOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::SaveParametersOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].saveParametersOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].saveParametersOptions;
    };

    const auto resetParametersOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::ResetParametersOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].resetParametersOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].resetParametersOptions;
    };

    const auto saveConcentrationsOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::SaveConcentrationsOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].saveConcentrationsOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].saveConcentrationsOptions;
    };

    const auto resetConcentrationsOptionsAt = [&](std::size_t actionIndex)
        -> const compile::ProtocolAction::ResetConcentrationsOptions* {
        const auto& actions = generator.document().protocol().actions;
        if (actionIndex >= actions.size() ||
            !actions[actionIndex].resetConcentrationsOptions.has_value()) {
            return nullptr;
        }
        return &*actions[actionIndex].resetConcentrationsOptions;
    };

    const auto parseSetParameterValue = [&](std::size_t actionIndex,
                                            const std::string& target,
                                            const std::string& valueText,
                                            const ast::ParameterList& parameters,
                                            std::set<std::string>& retainedTargets) {
        const auto* options = setParameterOptionsAt(actionIndex);
        if (options != nullptr && options->valueDiagnostic.has_value()) {
            throw std::runtime_error(options->valueDiagnostic->message);
        }
        if (options != nullptr && options->staticValue.has_value()) {
            return ast::Expression::number(*options->staticValue);
        }

        const auto trimmedValue = trim(valueText);
        const bool quotedValue = trimmedValue.size() >= 2 &&
                                 ((trimmedValue.front() == '"' &&
                                   trimmedValue.back() == '"') ||
                                  (trimmedValue.front() == '\'' &&
                                   trimmedValue.back() == '\''));
        const auto expressionSource = stripQuotes(trimmedValue);
        if (quotedValue) {
            auto expression = parser::parseExpression(expressionSource);
            const auto dependencies = expression.getDependencies();
            if (dependencies.find(target) != dependencies.end()) {
                throw std::runtime_error(
                    "setParameter: quoted value cannot reference its own target "
                    "parameter '" + target + "' (self-reference)");
            }
            for (const auto& dependency : dependencies) {
                if (parameters.contains(dependency) &&
                    parameters.expressionIsTimeDependent(
                        ast::Expression::identifier(dependency))) {
                    throw std::runtime_error(
                        "setParameter: quoted value depends on time-dependent "
                        "parameter '" + dependency + "'");
                }
            }
            if (parameters.expressionIsTimeDependent(expression)) {
                throw std::runtime_error(
                    "setParameter: quoted value has a time-dependent or unsupported "
                    "dynamic dependency");
            }
            if (!dependencies.empty()) {
                retainedTargets.insert(target);
                return expression;
            }
            const double evaluated = expression.evaluate(
                [&parameters](const std::string& name) {
                    return parameters.evaluate(name);
                });
            if (!std::isfinite(evaluated)) {
                throw std::runtime_error(
                    "setParameter: value evaluated to a non-finite number");
            }
            return ast::Expression::number(evaluated);
        }
        return ast::Expression::number(parseScalarValue(valueText, model));
    };

    const auto setParameterValue = [&](std::size_t actionIndex,
                                       const std::string& target,
                                       const std::string& valueText) {
        auto parameters = model.getParameters();
        auto retainedTargets = retainedSetParameterTargets;
        retainedTargets.erase(target);
        ast::Parameter replacement(
            target, parseSetParameterValue(
                        actionIndex, target, valueText, parameters, retainedTargets));
        replaceParameterIn(parameters, std::move(replacement));

        // A later setter can change a retained expression's dependency from a
        // finite literal to a clock-bearing expression. Recheck the retained
        // ASTs against the current parameter list before evaluating them.
        for (const auto& retainedTarget : retainedTargets) {
            if (parameters.expressionIsTimeDependent(
                    parameters.get(retainedTarget).getExpression())) {
                throw std::runtime_error(
                    "setParameter: retained quoted caret expression for parameter '" +
                    retainedTarget + "' acquired an unsupported dynamic dependency");
            }
        }
        parameters.evaluateAll();
        std::set<std::string> retainedDependencyClosure;
        const auto collectRetainedDependencies = [&](const auto& self,
                                                     const std::string& name) -> void {
            if (!parameters.contains(name) ||
                !retainedDependencyClosure.insert(name).second) {
                return;
            }
            for (const auto& dependency :
                 parameters.get(name).getExpression().getDependencies()) {
                self(self, dependency);
            }
        };
        for (const auto& retainedTarget : retainedTargets) {
            collectRetainedDependencies(collectRetainedDependencies, retainedTarget);
        }
        for (const auto& name : retainedDependencyClosure) {
            if (!std::isfinite(parameters.evaluate(name))) {
                throw std::runtime_error(
                    "setParameter: retained parameter dependency '" + name +
                    "' evaluated to a non-finite value");
            }
        }
        model.updateParameters(std::move(parameters));
        retainedSetParameterTargets = std::move(retainedTargets);
        generator.refreshCompiledModel(model);
    };

    const auto writeNetworkAt = [&](const std::filesystem::path& outputPath,
                                    const io::NetWriterOptions& options = {}) {
        if (loadedNetData.has_value()) {
            // Write loaded .net data with updated species concentrations
            std::ofstream out(outputPath);
            if (!out) throw std::runtime_error("Could not open output file: " + outputPath.string());
            out << "# Created by bng_cpp\n";
            std::string absoluteFluxIndices;
            for (std::size_t index = 0; index < network->reactions.size(); ++index) {
                if (!network->reactions.all()[index].isAbsoluteFlux()) continue;
                if (!absoluteFluxIndices.empty()) absoluteFluxIndices += ',';
                absoluteFluxIndices += std::to_string(index + 1);
            }
            if (!absoluteFluxIndices.empty()) {
                out << "setOption(\"BNG3AbsoluteFluxReactionIndices\",\""
                    << absoluteFluxIndices << "\")\n";
            }
            // Parameters
            out << "begin parameters\n";
            std::size_t pidx = 1;
            for (const auto& param : model.getParameters().all()) {
                if (!options.evaluateExpressions) {
                    out << "    " << pidx++ << " " << param.getName() << " " << param.getExpression().toString() << '\n';
                } else {
                    std::ostringstream valStr;
                    valStr << std::setprecision(15) << param.getValue();
                    out << "    " << pidx++ << " " << param.getName() << " " << valStr.str() << '\n';
                }
            }
            out << "end parameters\n";
            // Compartments (from model or loaded .net)
            if (!model.getCompartments().empty()) {
                out << "begin compartments\n";
                for (const auto& comp : model.getCompartments()) {
                    out << "    " << comp.getName() << " " << comp.getDimension() << " ";
                    if (!options.evaluateExpressions && comp.getVolumeExpression().has_value()) {
                        out << comp.getVolumeExpression()->toString();
                    } else {
                        std::ostringstream volStr;
                        volStr << std::setprecision(15) << comp.getVolume();
                        out << volStr.str();
                    }
                    if (!comp.getParent().empty()) {
                        out << " " << comp.getParent();
                    }
                    out << '\n';
                }
                out << "end compartments\n";
            } else if (!loadedNetData->compartments.empty()) {
                out << "begin compartments\n";
                for (const auto& line : loadedNetData->compartments) {
                    out << "    " << line << '\n';
                }
                out << "end compartments\n";
            }
            // Functions (passthrough from loaded .net)
            if (!loadedNetData->rawFunctionLines.empty()) {
                out << "begin functions\n";
                for (const auto& line : loadedNetData->rawFunctionLines) {
                    out << "    " << line << '\n';
                }
                out << "end functions\n";
            }
            // Species (with updated concentrations from network)
            out << "begin species\n";
            for (std::size_t i = 0; i < network->species.size(); ++i) {
                const auto& sp = network->species.get(i);
                std::string prefix;
                if (!sp.getCompartment().empty()) {
                    prefix = "@" + sp.getCompartment() + "::";
                }
                if (sp.isConstant()) prefix += "$";
                out << "    " << (i + 1) << " " << prefix << sp.getSpeciesGraph().toString() << " ";
                // Write concentration - use scientific notation for consistency
                std::ostringstream concStr;
                concStr << std::setprecision(15) << sp.getAmount();
                out << concStr.str() << '\n';
            }
            out << "end species\n";
            // Reactions (passthrough from loaded .net)
            out << "begin reactions\n";
            for (const auto& line : loadedNetData->reactions) {
                out << "    " << line << '\n';
            }
            out << "end reactions\n";
            // Groups (passthrough from loaded .net)
            if (!loadedNetData->rawGroupLines.empty()) {
                out << "begin groups\n";
                for (const auto& line : loadedNetData->rawGroupLines) {
                    out << "    " << line << '\n';
                }
                out << "end groups\n";
            }
            return outputPath;
        }
        io::NetWriter::write(outputPath, model, *network, options);
        return outputPath;
    };

    const auto writeCurrentNetwork = [&](const io::NetWriterOptions& options = {}) {
        return writeNetworkAt(
            resolveConfinedOutputPath(
                sourcePath, defaultModelPrefix(model, sourcePath) + ".net", "writeNetwork"),
            options);
    };

    auto& hybridStage = state.hybridStage;
    auto& nfnextStage = state.nfnextStage;
    auto& nfSpeciesState = state.nfSpeciesState;
    auto& nfStateModifiedByConcAction = state.nfStateModifiedByConcAction;
    auto& nfnextTimeOffset = state.nfnextTimeOffset;
    const auto resetNfStages = [&]() {
        hybridStage.reset();
        nfnextStage.reset();
        nfSpeciesState.reset();
        nfStateModifiedByConcAction = false;
        state.pendingPreNetworkConcOverrides = false;
        nfnextTimeOffset = 0.0;
    };
    const auto hasNetworkConcentrationOverrides = [&]() -> bool {
        if (!network.has_value()) return false;
        if (!activeConcExpressions.empty()) return true;
        return std::any_of(activeNumericOverrides.begin(), activeNumericOverrides.end(),
                           [](bool overridden) { return overridden; });
    };
    const auto networkToNfSeedEntries = [&](const engine::GeneratedNetwork& net) {
        std::vector<NfSeedEntry> entries;
        entries.reserve(net.species.size());
        const auto seedCount = model.getSeedSpecies().size();
        for (std::size_t i = 0; i < net.species.size(); ++i) {
            const auto& sp = net.species.get(i);
            const double amount = sp.getAmount();
            if (i >= seedCount && amount == 0.0 && !sp.isConstant()) {
                continue;
            }
            entries.push_back(NfSeedEntry{
                sp.getSpeciesGraph().toString(),
                sp.getCompartment(),
                sp.isConstant(),
                amount,
                std::nullopt});
        }
        return entries;
    };
    const auto networkHasNonSeedPopulation = [&](const engine::GeneratedNetwork& net) -> bool {
        std::vector<NfSeedEntry> astSeeds;
        astSeeds.reserve(model.getSeedSpecies().size());
        for (const auto& seed : model.getSeedSpecies()) {
            astSeeds.push_back(NfSeedEntry{
                seed.getPattern(), seed.getCompartment(), seed.isConstant(), 0.0, std::nullopt});
        }
        for (std::size_t i = 0; i < net.species.size(); ++i) {
            const auto& sp = net.species.get(i);
            if (sp.getAmount() == 0.0) continue;
            std::string lookup = sp.getSpeciesGraph().toString();
            if (!sp.getCompartment().empty() && lookup.find('@') == std::string::npos) {
                lookup = "@" + sp.getCompartment() + ":" + lookup;
            }
            if (!findNfSeedIndex(astSeeds, lookup, model).has_value()) {
                return true;
            }
        }
        return false;
    };
    const auto saveConcentrationsByLabel = [&](const std::string& label,
                                               bool nextActionIsNetworkFree = false) {
        if (nfnextStage != nullptr || nfSpeciesState.has_value()) {
            SavedNfSnapshot nfSnap;
            nfSnap.nfnextStage = nfnextStage;
            nfSnap.nfSpeciesState = nfSpeciesState;
            if (!nfSnap.nfSpeciesState.has_value() && nfSnap.nfnextStage != nullptr) {
                nfSnap.nfSpeciesState = parseSpeciesTextToNfEntries(
                    nfnext::formatFinalSpecies(*nfSnap.nfnextStage), model);
            }
            nfSnap.nfStateModifiedByConcAction = nfStateModifiedByConcAction;
            nfSnap.nfnextTimeOffset = nfnextTimeOffset;
            nfSnap.lastSimulationEndTime = lastSimulationEndTime;
            savedNfConcentrations[label] = std::move(nfSnap);
            savedConcentrations.erase(label);
            return;
        }
        if (!network.has_value() && nextActionIsNetworkFree) {
            SavedNfSnapshot nfSnap;
            nfSnap.nfSpeciesState = buildNfSeedEntriesFromModel();
            nfSnap.nfStateModifiedByConcAction = true;
            nfSnap.nfnextTimeOffset = nfnextTimeOffset;
            nfSnap.lastSimulationEndTime = lastSimulationEndTime;
            savedNfConcentrations[label] = std::move(nfSnap);
            savedConcentrations.erase(label);
            return;
        }
        ensureNetwork();
        savedConcentrations[label] = captureConcentrationSnapshot();
        savedNfConcentrations.erase(label);
    };
    const auto resetConcentrationsByLabel = [&](const std::string& label,
                                                bool throwOnSeedEvalError) {
        const auto nfFound = savedNfConcentrations.find(label);
        const bool hasActiveNfStage =
            nfnextStage != nullptr || nfSpeciesState.has_value();
        if (nfFound != savedNfConcentrations.end() &&
            (hasActiveNfStage || !network.has_value() ||
             savedConcentrations.find(label) == savedConcentrations.end())) {
            nfnextStage = nfFound->second.nfnextStage;
            nfSpeciesState = nfFound->second.nfSpeciesState;
            if (!nfSpeciesState.has_value() && nfnextStage != nullptr) {
                nfSpeciesState = parseSpeciesTextToNfEntries(
                    nfnext::formatFinalSpecies(*nfnextStage), model);
            }
            nfStateModifiedByConcAction = nfFound->second.nfStateModifiedByConcAction;
            nfnextTimeOffset = nfFound->second.nfnextTimeOffset;
            lastSimulationEndTime = nfFound->second.lastSimulationEndTime;
            lastSimulationState.clear();
            hybridStage.reset();
            return;
        }
        const auto found = savedConcentrations.find(label);
        if (!network.has_value() && hasActiveNfStage &&
            found == savedConcentrations.end() && label == "default") {
            resetNfStages();
            lastSimulationState.clear();
            lastSimulationEndTime.reset();
            return;
        }
        if (found == savedConcentrations.end() && label != "default") {
            throw std::runtime_error("resetConcentrations label not found: " + label);
        }
        resetNfStages();
        ensureNetwork();
        network->resetSimulationSession();
        lastSimulationState.clear();
        lastSimulationEndTime.reset();
        if (found != savedConcentrations.end()) {
            applyConcentrationSnapshot(
                *network, found->second, /*reevaluateSeedsIfNotRegenerated=*/true);
            if (found->second.simulationSession.has_value()) {
                auto restoredSession = *found->second.simulationSession;
                if (restoredSession.state.size() == network->species.size()) {
                    for (std::size_t i = 0; i < network->species.size(); ++i) {
                        restoredSession.state[i] =
                            network->species.get(i).getAmount();
                    }
                    restoredSession.networkAmountVersions.resize(
                        network->species.size());
                    for (std::size_t i = 0; i < network->species.size(); ++i) {
                        restoredSession.networkAmountVersions[i] =
                            network->species.get(i).getAmountVersion();
                    }
                }
                network->replaceSimulationSession(std::move(restoredSession));
            }
            lastSimulationEndTime = found->second.lastSimulationEndTime;
            lastSimulationState = found->second.lastSimulationState;
        } else {
            resetActiveConcentrationTracking(network->species.size());
            if (loadedNetData.has_value()) {
                refreshLoadedNetSeedAmounts(*network);
            } else {
                const compile::CompiledModel currentModel(model);
                for (std::size_t i = 0; i < network->species.size(); ++i) {
                    if (i < currentModel.seeds().size()) {
                        try {
                            network->species.get(i).setAmount(
                                normalizedSeedAmount(currentModel, i));
                        } catch (const std::exception& error) {
                            if (throwOnSeedEvalError) {
                                throw std::runtime_error(
                                    "resetConcentrations could not evaluate seed species " +
                                    std::to_string(i + 1) + ": " + error.what());
                            }
                            network->species.get(i).setAmount(0.0);
                        }
                    } else {
                        network->species.get(i).setAmount(0.0);
                    }
                }
            }
        }
    };
    const auto loadNfFinalSpeciesFromText = [&](const std::string& speciesText) {
        auto parsedEntries = parseSpeciesTextToNfEntries(speciesText, model);
        if (network.has_value()) {
            for (std::size_t i = 0; i < network->species.size(); ++i) {
                network->species.get(i).setAmount(0.0);
            }
            for (const auto& entry : parsedEntries) {
                std::string lookup = entry.pattern;
                if (!entry.compartment.empty() &&
                    lookup.find('@') == std::string::npos) {
                    lookup = "@" + entry.compartment + ":" + lookup;
                }
                if (const auto idx = findSpeciesIndex(*network, lookup, model);
                    idx.has_value()) {
                    network->species.get(*idx).setAmount(entry.amount);
                }
            }
            markPostSimulationConcentrations();
        }
        nfSpeciesState = std::move(parsedEntries);
        nfStateModifiedByConcAction = false;
    };
    const auto runNfnextSimulation = [&](const ast::Action& action) {
        const auto printActiveText = lowercase(
            stripQuotes(readArgument(action, "print_n_species_active", "0")));
        if (printActiveText != "" && printActiveText != "0") {
            throw std::runtime_error(
                "print_n_species_active is currently supported only for ODE and single-trajectory SSA methods");
        }
        if (!trim(stripQuotes(readArgument(action, "stop_if", ""))).empty()) {
            throw std::runtime_error(
                "NFsim/NFcore does not support 'stop_if' termination predicates");
        }
        if (model.getEventFormatVersion().has_value()) {
            throw std::runtime_error(ast::kUnsupportedEventExecutionMessage);
        }
        if (!stripQuotes(trim(readArgument(action, "nfsim_exec", ""))).empty()) {
            throw std::runtime_error("NFnext action does not support 'nfsim_exec'");
        }
        if (!stripQuotes(trim(readArgument(action, "stop_if", ""))).empty()) {
            throw std::runtime_error(
                "NFnext action does not support 'stop_if'; use a finite-network method (ode, ssa, psa, or pla) instead");
        }
        for (const char* nfcoreOnlyOption :
             {"param", "utl", "equil", "gml", "nocslf", "pcg", "notf",
              "print_functions", "binary_output"}) {
            const auto rawVal = stripQuotes(trim(readArgument(action, nfcoreOnlyOption, "")));
            if (!rawVal.empty() && rawVal != "0" && lowercase(rawVal) != "false") {
                throw std::runtime_error(
                    std::string("NFnext action does not support NFcore-only option '") +
                    nfcoreOnlyOption + "'; use method=>'nfcore' instead");
            }
        }
        const auto prefix = simulationPrefix(action, sourcePath, std::nullopt, &model);
        const auto continueText = readArgument(action, "continue", "");
        const bool continueRequested = parseBoolean(continueText);
        const bool hasPreviousNfState =
            nfnextStage != nullptr || nfSpeciesState.has_value();
        if (continueRequested && !hasPreviousNfState) {
            throw std::runtime_error("NFnext continuation requires a previous final state");
        }
        const bool useDirectContinuation =
            continueRequested && nfnextStage != nullptr && !nfStateModifiedByConcAction;
        const bool resumingTime = continueRequested && hasPreviousNfState;
        const auto tStartText = stripQuotes(readArgument(action, "t_start", ""));
        const double startTime = tStartText.empty()
            ? (resumingTime ? lastSimulationEndTime.value_or(0.0) : 0.0)
            : parseScalarValue(tStartText, model);
        if (!std::isfinite(startTime)) {
            throw std::runtime_error("NFnext 't_start' must be finite");
        }
        const auto tEndRaw = stripQuotes(readArgument(action, "t_end", ""));
        const auto nStepsText = stripQuotes(readArgument(
            action, "n_steps", readArgument(action, "n_output_steps", "20")));
        const auto sampleTimesText = readArgument(action, "sample_times", "");
        std::vector<double> sampleTimes;
        if (!trim(stripQuotes(sampleTimesText)).empty()) {
            sampleTimes = parseSampleTimes(sampleTimesText, model);
        }
        const double endTime = tEndRaw.empty()
            ? (!sampleTimes.empty() ? sampleTimes.back() : 10.0)
            : parseScalarValue(tEndRaw, model);
        if (!std::isfinite(endTime) || endTime < startTime) {
            throw std::runtime_error(
                "NFnext 't_end' must be finite and greater than or equal to t_start");
        }
        if (!sampleTimes.empty()) {
            if (sampleTimes.front() < startTime || sampleTimes.back() > endTime) {
                throw std::runtime_error(
                    "NFnext sample_times must lie between t_start and t_end");
            }
            if (sampleTimes.back() < endTime) {
                sampleTimes.push_back(endTime);
            }
        } else {
            const long nSteps = parseBoundedInt<long>(
                nStepsText, model, 0L, static_cast<long>(kMaxSimSteps), "n_steps");
            if (nSteps == 0 && endTime > startTime) {
                throw std::runtime_error("NFnext 'n_steps' must be positive");
            }
            sampleTimes.reserve(static_cast<std::size_t>(nSteps) + 1);
            if (nSteps == 0) {
                sampleTimes.push_back(startTime);
            } else {
                const double dt = (endTime - startTime) / static_cast<double>(nSteps);
                for (long step = 0; step <= nSteps; ++step) {
                    const double t = (step == nSteps)
                        ? endTime
                        : startTime + dt * static_cast<double>(step);
                    sampleTimes.push_back(t);
                }
            }
        }

        const auto seedText = stripQuotes(readArgument(action, "seed", ""));
        const auto verboseFlag = lowercase(stripQuotes(readArgument(action, "verbose", "0")));
        const bool nfVerbose = verbose || verboseFlag == "1" || verboseFlag == "true";
        const bool explicitGetFinalState =
            action.arguments.find("get_final_state") != action.arguments.end();
        const bool getFinalState = parseBoolean(
            readArgument(action, "get_final_state", "1"), true);

        const double timeOffset = useDirectContinuation
            ? nfnextTimeOffset
            : (startTime < 0.0 ? -startTime : 0.0);
        std::vector<double> shiftedSampleTimes;
        shiftedSampleTimes.reserve(sampleTimes.size());
        for (const double t : sampleTimes) {
            shiftedSampleTimes.push_back(t + timeOffset);
        }

        nfnext::BngExecutionRequest req;
        req.sample_times = shiftedSampleTimes;
        req.start_time = startTime + timeOffset;
        req.retain_state = true;
        if (!seedText.empty()) {
            req.seed = parseLegacyNfSeed(seedText);
        }
        if (useDirectContinuation) {
            req.continuation = nfnextStage;
        } else {
            nfnextStage.reset();
        }
        const auto maxEventsText = stripQuotes(readArgument(action, "max_events", ""));
        if (!maxEventsText.empty()) {
            req.max_events = parseBoundedInt<std::uint64_t>(
                maxEventsText, model, 1, std::numeric_limits<std::uint64_t>::max(), "max_events");
        }
        const auto maxParticlesText = stripQuotes(readArgument(action, "max_particles", ""));
        if (!maxParticlesText.empty()) {
            req.max_particles = parseBoundedInt<std::size_t>(
                maxParticlesText, model, 1, std::numeric_limits<std::size_t>::max(), "max_particles");
        }

        if (nfVerbose) {
            std::cerr << "[bng_cpp] Running NFnext in-process from compiled model\n";
        }
        validateTfunInputPaths(
            model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy);
        std::unique_ptr<ast::Model> reseededModel;
        const ast::Model* effectiveModel = &model;
        if (!useDirectContinuation && nfSpeciesState.has_value()) {
            reseededModel = buildModelWithSeedSpecies(model, *nfSpeciesState);
            effectiveModel = reseededModel.get();
        } else if (!useDirectContinuation && hasNetworkConcentrationOverrides()) {
            reseededModel = buildModelWithSeedSpecies(
                model, networkToNfSeedEntries(*network));
            effectiveModel = reseededModel.get();
        }
        const bng::compile::CompiledModel compiled(*effectiveModel);
        const auto result = nfnext::executeFromBioNetGen(compiled, req);

        const auto gdatPath = resolveConfinedOutputPath(
            sourcePath, prefix + ".gdat", "simulate_nf").string();
        {
            const bool appendGdat = continueRequested && std::filesystem::exists(gdatPath);
            std::ofstream gdatOut(
                gdatPath,
                appendGdat ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
            if (!gdatOut) {
                throw std::runtime_error("Failed to open NFnext gdat output: " + gdatPath);
            }
            if (!appendGdat) {
                gdatOut << "#";
                for (const auto& col : result.columns) {
                    gdatOut << std::setw(20) << col;
                }
                gdatOut << '\n';
            }
            gdatOut << std::scientific << std::setprecision(12);
            std::size_t startRow = 0;
            if (appendGdat && !result.rows.empty() && lastSimulationEndTime.has_value()) {
                const double firstTime = (timeOffset != 0.0 && !sampleTimes.empty())
                    ? sampleTimes[0]
                    : result.rows[0][0];
                const double tol = 1e-12 * std::max({1.0, std::abs(firstTime), std::abs(*lastSimulationEndTime)});
                if (std::abs(firstTime - *lastSimulationEndTime) <= tol) {
                    startRow = 1;
                }
            }
            for (std::size_t rowIdx = startRow; rowIdx < result.rows.size(); ++rowIdx) {
                const auto& row = result.rows[rowIdx];
                for (std::size_t col = 0; col < row.size(); ++col) {
                    if (col > 0) gdatOut << ' ';
                    const double val = (col == 0 && timeOffset != 0.0 && rowIdx < sampleTimes.size())
                        ? sampleTimes[rowIdx]
                        : row[col];
                    gdatOut << std::setw(20) << val;
                }
                gdatOut << '\n';
            }
            if (!gdatOut) {
                throw std::runtime_error("Failed to write NFnext gdat output: " + gdatPath);
            }
        }
        if (getFinalState && result.final_state) {
            const auto speciesText = nfnext::formatFinalSpecies(*result.final_state);
            const auto speciesPath = resolveConfinedOutputPath(
                sourcePath, prefix + ".species", "simulate_nf").string();
            std::ofstream speciesOut(speciesPath);
            if (!speciesOut) {
                throw std::runtime_error("Failed to open NFnext species output: " + speciesPath);
            }
            speciesOut << speciesText;
            if (!speciesOut) {
                throw std::runtime_error("Failed to write NFnext species output: " + speciesPath);
            }
            if (explicitGetFinalState) {
                loadNfFinalSpeciesFromText(speciesText);
            } else {
                nfSpeciesState.reset();
                nfStateModifiedByConcAction = false;
            }
        } else {
            nfSpeciesState.reset();
            nfStateModifiedByConcAction = false;
        }
        nfnextStage = result.final_state;
        nfnextTimeOffset = timeOffset;
        hybridStage.reset();
        lastSimulationEndTime = sampleTimes.back();
        if (nfVerbose) {
            std::cerr << "[bng_cpp] NFnext completed. Output: " << gdatPath << "\n";
        }
    };

    const auto runNfCoreSimulation = [&](const ast::Action& action) {
        const auto printActiveText = lowercase(
            stripQuotes(readArgument(action, "print_n_species_active", "0")));
        if (printActiveText != "" && printActiveText != "0") {
            throw std::runtime_error(
                "print_n_species_active is currently supported only for ODE and single-trajectory SSA methods");
        }
        if (!trim(stripQuotes(readArgument(action, "stop_if", ""))).empty()) {
            throw std::runtime_error(
                "NFsim/NFcore does not support 'stop_if' termination predicates");
        }
        if (model.getEventFormatVersion().has_value()) {
            throw std::runtime_error(ast::kUnsupportedEventExecutionMessage);
        }
        const auto prefix = simulationPrefix(action, sourcePath, std::nullopt, &model);
        const auto xmlPath = resolveConfinedOutputPath(sourcePath, prefix + ".xml", "simulate_nf");

        const bool modelUsesPopulationTypes = std::any_of(
            model.getMoleculeTypes().begin(), model.getMoleculeTypes().end(),
            [](const ast::MoleculeType& type) { return type.isPopulation(); });
        const auto continueText = readArgument(action, "continue", "");
        const bool continueRequested = parseBoolean(continueText);
        if (continueRequested && !hybridStage) {
            throw std::runtime_error(modelUsesPopulationTypes
                ? "Hybrid NFcore continuation requires a previous final state"
                : "NFsim does not support 'continue' option");
        }
        const auto tStartText = stripQuotes(readArgument(action, "t_start", ""));
        if (!stripQuotes(trim(readArgument(action, "nfsim_exec", ""))).empty()) {
            throw std::runtime_error(
                "NFsim action does not support 'nfsim_exec' yet");
        }
        const auto legacyParamText = stripQuotes(trim(readArgument(action, "param", "")));
        auto legacyParam = parseLegacyNfParams(legacyParamText, model);
        std::map<std::string, std::string> rnfArgMap;
        std::vector<std::string> rnfCommands;
        const bool hasRnf = legacyParam.rnfFile.has_value();

        // Parse simulation parameters using the same defaults as the
        // standalone simulate_nf action.
        const auto tEndRaw = stripQuotes(readArgument(action, "t_end", ""));
        const auto nSteps = stripQuotes(readArgument(action, "n_steps", "20"));
        const auto sampleTimesText = readArgument(action, "sample_times", "");
        std::vector<double> sampleTimes;
        if (!trim(stripQuotes(sampleTimesText)).empty()) {
            sampleTimes = parseSampleTimes(sampleTimesText, model);
        }
        const double endTime = tEndRaw.empty()
            ? (!sampleTimes.empty() ? sampleTimes.back() : 10.0)
            : parseScalarValue(tEndRaw, model);
        const bool implicitHybridResume =
            !hasRnf && modelUsesPopulationTypes && hybridStage &&
            trim(stripQuotes(continueText)).empty() &&
            tStartText.empty() &&
            std::isfinite(endTime) &&
            endTime > hybridStage->getCurrentTime();
        const bool resuming = modelUsesPopulationTypes && hybridStage &&
            (continueRequested || implicitHybridResume);
        const double startTime = tStartText.empty()
            ? (resuming ? hybridStage->getCurrentTime() : 0.0)
            : parseScalarValue(tStartText, model);
        if (resuming && startTime != hybridStage->getCurrentTime()) {
            throw std::runtime_error("Hybrid NFcore continuation must start at the previous endpoint");
        }
        if (!std::isfinite(startTime)) {
            throw std::runtime_error("NFsim 't_start' must be finite");
        }
        if (hasRnf) {
            if (resuming) {
                throw std::runtime_error(
                    "NFsim -rnf cannot be combined with hybrid continuation");
            }
            const auto rnfPath = resolveRnfPath(
                *legacyParam.rnfFile, state.inputRootBaseDir, inputSourcePath,
                state.inputReadPolicy);
            rnfArgMap["rnf"] = rnfPath.string();
            bool rnfOk = false;
            {
                // Suppress raw script-line echoes on stdout so malformed or
                // non-RNF files never leak their contents in diagnostics.
                std::ostringstream capturedCout;
                struct CoutGuard {
                    std::streambuf* prev;
                    explicit CoutGuard(std::streambuf* next) : prev(std::cout.rdbuf(next)) {}
                    ~CoutGuard() { std::cout.rdbuf(prev); }
                } coutGuard(capturedCout.rdbuf());
                rnfOk = NFinput::readRNFfile(rnfArgMap, rnfCommands, /*verbose=*/false);
            }
            if (!rnfOk) {
                throw std::runtime_error(
                    "Failed to read NFsim RNF script: " + rnfPath.string());
            }
            legacyParam = mergeRnfHeaderParams(legacyParam, rnfArgMap, model);
        }
        if (!std::isfinite(endTime) || endTime < startTime) {
            throw std::runtime_error(
                "NFsim 't_end' must be finite and greater than or equal to t_start");
        }
        if (!sampleTimes.empty()) {
            if (sampleTimes.front() < startTime || sampleTimes.back() > endTime) {
                throw std::runtime_error(
                    "NFsim sample_times must lie between t_start and t_end");
            }
            if (sampleTimes.back() < endTime) {
                sampleTimes.push_back(endTime);
            }
        }
        const auto gdatPath = resolveConfinedOutputPath(sourcePath, prefix + ".gdat", "simulate_nf");
        const auto seedText = stripQuotes(readArgument(action, "seed", ""));
        const auto utlText = stripQuotes(readArgument(action, "utl", ""));
        const auto verboseFlag = lowercase(stripQuotes(readArgument(action, "verbose", "0")));
        const auto complexFlag = lowercase(stripQuotes(readArgument(action, "complex", "1")));
        const auto equilText = stripQuotes(readArgument(action, "equil", ""));
        const bool explicitGetFinalState =
            action.arguments.find("get_final_state") != action.arguments.end();
        const bool getFinalState = parseBoolean(
            readArgument(action, "get_final_state", "1"), true);
        const bool nfVerbose = legacyParam.verbose || verboseFlag == "1" || verboseFlag == "true";
        const bool useComplex = legacyParam.complex || complexFlag == "1" || complexFlag == "true";
        const bool evalCSLF = !parseBoolean(readArgument(action, "nocslf", "0")) &&
                              !legacyParam.noComplexScopedLocalFunctions;
        const bool connectivityFlag = legacyParam.connectivity ||
                                       parseBoolean(readArgument(action, "pcg", "0"));
        const bool disableOnTheFly = legacyParam.noOnTheFlyObservables ||
                                     parseBoolean(readArgument(action, "notf", "0"));
        const bool outputFunctions = legacyParam.printFunctions ||
                                     parseBoolean(readArgument(action, "print_functions", "0"));
        const bool binaryOutput = legacyParam.binaryOutput ||
                                  parseBoolean(readArgument(action, "binary_output", "0"));

        double equilibration = 0.0;
        if (!equilText.empty()) {
            equilibration = parseScalarValue(equilText, model);
            if (!std::isfinite(equilibration) || equilibration < 0.0) {
                throw std::runtime_error("NFsim 'equil' must be finite and non-negative");
            }
        } else if (legacyParam.equilibration.has_value()) {
            equilibration = *legacyParam.equilibration;
        }

        int globalMoleculeLimit = 200000;
        const auto gmlText = stripQuotes(readArgument(action, "gml", ""));
        if (!gmlText.empty()) {
            const auto normalized = lowercase(gmlText);
            if (normalized == "auto" || normalized == "none" || normalized == "nolimit") {
                globalMoleculeLimit = -1;
            } else {
                globalMoleculeLimit = parseLegacyNfInt(gmlText, "gml", model);
                if (globalMoleculeLimit < 0) {
                    throw std::runtime_error(
                        "NFsim 'gml' requires a non-negative integer or auto");
                }
            }
        } else if (legacyParam.globalMoleculeLimit.has_value()) {
            globalMoleculeLimit = *legacyParam.globalMoleculeLimit;
        }
        const bool explicitTraversalLimit =
            !utlText.empty() || legacyParam.traversalLimit.has_value();
        const int requestedTraversalLimit = utlText.empty()
            ? legacyParam.traversalLimit.value_or(3)
            : parseLegacyNfInt(utlText, "utl", model);
        if (explicitTraversalLimit && requestedTraversalLimit < 0) {
            throw std::runtime_error("NFsim 'utl' must be a non-negative integer");
        }
        long parsedNSteps = 0;
        if (!hasRnf && sampleTimes.empty()) {
            parsedNSteps = parseBoundedInt<long>(
                nSteps, model, 1L, static_cast<long>(kMaxSimSteps), "n_steps");
        }
        // Let the adapter calculate its recommendation for the compatibility
        // path, then apply the action's explicit/native default below.  The
        // direct builder uses this value as an output accumulator.
        int suggestedTraversalLimit = -1;
        if (legacyParam.disableMolecularity && legacyParam.explicitlyStrictMolecularity)
            throw std::runtime_error("NFsim -no-bscb cannot be combined with -cb or -bscb");
        // When complex=>0 (and neither -cb nor -bscb was explicitly requested),
        // disable same-complex binding checks to match BNG2.pl omitting -cb and
        // avoid comparing unassigned (-1 == -1) complex IDs.
        const bool blockSameComplexBinding =
            !legacyParam.disableMolecularity &&
            (useComplex || legacyParam.explicitlyStrictMolecularity);
        const bool complexConstruction = useComplex || blockSameComplexBinding;
        const std::string effectiveSeedText = !seedText.empty()
            ? seedText
            : (legacyParam.seed.has_value() ? std::to_string(*legacyParam.seed) : "");

        if (verbose) {
            std::cerr << "[bng_cpp] Running NFSim in-process from AST model\n";
        }

        std::lock_guard<std::recursive_mutex> nfLock(bng::actions::nfsimGlobalMutex());
        NfCoreSystemPtr nfSystem;
        if (resuming) {
            if (equilibration != 0.0 || explicitTraversalLimit || !gmlText.empty() ||
                !legacyParamText.empty() || action.arguments.count("complex") ||
                action.arguments.count("nocslf") || action.arguments.count("pcg") ||
                action.arguments.count("notf") || action.arguments.count("print_functions") ||
                action.arguments.count("binary_output")) {
                throw std::runtime_error("Hybrid NFcore continuation retains the first stage's runtime options");
            }
            nfSystem = std::move(hybridStage);
            NFinput::refreshSystemParameters(*nfSystem, model);
        } else {
            hybridStage.reset();
            // Action commands can edit the generated network before an NFsim
            // action.  Keep those current seed amounts as an adapter-local
            // override so the original AST seed expressions remain unchanged for
            // resetConcentrations and later network generation.
            std::unique_ptr<ast::Model> reseededModel;
            ast::Model* effectiveNfModel = &model;
            NFinput::SeedAmountOverrides seedAmountOverrides;
            const bool baseModelUsesUnits = bng::compile::featuresUsed(model).contains(
                bng::compile::Feature::Units);
            if (nfSpeciesState.has_value()) {
                reseededModel = buildModelWithSeedSpecies(model, *nfSpeciesState);
                effectiveNfModel = reseededModel.get();
            } else if (network.has_value()) {
                if (!baseModelUsesUnits && hasNetworkConcentrationOverrides() &&
                    networkHasNonSeedPopulation(*network)) {
                    reseededModel = buildModelWithSeedSpecies(
                        model, networkToNfSeedEntries(*network));
                    effectiveNfModel = reseededModel.get();
                } else {
                    for (std::size_t index = 0; index < network->species.size(); ++index) {
                        const auto& species = network->species.get(index);
                        const auto pattern = species.getSpeciesGraph().toString();
                        if (species.getCompartment().empty()) {
                            seedAmountOverrides[pattern] = species.getAmount();
                        } else {
                            const auto& compartment = species.getCompartment();
                            seedAmountOverrides["@" + compartment + "::" + pattern] =
                                species.getAmount();
                            seedAmountOverrides["@" + compartment + ":" + pattern] =
                                species.getAmount();
                        }
                    }
                }
            }

            // Direct construction is the default. Population reaction transforms
            // are not yet directly constructible, so population models use the
            // NFcore XML reader that preserves its established count semantics.
            validateTfunInputPaths(
                *effectiveNfModel, state.inputRootBaseDir, inputSourcePath,
                state.inputReadPolicy);
            std::string directUnavailableReason;
            bool directSemanticsUnsupported = false;
            const bool modelUsesUnits = bng::compile::featuresUsed(*effectiveNfModel).contains(
                bng::compile::Feature::Units);
            nfSystem.reset(NFinput::buildSystemFromAstWithSeedOverrides(
                *effectiveNfModel,
                complexConstruction,
                blockSameComplexBinding,
                globalMoleculeLimit,
                nfVerbose,
                suggestedTraversalLimit,
                inputSourcePath,
                seedAmountOverrides,
                &directUnavailableReason,
                &directSemanticsUnsupported));

            if (!nfSystem) {
                const std::string because =
                    directUnavailableReason.empty()
                        ? std::string()
                        : ": " + directUnavailableReason;
                if (directSemanticsUnsupported) {
                    throw std::runtime_error(
                        "NFsim cannot preserve the requested reaction-rate semantics" +
                        because);
                }
                if (std::getenv("BNG_NFSIM_REQUIRE_DIRECT") != nullptr) {
                    throw std::runtime_error(
                        "NFsim direct AST initialization required but unavailable" +
                        because);
                }
                if (std::getenv("BNG_NFSIM_ALLOW_XML_FALLBACK") == nullptr &&
                    !modelUsesPopulationTypes) {
                    throw std::runtime_error(
                        "NFsim direct AST initialization unavailable" + because +
                        "; XML fallback disabled for this model "
                        "(set BNG_NFSIM_ALLOW_XML_FALLBACK=1 to opt in)");
                }
                if (modelUsesUnits) {
                    throw std::runtime_error(
                        "NFsim XML fallback cannot preserve physical units; refusing model");
                }
                if (verbose) {
                    std::cerr << "[bng_cpp] AST adapter declined (" << directUnavailableReason
                              << "); using in-memory XML fallback...\n";
                }
                nfSystem.reset(NFinput::initializeFromModel(
                    effectiveNfModel,
                    blockSameComplexBinding,
                    globalMoleculeLimit,
                    nfVerbose,
                    suggestedTraversalLimit,
                    complexConstruction));
            }

            if (!nfSystem) {
                if (modelUsesUnits) {
                    throw std::runtime_error(
                        "NFsim on-disk XML fallback cannot preserve physical units; refusing model");
                }
                if (verbose) {
                    std::cerr << "[bng_cpp] In-memory XML fallback failed; writing XML fallback...\n";
                }
                const auto xmlContent = io::XmlWriter::write(
                    *effectiveNfModel,
                    (!nfSpeciesState.has_value() && network.has_value()) ? &(*network) : nullptr,
                    /*retainRateExpressions=*/true);
                std::ofstream xmlOut(xmlPath);
                if (!xmlOut) {
                    throw std::runtime_error("Failed to write XML for NFSim: " + xmlPath.string());
                }
                xmlOut << xmlContent;
                if (!xmlOut) {
                    throw std::runtime_error("Failed to write XML for NFSim: " + xmlPath.string());
                }
                nfSystem.reset(NFinput::initializeFromXML(
                    xmlPath.string(), blockSameComplexBinding, globalMoleculeLimit, nfVerbose,
                    suggestedTraversalLimit, evalCSLF, connectivityFlag, true, complexConstruction));
            }

            if (!nfSystem) {
                throw std::runtime_error("NFSim: Failed to initialize system: " + prefix);
            }

            // The legacy initializer applies these switches while reading XML.
            // Apply the same runtime policy to a directly-built System.
            nfSystem->setEvaluateComplexScopedLocalFunctions(evalCSLF);
            nfSystem->useConnectivityFlag(connectivityFlag);
            // Register clock-comparison breakpoints from model functions/rules so
            // NFcore's inhomogeneous hazard quadrature never steps over finite pulses.
            {
                const auto evalConstExpr = [&](const ast::Expression& e, double& out) -> bool {
                    try {
                        const double v = e.evaluate(
                            [&](const std::string& dep) {
                                return model.getParameters().evaluate(dep, 0.0);
                            },
                            0.0);
                        if (std::isfinite(v)) {
                            out = v;
                            return true;
                        }
                    } catch (...) {
                    }
                    return false;
                };
                const auto isClockExpr = [](const ast::Expression& e) -> bool {
                    if (e.kind() == ast::ExpressionKind::Identifier) {
                        const std::string n = lowercase(e.name());
                        return n == "time" || n == "t";
                    }
                    if (e.kind() == ast::ExpressionKind::Function && e.args().empty()) {
                        return lowercase(e.name()) == "time";
                    }
                    return false;
                };
                std::function<bool(const ast::Expression&, double&, double&)> extractAffineClock;
                extractAffineClock = [&](const ast::Expression& e, double& slope, double& intercept) -> bool {
                    if (isClockExpr(e)) {
                        slope = 1.0;
                        intercept = 0.0;
                        return true;
                    }
                    if (e.kind() == ast::ExpressionKind::Unary && e.args().size() == 1) {
                        double s = 0.0, b = 0.0;
                        if (!extractAffineClock(e.args()[0], s, b)) return false;
                        if (e.name() == "-") {
                            slope = -s;
                            intercept = -b;
                            return true;
                        }
                        if (e.name() == "+") {
                            slope = s;
                            intercept = b;
                            return true;
                        }
                        return false;
                    }
                    if (e.kind() == ast::ExpressionKind::Binary && e.args().size() == 2) {
                        double s1 = 0.0, b1 = 0.0, s2 = 0.0, b2 = 0.0;
                        if (!extractAffineClock(e.args()[0], s1, b1) ||
                            !extractAffineClock(e.args()[1], s2, b2)) {
                            return false;
                        }
                        const auto& op = e.name();
                        if (op == "+") { slope = s1 + s2; intercept = b1 + b2; return true; }
                        if (op == "-") { slope = s1 - s2; intercept = b1 - b2; return true; }
                        if (op == "*") {
                            if (s1 == 0.0) { slope = b1 * s2; intercept = b1 * b2; return true; }
                            if (s2 == 0.0) { slope = s1 * b2; intercept = b1 * b2; return true; }
                        }
                        if (op == "/" && s2 == 0.0 && b2 != 0.0) {
                            slope = s1 / b2;
                            intercept = b1 / b2;
                            return true;
                        }
                        return false;
                    }
                    double c = 0.0;
                    if (evalConstExpr(e, c)) {
                        slope = 0.0;
                        intercept = c;
                        return true;
                    }
                    return false;
                };
                std::function<void(const ast::Expression&)> scanBreakpoints;
                scanBreakpoints = [&](const ast::Expression& e) {
                    if (e.kind() == ast::ExpressionKind::Binary && e.args().size() == 2) {
                        const auto& op = e.name();
                        if (op == "<" || op == "<=" || op == ">" || op == ">=" ||
                            op == "==" || op == "!=" || op == "~=") {
                            const auto trySurface = [&](const ast::Expression& lhs, const ast::Expression& rhs) {
                                const auto diff = ast::Expression::binary("-", lhs, rhs);
                                double slope = 0.0, intercept = 0.0;
                                if (extractAffineClock(diff, slope, intercept) && slope != 0.0) {
                                    const double knot = -intercept / slope;
                                    if (std::isfinite(knot)) {
                                        nfSystem->addTimeBreakpoint(knot);
                                    }
                                }
                            };
                            const auto& lhs = e.args()[0];
                            const auto& rhs = e.args()[1];
                            const std::string lhsL = lhs.kind() == ast::ExpressionKind::Function ? lowercase(lhs.name()) : "";
                            const std::string rhsL = rhs.kind() == ast::ExpressionKind::Function ? lowercase(rhs.name()) : "";
                            if ((lhsL == "min" || lhsL == "max") && !lhs.args().empty()) {
                                for (const auto& arg : lhs.args()) trySurface(arg, rhs);
                            } else if ((rhsL == "min" || rhsL == "max") && !rhs.args().empty()) {
                                for (const auto& arg : rhs.args()) trySurface(lhs, arg);
                            } else {
                                trySurface(lhs, rhs);
                            }
                        }
                    }
                    for (const auto& child : e.args()) {
                        scanBreakpoints(child);
                    }
                };
                for (const auto& fn : model.getFunctions()) {
                    scanBreakpoints(fn.getExpression());
                }
                for (const auto& rule : model.getReactionRules()) {
                    for (const auto& rate : rule.getRates()) {
                        scanBreakpoints(rate);
                    }
                }
            }
            const int automaticTraversalLimit = nfSystem->needsWholeComplexTraversal()
                ? NFcore::ReactionClass::NO_LIMIT
                : std::max(3, suggestedTraversalLimit);
            const int effectiveTraversalLimit = explicitTraversalLimit
                ? requestedTraversalLimit
                : automaticTraversalLimit;
            nfSystem->setUniversalTraversalLimit(effectiveTraversalLimit);
            if (nfVerbose) {
                std::cerr << "[bng_cpp] Universal traversal limit = "
                          << effectiveTraversalLimit << "\n";
            }
            if (disableOnTheFly) {
                nfSystem->turnOff_OnTheFlyObs();
            }
            if (outputFunctions) {
                nfSystem->turnOnGlobalFuncOut();
            }
            if (binaryOutput) {
                nfSystem->setOutputToBinary();
            }
            const auto nfActionName = lowercase(action.name);
            const auto nfMethodArg = lowercase(stripQuotes(trim(readArgument(action, "method", ""))));
            const bool useRuleMonkey =
                nfActionName == "simulate_rm" ||
                nfMethodArg == "rm" ||
                nfMethodArg == "rulemonkey" ||
                legacyParam.useRuleMonkey;
            if (useRuleMonkey) {
                for (auto* rxn : nfSystem->getAllReactions()) {
                    rxn->setUseRuleMonkey(true);
                }
            }

            nfSystem->setCurrentTime(startTime);
        }
        if (!effectiveSeedText.empty()) {
            nfSystem->setCurrentTime(startTime);
            nfSystem->seedRNG(parseLegacyNfSeed(effectiveSeedText));
        }
        nfSystem->registerOutputFileLocation(gdatPath.string());
        if (!resuming) nfSystem->prepareForSimulation();
        if (!nfSystem->isOutputtingBinary()) {
            nfSystem->outputAllObservableNames();
        }
        if (equilibration > 0.0) {
            nfSystem->equilibrate(equilibration);
        }
        if (hasRnf) {
            if (!sampleTimes.empty()) {
                throw std::runtime_error(
                    "NFsim -rnf cannot be combined with sample_times");
            }
            NFinput::runRNFcommands(nfSystem.get(), rnfArgMap, rnfCommands, nfVerbose);
        } else if (sampleTimes.empty()) {
            nfSystem->sim(endTime - startTime, parsedNSteps, nfVerbose);
        } else {
            for (const double sampleTime : sampleTimes) {
                nfSystem->stepTo(sampleTime);
                nfSystem->outputAllObservableCounts(sampleTime);
                nfSystem->tryToDump();
            }
        }

        if (getFinalState) {
            const auto speciesPath = resolveConfinedOutputPath(
                sourcePath, prefix + ".species", "simulate_nf");
            nfSystem->saveSpecies(speciesPath.string());
            std::ifstream speciesIn(speciesPath);
            if (speciesIn) {
                std::ostringstream speciesBuf;
                speciesBuf << speciesIn.rdbuf();
                if (explicitGetFinalState) {
                    loadNfFinalSpeciesFromText(speciesBuf.str());
                } else {
                    nfStateModifiedByConcAction = false;
                }
            }
        } else {
            nfStateModifiedByConcAction = false;
        }

        if (verbose) {
            std::cerr << "[bng_cpp] NFSim completed. Output: " << gdatPath << "\n";
        }
        if (modelUsesPopulationTypes && getFinalState) hybridStage = std::move(nfSystem);
        nfnextStage.reset();
        nfnextTimeOffset = 0.0;
        lastSimulationEndTime = sampleTimes.empty() ? endTime : sampleTimes.back();
    };

    const auto runNfSimulation = [&](const ast::Action& action) {
        const auto actionName = lowercase(action.name);
        const auto methodArg = lowercase(stripQuotes(trim(readArgument(action, "method", ""))));
        const auto engineArg = lowercase(stripQuotes(trim(readArgument(action, "engine", ""))));
        const auto backendArg = lowercase(stripQuotes(trim(readArgument(action, "backend", ""))));

        const auto normalizeNfEngine = [](const std::string& raw, const std::string& key) -> std::string {
            if (raw.empty()) return {};
            if (raw == "nfnext") return "nfnext";
            if (raw == "nfcore" || raw == "nfsim") return "nfcore";
            if (raw == "nfcore2") {
                throw std::runtime_error(
                    key + "='nfcore2' is an unpromoted prototype engine; "
                    "use 'nfcore' for NFcore or 'nf'/'nfnext' for NFnext");
            }
            throw std::runtime_error(
                "Unsupported network-free " + key + "='" + raw +
                "'; expected 'nfnext' or 'nfcore'");
        };

        std::string explicitEngine;
        if (methodArg == "nfnext" || methodArg == "nfcore" || methodArg == "nfcore2") {
            explicitEngine = normalizeNfEngine(methodArg, "method");
        }
        if (!engineArg.empty()) {
            const auto selected = normalizeNfEngine(engineArg, "engine");
            if (!explicitEngine.empty() && explicitEngine != selected) {
                throw std::runtime_error(
                    "Conflicting network-free engine selections: method='" +
                    methodArg + "' vs engine='" + engineArg + "'");
            }
            explicitEngine = selected;
        }
        if (!backendArg.empty()) {
            const auto selected = normalizeNfEngine(backendArg, "backend");
            if (!explicitEngine.empty() && explicitEngine != selected) {
                throw std::runtime_error(
                    "Conflicting network-free engine selections: '" +
                    explicitEngine + "' vs backend='" + backendArg + "'");
            }
            explicitEngine = selected;
        }

        if (explicitEngine == "nfnext") {
            runNfnextSimulation(action);
            return;
        }
        if (explicitEngine == "nfcore") {
            runNfCoreSimulation(action);
            return;
        }

        // Legacy `simulate_nf` and RuleMonkey (`simulate_rm` / `method=>"rm"` /
        // `method=>"rulemonkey"`) route directly to NFcore so existing BNG2/NFsim
        // action scripts and RuleMonkey 3.x mode execute natively in-process.
        if (actionName == "simulate_nf" || actionName == "simulate_rm" ||
            methodArg == "rm" || methodArg == "rulemonkey") {
            runNfCoreSimulation(action);
            return;
        }

        // Unqualified `simulate({method=>"nf", ...})`: route to NFnext when
        // no NFcore-only control, NFsim env override, hybrid stage, or network
        // concentration override requires NFcore, and the compiled model lowers
        // cleanly to NFnext. Otherwise route to NFcore.
        const bool hasNfcoreOnlyControl = [&]() {
            if (std::getenv("BNG_NFSIM_FORCE_XML") != nullptr ||
                std::getenv("BNG_NFSIM_REQUIRE_DIRECT") != nullptr ||
                std::getenv("BNG_NFSIM_ALLOW_XML_FALLBACK") != nullptr) {
                return true;
            }
            if (hybridStage != nullptr || network.has_value()) return true;
            const bool modelUsesPopulationTypes = std::any_of(
                model.getMoleculeTypes().begin(), model.getMoleculeTypes().end(),
                [](const ast::MoleculeType& type) { return type.isPopulation(); });
            if (modelUsesPopulationTypes) return true;
            for (const char* opt :
                 {"param", "utl", "equil", "gml", "nocslf", "pcg", "notf",
                  "print_functions", "binary_output", "complex", "nfsim_exec"}) {
                const auto val = stripQuotes(trim(readArgument(action, opt, "")));
                if (!val.empty()) return true;
            }
            return false;
        }();

        if (!hasNfcoreOnlyControl && !model.getEventFormatVersion().has_value()) {
            const bng::compile::CompiledModel compiled(model);
            if (compiled.valid()) {
                const auto lowered = nfnext::lowerFromBioNetGen(compiled);
                if (lowered.ok()) {
                    // Check for un-lowered population maps or other lowering gaps
                    // before dispatching; only fall back to NFcore when NFnext
                    // declines model support, never on bad user options.
                    bool hasUnsupportedPopulationMap = false;
                    if (!compiled.populationMaps().empty()) {
                        std::set<std::string> loweredMaps;
                        for (const auto& r : lowered.model.expanded_rules) {
                            const auto it = r.annotations.find("bng.population_map_index");
                            if (it != r.annotations.end()) loweredMaps.insert(it->second);
                        }
                        for (const auto& pm : compiled.populationMaps()) {
                            if (!loweredMaps.count(std::to_string(pm.index))) {
                                hasUnsupportedPopulationMap = true;
                                break;
                            }
                        }
                    }
                    bool hasDelay = false;
                    for (const auto& r : compiled.rules()) {
                        if (r.delayExpression() || r.resolvedDelayExpression()) {
                            hasDelay = true;
                            break;
                        }
                    }
                    if (!hasUnsupportedPopulationMap && !hasDelay) {
                        runNfnextSimulation(action);
                        return;
                    }
                }
            }
        }
        runNfCoreSimulation(action);
    };

    const auto applySetOrAddConcentration = [&](bool isSet,
                                                const std::string& target,
                                                const std::string& valueText,
                                                const std::optional<double>& compiledStaticValue,
                                                const char* errorPrefix,
                                                bool nextActionIsNetworkFree = false) {
        if (!network.has_value() && !nfSpeciesState.has_value() && nfnextStage == nullptr) {
            auto seedEntries = buildNfSeedEntriesFromModel();
            if (nextActionIsNetworkFree ||
                findNfSeedIndex(seedEntries, target, model).has_value()) {
                nfSpeciesState = std::move(seedEntries);
                state.pendingPreNetworkConcOverrides = true;
            }
        }
        if (nfSpeciesState.has_value() || nfnextStage != nullptr) {
            if (!nfSpeciesState.has_value() && nfnextStage != nullptr) {
                nfSpeciesState = parseSpeciesTextToNfEntries(
                    nfnext::formatFinalSpecies(*nfnextStage), model);
            }
            const auto symbolicExpr = isSet
                ? tryParseParameterExpression(valueText, model)
                : std::nullopt;
            const double value = (!symbolicExpr.has_value() && compiledStaticValue.has_value())
                ? *compiledStaticValue
                : parseScalarValue(valueText, model);
            if (const auto idx = findNfSeedIndex(*nfSpeciesState, target, model);
                idx.has_value()) {
                if (isSet) {
                    (*nfSpeciesState)[*idx].amount = value;
                    (*nfSpeciesState)[*idx].symbolicAmount = symbolicExpr;
                    (*nfSpeciesState)[*idx].modifiedByConcAction = true;
                } else {
                    auto& entry = (*nfSpeciesState)[*idx];
                    if (entry.symbolicAmount.has_value()) {
                        entry.amount = entry.symbolicAmount->evaluate(
                            [&model](const std::string& name) {
                                return model.getParameters().evaluate(name);
                            });
                        entry.symbolicAmount.reset();
                    }
                    entry.amount += value;
                    entry.modifiedByConcAction = true;
                }
            } else {
                // Only accept an unseen species in NF mode when every molecule
                // type in the pattern is already declared in the model.
                bool allDeclared = !model.getMoleculeTypes().empty();
                std::string checkPat = stripQuotes(trim(target));
                if (!checkPat.empty() && checkPat.front() == '@') {
                    const auto colon = checkPat.find(':');
                    if (colon != std::string::npos) {
                        checkPat.erase(0, (colon + 1 < checkPat.size() && checkPat[colon + 1] == ':')
                                              ? colon + 2
                                              : colon + 1);
                    }
                }
                if (!checkPat.empty() && checkPat.front() == '$') {
                    checkPat.erase(checkPat.begin());
                }
                if (allDeclared && !checkPat.empty()) {
                    std::istringstream parts(checkPat);
                    std::string seg;
                    while (std::getline(parts, seg, '.')) {
                        const auto lparen = seg.find('(');
                        const auto atPos = seg.find('@');
                        const auto endPos = std::min(lparen, atPos);
                        const std::string molName = trim(
                            endPos == std::string::npos ? seg : seg.substr(0, endPos));
                        if (molName.empty() || model.findMoleculeType(molName) == nullptr) {
                            allDeclared = false;
                            break;
                        }
                    }
                } else {
                    allDeclared = false;
                }
                if (allDeclared) {
                    if (const auto parsed = tryParseTargetSpeciesGraph(target, model);
                        parsed.has_value()) {
                        nfSpeciesState->push_back(NfSeedEntry{
                            parsed->cleanPattern,
                            parsed->compartment,
                            parsed->explicitConstant,
                            value,
                            isSet ? symbolicExpr : std::nullopt,
                            true});
                    } else {
                        throw std::runtime_error(
                            std::string(errorPrefix) + stripQuotes(target));
                    }
                } else {
                    throw std::runtime_error(
                        std::string(errorPrefix) + stripQuotes(target));
                }
            }
            nfStateModifiedByConcAction = true;
            if (network.has_value()) {
                if (const auto found = findSpeciesIndex(*network, target, model);
                    found.has_value()) {
                    if (activeNumericOverrides.size() < network->species.size()) {
                        activeNumericOverrides.resize(network->species.size(), false);
                    }
                    if (isSet) {
                        network->species.get(*found).setAmount(value);
                        if (symbolicExpr.has_value()) {
                            activeConcExpressions[*found] = *symbolicExpr;
                            activeNumericOverrides[*found] = false;
                        } else {
                            activeConcExpressions.erase(*found);
                            activeNumericOverrides[*found] = true;
                        }
                    } else {
                        network->species.get(*found).setAmount(
                            network->species.get(*found).getAmount() + value);
                        activeConcExpressions.erase(*found);
                        activeNumericOverrides[*found] = true;
                    }
                }
            }
            return;
        }

        if (!network.has_value()) {
            resetNfStages();
            ensureNetwork();
        } else {
            resetNfStages();
        }
        const auto found = findSpeciesIndex(*network, target, model);
        if (!found.has_value()) {
            throw std::runtime_error(std::string(errorPrefix) + stripQuotes(target));
        }
        const auto symbolicExpr = isSet
            ? tryParseParameterExpression(valueText, model)
            : std::nullopt;
        const double value = (!symbolicExpr.has_value() && compiledStaticValue.has_value())
            ? *compiledStaticValue
            : parseScalarValue(valueText, model);
        if (activeNumericOverrides.size() < network->species.size()) {
            activeNumericOverrides.resize(network->species.size(), false);
        }
        if (isSet) {
            network->species.get(*found).setAmount(value);
            if (symbolicExpr.has_value()) {
                activeConcExpressions[*found] = *symbolicExpr;
                activeNumericOverrides[*found] = false;
            } else {
                activeConcExpressions.erase(*found);
                activeNumericOverrides[*found] = true;
            }
        } else {
            network->species.get(*found).setAmount(
                network->species.get(*found).getAmount() + value);
            activeConcExpressions.erase(*found);
            activeNumericOverrides[*found] = true;
        }
    };

    const auto resetParametersByLabel = [&](const std::string& label,
                                            const std::filesystem::path& genPath) {
        const auto found = savedParameters.find(label);
        if (found == savedParameters.end()) {
            throw std::runtime_error("resetParameters label not found: " + label);
        }
        for (const auto& param : found->second) {
            replaceParameter(param);
        }
        evaluateParametersAndRefresh();
        if (network.has_value()) {
            auto savedSession = network->snapshotSimulationSession();
            for (const auto& param : found->second) {
                savedSession.eventParameterValues.erase(param.getName());
            }
            network->replaceSimulationSession(std::move(savedSession));
        }
        refreshNetworkForParameterChange(genPath, /*preserveCurrentAmounts=*/true);
    };

    // Execute protocol actions through the same stateful dispatcher used by
    // the standalone simulate_protocol action.  Parameter scans need a
    // per-point prefix, so keeping this as one helper prevents protocol
    // scans from silently taking a different simulation path.
    const auto runProtocol = [&](const std::optional<std::filesystem::path>& prefixOverride) {
        const auto& protocol = model.getSimulationProtocol();
        if (protocol.empty()) {
            throw std::runtime_error("simulate_protocol requires a non-empty protocol block");
        }

        resetNfStages();
        std::size_t compiledActionIndex = model.getActions().size();
        for (std::size_t protoIdx = 0; protoIdx < protocol.size(); ++protoIdx) {
            if (state.mem.quitRequested || state.mem.truncated) return;
            const auto& protoAction = protocol[protoIdx];
            const auto actionIndex = compiledActionIndex++;
            const auto* compiledSimulationOptions = simulationOptionsAt(actionIndex);
            const auto rawProtoName = lowercase(protoAction.name);
            const auto protoName = rawProtoName == "simulate_ps" ? std::string("simulate_pla") : rawProtoName;
            const auto impliedProtocolEnd = [&](const ast::Action& act) -> std::optional<double> {
                const auto tEndRaw = stripQuotes(readArgument(act, "t_end", ""));
                if (!tEndRaw.empty()) {
                    return parseScalarValue(tEndRaw, model);
                }
                const auto sampleTimesRaw = readArgument(act, "sample_times", "");
                if (!trim(stripQuotes(sampleTimesRaw)).empty()) {
                    const auto sampleTimes = parseSampleTimes(sampleTimesRaw, model);
                    if (!sampleTimes.empty()) {
                        return sampleTimes.back();
                    }
                }
                return std::nullopt;
            };
            if (protoName == "simulate_nf" || protoName == "simulate_rm" ||
                (protoName == "simulate" &&
                 isNetworkFreeMethod(resolveSimulationMethod(protoAction)))) {
                ast::Action actualAction = protoAction;
                if (prefixOverride.has_value()) {
                    actualAction.arguments["prefix"] = prefixOverride->string();
                    actualAction.arguments.erase("suffix");
                }
                const auto stageMethod = resolveSimulationMethod(actualAction);
                const auto stageEngine = lowercase(stripQuotes(trim(readArgument(
                    actualAction, "engine", readArgument(actualAction, "backend", "")))));
                const bool explicitNfcoreStage =
                    protoName == "simulate_nf" || stageMethod == "nfcore" ||
                    stageEngine == "nfcore" || stageEngine == "nfsim";
                if (actualAction.arguments.find("continue") == actualAction.arguments.end() &&
                    actualAction.arguments.find("t_start") == actualAction.arguments.end()) {
                    if (hybridStage != nullptr) {
                        if (const auto impliedEnd = impliedProtocolEnd(actualAction);
                            impliedEnd.has_value() && *impliedEnd > hybridStage->getCurrentTime()) {
                            actualAction.arguments["continue"] = "1";
                        }
                    } else if (!explicitNfcoreStage && nfnextStage != nullptr &&
                               lastSimulationEndTime.has_value()) {
                        if (const auto impliedEnd = impliedProtocolEnd(actualAction);
                            impliedEnd.has_value() && *impliedEnd > *lastSimulationEndTime) {
                            actualAction.arguments["continue"] = "1";
                        }
                    }
                }
                capturePreFirstSimSnapshot();
                runNfSimulation(actualAction);
                continue;
            }

            if (protoName == "simulate" || protoName == "simulate_ode" ||
                protoName == "simulate_ssa" || protoName == "simulate_pla" ||
                protoName == "simulate_psa") {
                ast::Action actualAction = protoAction;
                if (protoName == "simulate_pla" || protoName == "simulate_psa") {
                    actualAction.arguments["method"] =
                        protoName == "simulate_pla" ? "pla" : "psa";
                }
                if (!loadExplicitNetfileIfSpecified(actualAction)) {
                    ensureNetwork();
                }
                resetNfStages();
                if (prefixOverride.has_value()) {
                    actualAction.arguments["prefix"] = prefixOverride->string();
                    actualAction.arguments.erase("suffix");
                }
                if (!lastSimulationState.empty() && lastSimulationEndTime.has_value() &&
                    actualAction.arguments.find("continue") == actualAction.arguments.end() &&
                    actualAction.arguments.find("t_start") == actualAction.arguments.end()) {
                    if (const auto impliedEnd = impliedProtocolEnd(actualAction);
                        impliedEnd.has_value() && *impliedEnd > *lastSimulationEndTime) {
                        actualAction.arguments["continue"] = "1";
                    }
                }
                capturePreFirstSimSnapshot();
                const bool phaseTruncated = runSimulation(
                    model, actualAction, sourcePath, inputSourcePath,
                    state.inputRootBaseDir, state.inputReadPolicy,
                    state.mem, verbose, compiledSimulationOptions);
                markPostSimulationConcentrations();
                if (phaseTruncated) {
                    state.mem.truncated = true;
                    return;
                }
                continue;
            }

            if (protoName == "setparameter") {
                const auto* options = setParameterOptionsAt(actionIndex);
                std::string target = (options != nullptr && !options->target.empty())
                    ? options->target
                    : stripQuotes(readArgument(protoAction, "target", ""));
                const auto valueText = readArgument(protoAction, "value", "");
                if (target.empty() || trim(valueText).empty()) {
                    throw std::runtime_error(
                        "setParameter in a protocol requires target and value");
                }
                if (!model.getParameters().contains(target)) {
                    throw std::runtime_error("setParameter: unknown parameter: " + target);
                }
                setParameterValue(actionIndex, target, valueText);
                if (network.has_value()) {
                    auto savedSession = network->snapshotSimulationSession();
                    savedSession.eventParameterValues.erase(target);
                    network->replaceSimulationSession(std::move(savedSession));
                }
                const auto genPath = prefixOverride.has_value()
                    ? std::filesystem::path{}
                    : implicitNetworkPath();
                refreshNetworkForParameterChange(genPath, /*preserveCurrentAmounts=*/true);
                continue;
            }

            if (protoName == "setvolume") {
                const auto* options = setVolumeOptionsAt(actionIndex);
                std::string target = (options != nullptr && !options->target.empty())
                    ? options->target
                    : stripQuotes(readArgument(protoAction, "target", ""));
                const auto valueText = readArgument(protoAction, "value", "");
                if (target.empty()) {
                    throw std::runtime_error(
                        "setVolume in a protocol requires a 'target' compartment name");
                }
                double value = 0.0;
                if (!trim(valueText).empty()) {
                    value = parseScalarValue(valueText, model);
                } else if (options != nullptr && options->staticVolume.has_value()) {
                    value = *options->staticVolume;
                } else {
                    throw std::runtime_error(
                        "setVolume in a protocol requires a volume value");
                }
                if (!std::isfinite(value) || value <= 0.0) {
                    throw std::runtime_error(
                        "setVolume requires a finite positive volume value");
                }
                bool found = false;
                for (auto& comp : model.getCompartments()) {
                    if (comp.getName() == target) {
                        comp.setVolume(value);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    throw std::runtime_error("setVolume: compartment not found: " + target);
                }
                generator.refreshCompiledModel(model);
                const auto genPath = prefixOverride.has_value()
                    ? std::filesystem::path{}
                    : implicitNetworkPath();
                refreshNetworkForParameterChange(genPath, /*preserveCurrentAmounts=*/true);
                continue;
            }

            if (protoName == "setconcentration" || protoName == "addconcentration" ||
                protoName == "add_concentration") {
                const auto* setOpt = setConcentrationOptionsAt(actionIndex);
                const auto* addOpt = addConcentrationOptionsAt(actionIndex);
                std::string target;
                if (setOpt != nullptr && !setOpt->target.empty()) {
                    target = setOpt->target;
                } else if (addOpt != nullptr && !addOpt->target.empty()) {
                    target = addOpt->target;
                } else {
                    target = readArgument(protoAction, "target", "");
                }
                const auto valueText = readArgument(protoAction, "value", "");
                if (trim(target).empty() || trim(valueText).empty()) {
                    throw std::runtime_error(
                        protoName == "setconcentration"
                            ? "setConcentration in a protocol requires target and value"
                            : "addConcentration in a protocol requires target and value");
                }
                std::optional<double> staticVal;
                if (setOpt != nullptr && setOpt->staticValue.has_value()) {
                    staticVal = *setOpt->staticValue;
                } else if (addOpt != nullptr && addOpt->staticValue.has_value()) {
                    staticVal = *addOpt->staticValue;
                }
                applySetOrAddConcentration(
                    protoName == "setconcentration",
                    target,
                    valueText,
                    staticVal,
                    "Protocol concentration target species not found: ");
                continue;
            }

            if (protoName == "saveparameters" || protoName == "save_parameters") {
                const auto* options = saveParametersOptionsAt(actionIndex);
                const auto label = options != nullptr
                    ? options->label
                    : stripQuotes(readArgument(protoAction, "value", "default"));
                savedParameters[label] = model.getParameters().all();
                continue;
            }

            if (protoName == "resetparameters" || protoName == "reset_parameters") {
                const auto* options = resetParametersOptionsAt(actionIndex);
                const auto label = options != nullptr
                    ? options->label
                    : stripQuotes(readArgument(protoAction, "value", "default"));
                const auto genPath = prefixOverride.has_value()
                    ? std::filesystem::path{}
                    : implicitNetworkPath();
                resetParametersByLabel(label, genPath);
                continue;
            }

            if (protoName == "saveconcentrations" || protoName == "save_concentrations") {
                const auto* options = saveConcentrationsOptionsAt(actionIndex);
                const auto label = options != nullptr
                    ? options->label
                    : stripQuotes(readArgument(protoAction, "value", "default"));
                saveConcentrationsByLabel(label);
                continue;
            }

            if (protoName == "resetconcentrations" || protoName == "reset_concentrations") {
                const auto* options = resetConcentrationsOptionsAt(actionIndex);
                const auto label = options != nullptr
                    ? options->label
                    : stripQuotes(readArgument(protoAction, "value", "default"));
                resetConcentrationsByLabel(label, /*throwOnSeedEvalError=*/true);
                continue;
            }

            throw std::runtime_error(
                "Unsupported action in protocol: " + protoAction.name);
        }
    };

    const auto hasUpcomingNetworkFreeAction =
        [](const std::vector<ast::Action>& list, std::size_t startIdx) -> bool {
            for (std::size_t idx = startIdx; idx < list.size(); ++idx) {
                const auto name = lowercase(list[idx].name);
                if (name == "simulate_nf" || name == "simulate_rm") {
                    return true;
                }
                if (name == "simulate") {
                    return isNetworkFreeMethod(resolveSimulationMethod(list[idx]));
                }
                if (name == "generate_network" || name == "simulate_ode" ||
                    name == "simulate_ssa" || name == "simulate_pla" ||
                    name == "simulate_psa" || name == "simulate_ps") {
                    return false;
                }
            }
            return false;
        };

    const std::vector<ast::Action> actionsToExecute = model.getActions();
    std::size_t compiledActionIndex = 0;
    for (std::size_t loopIdx = 0; loopIdx < actionsToExecute.size(); ++loopIdx) {
        if (state.mem.quitRequested || state.mem.truncated) {
            return;
        }
        const auto& action = actionsToExecute[loopIdx];
        const auto actionIndex = compiledActionIndex++;
        const auto* compiledSimulationOptions = simulationOptionsAt(actionIndex);
        // Normalize action name to lowercase for case-insensitive matching
        std::string actionName = lowercase(action.name);

        // BNG2 exposes readNetwork and readModel as aliases for readFile.
        // Normalize here too so programmatically constructed actions get the
        // same semantics as parsed BNGL sources.
        if (actionName == "readnetwork" || actionName == "readmodel" || actionName == "readsbml") {
            actionName = "readfile";
        }
        if (actionName == "simulate_ps") {
            actionName = "simulate_pla";
        }

        if (actionName == "readfile") {
            resetNfStages();
            auto filepath = stripQuotes(readArgument(action, "file", ""));
            if (filepath.empty()) {
                filepath = stripQuotes(readArgument(action, "target",
                    stripQuotes(readArgument(action, "value", ""))));
            }
            if (filepath.empty()) {
                throw std::runtime_error("readFile requires 'file' argument");
            }
            const auto basenameArg = stripQuotes(readArgument(action, "basename", ""));
            if (!basenameArg.empty()) {
                model.setModelName(basenameArg);
            }

            const auto path = resolveConfinedInputPath(
                state.inputRootBaseDir, inputSourcePath, filepath,
                "readFile", state.inputReadPolicy);

            const auto extension = lowercase(path.extension().string());
            if (extension == ".net") {
                // Parse .net file
                auto parseResult = io::NetReader::parse(path);
                if (!parseResult.success) {
                    throw std::runtime_error("Failed to read .net file: " + parseResult.error);
                }

                // Merge parsed parameters (preserving symbolic expressions) into current model
                loadNetParameters(path, parseResult, replaceParameter);
                evaluateParametersAndRefresh();

                network = networkFromNetData(parseResult, model);
                loadedNetData = std::move(parseResult);
                loadedNetFromSbml = false;
                captureLoadedNetCompartmentVolumes();
                resetActiveConcentrationTracking(network->species.size());
                lastSimulationState.clear();
                lastSimulationEndTime.reset();

                if (verbose) {
                    std::cerr << "[bng_cpp] Read .net file: " << path << "\n";
                    std::cerr << "[bng_cpp]   Parameters: " << loadedNetData->parameters.size() << "\n";
                    std::cerr << "[bng_cpp]   Species: " << network->species.size() << "\n";
                    std::cerr << "[bng_cpp]   Reactions: " << network->reactions.size() << "\n";
                }
            } else if (extension == ".bngl") {
                const bool skipActions = parseBoolean(
                    readArgument(action, "skip_actions", "1"), true);
                const auto blocksText = trim(readArgument(action, "blocks", ""));
                std::set<std::string> requestedBlocks;
                if (!blocksText.empty()) {
                    for (const auto& block : parseQuotedStringList(blocksText, "blocks")) {
                        requestedBlocks.insert(normalizeBlockName(block));
                    }
                }
                auto includedModel = bng::parser::parseModelFromFile(path.string());
                const std::vector<ast::Action> includedActions = includedModel->getActions();
                const auto hasModelContent = [](const ast::Model& m) {
                    return m.getParameters().size() > 0 || !m.getCompartments().empty() ||
                           !m.getMoleculeTypes().empty() || !m.getSeedSpecies().empty() ||
                           !m.getObservables().empty() || !m.getReactionRules().empty() ||
                           !m.getFunctions().empty() || !m.getEnergyPatterns().empty() ||
                           !m.getBarrierPatterns().empty() || !m.getPopulationMaps().empty() ||
                           !m.getEvents().empty() || !m.getSimulationProtocol().empty();
                };
                if (!requestedBlocks.empty()) {
                    auto filtered = filterIncludedModelBlocks(*includedModel, requestedBlocks);
                    if (hasModelContent(*filtered)) {
                        mergeModelAndRefresh(*filtered);
                    }
                } else if (hasModelContent(*includedModel)) {
                    mergeModelAndRefresh(*includedModel);
                }
                if (verbose) {
                    std::cerr << "[bng_cpp] Read .bngl file: " << path << "\n";
                    std::cerr << "[bng_cpp]   Parameters: " << includedModel->getParameters().size() << "\n";
                    std::cerr << "[bng_cpp]   Molecule types: " << includedModel->getMoleculeTypes().size() << "\n";
                    std::cerr << "[bng_cpp]   Seed species: " << includedModel->getSeedSpecies().size() << "\n";
                    std::cerr << "[bng_cpp]   Observables: " << includedModel->getObservables().size() << "\n";
                    std::cerr << "[bng_cpp]   Reaction rules: " << includedModel->getReactionRules().size() << "\n";
                    std::cerr << "[bng_cpp]   Functions: " << includedModel->getFunctions().size() << "\n";
                }
                const bool actionsAllowedByBlocks =
                    requestedBlocks.empty() || requestedBlocks.count("actions") > 0;
                if (!skipActions && actionsAllowedByBlocks && !includedActions.empty()) {
                    static thread_local int readFileActionDepth = 0;
                    constexpr int kMaxReadFileActionDepth = 16;
                    if (readFileActionDepth >= kMaxReadFileActionDepth) {
                        throw std::runtime_error(
                            "readFile: maximum nested action execution depth exceeded");
                    }
                    struct ReadFileActionGuard {
                        ast::Model& targetModel;
                        std::vector<ast::Action> previousActions;
                        int& depth;
                        ~ReadFileActionGuard() {
                            targetModel.getActions() = std::move(previousActions);
                            --depth;
                        }
                    };
                    ++readFileActionDepth;
                    ReadFileActionGuard guard{
                        model, std::move(model.getActions()), readFileActionDepth};
                    model.getActions() = includedActions;
                    executeActionsWithState(model, path, verbose, state);
                    if (state.mem.quitRequested || state.mem.truncated) {
                        return;
                    }
                    generator = engine::NetworkGenerator(model);
                }
            } else if (extension == ".xml" || extension == ".sbml" || extension == ".omex") {
                const auto atomizeText = lowercase(
                    trim(stripQuotes(readArgument(action, "atomize", "0"))));
                const bool atomize = atomizeText == "1" || atomizeText == "true" ||
                    atomizeText == "yes" || atomizeText == "on";

                const auto loadAtomizedResult = [&](const bng::atomizer::AtomizerResult& atomRes,
                                                    const std::string& label) {
                    if (!atomRes.unsupported_packages.empty()) {
                        throw std::runtime_error(
                            "Failed to read " + label + " file: unsupported SBML package '" +
                            atomRes.unsupported_packages.front() + "'");
                    }
                    if (!atomRes.success) {
                        throw std::runtime_error(
                            "Failed to read " + label + " file: " + atomRes.error);
                    }
                    auto importedModel = bng::parser::parseModelSource(
                        atomRes.bngl, path.string());
                    if (!importedModel) {
                        throw std::runtime_error(
                            "Failed to parse generated BNGL from " + label + " file");
                    }
                    mergeModelAndRefresh(*importedModel);
                    if (!hasUpcomingNetworkFreeAction(actionsToExecute, loopIdx + 1)) {
                        ensureNetwork();
                    }
                    if (verbose) {
                        std::cerr << "[bng_cpp] Read " << label << " file via atomizer: " << path << "\n";
                        std::cerr << "[bng_cpp]   Parameters: " << model.getParameters().size() << "\n";
                        if (network.has_value()) {
                            std::cerr << "[bng_cpp]   Species: " << network->species.size() << "\n";
                            std::cerr << "[bng_cpp]   Reactions: " << network->reactions.size() << "\n";
                        }
                    }
                };

                if (extension == ".omex") {
                    std::ifstream binIn(path, std::ios::binary);
                    if (!binIn) {
                        throw std::runtime_error("Failed to open OMEX archive: " + path.string());
                    }
                    std::vector<uint8_t> archiveBytes(
                        (std::istreambuf_iterator<char>(binIn)),
                        std::istreambuf_iterator<char>());
                    bng::atomizer::AtomizerOptions atomOpts = bng::atomizer::default_atomizer_options();
                    atomOpts.atomize = atomize;
                    atomOpts.quiet_mode = true;
                    atomOpts.source_path = path.string();
                    const auto atomRes = bng::atomizer::atomize_archive(archiveBytes, atomOpts);
                    loadAtomizedResult(atomRes, "OMEX");
                } else {
                    auto parseResult = io::SbmlReader::parse(path, atomize);
                    const bool hasUnlowered =
                        parseResult.hasRateRules || parseResult.hasInitialAssignments ||
                        parseResult.hasEvents || !parseResult.events.empty() ||
                        parseResult.hasUnsupportedEvents ||
                        parseResult.hasFunctionDefinitions || parseResult.hasDelays;
                    const bool atomizerRecoverableFailure =
                        !parseResult.success &&
                        (parseResult.error.find("not supported by native SbmlReader") != std::string::npos ||
                         parseResult.error.find("positive integer") != std::string::npos ||
                         parseResult.error.find("bionetgen.from_sbml()") != std::string::npos);

                    if (parseResult.success && !hasUnlowered) {
                        for (const auto& [name, value] : parseResult.parameters) {
                            replaceParameter(
                                ast::Parameter(name, ast::Expression::number(value)));
                        }
                        applySbmlUnitMetadata(parseResult, model, parameterCandidate());
                        for (const auto& [name, expression] : parseResult.functions) {
                            model.addFunction(ast::Function(
                                name, {}, bng::parser::parseExpression(expression)));
                        }
                        evaluateParametersAndRefresh();
                        network = networkFromParsedData(parseResult, model, atomize);
                        loadedNetData = std::move(parseResult);
                        loadedNetFromSbml = true;
                        resetActiveConcentrationTracking(network->species.size());
                        lastSimulationState.clear();
                        lastSimulationEndTime.reset();
                        if (verbose) {
                            std::cerr << "[bng_cpp] Read SBML file: " << path << "\n";
                            std::cerr << "[bng_cpp]   Parameters: "
                                      << loadedNetData->parameters.size() << "\n";
                            std::cerr << "[bng_cpp]   Species: " << network->species.size() << "\n";
                            std::cerr << "[bng_cpp]   Reactions: " << network->reactions.size() << "\n";
                        }
                    } else if (parseResult.success || atomizerRecoverableFailure) {
                        std::ifstream xmlIn(path, std::ios::binary);
                        if (!xmlIn) {
                            throw std::runtime_error("Failed to open SBML file: " + path.string());
                        }
                        std::string xmlContent(
                            (std::istreambuf_iterator<char>(xmlIn)),
                            std::istreambuf_iterator<char>());
                        bng::atomizer::AtomizerOptions atomOpts = bng::atomizer::default_atomizer_options();
                        atomOpts.atomize = atomize;
                        atomOpts.quiet_mode = true;
                        atomOpts.source_path = path.string();
                        const auto atomRes = bng::atomizer::atomize_sbml(xmlContent, atomOpts);
                        loadAtomizedResult(atomRes, "SBML");
                    } else {
                        throw std::runtime_error(
                            "Failed to read SBML file: " + parseResult.error);
                    }
                }
            } else {
                throw std::runtime_error("readFile: unsupported file type: " + path.extension().string());
            }

            continue;
        }

        if (actionName == "include_model") {
            resetNfStages();
            const auto filepath = stripQuotes(readArgument(action, "file",
                stripQuotes(readArgument(action, "value", ""))));
            if (filepath.empty()) {
                throw std::runtime_error("include_model requires a 'file' argument");
            }
            const auto incPath = resolveConfinedInputPath(
                state.inputRootBaseDir, inputSourcePath, filepath,
                "include_model", state.inputReadPolicy);
            auto includedModel = bng::parser::parseModelFromFile(incPath.string());
            mergeModelAndRefresh(*includedModel);
            if (verbose) {
                std::cerr << "[bng_cpp] include_model: " << incPath << "\n";
                std::cerr << "[bng_cpp]   Merged parameters: " << includedModel->getParameters().size()
                          << ", molecule types: " << includedModel->getMoleculeTypes().size()
                          << ", seed species: " << includedModel->getSeedSpecies().size()
                          << ", observables: " << includedModel->getObservables().size()
                          << ", rules: " << includedModel->getReactionRules().size()
                          << ", functions: " << includedModel->getFunctions().size() << "\n";
            }
            continue;
        }

        if (actionName == "include_network") {
            resetNfStages();
            const auto filepath = stripQuotes(readArgument(action, "file",
                stripQuotes(readArgument(action, "value", ""))));
            if (filepath.empty()) {
                throw std::runtime_error("include_network requires a 'file' argument");
            }
            const auto incPath = resolveConfinedInputPath(
                state.inputRootBaseDir, inputSourcePath, filepath,
                "include_network", state.inputReadPolicy);
            auto parseResult = io::NetReader::parse(incPath);
            if (!parseResult.success) {
                throw std::runtime_error("Failed to read .net file for include_network: " + parseResult.error);
            }
            loadNetParameters(incPath, parseResult, replaceParameter);
            evaluateParametersAndRefresh();
            network = networkFromNetData(parseResult, model);
            loadedNetData = std::move(parseResult);
            loadedNetFromSbml = false;
            resetActiveConcentrationTracking(network->species.size());
            lastSimulationState.clear();
            lastSimulationEndTime.reset();
            if (verbose) {
                std::cerr << "[bng_cpp] include_network: " << incPath << "\n";
                std::cerr << "[bng_cpp]   Parameters: " << loadedNetData->parameters.size() << "\n";
                std::cerr << "[bng_cpp]   Species: " << network->species.size() << "\n";
                std::cerr << "[bng_cpp]   Reactions: " << network->reactions.size() << "\n";
            }
            continue;
        }

        if (actionName == "generate_network") {
            // Parse overwrite option (default: true = always regenerate)
            const auto overwriteText = readArgument(action, "overwrite", "1");
            bool overwrite = true;
            {
                std::string ov = lowercase(trim(stripQuotes(overwriteText)));
                overwrite = (ov == "1" || ov == "true" || ov == "yes" || ov == "on");
            }

            if (!overwrite) {
                // Check if .net file already exists; if so, read it instead of regenerating
                const auto netPath = resolveConfinedOutputPath(
                    sourcePath, defaultModelPrefix(model, sourcePath) + ".net",
                    "generate_network");
                if (std::filesystem::exists(netPath)) {
                    auto parseResult = io::NetReader::parse(netPath);
                    if (parseResult.success) {
                        // Merge parsed parameters (preserving symbolic expressions) into current model
                        loadNetParameters(netPath, parseResult, replaceParameter);
                        evaluateParametersAndRefresh();

                        network = networkFromNetData(parseResult, model);
                        loadedNetData = std::move(parseResult);
                        loadedNetFromSbml = false;
                        resetActiveConcentrationTracking(network->species.size());
                        lastSimulationState.clear();
                        lastSimulationEndTime.reset();

                        if (verbose) {
                            std::cerr << "[bng_cpp] Loaded existing .net file (overwrite=0): " << netPath << "\n";
                            std::cerr << "[bng_cpp]   Species: " << network->species.size() << "\n";
                            std::cerr << "[bng_cpp]   Reactions: " << network->reactions.size() << "\n";
                        }
                        continue;
                    }
                    // If parse failed, fall through to regeneration
                }
            }

            const auto evalExprText = readArgument(action, "evaluate_expressions", "1");
            bool evalExpr = true;
            {
                std::string ee = lowercase(trim(stripQuotes(evalExprText)));
                evalExpr = (ee == "1" || ee == "true" || ee == "yes" || ee == "on");
            }
            io::NetWriterOptions writerOptions;
            writerOptions.evaluateExpressions = evalExpr;
            if (loadedNetData.has_value() && network.has_value()) {
                // readFile(.net/.xml) already supplied a concrete network.  Keep
                // that network when the following generate_network action is
                // explicitly requested with overwrite=1; regenerating from the
                // action-only model would silently discard the imported graph.
                if (!model.getEventFormatVersion()) {
                    writeCurrentNetwork(writerOptions);
                }
                continue;
            }
            // An empty source path stops generate() from writing <stem>.net on
            // its own: writeCurrentNetwork below already overwrites that same
            // path with the options-aware pass (honouring
            // writerOptions.evaluateExpressions).  Passing sourcePath here ran
            // the network through NetWriter twice.
            auto savedAmounts = network.has_value()
                ? snapshotAmountsBySpecies(*network)
                : SpeciesAmountBuckets{};
            const bool hadNetwork = network.has_value();
            network = generator.generate({});
            if (!hadNetwork) {
                resetActiveConcentrationTracking(network->species.size());
                applyPendingPreNetworkOverridesToNetwork();
            } else if (!savedAmounts.empty()) {
                restoreAmountsBySpecies(*network, savedAmounts);
                if (activeNumericOverrides.size() < network->species.size()) {
                    activeNumericOverrides.resize(network->species.size(), false);
                }
            }
            if (!model.getEventFormatVersion()) {
                writeCurrentNetwork(writerOptions);  // Triggers NetWriter::buildDerivedRateParams
            }
            continue;
        }

        if (actionName == "setparameter") {
            const auto target = stripQuotes(readArgument(action, "target", ""));
            const auto valueText = readArgument(action, "value", "");
            if (target.empty()) {
                throw std::runtime_error("setParameter requires a target parameter name");
            }
            if (!model.getParameters().contains(target)) {
                throw std::runtime_error("setParameter: unknown parameter: " + target);
            }

            setParameterValue(actionIndex, target, valueText);
            if (network.has_value()) {
                auto savedSession = network->snapshotSimulationSession();
                savedSession.eventParameterValues.erase(target);
                network->replaceSimulationSession(std::move(savedSession));
            }

            // Parameter changes affect rate constants and parameter-dependent
            // seed/symbolic concentrations while preserving post-simulation or
            // literal numeric overrides.
            refreshNetworkForParameterChange(implicitNetworkPath(), /*preserveCurrentAmounts=*/true);
            continue;
        }

        if (actionName == "setmodelname") {
            const auto value = stripQuotes(readArgument(action, "value", ""));
            memExecutor.setModelName(value);
            if (verbose) {
                std::cerr << "[bng_cpp] Set model name to '" << value << "'\n";
            }
            continue;
        }

        if (actionName == "setoption") {
            const auto optionName = stripQuotes(readArgument(action, "target",
                stripQuotes(readArgument(action, "option", ""))));
            const auto optionValue = stripQuotes(readArgument(action, "value", ""));
            memExecutor.setOption(optionName, optionValue, /*failClosedOnHostFs=*/false);
            if (verbose) {
                std::cerr << "[bng_cpp] setOption(\"" << optionName << "\",\"" << optionValue << "\")\n";
            }
            continue;
        }

        if (actionName == "substanceunits") {
            const auto value = stripQuotes(readArgument(action, "value",
                stripQuotes(readArgument(action, "target", ""))));
            memExecutor.setSubstanceUnits(value);
            if (!value.empty() && verbose) {
                std::cerr << "[bng_cpp] substanceUnits set to '" << value << "'\n";
            }
            continue;
        }

        if (actionName == "quit") {
            if (verbose) {
                std::cerr << "[bng_cpp] quit() -- stopping action processing\n";
            }
            state.mem.quitRequested = true;
            return;
        }

        if (actionName == "setvolume") {
            const auto target = stripQuotes(readArgument(action, "target", ""));
            const auto valueText = readArgument(action, "value", "");
            if (target.empty()) {
                throw std::runtime_error("setVolume requires a 'target' compartment name");
            }
            const double value = parseScalarValue(valueText, model);
            if (!std::isfinite(value) || value <= 0.0) {
                throw std::runtime_error(
                    "setVolume requires a finite positive volume value");
            }
            bool found = false;
            for (auto& comp : model.getCompartments()) {
                if (comp.getName() == target) {
                    if (loadedNetData.has_value() && loadedNetData->fromSbml &&
                        std::abs(comp.getVolume() - value) > 1e-15) {
                        throw std::runtime_error(
                            "setVolume is not supported on native SBML-imported models whose "
                            "kinetic laws bake import-time compartment volumes; reload the SBML "
                            "model with the updated compartment volume");
                    }
                    comp.setVolume(value);
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error("setVolume: compartment not found: " + target);
            }
            generator.refreshCompiledModel(model);
            // Refresh network if one exists, since volume affects rate constants.
            refreshNetworkForParameterChange(implicitNetworkPath(), /*preserveCurrentAmounts=*/true);
            if (verbose) {
                std::cerr << "[bng_cpp] Set volume of compartment '" << target << "' to " << value << "\n";
            }
            continue;
        }

        if (actionName == "saveparameters") {
            const auto label = stripQuotes(readArgument(action, "value", "default"));
            memExecutor.saveParameters(label);
            if (verbose) {
                std::cerr << "[bng_cpp] Saved parameters with label '" << label << "'\n";
            }
            continue;
        }

        if (actionName == "resetparameters") {
            const auto label = stripQuotes(readArgument(action, "value", "default"));
            resetParametersByLabel(label, implicitNetworkPath());
            if (verbose) {
                std::cerr << "[bng_cpp] Reset parameters from label '" << label << "'\n";
            }
            continue;
        }

        if (actionName == "setconcentration") {
            const auto target = readArgument(action, "target", "");
            const auto valueText = readArgument(action, "value", "");
            applySetOrAddConcentration(
                /*isSet=*/true,
                target,
                valueText,
                std::nullopt,
                "setConcentration target species not found: ",
                hasUpcomingNetworkFreeAction(actionsToExecute, loopIdx + 1));
            // Concentration changes affect the live state, not the network
            // snapshot emitted by an earlier generate_network action.
            continue;
        }

        if (actionName == "saveconcentrations") {
            const auto label = stripQuotes(readArgument(action, "value", "default"));
            saveConcentrationsByLabel(
                label, hasUpcomingNetworkFreeAction(actionsToExecute, loopIdx + 1));
            continue;
        }

        if (actionName == "resetconcentrations") {
            const auto label = stripQuotes(readArgument(action, "value", "default"));
            resetConcentrationsByLabel(label, /*throwOnSeedEvalError=*/false);
            continue;
        }

        if (actionName == "addconcentration") {
            const auto target = readArgument(action, "target", "");
            const auto valueText = readArgument(action, "value", "");
            applySetOrAddConcentration(
                /*isSet=*/false,
                target,
                valueText,
                std::nullopt,
                "addConcentration target species not found: ",
                hasUpcomingNetworkFreeAction(actionsToExecute, loopIdx + 1));
            continue;
        }

        if (actionName == "simulate_nf" || actionName == "simulate_rm" ||
            (actionName == "simulate" && isNetworkFreeMethod(resolveSimulationMethod(action)))) {
            capturePreFirstSimSnapshot();
            runNfSimulation(action);
            continue;
        }

        if (actionName == "simulate" || actionName == "simulate_ode" ||
            actionName == "simulate_ssa" || actionName == "simulate_pla" ||
            actionName == "simulate_psa" || actionName == "simulate_ps") {
            ast::Action actualAction = action;
            if (actionName == "simulate_pla" || actionName == "simulate_ps") {
                actualAction.arguments["method"] = "pla";
            } else if (actionName == "simulate_psa") {
                actualAction.arguments["method"] = "psa";
            }
            if (!loadExplicitNetfileIfSpecified(actualAction)) {
                ensureNetwork();
            }
            resetNfStages();
            // Don't re-write .net file - already written by generate_network
            // Re-writing would cause duplicate parameters and corrupt stat factors
            capturePreFirstSimSnapshot();
            const bool phaseTruncated = runSimulation(
                model, actualAction, sourcePath, inputSourcePath,
                state.inputRootBaseDir, state.inputReadPolicy,
                state.mem, verbose, compiledSimulationOptions);
            markPostSimulationConcentrations();
            if (phaseTruncated) {
                state.mem.truncated = true;
                return;
            }
            continue;
        }

        if (actionName == "parameter_scan") {
            const auto parameterName = stripQuotes(readArgument(action, "parameter", ""));
            if (parameterName.empty()) {
                throw std::runtime_error("parameter_scan requires parameter argument");
            }

            if (!model.getParameters().contains(parameterName)) {
                throw std::runtime_error("parameter_scan: unknown parameter: " + parameterName);
            }

            const auto minText = readArgument(action, "par_min", "");
            const auto maxText = readArgument(action, "par_max", "");
            const auto pointsText = readArgument(action, "n_scan_pts", "");
            const bool hasMin = !trim(stripQuotes(minText)).empty();
            const bool hasMax = !trim(stripQuotes(maxText)).empty();
            const bool hasPoints = !trim(stripQuotes(pointsText)).empty();
            const auto explicitValuesText = readArgument(
                action, "par_scan_vals", readArgument(action, "values", ""));
            const bool hasExplicitValues =
                !trim(stripQuotes(explicitValuesText)).empty();

            // BNG2 gives a complete min/max/n_scan_pts range precedence over an
            // explicit list. Partial range arguments do not suppress a list;
            // without a list, they remain an error.
            std::vector<double> scanValues;
            if (hasMin && hasMax && hasPoints) {
                const double minValue = parseScalarValue(minText, model);
                const double maxValue = parseScalarValue(maxText, model);
                if (!std::isfinite(minValue) || !std::isfinite(maxValue)) {
                    throw std::runtime_error(
                        "parameter_scan requires finite par_min and par_max");
                }
                const auto points = parseNonNegativeCount(
                    pointsText, model, "n_scan_pts");
                if (points > kMaxScanPts) {
                    throw std::runtime_error(
                        "n_scan_pts exceeds maximum supported scan point count (" +
                        std::to_string(kMaxScanPts) + ")");
                }
                if (minValue == maxValue) {
                    if (points < 1) {
                        throw std::runtime_error(
                            "n_scan_pts must be at least one when par_min equals par_max");
                    }
                } else if (points <= 1) {
                    throw std::runtime_error(
                        "n_scan_pts must be greater than one when par_min differs from par_max");
                }
                const bool logScale = parseBoolean(
                    readArgument(action, "log_scale", "0"));
                if (logScale && (minValue <= 0.0 || maxValue <= 0.0)) {
                    throw std::runtime_error(
                        "parameter_scan with log_scale requires positive par_min and par_max");
                }
                scanValues.reserve(points);
                if (minValue == maxValue) {
                    scanValues.assign(points, minValue);
                } else {
                    for (std::size_t i = 0; i < points; ++i) {
                        if (points == 1 || i == 0) {
                            scanValues.push_back(minValue);
                            continue;
                        }
                        if (i + 1 == points) {
                            scanValues.push_back(maxValue);
                            continue;
                        }
                        const double alpha =
                            static_cast<double>(i) / static_cast<double>(points - 1);
                        if (logScale) {
                            scanValues.push_back(std::exp(
                                (1.0 - alpha) * std::log(minValue) +
                                alpha * std::log(maxValue)));
                        } else {
                            scanValues.push_back(
                                (1.0 - alpha) * minValue + alpha * maxValue);
                        }
                    }
                }
            } else if (hasExplicitValues) {
                scanValues = parseScalarList(
                    explicitValuesText, model, "par_scan_vals");
            } else if (hasMin || hasMax || hasPoints) {
                throw std::runtime_error(
                    "parameter_scan requires par_min, par_max, and n_scan_pts "
                    "together");
            } else {
                throw std::runtime_error(
                    "parameter_scan requires par_scan_vals or par_min, par_max, and n_scan_pts");
            }

            const auto method = lowercase(stripQuotes(
                readArgument(action, "method", "ode")));
            const bool nfScan = isNetworkFreeMethod(method);
            const auto parallelText = readArgument(action, "parallel", "");
            std::size_t parallelWorkers = 0;
            if (!trim(stripQuotes(parallelText)).empty()) {
                const auto parallelValue = parseNonNegativeCount(
                    parallelText, model, "parallel");
                if (parallelValue > 0) {
                    // BNG2 treats parallel=>1 as an enable flag and takes the
                    // worker count from num_cores.  Accept a worker count in
                    // parallel itself as well, matching the Python API.
                    if (parallelValue == 1) {
                        const auto numCoresText = readArgument(
                            action, "num_cores", "");
                        if (trim(stripQuotes(numCoresText)).empty()) {
                            const auto detected = std::thread::hardware_concurrency();
                            parallelWorkers = detected == 0
                                ? 1
                                : static_cast<std::size_t>(detected);
                        } else {
                            parallelWorkers = parseNonNegativeCount(
                                numCoresText, model, "num_cores");
                            if (parallelWorkers == 0) {
                                throw std::runtime_error(
                                    "num_cores must be positive when parameter_scan parallelism is enabled");
                            }
                        }
                    } else {
                        parallelWorkers = parallelValue;
                    }
                    parallelWorkers = std::min(parallelWorkers, scanValues.size());
                }
            }
            const bool resetConcentrations = parseBoolean(
                readArgument(action, "reset_conc", "1"), true);
            if (!resetConcentrations && parallelWorkers > 0) {
                if (verbose) {
                    std::cerr << "[bng_cpp] parameter_scan: reset_conc=0 has sequential state dependencies; running serially\n";
                }
                parallelWorkers = 0;
            }

            const auto originalCompartments = model.getCompartments();
            if (!nfScan) {
                ensureNetwork();
            }
            const auto originalSession = network.has_value()
                ? std::optional<engine::SimulationSession>(
                      network->snapshotSimulationSession())
                : std::nullopt;
            const auto scanInitialSnapshot = captureConcentrationSnapshot();
            const auto originalLastState = lastSimulationState;
            const auto originalLastEndTime = lastSimulationEndTime;
            const auto originalNfnextStage = nfnextStage;
            const auto originalNfSpeciesState = nfSpeciesState;
            const bool originalNfModified = nfStateModifiedByConcAction;
            const double originalNfTimeOffset = nfnextTimeOffset;
            const ast::ParameterList originalParameterList = model.getParameters();
            const auto savedConcentrationsBeforeScan = savedConcentrations;
            const auto savedNfConcentrationsBeforeScan = savedNfConcentrations;
            const auto savedParametersBeforeScan = savedParameters;

            std::filesystem::path scanBase = stripQuotes(
                readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (scanBase.empty()) {
                scanBase = defaultModelPrefix(model, sourcePath);
            }
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) {
                scanBase += "_" + suffix;
            } else {
                scanBase += "_" + parameterName;
            }
            scanBase = resolveConfinedOutputPath(sourcePath, scanBase, "parameter_scan");
            const auto workdir = scanBase;
            std::filesystem::create_directories(workdir);
            const auto localStem = scanBase.filename().string();

            const auto restoreScanContext = [&]() {
                model.getCompartments() = originalCompartments;
                stagedParameters = originalParameterList;
                evaluateParametersAndRefresh();
                if (network.has_value()) {
                    refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/false);
                    applyConcentrationSnapshot(
                        *network, scanInitialSnapshot, /*reevaluateSeedsIfNotRegenerated=*/false);
                    if (originalSession.has_value()) {
                        auto restoredSession = *originalSession;
                        restoredSession.networkAmountVersions.resize(network->species.size());
                        for (std::size_t i = 0; i < network->species.size(); ++i) {
                            restoredSession.networkAmountVersions[i] =
                                network->species.get(i).getAmountVersion();
                        }
                        network->replaceSimulationSession(std::move(restoredSession));
                    } else {
                        network->resetSimulationSession();
                    }
                }
                lastSimulationState = originalLastState;
                lastSimulationEndTime = originalLastEndTime;
                nfnextStage = originalNfnextStage;
                nfSpeciesState = originalNfSpeciesState;
                nfStateModifiedByConcAction = originalNfModified;
                nfnextTimeOffset = originalNfTimeOffset;
                savedConcentrations = savedConcentrationsBeforeScan;
                savedNfConcentrations = savedNfConcentrationsBeforeScan;
                savedParameters = savedParametersBeforeScan;
            };

            const auto runScanPoint = [&](std::size_t index) {
                const auto priorSnapshot = captureConcentrationSnapshot();
                if (resetConcentrations) {
                    model.getCompartments() = originalCompartments;
                }
                for (const auto& parameter : originalParameterList.all()) {
                    replaceParameter(parameter);
                }
                replaceParameter(ast::Parameter(
                    parameterName, ast::Expression::number(scanValues[index])));
                evaluateParametersAndRefresh();
                if (!nfScan) {
                    ensureNetwork();
                }
                if (network.has_value()) {
                    refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/false);
                    applyConcentrationSnapshot(
                        *network,
                        resetConcentrations ? scanInitialSnapshot : priorSnapshot,
                        /*reevaluateSeedsIfNotRegenerated=*/false);
                    network->resetSimulationSession();
                }
                if (nfScan) {
                    if (resetConcentrations) {
                        nfnextStage = originalNfnextStage;
                        nfSpeciesState = originalNfSpeciesState;
                        nfStateModifiedByConcAction = originalNfModified;
                        nfnextTimeOffset = originalNfTimeOffset;
                    } else if (index > 0 && nfnextStage != nullptr) {
                        nfSpeciesState = parseSpeciesTextToNfEntries(
                            nfnext::formatFinalSpecies(*nfnextStage), model);
                        nfnextStage.reset();
                    }
                }
                lastSimulationState.clear();
                lastSimulationEndTime.reset();
                savedConcentrations.clear();
                savedNfConcentrations.clear();
                savedParameters.clear();

                std::ostringstream localName;
                localName << localStem << "_" << std::setfill('0')
                          << std::setw(5) << (index + 1);
                const auto localPrefix = workdir / localName.str();
                if (method == "protocol") {
                    runProtocol(localPrefix);
                } else if (nfScan) {
                    ast::Action nfAction = action;
                    if (method == "nfnext" || method == "nfcore") {
                        nfAction.name = "simulate";
                        nfAction.arguments["method"] = method;
                    } else {
                        nfAction.name = "simulate_nf";
                    }
                    if (!resetConcentrations &&
                        nfAction.arguments.find("get_final_state") == nfAction.arguments.end()) {
                        nfAction.arguments["get_final_state"] = "1";
                    }
                    nfAction.arguments["prefix"] = localPrefix.string();
                    nfAction.arguments.erase("suffix");
                    runNfSimulation(nfAction);
                } else {
                    ast::Action simulateAction = action;
                    simulateAction.name = "simulate";
                    simulateAction.arguments["prefix"] = localPrefix.string();
                    simulateAction.arguments.erase("suffix");
                    (void)runSimulation(model, simulateAction, sourcePath, inputSourcePath,
                                        state.inputRootBaseDir, state.inputReadPolicy,
                                        state.mem, verbose);
                    markPostSimulationConcentrations();
                }
            };

            std::vector<ScanData> scanData;
            try {
                if (method == "protocol" && model.getSimulationProtocol().empty()) {
                    throw std::runtime_error(
                        "parameter_scan method='protocol' requires a protocol block");
                }
                if (parallelWorkers == 0) {
                    for (std::size_t i = 0; i < scanValues.size(); ++i) {
                        runScanPoint(i);
                        std::ostringstream localName;
                        localName << localStem << "_" << std::setfill('0')
                                  << std::setw(5) << (i + 1);
                        const auto localPrefix = workdir / localName.str();
                        scanData.push_back(
                            readLastGdat(localPrefix.string() + ".gdat", model));
                    }
                } else {
#if defined(_WIN32) || defined(__WIN32__) || defined(__CYGWIN__)
                    // The embedded backend has no safe Windows fork equivalent.
                    // Preserve action semantics and output ordering while keeping
                    // the parallel request usable on that platform.
                    if (verbose) {
                        std::cerr << "[bng_cpp] parameter_scan: running workers serially "
                                  << "on Windows\n";
                    }
                    for (std::size_t i = 0; i < scanValues.size(); ++i) {
                        runScanPoint(i);
                    }
#else
                    // Fork after the model/network snapshot is ready.  Each
                    // child receives an independent copy-on-write model and
                    // network, so rates, RNG state, and mutable simulation
                    // state cannot leak between scan points.  Contiguous
                    // batches retain BNG2's reset_conc=false behavior.
                    struct ScanChild {
                        pid_t pid;
                        std::size_t begin;
                        std::filesystem::path errorPath;
                    };
                    const auto batchSize = (scanValues.size() + parallelWorkers - 1) /
                        parallelWorkers;
                    std::vector<ScanChild> children;
                    std::string launchError;
                    for (std::size_t begin = 0; begin < scanValues.size();
                         begin += batchSize) {
                        const auto end = std::min(begin + batchSize, scanValues.size());
                        const auto errorPath = resolveConfinedOutputPath(
                            sourcePath,
                            workdir / (localStem + "_worker_" + std::to_string(begin) + ".error"),
                            "parameter_scan");
                        std::error_code removeError;
                        std::filesystem::remove(errorPath, removeError);
                        const auto pid = fork();
                        if (pid < 0) {
                            launchError = "parameter_scan could not fork a worker";
                            break;
                        }
                        if (pid == 0) {
                            std::size_t activeIndex = begin;
                            try {
                                for (; activeIndex < end; ++activeIndex) {
                                    runScanPoint(activeIndex);
                                }
                                _exit(0);
                            } catch (const std::exception& error) {
                                std::ofstream errorFile(errorPath);
                                errorFile << "step " << (activeIndex + 1) << ": "
                                          << error.what();
                                _exit(1);
                            } catch (...) {
                                std::ofstream errorFile(errorPath);
                                errorFile << "step " << (activeIndex + 1)
                                          << ": unknown worker failure";
                                _exit(1);
                            }
                        }
                        children.push_back({pid, begin, errorPath});
                    }

                    std::string workerError = launchError;
                    for (const auto& child : children) {
                        int status = 0;
                        if (waitpid(child.pid, &status, 0) < 0) {
                            if (workerError.empty()) {
                                workerError = "parameter_scan could not wait for a worker";
                            }
                            continue;
                        }
                        if (workerError.empty() &&
                            (!WIFEXITED(status) || WEXITSTATUS(status) != 0)) {
                            std::ifstream errorFile(child.errorPath);
                            std::ostringstream errorText;
                            errorText << errorFile.rdbuf();
                            workerError = errorText.str();
                            if (workerError.empty()) {
                                workerError = "worker terminated abnormally";
                            }
                        }
                    }
                    if (!workerError.empty()) {
                        throw std::runtime_error(
                            "parameter_scan worker failed: " + workerError);
                    }
#endif
                    for (std::size_t i = 0; i < scanValues.size(); ++i) {
                        std::ostringstream localName;
                        localName << localStem << "_" << std::setfill('0')
                                  << std::setw(5) << (i + 1);
                        const auto localPrefix = workdir / localName.str();
                        scanData.push_back(
                            readLastGdat(localPrefix.string() + ".gdat", model));
                    }
                }
                const auto scanOutputPath = resolveConfinedOutputPath(
                    sourcePath, scanBase.string() + ".scan", "parameter_scan");
                writeScanFile(scanOutputPath.string(), parameterName,
                              scanValues, scanData);
            } catch (...) {
                restoreScanContext();
                throw;
            }
            restoreScanContext();
            continue;
        }

        if (actionName == "linearparametersensitivity") {
            const auto netFileArg = stripQuotes(readArgument(action, "net_file", ""));
            if (!netFileArg.empty()) {
                std::filesystem::path rawNetPath(netFileArg);
                if (rawNetPath.extension() != ".net") {
                    rawNetPath += ".net";
                }
                const auto netPath = resolveConfinedInputPath(
                    state.inputRootBaseDir, inputSourcePath, rawNetPath,
                    "LinearParameterSensitivity net_file", state.inputReadPolicy);
                auto parseResult = io::NetReader::parse(netPath);
                if (!parseResult.success) {
                    throw std::runtime_error(
                        "LinearParameterSensitivity failed to read net_file: " + parseResult.error);
                }
                loadNetParameters(netPath, parseResult, replaceParameter);
                evaluateParametersAndRefresh();
                network = networkFromNetData(parseResult, model);
                loadedNetData = std::move(parseResult);
                loadedNetFromSbml = false;
                captureLoadedNetCompartmentVolumes();
                resetActiveConcentrationTracking(network->species.size());
            } else {
                ensureNetwork();
            }

            // Required parameter: t_end
            const auto tEndText = readArgument(action, "t_end", "");
            if (tEndText.empty()) {
                throw std::runtime_error("LinearParameterSensitivity requires t_end");
            }

            // Optional parameters (Perl BNG2 defaults)
            const double bump = parseScalarValue(readArgument(action, "bump", "5"), model);
            if (!std::isfinite(bump) || bump == 0.0) {
                throw std::runtime_error(
                    "LinearParameterSensitivity requires a finite non-zero bump");
            }
            const double atol = parseScalarValue(readArgument(action, "atol", "1e-12"), model);
            const double rtol = parseScalarValue(readArgument(action, "rtol", "1e-8"), model);
            if (!std::isfinite(atol) || !(atol > 0.0) || !std::isfinite(rtol) || !(rtol > 0.0)) {
                throw std::runtime_error(
                    "LinearParameterSensitivity requires finite positive atol and rtol");
            }
            const auto nSteps = parseBoundedInt<std::size_t>(
                readArgument(action, "n_steps", "50"), model, 1,
                kMaxSimSteps, "n_steps");
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            const auto initEquilText = lowercase(stripQuotes(readArgument(action, "init_equil", "1")));
            const bool initEquil = (initEquilText == "1" || initEquilText == "true");
            const auto reEquilText = lowercase(stripQuotes(readArgument(action, "re_equil", "1")));
            const bool reEquil = (reEquilText == "1" || reEquilText == "true");
            const double tEquil = parseScalarValue(readArgument(action, "t_equil", "1e6"), model);
            if ((initEquil || reEquil) && (!std::isfinite(tEquil) || !(tEquil > 0.0))) {
                throw std::runtime_error(
                    "LinearParameterSensitivity requires a finite positive t_equil");
            }

            const std::string defaultLpsPrefix = !netFileArg.empty()
                ? std::filesystem::path(netFileArg).stem().string()
                : defaultModelPrefix(model, sourcePath);
            const auto prefix = stripQuotes(readArgument(action, "prefix", defaultLpsPrefix));
            (void)resolveConfinedOutputPath(
                sourcePath, prefix + "_basecase_" + suffix + ".gdat",
                "LinearParameterSensitivity");

            // Optional input perturbations (inp_ppert / inp_cpert)
            auto parsePerturbationPairs = [](const std::string& raw,
                                             const std::string& namesKey,
                                             const std::string& valuesKey)
                -> std::vector<std::pair<std::string, std::string>> {
                std::vector<std::pair<std::string, std::string>> pairs;
                if (raw.empty()) return pairs;
                auto extractBracketList = [&](const std::string& key) -> std::vector<std::string> {
                    std::vector<std::string> items;
                    const auto keyPos = raw.find(key);
                    if (keyPos == std::string::npos) return items;
                    const auto openPos = raw.find('[', keyPos);
                    const auto closePos = openPos == std::string::npos ? std::string::npos : raw.find(']', openPos);
                    if (openPos == std::string::npos || closePos == std::string::npos) return items;
                    std::stringstream ss(raw.substr(openPos + 1, closePos - openPos - 1));
                    std::string tok;
                    while (std::getline(ss, tok, ',')) {
                        tok = stripQuotes(trim(tok));
                        if (!tok.empty()) items.push_back(tok);
                    }
                    return items;
                };
                const auto names = extractBracketList(namesKey);
                const auto values = extractBracketList(valuesKey);
                if (names.size() != values.size()) {
                    throw std::runtime_error(
                        "LinearParameterSensitivity: mismatched " + namesKey + " (" +
                        std::to_string(names.size()) + ") and " + valuesKey + " (" +
                        std::to_string(values.size()) + ") lengths");
                }
                for (std::size_t i = 0; i < names.size(); ++i) {
                    pairs.emplace_back(names[i], values[i]);
                }
                return pairs;
            };
            const auto pperts = parsePerturbationPairs(
                readArgument(action, "inp_ppert", ""), "pnames", "pvalues");
            const auto cperts = parsePerturbationPairs(
                readArgument(action, "inp_cpert", ""), "cnames", "cvalues");

            // Save original parameter ASTs BEFORE any input perturbations so
            // symbolic parameter dependencies (e.g. k2 = 2*k1) remain intact.
            const auto originalSession = network->snapshotSimulationSession();
            const auto originalLastState = lastSimulationState;
            const auto originalLastEndTime = lastSimulationEndTime;
            const ast::ParameterList originalParameterList = model.getParameters();
            const std::vector<ast::Parameter> originalParameters = originalParameterList.all();

            // Save initial species concentrations (including symbolic overrides)
            const auto initialConcSnapshot = captureConcentrationSnapshot();

            auto restoreLpsState = [&]() {
                stagedParameters = originalParameterList;
                evaluateParametersAndRefresh();
                refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/false);
                applyConcentrationSnapshot(
                    *network, initialConcSnapshot, /*reevaluateSeedsIfNotRegenerated=*/false);
                auto restoredSession = originalSession;
                restoredSession.networkAmountVersions.resize(network->species.size());
                for (std::size_t i = 0; i < network->species.size(); ++i) {
                    restoredSession.networkAmountVersions[i] =
                        network->species.get(i).getAmountVersion();
                }
                network->replaceSimulationSession(std::move(restoredSession));
                lastSimulationState = originalLastState;
                lastSimulationEndTime = originalLastEndTime;
            };
            struct LpsRestoreGuard {
                std::function<void()> fn;
                bool active = true;
                ~LpsRestoreGuard() {
                    if (active) {
                        try { fn(); } catch (...) {}
                    }
                }
            } lpsRestoreGuard{restoreLpsState, true};

            auto applyInputPerturbations = [&]() {
                if (!pperts.empty()) {
                    for (const auto& [pName, pVal] : pperts) {
                        if (!model.getParameters().contains(pName)) {
                            throw std::runtime_error(
                                "LinearParameterSensitivity: unknown inp_ppert parameter: " +
                                pName);
                        }
                        replaceParameter(ast::Parameter(
                            pName, ast::Expression::number(parseScalarValue(pVal, model))));
                    }
                    evaluateParametersAndRefresh();
                    refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/true);
                }
                for (const auto& [cName, cVal] : cperts) {
                    const auto idx = findSpeciesIndex(*network, cName, model);
                    if (!idx.has_value()) {
                        throw std::runtime_error(
                            "LinearParameterSensitivity: unknown inp_cpert species: " +
                            cName);
                    }
                    network->species.get(*idx).setAmount(parseScalarValue(cVal, model));
                }
            };

            // Helper to build a simulate action with given prefix
            auto makeSimulateAction = [&](const std::string& simPrefix, double tEnd, bool steadyState) -> ast::Action {
                ast::Action simAction;
                simAction.name = "simulate";
                simAction.arguments["method"] = "ode";
                simAction.arguments["t_end"] = formatScalar(tEnd);
                simAction.arguments["n_steps"] = std::to_string(nSteps);
                simAction.arguments["atol"] = formatScalar(atol);
                simAction.arguments["rtol"] = formatScalar(rtol);
                simAction.arguments["prefix"] = simPrefix;
                if (steadyState) {
                    simAction.arguments["steady_state"] = "1";
                }
                return simAction;
            };

            // Initial equilibration of the unperturbed base model if requested
            if (initEquil) {
                std::string equilPrefix = prefix + "_baseequil_" + suffix;
                auto equilAction = makeSimulateAction(equilPrefix, tEquil, true);
                network->resetSimulationSession();
                lastSimulationState.clear();
                lastSimulationEndTime.reset();
                (void)runSimulation(model, equilAction, sourcePath, inputSourcePath,
                                    state.inputRootBaseDir, state.inputReadPolicy,
                                    state.mem, verbose);
                if (!lastSimulationState.empty()) {
                    restoreConcentrations(*network, lastSimulationState);
                }
                markPostSimulationConcentrations();
            }
            const auto postInitEquilSnapshot = initEquil
                ? captureConcentrationSnapshot()
                : initialConcSnapshot;

            // Apply input perturbations right before base case simulation (matching BNGAction.pm:2078-2102)
            applyInputPerturbations();

            // Run base case simulation
            {
                std::string basePrefix = prefix + "_basecase_" + suffix;
                auto baseAction = makeSimulateAction(basePrefix, parseScalarValue(tEndText, model), false);
                network->resetSimulationSession();
                lastSimulationState.clear();
                lastSimulationEndTime.reset();
                (void)runSimulation(model, baseAction, sourcePath, inputSourcePath,
                                    state.inputRootBaseDir, state.inputReadPolicy,
                                    state.mem, verbose);
                markPostSimulationConcentrations();
            }

            if (verbose) {
                std::cerr << "[bng_cpp] LinearParameterSensitivity: base case complete\n";
            }

            // For each parameter, bump and re-simulate
            for (const auto& origParam : originalParameters) {
                const auto& paramName = origParam.getName();
                const double paramValue = origParam.getValue();
                if (paramValue == 0.0) {
                    if (verbose) {
                        std::cerr << "[bng_cpp] LinearParameterSensitivity: skipping zero-valued parameter '" << paramName << "'\n";
                    }
                    continue;
                }

                const double newValue = paramValue * (1.0 + bump / 100.0);
                if (!std::isfinite(newValue) || newValue == paramValue) {
                    throw std::runtime_error(
                        "LinearParameterSensitivity: bump produced a non-finite or "
                        "unresolvable perturbation for parameter '" + paramName + "'");
                }
                const double relBump = std::abs(bump / 100.0);
                if (relBump < 1e-9) {
                    throw std::runtime_error(
                        "LinearParameterSensitivity: relative bump (" + std::to_string(bump) +
                        "%) is below finite-difference resolution (1e-7%) and causes "
                        "catastrophic cancellation; use a larger bump");
                }

                // Restore all original parameter ASTs before applying this single-parameter bump
                for (const auto& orig : originalParameters) {
                    replaceParameter(orig);
                }
                replaceParameter(ast::Parameter(paramName, ast::Expression::number(newValue)));
                evaluateParametersAndRefresh();
                refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/false);
                applyConcentrationSnapshot(
                    *network,
                    reEquil ? initialConcSnapshot : postInitEquilSnapshot,
                    /*reevaluateSeedsIfNotRegenerated=*/false);

                // Re-equilibrate if requested
                if (reEquil) {
                    std::string equilPrefix = prefix + "_equil_" + paramName + "_" + suffix;
                    auto equilAction = makeSimulateAction(equilPrefix, tEquil, true);
                    network->resetSimulationSession();
                    lastSimulationState.clear();
                    lastSimulationEndTime.reset();
                    (void)runSimulation(model, equilAction, sourcePath, inputSourcePath,
                                        state.inputRootBaseDir, state.inputReadPolicy,
                                        state.mem, verbose);
                    if (!lastSimulationState.empty()) {
                        restoreConcentrations(*network, lastSimulationState);
                    }
                    markPostSimulationConcentrations();
                }

                // Apply input perturbations right before bumped simulation (matching BNGAction.pm:2146-2170)
                applyInputPerturbations();

                // Run bumped simulation
                std::string bumpPrefix = prefix + "_" + paramName + "_" + suffix;
                auto bumpAction = makeSimulateAction(bumpPrefix, parseScalarValue(tEndText, model), false);
                network->resetSimulationSession();
                lastSimulationState.clear();
                lastSimulationEndTime.reset();
                (void)runSimulation(model, bumpAction, sourcePath, inputSourcePath,
                                    state.inputRootBaseDir, state.inputReadPolicy,
                                    state.mem, verbose);
                markPostSimulationConcentrations();

                const double parameterDelta = newValue - paramValue;
                writeSensitivityFile(
                    resolveConfinedOutputPath(sourcePath, prefix + "_basecase_" + suffix + ".cdat", "LinearParameterSensitivity"),
                    resolveConfinedOutputPath(sourcePath, bumpPrefix + ".cdat", "LinearParameterSensitivity"),
                    resolveConfinedOutputPath(sourcePath, bumpPrefix + ".csc", "LinearParameterSensitivity"),
                    parameterDelta);
                writeSensitivityFile(
                    resolveConfinedOutputPath(sourcePath, prefix + "_basecase_" + suffix + ".gdat", "LinearParameterSensitivity"),
                    resolveConfinedOutputPath(sourcePath, bumpPrefix + ".gdat", "LinearParameterSensitivity"),
                    resolveConfinedOutputPath(sourcePath, bumpPrefix + ".gsc", "LinearParameterSensitivity"),
                    parameterDelta);

                if (verbose) {
                    std::cerr << "[bng_cpp] LinearParameterSensitivity: completed bump for '" << paramName
                              << "' (" << paramValue << " -> " << newValue << ")\n";
                }
            }

            // Restore all original parameter ASTs (with pre-action edit versions) and refresh network
            lpsRestoreGuard.active = false;
            restoreLpsState();

            if (verbose) {
                std::cerr << "[bng_cpp] LinearParameterSensitivity: complete ("
                          << originalParameters.size() << " parameters)\n";
            }
            continue;
        }

        if (actionName == "bifurcate") {
            ast::Action simulateAction = action;
            simulateAction.name = "simulate";
            simulateAction.arguments["method"] = readArgument(action, "method", "ode");
            simulateAction.arguments.erase("suffix");

            const auto bifMethod = resolveSimulationMethod(simulateAction);
            if (isNetworkFreeMethod(bifMethod)) {
                throw std::runtime_error(
                    "bifurcate: network-free method '" + bifMethod + "' is not supported");
            }

            ensureNetwork();
            const auto parameterName = stripQuotes(readArgument(action, "parameter", ""));
            if (parameterName.empty()) {
                throw std::runtime_error("bifurcate requires parameter argument");
            }
            if (!model.getParameters().contains(parameterName)) {
                throw std::runtime_error("bifurcate: unknown parameter: " + parameterName);
            }

            const auto minText = readArgument(action, "par_min", "");
            const auto maxText = readArgument(action, "par_max", "");
            const auto pointsText = readArgument(action, "n_scan_pts", "");
            const bool hasMin = !trim(stripQuotes(minText)).empty();
            const bool hasMax = !trim(stripQuotes(maxText)).empty();
            const bool hasPoints = !trim(stripQuotes(pointsText)).empty();
            const auto explicitValuesText = readArgument(
                action, "par_scan_vals", readArgument(action, "values", ""));
            const bool hasExplicitValues =
                !trim(stripQuotes(explicitValuesText)).empty();

            std::vector<double> scanValues;
            if (hasMin && hasMax && hasPoints) {
                const double minValue = parseScalarValue(minText, model);
                const double maxValue = parseScalarValue(maxText, model);
                if (!std::isfinite(minValue) || !std::isfinite(maxValue)) {
                    throw std::runtime_error(
                        "bifurcate requires finite par_min and par_max");
                }
                const auto points = parseNonNegativeCount(pointsText, model, "n_scan_pts");
                if (points < 1) {
                    throw std::runtime_error("bifurcate requires n_scan_pts >= 1");
                }
                if (minValue != maxValue && points <= 1) {
                    throw std::runtime_error(
                        "bifurcate requires n_scan_pts > 1 when par_min != par_max");
                }
                if (points > kMaxScanPts) {
                    throw std::runtime_error(
                        "n_scan_pts exceeds maximum supported scan point count (" +
                        std::to_string(kMaxScanPts) + ")");
                }
                const bool logScale = parseBoolean(readArgument(action, "log_scale", "0"));
                if (logScale && (minValue <= 0.0 || maxValue <= 0.0)) {
                    throw std::runtime_error("bifurcate with log_scale requires positive par_min and par_max");
                }
                scanValues.reserve(points);
                if (minValue == maxValue) {
                    scanValues.assign(points, minValue);
                } else {
                    for (std::size_t i = 0; i < points; ++i) {
                        if (points == 1 || i == 0) {
                            scanValues.push_back(minValue);
                            continue;
                        }
                        if (i + 1 == points) {
                            scanValues.push_back(maxValue);
                            continue;
                        }
                        const double alpha =
                            static_cast<double>(i) / static_cast<double>(points - 1);
                        if (logScale) {
                            scanValues.push_back(std::exp(
                                (1.0 - alpha) * std::log(minValue) +
                                alpha * std::log(maxValue)));
                        } else {
                            scanValues.push_back(
                                (1.0 - alpha) * minValue + alpha * maxValue);
                        }
                    }
                }
            } else if (hasExplicitValues) {
                scanValues = parseScalarList(explicitValuesText, model, "par_scan_vals");
            } else {
                throw std::runtime_error("bifurcate requires par_scan_vals or par_min, par_max, and n_scan_pts");
            }
            const std::size_t points = scanValues.size();

            const auto prefix = simulationPrefix(action, sourcePath, std::nullopt, &model);
            const auto confinedPrefix = resolveConfinedOutputPath(
                sourcePath, prefix, "bifurcate");

            // Save original parameters and initial concentrations for post-scan restoration
            const auto originalSession = network->snapshotSimulationSession();
            const ast::ParameterList originalParameterList = model.getParameters();
            const auto initialConcSnapshot = captureConcentrationSnapshot();
            const auto originalLastState = lastSimulationState;
            const auto originalLastEndTime = lastSimulationEndTime;

            auto restoreBifurcateState = [&]() {
                stagedParameters = originalParameterList;
                evaluateParametersAndRefresh();
                refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/false);
                applyConcentrationSnapshot(
                    *network, initialConcSnapshot, /*reevaluateSeedsIfNotRegenerated=*/false);
                auto restoredSession = originalSession;
                restoredSession.networkAmountVersions.resize(network->species.size());
                for (std::size_t i = 0; i < network->species.size(); ++i) {
                    restoredSession.networkAmountVersions[i] =
                        network->species.get(i).getAmountVersion();
                }
                network->replaceSimulationSession(std::move(restoredSession));
                lastSimulationState = originalLastState;
                lastSimulationEndTime = originalLastEndTime;
            };
            struct BifurcateRestoreGuard {
                std::function<void()> fn;
                bool active = true;
                ~BifurcateRestoreGuard() {
                    if (active) {
                        try { fn(); } catch (...) {}
                    }
                }
            } bifRestoreGuard{restoreBifurcateState, true};

            // BNG2 bifurcate carries concentrations continuously across forward points,
            // across the forward->backward transition, and across backward points (reset_conc=0).
            auto runBifurcatePoint = [&](double value, const std::string& scanPrefix) {
                const auto priorSnapshot = captureConcentrationSnapshot();
                replaceParameter(ast::Parameter(parameterName, ast::Expression::number(value)));
                evaluateParametersAndRefresh();
                refreshNetworkForParameterChange({}, /*preserveCurrentAmounts=*/false);
                applyConcentrationSnapshot(
                    *network, priorSnapshot, /*reevaluateSeedsIfNotRegenerated=*/false);
                network->resetSimulationSession();
                lastSimulationState.clear();
                lastSimulationEndTime.reset();
                simulateAction.arguments["prefix"] = scanPrefix;
                (void)runSimulation(model, simulateAction, sourcePath, inputSourcePath,
                                    state.inputRootBaseDir, state.inputReadPolicy,
                                    state.mem, verbose);
                markPostSimulationConcentrations();
            };

            // === Forward scan (ascending scanValues) ===
            if (verbose) {
                std::cerr << "[bng_cpp] Bifurcate: forward scan (" << points << " points)\n";
            }

            std::vector<std::string> forwardGdatFiles;
            for (std::size_t i = 0; i < points; ++i) {
                std::string scanPrefix = prefix + "_forward_scan" + std::to_string(i + 1);
                runBifurcatePoint(scanValues[i], scanPrefix);
                forwardGdatFiles.push_back(
                    resolveConfinedOutputPath(sourcePath, scanPrefix + ".gdat", "bifurcate").string());
            }

            // === Backward scan (descending scanValues, continuing from forward end state) ===
            if (verbose) {
                std::cerr << "[bng_cpp] Bifurcate: backward scan (" << points << " points)\n";
            }

            std::vector<std::string> backwardGdatFiles;
            for (std::size_t i = 0; i < points; ++i) {
                const double value = scanValues[points - 1 - i];
                std::string scanPrefix = prefix + "_backward_scan" + std::to_string(i + 1);
                runBifurcatePoint(value, scanPrefix);
                backwardGdatFiles.push_back(
                    resolveConfinedOutputPath(sourcePath, scanPrefix + ".gdat", "bifurcate").string());
            }

            // Restore original parameters (with pre-action edit versions) and initial concentrations
            bifRestoreGuard.active = false;
            restoreBifurcateState();

            // Helper: read the last data line from a .gdat file
            auto readLastLine = [](const std::string& path) -> std::string {
                std::ifstream in(path);
                std::string line, lastLine;
                while (std::getline(in, line)) {
                    if (!line.empty() && line[0] != '#') {
                        lastLine = line;
                    }
                }
                return lastLine;
            };

            auto parseGdatRow = [](const std::string& line) -> std::vector<std::string> {
                std::istringstream lss(line);
                std::vector<std::string> cols;
                std::string tok;
                bool first = true;
                while (lss >> tok) {
                    if (first) { first = false; continue; } // skip time
                    cols.push_back(tok);
                }
                return cols;
            };

            // Read observable headers from first forward .gdat file
            std::vector<std::string> obsHeaders;
            if (!forwardGdatFiles.empty()) {
                std::ifstream firstFile(forwardGdatFiles[0]);
                std::string headerLine;
                if (firstFile && std::getline(firstFile, headerLine)) {
                    std::istringstream hss(headerLine);
                    std::string tok;
                    bool skippedTime = false;
                    while (hss >> tok) {
                        if (tok == "#") continue;
                        if (!skippedTime) {
                            skippedTime = true;
                            continue; // skip "#time" or "time"
                        }
                        obsHeaders.push_back(tok);
                    }
                }
            }

            std::vector<std::vector<std::string>> forwardRows(points);
            std::vector<std::vector<std::string>> backwardRows(points);
            for (std::size_t i = 0; i < points; ++i) {
                forwardRows[i] = parseGdatRow(readLastLine(forwardGdatFiles[i]));
                backwardRows[i] = parseGdatRow(readLastLine(backwardGdatFiles[i]));
            }

            // === Write combined bifurcation .gdat file ===
            const auto bifurcationPath = resolveConfinedOutputPath(
                sourcePath, confinedPrefix.string() + "_bifurcation.gdat", "bifurcate");
            std::ofstream bifOut(bifurcationPath);
            if (!bifOut) {
                throw std::runtime_error("Failed to open " + bifurcationPath.string() + " for writing");
            }
            if (!obsHeaders.empty()) {
                bifOut << "#" << std::setw(17) << parameterName;
                for (const auto& col : obsHeaders) {
                    bifOut << " " << std::setw(18) << col;
                }
                bifOut << " " << std::setw(18) << "direction" << "\n";
            }
            for (std::size_t i = 0; i < points; ++i) {
                if (!forwardRows[i].empty()) {
                    bifOut << std::setw(18) << std::setprecision(12) << std::scientific << scanValues[i];
                    for (const auto& tok : forwardRows[i]) {
                        bifOut << " " << std::setw(18) << tok;
                    }
                    bifOut << " " << std::setw(18) << 1 << "\n";
                }
            }
            for (std::size_t i = 0; i < points; ++i) {
                if (!backwardRows[i].empty()) {
                    bifOut << std::setw(18) << std::setprecision(12) << std::scientific << scanValues[points - 1 - i];
                    for (const auto& tok : backwardRows[i]) {
                        bifOut << " " << std::setw(18) << tok;
                    }
                    bifOut << " " << std::setw(18) << -1 << "\n";
                }
            }

            // === Write BNG2-compatible per-observable <prefix>_bifurcation_<obs>.scan files ===
            for (std::size_t colIdx = 0; colIdx < obsHeaders.size(); ++colIdx) {
                const auto& obsName = obsHeaders[colIdx];
                const auto scanPath = resolveConfinedOutputPath(
                    sourcePath, prefix + "_bifurcation_" + obsName + ".scan", "bifurcate");
                std::ofstream scanOut(scanPath);
                if (!scanOut) {
                    throw std::runtime_error("Failed to open " + scanPath.string() + " for writing");
                }
                scanOut << "#" << std::setw(15) << parameterName
                        << " " << std::setw(16) << (obsName + "_fwd")
                        << " " << std::setw(16) << (obsName + "_bwd") << "\n";
                for (std::size_t i = 0; i < points; ++i) {
                    const std::size_t bwdIdx = points - 1 - i;
                    if (colIdx < forwardRows[i].size() && colIdx < backwardRows[bwdIdx].size()) {
                        scanOut << "  " << std::setw(14) << std::setprecision(8) << std::scientific << scanValues[i]
                                << "  " << std::setw(16) << forwardRows[i][colIdx]
                                << "  " << std::setw(16) << backwardRows[bwdIdx][colIdx] << "\n";
                    }
                }
            }

            if (verbose) {
                std::cerr << "[bng_cpp] Wrote bifurcation diagram to " << bifurcationPath << "\n";
            }

            continue;
        }

        if (actionName == "generate_hybrid_model") {
            engine::HybridModelGenerator::Options hppOpts;

            static const std::set<std::string> hppOptionNames = {
                "actions", "execute", "exact", "overwrite", "prefix",
                "safe", "suffix", "verbose"};
            for (const auto& [key, value] : action.arguments) {
                (void)value;
                if (hppOptionNames.find(key) == hppOptionNames.end()) {
                    throw std::runtime_error(
                        "Unrecognized option " + key +
                        " in call to generate_hybrid_model");
                }
            }

            const auto safeText = lowercase(stripQuotes(readArgument(action, "safe", "0")));
            hppOpts.safe = (safeText == "1" || safeText == "true");
            if (action.arguments.find("exact") != action.arguments.end()) {
                std::cerr << "WARNING: The 'exact' option has been renamed 'safe'; "
                             "please use 'safe' in the future.\n";
                const auto exactText =
                    lowercase(stripQuotes(readArgument(action, "exact", "0")));
                hppOpts.safe = hppOpts.safe || exactText == "1" || exactText == "true";
            }

            const auto executeText = lowercase(stripQuotes(readArgument(action, "execute", "0")));
            hppOpts.execute = (executeText == "1" || executeText == "true");

            const auto overwriteText = lowercase(stripQuotes(readArgument(action, "overwrite", "0")));
            hppOpts.overwrite = (overwriteText == "1" || overwriteText == "true");

            const auto verboseText = lowercase(stripQuotes(readArgument(action, "verbose", "0")));
            hppOpts.verbose = (verboseText == "1" || verboseText == "true");

            const auto prefixText = stripQuotes(readArgument(action, "prefix", ""));
            if (!prefixText.empty()) {
                hppOpts.prefix = prefixText;
            }

            const auto suffixText = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffixText.empty()) {
                hppOpts.suffix = suffixText;
            }
            {
                const std::string effectivePrefix = hppOpts.prefix.empty()
                    ? defaultModelPrefix(model, sourcePath)
                    : hppOpts.prefix;
                const std::string effectiveSuffix = hppOpts.suffix.empty()
                    ? std::string("hpp")
                    : hppOpts.suffix;
                if (effectiveSuffix.find('/') != std::string::npos ||
                    effectiveSuffix.find('\\') != std::string::npos ||
                    effectiveSuffix.find("..") != std::string::npos ||
                    effectiveSuffix == ".") {
                    throw std::runtime_error(
                        "generate_hybrid_model: suffix '" + effectiveSuffix +
                        "' must not contain path separators or parent directory traversal");
                }
                (void)resolveConfinedOutputPath(
                    sourcePath, effectivePrefix, "generate_hybrid_model");
                const auto confinedHybridPath = resolveConfinedOutputPath(
                    sourcePath, effectivePrefix + "_" + effectiveSuffix + ".bngl",
                    "generate_hybrid_model");
                const auto confinedPrefix = confinedHybridPath.parent_path() /
                    std::filesystem::path(effectivePrefix).filename();
                (void)resolveConfinedOutputPath(
                    sourcePath, confinedPrefix.string() + "_" + effectiveSuffix + ".bngl",
                    "generate_hybrid_model");
                if (!confinedHybridPath.parent_path().empty()) {
                    std::filesystem::create_directories(confinedHybridPath.parent_path());
                }
                hppOpts.prefix = confinedPrefix.string();
                hppOpts.suffix = effectiveSuffix;
            }

            const auto tEndText = readArgument(action, "t_end", "");
            if (!tEndText.empty()) {
                hppOpts.tEnd = parseScalarValue(tEndText, model);
            }
            const auto nStepsText = readArgument(action, "n_steps", "");
            if (!nStepsText.empty()) {
                hppOpts.nSteps = parseBoundedInt<std::size_t>(
                    nStepsText, model, 1, kMaxSimSteps, "n_steps");
            }

            const auto actionsText = readArgument(action, "actions", "");
            if (!actionsText.empty()) {
                hppOpts.actions = parseQuotedStringList(actionsText, "actions");
                if (hppOpts.actions.size() == 1 &&
                    hppOpts.actions.front() == "__BNG3_EMPTY_HYBRID_ACTION_LIST__") {
                    hppOpts.actions.clear();
                }
            }

            engine::HybridModelGenerator gen(model);
            auto genResult = gen.generate(sourcePath, hppOpts);

            if (verbose) {
                std::cerr << "[bng_cpp] generate_hybrid_model: "
                          << genResult.nMoleculeTypes << " molecule types, "
                          << genResult.nPopulationTypes << " population types, "
                          << genResult.nSeedSpecies << " seed species, "
                          << genResult.nRules << " rules\n";
                std::cerr << "[bng_cpp] Wrote hybrid model: " << genResult.hybridBnglPath << "\n";
            }

            // Optionally execute the hybrid model.
            //
            // `execute=>1` runs the requested actions on the hybrid model,
            // as BNG2 does (bng2/Perl2/BNGAction.pm executes the `actions`
            // list against the generated hybrid model).  It must not run the
            // original model: the hybrid model is a population/particle
            // artifact whose population semantics are executed by NFsim. It
            // must not run the original model, which would silently change
            // the model's meaning. NFsim is permitted for HPP execution;
            // finite-network solvers remain unsupported.
            if (hppOpts.execute) {
                for (const auto& requested : hppOpts.actions) {
                    const std::string name = hybridActionName(requested);
                    if (isHybridSimulationAction(name) &&
                        !isHybridNfsimAction(requested) &&
                        !(name == "simulate_protocol" &&
                          isHybridNfsimProtocol(model))) {
                        throw std::runtime_error(
                            "generate_hybrid_model: execute=>1 requested the action '" +
                            name + "' on the generated hybrid model, but hybrid "
                            "population execution refinement is not supported; the "
                            "hybrid model was generated at " +
                            genResult.hybridBnglPath +
                            " and no simulation output was produced for it");
                    }
                }
                auto hybridModel =
                    bng::parser::parseModelFromFile(genResult.hybridBnglPath);
                if (!hybridModel) {
                    throw std::runtime_error(
                        "generate_hybrid_model: the generated hybrid model could "
                        "not be read back: " + genResult.hybridBnglPath);
                }
                if (verbose) {
                    std::cerr << "[bng_cpp] generate_hybrid_model: execute=1, "
                              << "running the requested actions on the hybrid model "
                              << genResult.hybridBnglPath << "\n";
                }
                bng::actions::ActionDispatch::execute(
                    *hybridModel, genResult.hybridBnglPath, verbose,
                    state.outputBaseSourcePath.parent_path(),
                    state.inputReadPolicy.allowExternalReads,
                    state.inputReadPolicy.confineExternalAbsolute);
            }
            continue;
        }

        if (actionName == "writefile") {
            auto format = lowercase(stripQuotes(readArgument(action, "format", "")));
            if (format.empty()) format = "net";

            std::string extension;
            if (format == "net") {
                extension = ".net";
            } else if (format == "xml" || format == "sbml") {
                extension = ".xml";
            } else if (format == "bngl") {
                extension = ".bngl";
            } else if (format == "ssc") {
                extension = ".rxn";
            } else if (format == "mfile") {
                extension = ".m";
            } else if (format == "mexfile") {
                extension = "_mex.c";
            } else if (format == "mdl") {
                extension = ".mdl";
            } else {
                throw std::runtime_error("writeFile: unknown format '" + format + "'");
            }

            const bool includeNetwork = parseBoolean(
                readArgument(action, "include_network", format == "xml" ? "0" : "1"),
                format != "xml");
            const bool includeModel = parseBoolean(
                readArgument(action, "include_model", "1"), true);
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            if (format != "bngl" && format != "xml") {
                ensureNetwork();
            } else if (includeNetwork) {
                ensureNetwork();
            }

            auto prefixText = stripQuotes(
                readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (prefixText.empty()) {
                prefixText = defaultModelPrefix(model, sourcePath);
            }
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            std::string rawTarget = prefixText;
            if (!suffix.empty()) {
                rawTarget += "_" + suffix;
            }
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, rawTarget + extension, "writeFile").string();
            const bool overwrite = parseBoolean(
                readArgument(action, "overwrite", "0"));
            if (!overwrite && std::filesystem::exists(outputPath)) {
                throw std::runtime_error(
                    "writeFile: file exists: " + outputPath +
                    "; set overwrite=>1 to replace it");
            }

            const bool evaluateExpressions = parseBoolean(
                readArgument(action, "evaluate_expressions", "0"));
            if (format == "net" || (format == "bngl" && !includeModel && includeNetwork)) {
                io::NetWriterOptions options;
                options.evaluateExpressions = evaluateExpressions;
                writeNetworkAt(outputPath, options);
            } else {
                std::string content;
                if (format == "xml") {
                    content = io::XmlWriter::write(
                        model, (includeNetwork && network.has_value()) ? &(*network) : nullptr);
                } else if (format == "sbml") {
                    io::SbmlWriter::Options options;
                    options.level = parseBoundedInt<int>(
                        readArgument(action, "level", "2"), model,
                        1, std::numeric_limits<int>::max(), "level");
                    options.version = parseBoundedInt<int>(
                        readArgument(action, "version", options.level == 3 ? "2" : "3"), model,
                        1, std::numeric_limits<int>::max(), "version");
                    options.networksExport = true;
                    options.startTime = parseScalarValue(
                        readArgument(action, "t_start", "0"), model);
                    content = writeSbmlWithPreSimSnapshot(options);
                } else if (format == "bngl") {
                    io::BnglWriter::Options options;
                    options.evaluateExpressions = evaluateExpressions;
                    if (!includeModel) {
                        ast::Model paramsOnly;
                        paramsOnly.setModelName(model.getModelName());
                        for (const auto& param : model.getParameters().all()) {
                            paramsOnly.addParameter(param);
                        }
                        paramsOnly.updateParameters(model.getParameters());
                        content = io::BnglWriter::write(paramsOnly, nullptr, options);
                    } else {
                        content = io::BnglWriter::write(
                            model,
                            (includeNetwork && network.has_value()) ? &(*network) : nullptr,
                            options);
                        if ((network.has_value() && hasNetworkConcentrationOverrides()) ||
                            nfSpeciesState.has_value()) {
                            auto formatAmt = [](double amount) {
                                std::ostringstream oss;
                                if (std::floor(amount) == amount &&
                                    std::abs(amount) <= 9007199254740992.0) {
                                    oss << static_cast<long long>(amount);
                                } else {
                                    oss << std::setprecision(17) << amount;
                                }
                                return oss.str();
                            };
                            const bool liveUnitsActive =
                                compile::unitMode(model) != compile::UnitMode::Off ||
                                !model.getUnitDefaults().empty();
                            std::ostringstream seedBlock;
                            seedBlock << "begin seed species\n";
                            if (network.has_value() && hasNetworkConcentrationOverrides()) {
                                const auto seedCount = model.getSeedSpecies().size();
                                for (std::size_t i = 0; i < network->species.size(); ++i) {
                                    const auto& sp = network->species.get(i);
                                    const bool hasExpr = activeConcExpressions.count(i) > 0;
                                    const bool hasNum = i < activeNumericOverrides.size() &&
                                        activeNumericOverrides[i];
                                    if (i >= seedCount && sp.getAmount() == 0.0 &&
                                        !sp.isConstant() && !hasExpr && !hasNum) {
                                        continue;
                                    }
                                    seedBlock << "  ";
                                    if (!sp.getCompartment().empty()) {
                                        seedBlock << "@" << sp.getCompartment() << ":";
                                    }
                                    if (sp.isConstant()) seedBlock << "$";
                                    seedBlock << sp.getSpeciesGraph().toString() << " ";
                                    if (hasExpr && !evaluateExpressions) {
                                        seedBlock << activeConcExpressions.at(i).toString();
                                    } else if (hasExpr || hasNum || i >= seedCount || evaluateExpressions) {
                                        seedBlock << formatAmt(sp.getAmount());
                                        if (liveUnitsActive) {
                                            seedBlock << " [item]";
                                        }
                                    } else {
                                        const auto& origSeed = model.getSeedSpecies()[i];
                                        seedBlock << origSeed.getAmount().toString();
                                        if (origSeed.hasUnit()) {
                                            seedBlock << " [" << origSeed.getUnitName() << "]";
                                        }
                                    }
                                    seedBlock << "\n";
                                }
                            } else if (nfSpeciesState.has_value()) {
                                for (const auto& entry : *nfSpeciesState) {
                                    seedBlock << "  ";
                                    if (!entry.compartment.empty() &&
                                        entry.pattern.find('@') == std::string::npos) {
                                        seedBlock << "@" << entry.compartment << ":";
                                    }
                                    if (entry.constant) seedBlock << "$";
                                    seedBlock << entry.pattern << " ";
                                    if (entry.symbolicAmount.has_value() && !evaluateExpressions) {
                                        seedBlock << entry.symbolicAmount->toString();
                                    } else {
                                        seedBlock << formatAmt(entry.amount);
                                        if (liveUnitsActive) {
                                            seedBlock << " [item]";
                                        }
                                    }
                                    seedBlock << "\n";
                                }
                            }
                            seedBlock << "end seed species\n";
                            const auto beginPos = content.find("begin seed species");
                            if (beginPos != std::string::npos) {
                                const auto endPos = content.find("end seed species", beginPos);
                                if (endPos != std::string::npos) {
                                    auto afterEnd = endPos + std::string("end seed species").size();
                                    if (afterEnd < content.size() && content[afterEnd] == '\n') {
                                        ++afterEnd;
                                    }
                                    content.replace(beginPos, afterEnd - beginPos, seedBlock.str());
                                }
                            }
                        }
                    }
                } else if (format == "mfile") {
                    io::MatlabWriter::Options mOpts;
                    const auto tStartText = readArgument(action, "t_start", "");
                    if (!tStartText.empty()) mOpts.tStart = parseScalarValue(tStartText, model);
                    const auto tEndText = readArgument(action, "t_end", "");
                    if (!tEndText.empty()) mOpts.tEnd = parseScalarValue(tEndText, model);
                    const auto nStepsText = readArgument(action, "n_steps", "");
                    if (!nStepsText.empty()) {
                        mOpts.nSteps = parseBoundedInt<std::size_t>(
                            nStepsText, model, 1, kMaxSimSteps, "n_steps");
                    }
                    content = io::MatlabWriter::write(model, *network, mOpts);
                } else if (format == "mexfile") {
                    io::MexWriter::Options mexOpts;
                    const auto tStartText = readArgument(action, "t_start", "");
                    if (!tStartText.empty()) mexOpts.tStart = parseScalarValue(tStartText, model);
                    const auto tEndText = readArgument(action, "t_end", "");
                    if (!tEndText.empty()) mexOpts.tEnd = parseScalarValue(tEndText, model);
                    const auto nStepsText = readArgument(action, "n_steps", "");
                    if (!nStepsText.empty()) {
                        mexOpts.nSteps = parseBoundedInt<std::size_t>(
                            nStepsText, model, 1, kMaxSimSteps, "n_steps");
                    }
                    content = io::MexWriter::write(model, *network, mexOpts);
                } else if (format == "mdl") {
                    content = io::MdlWriter::write(model, *network);
                } else {
                    content = io::SscWriter::write(model, *network);
                }

                std::ofstream outFile(outputPath);
                if (!outFile) {
                    throw std::runtime_error(
                        "writeFile: failed to open output file: " + outputPath);
                }
                outFile << content;
                if (!outFile) {
                    throw std::runtime_error(
                        "writeFile: failed to write output file: " + outputPath);
                }
            }
            if (verbose) {
                std::cerr << "[bng_cpp] writeFile format=" << format
                          << " path=" << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writexml") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            // Write XML without network (NFsim XML format doesn't require generated network)
            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".xml", "writeXML");
            const auto xmlContent = io::XmlWriter::write(model, network.has_value() ? &(*network) : nullptr);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << xmlContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote XML to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writebngl" || actionName == "writemodel") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            const bool includeNetwork = parseBoolean(
                readArgument(action, "include_network", "0"), false);
            const bool includeModel = parseBoolean(
                readArgument(action, "include_model", "1"), true);
            const bool evaluateExpressions = parseBoolean(
                readArgument(action, "evaluate_expressions", "0"), false);
            const bool overwrite = parseBoolean(
                readArgument(action, "overwrite", "0"), false);

            if (includeNetwork) {
                ensureNetwork();
            }

            io::BnglWriter::Options opts;
            opts.includeComments = true;
            opts.includeActions = false;
            opts.evaluateExpressions = evaluateExpressions;

            const auto rawPrefix = stripQuotes(readArgument(action, "prefix", ""));
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            std::string outName = rawPrefix.empty() ? defaultModelPrefix(model, sourcePath) : rawPrefix;
            if (!suffix.empty()) {
                outName += "_" + suffix;
            } else if (rawPrefix.empty() && model.getModelName().empty()) {
                outName += "_out";
            }
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".bngl", action.name);
            if (!overwrite && std::filesystem::exists(outputPath)) {
                throw std::runtime_error(
                    action.name + ": file exists: " + outputPath.string() +
                    "; set overwrite=>1 to replace it");
            }

            if (!includeModel && includeNetwork) {
                io::NetWriterOptions netOpts;
                netOpts.evaluateExpressions = evaluateExpressions;
                writeNetworkAt(outputPath, netOpts);
            } else {
                std::string bnglContent;
                if (!includeModel) {
                    ast::Model paramsOnly;
                    paramsOnly.setModelName(model.getModelName());
                    for (const auto& param : model.getParameters().all()) {
                        paramsOnly.addParameter(param);
                    }
                    paramsOnly.updateParameters(model.getParameters());
                    bnglContent = io::BnglWriter::write(paramsOnly, nullptr, opts);
                } else {
                    bnglContent = io::BnglWriter::write(
                        model,
                        ((includeNetwork || loadedNetData.has_value()) && network.has_value())
                            ? &(*network)
                            : nullptr,
                        opts);
                    if ((network.has_value() && hasNetworkConcentrationOverrides()) ||
                        nfSpeciesState.has_value()) {
                        auto formatAmt = [](double amount) {
                            std::ostringstream oss;
                            if (std::floor(amount) == amount &&
                                std::abs(amount) <= 9007199254740992.0) {
                                oss << static_cast<long long>(amount);
                            } else {
                                oss << std::setprecision(17) << amount;
                            }
                            return oss.str();
                        };
                        const bool liveUnitsActive =
                            compile::unitMode(model) != compile::UnitMode::Off ||
                            !model.getUnitDefaults().empty();
                        std::ostringstream seedBlock;
                        seedBlock << "begin seed species\n";
                        if (network.has_value() && hasNetworkConcentrationOverrides()) {
                            const auto seedCount = model.getSeedSpecies().size();
                            for (std::size_t i = 0; i < network->species.size(); ++i) {
                                const auto& sp = network->species.get(i);
                                const bool hasExpr = activeConcExpressions.count(i) > 0;
                                const bool hasNum = i < activeNumericOverrides.size() &&
                                    activeNumericOverrides[i];
                                if (i >= seedCount && sp.getAmount() == 0.0 &&
                                    !sp.isConstant() && !hasExpr && !hasNum) {
                                    continue;
                                }
                                seedBlock << "  ";
                                if (!sp.getCompartment().empty()) {
                                    seedBlock << "@" << sp.getCompartment() << ":";
                                }
                                if (sp.isConstant()) seedBlock << "$";
                                seedBlock << sp.getSpeciesGraph().toString() << " ";
                                if (hasExpr && !evaluateExpressions) {
                                    seedBlock << activeConcExpressions.at(i).toString();
                                } else if (hasExpr || hasNum || i >= seedCount || evaluateExpressions) {
                                    seedBlock << formatAmt(sp.getAmount());
                                    if (liveUnitsActive) {
                                        seedBlock << " [item]";
                                    }
                                } else {
                                    const auto& origSeed = model.getSeedSpecies()[i];
                                    seedBlock << origSeed.getAmount().toString();
                                    if (origSeed.hasUnit()) {
                                        seedBlock << " [" << origSeed.getUnitName() << "]";
                                    }
                                }
                                seedBlock << "\n";
                            }
                        } else if (nfSpeciesState.has_value()) {
                            for (const auto& entry : *nfSpeciesState) {
                                seedBlock << "  ";
                                if (!entry.compartment.empty() &&
                                    entry.pattern.find('@') == std::string::npos) {
                                    seedBlock << "@" << entry.compartment << ":";
                                }
                                if (entry.constant) seedBlock << "$";
                                seedBlock << entry.pattern << " ";
                                if (entry.symbolicAmount.has_value() && !evaluateExpressions) {
                                    seedBlock << entry.symbolicAmount->toString();
                                } else {
                                    seedBlock << formatAmt(entry.amount);
                                    if (liveUnitsActive) {
                                        seedBlock << " [item]";
                                    }
                                }
                                seedBlock << "\n";
                            }
                        }
                        seedBlock << "end seed species\n";
                        const auto beginPos = bnglContent.find("begin seed species");
                        if (beginPos != std::string::npos) {
                            const auto endPos = bnglContent.find("end seed species", beginPos);
                            if (endPos != std::string::npos) {
                                auto afterEnd = endPos + std::string("end seed species").size();
                                if (afterEnd < bnglContent.size() && bnglContent[afterEnd] == '\n') {
                                    ++afterEnd;
                                }
                                bnglContent.replace(beginPos, afterEnd - beginPos, seedBlock.str());
                            }
                        }
                    }
                }
                std::ofstream outFile(outputPath);
                if (!outFile) {
                    throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
                }
                outFile << bnglContent;
            }
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote BNGL to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writesbml") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            ensureNetwork();
            io::SbmlWriter::Options sbmlOpts;
            sbmlOpts.level = parseBoundedInt<int>(
                readArgument(action, "level", "2"), model,
                1, std::numeric_limits<int>::max(), "level");
            sbmlOpts.version = parseBoundedInt<int>(
                readArgument(action, "version", sbmlOpts.level == 3 ? "2" : "3"), model,
                1, std::numeric_limits<int>::max(), "version");  // Perl default: L2V3
            sbmlOpts.networksExport = true;
            sbmlOpts.startTime = parseScalarValue(
                readArgument(action, "t_start", "0"), model);

            auto prefix = stripQuotes(
                readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (prefix.empty()) prefix = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", "sbml"));
            const auto outputStem =
                suffix.empty() ? prefix : prefix + "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outputStem + ".xml", "writeSBML");
            const auto sbmlContent = writeSbmlWithPreSimSnapshot(sbmlOpts);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << sbmlContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote SBML to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writesbmlmulti") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            auto prefix = stripQuotes(
                readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (prefix.empty()) prefix = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", "sbml_multi"));
            const auto outputStem =
                suffix.empty() ? prefix : prefix + "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outputStem + ".xml", "writeSBMLMulti");
            io::SbmlMultiWriter::Options multiOpts;
            const auto multiContent = io::SbmlMultiWriter::write(model, multiOpts);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << multiContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote SBML Multi to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writemfile" || actionName == "writemfile_all") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            ensureNetwork();
            io::MatlabWriter::Options mOpts;
            // Parse action arguments for writeMfile options
            const auto tStartText = readArgument(action, "t_start", "");
            if (!tStartText.empty()) mOpts.tStart = parseScalarValue(tStartText, model);
            const auto tEndText = readArgument(action, "t_end", "");
            if (!tEndText.empty()) mOpts.tEnd = parseScalarValue(tEndText, model);
            const auto nStepsText = readArgument(action, "n_steps", "");
            if (!nStepsText.empty()) {
                mOpts.nSteps = parseBoundedInt<std::size_t>(
                    nStepsText, model, 1, kMaxSimSteps, "n_steps");
            }
            const auto atolText2 = readArgument(action, "atol", "");
            if (!atolText2.empty()) mOpts.atol = parseScalarValue(atolText2, model);
            const auto rtolText2 = readArgument(action, "rtol", "");
            if (!rtolText2.empty()) mOpts.rtol = parseScalarValue(rtolText2, model);
            const auto maxOrderText = readArgument(action, "max_order", readArgument(action, "maxOrder", ""));
            if (!maxOrderText.empty()) {
                mOpts.maxOrder = parseBoundedInt<int>(
                    maxOrderText, model, 1, std::numeric_limits<int>::max(), "max_order");
            }
            const auto statsText = lowercase(stripQuotes(readArgument(action, "stats", "0")));
            mOpts.stats = (statsText == "1" || statsText == "on" || statsText == "true");
            const auto bdfText = lowercase(stripQuotes(readArgument(action, "bdf", "0")));
            mOpts.bdf = (bdfText == "1" || bdfText == "on" || bdfText == "true");
            const auto maxStepText = readArgument(action, "max_step", "");
            if (!maxStepText.empty()) mOpts.maxStep = parseScalarValue(maxStepText, model);

            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".m", action.name);
            const auto mContent = io::MatlabWriter::write(model, *network, mOpts);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << mContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote MATLAB to " << outputPath << "\n";
            }
            if (actionName == "writemfile_all") {
                const auto baseDir = outputPath.parent_path();
                const auto filebase = outputPath.stem().string();
                const auto initPath = resolveConfinedOutputPath(
                    sourcePath, baseDir / ("initSpecies_" + filebase + ".m"), action.name);
                const auto modelPath = resolveConfinedOutputPath(
                    sourcePath, baseDir / ("bngModel_" + filebase + ".m"), action.name);
                {
                    std::ofstream initOut(initPath);
                    if (!initOut) {
                        throw std::runtime_error("Failed to open " + initPath.string() + " for writing");
                    }
                    initOut << io::MatlabWriter::writeInitSpecies(model, *network);
                }
                {
                    std::ofstream modelOut(modelPath);
                    if (!modelOut) {
                        throw std::runtime_error("Failed to open " + modelPath.string() + " for writing");
                    }
                    modelOut << io::MatlabWriter::writeBngModel(model, *network, filebase);
                }
                if (verbose) {
                    std::cerr << "[bng_cpp] Wrote MATLAB toolbox files to " << initPath << " and " << modelPath << "\n";
                }
            }
            continue;
        }

        if (actionName == "writecppfile") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            ensureNetwork();
            io::CppExportWriter::Options cppOpts;
            const auto tStartText = readArgument(action, "t_start", "");
            if (!tStartText.empty()) cppOpts.tStart = parseScalarValue(tStartText, model);
            const auto tEndText = readArgument(action, "t_end", "");
            if (!tEndText.empty()) cppOpts.tEnd = parseScalarValue(tEndText, model);
            const auto nStepsText = readArgument(action, "n_steps", "");
            if (!nStepsText.empty()) {
                cppOpts.nSteps = parseBoundedInt<std::size_t>(
                    nStepsText, model, 1, kMaxSimSteps, "n_steps");
            }
            const auto atolText3 = readArgument(action, "atol", "");
            if (!atolText3.empty()) cppOpts.atol = parseScalarValue(atolText3, model);
            const auto rtolText3 = readArgument(action, "rtol", "");
            if (!rtolText3.empty()) cppOpts.rtol = parseScalarValue(rtolText3, model);
            const auto maxNumStepsText = readArgument(action, "max_num_steps", "");
            if (!maxNumStepsText.empty()) {
                cppOpts.maxNumSteps = parseBoundedInt<int>(
                    maxNumStepsText, model, 0, std::numeric_limits<int>::max(), "max_num_steps");
            }
            const auto maxErrText = readArgument(action, "max_err_test_fails", "");
            if (!maxErrText.empty()) {
                cppOpts.maxErrTestFails = parseBoundedInt<int>(
                    maxErrText, model, 0, std::numeric_limits<int>::max(), "max_err_test_fails");
            }
            const auto maxConvText = readArgument(action, "max_conv_fails", "");
            if (!maxConvText.empty()) {
                cppOpts.maxConvFails = parseBoundedInt<int>(
                    maxConvText, model, 0, std::numeric_limits<int>::max(), "max_conv_fails");
            }
            const auto maxStepText3 = readArgument(action, "max_step", "");
            if (!maxStepText3.empty()) cppOpts.maxStep = parseScalarValue(maxStepText3, model);
            const auto stiffText = lowercase(stripQuotes(readArgument(action, "stiff", "1")));
            cppOpts.stiff = (stiffText != "0" && stiffText != "false" && stiffText != "off");
            const auto sparseText = lowercase(stripQuotes(readArgument(action, "sparse", "0")));
            cppOpts.sparse = (sparseText == "1" || sparseText == "on" || sparseText == "true");

            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            outName += "_cvode";
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".h", "writeCppfile");
            const auto cppContent = io::CppExportWriter::write(model, *network, cppOpts);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << cppContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote C++ CVODE header to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writecpyfile") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            ensureNetwork();
            io::PythonExportWriter::Options pyOpts;
            const auto tStartText = readArgument(action, "t_start", "");
            if (!tStartText.empty()) pyOpts.tStart = parseScalarValue(tStartText, model);
            const auto tEndText = readArgument(action, "t_end", "");
            if (!tEndText.empty()) pyOpts.tEnd = parseScalarValue(tEndText, model);
            const auto nStepsText = readArgument(action, "n_steps", "");
            if (!nStepsText.empty()) {
                pyOpts.nSteps = parseBoundedInt<std::size_t>(
                    nStepsText, model, 1, kMaxSimSteps, "n_steps");
            }
            const auto atolText4 = readArgument(action, "atol", "");
            if (!atolText4.empty()) pyOpts.atol = parseScalarValue(atolText4, model);
            const auto rtolText4 = readArgument(action, "rtol", "");
            if (!rtolText4.empty()) pyOpts.rtol = parseScalarValue(rtolText4, model);
            const auto maxStepText4 = readArgument(action, "max_step", "");
            if (!maxStepText4.empty()) {
                pyOpts.maxStep = parseScalarValue(maxStepText4, model);
                if (!std::isfinite(pyOpts.maxStep) || pyOpts.maxStep < 0.0) {
                    throw std::runtime_error("writeCPYfile: max_step must be finite and non-negative");
                }
            }
            const auto maxNumStepsText4 = readArgument(action, "max_num_steps", "");
            if (!maxNumStepsText4.empty()) {
                pyOpts.maxNumSteps = parseBoundedInt<int>(
                    maxNumStepsText4, model, 0, std::numeric_limits<int>::max(), "max_num_steps");
            }
            const auto stiffText4 = lowercase(stripQuotes(readArgument(action, "stiff", "")));
            if (!stiffText4.empty()) {
                pyOpts.stiff = !(stiffText4 == "0" || stiffText4 == "false" || stiffText4 == "off");
            }

            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            outName += "_pyode";
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".py", "writeCPYfile");
            const auto pyContent = io::PythonExportWriter::write(model, *network, pyOpts);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << pyContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote Python ODE to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writemexfile") {
            validateTfunInputPaths(
                model, state.inputRootBaseDir, inputSourcePath, state.inputReadPolicy,
                /*requireResolvedExists=*/true);
            ensureNetwork();
            io::MexWriter::Options mexOpts;
            const auto tStartText = readArgument(action, "t_start", "");
            if (!tStartText.empty()) mexOpts.tStart = parseScalarValue(tStartText, model);
            const auto tEndText = readArgument(action, "t_end", "");
            if (!tEndText.empty()) mexOpts.tEnd = parseScalarValue(tEndText, model);
            const auto nStepsText = readArgument(action, "n_steps", "");
            if (!nStepsText.empty()) {
                mexOpts.nSteps = parseBoundedInt<std::size_t>(
                    nStepsText, model, 1, kMaxSimSteps, "n_steps");
            }
            const auto atolText5 = readArgument(action, "atol", "");
            if (!atolText5.empty()) mexOpts.atol = parseScalarValue(atolText5, model);
            const auto rtolText5 = readArgument(action, "rtol", "");
            if (!rtolText5.empty()) mexOpts.rtol = parseScalarValue(rtolText5, model);
            const auto maxNumStepsText5 = readArgument(action, "max_num_steps", "");
            if (!maxNumStepsText5.empty()) {
                mexOpts.maxNumSteps = parseBoundedInt<int>(
                    maxNumStepsText5, model, 0, std::numeric_limits<int>::max(), "max_num_steps");
            }
            const auto maxErrText5 = readArgument(action, "max_err_test_fails", "");
            if (!maxErrText5.empty()) {
                mexOpts.maxErrTestFails = parseBoundedInt<int>(
                    maxErrText5, model, 0, std::numeric_limits<int>::max(), "max_err_test_fails");
            }
            const auto maxConvText5 = readArgument(action, "max_conv_fails", "");
            if (!maxConvText5.empty()) {
                mexOpts.maxConvFails = parseBoundedInt<int>(
                    maxConvText5, model, 0, std::numeric_limits<int>::max(), "max_conv_fails");
            }
            const auto maxStepText5 = readArgument(action, "max_step", "");
            if (!maxStepText5.empty()) mexOpts.maxStep = parseScalarValue(maxStepText5, model);
            const auto stiffText5 = lowercase(stripQuotes(readArgument(action, "stiff", "1")));
            mexOpts.stiff = (stiffText5 != "0" && stiffText5 != "false" && stiffText5 != "off");
            const auto sparseText5 = lowercase(stripQuotes(readArgument(action, "sparse", "0")));
            mexOpts.sparse = (sparseText5 == "1" || sparseText5 == "on" || sparseText5 == "true");

            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            outName += "_mex";
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".c", "writeMEXfile");
            const auto mexContent = io::MexWriter::write(model, *network, mexOpts);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << mexContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote MEX file to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "visualize") {
            const auto helpText = lowercase(stripQuotes(readArgument(action, "help", "0")));
            if (helpText == "1" || helpText == "true" || helpText == "on") {
                std::cout << "graph export help menu: options type=contactmap|regulatory|conventional|compact|reaction_network|ruleviz_pattern|ruleviz_operation|process|rinf|opts, suffix, prefix, help" << std::endl;
                continue;
            }
            const auto vizType = lowercase(stripQuotes(readArgument(action, "type", "contactmap")));
            const auto outputFormat = lowercase(stripQuotes(
                readArgument(action, "outType", readArgument(action, "format", "gml"))));
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            const auto optionsText = readArgument(action, "opts", "");
            if (!optionsText.empty()) {
                // Parse the legacy option-file list even though the native
                // graph writers currently use their own deterministic defaults.
                (void)parseQuotedStringList(optionsText, "visualize opts");
            }

            std::string content;
            std::string extension;
            std::string fileSuffix;

            if (vizType == "contactmap" || vizType == "contact_map") {
                // Contact map (does not require generated network)
                auto contactMap = io::ContactMapWriter::buildContactMap(model);

                if (outputFormat == "dot") {
                    content = io::ContactMapWriter::toDOT(contactMap);
                    extension = ".dot";
                } else {
                    content = io::ContactMapWriter::toGML(contactMap);
                    extension = ".gml";
                }
                fileSuffix = "_contactmap";

            } else if (vizType == "conventional") {
                auto patternGraph = io::RulevizPatternWriter::build(model);
                content = io::RulevizPatternWriter::toGML(patternGraph);
                extension = ".gml";
                fileSuffix = "_conventional";

            } else if (vizType == "compact") {
                auto operationGraph = io::RulevizOperationWriter::build(model);
                content = io::RulevizOperationWriter::toGML(operationGraph);
                extension = ".gml";
                fileSuffix = "_compact";

            } else if (vizType == "regulatory") {
                // Regulatory graph (requires generated network)
                ensureNetwork();
                auto regGraph = io::RegulatoryGraphWriter::build(model, *network);
                content = io::RegulatoryGraphWriter::toGML(regGraph);
                extension = ".gml";
                fileSuffix = "_regulatory";

            } else if (vizType == "reaction_network") {
                // Reaction network graph (requires generated network)
                ensureNetwork();
                auto rxnGraph = io::ReactionNetworkGraphWriter::build(*network);
                content = io::ReactionNetworkGraphWriter::toGML(rxnGraph);
                extension = ".gml";
                fileSuffix = "_reaction_network";

            } else if (vizType == "ruleviz_pattern") {
                // Rule pattern visualization (does not require generated network)
                auto patGraph = io::RulevizPatternWriter::build(model);
                content = io::RulevizPatternWriter::toGML(patGraph);
                extension = ".gml";
                fileSuffix = "_ruleviz_pattern";

            } else if (vizType == "ruleviz_operation") {
                // Rule operation visualization (does not require generated network)
                auto opGraph = io::RulevizOperationWriter::build(model);
                content = io::RulevizOperationWriter::toGML(opGraph);
                extension = ".gml";
                fileSuffix = "_ruleviz_operation";

            } else if (vizType == "process") {
                // Bipartite process graph (requires generated network)
                ensureNetwork();
                auto procGraph = io::ProcessGraphWriter::build(*network);
                content = io::ProcessGraphWriter::toGML(procGraph);
                extension = ".gml";
                fileSuffix = "_process";

            } else if (vizType == "rinf" || vizType == "rule_influence") {
                // Rule influence graph (requires generated network)
                ensureNetwork();
                auto rinfGraph = io::RuleInfluenceGraphWriter::build(*network);
                content = io::RuleInfluenceGraphWriter::toGML(rinfGraph);
                extension = ".gml";
                fileSuffix = "_rinf";

            } else if (vizType == "opts") {
                // Generate visualization options template
                std::ostringstream opts;
                opts << "# BNG2 Visualization Options Template\n";
                opts << "# Generated by bng_cpp\n\n";
                opts << "# Available visualization types:\n";
                opts << "#   contactmap        - Molecule contact map (GML/DOT)\n";
                opts << "#   regulatory         - Regulatory graph (GML)\n";
                opts << "#   reaction_network   - Reaction network graph (GML)\n";
                opts << "#   ruleviz_pattern    - Rule pattern visualization (GML)\n";
                opts << "#   ruleviz_operation  - Rule operation visualization (GML)\n";
                opts << "#   process            - Bipartite process graph (GML)\n";
                opts << "#   rinf               - Rule influence graph (GML)\n";
                opts << "#\n";
                opts << "# Options:\n";
                opts << "#   type => \"contactmap\"    # visualization type\n";
                opts << "#   format => \"gml\"         # output format: gml or dot\n";
                opts << "#   background => \"white\"   # background color\n";
                opts << "#   opts => \"\"              # additional options\n";
                content = opts.str();
                extension = ".txt";
                fileSuffix = "_viz_opts";

            } else {
                throw std::runtime_error(
                    "visualize: unsupported visualization type '" + vizType + "'");
            }

            if (!suffix.empty()) {
                fileSuffix += "_" + suffix;
            }
            auto vizPrefix = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (vizPrefix.empty()) vizPrefix = defaultModelPrefix(model, sourcePath);
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, vizPrefix + fileSuffix + extension, actionName);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << content;

            if (verbose) {
                std::cerr << "[bng_cpp] Wrote " << vizType << " visualization to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writelatex" || actionName == "writelatexfile") {
            ensureNetwork();
            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".tex", action.name);
            const auto latexContent = io::LatexWriter::write(model, *network);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << latexContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote LaTeX to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writemdl") {
            ensureNetwork();
            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            if (!suffix.empty()) outName += "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + ".mdl", "writeMDL");
            const auto mdlContent = io::MdlWriter::write(model, *network);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << mdlContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote MDL to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "writessc" || actionName == "writessccfg") {
            ensureNetwork();
            auto outName = stripQuotes(readArgument(action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (outName.empty()) outName = defaultModelPrefix(model, sourcePath);
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            // BNG2 writes two different artifacts here: `writeSSC` emits a
            // complete .rxn program, while `writeSSCcfg` emits a .cfg holding
            // the parameter block alone (BNGOutput.pm:1288-1369 vs 1371-1397).
            // Emitting the full program under the config name produced the
            // wrong file at the wrong path.
            const bool configOnly = (actionName == "writessccfg");
            if (!suffix.empty()) outName += "_" + suffix;
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, outName + (configOnly ? ".cfg" : ".rxn"), action.name);
            const auto sscContent = configOnly
                ? io::SscWriter::writeConfig(model)
                : io::SscWriter::write(model, *network);
            std::ofstream outFile(outputPath);
            if (!outFile) {
                throw std::runtime_error("Failed to open " + outputPath.string() + " for writing");
            }
            outFile << sscContent;
            if (verbose) {
                std::cerr << "[bng_cpp] Wrote " << (configOnly ? "SSC cfg" : "SSC")
                          << " to " << outputPath << "\n";
            }
            continue;
        }

        if (actionName == "readnfspecies") {
            resetNfStages();
            auto filepath = stripQuotes(readArgument(action, "file", ""));
            if (filepath.empty()) {
                filepath = stripQuotes(readArgument(action, "target",
                    stripQuotes(readArgument(action, "value", ""))));
            }
            if (filepath.empty()) {
                throw std::runtime_error("readNFspecies requires a file path");
            }
            const auto speciesPath = resolveConfinedInputPath(
                state.inputRootBaseDir, inputSourcePath, filepath,
                "readNFspecies", state.inputReadPolicy);
            std::ifstream in(speciesPath);
            if (!in) {
                throw std::runtime_error("Couldn't read from file " + speciesPath.string());
            }
            ensureNetwork();
            for (std::size_t i = 0; i < network->species.size(); ++i) {
                network->species.get(i).setAmount(0.0);
            }
            std::string line;
            while (std::getline(in, line)) {
                const auto hashPos = line.find('#');
                if (hashPos != std::string::npos) line = line.substr(0, hashPos);
                line = trim(line);
                if (line.empty()) continue;
                std::istringstream iss(line);
                std::string spStr, countStr;
                if (!(iss >> spStr >> countStr)) continue;
                const double amount = parseScalarValue(countStr, model);
                if (const auto idx = findSpeciesIndex(*network, spStr, model); idx.has_value()) {
                    network->species.get(*idx).setAmount(
                        network->species.get(*idx).getAmount() + amount);
                }
            }
            markPostSimulationConcentrations();
            continue;
        }

        if (actionName == "codename") {
            const auto requested = stripQuotes(readArgument(action, "value",
                stripQuotes(readArgument(action, "target", ""))));
            if (requested.empty()) {
                throw std::runtime_error("codename argument is empty.");
            }
            throw std::runtime_error(
                "Requested BioNetGen codename " + requested + ". Active version is .");
        }

        if (actionName == "simulate_protocol") {
            const auto& protocol = model.getSimulationProtocol();
            if (protocol.empty()) {
                throw std::runtime_error(
                    "simulate_protocol requires a non-empty protocol block");
            }
            const auto prefixArg = stripQuotes(readArgument(action, "prefix", ""));
            std::optional<std::filesystem::path> prefixOverride;
            if (!prefixArg.empty()) {
                prefixOverride = resolveConfinedOutputPath(
                    sourcePath, prefixArg, "simulate_protocol");
            }
            if (verbose) {
                std::cerr << "[bng_cpp] simulate_protocol: dispatching " << protocol.size() << " protocol actions\n";
            }
            runProtocol(prefixOverride);
            continue;
        }

        if (actionName == "writenetwork" || actionName == "writenet") {
            ensureNetwork();
            auto prefixText = stripQuotes(readArgument(
                action, "prefix", defaultModelPrefix(model, sourcePath)));
            if (prefixText.empty()) {
                prefixText = defaultModelPrefix(model, sourcePath);
            }
            const auto suffix = stripQuotes(readArgument(action, "suffix", ""));
            std::string rawTarget = prefixText;
            if (!suffix.empty()) {
                rawTarget += "_" + suffix;
            }
            const auto outputPath = resolveConfinedOutputPath(
                sourcePath, rawTarget + ".net", action.name).string();
            const bool overwrite = parseBoolean(readArgument(action, "overwrite", "0"));
            if (!overwrite && std::filesystem::exists(outputPath)) {
                throw std::runtime_error(
                    "writeNetwork: file exists: " + outputPath +
                    "; set overwrite=>1 to replace it");
            }
            io::NetWriterOptions options;
            options.evaluateExpressions = parseBoolean(
                readArgument(action, "evaluate_expressions", "1"), true);
            writeNetworkAt(outputPath, options);
            continue;
        }

        throw std::runtime_error("Unknown action: " + action.name);
    }
}

} // namespace

std::recursive_mutex& nfsimGlobalMutex() {
    static std::recursive_mutex mutex;
    return mutex;
}

std::filesystem::path resolveConfinedModelTfunPath(
    const std::string& rawPath,
    const std::filesystem::path& baseDir) {
    if (rawPath.empty()) {
        throw std::runtime_error("tfun: input path must not be empty");
    }
    const std::filesystem::path raw(rawPath);
    if (baseDir.empty()) {
        return raw;
    }
    const InputReadPolicy strictPolicy{
        /*allowExternalReads=*/false,
        /*confineExternalAbsolute=*/true,
    };
    const auto resolved = resolveConfinedInputPath(
        baseDir, baseDir / "model.bngl", raw, "tfun", strictPolicy);
    std::error_code ec;
    if (!std::filesystem::exists(resolved, ec) || ec) {
        throw std::runtime_error(
            "tfun: input file '" + rawPath + "' not found at confined path '" +
            resolved.string() + "'");
    }
    return resolved;
}

void validateConfinedModelTfunPaths(
    const ast::Model& model,
    const std::filesystem::path& baseDir) {
    if (baseDir.empty()) {
        return;
    }
    for (const auto& reference : findTfunReferences(model)) {
        (void)resolveConfinedModelTfunPath(reference.path, baseDir);
    }
}

struct ActionSession::Impl {
    ActionExecutionState state;
};

ActionSession::ActionSession() : impl_(std::make_unique<Impl>()) {}
ActionSession::~ActionSession() = default;
ActionSession::ActionSession(ActionSession&&) noexcept = default;
ActionSession& ActionSession::operator=(ActionSession&&) noexcept = default;

void ActionSession::reset() {
    impl_ = std::make_unique<Impl>();
}

void ActionDispatch::execute(ast::Model& model,
                             const std::filesystem::path& sourcePath,
                             ActionSession& session,
                             bool verbose,
                             const std::filesystem::path& outputDirectory,
                             bool allowExternalReads,
                             bool confineExternalAbsoluteReads) {
    if (!session.impl_) {
        session.impl_ = std::make_unique<ActionSession::Impl>();
    }
    auto& state = session.impl_->state;
    state.mem.quitRequested = false;
    state.mem.truncated = false;
    state.mem.stoppedByCondition = false;
    state.mem.truncationReason.clear();
    state.mem.lastValidTime.reset();
    if (!outputDirectory.empty()) {
        const auto modelName = sourcePath.filename();
        state.outputBaseSourcePath = outputDirectory /
            (modelName.empty() ? std::filesystem::path("model.bngl") : modelName);
    } else {
        state.outputBaseSourcePath = sourcePath;
    }
    state.inputRootBaseDir = sourcePath.has_parent_path()
        ? sourcePath.parent_path()
        : std::filesystem::current_path();
    state.inputReadPolicy.allowExternalReads = allowExternalReads;
    state.inputReadPolicy.confineExternalAbsolute =
        confineExternalAbsoluteReads || !outputDirectory.empty();
    executeActionsWithState(model, sourcePath, verbose, state);
}

void ActionDispatch::execute(ast::Model& model,
                             const std::filesystem::path& sourcePath,
                             bool verbose,
                             const std::filesystem::path& outputDirectory,
                             bool allowExternalReads,
                             bool confineExternalAbsoluteReads) {
    ActionSession session;
    execute(model, sourcePath, session, verbose, outputDirectory,
            allowExternalReads, confineExternalAbsoluteReads);
}

} // namespace bng::actions
