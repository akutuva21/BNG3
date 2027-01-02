#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "SscWriter.hpp"
#include "engine/NetworkGenerator.hpp"

#include "EnergyExportGuard.hpp"
#include "NetWriter.hpp"
#include "engine/DelayedSemanticsGuard.hpp"

#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace bng::io {

namespace {
bool isValidSscIdentifier(const std::string& name) {
    if (name.empty()) return false;
    const unsigned char first = static_cast<unsigned char>(name[0]);
    if (std::isalpha(first) == 0 && first != '_') return false;
    return std::all_of(name.begin() + 1, name.end(), [](unsigned char c) {
        return std::isalnum(c) != 0 || c == '_';
    });
}

std::string sanitizeLineComment(std::string text) {
    for (char& ch : text) {
        if (ch == '\r' || ch == '\n') ch = ' ';
    }
    return text;
}
} // namespace

std::string SscWriter::writeConfig(const ast::Model& model) {
    requireNoEnergySemantics(model, "SSC");
    compile::requireNoNativeEvents(model, "SSC export");
    std::ostringstream out;
    out << "# SSC cfg file for model " << sanitizeLineComment(model.getModelName())
        << " created by BioNetGen\n";
    for (const auto& param : model.getParameters().all()) {
        if (model.getParameters().isTimeDependent(param.getName())) {
            throw std::runtime_error(
                "SSC export does not support time-dependent parameter '" +
                param.getName() + "'");
        }
        if (!isValidSscIdentifier(param.getName())) {
            throw std::runtime_error(
                "SSC export: invalid parameter identifier '" + param.getName() + "'");
        }
        const double val = param.getValue();
        if (!std::isfinite(val)) {
            throw std::runtime_error(
                "SSC export requires finite value for parameter '" +
                param.getName() + "'");
        }
        out << "const " << param.getName() << " = "
            << std::setprecision(15) << val << ";\n";
    }
    return out.str();
}


std::string SscWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network) {
    engine::requireNoDelayedSemantics(model, network, "SSC export");
    requireNoEnergySemantics(model, "SSC");
    compile::requireNoNativeEvents(model, "SSC export");
    std::ostringstream out;

    const std::string& modelName = model.getModelName();
    const std::size_t nSpecies = network.species.size();
    const std::size_t nRxns = network.reactions.size();

    // Collect parameter info
    std::vector<std::string> paramNames;
    std::vector<double> paramValues;
    for (const auto& param : model.getParameters().all()) {
        if (model.getParameters().isTimeDependent(param.getName())) {
            throw std::runtime_error(
                "SSC export does not support time-dependent parameter '" +
                param.getName() + "'");
        }
        if (!isValidSscIdentifier(param.getName())) {
            throw std::runtime_error(
                "SSC export: invalid parameter identifier '" + param.getName() + "'");
        }
        const double val = param.getValue();
        if (!std::isfinite(val)) {
            throw std::runtime_error(
                "SSC export requires finite value for parameter '" +
                param.getName() + "'");
        }
        paramNames.push_back(param.getName());
        paramValues.push_back(val);
    }

    // Sanitize species names for SSC identifiers
    auto sanitize = [](const std::string& name) -> std::string {
        std::string result;
        result.reserve(name.size());
        for (char c : name) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
                result += c;
            } else {
                result += '_';
            }
        }
        if (!result.empty() && std::isdigit(static_cast<unsigned char>(result[0]))) {
            result = "S_" + result;
        }
        return result.empty() ? "S_unknown" : result;
    };

    // Build collision-free species name map preserving compartment context
    std::vector<std::string> speciesNamesSanitized(nSpecies);
    std::unordered_set<std::string> usedNames;
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const auto& sp = network.species.get(i);
        const std::string raw = sp.getSpeciesGraph().toString();
        std::string candidate = sp.getCompartment().empty()
            ? sanitize(raw)
            : sanitize(sp.getCompartment() + "_" + raw);
        if (!usedNames.insert(candidate).second) {
            candidate += "_s" + std::to_string(i + 1);
            usedNames.insert(candidate);
        }
        speciesNamesSanitized[i] = std::move(candidate);
    }

    // Header
    out << "// SSC (Stochastic Simulation Compiler) model file\n";
    out << "// Model: " << sanitizeLineComment(modelName) << "\n";
    out << "// Generated by BioNetGen C++\n\n";

    // === Parameters ===
    out << "// Parameters\n";
    for (std::size_t i = 0; i < paramNames.size(); ++i) {
        out << "const " << paramNames[i] << " = "
            << std::setprecision(15) << paramValues[i] << ";\n";
    }
    out << "\n";

    // === Species ===
    out << "// Species\n";
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const double amount = network.species.get(i).getAmount();
        if (!std::isfinite(amount) || amount < 0.0) {
            throw std::runtime_error(
                "SSC export requires finite non-negative species count for '" +
                speciesNamesSanitized[i] + "'");
        }
        const double rounded = std::round(amount);
        if (rounded >= 9223372036854775808.0) {
            throw std::runtime_error(
                "SSC export species count exceeds 64-bit integer range for '" +
                speciesNamesSanitized[i] + "'");
        }
        const auto count = static_cast<std::int64_t>(rounded);
        out << "new " << speciesNamesSanitized[i] << "(" << count << ");\n";
    }
    out << "\n";

    // === Reactions ===
    out << "// Reactions\n";
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = network.reactions.all()[r];
        if (NetWriter::dynamicUnitConversionExpression(rxn, model, network).has_value()) {
            throw std::runtime_error(
                "SSC export does not support dynamic compartment volumes");
        }
        const auto unitFactor = NetWriter::computeUnitConversionFactor(rxn, model, network);
        const auto spec = detail::lowerParticleReaction(
            rxn, model, network, unitFactor, "SSC");
        if (spec.skip) continue;

        if (spec.reactants.empty()) {
            out << "0";
        } else {
            for (std::size_t i = 0; i < spec.reactants.size(); ++i) {
                if (i > 0) out << " + ";
                out << speciesNamesSanitized[spec.reactants[i]];
            }
        }

        out << " -> ";

        if (spec.products.empty()) {
            out << "0";
        } else {
            for (std::size_t i = 0; i < spec.products.size(); ++i) {
                if (i > 0) out << " + ";
                out << speciesNamesSanitized[spec.products[i]];
            }
        }

        out << ", " << spec.rateText << ";\n";
    }

    return out.str();
}

} // namespace bng::io
