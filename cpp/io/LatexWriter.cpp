#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "LatexWriter.hpp"
#include "ast/Model.hpp"
#include "engine/NetworkGenerator.hpp"

#include "EnergyExportGuard.hpp"
#include "NetWriter.hpp"

#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <string_view>

namespace bng::io {

namespace {

bool latexRateNeedsParens(const std::string& raw) {
    const auto first = raw.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    const auto last = raw.find_last_not_of(" \t\r\n");
    const std::string_view expr(raw.data() + first, last - first + 1);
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
    int depth = 0;
    for (std::size_t i = 0; i < expr.size(); ++i) {
        const char ch = expr[i];
        if (ch == '(' || ch == '[') { ++depth; continue; }
        if (ch == ')' || ch == ']') { if (depth > 0) --depth; continue; }
        if (depth != 0) continue;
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

std::string LatexWriter::escapeLatex(const std::string& text) {
    std::string result;
    result.reserve(text.size() * 2);
    for (char c : text) {
        switch (c) {
            case '\\': result += "\\textbackslash{}"; break;
            case '_': result += "\\_"; break;
            case '&': result += "\\&"; break;
            case '%': result += "\\%"; break;
            case '$': result += "\\$"; break;
            case '#': result += "\\#"; break;
            case '{': result += "\\{"; break;
            case '}': result += "\\}"; break;
            case '~': result += "\\textasciitilde{}"; break;
            case '^': result += "\\textasciicircum{}"; break;
            case '\r':
            case '\n': result += ' '; break;
            default: result += c; break;
        }
    }
    return result;
}

std::string LatexWriter::write(const ast::Model& model, const engine::GeneratedNetwork& network) {
    requireNoEnergySemantics(model, "LaTeX");
    compile::requireNoNativeEvents(model, "LaTeX export");
    std::ostringstream out;

    const std::string modelName = model.getModelName();
    const std::size_t nSpecies = network.species.size();
    const std::size_t nRxns = network.reactions.size();

    // Collect parameter info
    std::vector<std::string> paramNames;
    std::vector<double> paramValues;
    for (const auto& param : model.getParameters().all()) {
        paramNames.push_back(param.getName());
        paramValues.push_back(param.getValue());
    }

    // Compute observable groups
    std::vector<std::pair<std::string, std::vector<std::string>>> observableDefs;
    for (const auto& observable : model.getObservables()) {
        observableDefs.push_back({observable.getName(), observable.getPatterns()});
    }

    // === Document preamble ===
    out << "\\documentclass[11pt]{article}\n";
    out << "\\usepackage{amsmath}\n";
    out << "\\usepackage{amssymb}\n";
    out << "\\usepackage{booktabs}\n";
    out << "\\usepackage{longtable}\n";
    out << "\\usepackage[version=4]{mhchem}\n";
    out << "\\usepackage[margin=1in]{geometry}\n";
    out << "\n";
    out << "\\title{BioNetGen Model: " << escapeLatex(modelName) << "}\n";
    out << "\\author{Generated by BioNetGen C++}\n";
    out << "\\date{}\n";
    out << "\n";
    out << "\\begin{document}\n";
    out << "\\maketitle\n";
    out << "\n";

    // === Parameters section ===
    out << "\\section{Parameters}\n";
    out << "\n";
    if (!paramNames.empty()) {
        out << "\\begin{longtable}{ll}\n";
        out << "\\toprule\n";
        out << "\\textbf{Parameter} & \\textbf{Value} \\\\\n";
        out << "\\midrule\n";
        out << "\\endhead\n";
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            out << "\\texttt{" << escapeLatex(paramNames[i]) << "} & $"
                << std::setprecision(15) << paramValues[i] << "$ \\\\\n";
        }
        out << "\\bottomrule\n";
        out << "\\end{longtable}\n";
    } else {
        out << "No parameters defined.\n";
    }
    out << "\n";

    auto formatSpecies = [](const ast::Species& sp) -> std::string {
        const std::string base = sp.getSpeciesGraph().toString();
        if (!sp.getCompartment().empty() &&
            base.rfind("@" + sp.getCompartment() + ":", 0) != 0) {
            return "@" + sp.getCompartment() + "::" + base;
        }
        return base;
    };

    // === Species section ===
    out << "\\section{Species}\n";
    out << "\n";
    if (nSpecies > 0) {
        out << "\\begin{longtable}{rl}\n";
        out << "\\toprule\n";
        out << "\\textbf{Species} & \\textbf{Initial Count} \\\\\n";
        out << "\\midrule\n";
        out << "\\endhead\n";
        for (std::size_t i = 0; i < nSpecies; ++i) {
            const auto& sp = network.species.get(i);
            std::string speciesStr = formatSpecies(sp);
            out << "\\texttt{" << escapeLatex(speciesStr) << "} & $"
                << sp.getAmount() << "$ \\\\\n";
        }
        out << "\\bottomrule\n";
        out << "\\end{longtable}\n";
    } else {
        out << "No species defined.\n";
    }
    out << "\n";

    // === Reactions section ===
    out << "\\section{Reactions}\n";
    out << "\n";
    if (nRxns > 0) {
        for (std::size_t r = 0; r < nRxns; ++r) {
            const auto& rxn = network.reactions.all()[r];

            out << "\\begin{equation}\n";

            // Reactants
            const auto& reactants = rxn.getReactants();
            if (reactants.empty()) {
                out << "  \\varnothing";
            } else {
                for (std::size_t i = 0; i < reactants.size(); ++i) {
                    if (i > 0) out << " + ";
                    std::string name = formatSpecies(network.species.get(reactants[i]));
                    out << "\\text{" << escapeLatex(name) << "}";
                }
            }

            out << " \\xrightarrow{";

            // Rate law
            const std::string& rateLaw = rxn.getRateLaw();
            std::string cleanRate = rateLaw;
            auto localPos = cleanRate.find("|local:");
            if (localPos != std::string::npos) {
                cleanRate = cleanRate.substr(0, localPos);
            }

            const bool absoluteFlux = compile::isAbsoluteFluxReaction(model, rxn);
            const bool totalRate =
                compile::isTotalRateReaction(model, rxn.getOriginRuleName()) ||
                absoluteFlux;
            double statFactor = totalRate ? 1.0 : rxn.getFactor();
            if (!totalRate && !absoluteFlux) {
                if (const auto unitFactor = NetWriter::computeUnitConversionFactor(rxn, model, network);
                    unitFactor.has_value()) {
                    statFactor *= *unitFactor;
                }
            }
            bool isNumeric = false;
            double rateVal = 0.0;
            try {
                std::size_t pos = 0;
                rateVal = std::stod(cleanRate, &pos);
                if (pos == cleanRate.size() && std::isfinite(rateVal)) isNumeric = true;
            } catch (...) {}

            if (isNumeric) {
                double combined = statFactor * rateVal;
                out << std::setprecision(15) << combined;
            } else {
                const bool emitFactor = !std::isfinite(statFactor) || std::abs(statFactor - 1.0) > 1e-12;
                if (emitFactor) {
                    out << std::setprecision(15) << statFactor << " \\cdot ";
                    if (latexRateNeedsParens(cleanRate)) {
                        out << "(\\text{" << escapeLatex(cleanRate) << "})";
                    } else {
                        out << "\\text{" << escapeLatex(cleanRate) << "}";
                    }
                } else {
                    out << "\\text{" << escapeLatex(cleanRate) << "}";
                }
            }

            out << "} ";

            // Products
            const auto& products = rxn.getProducts();
            if (products.empty()) {
                out << "\\varnothing";
            } else {
                for (std::size_t i = 0; i < products.size(); ++i) {
                    if (i > 0) out << " + ";
                    std::string name = formatSpecies(network.species.get(products[i]));
                    out << "\\text{" << escapeLatex(name) << "}";
                }
            }

            out << "\n";
            out << "\\end{equation}\n";
            out << "\n";
        }
    } else {
        out << "No reactions defined.\n";
    }

    // === Observables section ===
    out << "\\section{Observables}\n";
    out << "\n";
    if (!observableDefs.empty()) {
        out << "\\begin{longtable}{ll}\n";
        out << "\\toprule\n";
        out << "\\textbf{Observable} & \\textbf{Pattern(s)} \\\\\n";
        out << "\\midrule\n";
        out << "\\endhead\n";
        for (const auto& [name, patterns] : observableDefs) {
            out << "\\texttt{" << escapeLatex(name) << "} & $";
            for (std::size_t i = 0; i < patterns.size(); ++i) {
                if (i > 0) out << " + ";
                out << "\\text{" << escapeLatex(patterns[i]) << "}";
            }
            out << "$ \\\\\n";
        }
        out << "\\bottomrule\n";
        out << "\\end{longtable}\n";
    } else {
        out << "No observables defined.\n";
    }
    out << "\n";

    out << "\\end{document}\n";

    return out.str();
}

} // namespace bng::io
