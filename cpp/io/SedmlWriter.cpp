#include "io/SedmlWriter.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace bng::io {

namespace {

std::string toLowerAscii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string escapeXml(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string sanitizeXmlId(const std::string& name) {
    std::string out;
    out.reserve(name.size());
    for (unsigned char c : name) {
        if (std::isalnum(c) || c == '_') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "obs";
    return out;
}

std::string formatDouble(double val) {
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%.15g", val);
    return (n > 0 && static_cast<std::size_t>(n) < sizeof(buf))
        ? std::string(buf, static_cast<std::size_t>(n))
        : std::string("0");
}

} // namespace

std::string SedmlWriter::kisaoForMethod(const std::string& method) {
    const std::string lower = toLowerAscii(method);
    if (lower == "ode" || lower == "cvode") {
        return "KISAO:0000019";
    }
    if (lower == "ssa") {
        return "KISAO:0000029";
    }
    if (lower == "nf" || lower == "nfsim") {
        return "KISAO:0000263";
    }
    throw std::invalid_argument("Unsupported SED-ML simulation method: " + method);
}

std::string SedmlWriter::write(const ast::Model& model, const SedmlOptions& options) {
    const std::string kisaoId = kisaoForMethod(options.method);
    const std::string modelName = !options.modelName.empty()
        ? options.modelName
        : (!model.getModelName().empty() ? model.getModelName() : "model");
    const std::string modelSource = options.modelSource.empty() ? "model.bngl" : options.modelSource;
    const std::string modelLanguage = options.modelLanguage.empty()
        ? "urn:sedml:language:bngl"
        : options.modelLanguage;

    std::vector<std::string> obsNames = options.observables;
    if (obsNames.empty()) {
        for (const auto& obs : model.getObservables()) {
            obsNames.push_back(obs.getName());
        }
    }

    std::string xml;
    xml.reserve(1024 + obsNames.size() * 320);
    xml += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    xml += "<sedML xmlns=\"http://sed-ml.org/sed-ml/level1/version4\"\n";
    xml += "       level=\"1\" version=\"4\">\n";
    xml += "  <listOfModels>\n";
    xml += "    <model id=\"model1\" name=\"";
    xml += escapeXml(modelName);
    xml += "\" language=\"";
    xml += escapeXml(modelLanguage);
    xml += "\" source=\"";
    xml += escapeXml(modelSource);
    xml += "\"/>\n";
    xml += "  </listOfModels>\n";

    xml += "  <listOfSimulations>\n";
    xml += "    <uniformTimeCourse id=\"sim1\"\n      initialTime=\"";
    xml += formatDouble(options.tStart);
    xml += "\" outputStartTime=\"";
    xml += formatDouble(options.tStart);
    xml += "\"\n      outputEndTime=\"";
    xml += formatDouble(options.tEnd);
    xml += "\" numberOfPoints=\"";
    xml += std::to_string(options.nSteps);
    xml += "\">\n";
    if (options.atol.has_value() || options.rtol.has_value()) {
        xml += "      <algorithm kisaoID=\"";
        xml += kisaoId;
        xml += "\">\n        <listOfAlgorithmParameters>\n";
        if (options.atol.has_value()) {
            xml += "          <algorithmParameter kisaoID=\"KISAO:0000211\" value=\"";
            xml += formatDouble(*options.atol);
            xml += "\"/>\n";
        }
        if (options.rtol.has_value()) {
            xml += "          <algorithmParameter kisaoID=\"KISAO:0000209\" value=\"";
            xml += formatDouble(*options.rtol);
            xml += "\"/>\n";
        }
        xml += "        </listOfAlgorithmParameters>\n      </algorithm>\n";
    } else {
        xml += "      <algorithm kisaoID=\"";
        xml += kisaoId;
        xml += "\"/>\n";
    }
    xml += "    </uniformTimeCourse>\n  </listOfSimulations>\n";

    xml += "  <listOfTasks>\n";
    xml += "    <task id=\"task1\" modelReference=\"model1\" simulationReference=\"sim1\"/>\n";
    xml += "  </listOfTasks>\n";

    xml += "  <listOfDataGenerators>\n";
    xml += "    <dataGenerator id=\"dg_time\" name=\"Time\">\n";
    xml += "      <math xmlns=\"http://www.w3.org/1998/Math/MathML\"><ci>t</ci></math>\n";
    xml += "      <listOfVariables>\n";
    xml += "        <variable id=\"t\" taskReference=\"task1\" symbol=\"urn:sedml:symbol:time\"/>\n";
    xml += "      </listOfVariables>\n";
    xml += "    </dataGenerator>\n";

    std::vector<std::string> sanitizedIds;
    sanitizedIds.reserve(obsNames.size());
    for (std::size_t i = 0; i < obsNames.size(); ++i) {
        const std::string& obs = obsNames[i];
        std::string id = sanitizeXmlId(obs);
        // Ensure unique XML IDs even if sanitization collides
        for (std::size_t prev = 0; prev < i; ++prev) {
            if (sanitizedIds[prev] == id) {
                id += "_" + std::to_string(i);
                break;
            }
        }
        sanitizedIds.push_back(id);
        const std::string escObs = escapeXml(obs);

        xml += "    <dataGenerator id=\"dg_";
        xml += id;
        xml += "\" name=\"";
        xml += escObs;
        xml += "\">\n      <math xmlns=\"http://www.w3.org/1998/Math/MathML\"><ci>var_";
        xml += id;
        xml += "</ci></math>\n      <listOfVariables>\n        <variable id=\"var_";
        xml += id;
        xml += "\" taskReference=\"task1\" target=\"#";
        xml += escObs;
        xml += "\"/>\n      </listOfVariables>\n    </dataGenerator>\n";
    }
    xml += "  </listOfDataGenerators>\n";

    xml += "  <listOfOutputs>\n";
    xml += "    <plot2D id=\"plot1\" name=\"Time Course\">\n";
    for (const auto& id : sanitizedIds) {
        xml += "      <curve id=\"curve_";
        xml += id;
        xml += "\" logX=\"false\" logY=\"false\" xDataReference=\"dg_time\" yDataReference=\"dg_";
        xml += id;
        xml += "\"/>\n";
    }
    xml += "    </plot2D>\n  </listOfOutputs>\n</sedML>\n";

    return xml;
}

} // namespace bng::io
