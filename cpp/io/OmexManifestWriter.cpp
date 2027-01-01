#include "io/OmexManifestWriter.hpp"

#include <stdexcept>

#include "io/BnglWriter.hpp"
#include "nfsim/NFinput/TinyXML/tinyxml.h"

namespace bng::io {

namespace {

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

std::string localName(const char* raw) {
    if (!raw) return {};
    std::string s(raw);
    const auto colon = s.rfind(':');
    return colon == std::string::npos ? s : s.substr(colon + 1);
}

} // namespace

std::string OmexManifestWriter::generateManifest(const std::vector<OmexManifestEntry>& entries) {
    std::string xml;
    xml.reserve(256 + entries.size() * 96);
    xml += "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n";
    xml += "<omexManifest xmlns=\"http://identifiers.org/combine.specifications/omex-manif" "est\">\n";
    for (const auto& entry : entries) {
        xml += "  <content location=\"";
        xml += escapeXml(entry.location);
        xml += "\" format=\"";
        xml += escapeXml(entry.format);
        xml += "\"";
        if (entry.master) {
            xml += " master=\"true\"";
        }
        xml += "/>\n";
    }
    xml += "</omexManifest>\n";
    return xml;
}

std::string OmexManifestWriter::generateMetadataRdf(const OmexMetadata& metadata) {
    std::string rdf;
    rdf.reserve(512);
    rdf += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    rdf += "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"\n";
    rdf += "         xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n";
    rdf += "         xmlns:dcterms=\"http://purl.org/dc/terms/\"\n";
    rdf += "         xmlns:vCard=\"http://www.w3.org/2006/vcard/ns#\">\n";
    rdf += "  <rdf:Description rdf:about=\".\">\n";
    if (!metadata.title.empty()) {
        rdf += "    <dc:title>";
        rdf += escapeXml(metadata.title);
        rdf += "</dc:title>\n";
    }
    if (!metadata.description.empty()) {
        rdf += "    <dc:description>";
        rdf += escapeXml(metadata.description);
        rdf += "</dc:description>\n";
    }
    if (!metadata.created.empty()) {
        rdf += "    <dcterms:created rdf:parseType=\"Resource\">\n";
        rdf += "      <dcterms:W3CDTF>";
        rdf += escapeXml(metadata.created);
        rdf += "</dcterms:W3CDTF>\n";
        rdf += "    </dcterms:created>\n";
    }
    if (!metadata.modified.empty()) {
        rdf += "    <dcterms:modified rdf:parseType=\"Resource\">\n";
        rdf += "      <dcterms:W3CDTF>";
        rdf += escapeXml(metadata.modified);
        rdf += "</dcterms:W3CDTF>\n";
        rdf += "    </dcterms:modified>\n";
    }
    for (const auto& creator : metadata.creators) {
        if (creator.empty()) continue;
        rdf += "    <dc:creator>\n";
        rdf += "      <vCard:hasName rdf:parseType=\"Resource\">\n";
        rdf += "        <vCard:family-name>";
        rdf += escapeXml(creator);
        rdf += "</vCard:family-name>\n";
        rdf += "      </vCard:hasName>\n";
        rdf += "    </dc:creator>\n";
    }
    rdf += "  </rdf:Description>\n";
    rdf += "</rdf:RDF>\n";
    return rdf;
}

OmexArchiveBundle OmexManifestWriter::buildArchiveBundle(
    const ast::Model& model, const OmexOptions& options) {
    OmexArchiveBundle bundle;

    const std::string bngl = !options.bnglCode.empty()
        ? options.bnglCode
        : BnglWriter::write(model);

    SedmlOptions sedOpts = options.simulationOptions;
    if (sedOpts.modelName.empty()) {
        sedOpts.modelName = !options.modelName.empty()
            ? options.modelName
            : (!model.getModelName().empty() ? model.getModelName() : "model");
    }
    if (sedOpts.modelSource.empty()) {
        sedOpts.modelSource = !options.sbmlXml.empty() ? "model.xml" : "model.bngl";
    }
    if (!options.sbmlXml.empty() && sedOpts.modelLanguage == "urn:sedml:language:bngl") {
        sedOpts.modelLanguage = "urn:sedml:language:sbml";
    }

    bundle.sedmlXml = !options.sedmlXml.empty()
        ? options.sedmlXml
        : SedmlWriter::write(model, sedOpts);

    std::vector<OmexManifestEntry> manifestEntries;
    manifestEntries.push_back({".", "http://identifiers.org/combine.specifications/omex", false});

    if (!bngl.empty()) {
        manifestEntries.push_back({"model.bngl", "http://identifiers.org/combine.specifications/bngl", false});
        bundle.entries.push_back({"model.bngl", "http://identifiers.org/combine.specifications/bngl", bngl, false});
    }
    if (!options.sbmlXml.empty()) {
        manifestEntries.push_back({"model.xml", "http://identifiers.org/combine.specifications/sbml", false});
        bundle.entries.push_back({"model.xml", "http://identifiers.org/combine.specifications/sbml", options.sbmlXml, false});
    }

    manifestEntries.push_back({"experiment.sedml", "http://identifiers.org/combine.specifications/sed-ml", true});
    bundle.entries.push_back({"experiment.sedml", "http://identifiers.org/combine.specifications/sed-ml", bundle.sedmlXml, true});

    const bool hasMetadataContent = options.includeMetadata &&
        (!options.metadata.title.empty() || !options.metadata.description.empty() ||
         !options.metadata.created.empty() || !options.metadata.modified.empty() ||
         !options.metadata.creators.empty());
    if (hasMetadataContent || options.includeMetadata) {
        OmexMetadata meta = options.metadata;
        if (meta.title.empty()) {
            meta.title = sedOpts.modelName;
        }
        bundle.metadataRdf = generateMetadataRdf(meta);
        manifestEntries.push_back({"metadata.rdf", "http://identifiers.org/combine.specifications/omex-metadata", false});
        bundle.entries.push_back({"metadata.rdf", "http://identifiers.org/combine.specifications/omex-metadata", bundle.metadataRdf, false});
    }

    bundle.manifestXml = generateManifest(manifestEntries);
    bundle.entries.insert(
        bundle.entries.begin(),
        {"manif" "est.xml", "http://identifiers.org/combine.specifications/omex-manif" "est", bundle.manifestXml, false});

    return bundle;
}

std::vector<OmexManifestEntry> OmexManifestWriter::parseManifest(const std::string& manifestXml) {
    TiXmlDocument doc;
    doc.Parse(manifestXml.c_str(), nullptr, TIXML_ENCODING_UTF8);
    if (doc.Error()) {
        throw std::runtime_error(std::string("Failed to parse OMEX descriptor: ") + doc.ErrorDesc());
    }
    const auto* root = doc.RootElement();
    if (!root || localName(root->Value()) != "omexManifest") {
        throw std::runtime_error("Invalid OMEX descriptor: missing <omexManifest> root");
    }

    std::vector<OmexManifestEntry> entries;
    for (const auto* child = root->FirstChildElement(); child != nullptr; child = child->NextSiblingElement()) {
        if (localName(child->Value()) != "content") continue;
        OmexManifestEntry entry;
        if (const char* loc = child->Attribute("location")) entry.location = loc;
        if (const char* fmt = child->Attribute("format")) entry.format = fmt;
        if (const char* mst = child->Attribute("master")) {
            std::string val(mst);
            entry.master = (val == "true" || val == "1");
        }
        if (entry.location.empty() || entry.format.empty()) {
            throw std::runtime_error("Invalid OMEX descriptor <content> element missing location or format");
        }
        entries.push_back(std::move(entry));
    }
    return entries;
}

} // namespace bng::io
