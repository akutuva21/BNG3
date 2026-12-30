#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "host_abi.h"
#include "host_json.hpp"

#include "atomizer/atomizer.hpp"
#include "actions/InMemoryActionExecutor.hpp"
#include "analysis/BifurcationAnalyzer.hpp"
#include "analysis/BpslEvaluator.hpp"
#include "analysis/CrntAnalyzer.hpp"
#include "analysis/DenseLinAlg.hpp"
#include "analysis/FimAnalyzer.hpp"
#include "analysis/FluxAnalyzer.hpp"
#include "analysis/LnaAnalyzer.hpp"
#include "analysis/NcaAnalyzer.hpp"
#include "analysis/FirstPassageTime.hpp"
#include "analysis/NetworkMetrics.hpp"
#include "analysis/QssaReducer.hpp"
#include "analysis/ParameterEstimation.hpp"
#include "analysis/ParameterPerturbation.hpp"
#include "analysis/ResidualAnalyzer.hpp"
#include "ast/Model.hpp"
#include "compile/StaticValidator.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "analysis/RuleBlocker.hpp"
#include "io/JsonUtils.hpp"
#include "io/BnglWriter.hpp"
#include "io/NetWriter.hpp"
#include "io/OmexManifestWriter.hpp"
#include "io/SbmlMultiWriter.hpp"
#include "io/SbmlWriter.hpp"
#include "io/SedmlWriter.hpp"
#include "io/XppOdeWriter.hpp"
#include "parser/ParseBngl.hpp"

#ifndef BNG3_VERSION_STRING
#define BNG3_VERSION_STRING "3.0.0a1"
#endif

#ifndef BNG3_GIT_COMMIT
#define BNG3_GIT_COMMIT "unknown"
#endif

namespace {

static constexpr const char* kModuleName = "bng3_interchange";

using bng::host::HandleMap;
using bng::host::HostBuffer;
using bng::host::HostResponse;
using bng::host::JsonParser;
using bng::host::JsonValue;
using bng::host::JsonWriter;
using bng::host::ResponseStore;
using bng::host::getField;
using bng::host::getOptionalBool;
using bng::host::getOptionalFiniteNumber;
using bng::host::getOptionalNumberArray;
using bng::host::getOptionalString;
using bng::host::getOptionalStringArray;
using bng::host::getOptionalStringPtr;
using bng::host::jsonDouble;
using bng::host::jsonString;
using bng::host::makeJsonResponse;
using bng::host::makeStaticJsonResponse;

std::map<std::string, double> parseNumericMap(const JsonValue* val) {
    std::map<std::string, double> out;
    if (!val || !val->isObject()) return out;
    for (const auto& [k, v] : val->asObject()) {
        if (v.isNumber() && std::isfinite(v.asNumber())) {
            out[k] = v.asNumber();
        }
    }
    return out;
}

std::string lowercaseCopy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// ---------------------------------------------------------------------------
// Handle / Context bookkeeping
// ---------------------------------------------------------------------------

struct HostContext {
    uint32_t nextHandle = 1;
    ResponseStore responses;
};

struct ContextRegistry {
    uint32_t nextCtx = 1;
    HandleMap<HostContext> contexts;
};

ContextRegistry& registry() {
    static ContextRegistry reg;
    return reg;
}

HostContext* findContext(uint32_t ctx) {
    if (ctx == 0) return nullptr;
    return registry().contexts.find(ctx);
}

uint32_t storeResponse(HostContext& ctx, HostResponse resp) {
    uint32_t h = 0;
    do {
        h = ctx.nextHandle++;
        if (h == 0) h = ctx.nextHandle++;
    } while (ctx.responses.contains(h));
    ctx.responses.insert(h, std::move(resp));
    return h;
}

// ---------------------------------------------------------------------------
// Provenance & error envelopes
// ---------------------------------------------------------------------------

struct Provenance {
    std::string engineCore = "interchange";
    bool networkFree = false;
    bool xmlBypassed = true;
    bool fallbackUsed = false;
};

void appendProvenanceJson(JsonWriter& oss, const Provenance& p) {
    oss << "{"
        << "\"network_free\":" << (p.networkFree ? "true" : "false") << ","
        << "\"engine_core\":" << jsonString(p.engineCore) << ","
        << "\"xml_bypassed\":" << (p.xmlBypassed ? "true" : "false") << ","
        << "\"fallback_used\":" << (p.fallbackUsed ? "true" : "false") << ","
        << "\"bng3_version\":" << jsonString(BNG3_VERSION_STRING) << ","
        << "\"bng3_commit\":" << jsonString(BNG3_GIT_COMMIT) << ","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"truncated\":false,"
        << "\"truncation_reason\":null,"
        << "\"last_valid_time\":null,"
        << "\"phases_executed\":0,"
        << "\"phases_requested\":0,"
        << "\"module\":" << jsonString(kModuleName)
        << "}";
}

std::string buildErrorJson(const std::string& op,
                           const std::string& status,
                           const std::string& stage,
                           const std::string& code,
                           const std::string& message,
                           const Provenance& prov,
                           const std::vector<std::string>& unsupportedPackages = {},
                           const std::string& nativeRouteHint = {}) {
    JsonWriter oss;
    oss << "{"
        << "\"ok\":false,"
        << "\"status\":" << jsonString(status) << ","
        << "\"op\":" << jsonString(op) << ","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"buffers\":[],"
        << "\"warnings\":[],"
        << "\"diagnostics\":[{\"severity\":\"error\",\"code\":" << jsonString(code)
        << ",\"stage\":" << jsonString(stage)
        << ",\"message\":" << jsonString(message) << "}],"
        << "\"error\":{\"stage\":" << jsonString(stage)
        << ",\"code\":" << jsonString(code)
        << ",\"message\":" << jsonString(message) << "}";
    if (!unsupportedPackages.empty()) {
        oss << ",\"unsupported_packages\":[";
        for (std::size_t i = 0; i < unsupportedPackages.size(); ++i) {
            if (i > 0) oss << ",";
            oss << jsonString(unsupportedPackages[i]);
        }
        oss << "]";
    }
    if (!nativeRouteHint.empty()) {
        oss << ",\"native_route_hint\":" << jsonString(nativeRouteHint);
    }
    oss << ",\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";
    return oss.takeString();
}

// ---------------------------------------------------------------------------
// Shared model loading + override helpers
// ---------------------------------------------------------------------------

struct PreparedModel {
    std::unique_ptr<bng::ast::Model> model;
    std::unique_ptr<bng::actions::InMemoryActionExecutor> exec;
};

PreparedModel parseAndApplyOverrides(const std::string& bnglSource,
                                     const JsonValue& req,
                                     bool ensureNet,
                                     const bng::actions::InMemoryExecutionOptions& execOpts) {
    PreparedModel pm;
    pm.model = bng::parser::parseModel(bnglSource);
    if (!pm.model) {
        throw std::runtime_error("Failed to parse BNGL source");
    }
    if (bng::actions::InMemoryActionExecutor::hasFileBackedTfun(*pm.model)) {
        throw std::runtime_error(
            "HOST_FS_UNSUPPORTED: File-backed tfun() requires filesystem access, which is disabled in hosted profile");
    }
    pm.exec = std::make_unique<bng::actions::InMemoryActionExecutor>(*pm.model);

    if (const JsonValue* pField = getField(req, "parameter_overrides");
        pField && pField->isObject() && !pField->asObject().empty()) {
        pm.exec->applyParameterOverrides(parseNumericMap(pField));
    }
    if (const JsonValue* cField = getField(req, "compartment_overrides");
        cField && cField->isObject() && !cField->asObject().empty()) {
        pm.exec->applyCompartmentOverrides(parseNumericMap(cField));
    }
    if (const JsonValue* sField = getField(req, "species_overrides");
        sField && sField->isObject() && !sField->asObject().empty()) {
        pm.exec->applySpeciesOverrides(parseNumericMap(sField));
    }
    if (ensureNet) {
        pm.exec->ensureNetwork(execOpts);
        if (!pm.exec->state().network.has_value()) {
            throw std::runtime_error("Network generation failed to produce a network");
        }
    }
    return pm;
}

bng::engine::OdeOptions parseOdeOptions(const JsonValue* optsObj) {
    bng::engine::OdeOptions opts;
    opts.method = "cvode";
    opts.tStart = 0.0;
    opts.tEnd = 10.0;
    opts.nSteps = 100;
    if (!optsObj || !optsObj->isObject()) return opts;

    std::string m;
    if (getOptionalString(*optsObj, "method", m) && !m.empty()) {
        opts.method = lowercaseCopy(m);
    } else if (getOptionalString(*optsObj, "solver", m) && !m.empty()) {
        opts.method = lowercaseCopy(m);
    }
    double d = 0.0;
    if (const auto tp = getOptionalNumberArray(*optsObj, "time_points"); !tp.empty()) {
        opts.sampleTimes = tp;
        opts.tStart = tp.front();
        opts.tEnd = tp.back();
        if (tp.size() > 1) opts.nSteps = tp.size() - 1;
    }
    if (getOptionalFiniteNumber(*optsObj, "t_start", d)) opts.tStart = d;
    if (getOptionalFiniteNumber(*optsObj, "t_end", d)) opts.tEnd = d;
    if (getOptionalFiniteNumber(*optsObj, "n_steps", d) && d >= 1.0) {
        opts.nSteps = static_cast<std::size_t>(d);
    }
    if (getOptionalFiniteNumber(*optsObj, "atol", d)) opts.atol = d;
    if (getOptionalFiniteNumber(*optsObj, "rtol", d)) opts.rtol = d;
    bool b = false;
    if (getOptionalBool(*optsObj, "sparse", b)) opts.sparse = b;
    return opts;
}

bng::analysis::DenseMatrix parseObservedValuesMatrix(const JsonValue& optsObj,
                                                     std::size_t nTimes,
                                                     std::size_t nObs) {
    const JsonValue* val = getField(optsObj, "observed_values");
    if (!val || !val->isArray()) {
        throw std::runtime_error("MISSING_OPTION: 'options.observed_values' array is required");
    }
    bng::analysis::DenseMatrix mat(nTimes, nObs, 0.0);
    const auto& outer = val->asArray();
    if (outer.size() == nTimes && !outer.empty() && outer[0].isArray()) {
        for (std::size_t r = 0; r < nTimes; ++r) {
            const auto& row = outer[r];
            if (!row.isArray() || row.asArray().size() != nObs) {
                throw std::runtime_error("observed_values row dimension mismatch");
            }
            const auto& rowArr = row.asArray();
            for (std::size_t c = 0; c < nObs; ++c) {
                if (!rowArr[c].isNumber() || !std::isfinite(rowArr[c].asNumber())) {
                    throw std::runtime_error("observed_values entries must be finite numbers");
                }
                mat(r, c) = rowArr[c].asNumber();
            }
        }
        return mat;
    }
    if (outer.size() == nTimes * nObs) {
        for (std::size_t r = 0; r < nTimes; ++r) {
            for (std::size_t c = 0; c < nObs; ++c) {
                const auto& cell = outer[r * nObs + c];
                if (!cell.isNumber() || !std::isfinite(cell.asNumber())) {
                    throw std::runtime_error("observed_values entries must be finite numbers");
                }
                mat(r, c) = cell.asNumber();
            }
        }
        return mat;
    }
    throw std::runtime_error("observed_values shape must match [time_points.length][observable_names.length]");
}

std::string mapImportSeverity(std::string_view sev) {
    if (sev == "dropped" || sev == "approximated" || sev == "warning") {
        return "warning";
    }
    if (sev == "error") {
        return "error";
    }
    return "info";
}

void appendImportWarningsArray(JsonWriter& oss,
                               const std::vector<bng::atomizer::SBMLImportWarning>& warnings) {
    oss << "[";
    for (std::size_t i = 0; i < warnings.size(); ++i) {
        if (i > 0) oss << ",";
        oss << jsonString("[" + warnings[i].category + "] " + warnings[i].message);
    }
    oss << "]";
}

void appendImportDiagnosticsArray(JsonWriter& oss,
                                  const std::vector<bng::atomizer::SBMLImportWarning>& warnings) {
    oss << "[";
    for (std::size_t i = 0; i < warnings.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"severity\":" << jsonString(mapImportSeverity(warnings[i].severity))
            << ",\"code\":" << jsonString(warnings[i].category)
            << ",\"stage\":\"interchange\""
            << ",\"message\":" << jsonString(warnings[i].message) << "}";
    }
    oss << "]";
}

std::string findFirstWarningMessage(const std::vector<bng::atomizer::SBMLImportWarning>& warnings,
                                    bool packageDroppedOnly,
                                    const std::string& fallback) {
    for (const auto& w : warnings) {
        if (packageDroppedOnly) {
            if (w.category.rfind("package:", 0) == 0 && w.severity == "dropped") {
                return w.message;
            }
        } else if (w.severity == "dropped" || w.severity == "approximated") {
            return w.message;
        }
    }
    return fallback;
}

// ---------------------------------------------------------------------------
// Operation handlers
// ---------------------------------------------------------------------------

BNG_HOST_NOINLINE HostResponse handleHello() {
    static const std::string cachedHello = []() {
        Provenance prov;
        JsonWriter oss(512);
        oss << "{"
            << "\"ok\":true,"
            << "\"status\":\"complete\","
            << "\"op\":\"hello\","
            << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
            << "\"bng3_version\":" << jsonString(BNG3_VERSION_STRING) << ","
            << "\"bng3_commit\":" << jsonString(BNG3_GIT_COMMIT) << ","
            << "\"module_kind\":" << jsonString(kModuleName) << ","
#ifdef __EMSCRIPTEN__
            << "\"target\":\"wasm32-emscripten\","
#else
            << "\"target\":\"native\","
#endif
            << "\"capabilities\":["
            << "\"hello\",\"sbml_to_bngl\",\"bngl_to_export\",\"analyze\""
            << "],"
            << "\"limits\":{"
            << "\"max_buffer_bytes\":268435456,"
            << "\"default_max_species\":100000,"
            << "\"default_max_reactions\":500000,"
            << "\"default_max_iterations\":1000"
            << "},"
            << "\"buffers\":[],"
            << "\"warnings\":[],"
            << "\"diagnostics\":[],"
            << "\"provenance\":";
        appendProvenanceJson(oss, prov);
        oss << "}";
        return oss.takeString();
    }();
    return makeStaticJsonResponse(cachedHello);
}

BNG_HOST_NOINLINE HostResponse handleSbmlToBngl(const JsonValue& req) {
    Provenance prov;
    const std::string* sbmlXmlPtr = getOptionalStringPtr(req, "sbml_xml");
    if (!sbmlXmlPtr || sbmlXmlPtr->empty()) {
        return makeJsonResponse(buildErrorJson(
            "sbml_to_bngl", "failed", "transport", "MISSING_SBML_XML",
            "sbml_to_bngl requires non-empty string 'sbml_xml'", prov));
    }
    const std::string& sbmlXml = *sbmlXmlPtr;

    bng::atomizer::AtomizerOptions atomOpts;
    atomOpts.shared_naming_conventions = &bng::atomizer::default_naming_conventions_ref();
    atomOpts.quiet_mode = true;
    atomOpts.source_path = std::nullopt;
    atomOpts.populate_result_metadata = false;
    std::string sourceName = "model.sbml";
    if (const JsonValue* opts = getField(req, "options"); opts && opts->isObject()) {
        getOptionalBool(*opts, "atomize", atomOpts.atomize);
        getOptionalString(*opts, "source_name", sourceName);
        getOptionalBool(*opts, "bng2_dialect", atomOpts.bng2_dialect);
        getOptionalBool(*opts, "allow_lossy", atomOpts.allow_lossy);
        getOptionalBool(*opts, "use_id", atomOpts.use_id);
        getOptionalBool(*opts, "annotation", atomOpts.annotation);
        double tEnd = atomOpts.t_end;
        if (getOptionalFiniteNumber(*opts, "t_end", tEnd)) {
            atomOpts.t_end = tEnd;
        }
        double nStepsD = 0.0;
        if (getOptionalFiniteNumber(*opts, "n_steps", nStepsD) && nStepsD >= 1.0) {
            atomOpts.n_steps = static_cast<std::size_t>(nStepsD);
        }
        getOptionalString(*opts, "actions", atomOpts.actions);
        getOptionalBool(*opts, "replace_loc_params", atomOpts.replace_loc_params);
    }

    auto res = bng::atomizer::atomize_sbml(sbmlXml, atomOpts);

    if (!res.unsupported_packages.empty()) {
        const std::string msg = findFirstWarningMessage(
            res.import_warnings, true,
            "SBML package '" + res.unsupported_packages.front() +
                "' is not supported in hosted interchange; use bionetgen.from_sbml()");
        return makeJsonResponse(buildErrorJson(
            "sbml_to_bngl", "unsupported", "interchange", "UNSUPPORTED_SBML_PACKAGE",
            msg, prov, res.unsupported_packages, "bionetgen.from_sbml()"));
    }

    bool hasUnloweredAlgebraicRule = false;
    for (const auto& w : res.import_warnings) {
        if (w.category == "algebraicRule" && w.severity == "dropped") {
            hasUnloweredAlgebraicRule = true;
            break;
        }
    }
    if (!hasUnloweredAlgebraicRule && res.model.has_value()) {
        for (const auto& r : res.model->rules) {
            if (r.type == "algebraic") {
                hasUnloweredAlgebraicRule = true;
                break;
            }
        }
    }

    // DAE models require SUNDIALS IDA and must fail closed regardless of allow_lossy.
    if (res.requires_ida || hasUnloweredAlgebraicRule) {
        return makeJsonResponse(buildErrorJson(
            "sbml_to_bngl", "unsupported", "interchange", "UNSUPPORTED_SBML_FEATURE",
            "SBML model requires SUNDIALS IDA DAE solver (not enabled in hosted profile); use bionetgen.from_sbml()",
            prov, {}, "bionetgen.from_sbml()"));
    }

    if (!atomOpts.allow_lossy && res.has_lossy_warnings) {
        const std::string msg = findFirstWarningMessage(
            res.import_warnings, false,
            "SBML model contains constructs that cannot be losslessly lowered; use bionetgen.from_sbml()");
        return makeJsonResponse(buildErrorJson(
            "sbml_to_bngl", "unsupported", "interchange", "UNSUPPORTED_SBML_FEATURE",
            msg, prov, {}, "bionetgen.from_sbml()"));
    }

    if (!res.success) {
        return makeJsonResponse(buildErrorJson(
            "sbml_to_bngl", "failed", "parse", "SBML_PARSE_ERROR",
            res.error.empty() ? "Failed to parse SBML XML" : res.error, prov));
    }

    std::string& bnglOut = res.bngl;
    if (bnglOut.empty()) {
        return makeJsonResponse(buildErrorJson(
            "sbml_to_bngl", "failed", "interchange", "EXPORT_ERROR",
            "Atomizer produced empty BNGL output", prov));
    }

    JsonWriter oss(bnglOut.size() + 512);
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":\"complete\","
        << "\"op\":\"sbml_to_bngl\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"bngl_source\":" << jsonString(bnglOut) << ","
        << "\"buffers\":[{"
        << "\"index\":1,\"name\":\"bngl\",\"role\":\"bngl\",\"dtype\":\"utf8\","
        << "\"layout\":\"contiguous\",\"rows\":1,\"cols\":1,\"headers\":["
        << jsonString(sourceName) << "]}],"
        << "\"warnings\":";
    appendImportWarningsArray(oss, res.import_warnings);
    oss << ",\"diagnostics\":";
    appendImportDiagnosticsArray(oss, res.import_warnings);
    oss << ",\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";

    HostResponse resp(oss.takeHostBuffer());
    resp.pushBuffer(HostBuffer::fromString(std::move(bnglOut)));
    return resp;
}

BNG_HOST_NOINLINE HostResponse handleBnglToExport(const JsonValue& req) {
    Provenance prov;
    const std::string* bnglSourcePtr = getOptionalStringPtr(req, "bngl_source");
    if (!bnglSourcePtr || bnglSourcePtr->empty()) {
        return makeJsonResponse(buildErrorJson(
            "bngl_to_export", "failed", "transport", "MISSING_BNGL_SOURCE",
            "bngl_to_export requires non-empty string 'bngl_source'", prov));
    }
    const std::string& bnglSource = *bnglSourcePtr;
    const std::string* formatPtr = getOptionalStringPtr(req, "format");
    if (!formatPtr || formatPtr->empty()) {
        return makeJsonResponse(buildErrorJson(
            "bngl_to_export", "failed", "transport", "MISSING_FORMAT",
            "bngl_to_export requires string 'format'", prov));
    }
    const std::string format = lowercaseCopy(*formatPtr);

    std::string sourceName = "model.bngl";
    getOptionalString(req, "source_name", sourceName);

    const JsonValue* optsObj = getField(req, "options");
    bng::actions::InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = true;

    try {
        const bool needsNetwork =
            (format == "net" || format == "ode");
        PreparedModel pm = parseAndApplyOverrides(bnglSource, req, needsNetwork, execOpts);

        std::string text;
        std::vector<bng::io::OmexArchiveEntry> archiveFiles;
        bool isArchive = false;

        if (format == "bngl_formatted") {
            bng::io::BnglWriter::FormatOptions fmtOpts;
            if (optsObj && optsObj->isObject()) {
                double num = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "indent_size", num) && num >= 0.0) {
                    fmtOpts.indentSize = static_cast<std::size_t>(num);
                }
                getOptionalBool(*optsObj, "align_columns", fmtOpts.alignColumns);
                getOptionalBool(*optsObj, "preserve_comments", fmtOpts.preserveComments);
                getOptionalBool(*optsObj, "collapse_blank_lines", fmtOpts.collapseBlankLines);
            }
            text = bng::io::BnglWriter::formatSource(bnglSource, fmtOpts);
        } else if (format == "bngl") {
            bool includeNet = false;
            bool evalExpr = false;
            bool pretty = false;
            if (optsObj && optsObj->isObject()) {
                getOptionalBool(*optsObj, "include_network", includeNet);
                getOptionalBool(*optsObj, "evaluate_expressions", evalExpr);
                getOptionalBool(*optsObj, "pretty", pretty);
            }
            if (pretty && !includeNet && !evalExpr) {
                bng::io::BnglWriter::FormatOptions fmtOpts;
                if (optsObj && optsObj->isObject()) {
                    double num = 0.0;
                    if (getOptionalFiniteNumber(*optsObj, "indent_size", num) && num >= 0.0) {
                        fmtOpts.indentSize = static_cast<std::size_t>(num);
                    }
                    getOptionalBool(*optsObj, "align_columns", fmtOpts.alignColumns);
                    getOptionalBool(*optsObj, "preserve_comments", fmtOpts.preserveComments);
                    getOptionalBool(*optsObj, "collapse_blank_lines", fmtOpts.collapseBlankLines);
                }
                text = bng::io::BnglWriter::formatSource(bnglSource, fmtOpts);
            } else {
                if (includeNet) {
                    pm.exec->ensureNetwork(execOpts);
                }
                text = pm.exec->exportBngl(includeNet, evalExpr);
                if (pretty) {
                    text = bng::io::BnglWriter::formatSource(text);
                }
            }
        } else if (format == "net") {
            text = bng::io::NetWriter::writeToString(
                *pm.model, *pm.exec->state().network);
        } else if (format == "ode") {
            bng::io::XppOdeOptions xppOpts;
            if (optsObj && optsObj->isObject()) {
                getOptionalString(*optsObj, "model_name", xppOpts.modelName);
            }
            if (xppOpts.modelName.empty()) {
                xppOpts.modelName = !pm.model->getModelName().empty()
                    ? pm.model->getModelName() : sourceName;
            }
            text = bng::io::XppOdeWriter::write(
                *pm.model, *pm.exec->state().network, xppOpts);
        } else if (format == "sbml") {
            bng::io::SbmlWriter::Options sbmlOpts;
            double num = 0.0;
            bool b = true;
            if (optsObj && optsObj->isObject()) {
                if (getOptionalFiniteNumber(*optsObj, "level", num)) sbmlOpts.level = static_cast<int>(num);
                if (getOptionalFiniteNumber(*optsObj, "version", num)) sbmlOpts.version = static_cast<int>(num);
                if (getOptionalBool(*optsObj, "networks_export", b)) sbmlOpts.networksExport = b;
                if (getOptionalFiniteNumber(*optsObj, "start_time", num)) sbmlOpts.startTime = num;
            }
            const bng::engine::GeneratedNetwork* netPtr = nullptr;
            if (sbmlOpts.networksExport) {
                pm.exec->ensureNetwork(execOpts);
                netPtr = &*pm.exec->state().network;
            }
            text = bng::io::SbmlWriter::write(*pm.model, netPtr, sbmlOpts);
        } else if (format == "sbml_multi") {
            bng::io::SbmlMultiWriter::Options multiOpts;
            double num = 0.0;
            if (optsObj && optsObj->isObject()) {
                if (getOptionalFiniteNumber(*optsObj, "level", num)) multiOpts.level = static_cast<int>(num);
                if (getOptionalFiniteNumber(*optsObj, "version", num)) multiOpts.version = static_cast<int>(num);
                if (getOptionalFiniteNumber(*optsObj, "multi_version", num)) multiOpts.multiVersion = static_cast<int>(num);
            }
            text = bng::io::SbmlMultiWriter::write(*pm.model, multiOpts);
        } else if (format == "sedml") {
            bng::io::SedmlOptions sedOpts;
            if (optsObj && optsObj->isObject()) {
                getOptionalString(*optsObj, "model_name", sedOpts.modelName);
                getOptionalString(*optsObj, "model_source", sedOpts.modelSource);
                getOptionalString(*optsObj, "model_language", sedOpts.modelLanguage);
                getOptionalString(*optsObj, "method", sedOpts.method);
                getOptionalFiniteNumber(*optsObj, "t_start", sedOpts.tStart);
                getOptionalFiniteNumber(*optsObj, "t_end", sedOpts.tEnd);
                double steps = 100.0;
                if (getOptionalFiniteNumber(*optsObj, "n_steps", steps) && steps >= 1.0) {
                    sedOpts.nSteps = static_cast<int>(steps);
                }
                const auto obs = getOptionalStringArray(*optsObj, "observables");
                if (!obs.empty()) sedOpts.observables = obs;
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "atol", d)) sedOpts.atol = d;
                if (getOptionalFiniteNumber(*optsObj, "rtol", d)) sedOpts.rtol = d;
            }
            text = bng::io::SedmlWriter::write(*pm.model, sedOpts);
        } else if (format == "omex") {
            bng::io::OmexOptions omexOpts;
            omexOpts.bnglCode = bnglSource;
            bool includeSbml = false;
            if (optsObj && optsObj->isObject()) {
                getOptionalString(*optsObj, "model_name", omexOpts.modelName);
                getOptionalString(*optsObj, "sbml_xml", omexOpts.sbmlXml);
                getOptionalString(*optsObj, "sedml_xml", omexOpts.sedmlXml);
                getOptionalBool(*optsObj, "include_metadata", omexOpts.includeMetadata);
                getOptionalBool(*optsObj, "include_sbml", includeSbml);
                if (const JsonValue* metaObj = getField(*optsObj, "metadata");
                    metaObj && metaObj->isObject()) {
                    getOptionalString(*metaObj, "title", omexOpts.metadata.title);
                    getOptionalString(*metaObj, "description", omexOpts.metadata.description);
                    getOptionalString(*metaObj, "created", omexOpts.metadata.created);
                    getOptionalString(*metaObj, "modified", omexOpts.metadata.modified);
                    const auto creators = getOptionalStringArray(*metaObj, "creators");
                    if (!creators.empty()) omexOpts.metadata.creators = creators;
                }
                if (const JsonValue* simObj = getField(*optsObj, "simulation_options");
                    simObj && simObj->isObject()) {
                    getOptionalString(*simObj, "method", omexOpts.simulationOptions.method);
                    getOptionalFiniteNumber(*simObj, "t_start", omexOpts.simulationOptions.tStart);
                    getOptionalFiniteNumber(*simObj, "t_end", omexOpts.simulationOptions.tEnd);
                    double steps = 100.0;
                    if (getOptionalFiniteNumber(*simObj, "n_steps", steps) && steps >= 1.0) {
                        omexOpts.simulationOptions.nSteps = static_cast<int>(steps);
                    }
                }
            }
            if (includeSbml && omexOpts.sbmlXml.empty()) {
                pm.exec->ensureNetwork(execOpts);
                omexOpts.sbmlXml = bng::io::SbmlWriter::write(
                    *pm.model, &*pm.exec->state().network);
            }
            const auto bundle = bng::io::OmexManifestWriter::buildArchiveBundle(*pm.model, omexOpts);
            archiveFiles = bundle.entries;
            text = bundle.manifestXml;
            isArchive = true;
        } else {
            return makeJsonResponse(buildErrorJson(
                "bngl_to_export", "unsupported", "capability", "UNSUPPORTED_FORMAT",
                "Unsupported export format in bng3_interchange: '" + format + "'", prov));
        }

        JsonWriter oss(text.size() + 512);
        oss << "{"
            << "\"ok\":true,"
            << "\"status\":\"complete\","
            << "\"op\":\"bngl_to_export\","
            << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
            << "\"format\":" << jsonString(format) << ",";
        if (isArchive) {
            oss << "\"files\":[";
            for (std::size_t i = 0; i < archiveFiles.size(); ++i) {
                if (i > 0) oss << ",";
                oss << "{"
                    << "\"path\":" << jsonString(archiveFiles[i].location) << ","
                    << "\"mime_type\":" << jsonString(archiveFiles[i].format) << ","
                    << "\"content\":" << jsonString(archiveFiles[i].content)
                    << "}";
            }
            oss << "],";
        } else {
            oss << "\"text\":" << jsonString(text) << ",";
        }
        oss << "\"buffers\":[{"
            << "\"index\":1,\"name\":\"text\",\"role\":\"text\",\"dtype\":\"utf8\","
            << "\"layout\":\"contiguous\",\"rows\":1,\"cols\":1,\"headers\":["
            << jsonString(format) << "]}],"
            << "\"warnings\":[],"
            << "\"diagnostics\":[],"
            << "\"provenance\":";
        appendProvenanceJson(oss, prov);
        oss << "}";

        HostResponse resp(oss.takeHostBuffer());
        resp.pushBuffer(HostBuffer::fromString(std::move(text)));
        return resp;
    } catch (const std::exception& ex) {
        const std::string msg = ex.what();
        if (msg.find("HOST_FS_UNSUPPORTED") != std::string::npos) {
            return makeJsonResponse(buildErrorJson(
                "bngl_to_export", "unsupported", "capability", "HOST_FS_UNSUPPORTED", msg, prov));
        }
        return makeJsonResponse(buildErrorJson(
            "bngl_to_export", "failed", "interchange", "EXPORT_ERROR", msg, prov));
    }
}

BNG_HOST_NOINLINE std::string runSelectedLna(PreparedModel& pm, const JsonValue* options,
                                           const bng::actions::InMemoryExecutionOptions& limits) {
    if (!options || !options->isObject())
        throw std::invalid_argument("Selected LNA requires an options object");
    if (!pm.model->getActions().empty() || !pm.model->getSimulationProtocol().empty() ||
        !pm.model->getEvents().empty())
        throw std::invalid_argument("Selected LNA requires a declarative model without authored actions or events");
    const auto* sel = getField(*options,"observable_names");
    const auto names = getOptionalStringArray(*options,"observable_names");
    if (!sel || !sel->isArray() || names.size() != sel->asArray().size() || names.empty() || names.size() > 8)
        throw std::invalid_argument("Selected LNA requires 1 to 8 named linear observables");
    double tEnd = 0, steps = 256;
    bng::analysis::SelectedLnaOptions opts;
    for (const auto& [key,value] : options->asObject()) {
        if (key == "observable_names") continue;
        if (!value.isNumber() || !std::isfinite(value.asNumber()) || value.asNumber() <= 0)
            throw std::invalid_argument("Selected LNA: expected a finite positive value for " + key);
        if (key == "t_end") tEnd = value.asNumber();
        else if (key == "mean_steps") steps = value.asNumber();
        else if (key == "volume") opts.volume = value.asNumber();
        else if (key == "adjoint_atol") opts.atol = value.asNumber();
        else if (key == "adjoint_rtol") opts.rtol = value.asNumber();
        else throw std::invalid_argument("Selected LNA: unsupported option " + key);
    }
    if (tEnd <= 0 || steps > 100000 || std::floor(steps) != steps)
        throw std::invalid_argument("Selected LNA requires t_end > 0 and integer mean_steps in [1,100000]");
    pm.exec->ensureNetwork(limits);
    const auto& net = *pm.exec->state().network;
    const auto width = net.species.size() + pm.model->getObservables().size() + pm.model->getFunctions().size();
    if (width > 4194304/(static_cast<std::size_t>(steps)+1))
        throw std::length_error("Selected LNA: mean-trajectory storage budget exceeded");
    bng::engine::OdeOptions ode;
    ode.method = "cvode";
    ode.sparse = true;
    ode.nSteps = static_cast<std::size_t>(steps);
    ode.tEnd = tEnd;
    bng::engine::OdeResult path;
    {
        bng::engine::OdeIntegrator integrator(*pm.model, net);
        path = integrator.integrate(ode);
    }
    if (path.truncated || path.stoppedByCondition || path.timePoints.empty() || path.timePoints.back() != tEnd)
        throw std::runtime_error("Selected LNA mean did not reach requested endpoint");
    const auto out = bng::analysis::LnaAnalyzer::analyzeSelectedEndpoint(*pm.model,net,path,names,opts);
    JsonWriter json;
    json << "{\"time\":" << jsonDouble(out.time) << ",\"fullDim\":" << net.species.size()
         << ",\"reactionCount\":" << net.reactions.size() << ",\"observableNames\":[";
    for (std::size_t a = 0; a < names.size(); ++a) json << (a ? "," : "") << jsonString(names[a]);
    json << "],\"means\":[";
    for (std::size_t a = 0; a < names.size(); ++a) json << (a ? "," : "") << jsonDouble(out.means[a]);
    json << "],\"covariance\":[";
    for (std::size_t a = 0; a < names.size(); ++a) {
        json << (a ? ",[" : "[");
        for (std::size_t b = 0; b < names.size(); ++b)
            json << (b ? "," : "") << jsonDouble(out.covariance(a,b));
        json << "]";
    }
    json << "]}";
    return json.takeString();
}

BNG_HOST_NOINLINE std::string runAnalysisLna(PreparedModel& pm, const JsonValue* optsObj) {
    bng::analysis::LnaOptions opts;
    bool wantTimeCourse = false;
    if (optsObj && optsObj->isObject()) {
        getOptionalFiniteNumber(*optsObj, "volume", opts.volume);
        getOptionalFiniteNumber(*optsObj, "jacobian_step", opts.jacobianStep);
        getOptionalFiniteNumber(*optsObj, "conservation_tol", opts.conservationTol);
        getOptionalFiniteNumber(*optsObj, "steady_state_end", opts.steadyStateEnd);
        double d = 0.0;
        if (getOptionalFiniteNumber(*optsObj, "steady_state_steps", d) && d >= 1.0) {
            opts.steadyStateSteps = static_cast<std::size_t>(d);
        }
        if (!getOptionalBool(*optsObj, "time_course", wantTimeCourse)) {
            wantTimeCourse = getField(*optsObj, "t_end") != nullptr ||
                             getField(*optsObj, "n_steps") != nullptr ||
                             getField(*optsObj, "time_points") != nullptr;
        }
    }
    if (optsObj && optsObj->isObject() && getField(*optsObj, "state")) {
        const auto state = getOptionalNumberArray(*optsObj, "state");
        double t = 0.0;
        getOptionalFiniteNumber(*optsObj, "time", t);
        return bng::analysis::LnaAnalyzer::analyzeAtState(
                   *pm.model, *pm.exec->state().network, state, t, opts)
                   .toJSON();
    }
    if (wantTimeCourse) {
        const auto& net = *pm.exec->state().network;
        const auto odeOpts = parseOdeOptions(optsObj);
        bng::engine::OdeIntegrator integ(*pm.model, net);
        const auto odeRes = integ.integrate(odeOpts);
        const auto tc = bng::analysis::LnaAnalyzer::analyzeTimeCourse(
            *pm.model, net, odeRes, opts);

        JsonWriter lnaOss(1024);
        lnaOss << "{\"fullDim\": " << tc.fullDim
               << ", \"reducedDim\": " << tc.reducedDim
               << ", \"speciesNames\": [";
        for (std::size_t i = 0; i < net.species.size(); ++i) {
            if (i > 0) lnaOss << ", ";
            lnaOss << jsonString(net.species.get(i).getSpeciesGraph().toString());
        }
        lnaOss << "], \"timePoints\": [";
        for (std::size_t i = 0; i < tc.timePoints.size(); ++i) {
            if (i > 0) lnaOss << ", ";
            lnaOss << jsonDouble(tc.timePoints[i]);
        }
        const auto appendMat2D = [&](const char* key,
                                     const std::vector<std::vector<double>>& mat) {
            lnaOss << "], \"" << key << "\": [";
            for (std::size_t r = 0; r < mat.size(); ++r) {
                if (r > 0) lnaOss << ", ";
                lnaOss << "[";
                for (std::size_t c = 0; c < mat[r].size(); ++c) {
                    if (c > 0) lnaOss << ", ";
                    lnaOss << jsonDouble(mat[r][c]);
                }
                lnaOss << "]";
            }
        };
        appendMat2D("means", tc.means);
        appendMat2D("variances", tc.variances);
        appendMat2D("fano", tc.fano);
        lnaOss << "]}";
        return lnaOss.takeString();
    }
    return bng::analysis::LnaAnalyzer::analyzeSteadyState(
               *pm.model, *pm.exec->state().network, opts)
               .toJSON();
}

BNG_HOST_NOINLINE std::string runAnalysisFitParameters(PreparedModel& pm, const JsonValue* optsObj) {
    if (!optsObj || !optsObj->isObject()) {
        throw std::runtime_error("MISSING_OPTION: fit_parameters requires 'options'");
    }
    const auto paramNames = getOptionalStringArray(*optsObj, "parameter_names");
    const auto obsNames = getOptionalStringArray(*optsObj, "observable_names");
    const auto timePoints = getOptionalNumberArray(*optsObj, "time_points");
    const auto lb = getOptionalNumberArray(*optsObj, "lower_bounds");
    const auto ub = getOptionalNumberArray(*optsObj, "upper_bounds");
    if (paramNames.empty() || obsNames.empty() || timePoints.empty() ||
        lb.size() != paramNames.size() || ub.size() != paramNames.size()) {
        throw std::runtime_error(
            "INVALID_OPTION: fit_parameters requires matching parameter_names, lower_bounds, upper_bounds, observable_names, time_points");
    }
    const auto obsMat = parseObservedValuesMatrix(*optsObj, timePoints.size(), obsNames.size());
    const auto objFn = bng::analysis::ParameterEstimation::makeBnglSseObjective(
        *pm.model, *pm.exec->state().network, paramNames, obsNames, timePoints, obsMat);

    std::string method = "nelder_mead";
    getOptionalString(*optsObj, "method", method);
    method = lowercaseCopy(method);

    if (method == "differential_evolution" || method == "de") {
        bng::analysis::DifferentialEvolutionOptions deOpts;
        double d = 0.0;
        if (getOptionalFiniteNumber(*optsObj, "population_size", d) && d >= 4.0) {
            deOpts.populationSize = static_cast<std::size_t>(d);
        }
        if (getOptionalFiniteNumber(*optsObj, "max_generations", d) && d >= 1.0) {
            deOpts.maxGenerations = static_cast<std::size_t>(d);
        }
        getOptionalFiniteNumber(*optsObj, "mutation_factor", deOpts.mutationFactor);
        getOptionalFiniteNumber(*optsObj, "crossover_prob", deOpts.crossoverProb);
        getOptionalFiniteNumber(*optsObj, "cost_tol", deOpts.costTol);
        if (getOptionalFiniteNumber(*optsObj, "seed", d) && d >= 0.0) {
            deOpts.seed = static_cast<std::uint64_t>(d);
        }
        return bng::analysis::ParameterEstimation::differentialEvolution(
                   objFn, lb, ub, deOpts)
                   .toJSON();
    }
    auto x0 = getOptionalNumberArray(*optsObj, "initial_guess");
    if (x0.empty()) {
        x0.reserve(paramNames.size());
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            x0.push_back(0.5 * (lb[i] + ub[i]));
        }
    }
    bng::analysis::NelderMeadOptions nmOpts;
    double d = 0.0;
    if (getOptionalFiniteNumber(*optsObj, "max_evaluations", d) && d >= 1.0) {
        nmOpts.maxEvaluations = static_cast<std::size_t>(d);
    }
    getOptionalFiniteNumber(*optsObj, "param_tol", nmOpts.paramTol);
    getOptionalFiniteNumber(*optsObj, "cost_tol", nmOpts.costTol);
    getOptionalFiniteNumber(*optsObj, "initial_step_fraction", nmOpts.initialStepFraction);
    return bng::analysis::ParameterEstimation::nelderMead(
               objFn, x0, lb, ub, nmOpts)
               .toJSON();
}

BNG_HOST_NOINLINE std::string runAnalysisProfileLikelihood(PreparedModel& pm, const JsonValue* optsObj) {
    if (!optsObj || !optsObj->isObject()) {
        throw std::runtime_error("MISSING_OPTION: profile_likelihood requires 'options'");
    }
    const auto paramNames = getOptionalStringArray(*optsObj, "parameter_names");
    const auto obsNames = getOptionalStringArray(*optsObj, "observable_names");
    const auto timePoints = getOptionalNumberArray(*optsObj, "time_points");
    const auto lb = getOptionalNumberArray(*optsObj, "lower_bounds");
    const auto ub = getOptionalNumberArray(*optsObj, "upper_bounds");
    if (paramNames.empty() || obsNames.empty() || timePoints.empty() ||
        lb.size() != paramNames.size() || ub.size() != paramNames.size()) {
        throw std::runtime_error(
            "INVALID_OPTION: profile_likelihood requires matching parameter_names, lower_bounds, upper_bounds, observable_names, time_points");
    }
    auto mle = getOptionalNumberArray(*optsObj, "mle_params");
    if (mle.empty()) {
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            mle.push_back(pm.model->getParameters().evaluate(paramNames[i]));
        }
    }
    const auto obsMat = parseObservedValuesMatrix(*optsObj, timePoints.size(), obsNames.size());
    const auto objFn = bng::analysis::ParameterEstimation::makeBnglSseObjective(
        *pm.model, *pm.exec->state().network, paramNames, obsNames, timePoints, obsMat);

    bng::analysis::ProfileLikelihoodOptions plOpts;
    double d = 0.0;
    if (getOptionalFiniteNumber(*optsObj, "num_grid_points", d) && d >= 2.0) {
        plOpts.numGridPoints = static_cast<std::size_t>(d);
    }
    getOptionalFiniteNumber(*optsObj, "confidence_level", plOpts.confidenceLevel);
    if (getOptionalFiniteNumber(*optsObj, "max_evaluations", d) && d >= 1.0) {
        plOpts.innerOptimizer.maxEvaluations = static_cast<std::size_t>(d);
    }
    return bng::analysis::ParameterEstimation::profileLikelihood(
               objFn, mle, lb, ub, paramNames, plOpts)
               .toJSON();
}

BNG_HOST_NOINLINE std::string runAnalysisAbcSmc(PreparedModel& pm, const JsonValue* optsObj) {
    if (!optsObj || !optsObj->isObject()) {
        throw std::runtime_error("MISSING_OPTION: abc_smc requires 'options'");
    }
    const auto paramNames = getOptionalStringArray(*optsObj, "parameter_names");
    const auto obsNames = getOptionalStringArray(*optsObj, "observable_names");
    const auto timePoints = getOptionalNumberArray(*optsObj, "time_points");
    const auto lb = getOptionalNumberArray(*optsObj, "lower_bounds");
    const auto ub = getOptionalNumberArray(*optsObj, "upper_bounds");
    if (paramNames.empty() || obsNames.empty() || timePoints.empty() ||
        lb.size() != paramNames.size() || ub.size() != paramNames.size()) {
        throw std::runtime_error(
            "INVALID_OPTION: abc_smc requires matching parameter_names, lower_bounds, upper_bounds, observable_names, time_points");
    }
    const auto obsMat = parseObservedValuesMatrix(*optsObj, timePoints.size(), obsNames.size());
    const auto sseFn = bng::analysis::ParameterEstimation::makeBnglSseObjective(
        *pm.model, *pm.exec->state().network, paramNames, obsNames, timePoints, obsMat);

    std::string distMode = "rmse";
    getOptionalString(*optsObj, "distance", distMode);
    distMode = lowercaseCopy(distMode);
    const double denom = static_cast<double>(std::max<std::size_t>(1, timePoints.size() * obsNames.size()));
    const bng::analysis::ObjectiveFn distFn = (distMode == "sse")
        ? sseFn
        : bng::analysis::ObjectiveFn([sseFn, denom](const std::vector<double>& p) {
              return std::sqrt(sseFn(p) / denom);
          });

    bng::analysis::AbcSmcOptions abcOpts;
    double d = 0.0;
    if (getOptionalFiniteNumber(*optsObj, "num_particles", d) && d >= 10.0) {
        abcOpts.numParticles = static_cast<std::size_t>(d);
    }
    if (getOptionalFiniteNumber(*optsObj, "max_populations", d) && d >= 1.0) {
        abcOpts.maxPopulations = static_cast<std::size_t>(d);
    }
    if (getOptionalFiniteNumber(*optsObj, "max_evaluations_per_pop", d) && d >= 10.0) {
        abcOpts.maxEvaluationsPerPop = static_cast<std::size_t>(d);
    }
    getOptionalFiniteNumber(*optsObj, "target_epsilon", abcOpts.targetEpsilon);
    getOptionalFiniteNumber(*optsObj, "quantile_decay", abcOpts.quantileDecay);
    if (getOptionalFiniteNumber(*optsObj, "seed", d) && d >= 0.0) {
        abcOpts.seed = static_cast<std::uint64_t>(d);
    }
    return bng::analysis::ParameterEstimation::abcSmc(distFn, lb, ub, abcOpts).toJSON();
}

BNG_HOST_NOINLINE std::string runAnalysisSobol(PreparedModel& pm, const JsonValue* optsObj) {
    if (!optsObj || !optsObj->isObject()) {
        throw std::runtime_error("MISSING_OPTION: sobol requires 'options'");
    }
    const auto paramNames = getOptionalStringArray(*optsObj, "parameter_names");
    const auto lb = getOptionalNumberArray(*optsObj, "lower_bounds");
    const auto ub = getOptionalNumberArray(*optsObj, "upper_bounds");
    if (paramNames.empty() || lb.size() != paramNames.size() || ub.size() != paramNames.size()) {
        throw std::runtime_error(
            "INVALID_OPTION: sobol requires matching parameter_names, lower_bounds, upper_bounds");
    }
    std::string obsName;
    getOptionalString(*optsObj, "observable", obsName);
    const auto& observables = pm.model->getObservables();
    if (observables.empty()) {
        throw std::runtime_error("Model has no observables for Sobol analysis");
    }
    std::size_t obsCol = 0;
    if (!obsName.empty()) {
        bool found = false;
        for (std::size_t i = 0; i < observables.size(); ++i) {
            if (observables[i].getName() == obsName) {
                obsCol = i;
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("Unknown observable for Sobol: '" + obsName + "'");
        }
    }
    std::string metric = "final";
    getOptionalString(*optsObj, "metric", metric);
    metric = lowercaseCopy(metric);
    const auto odeOpts = parseOdeOptions(optsObj);

    bng::analysis::SobolOptions sobOpts;
    sobOpts.baseSamples = 64;
    double d = 0.0;
    if (getOptionalFiniteNumber(*optsObj, "base_samples", d) && d >= 4.0) {
        sobOpts.baseSamples = static_cast<std::size_t>(d);
    }
    if (getOptionalFiniteNumber(*optsObj, "num_bootstrap", d) && d >= 10.0) {
        sobOpts.numBootstrap = static_cast<std::size_t>(d);
    }
    getOptionalFiniteNumber(*optsObj, "confidence_level", sobOpts.confidenceLevel);
    if (getOptionalFiniteNumber(*optsObj, "seed", d) && d >= 0.0) {
        sobOpts.seed = static_cast<std::uint64_t>(d);
    }

    auto& modelRef = *pm.model;
    const auto& netRef = *pm.exec->state().network;
    std::vector<bng::ast::Parameter> origParams;
    origParams.reserve(paramNames.size());
    for (const auto& name : paramNames) {
        origParams.push_back(modelRef.getParameters().get(name));
    }

    const auto scalarFn = [&](const std::vector<double>& theta) -> double {
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            bng::analysis::setTrialParameter(modelRef, paramNames[i], theta[i]);
        }
        modelRef.getParameters().evaluateAll();
        modelRef.refreshParameterDependentCompartments();

        const auto netCopy = bng::analysis::cloneNetworkWithRefreshedSeeds(modelRef, netRef);
        bng::engine::OdeIntegrator integ(modelRef, netCopy);
        const auto odeRes = integ.integrate(odeOpts);
        if (odeRes.observables.empty()) return 0.0;
        if (metric == "max") {
            double mval = -std::numeric_limits<double>::infinity();
            for (const auto& row : odeRes.observables) {
                if (obsCol < row.size()) mval = std::max(mval, row[obsCol]);
            }
            return std::isfinite(mval) ? mval : 0.0;
        }
        if (metric == "auc") {
            double auc = 0.0;
            for (std::size_t i = 1; i < odeRes.timePoints.size() && i < odeRes.observables.size(); ++i) {
                const double dt = odeRes.timePoints[i] - odeRes.timePoints[i - 1];
                const double y0 = obsCol < odeRes.observables[i - 1].size() ? odeRes.observables[i - 1][obsCol] : 0.0;
                const double y1 = obsCol < odeRes.observables[i].size() ? odeRes.observables[i][obsCol] : 0.0;
                auc += 0.5 * (y0 + y1) * dt;
            }
            return auc;
        }
        const auto& last = odeRes.observables.back();
        return obsCol < last.size() ? last[obsCol] : 0.0;
    };

    const auto sobRes = bng::analysis::ParameterEstimation::sobolAnalyze(
        scalarFn, lb, ub, paramNames, sobOpts);
    for (const auto& p : origParams) {
        modelRef.getParameters().add(p);
    }
    modelRef.getParameters().evaluateAll();
    modelRef.refreshParameterDependentCompartments();
    return sobRes.toJSON();
}

BNG_HOST_NOINLINE std::string runAnalysisResiduals(const JsonValue* optsObj) {
    if (!optsObj || !optsObj->isObject()) {
        throw std::runtime_error("MISSING_OPTION: residuals requires 'options'");
    }
    const auto simTimes = getOptionalNumberArray(*optsObj, "sim_times");
    const JsonValue* simObsVal = getField(*optsObj, "sim_observables");
    const JsonValue* expVal = getField(*optsObj, "experimental_data");
    if (simTimes.empty() || !simObsVal || !simObsVal->isObject() || !expVal || !expVal->isArray()) {
        throw std::runtime_error(
            "INVALID_OPTION: residuals requires options.sim_times, options.sim_observables, and options.experimental_data");
    }
    std::map<std::string, std::vector<double>> simObservables;
    for (const auto& [obsName, arrVal] : simObsVal->asObject()) {
        if (!arrVal.isArray()) {
            throw std::runtime_error(
                "INVALID_OPTION: sim_observables['" + obsName + "'] must be a number array");
        }
        const auto& numArr = arrVal.asArray();
        std::vector<double> series;
        series.reserve(numArr.size());
        for (const auto& num : numArr) {
            if (!num.isNumber() || !std::isfinite(num.asNumber())) {
                throw std::runtime_error(
                    "INVALID_OPTION: sim_observables entries must be finite numbers");
            }
            series.push_back(num.asNumber());
        }
        simObservables.emplace(obsName, std::move(series));
    }
    const auto& expArr = expVal->asArray();
    std::vector<bng::analysis::ExperimentalTimePoint> expPoints;
    expPoints.reserve(expArr.size());
    for (const auto& ptVal : expArr) {
        if (!ptVal.isObject()) {
            throw std::runtime_error("INVALID_OPTION: experimental_data entries must be objects");
        }
        bng::analysis::ExperimentalTimePoint pt;
        if (!getOptionalNumber(ptVal, "time", pt.time)) {
            throw std::runtime_error("INVALID_OPTION: experimental_data entry missing numeric 'time'");
        }
        const JsonValue* ptObs = getField(ptVal, "observables");
        if (!ptObs || !ptObs->isObject()) {
            throw std::runtime_error(
                "INVALID_OPTION: experimental_data entry missing object 'observables'");
        }
        for (const auto& [k, v] : ptObs->asObject()) {
            if (!v.isNumber() || !std::isfinite(v.asNumber())) {
                throw std::runtime_error(
                    "INVALID_OPTION: experimental_data observable values must be finite numbers");
            }
            pt.observables[k] = v.asNumber();
        }
        expPoints.push_back(std::move(pt));
    }
    return bng::analysis::ResidualAnalyzer::analyze(simTimes, simObservables, expPoints).toJSON();
}

BNG_HOST_NOINLINE std::string runAnalysisPosteriorPredictive(PreparedModel& pm, const JsonValue* optsObj) {
    if (!optsObj || !optsObj->isObject()) {
        throw std::runtime_error("MISSING_OPTION: posterior_predictive requires 'options'");
    }
    const auto paramNames = getOptionalStringArray(*optsObj, "parameter_names");
    const JsonValue* partVal = getField(*optsObj, "particles");
    if (paramNames.empty() || !partVal || !partVal->isArray() || partVal->asArray().empty()) {
        throw std::runtime_error(
            "INVALID_OPTION: posterior_predictive requires non-empty parameter_names and particles");
    }
    const auto& partArr = partVal->asArray();
    std::vector<std::vector<double>> particles;
    particles.reserve(partArr.size());
    for (const auto& row : partArr) {
        if (!row.isArray() || row.asArray().size() != paramNames.size()) {
            throw std::runtime_error(
                "INVALID_OPTION: each particle row must match parameter_names length");
        }
        std::vector<double> vec;
        vec.reserve(paramNames.size());
        for (const auto& num : row.asArray()) {
            if (!num.isNumber() || !std::isfinite(num.asNumber())) {
                throw std::runtime_error(
                    "INVALID_OPTION: particle entries must be finite numbers");
            }
            vec.push_back(num.asNumber());
        }
        particles.push_back(std::move(vec));
    }
    const auto weights = getOptionalNumberArray(*optsObj, "weights");
    bng::analysis::PosteriorPredictiveOptions ppcOpts;
    double d = 0.0;
    if (getOptionalNumber(*optsObj, "n_samples", d) && d >= 1.0) {
        ppcOpts.nSamples = static_cast<std::size_t>(d);
    }
    if (getOptionalNumber(*optsObj, "t_end", d) && d > 0.0) {
        ppcOpts.tEnd = d;
    }
    if (getOptionalNumber(*optsObj, "n_steps", d) && d >= 1.0) {
        ppcOpts.nSteps = static_cast<std::size_t>(d);
    }
    const auto levels = getOptionalNumberArray(*optsObj, "credible_levels");
    if (!levels.empty()) {
        ppcOpts.credibleLevels = levels;
    }
    getOptionalString(*optsObj, "method", ppcOpts.method);
    if (getOptionalNumber(*optsObj, "ssa_replicates", d) && d >= 1.0) {
        ppcOpts.ssaReplicates = static_cast<std::size_t>(d);
    }
    ppcOpts.observables = getOptionalStringArray(*optsObj, "observables");
    if (getOptionalNumber(*optsObj, "seed", d) && d >= 0.0) {
        ppcOpts.seed = static_cast<std::uint64_t>(d);
    }
    getOptionalBool(*optsObj, "keep_trajectories", ppcOpts.keepTrajectories);
    return bng::analysis::ParameterEstimation::posteriorPredictive(
               *pm.model, *pm.exec->state().network, paramNames, particles, weights, ppcOpts)
               .toJSON();
}

BNG_HOST_NOINLINE HostResponse handleAnalyze(const JsonValue& req) {
    Provenance prov;
    const std::string* analysisPtr = getOptionalStringPtr(req, "analysis");
    if (!analysisPtr || analysisPtr->empty()) {
        return makeJsonResponse(buildErrorJson(
            "analyze", "failed", "transport", "MISSING_ANALYSIS",
            "analyze requires string 'analysis'", prov));
    }
    const std::string analysis = lowercaseCopy(*analysisPtr);

    const std::string* bnglSourcePtr = getOptionalStringPtr(req, "bngl_source");
    const bool hasBngl = bnglSourcePtr != nullptr && !bnglSourcePtr->empty();
    const JsonValue* optsObj = getField(req, "options");
    bng::actions::InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = true;

    const auto requireBngl = [&](bool ensureNet) -> PreparedModel {
        if (!hasBngl) {
            throw std::runtime_error(
                "MISSING_BNGL_SOURCE: analysis '" + analysis + "' requires 'bngl_source'");
        }
        return parseAndApplyOverrides(*bnglSourcePtr, req, ensureNet, execOpts);
    };

    try {
        std::string resultJson;

        if (analysis == "crnt") {
            auto pm = requireBngl(true);
            bng::analysis::CrntOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalBool(*optsObj, "include_constant_species", opts.includeConstantSpecies);
                getOptionalFiniteNumber(*optsObj, "zero_rate_tol", opts.zeroRateTol);
                getOptionalFiniteNumber(*optsObj, "rank_tol", opts.rankTol);
            }
            resultJson = bng::analysis::CrntAnalyzer::analyze(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "conservation_laws") {
            auto pm = requireBngl(true);
            bng::analysis::CrntOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalBool(*optsObj, "include_constant_species", opts.includeConstantSpecies);
                getOptionalFiniteNumber(*optsObj, "rank_tol", opts.rankTol);
            }
            resultJson = bng::analysis::CrntAnalyzer::analyzeConservationLaws(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "stiffness") {
            auto pm = requireBngl(true);
            bng::analysis::StiffnessOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalBool(*optsObj, "evaluate_at_steady_state", opts.evaluateAtSteadyState);
                getOptionalFiniteNumber(*optsObj, "steady_state_end", opts.steadyStateEnd);
                getOptionalFiniteNumber(*optsObj, "jacobian_step", opts.jacobianStep);
                getOptionalFiniteNumber(*optsObj, "conservation_tol", opts.conservationTol);
                getOptionalFiniteNumber(*optsObj, "nonzero_eigen_tol", opts.nonzeroEigenTol);
                if (getField(*optsObj, "state")) {
                    opts.state = getOptionalNumberArray(*optsObj, "state");
                }
            }
            resultJson = bng::analysis::BifurcationAnalyzer::analyzeStiffness(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "fim") {
            auto pm = requireBngl(true);
            bng::analysis::FimOptions opts;
            opts.odeOptions = parseOdeOptions(
                optsObj && optsObj->isObject() ? getField(*optsObj, "ode_options") : optsObj);
            if (optsObj && optsObj->isObject()) {
                opts.parameterNames = getOptionalStringArray(*optsObj, "parameter_names");
                opts.observableNames = getOptionalStringArray(*optsObj, "observable_names");
                getOptionalFiniteNumber(*optsObj, "rel_step", opts.relStep);
                getOptionalFiniteNumber(*optsObj, "abs_step", opts.absStep);
                getOptionalFiniteNumber(*optsObj, "rank_tol", opts.rankTol);
                getOptionalFiniteNumber(*optsObj, "regularization", opts.regularization);
                getOptionalFiniteNumber(*optsObj, "nullspace_tol", opts.nullspaceTol);
                getOptionalBool(*optsObj, "log_parameters", opts.logParameters);
                getOptionalBool(*optsObj, "scale_by_observable_values", opts.scaleByObservableValues);
            }
            resultJson = bng::analysis::FimAnalyzer::analyze(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "flux") {
            auto pm = requireBngl(true);
            const auto& net = *pm.exec->state().network;
            if (optsObj && optsObj->isObject() && getField(*optsObj, "state")) {
                const auto state = getOptionalNumberArray(*optsObj, "state");
                double t = 0.0;
                getOptionalFiniteNumber(*optsObj, "time", t);
                resultJson = bng::analysis::FluxAnalyzer::analyzeAtState(
                                 *pm.model, net, t, state)
                                 .toJSON();
            } else {
                const auto odeOpts = parseOdeOptions(optsObj);
                bng::engine::OdeIntegrator integ(*pm.model, net);
                const auto odeRes = integ.integrate(odeOpts);
                resultJson = bng::analysis::FluxAnalyzer::analyzeTrajectory(
                                 *pm.model, net, odeRes)
                                 .toJSON();
            }
        } else if (analysis == "bifurcation_stability") {
            auto pm = requireBngl(true);
            bng::analysis::BifurcationOptions opts;
            if (!optsObj || !optsObj->isObject() ||
                !getOptionalString(*optsObj, "parameter_name", opts.parameterName) ||
                opts.parameterName.empty()) {
                throw std::runtime_error(
                    "MISSING_OPTION: bifurcation_stability requires 'options.parameter_name'");
            }
            getOptionalFiniteNumber(*optsObj, "param_min", opts.paramMin);
            getOptionalFiniteNumber(*optsObj, "param_max", opts.paramMax);
            double d = 0.0;
            if (getOptionalFiniteNumber(*optsObj, "num_steps", d) && d >= 1.0) {
                opts.numSteps = static_cast<std::size_t>(d);
            }
            getOptionalBool(*optsObj, "bidirectional", opts.bidirectional);
            getOptionalFiniteNumber(*optsObj, "steady_state_end", opts.steadyStateEnd);
            getOptionalFiniteNumber(*optsObj, "newton_tol", opts.newtonTol);
            if (getOptionalFiniteNumber(*optsObj, "max_newton_iter", d) && d >= 1.0) {
                opts.maxNewtonIter = static_cast<int>(d);
            }
            getOptionalFiniteNumber(*optsObj, "jacobian_step", opts.jacobianStep);
            getOptionalFiniteNumber(*optsObj, "conservation_tol", opts.conservationTol);
            getOptionalFiniteNumber(*optsObj, "stability_tol", opts.stabilityTol);
            getOptionalFiniteNumber(*optsObj, "hopf_imag_tol", opts.hopfImagTol);
            getOptionalFiniteNumber(*optsObj, "hysteresis_jump_tol", opts.hysteresisJumpTol);

            resultJson = bng::analysis::BifurcationAnalyzer::analyze(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "rule_blocker") {
            auto pm = requireBngl(true);
            resultJson = bng::engine::RuleBlocker::analyzeBlockedRules(
                             *pm.model, *pm.exec->state().network)
                             .toJSON();
        } else if (analysis == "species_provenance") {
            auto pm = requireBngl(true);
            std::size_t targetIdx = 0;
            if (optsObj && optsObj->isObject()) {
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "species_index", d) && d >= 0.0) {
                    targetIdx = static_cast<std::size_t>(d);
                }
            }
            resultJson = bng::engine::RuleBlocker::traceSpeciesProvenance(
                             *pm.exec->state().network, targetIdx)
                             .toJSON();
        } else if (analysis == "bpsl") {
            if (!optsObj || !optsObj->isObject()) {
                throw std::runtime_error("MISSING_INPUT: bpsl requires 'options.spec', 'options.time', and 'options.observables'");
            }
            std::string spec;
            if (!getOptionalString(*optsObj, "spec", spec) || spec.empty()) {
                throw std::runtime_error("MISSING_INPUT: bpsl requires non-empty 'options.spec'");
            }
            const auto time = getOptionalNumberArray(*optsObj, "time");
            std::unordered_map<std::string, std::vector<double>> observables;
            if (const JsonValue* obsObj = getField(*optsObj, "observables");
                obsObj && obsObj->isObject()) {
                for (const auto& [k, v] : obsObj->asObject()) {
                    if (v.isArray()) {
                        const auto& vArr = v.asArray();
                        std::vector<double> arr;
                        arr.reserve(vArr.size());
                        for (const auto& item : vArr) {
                            if (item.isNumber()) arr.push_back(item.asNumber());
                        }
                        observables[k] = std::move(arr);
                    }
                }
            }
            resultJson = bng::analysis::BpslEvaluator::evaluateText(spec, time, observables).toJSON();
        } else if (analysis == "network_metrics") {
            bng::analysis::NetworkMetricsOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalBool(*optsObj, "directed", opts.directed);
                getOptionalBool(*optsObj, "compute_centrality", opts.computeCentrality);
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "max_centrality_nodes", d) && d >= 1.0) {
                    opts.maxCentralityNodes = static_cast<std::size_t>(d);
                }
                getOptionalFiniteNumber(*optsObj, "pagerank_damping", opts.pagerankDamping);
                if (getOptionalFiniteNumber(*optsObj, "pagerank_max_iter", d) && d >= 1.0) {
                    opts.pagerankMaxIter = static_cast<int>(d);
                }
                getOptionalFiniteNumber(*optsObj, "pagerank_tol", opts.pagerankTol);
                if (getOptionalFiniteNumber(*optsObj, "top_hubs", d) && d >= 1.0) {
                    opts.topHubs = static_cast<std::size_t>(d);
                }
            }
            if (hasBngl) {
                auto pm = requireBngl(true);
                resultJson = bng::analysis::NetworkMetrics::analyze(
                                 *pm.exec->state().network, opts)
                                 .toJSON();
            } else if (optsObj && optsObj->isObject() && getField(*optsObj, "node_labels") &&
                       getField(*optsObj, "edges")) {
                const auto labels = getOptionalStringArray(*optsObj, "node_labels");
                const JsonValue* edgesVal = getField(*optsObj, "edges");
                std::vector<std::pair<std::size_t, std::size_t>> edges;
                if (edgesVal && edgesVal->isArray()) {
                    for (const auto& pairVal : edgesVal->asArray()) {
                        if (pairVal.isArray() && pairVal.asArray().size() >= 2 &&
                            pairVal.asArray()[0].isNumber() && pairVal.asArray()[1].isNumber()) {
                            edges.emplace_back(
                                static_cast<std::size_t>(pairVal.asArray()[0].asNumber()),
                                static_cast<std::size_t>(pairVal.asArray()[1].asNumber()));
                        }
                    }
                }
                resultJson = bng::analysis::NetworkMetrics::analyzeAdjacency(
                                 labels, edges, opts)
                                 .toJSON();
            } else {
                throw std::runtime_error(
                    "MISSING_INPUT: network_metrics requires 'bngl_source' or 'options.node_labels'+'options.edges'");
            }
        } else if (analysis == "qssa_reduction") {
            auto pm = requireBngl(true);
            bng::analysis::QssaOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalFiniteNumber(*optsObj, "t_end", opts.tEnd);
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "n_steps", d) && d >= 2.0) {
                    opts.nSteps = static_cast<std::size_t>(d);
                }
                getOptionalFiniteNumber(*optsObj, "min_timescale_gap", opts.minTimescaleGap);
                getOptionalFiniteNumber(*optsObj, "max_allowed_relative_error", opts.maxAllowedRelativeError);
            }
            resultJson = bng::analysis::QssaReducer::reduce(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "lna_selected_endpoint") {
            execOpts.maxSpeciesBudget = BNG_HOST_DEFAULT_MAX_SPECIES;
            execOpts.maxReactionsBudget = BNG_HOST_DEFAULT_MAX_REACTIONS;
            execOpts.maxIterationsBudget = BNG_HOST_DEFAULT_MAX_ITERATIONS;
            auto pm = requireBngl(false);
            resultJson = runSelectedLna(pm, optsObj, execOpts);
        } else if (analysis == "lna") {
            auto pm = requireBngl(true);
            resultJson = runAnalysisLna(pm, optsObj);
        } else if (analysis == "first_passage_time") {
            auto pm = requireBngl(true);
            bng::analysis::FirstPassageTimeOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalString(*optsObj, "observable_name", opts.observableName);
                getOptionalFiniteNumber(*optsObj, "threshold", opts.threshold);
                getOptionalString(*optsObj, "comparison", opts.comparison);
                getOptionalFiniteNumber(*optsObj, "t_max", opts.tMax);
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "num_trajectories", d) && d >= 1.0) {
                    opts.numTrajectories = static_cast<std::size_t>(d);
                }
                if (getOptionalFiniteNumber(*optsObj, "seed", d) && d >= 0.0) {
                    opts.seed = static_cast<std::uint64_t>(d);
                }
            }
            resultJson = bng::analysis::FirstPassageTime::analyze(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "reaction_information_theory") {
            auto pm = requireBngl(true);
            bng::analysis::ReactionInfoOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalFiniteNumber(*optsObj, "t_end", opts.tEnd);
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "num_time_bins", d) && d >= 2.0) {
                    opts.numTimeBins = static_cast<std::size_t>(d);
                }
                if (getOptionalFiniteNumber(*optsObj, "seed", d) && d >= 0.0) {
                    opts.seed = static_cast<std::uint64_t>(d);
                }
            }
            resultJson = bng::analysis::FirstPassageTime::analyzeReactionInformation(
                             *pm.model, *pm.exec->state().network, opts)
                             .toJSON();
        } else if (analysis == "nca") {
            bng::analysis::NcaOptions opts;
            if (optsObj && optsObj->isObject()) {
                getOptionalFiniteNumber(*optsObj, "dose", opts.dose);
                getOptionalFiniteNumber(*optsObj, "interval_tau", opts.intervalTau);
                getOptionalFiniteNumber(*optsObj, "mic", opts.mic);
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "min_terminal_points", d) && d >= 2.0) {
                    opts.minTerminalPoints = static_cast<std::size_t>(d);
                }
                getOptionalBool(*optsObj, "linear_up_log_down", opts.linearUpLogDown);
            }
            std::vector<double> times;
            std::vector<double> conc;
            if (optsObj && optsObj->isObject() &&
                getField(*optsObj, "times") && getField(*optsObj, "concentrations")) {
                times = getOptionalNumberArray(*optsObj, "times");
                conc = getOptionalNumberArray(*optsObj, "concentrations");
            } else if (hasBngl) {
                auto pm = requireBngl(true);
                const auto odeOpts = parseOdeOptions(optsObj);
                bng::engine::OdeIntegrator integ(*pm.model, *pm.exec->state().network);
                const auto odeRes = integ.integrate(odeOpts);
                std::string obsName;
                if (optsObj && optsObj->isObject()) {
                    getOptionalString(*optsObj, "observable", obsName);
                }
                std::size_t obsCol = 0;
                const auto& observables = pm.model->getObservables();
                if (observables.empty()) {
                    throw std::runtime_error("Model has no observables for NCA analysis");
                }
                if (!obsName.empty()) {
                    bool found = false;
                    for (std::size_t i = 0; i < observables.size(); ++i) {
                        if (observables[i].getName() == obsName) {
                            obsCol = i;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        throw std::runtime_error("Unknown observable for NCA: '" + obsName + "'");
                    }
                }
                times = odeRes.timePoints;
                conc.reserve(odeRes.observables.size());
                for (const auto& row : odeRes.observables) {
                    conc.push_back(obsCol < row.size() ? row[obsCol] : 0.0);
                }
            } else {
                throw std::runtime_error(
                    "MISSING_INPUT: nca requires 'options.times'+'options.concentrations' or 'bngl_source'");
            }
            resultJson = bng::analysis::NcaAnalyzer::analyze(times, conc, opts).toJSON();
        } else if (analysis == "fit_parameters") {
            auto pm = requireBngl(true);
            resultJson = runAnalysisFitParameters(pm, optsObj);
        } else if (analysis == "profile_likelihood") {
            auto pm = requireBngl(true);
            resultJson = runAnalysisProfileLikelihood(pm, optsObj);
        } else if (analysis == "abc_smc") {
            auto pm = requireBngl(true);
            resultJson = runAnalysisAbcSmc(pm, optsObj);
        } else if (analysis == "sobol_bngl") {
            auto pm = requireBngl(true);
            if (!optsObj || !optsObj->isObject()) {
                throw std::runtime_error("MISSING_INPUT: sobol_bngl requires options");
            }
            const auto paramNames = getOptionalStringArray(*optsObj, "parameter_names");
            const auto lb = getOptionalNumberArray(*optsObj, "lower_bounds");
            const auto ub = getOptionalNumberArray(*optsObj, "upper_bounds");
            std::string obsName;
            getOptionalString(*optsObj, "observable_name", obsName);
            double evalTime = 1.0;
            getOptionalFiniteNumber(*optsObj, "eval_time", evalTime);
            bng::analysis::SobolOptions sOpts;
            double d = 0.0;
            if (getOptionalFiniteNumber(*optsObj, "base_samples", d) && d >= 4.0) {
                sOpts.baseSamples = static_cast<std::size_t>(d);
            }
            if (getOptionalFiniteNumber(*optsObj, "seed", d) && d >= 0.0) {
                sOpts.seed = static_cast<std::uint64_t>(d);
            }
            resultJson = bng::analysis::ParameterEstimation::sobolAnalyzeBngl(
                             *pm.model, *pm.exec->state().network, paramNames, lb, ub, obsName, evalTime, sOpts)
                             .toJSON();
        } else if (analysis == "sobol") {
            auto pm = requireBngl(true);
            resultJson = runAnalysisSobol(pm, optsObj);
        } else if (analysis == "temporal_it") {
            bng::analysis::TemporalInfoOptions tiOpts;
            if (optsObj && optsObj->isObject()) {
                double d = 0.0;
                if (getOptionalFiniteNumber(*optsObj, "num_time_bins", d) && d >= 2.0) {
                    tiOpts.numTimeBins = static_cast<std::size_t>(d);
                }
                if (getOptionalFiniteNumber(*optsObj, "state_quantization_levels", d) && d >= 2.0) {
                    tiOpts.stateQuantizationLevels = static_cast<std::size_t>(d);
                }
                if (getOptionalFiniteNumber(*optsObj, "lag_steps", d) && d >= 1.0) {
                    tiOpts.lagSteps = static_cast<std::size_t>(d);
                }
            }

            if (optsObj && optsObj->isObject() && getField(*optsObj, "events")) {
                const JsonValue* evArr = getField(*optsObj, "events");
                std::vector<bng::analysis::FiringEvent> events;
                if (evArr && evArr->isArray()) {
                    for (const auto& item : evArr->asArray()) {
                        if (!item.isObject()) continue;
                        double t = 0.0;
                        double ruleIdx = 0.0;
                        if (getOptionalFiniteNumber(item, "time", t)) {
                            getOptionalFiniteNumber(item, "rule_index", ruleIdx);
                            events.push_back({t, static_cast<std::size_t>(std::max(0.0, ruleIdx))});
                        }
                    }
                }
                const auto chNames = getOptionalStringArray(*optsObj, "channel_names");
                double tStart = 0.0;
                double tEnd = 100.0;
                getOptionalFiniteNumber(*optsObj, "t_start", tStart);
                getOptionalFiniteNumber(*optsObj, "t_end", tEnd);
                resultJson = bng::analysis::ParameterEstimation::analyzeFiringLog(
                                 events, chNames, tStart, tEnd, tiOpts)
                                 .toJSON();
            } else if (optsObj && optsObj->isObject() && getField(*optsObj, "series")) {
                const JsonValue* ser = getField(*optsObj, "series");
                if (!ser || !ser->isArray() || ser->asArray().empty() || !ser->asArray()[0].isArray()) {
                    throw std::runtime_error("INVALID_OPTION: options.series must be a non-empty 2D number array");
                }
                const auto& serArr = ser->asArray();
                const std::size_t nRows = serArr.size();
                const std::size_t nCols = serArr[0].asArray().size();
                bng::analysis::DenseMatrix mat(nRows, nCols, 0.0);
                for (std::size_t r = 0; r < nRows; ++r) {
                    const auto& row = serArr[r];
                    if (!row.isArray() || row.asArray().size() != nCols) {
                        throw std::runtime_error("INVALID_OPTION: options.series rows must have uniform length");
                    }
                    const auto& rowArr = row.asArray();
                    for (std::size_t c = 0; c < nCols; ++c) {
                        if (!rowArr[c].isNumber() || !std::isfinite(rowArr[c].asNumber())) {
                            throw std::runtime_error("INVALID_OPTION: options.series entries must be finite numbers");
                        }
                        mat(r, c) = rowArr[c].asNumber();
                    }
                }
                const auto chNames = getOptionalStringArray(*optsObj, "channel_names");
                resultJson = bng::analysis::ParameterEstimation::analyzeTimeSeriesMatrix(
                                 mat, chNames, tiOpts)
                                 .toJSON();
            } else if (hasBngl) {
                auto pm = requireBngl(true);
                const auto odeOpts = parseOdeOptions(optsObj);
                bng::engine::OdeIntegrator integ(*pm.model, *pm.exec->state().network);
                const auto odeRes = integ.integrate(odeOpts);
                const std::size_t nRows = odeRes.observables.size();
                const std::size_t nCols = nRows > 0 ? odeRes.observables[0].size() : 0;
                bng::analysis::DenseMatrix mat(nRows, nCols, 0.0);
                for (std::size_t r = 0; r < nRows; ++r) {
                    for (std::size_t c = 0; c < nCols && c < odeRes.observables[r].size(); ++c) {
                        mat(r, c) = odeRes.observables[r][c];
                    }
                }
                std::vector<std::string> chNames;
                for (const auto& obs : pm.model->getObservables()) {
                    chNames.push_back(obs.getName());
                }
                resultJson = bng::analysis::ParameterEstimation::analyzeTimeSeriesMatrix(
                                 mat, chNames, tiOpts)
                                 .toJSON();
            } else {
                throw std::runtime_error(
                    "MISSING_INPUT: temporal_it requires 'options.events', 'options.series', or 'bngl_source'");
            }
        } else if (analysis == "residuals") {
            resultJson = runAnalysisResiduals(optsObj);
        } else if (analysis == "posterior_predictive") {
            auto pm = requireBngl(true);
            resultJson = runAnalysisPosteriorPredictive(pm, optsObj);
        } else if (analysis == "mass_balance") {
            bool checkExpanded = false;
            if (optsObj && optsObj->isObject()) {
                getOptionalBool(*optsObj, "check_expanded_reactions", checkExpanded);
            }
            auto pm = requireBngl(checkExpanded);
            const auto* net = (checkExpanded && pm.exec && pm.exec->state().network.has_value())
                ? &(*pm.exec->state().network)
                : nullptr;
            const auto issues = bng::compile::StaticValidator::checkMassBalance(
                *pm.model,
                net ? &net->species : nullptr,
                net ? &net->reactions : nullptr);
            JsonWriter mbOss;
            mbOss << "{\"balanced\":" << (issues.empty() ? "true" : "false")
                  << ",\"issue_count\":" << issues.size()
                  << ",\"issues\":[";
            for (std::size_t i = 0; i < issues.size(); ++i) {
                if (i > 0) mbOss << ",";
                mbOss << "{\"ruleName\":" << jsonString(issues[i].ruleName)
                      << ",\"issue\":" << jsonString(issues[i].issue)
                      << ",\"severity\":" << jsonString(issues[i].severity)
                      << ",\"source\":" << jsonString(issues[i].source)
                      << ",\"deltas\":{";
                bool firstDelta = true;
                for (const auto& [mol, delta] : issues[i].deltas) {
                    if (!firstDelta) mbOss << ",";
                    firstDelta = false;
                    mbOss << jsonString(mol) << ":" << delta;
                }
                mbOss << "}}";
            }
            mbOss << "]}";
            resultJson = mbOss.takeString();
        } else {
            return makeJsonResponse(buildErrorJson(
                "analyze", "unsupported", "capability", "UNSUPPORTED_ANALYSIS",
                "Unsupported analysis kind in bng3_interchange: '" + analysis + "'", prov));
        }

        JsonWriter oss(resultJson.size() + 512);
        oss << "{"
            << "\"ok\":true,"
            << "\"status\":\"complete\","
            << "\"op\":\"analyze\","
            << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
            << "\"analysis\":" << jsonString(analysis) << ","
            << "\"result\":" << resultJson << ","
            << "\"buffers\":[{"
            << "\"index\":1,\"name\":\"result\",\"role\":\"json\",\"dtype\":\"utf8\","
            << "\"layout\":\"contiguous\",\"rows\":1,\"cols\":1,\"headers\":["
            << jsonString(analysis) << "]}],"
            << "\"warnings\":[],"
            << "\"diagnostics\":[],"
            << "\"provenance\":";
        appendProvenanceJson(oss, prov);
        oss << "}";

        HostResponse resp(oss.takeHostBuffer());
        resp.pushBuffer(HostBuffer::fromString(std::move(resultJson)));
        return resp;
    } catch (const std::exception& ex) {
        const std::string msg = ex.what();
        if (msg.find("HOST_FS_UNSUPPORTED") != std::string::npos) {
            return makeJsonResponse(buildErrorJson(
                "analyze", "unsupported", "capability", "HOST_FS_UNSUPPORTED", msg, prov));
        }
        return makeJsonResponse(buildErrorJson(
            "analyze", "failed", "analysis", "ANALYSIS_ERROR", msg, prov));
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// ABI v1 C Exports
// ---------------------------------------------------------------------------

extern "C" {

BNG_HOST_EXPORT uint32_t bng_host_abi(void) {
    return BNG_HOST_ABI_VERSION;
}

BNG_HOST_EXPORT uint32_t bng_host_open(void) {
    auto ctx = std::make_unique<HostContext>();
    auto& reg = registry();
    uint32_t id = 0;
    do {
        id = reg.nextCtx++;
        if (id == 0) id = reg.nextCtx++;
    } while (reg.contexts.contains(id));
    reg.contexts.insert(id, std::move(ctx));
    return id;
}

BNG_HOST_EXPORT int32_t bng_host_call(uint32_t ctx,
                                      const uint8_t* req_json_utf8,
                                      uint32_t req_bytes,
                                      uint32_t* out_resp_handle) {
    if (!out_resp_handle) return BNG_HOST_ERR_INVALID_ARG;
    *out_resp_handle = 0;

    HostContext* context = findContext(ctx);
    if (!context) return BNG_HOST_ERR_INVALID_CTX;
    if (req_bytes > 0 && !req_json_utf8) return BNG_HOST_ERR_INVALID_ARG;

    Provenance baseProv;
    try {
        std::string_view reqView(
            reinterpret_cast<const char*>(req_json_utf8), req_bytes);
        JsonValue parsed;
        std::string parseErr;
        JsonParser parser(reqView);
        if (!parser.parseRootObject(parsed, parseErr)) {
            auto resp = makeJsonResponse(buildErrorJson(
                "", "failed", "transport", "INVALID_JSON", parseErr, baseProv));
            *out_resp_handle = storeResponse(*context, std::move(resp));
            return BNG_HOST_OK;
        }

        const std::string* opPtr = getOptionalStringPtr(parsed, "op");
        if (!opPtr || opPtr->empty()) {
            auto resp = makeJsonResponse(buildErrorJson(
                "", "failed", "transport", "MISSING_OP",
                "Request JSON must include non-empty string 'op'", baseProv));
            *out_resp_handle = storeResponse(*context, std::move(resp));
            return BNG_HOST_OK;
        }
        const std::string& op = *opPtr;

        HostResponse resp;
        if (op == "hello") {
            resp = handleHello();
        } else if (op == "sbml_to_bngl") {
            resp = handleSbmlToBngl(parsed);
        } else if (op == "bngl_to_export") {
            resp = handleBnglToExport(parsed);
        } else if (op == "analyze") {
            resp = handleAnalyze(parsed);
        } else {
            resp = makeJsonResponse(buildErrorJson(
                op, "unsupported", "capability", "UNSUPPORTED_OP",
                "Unsupported op in bng3_interchange: '" + op + "'", baseProv));
        }

        *out_resp_handle = storeResponse(*context, std::move(resp));
        return BNG_HOST_OK;
    } catch (const std::exception& ex) {
        auto resp = makeJsonResponse(buildErrorJson(
            "", "failed", "transport", "INTERNAL_EXCEPTION", ex.what(), baseProv));
        *out_resp_handle = storeResponse(*context, std::move(resp));
        return BNG_HOST_OK;
    } catch (...) {
        return BNG_HOST_ERR_INTERNAL;
    }
}

BNG_HOST_EXPORT int32_t bng_host_buffer_size(uint32_t ctx,
                                             uint32_t resp_handle,
                                             uint32_t buf_idx,
                                             uint32_t* out_bytes) {
    if (!out_bytes) return BNG_HOST_ERR_INVALID_ARG;
    *out_bytes = 0;
    HostContext* context = findContext(ctx);
    if (!context) return BNG_HOST_ERR_INVALID_CTX;
    const HostResponse* resp = context->responses.find(resp_handle);
    if (!resp) return BNG_HOST_ERR_INVALID_HANDLE;
    if (buf_idx >= resp->bufferCount()) return BNG_HOST_ERR_INVALID_BUFFER;
    const std::size_t sz = resp->bufferAt(buf_idx).size();
    if (sz > std::numeric_limits<uint32_t>::max()) {
        return BNG_HOST_ERR_OUT_OF_RANGE;
    }
    *out_bytes = static_cast<uint32_t>(sz);
    return BNG_HOST_OK;
}

BNG_HOST_EXPORT int32_t bng_host_copy(uint32_t ctx,
                                      uint32_t resp_handle,
                                      uint32_t buf_idx,
                                      uint32_t offset,
                                      uint8_t* dst,
                                      uint32_t n) {
    HostContext* context = findContext(ctx);
    if (!context) return BNG_HOST_ERR_INVALID_CTX;
    const HostResponse* resp = context->responses.find(resp_handle);
    if (!resp) return BNG_HOST_ERR_INVALID_HANDLE;
    if (buf_idx >= resp->bufferCount()) return BNG_HOST_ERR_INVALID_BUFFER;
    const auto& src = resp->bufferAt(buf_idx);
    const uint64_t end = static_cast<uint64_t>(offset) + static_cast<uint64_t>(n);
    if (end > src.size()) return BNG_HOST_ERR_OUT_OF_RANGE;
    if (n > 0) {
        if (!dst) return BNG_HOST_ERR_INVALID_ARG;
        std::memcpy(dst, src.data() + offset, n);
    }
    return BNG_HOST_OK;
}

BNG_HOST_EXPORT int32_t bng_host_release(uint32_t ctx, uint32_t handle) {
    HostContext* context = findContext(ctx);
    if (!context) return BNG_HOST_ERR_INVALID_CTX;
    if (context->responses.erase(handle)) return BNG_HOST_OK;
    return BNG_HOST_ERR_INVALID_HANDLE;
}

BNG_HOST_EXPORT void bng_host_close(uint32_t ctx) {
    if (ctx == 0) return;
    registry().contexts.erase(ctx);
}

BNG_HOST_EXPORT void* bng_host_alloc(uint32_t n) {
    if (n == 0) n = 1;
    return std::malloc(n);
}

BNG_HOST_EXPORT void bng_host_free(void* p) {
    std::free(p);
}

}  // extern "C"
