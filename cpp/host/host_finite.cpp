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
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "host_abi.h"
#include "host_json.hpp"

#include "actions/InMemoryActionExecutor.hpp"
#include "ast/Model.hpp"
#include "compile/Capabilities.hpp"
#include "compile/Document.hpp"
#include "compile/StaticValidator.hpp"
#include "compile/SymbolLiveness.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/ObservableProjection.hpp"
#include "io/ContactMapWriter.hpp"
#include "io/NetWriter.hpp"
#include "io/ProcessGraphWriter.hpp"
#include "io/ReactionNetworkGraphWriter.hpp"
#include "io/RegulatoryGraphWriter.hpp"
#include "io/RuleInfluenceGraphWriter.hpp"
#include "parser/ParseBngl.hpp"

#ifndef BNG3_VERSION_STRING
#define BNG3_VERSION_STRING "3.0.0a1"
#endif

#ifndef BNG3_GIT_COMMIT
#define BNG3_GIT_COMMIT "unknown"
#endif

namespace {

static constexpr const char* kModuleName = "bng3_finite";

using bng::host::HandleMap;
using bng::host::HostBuffer;
using bng::host::HostResponse;
using bng::host::JsonParser;
using bng::host::JsonValue;
using bng::host::JsonWriter;
using bng::host::ResponseStore;
using bng::host::getField;
using bng::host::getMutableStringPtr;
using bng::host::getOptionalBool;
using bng::host::getOptionalNumber;
using bng::host::getOptionalString;
using bng::host::getOptionalStringPtr;
using bng::host::jsonDouble;
using bng::host::jsonNullableDouble;
using bng::host::jsonNullableString;
using bng::host::jsonNullableU32;
using bng::host::jsonString;
using bng::host::makeJsonResponse;
using bng::host::makeStaticJsonResponse;

bool parseNumberMap(const JsonValue* val, std::map<std::string, double>& out,
                    const std::string& fieldName, std::string& err) {
    out.clear();
    if (!val || val->isNull()) return true;
    if (!val->isObject()) {
        err = fieldName + " must be a JSON object";
        return false;
    }
    for (const auto& [k, v] : val->asObject()) {
        if (!v.isNumber() || !std::isfinite(v.asNumber())) {
            err = fieldName + " entry '" + k + "' must be a finite number";
            return false;
        }
        out[k] = v.asNumber();
    }
    return true;
}

// ---------------------------------------------------------------------------
// Handle / Context / Session bookkeeping
// ---------------------------------------------------------------------------

struct HostedSession {
    std::string sourceName = "inline.bngl";
    std::string bnglSource;
    std::unique_ptr<bng::ast::Model> model;
    std::unique_ptr<bng::actions::InMemoryActionExecutor> executor;
};

struct HostContext {
    uint32_t nextHandleId = 1;
    ResponseStore responses;
    HandleMap<HostedSession> sessions;
};

struct ContextRegistry {
    uint32_t nextCtxId = 1;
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

uint32_t allocateHandle(HostContext& ctx) {
    uint32_t handle = ctx.nextHandleId++;
    if (handle == 0) handle = ctx.nextHandleId++;
    return handle;
}

uint32_t storeResponse(HostContext& ctx, HostResponse resp) {
    uint32_t handle = allocateHandle(ctx);
    ctx.responses.insert(handle, std::move(resp));
    return handle;
}

uint32_t storeSession(HostContext& ctx, std::unique_ptr<HostedSession> sess) {
    uint32_t handle = allocateHandle(ctx);
    ctx.sessions.insert(handle, std::move(sess));
    return handle;
}

HostedSession* findSession(HostContext& ctx, const JsonValue& req,
                           std::string& errCode, std::string& errMsg) {
    double handleNum = 0.0;
    if (!getOptionalNumber(req, "session_handle", handleNum) ||
        !std::isfinite(handleNum) || handleNum < 1.0 ||
        handleNum > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
        std::floor(handleNum) != handleNum) {
        errCode = "INVALID_SESSION_HANDLE";
        errMsg = "Request requires a valid integer 'session_handle'";
        return nullptr;
    }
    const uint32_t handle = static_cast<uint32_t>(handleNum);
    HostedSession* sess = ctx.sessions.find(handle);
    if (!sess) {
        errCode = "INVALID_SESSION_HANDLE";
        errMsg = "Session handle is unknown or already released";
        return nullptr;
    }
    return sess;
}

// ---------------------------------------------------------------------------
// JSON Envelope & Provenance helpers
// ---------------------------------------------------------------------------

struct Provenance {
    bool networkFree = false;
    std::string engineCore = "none";
    bool xmlBypassed = true;
    bool fallbackUsed = false;
    bool truncated = false;
    std::string truncationReason;
    bool hasLastValidTime = false;
    double lastValidTime = 0.0;
    uint32_t phasesExecuted = 0;
    uint32_t phasesRequested = 0;
    std::string solver = "none";
    bool hasSeed = false;
    uint32_t seed = 0;
};

void appendProvenanceJson(JsonWriter& oss, const Provenance& p) {
    oss << "{"
        << "\"network_free\":" << (p.networkFree ? "true" : "false") << ","
        << "\"engine_core\":" << jsonString(p.engineCore) << ","
        << "\"xml_bypassed\":" << (p.xmlBypassed ? "true" : "false") << ","
        << "\"fallback_used\":" << (p.fallbackUsed ? "true" : "false") << ","
        << "\"truncated\":" << (p.truncated ? "true" : "false") << ","
        << "\"truncation_reason\":"
        << jsonNullableString(p.truncationReason) << ","
        << "\"last_valid_time\":"
        << jsonNullableDouble(p.hasLastValidTime, p.lastValidTime) << ","
        << "\"phases_executed\":" << p.phasesExecuted << ","
        << "\"phases_requested\":" << p.phasesRequested << ","
        << "\"bng3_commit\":" << jsonString(BNG3_GIT_COMMIT) << ","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"module\":" << jsonString(kModuleName) << ","
        << "\"solver\":" << jsonString(p.solver) << ","
        << "\"seed\":" << jsonNullableU32(p.hasSeed, p.seed)
        << "}";
}

struct DiagnosticItem {
    std::string severity = "error";
    std::string code;
    std::string stage;
    std::string message;
    std::string suggestion;
    bool hasLine = false;
    uint32_t line = 0;
    bool hasColumn = false;
    uint32_t column = 0;
    std::string entity;
};

void appendDiagnosticsJson(JsonWriter& oss,
                           const std::vector<DiagnosticItem>& diags) {
    oss << "[";
    for (std::size_t i = 0; i < diags.size(); ++i) {
        if (i > 0) oss << ",";
        const auto& d = diags[i];
        oss << "{\"severity\":" << jsonString(d.severity);
        if (!d.code.empty()) oss << ",\"code\":" << jsonString(d.code);
        if (!d.stage.empty()) oss << ",\"stage\":" << jsonString(d.stage);
        oss << ",\"message\":" << jsonString(d.message);
        if (!d.suggestion.empty()) oss << ",\"suggestion\":" << jsonString(d.suggestion);
        if (d.hasLine) oss << ",\"line\":" << d.line;
        if (d.hasColumn) oss << ",\"column\":" << d.column;
        if (!d.entity.empty()) oss << ",\"entity\":" << jsonString(d.entity);
        oss << "}";
    }
    oss << "]";
}

void collectCompileDiagnostics(const bng::compile::Document& doc,
                               const bng::compile::CapabilityReport& cap,
                               std::vector<DiagnosticItem>& out) {
    for (const auto& d : doc.diagnostics()) {
        DiagnosticItem item;
        item.severity = d.severity == bng::compile::Severity::Error
            ? "error"
            : (d.severity == bng::compile::Severity::Warning ? "warning" : "info");
        item.stage = "compile";
        item.message = d.message;
        if (d.source) {
            item.hasLine = true;
            item.line = static_cast<uint32_t>(d.source->line);
            item.hasColumn = true;
            item.column = static_cast<uint32_t>(d.source->column);
        }
        if (d.entity) item.entity = *d.entity;
        out.push_back(std::move(item));
    }
    for (const auto& d : cap.diagnostics()) {
        DiagnosticItem item;
        item.severity = d.severity == bng::compile::Severity::Error
            ? "error"
            : (d.severity == bng::compile::Severity::Warning ? "warning" : "info");
        item.stage = "capability";
        item.message = d.message;
        if (d.source) {
            item.hasLine = true;
            item.line = static_cast<uint32_t>(d.source->line);
            item.hasColumn = true;
            item.column = static_cast<uint32_t>(d.source->column);
        }
        if (d.entity) item.entity = *d.entity;
        out.push_back(std::move(item));
    }
}

std::string buildErrorJson(const std::string& op,
                           const std::string& status,
                           const std::string& stage,
                           const std::string& errorCode,
                           const std::string& message,
                           const Provenance& prov,
                           const std::vector<DiagnosticItem>& diags = {},
                           const std::vector<std::string>& warnings = {}) {
    JsonWriter oss;
    oss << "{"
        << "\"ok\":false,"
        << "\"status\":" << jsonString(status) << ","
        << "\"op\":" << jsonString(op) << ","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"buffers\":[],"
        << "\"warnings\":[";
    for (std::size_t i = 0; i < warnings.size(); ++i) {
        if (i > 0) oss << ",";
        oss << jsonString(warnings[i]);
    }
    oss << "],\"diagnostics\":";
    if (!diags.empty()) {
        appendDiagnosticsJson(oss, diags);
    } else {
        DiagnosticItem item;
        item.severity = "error";
        item.code = errorCode;
        item.stage = stage;
        item.message = message;
        appendDiagnosticsJson(oss, {item});
    }
    oss << ",\"error\":{"
        << "\"stage\":" << jsonString(stage) << ","
        << "\"code\":" << jsonString(errorCode) << ","
        << "\"message\":" << jsonString(message)
        << "},"
        << "\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";
    return oss.takeString();
}

void appendStringArrayJson(JsonWriter& oss, const std::vector<std::string>& items) {
    oss << "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) oss << ",";
        oss << jsonString(items[i]);
    }
    oss << "]";
}

void appendNumberMapJson(JsonWriter& oss, const std::map<std::string, double>& m) {
    oss << "{";
    bool first = true;
    for (const auto& [k, v] : m) {
        if (!first) oss << ",";
        first = false;
        oss << jsonString(k) << ":" << jsonDouble(v);
    }
    oss << "}";
}

void appendParametersJson(JsonWriter& oss, const bng::ast::Model& model) {
    oss << "[";
    const auto& params = model.getParameters().all();
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"name\":" << jsonString(params[i].getName())
            << ",\"value\":" << jsonDouble(params[i].getValue())
            << ",\"expression\":";
        const auto& expr = params[i].getExpression();
        if (expr.kind() == bng::ast::ExpressionKind::Number) {
            char buf[64];
            const int n = std::snprintf(buf, sizeof(buf), "%.17g", expr.numberValue());
            if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                oss << "\"" << std::string_view(buf, static_cast<std::size_t>(n)) << "\"";
            } else {
                oss << jsonString(expr.toString());
            }
        } else if (expr.kind() == bng::ast::ExpressionKind::Identifier) {
            oss << jsonString(expr.name());
        } else {
            oss << jsonString(expr.toString());
        }
        oss << "}";
    }
    oss << "]";
}

void appendActionYieldJson(JsonWriter& oss,
                           const bng::actions::ActionYield& y,
                           uint32_t sessionHandle) {
    oss << "{";
    if (y.status == bng::actions::ActionYieldStatus::YieldNfPhase) {
        oss << "\"status\":\"YIELD_NF_PHASE\","
            << "\"yield_id\":" << jsonString(y.yieldId) << ","
            << "\"session_handle\":" << sessionHandle << ","
            << "\"phase_index\":" << y.phaseIndex << ","
            << "\"action_index\":" << y.actionIndex << ","
            << "\"action_name\":" << jsonString(y.actionName) << ","
            << "\"target_module\":" << jsonString(y.targetModule) << ","
            << "\"bngl_source\":" << jsonString(y.bnglSource) << ","
            << "\"parameter_overrides\":";
        appendNumberMapJson(oss, y.parameterOverrides);
        oss << ",\"species_overrides\":";
        appendNumberMapJson(oss, y.speciesOverrides);
        oss << ",\"compartment_overrides\":";
        appendNumberMapJson(oss, y.compartmentOverrides);
        oss << ",\"phase_options\":{"
            << "\"method\":" << jsonString(y.phaseOptions.method);
        if (!y.phaseOptions.engine.empty()) {
            oss << ",\"engine\":" << jsonString(y.phaseOptions.engine);
        }
        oss << ",\"t_start\":" << jsonDouble(y.phaseOptions.tStart)
            << ",\"t_end\":" << jsonDouble(y.phaseOptions.tEnd)
            << ",\"n_steps\":" << y.phaseOptions.nSteps;
        if (y.phaseOptions.seed) oss << ",\"seed\":" << *y.phaseOptions.seed;
        if (y.phaseOptions.maxEvents) oss << ",\"max_events\":" << *y.phaseOptions.maxEvents;
        if (y.phaseOptions.maxSimSteps) oss << ",\"max_sim_steps\":" << *y.phaseOptions.maxSimSteps;
        if (y.phaseOptions.utl) oss << ",\"utl\":" << *y.phaseOptions.utl;
        if (y.phaseOptions.gml) oss << ",\"gml\":" << *y.phaseOptions.gml;
        if (y.phaseOptions.cb) oss << ",\"cb\":" << (*y.phaseOptions.cb ? "true" : "false");
        if (y.phaseOptions.equil) oss << ",\"equil\":" << jsonDouble(*y.phaseOptions.equil);
        oss << ",\"continue\":" << (y.phaseOptions.continueSimulation ? "true" : "false");
        if (!y.phaseOptions.suffix.empty()) {
            oss << ",\"suffix\":" << jsonString(y.phaseOptions.suffix);
        }
        oss << "}";
    } else if (y.status == bng::actions::ActionYieldStatus::YieldInterchangeOp) {
        oss << "\"status\":\"YIELD_INTERCHANGE_OP\","
            << "\"yield_id\":" << jsonString(y.yieldId) << ","
            << "\"session_handle\":" << sessionHandle << ","
            << "\"phase_index\":" << y.phaseIndex << ","
            << "\"action_index\":" << y.actionIndex << ","
            << "\"action_name\":" << jsonString(y.actionName) << ","
            << "\"target_module\":" << jsonString(y.targetModule) << ","
            << "\"bngl_source\":" << jsonString(y.bnglSource) << ","
            << "\"parameter_overrides\":";
        appendNumberMapJson(oss, y.parameterOverrides);
        oss << ",\"species_overrides\":";
        appendNumberMapJson(oss, y.speciesOverrides);
        oss << ",\"format\":" << jsonString(y.format);
    } else {
        oss << "\"status\":\"COMPLETED\"";
    }
    oss << "}";
}

// ---------------------------------------------------------------------------
// Operation Handlers
// ---------------------------------------------------------------------------

BNG_HOST_NOINLINE HostResponse handleHello() {
    static const std::string cachedHello = []() {
        Provenance prov;
        prov.networkFree = false;
        prov.engineCore = "none";
        prov.xmlBypassed = true;
        prov.fallbackUsed = false;
        prov.solver = "none";

        JsonWriter oss(512);
        oss << "{"
            << "\"ok\":true,"
            << "\"status\":\"complete\","
            << "\"op\":\"hello\","
            << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
            << "\"module_kind\":" << jsonString(kModuleName) << ","
            << "\"bng3_version\":" << jsonString(BNG3_VERSION_STRING) << ","
            << "\"bng3_commit\":" << jsonString(BNG3_GIT_COMMIT) << ","
#ifdef __EMSCRIPTEN__
            << "\"target\":\"wasm32-emscripten\","
#else
            << "\"target\":\"native\","
#endif
            << "\"capabilities\":["
            << "\"hello\",\"session_open\",\"session_validate\",\"session_update\","
            << "\"session_generate_network\",\"session_run_actions\",\"session_resume\","
            << "\"session_eval_observable\",\"session_parameter_scan\",\"session_export_text\""
            << "],"
            << "\"limits\":{"
            << "\"max_species\":" << BNG_HOST_DEFAULT_MAX_SPECIES << ","
            << "\"max_reactions\":" << BNG_HOST_DEFAULT_MAX_REACTIONS << ","
            << "\"max_iterations\":" << BNG_HOST_DEFAULT_MAX_ITERATIONS << ","
            << "\"max_sim_steps\":" << BNG_HOST_DEFAULT_MAX_SIM_STEPS << ","
            << "\"max_events\":" << BNG_HOST_DEFAULT_MAX_EVENTS << ","
            << "\"max_firing_events\":" << BNG_HOST_DEFAULT_MAX_FIRING_EVENTS << ","
            << "\"max_scan_pts\":" << BNG_HOST_DEFAULT_MAX_SCAN_PTS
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

BNG_HOST_NOINLINE HostResponse handleSessionOpen(HostContext& ctx, JsonValue& req) {
    Provenance prov;

    std::string* bnglSourcePtr = getMutableStringPtr(req, "bngl_source");
    if (!bnglSourcePtr || bnglSourcePtr->empty()) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "transport", "MISSING_SOURCE",
            "Request field 'bngl_source' must be a non-empty BNGL string", prov));
    }
    std::string& bnglSource = *bnglSourcePtr;

    std::string sourceName = "inline.bngl";
    if (std::string* sourceNamePtr = getMutableStringPtr(req, "source_name")) {
        sourceName = std::move(*sourceNamePtr);
    }

    std::map<std::string, double> paramOverrides;
    std::map<std::string, double> speciesOverrides;
    std::map<std::string, double> compOverrides;
    std::string mapErr;
    if (!parseNumberMap(getField(req, "parameter_overrides"), paramOverrides, "parameter_overrides", mapErr) ||
        !parseNumberMap(getField(req, "species_overrides"), speciesOverrides, "species_overrides", mapErr) ||
        !parseNumberMap(getField(req, "compartment_overrides"), compOverrides, "compartment_overrides", mapErr)) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "transport", "INVALID_ARG", mapErr, prov));
    }

    std::unique_ptr<bng::ast::Model> model;
    try {
        model = bng::parser::parseModelSource(bnglSource, sourceName);
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "parse", "PARSE_ERROR", ex.what(), prov));
    }
    if (!model) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "parse", "PARSE_ERROR",
            "parseModelSource returned null model", prov));
    }

    if (model->getEventFormatVersion().has_value()) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "unsupported", "capability", "UNSUPPORTED_FEATURE",
            bng::ast::kUnsupportedEventExecutionMessage, prov));
    }

    if (bng::actions::InMemoryActionExecutor::hasFileBackedTfun(*model)) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "unsupported", "capability", "HOST_FS_UNSUPPORTED",
            "File-backed tfun() is unsupported in hosted zero-FS WASM mode", prov));
    }

    std::unique_ptr<bng::actions::InMemoryActionExecutor> executor;
    try {
        executor = std::make_unique<bng::actions::InMemoryActionExecutor>(*model);
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "compile", "COMPILE_ERROR", ex.what(), prov));
    }
    try {
        if (!paramOverrides.empty()) executor->applyParameterOverrides(paramOverrides);
        if (!compOverrides.empty()) executor->applyCompartmentOverrides(compOverrides);
        if (!speciesOverrides.empty()) executor->applySpeciesOverrides(speciesOverrides);
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "compile", "OVERRIDE_ERROR", ex.what(), prov));
    }

    const bng::compile::Document* doc = nullptr;
    try {
        doc = &executor->document();
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "compile", "COMPILE_ERROR", ex.what(), prov));
    }

    const auto netCap = bng::compile::capabilitiesFor(
        *model, bng::compile::BackendKind::Network, &doc->model());
    std::vector<DiagnosticItem> diags;
    collectCompileDiagnostics(*doc, netCap, diags);

    if (!doc->valid()) {
        return makeJsonResponse(buildErrorJson(
            "session_open", "failed", "compile", "COMPILE_INVALID",
            "Compiled document has errors", prov, diags));
    }

    auto sess = std::make_unique<HostedSession>();
    sess->sourceName = std::move(sourceName);
    sess->bnglSource = std::move(bnglSource);
    sess->model = std::move(model);
    sess->executor = std::move(executor);
    const bng::ast::Model& m = *sess->model;

    const uint32_t sessionHandle = storeSession(ctx, std::move(sess));

    JsonWriter oss(512 + m.getParameters().all().size() * 64 + m.getObservables().size() * 48);
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":\"complete\","
        << "\"op\":\"session_open\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"session_handle\":" << sessionHandle << ","
        << "\"valid\":true,"
        << "\"parameters\":";
    appendParametersJson(oss, m);
    oss << ",\"molecule_types\":[";
    const auto& mtypes = m.getMoleculeTypes();
    for (std::size_t i = 0; i < mtypes.size(); ++i) {
        if (i > 0) oss << ",";
        oss << jsonString(mtypes[i].getName());
    }
    oss << "],\"compartments\":[";
    const auto& comps = m.getCompartments();
    for (std::size_t i = 0; i < comps.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"name\":" << jsonString(comps[i].getName())
            << ",\"dimension\":" << comps[i].getDimension()
            << ",\"volume\":" << jsonDouble(comps[i].getVolume());
        if (!comps[i].getParent().empty()) {
            oss << ",\"parent\":" << jsonString(comps[i].getParent());
        }
        oss << "}";
    }
    oss << "],\"observables\":[";
    const auto& obsList = m.getObservables();
    for (std::size_t i = 0; i < obsList.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"name\":" << jsonString(obsList[i].getName())
            << ",\"type\":" << jsonString(obsList[i].getType())
            << ",\"patterns\":";
        appendStringArrayJson(oss, obsList[i].getPatterns());
        oss << "}";
    }
    oss << "],\"seed_species_count\":" << m.getSeedSpecies().size()
        << ",\"reaction_rule_count\":" << m.getReactionRules().size()
        << ",\"authored_actions\":[";
    std::size_t actionOutIdx = 0;
    for (std::size_t i = 0; i < m.getActions().size(); ++i) {
        if (actionOutIdx++ > 0) oss << ",";
        oss << "{\"action_index\":" << i
            << ",\"scope\":\"model\""
            << ",\"name\":" << jsonString(m.getActions()[i].name) << "}";
    }
    for (std::size_t i = 0; i < doc->protocol().actions.size(); ++i) {
        if (actionOutIdx++ > 0) oss << ",";
        oss << "{\"action_index\":" << i
            << ",\"scope\":\"simulation_protocol\""
            << ",\"name\":" << jsonString(doc->protocol().actions[i].name) << "}";
    }
    oss << "],\"buffers\":[],\"warnings\":[],\"diagnostics\":";
    appendDiagnosticsJson(oss, diags);
    oss << ",\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";
    return makeJsonResponse(oss.takeString());
}

BNG_HOST_NOINLINE HostResponse handleSessionValidate(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::unique_ptr<bng::ast::Model> ownedModel;
    bng::ast::Model* modelPtr = nullptr;

    HostedSession* sessPtr = nullptr;
    if (getField(req, "session_handle")) {
        std::string code, msg;
        HostedSession* sess = findSession(ctx, req, code, msg);
        if (!sess) {
            return makeJsonResponse(buildErrorJson(
                "session_validate", "failed", "transport", code, msg, prov));
        }
        sessPtr = sess;
        modelPtr = sess->model.get();
    } else {
        const std::string* bnglSourcePtr = getOptionalStringPtr(req, "bngl_source");
        if (!bnglSourcePtr || bnglSourcePtr->empty()) {
            return makeJsonResponse(buildErrorJson(
                "session_validate", "failed", "transport", "MISSING_SOURCE",
                "session_validate requires 'session_handle' or 'bngl_source'", prov));
        }
        std::string sourceName = "inline.bngl";
        getOptionalString(req, "source_name", sourceName);
        try {
            ownedModel = bng::parser::parseModelSource(*bnglSourcePtr, sourceName);
        } catch (const std::exception& ex) {
            return makeJsonResponse(buildErrorJson(
                "session_validate", "failed", "parse", "PARSE_ERROR", ex.what(), prov));
        }
        modelPtr = ownedModel.get();
    }

    if (!modelPtr) {
        return makeJsonResponse(buildErrorJson(
            "session_validate", "failed", "parse", "PARSE_ERROR", "Null model", prov));
    }

    std::unique_ptr<bng::compile::Document> ownedDoc;
    const bng::compile::Document* doc = nullptr;
    if (sessPtr && sessPtr->executor) {
        doc = &sessPtr->executor->document();
    } else {
        try {
            ownedDoc = std::make_unique<bng::compile::Document>(*modelPtr);
            doc = ownedDoc.get();
        } catch (const std::exception& ex) {
            return makeJsonResponse(buildErrorJson(
                "session_validate", "failed", "compile", "COMPILE_ERROR", ex.what(), prov));
        }
    }

    const auto netCap = bng::compile::capabilitiesFor(
        *modelPtr, bng::compile::BackendKind::Network, &doc->model());
    const auto nfCap = bng::compile::capabilitiesFor(
        *modelPtr, bng::compile::BackendKind::NFsim, &doc->model());
    std::vector<DiagnosticItem> diags;
    collectCompileDiagnostics(*doc, netCap, diags);

    const auto liveness = bng::compile::SymbolLiveness::analyze(*modelPtr);
    for (const auto& ld : liveness.diagnostics) {
        DiagnosticItem item;
        item.severity = ld.severity;
        item.code = ld.code;
        item.stage = "lint";
        item.message = ld.message;
        item.entity = ld.entity;
        diags.push_back(std::move(item));
    }

    const auto staticReport = bng::compile::StaticValidator::validate(*modelPtr, doc);
    for (const auto& sd : staticReport.diagnostics) {
        DiagnosticItem item;
        item.severity = sd.severity;
        item.code = sd.code;
        item.stage = sd.stage;
        item.message = sd.message;
        item.suggestion = sd.suggestion;
        item.hasLine = sd.hasLine;
        item.line = sd.line;
        item.hasColumn = sd.hasColumn;
        item.column = sd.column;
        item.entity = sd.entity;
        diags.push_back(std::move(item));
    }

    const bool valid = doc->valid() && !staticReport.hasErrors();
    JsonWriter oss;
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":\"complete\","
        << "\"op\":\"session_validate\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"valid\":" << (valid ? "true" : "false") << ","
        << "\"network_backend_supported\":" << ((valid && netCap.isSupported()) ? "true" : "false") << ","
        << "\"nf_backend_supported\":" << ((valid && nfCap.isSupported()) ? "true" : "false") << ","
        << "\"buffers\":[],"
        << "\"warnings\":[],"
        << "\"diagnostics\":";
    appendDiagnosticsJson(oss, diags);
    oss << ",\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";
    return makeJsonResponse(oss.takeString());
}

BNG_HOST_NOINLINE HostResponse handleSessionUpdate(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_update", "failed", "transport", code, msg, prov));
    }

    std::map<std::string, double> paramOverrides;
    std::map<std::string, double> speciesOverrides;
    std::map<std::string, double> compOverrides;
    std::string mapErr;
    if (!parseNumberMap(getField(req, "parameter_overrides"), paramOverrides, "parameter_overrides", mapErr) ||
        !parseNumberMap(getField(req, "species_overrides"), speciesOverrides, "species_overrides", mapErr) ||
        !parseNumberMap(getField(req, "compartment_overrides"), compOverrides, "compartment_overrides", mapErr)) {
        return makeJsonResponse(buildErrorJson(
            "session_update", "failed", "transport", "INVALID_ARG", mapErr, prov));
    }

    bng::actions::InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = true;

    try {
        if (const JsonValue* actionsVal = getField(req, "actions");
            actionsVal && !actionsVal->isNull()) {
            if (!actionsVal->isArray()) {
                return makeJsonResponse(buildErrorJson(
                    "session_update", "failed", "transport", "INVALID_ARG",
                    "actions must be a JSON array", prov));
            }
            for (const auto& item : actionsVal->asArray()) {
                if (!item.isObject()) {
                    return makeJsonResponse(buildErrorJson(
                        "session_update", "failed", "transport", "INVALID_ARG",
                        "Each action in actions must be a JSON object", prov));
                }
                std::string aop;
                if (!getOptionalString(item, "op", aop)) {
                    return makeJsonResponse(buildErrorJson(
                        "session_update", "failed", "transport", "INVALID_ARG",
                        "Action entry missing string 'op'", prov));
                }
                std::string name, label, valStr;
                getOptionalString(item, "name", name);
                getOptionalString(item, "label", label);
                double valNum = 0.0;
                const bool hasValNum = getOptionalNumber(item, "value", valNum);
                getOptionalString(item, "value", valStr);
                if (hasValNum) {
                    if (!std::isfinite(valNum)) {
                        return makeJsonResponse(buildErrorJson(
                            "session_update", "failed", "capability", "INVALID_NUMERIC_OPTION",
                            "Action numeric value must be finite", prov));
                    }
                    valStr = bng::actions::InMemoryActionExecutor::formatScalar(valNum);
                }

                if (aop == "setParameter") {
                    sess->executor->setParameter(name, valStr, std::nullopt, true, execOpts);
                } else if (aop == "saveParameters") {
                    sess->executor->saveParameters(label.empty() ? "default" : label);
                } else if (aop == "resetParameters") {
                    sess->executor->resetParameters(label.empty() ? "default" : label, true, execOpts);
                } else if (aop == "setConcentration") {
                    sess->executor->setConcentration(
                        name, valStr, false, std::nullopt,
                        "setConcentration target species not found: ", execOpts);
                } else if (aop == "addConcentration") {
                    sess->executor->addConcentration(
                        name, valStr, false, std::nullopt,
                        "addConcentration target species not found: ", execOpts);
                } else if (aop == "saveConcentrations") {
                    sess->executor->saveConcentrations(label.empty() ? "default" : label, execOpts);
                } else if (aop == "resetConcentrations") {
                    sess->executor->resetConcentrations(label.empty() ? "default" : label, false, execOpts);
                } else if (aop == "setVolume") {
                    if (!hasValNum) {
                        valNum = bng::actions::InMemoryActionExecutor::parseScalarValue(
                            valStr, *sess->model);
                    }
                    sess->executor->setVolume(name, valNum, true, execOpts);
                } else if (aop == "setOption") {
                    sess->executor->setOption(name, valStr, /*failClosedOnHostFs=*/true);
                } else if (aop == "substanceUnits") {
                    sess->executor->setSubstanceUnits(valStr);
                } else {
                    return makeJsonResponse(buildErrorJson(
                        "session_update", "unsupported", "capability", "UNSUPPORTED_ACTION",
                        "Unsupported session_update action op: '" + aop + "'", prov));
                }
            }
        }

        // Apply explicit overrides AFTER baseline/reset actions so e.g.
        // resetParameters + resetConcentrations + parameter_overrides applies
        // the new parameter overrides on top of the reset baseline and
        // re-evaluates parameter-dependent seed species expressions.
        if (!paramOverrides.empty()) sess->executor->applyParameterOverrides(paramOverrides);
        if (!compOverrides.empty()) sess->executor->applyCompartmentOverrides(compOverrides);
        if (!speciesOverrides.empty()) sess->executor->applySpeciesOverrides(speciesOverrides);
    } catch (const std::exception& ex) {
        const std::string msgStr = ex.what();
        const bool fsErr = msgStr.find("HOST_FS_UNSUPPORTED") != std::string::npos ||
                           msgStr.find("filesystem") != std::string::npos ||
                           msgStr.find("readFile") != std::string::npos;
        return makeJsonResponse(buildErrorJson(
            "session_update",
            fsErr ? "unsupported" : "failed",
            fsErr ? "capability" : "compile",
            fsErr ? "HOST_FS_UNSUPPORTED" : "SESSION_UPDATE_ERROR",
            msgStr, prov));
    }

    const bool networkInvalidated = !sess->executor->state().network.has_value();
    JsonWriter oss(512 + sess->model->getParameters().all().size() * 64);
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":\"complete\","
        << "\"op\":\"session_update\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"parameters\":";
    appendParametersJson(oss, *sess->model);
    oss << ",\"seed_species_count\":" << sess->model->getSeedSpecies().size()
        << ",\"network_invalidated\":" << (networkInvalidated ? "true" : "false") << ","
        << "\"buffers\":[],"
        << "\"warnings\":[],"
        << "\"diagnostics\":[],"
        << "\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";
    return makeJsonResponse(oss.takeString());
}

BNG_HOST_NOINLINE HostResponse handleSessionGenerateNetwork(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_generate_network", "failed", "transport", code, msg, prov));
    }

    bng::actions::InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = true;
    execOpts.maxSpeciesBudget = BNG_HOST_DEFAULT_MAX_SPECIES;
    execOpts.maxReactionsBudget = BNG_HOST_DEFAULT_MAX_REACTIONS;
    execOpts.maxIterationsBudget = BNG_HOST_DEFAULT_MAX_ITERATIONS;
    execOpts.sourceName = sess->sourceName;

    bng::ast::Action genAction;
    genAction.name = "generate_network";
    genAction.arguments["overwrite"] = "1";

    double num = 0.0;
    if (getOptionalNumber(req, "max_species", num) && std::isfinite(num) && num >= 1.0) {
        execOpts.maxSpeciesBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_reactions", num) && std::isfinite(num) && num >= 1.0) {
        execOpts.maxReactionsBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_iterations", num) && std::isfinite(num) && num >= 1.0) {
        const auto iters = static_cast<std::size_t>(num);
        execOpts.maxIterationsBudget = iters;
        genAction.arguments["max_iter"] = std::to_string(iters);
    }
    if (getOptionalNumber(req, "max_agg", num) && std::isfinite(num) && num >= 0.0) {
        genAction.arguments["max_agg"] = std::to_string(static_cast<std::size_t>(num));
    }
    if (const JsonValue* maxStoichVal = getField(req, "max_stoich");
        maxStoichVal && !maxStoichVal->isNull()) {
        if (maxStoichVal->isNumber() && std::isfinite(maxStoichVal->asNumber()) &&
            maxStoichVal->asNumber() >= 1.0) {
            genAction.arguments["max_stoich"] =
                std::to_string(static_cast<std::size_t>(maxStoichVal->asNumber()));
        } else if (maxStoichVal->isObject()) {
            JsonWriter ms;
            ms << "{";
            bool first = true;
            for (const auto& [k, v] : maxStoichVal->asObject()) {
                if (!v.isNumber() || !std::isfinite(v.asNumber())) continue;
                if (!first) ms << ",";
                first = false;
                ms << k << "=>" << static_cast<std::size_t>(v.asNumber());
            }
            ms << "}";
            genAction.arguments["max_stoich"] = ms.takeString();
        }
    }

    try {
        sess->executor->generateNetwork(genAction, execOpts);
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_generate_network", "failed", "expansion",
            "EXPANSION_ERROR", ex.what(), prov));
    }

    const auto& netOpt = sess->executor->state().network;
    if (!netOpt) {
        return makeJsonResponse(buildErrorJson(
            "session_generate_network", "failed", "expansion",
            "EXPANSION_ERROR", "generateNetwork produced no network", prov));
    }
    const auto& net = *netOpt;
    const std::size_t speciesCount = net.species.size();
    const std::size_t reactionCount = net.reactions.size();
    const std::size_t observableCount = sess->model->getObservables().size();

    if (speciesCount > *execOpts.maxSpeciesBudget) {
        prov.truncated = true;
        prov.truncationReason = "maxSpecies";
    } else if (reactionCount > *execOpts.maxReactionsBudget) {
        prov.truncated = true;
        prov.truncationReason = "maxReactions";
    } else if (!net.generationConverged) {
        prov.truncated = true;
        prov.truncationReason = "maxIterations";
    }

    JsonWriter oss(512 + speciesCount * 32 + observableCount * 24);
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":" << jsonString(prov.truncated ? "limit" : "complete") << ","
        << "\"op\":\"session_generate_network\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"generation_converged\":" << (net.generationConverged ? "true" : "false") << ","
        << "\"generation_pruned_species\":" << (net.generationPrunedSpecies ? "true" : "false") << ","
        << "\"species_count\":" << speciesCount << ","
        << "\"reaction_count\":" << reactionCount << ","
        << "\"observable_count\":" << observableCount << ","
        << "\"species_names\":[";
    for (std::size_t s = 0; s < speciesCount; ++s) {
        if (s > 0) oss << ",";
        oss << jsonString(net.species.get(s).getSpeciesGraph().toString());
    }
    oss << "],\"observable_names\":[";
    const auto& obsDefs = sess->model->getObservables();
    for (std::size_t i = 0; i < obsDefs.size(); ++i) {
        if (i > 0) oss << ",";
        oss << jsonString(obsDefs[i].getName());
    }
    oss << "],\"buffers\":[],\"warnings\":[],\"diagnostics\":[],"
        << "\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";
    return makeJsonResponse(oss.takeString());
}

std::vector<uint8_t> packFiringLogBinary(
    const HostedSession& sess,
    const std::vector<bng::engine::OdeResult::FiringLogEntry>& firingLog) {
    // Precompute reaction index -> 0-based model rule index once in O(R) so
    // packing O(E) firing events avoids per-event hash lookups.
    std::vector<uint32_t> rxnToRuleIdx;
    const auto& netOpt = sess.executor->state().network;
    if (netOpt.has_value() && !firingLog.empty()) {
        const auto& rules = sess.model->getReactionRules();
        std::unordered_map<std::string_view, uint32_t> ruleIndexByName;
        ruleIndexByName.reserve(rules.size() * 2);
        for (std::size_t i = 0; i < rules.size(); ++i) {
            const uint32_t idx = static_cast<uint32_t>(i);
            if (!rules[i].getRuleName().empty()) {
                ruleIndexByName.emplace(rules[i].getRuleName(), idx);
            }
            if (!rules[i].getLabel().empty()) {
                ruleIndexByName.emplace(rules[i].getLabel(), idx);
            }
        }
        const auto& rxns = netOpt->reactions.all();
        rxnToRuleIdx.assign(rxns.size(), 0xFFFFFFFFu);
        for (std::size_t r = 0; r < rxns.size(); ++r) {
            const auto& origin = rxns[r].getOriginRuleName();
            if (!origin.empty()) {
                auto it = ruleIndexByName.find(origin);
                if (it != ruleIndexByName.end()) {
                    rxnToRuleIdx[r] = it->second;
                }
            }
        }
    }

    std::vector<uint8_t> bytes(firingLog.size() * BNG_HOST_FIRING_LOG_RECORD_BYTES, 0);
    for (std::size_t i = 0; i < firingLog.size(); ++i) {
        const auto& entry = firingLog[i];
        uint8_t* dst = bytes.data() + i * BNG_HOST_FIRING_LOG_RECORD_BYTES;
        const double t = entry.time;
        const uint32_t rxnIdx = static_cast<uint32_t>(entry.reactionIndex);
        const uint32_t ruleIdx =
            entry.reactionIndex < rxnToRuleIdx.size() ? rxnToRuleIdx[entry.reactionIndex] : 0xFFFFFFFFu;
        std::memcpy(dst + 0, &t, sizeof(double));
        std::memcpy(dst + 8, &rxnIdx, sizeof(uint32_t));
        std::memcpy(dst + 12, &ruleIdx, sizeof(uint32_t));
    }
    return bytes;
}

HostResponse packExecutionResult(
    const std::string& opName,
    uint32_t sessionHandle,
    const HostedSession& sess,
    const bng::actions::InMemoryExecutionResult& res,
    bool includeSpeciesData) {
    Provenance prov;
    prov.networkFree = false;
    prov.xmlBypassed = true;
    prov.fallbackUsed = false;
    prov.truncated = res.truncated;
    prov.truncationReason = res.truncationReason;
    if (res.lastValidTime.has_value()) {
        prov.hasLastValidTime = true;
        prov.lastValidTime = *res.lastValidTime;
    }
    prov.phasesExecuted = static_cast<uint32_t>(res.phasesExecuted);
    prov.phasesRequested = static_cast<uint32_t>(res.phasesRequested);

    if (!res.phases.empty()) {
        const auto& lastPhase = res.phases.back();
        prov.engineCore = lastPhase.engineCore.empty() ? lastPhase.method : lastPhase.engineCore;
        prov.solver = lastPhase.solver.empty() ? prov.engineCore : lastPhase.solver;
        if (lastPhase.seed.has_value()) {
            prov.hasSeed = true;
            prov.seed = *lastPhase.seed;
        }
    }

    if (!res.ok) {
        const std::string stage = res.errorStage.empty() ? "simulation" : res.errorStage;
        const std::string code = res.errorCode.empty() ? "SIMULATION_ERROR" : res.errorCode;
        const std::string msg = res.errorMessage.empty() ? "Action execution failed" : res.errorMessage;
        const std::string status = (code == "HOST_FS_UNSUPPORTED" || code == "UNSUPPORTED_FEATURE")
            ? "unsupported"
            : "failed";
        return makeJsonResponse(buildErrorJson(
            opName, status, stage, code, msg, prov, {}, res.warnings));
    }

    // Aggregate time points, species concentrations, observables, and functions across phases,
    // deduplicating the initial overlapping t == t_start row on continue=>1 phases (matching OdeIntegrator::writeOutputFiles).
    std::size_t estimatedRows = 0;
    for (const auto& phase : res.phases) {
        estimatedRows += phase.odeResult.timePoints.size();
    }
    std::vector<double> allTimePoints;
    allTimePoints.reserve(estimatedRows);
    std::size_t maxSpeciesCols = 0;
    std::size_t maxObsCols = 0;
    std::size_t maxFuncCols = 0;
    std::vector<std::string> speciesNames;
    std::vector<std::string> obsNames;
    std::vector<std::string> funcNames;

    struct PhaseRowRange {
        std::size_t startRow = 0;
        std::size_t rowStart = 0;
        std::size_t rowCount = 0;
    };
    std::vector<PhaseRowRange> phaseRanges;
    phaseRanges.reserve(res.phases.size());

    bool hasActiveStream = false;
    std::string activeSuffix;
    double prevLastTime = 0.0;

    for (const auto& phase : res.phases) {
        const auto& tp = phase.odeResult.timePoints;
        std::size_t startRow = 0;
        const double timeTol = 1e-12 * std::max(1.0, std::abs(prevLastTime));
        if (hasActiveStream && phase.continueSimulation &&
            phase.suffix == activeSuffix &&
            !tp.empty() &&
            std::abs(tp.front() - prevLastTime) <= timeTol) {
            startRow = 1;
        }
        const std::size_t rowStart = allTimePoints.size();
        const std::size_t rowCount = tp.size() > startRow ? (tp.size() - startRow) : 0;
        phaseRanges.push_back({startRow, rowStart, rowCount});
        if (rowCount > 0) {
            allTimePoints.insert(allTimePoints.end(),
                                 tp.begin() + static_cast<std::ptrdiff_t>(startRow),
                                 tp.end());
        }
        if (!tp.empty()) {
            hasActiveStream = true;
            activeSuffix = phase.suffix;
            prevLastTime = tp.back();
        }
        if (phase.speciesNames.size() >= maxSpeciesCols) {
            maxSpeciesCols = phase.speciesNames.size();
            speciesNames = phase.speciesNames;
        }
        if (phase.observableNames.size() >= maxObsCols) {
            maxObsCols = phase.observableNames.size();
            obsNames = phase.observableNames;
        }
        if (phase.functionNames.size() >= maxFuncCols) {
            maxFuncCols = phase.functionNames.size();
            funcNames = phase.functionNames;
        }
    }

    const std::size_t totalRows = allTimePoints.size();
    std::vector<double> speciesCols;
    if (includeSpeciesData && maxSpeciesCols > 0 && totalRows > 0) {
        speciesCols.assign(maxSpeciesCols * totalRows, 0.0);
    }
    std::vector<double> obsCols;
    if (maxObsCols > 0 && totalRows > 0) {
        obsCols.assign(maxObsCols * totalRows, 0.0);
    }
    std::vector<double> funcCols;
    if (maxFuncCols > 0 && totalRows > 0) {
        funcCols.assign(maxFuncCols * totalRows, 0.0);
    }

    for (std::size_t p = 0; p < res.phases.size(); ++p) {
        const auto& phase = res.phases[p];
        const std::size_t sRow = phaseRanges[p].startRow;
        const std::size_t r0 = phaseRanges[p].rowStart;
        const std::size_t nEmit = phaseRanges[p].rowCount;
        for (std::size_t i = 0; i < nEmit; ++i) {
            const std::size_t srcRow = sRow + i;
            const std::size_t dstRow = r0 + i;
            if (includeSpeciesData && maxSpeciesCols > 0 &&
                srcRow < phase.odeResult.concentrations.size()) {
                const auto& row = phase.odeResult.concentrations[srcRow];
                const std::size_t cols = std::min(maxSpeciesCols, row.size());
                for (std::size_t c = 0; c < cols; ++c) {
                    speciesCols[c * totalRows + dstRow] = row[c];
                }
            }
            if (maxObsCols > 0 && srcRow < phase.odeResult.observables.size()) {
                const auto& row = phase.odeResult.observables[srcRow];
                const std::size_t cols = std::min(maxObsCols, row.size());
                for (std::size_t c = 0; c < cols; ++c) {
                    obsCols[c * totalRows + dstRow] = row[c];
                }
            }
            if (maxFuncCols > 0 && srcRow < phase.odeResult.functions.size()) {
                const auto& row = phase.odeResult.functions[srcRow];
                const std::size_t cols = std::min(maxFuncCols, row.size());
                for (std::size_t c = 0; c < cols; ++c) {
                    funcCols[c * totalRows + dstRow] = row[c];
                }
            }
        }
    }

    std::string status = "complete";
    if (res.yieldStatus != bng::actions::ActionYieldStatus::Completed) {
        status = "yield";
    } else if (res.truncated) {
        status = "limit";
    } else if (res.stoppedByCondition) {
        status = "stopped";
    }

    const double finalTime = !allTimePoints.empty()
        ? allTimePoints.back()
        : (res.lastValidTime.value_or(0.0));
    bool reachedRequestedEnd = !res.truncated && !res.stoppedByCondition &&
                               res.yieldStatus == bng::actions::ActionYieldStatus::Completed;
    if (reachedRequestedEnd && !res.phases.empty()) {
        const double reqEnd = res.phases.back().tEnd;
        reachedRequestedEnd = std::abs(finalTime - reqEnd) <=
            1e-9 * std::max(1.0, std::abs(reqEnd));
    }

    HostResponse resp;
    resp.setBuffer0(HostBuffer{});  // placeholder for Buffer 0
    resp.reserveTotal(5);

    struct BufMeta {
        uint32_t index;
        std::string name;
        std::string dtype;
        std::string layout;
        std::size_t rows;
        std::size_t cols;
        std::vector<std::string> headers;
    };
    std::vector<BufMeta> bufMetas;
    bufMetas.reserve(5);

    {
        const uint32_t idx = resp.pushBuffer(HostBuffer::fromDoublesLE(std::move(allTimePoints)));
        bufMetas.push_back({idx, "time", "f64_le", "contiguous", totalRows, 1, {"time"}});
    }
    if (includeSpeciesData) {
        const uint32_t idx = resp.pushBuffer(HostBuffer::fromDoublesLE(std::move(speciesCols)));
        bufMetas.push_back({idx, "species", "f64_le", "column_major",
                            totalRows, maxSpeciesCols, speciesNames});
    }
    {
        const uint32_t idx = resp.pushBuffer(HostBuffer::fromDoublesLE(std::move(obsCols)));
        bufMetas.push_back({idx, "observables", "f64_le", "column_major",
                            totalRows, maxObsCols, obsNames});
    }
    if (maxFuncCols > 0) {
        const uint32_t idx = resp.pushBuffer(HostBuffer::fromDoublesLE(std::move(funcCols)));
        bufMetas.push_back({idx, "functions", "f64_le", "column_major",
                            totalRows, maxFuncCols, funcNames});
    }
    if (!res.firingLog.empty()) {
        const uint32_t idx = resp.pushBuffer(HostBuffer::fromBytes(packFiringLogBinary(sess, res.firingLog)));
        bufMetas.push_back({idx, "firing_log", "f64_u32_pairs", "contiguous",
                            res.firingLog.size(), 2, {"time", "reaction_index"}});
    }

    const auto& netOpt = sess.executor->state().network;
    const std::size_t reactionCount = netOpt.has_value() ? netOpt->reactions.size() : 0;

    JsonWriter oss(1024);
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":" << jsonString(status) << ","
        << "\"op\":" << jsonString(opName) << ","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"session_handle\":" << sessionHandle << ",";
    if (res.yield.has_value() &&
        res.yieldStatus != bng::actions::ActionYieldStatus::Completed) {
        oss << "\"yield\":";
        appendActionYieldJson(oss, *res.yield, sessionHandle);
        oss << ",";
    }
    oss << "\"sample_count\":" << totalRows << ","
        << "\"species_count\":" << maxSpeciesCols << ","
        << "\"reaction_count\":" << reactionCount << ","
        << "\"observable_count\":" << maxObsCols << ","
        << "\"final_time\":" << jsonDouble(finalTime) << ","
        << "\"reached_requested_end\":" << (reachedRequestedEnd ? "true" : "false") << ","
        << "\"species_names\":";
    appendStringArrayJson(oss, speciesNames);
    oss << ",\"observable_names\":";
    appendStringArrayJson(oss, obsNames);
    if (!res.firingLog.empty() && netOpt.has_value()) {
        std::vector<std::string> reactionLabels;
        reactionLabels.reserve(netOpt->reactions.size());
        for (const auto& rxn : netOpt->reactions.all()) {
            reactionLabels.push_back(rxn.getLabel());
        }
        oss << ",\"reaction_labels\":";
        appendStringArrayJson(oss, reactionLabels);
    }
    oss << ",\"terminal_state\":{";
    if (!res.phases.empty() && !res.phases.back().odeResult.timePoints.empty()) {
        const auto& lp = res.phases.back();
        const double tTerm = lp.odeResult.lastValidTime != 0.0 || lp.odeResult.truncated
            ? lp.odeResult.lastValidTime
            : lp.odeResult.timePoints.back();
        const std::vector<double> emptyRow;
        const auto& spTerm = !lp.odeResult.concentrations.empty()
            ? lp.odeResult.concentrations.back()
            : emptyRow;
        const auto& obsTerm = !lp.odeResult.observables.empty()
            ? lp.odeResult.observables.back()
            : emptyRow;
        oss << "\"time\":" << jsonDouble(tTerm) << ","
            << "\"species_names\":";
        appendStringArrayJson(oss, lp.speciesNames);
        oss << ",\"species_concentrations\":[";
        for (std::size_t i = 0; i < spTerm.size(); ++i) {
            if (i > 0) oss << ",";
            oss << jsonDouble(spTerm[i]);
        }
        oss << "],\"observable_names\":";
        appendStringArrayJson(oss, lp.observableNames);
        oss << ",\"observable_values\":[";
        for (std::size_t i = 0; i < obsTerm.size(); ++i) {
            if (i > 0) oss << ",";
            oss << jsonDouble(obsTerm[i]);
        }
        oss << "]";
    } else {
        oss << "\"time\":" << jsonDouble(finalTime) << ","
            << "\"species_names\":[],\"species_concentrations\":[],"
            << "\"observable_names\":[],\"observable_values\":[]";
    }
    oss << "},\"phases\":[";
    for (std::size_t p = 0; p < res.phases.size(); ++p) {
        if (p > 0) oss << ",";
        const auto& ph = res.phases[p];
        const auto& pr = phaseRanges[p];
        const double phLastTime = ph.odeResult.timePoints.empty()
            ? ph.tStart
            : (ph.odeResult.truncated ? ph.odeResult.lastValidTime
                                      : ph.odeResult.timePoints.back());
        oss << "{"
            << "\"phase_index\":" << ph.phaseIndex << ","
            << "\"suffix\":" << jsonString(ph.suffix) << ","
            << "\"continue\":" << (ph.continueSimulation ? "true" : "false") << ","
            << "\"method\":" << jsonString(ph.method) << ","
            << "\"solver\":" << jsonString(ph.solver) << ","
            << "\"t_start\":" << jsonDouble(ph.tStart) << ","
            << "\"t_end\":" << jsonDouble(ph.tEnd) << ","
            << "\"sample_count\":" << pr.rowCount << ","
            << "\"row_start\":" << pr.rowStart << ","
            << "\"row_count\":" << pr.rowCount << ","
            << "\"truncated\":" << (ph.odeResult.truncated ? "true" : "false") << ","
            << "\"truncation_reason\":"
            << jsonNullableString(ph.odeResult.truncationReason)
            << ",\"last_valid_time\":" << jsonDouble(phLastTime)
            << ",\"seed\":" << jsonNullableU32(ph.seed.has_value(), ph.seed.value_or(0))
            << "}";
    }
    oss << "],\"buffers\":[";
    for (std::size_t i = 0; i < bufMetas.size(); ++i) {
        if (i > 0) oss << ",";
        const auto& bm = bufMetas[i];
        oss << "{"
            << "\"index\":" << bm.index << ","
            << "\"name\":" << jsonString(bm.name) << ","
            << "\"role\":" << jsonString(bm.name) << ","
            << "\"dtype\":" << jsonString(bm.dtype) << ","
            << "\"layout\":" << jsonString(bm.layout) << ","
            << "\"rows\":" << bm.rows << ","
            << "\"cols\":" << bm.cols << ","
            << "\"headers\":";
        appendStringArrayJson(oss, bm.headers);
        oss << "}";
    }
    oss << "],\"warnings\":[";
    for (std::size_t i = 0; i < res.warnings.size(); ++i) {
        if (i > 0) oss << ",";
        oss << jsonString(res.warnings[i]);
    }
    oss << "],\"diagnostics\":[],\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";

    resp.setBuffer0(oss.takeHostBuffer());
    return resp;
}

bng::actions::InMemoryExecutionOptions parseExecutionOptions(const JsonValue& req,
                                                             const std::string& sourceName) {
    bng::actions::InMemoryExecutionOptions opts;
    opts.failClosedOnHostFs = true;
    opts.yieldOnNetworkFree = true;
    opts.yieldOnInterchange = true;
    opts.sourceName = sourceName;
    opts.maxSpeciesBudget = BNG_HOST_DEFAULT_MAX_SPECIES;
    opts.maxReactionsBudget = BNG_HOST_DEFAULT_MAX_REACTIONS;
    opts.maxIterationsBudget = BNG_HOST_DEFAULT_MAX_ITERATIONS;
    opts.maxSimStepsBudget = BNG_HOST_DEFAULT_MAX_SIM_STEPS;
    opts.maxEventsBudget = BNG_HOST_DEFAULT_MAX_EVENTS;
    opts.maxFiringEvents = BNG_HOST_DEFAULT_MAX_FIRING_EVENTS;

    getOptionalBool(req, "record_firings", opts.recordFirings);

    double num = 0.0;
    if (getOptionalNumber(req, "max_firing_events", num) && std::isfinite(num) && num >= 0.0) {
        opts.maxFiringEvents = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_events", num) && std::isfinite(num) && num >= 0.0) {
        opts.maxEventsBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_sim_steps", num) && std::isfinite(num) && num >= 1.0) {
        opts.maxSimStepsBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_species", num) && std::isfinite(num) && num >= 1.0) {
        opts.maxSpeciesBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_reactions", num) && std::isfinite(num) && num >= 1.0) {
        opts.maxReactionsBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_iterations", num) && std::isfinite(num) && num >= 1.0) {
        opts.maxIterationsBudget = static_cast<std::size_t>(num);
    }
    if (getOptionalNumber(req, "max_agg", num) && std::isfinite(num) && num >= 0.0) {
        opts.maxAggBudget = num;
    }
    return opts;
}

bng::ast::Action buildOnePhaseSimulateAction(const JsonValue& phaseOpts) {
    bng::ast::Action action;
    action.name = "simulate";
    std::string s;
    double d = 0.0;
    bool b = false;

    std::string method = "ode";
    getOptionalString(phaseOpts, "method", method);
    std::string solver;
    getOptionalString(phaseOpts, "solver", solver);
    if (!solver.empty() && solver != "auto") {
        if (solver == "cvode_sparse") {
            action.arguments["method"] = "ode";
            action.arguments["sparse"] = "1";
        } else if (solver == "cvode") {
            action.arguments["method"] = "ode";
        } else if (solver == "rk4" || solver == "euler") {
            action.arguments["method"] = solver;
        } else {
            action.arguments["method"] = solver;
        }
    } else {
        action.arguments["method"] = method;
    }

    if (getOptionalNumber(phaseOpts, "t_start", d)) {
        action.arguments["t_start"] = bng::actions::InMemoryActionExecutor::formatScalar(d);
    }
    if (getOptionalNumber(phaseOpts, "t_end", d)) {
        action.arguments["t_end"] = bng::actions::InMemoryActionExecutor::formatScalar(d);
    }
    if (getOptionalNumber(phaseOpts, "n_steps", d)) {
        action.arguments["n_steps"] = std::to_string(static_cast<std::size_t>(d));
    }
    if (getOptionalNumber(phaseOpts, "rtol", d)) {
        action.arguments["rtol"] = bng::actions::InMemoryActionExecutor::formatScalar(d);
    }
    if (getOptionalNumber(phaseOpts, "atol", d)) {
        action.arguments["atol"] = bng::actions::InMemoryActionExecutor::formatScalar(d);
    }
    if (getOptionalBool(phaseOpts, "sparse", b) && b) {
        action.arguments["sparse"] = "1";
    }
    if (getOptionalNumber(phaseOpts, "seed", d)) {
        action.arguments["seed"] = std::to_string(static_cast<uint32_t>(d));
    }
    if (getOptionalNumber(phaseOpts, "max_events", d)) {
        action.arguments["max_events"] = std::to_string(static_cast<std::size_t>(d));
    }
    if (getOptionalNumber(phaseOpts, "max_sim_steps", d)) {
        action.arguments["max_sim_steps"] = std::to_string(static_cast<std::size_t>(d));
    }
    if (getOptionalNumber(phaseOpts, "max_num_steps", d)) {
        action.arguments["max_num_steps"] = std::to_string(static_cast<std::size_t>(d));
    }
    if (getOptionalString(phaseOpts, "stop_if", s) && !s.empty()) {
        action.arguments["stop_if"] = s;
    }
    if (getOptionalBool(phaseOpts, "steady_state", b) && b) {
        action.arguments["steady_state"] = "1";
    }
    if (getOptionalNumber(phaseOpts, "steady_state_tol", d)) {
        action.arguments["steady_state_tol"] = bng::actions::InMemoryActionExecutor::formatScalar(d);
    }
    if (getOptionalNumber(phaseOpts, "poplevel", d)) {
        action.arguments["poplevel"] = bng::actions::InMemoryActionExecutor::formatScalar(d);
    }
    if (getOptionalBool(phaseOpts, "continue", b) && b) {
        action.arguments["continue"] = "1";
    }
    if (getOptionalBool(phaseOpts, "print_functions", b) && b) {
        action.arguments["print_functions"] = "1";
    }
    if (getOptionalString(phaseOpts, "suffix", s) && !s.empty()) {
        action.arguments["suffix"] = s;
    }
    if (const JsonValue* st = getField(phaseOpts, "sample_times");
        st && st->isArray() && !st->asArray().empty()) {
        const auto& stArr = st->asArray();
        JsonWriter arr;
        arr << "[";
        for (std::size_t i = 0; i < stArr.size(); ++i) {
            if (i > 0) arr << ",";
            if (stArr[i].isNumber()) {
                arr << bng::actions::InMemoryActionExecutor::formatScalar(stArr[i].asNumber());
            }
        }
        arr << "]";
        action.arguments["sample_times"] = arr.takeString();
    }
    return action;
}

BNG_HOST_NOINLINE HostResponse handleSessionRunActions(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_run_actions", "failed", "transport", code, msg, prov));
    }

    double handleNum = 0.0;
    getOptionalNumber(req, "session_handle", handleNum);
    const uint32_t sessionHandle = static_cast<uint32_t>(handleNum);

    std::string mode = "authored";
    getOptionalString(req, "mode", mode);

    bool includeSpeciesData = true;
    getOptionalBool(req, "include_species_data", includeSpeciesData);

    const auto execOpts = parseExecutionOptions(req, sess->sourceName);

    bng::actions::InMemoryExecutionResult res;
    try {
        if (mode == "authored") {
            res = sess->executor->executeActions(execOpts);
        } else if (mode == "one_phase") {
            const JsonValue* phaseOpts = getField(req, "phase_options");
            if (!phaseOpts || !phaseOpts->isObject()) {
                return makeJsonResponse(buildErrorJson(
                    "session_run_actions", "failed", "transport", "MISSING_PHASE_OPTIONS",
                    "mode='one_phase' requires object 'phase_options'", prov));
            }
            const auto simAction = buildOnePhaseSimulateAction(*phaseOpts);
            res = sess->executor->executeOnePhase(simAction, execOpts);
        } else {
            return makeJsonResponse(buildErrorJson(
                "session_run_actions", "failed", "capability", "INVALID_MODE",
                "Unknown mode '" + mode + "'; expected 'authored' or 'one_phase'", prov));
        }
    } catch (const std::exception& ex) {
        const std::string msgStr = ex.what();
        const bool fsErr = msgStr.find("HOST_FS_UNSUPPORTED") != std::string::npos;
        return makeJsonResponse(buildErrorJson(
            "session_run_actions",
            fsErr ? "unsupported" : "failed",
            fsErr ? "capability" : "simulation",
            fsErr ? "HOST_FS_UNSUPPORTED" : "SIMULATION_ERROR",
            msgStr, prov));
    }

    return packExecutionResult("session_run_actions", sessionHandle, *sess, res, includeSpeciesData);
}

BNG_HOST_NOINLINE HostResponse handleSessionResume(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_resume", "failed", "transport", code, msg, prov));
    }
    double handleNum = 0.0;
    getOptionalNumber(req, "session_handle", handleNum);
    const uint32_t sessionHandle = static_cast<uint32_t>(handleNum);

    bng::actions::YieldResumeInput resume;
    if (!getOptionalString(req, "yield_id", resume.yieldId) || resume.yieldId.empty()) {
        return makeJsonResponse(buildErrorJson(
            "session_resume", "failed", "transport", "MISSING_YIELD_ID",
            "session_resume requires string 'yield_id'", prov));
    }
    getOptionalBool(req, "ok", resume.ok);
    getOptionalBool(req, "completed", resume.completed);
    getOptionalBool(req, "truncated", resume.truncated);
    getOptionalString(req, "truncation_reason", resume.truncationReason);
    double lvt = 0.0;
    if (getOptionalNumber(req, "last_valid_time", lvt)) {
        resume.lastValidTime = lvt;
    }
    std::string mapErr;
    if (!parseNumberMap(getField(req, "final_species"), resume.finalSpecies, "final_species", mapErr) ||
        !parseNumberMap(getField(req, "final_observables"), resume.finalObservables, "final_observables", mapErr)) {
        return makeJsonResponse(buildErrorJson(
            "session_resume", "failed", "transport", "INVALID_ARG", mapErr, prov));
    }
    if (const JsonValue* errObj = getField(req, "error"); errObj && errObj->isObject()) {
        getOptionalString(*errObj, "message", resume.error);
    }

    const auto execOpts = parseExecutionOptions(req, sess->sourceName);
    try {
        const auto res = sess->executor->resumeAfterYield(resume, execOpts);
        return packExecutionResult("session_resume", sessionHandle, *sess, res, true);
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_resume", "failed", "simulation", "RESUME_ERROR", ex.what(), prov));
    }
}

BNG_HOST_NOINLINE HostResponse handleSessionEvalObservable(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_eval_observable", "failed", "transport", code, msg, prov));
    }

    std::string pattern;
    if (!getOptionalString(req, "pattern", pattern) || pattern.empty()) {
        return makeJsonResponse(buildErrorJson(
            "session_eval_observable", "failed", "transport", "MISSING_PATTERN",
            "session_eval_observable requires non-empty string 'pattern'", prov));
    }
    std::string obsType = "Molecules";
    getOptionalString(req, "observable_type", obsType);

    bng::actions::InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = true;
    execOpts.maxSpeciesBudget = BNG_HOST_DEFAULT_MAX_SPECIES;
    execOpts.maxReactionsBudget = BNG_HOST_DEFAULT_MAX_REACTIONS;
    execOpts.maxIterationsBudget = BNG_HOST_DEFAULT_MAX_ITERATIONS;

    try {
        sess->executor->ensureNetwork(execOpts);
        const auto& net = *sess->executor->state().network;

        bng::ast::Model tmpModel;
        for (const auto& c : sess->model->getCompartments()) {
            tmpModel.addCompartment(bng::ast::Compartment(
                c.getName(), c.getVolume(), c.getDimension(), c.getParent()));
        }
        for (const auto& mt : sess->model->getMoleculeTypes()) {
            tmpModel.addMoleculeType(mt);
        }
        tmpModel.addObservable(bng::ast::Observable("_eval", obsType, {pattern}));
        bng::compile::Document tmpDoc(tmpModel);
        if (!tmpDoc.valid()) {
            return makeJsonResponse(buildErrorJson(
                "session_eval_observable", "failed", "compile",
                "OBSERVABLE_INVALID", "Failed to compile observable pattern", prov));
        }
        bng::engine::ObservableProjection proj(tmpDoc.model());
        double total = 0.0;
        std::vector<std::size_t> matchingIndices;
        std::vector<int> matchingWeights;
        for (std::size_t s = 0; s < net.species.size(); ++s) {
            const auto& sp = net.species.get(s);
            const int w = proj.weight(0, sp.getSpeciesGraph().getGraph(), sp.getCompartment());
            if (w != 0) {
                matchingIndices.push_back(s);
                matchingWeights.push_back(w);
                total += static_cast<double>(w) * sp.getAmount();
            }
        }

        JsonWriter oss;
        oss << "{"
            << "\"ok\":true,"
            << "\"status\":\"complete\","
            << "\"op\":\"session_eval_observable\","
            << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
            << "\"pattern\":" << jsonString(pattern) << ","
            << "\"observable_type\":" << jsonString(obsType) << ","
            << "\"value\":" << jsonDouble(total) << ","
            << "\"matching_species_count\":" << matchingIndices.size() << ","
            << "\"matching_species_indices\":[";
        for (std::size_t i = 0; i < matchingIndices.size(); ++i) {
            if (i > 0) oss << ",";
            oss << matchingIndices[i];
        }
        oss << "],\"matching_species_weights\":[";
        for (std::size_t i = 0; i < matchingWeights.size(); ++i) {
            if (i > 0) oss << ",";
            oss << matchingWeights[i];
        }
        oss << "],\"buffers\":[],\"warnings\":[],\"diagnostics\":[],"
            << "\"provenance\":";
        appendProvenanceJson(oss, prov);
        oss << "}";
        return makeJsonResponse(oss.takeString());
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_eval_observable", "failed", "compile",
            "EVAL_OBSERVABLE_ERROR", ex.what(), prov));
    }
}

BNG_HOST_NOINLINE HostResponse handleSessionParameterScan(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_parameter_scan", "failed", "transport", code, msg, prov));
    }

    double handleNum = 0.0;
    getOptionalNumber(req, "session_handle", handleNum);
    const uint32_t sessionHandle = static_cast<uint32_t>(handleNum);

    const JsonValue* paramsVal = getField(req, "parameters");
    if (!paramsVal || !paramsVal->isArray() ||
        paramsVal->asArray().empty() || paramsVal->asArray().size() > 2) {
        return makeJsonResponse(buildErrorJson(
            "session_parameter_scan", "failed", "transport", "INVALID_SCAN_AXES",
            "session_parameter_scan requires 'parameters' array with 1 or 2 axes", prov));
    }

    struct ScanAxis {
        std::string name;
        std::vector<double> values;
    };
    std::vector<ScanAxis> axes;
    const auto& paramsArr = paramsVal->asArray();
    axes.reserve(paramsArr.size());
    for (const auto& axVal : paramsArr) {
        if (!axVal.isObject()) {
            return makeJsonResponse(buildErrorJson(
                "session_parameter_scan", "failed", "transport", "INVALID_SCAN_AXES",
                "Each scan axis must be a JSON object", prov));
        }
        ScanAxis ax;
        if (!getOptionalString(axVal, "name", ax.name) || ax.name.empty()) {
            return makeJsonResponse(buildErrorJson(
                "session_parameter_scan", "failed", "transport", "INVALID_SCAN_AXES",
                "Scan axis requires non-empty string 'name'", prov));
        }
        if (!sess->model->getParameters().contains(ax.name)) {
            return makeJsonResponse(buildErrorJson(
                "session_parameter_scan", "failed", "compile", "UNKNOWN_PARAMETER",
                "Unknown scan parameter '" + ax.name + "'", prov));
        }
        const JsonValue* vals = getField(axVal, "values");
        if (!vals || !vals->isArray() || vals->asArray().empty()) {
            return makeJsonResponse(buildErrorJson(
                "session_parameter_scan", "failed", "transport", "INVALID_SCAN_AXES",
                "Scan axis '" + ax.name + "' requires non-empty numeric 'values' array", prov));
        }
        const auto& valsArr = vals->asArray();
        ax.values.reserve(valsArr.size());
        for (const auto& item : valsArr) {
            if (!item.isNumber() || !std::isfinite(item.asNumber())) {
                return makeJsonResponse(buildErrorJson(
                    "session_parameter_scan", "failed", "capability", "INVALID_NUMERIC_OPTION",
                    "Scan axis '" + ax.name + "' contains non-finite or non-numeric value", prov));
            }
            ax.values.push_back(item.asNumber());
        }
        axes.push_back(std::move(ax));
    }

    const std::size_t dims = axes.size();
    const std::size_t maxAllowed = BNG_HOST_DEFAULT_MAX_SCAN_PTS;
    double maxScanPtsNum = static_cast<double>(maxAllowed);
    if (getOptionalNumber(req, "max_scan_pts", maxScanPtsNum)) {
        if (!std::isfinite(maxScanPtsNum) || maxScanPtsNum < 1.0 ||
            std::floor(maxScanPtsNum) != maxScanPtsNum) {
            return makeJsonResponse(buildErrorJson(
                "session_parameter_scan", "failed", "capability", "INVALID_NUMERIC_OPTION",
                "max_scan_pts must be a positive integer", prov));
        }
    }
    const std::size_t scanLimit = static_cast<std::size_t>(
        std::min<double>(maxScanPtsNum, static_cast<double>(maxAllowed)));

    const std::size_t n0 = axes[0].values.size();
    const std::size_t n1 = dims == 2 ? axes[1].values.size() : 1;
    if (n0 > scanLimit / n1) {
        prov.truncated = true;
        prov.truncationReason = "maxScanPts";
        return makeJsonResponse(buildErrorJson(
            "session_parameter_scan", "limit", "capability", "SCAN_LIMIT_EXCEEDED",
            "Scan grid size (" + std::to_string(n0) + "x" + std::to_string(n1) +
                ") exceeds max_scan_pts (" + std::to_string(scanLimit) + ")",
            prov));
    }
    const std::size_t pointCount = n0 * n1;

    std::string mode = getField(req, "phase_options") ? "one_phase" : "authored";
    getOptionalString(req, "mode", mode);
    if (mode != "authored" && mode != "one_phase") {
        return makeJsonResponse(buildErrorJson(
            "session_parameter_scan", "failed", "capability", "INVALID_MODE",
            "Unknown scan mode '" + mode + "'; expected 'authored' or 'one_phase'", prov));
    }

    bool resetState = true;
    getOptionalBool(req, "reset_state", resetState);

    bool steadyState = false;
    getOptionalBool(req, "steady_state", steadyState);

    const auto execOpts = parseExecutionOptions(req, sess->sourceName);
    bng::ast::Action onePhaseAction;
    if (mode == "one_phase") {
        const JsonValue* phaseOpts = getField(req, "phase_options");
        if (!phaseOpts || !phaseOpts->isObject()) {
            return makeJsonResponse(buildErrorJson(
                "session_parameter_scan", "failed", "transport", "MISSING_PHASE_OPTIONS",
                "mode='one_phase' requires object 'phase_options'", prov));
        }
        onePhaseAction = buildOnePhaseSimulateAction(*phaseOpts);
        if (steadyState) {
            onePhaseAction.arguments["steady_state"] = "1";
        }
    }

    // Determine requested observables
    std::vector<std::string> modelObsNames;
    for (const auto& o : sess->model->getObservables()) {
        modelObsNames.push_back(o.getName());
    }
    std::vector<std::string> outObsNames = modelObsNames;
    std::vector<std::size_t> outObsModelIndices;
    if (const JsonValue* obsReq = getField(req, "observable_names");
        obsReq && obsReq->isArray() && !obsReq->asArray().empty()) {
        outObsNames.clear();
        for (const auto& item : obsReq->asArray()) {
            if (!item.isString()) {
                return makeJsonResponse(buildErrorJson(
                    "session_parameter_scan", "failed", "transport", "INVALID_ARG",
                    "observable_names must contain strings", prov));
            }
            const auto& obsName = item.asString();
            const auto it = std::find(modelObsNames.begin(), modelObsNames.end(), obsName);
            if (it == modelObsNames.end()) {
                return makeJsonResponse(buildErrorJson(
                    "session_parameter_scan", "failed", "compile", "UNKNOWN_OBSERVABLE",
                    "Unknown observable '" + obsName + "' in session_parameter_scan", prov));
            }
            outObsNames.push_back(obsName);
            outObsModelIndices.push_back(static_cast<std::size_t>(it - modelObsNames.begin()));
        }
    } else {
        for (std::size_t i = 0; i < modelObsNames.size(); ++i) {
            outObsModelIndices.push_back(i);
        }
    }

    // Ensure baseline network before saving concentrations when in one_phase mode.
    try {
        if (mode == "one_phase" && !sess->executor->state().network.has_value()) {
            sess->executor->ensureNetwork(execOpts);
        }
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_parameter_scan", "failed", "expansion", "EXPANSION_ERROR", ex.what(), prov));
    }

    const std::string scanParamLabel = "__host_scan_params__";
    const std::string scanConcLabel = "__host_scan_conc__";
    sess->executor->saveParameters(scanParamLabel);
    bool savedScanConc = false;
    if (sess->executor->state().network.has_value()) {
        sess->executor->saveConcentrations(scanConcLabel, execOpts);
        savedScanConc = true;
    }

    const std::size_t obsCount = outObsNames.size();
    std::vector<double> scanGridCols(dims * pointCount, 0.0);
    std::vector<double> obsCols(obsCount * pointCount, std::numeric_limits<double>::quiet_NaN());
    std::vector<uint32_t> statusCodes(pointCount, 0u);

    struct PointErr {
        std::size_t pointIndex;
        std::string stage;
        std::string code;
        std::string message;
    };
    std::vector<PointErr> pointErrors;

    bool anyTruncated = false;
    std::string firstTruncReason;
    std::uint32_t phasesExecutedTotal = 0;

    for (std::size_t i = 0; i < n0; ++i) {
        for (std::size_t j = 0; j < n1; ++j) {
            const std::size_t ptIdx = i * n1 + j;
            scanGridCols[0 * pointCount + ptIdx] = axes[0].values[i];
            if (dims == 2) {
                scanGridCols[1 * pointCount + ptIdx] = axes[1].values[j];
            }

            try {
                if (resetState) {
                    sess->executor->resetParameters(scanParamLabel, true, execOpts);
                    if (savedScanConc && sess->executor->state().network.has_value()) {
                        sess->executor->resetConcentrations(scanConcLabel, false, execOpts);
                    }
                }
                sess->executor->setParameter(
                    axes[0].name,
                    bng::actions::InMemoryActionExecutor::formatScalar(axes[0].values[i]),
                    std::nullopt, true, execOpts);
                if (dims == 2) {
                    sess->executor->setParameter(
                        axes[1].name,
                        bng::actions::InMemoryActionExecutor::formatScalar(axes[1].values[j]),
                        std::nullopt, true, execOpts);
                }

                bng::actions::InMemoryExecutionResult r;
                if (mode == "authored") {
                    r = sess->executor->executeActions(execOpts);
                } else {
                    r = sess->executor->executeOnePhase(onePhaseAction, execOpts);
                }
                phasesExecutedTotal += static_cast<uint32_t>(r.phasesExecuted);

                if (r.yieldStatus != bng::actions::ActionYieldStatus::Completed) {
                    statusCodes[ptIdx] = 2u;
                    pointErrors.push_back({ptIdx, "capability", "YIELD_UNSUPPORTED_IN_SCAN",
                                           "Cross-module yield actions are unsupported inside session_parameter_scan"});
                    continue;
                }
                if (!r.ok) {
                    statusCodes[ptIdx] = 2u;
                    pointErrors.push_back({
                        ptIdx,
                        r.errorStage.empty() ? "simulation" : r.errorStage,
                        r.errorCode.empty() ? "SIMULATION_ERROR" : r.errorCode,
                        r.errorMessage.empty() ? "Scan point simulation failed" : r.errorMessage});
                    continue;
                }

                if (!r.phases.empty()) {
                    const auto& lp = r.phases.back();
                    prov.engineCore = lp.engineCore;
                    prov.solver = lp.solver;
                    if (!lp.odeResult.observables.empty()) {
                        const auto& lastObs = lp.odeResult.observables.back();
                        for (std::size_t k = 0; k < obsCount; ++k) {
                            const std::size_t mIdx = outObsModelIndices[k];
                            if (mIdx < lastObs.size()) {
                                obsCols[k * pointCount + ptIdx] = lastObs[mIdx];
                            }
                        }
                    }
                }
                if (r.truncated || r.stoppedByCondition) {
                    statusCodes[ptIdx] = 1u;
                    if (r.truncated) {
                        anyTruncated = true;
                        if (firstTruncReason.empty()) firstTruncReason = r.truncationReason;
                    }
                }
            } catch (const std::exception& ex) {
                statusCodes[ptIdx] = 2u;
                pointErrors.push_back({ptIdx, "simulation", "SCAN_POINT_ERROR", ex.what()});
            }
        }
    }

    // Restore baseline session state
    try {
        sess->executor->resetParameters(scanParamLabel, true, execOpts);
        if (savedScanConc && sess->executor->state().network.has_value()) {
            sess->executor->resetConcentrations(scanConcLabel, false, execOpts);
        }
    } catch (...) {
    }

    prov.truncated = anyTruncated;
    prov.truncationReason = firstTruncReason;
    prov.phasesExecuted = phasesExecutedTotal;
    prov.phasesRequested = static_cast<uint32_t>(pointCount);

    std::vector<std::string> axisNames;
    axisNames.reserve(dims);
    for (const auto& ax : axes) axisNames.push_back(ax.name);

    HostResponse resp;
    resp.reserveTotal(4);
    resp.setBuffer0(HostBuffer{});  // Buffer 0 placeholder
    resp.pushBuffer(HostBuffer::fromDoublesLE(std::move(scanGridCols)));
    resp.pushBuffer(HostBuffer::fromDoublesLE(std::move(obsCols)));
    resp.pushBuffer(HostBuffer::fromU32LE(std::move(statusCodes)));

    const bool allFailed = pointErrors.size() == pointCount;
    const std::string status = allFailed ? "failed" : (anyTruncated ? "limit" : "complete");

    JsonWriter oss;
    oss << "{"
        << "\"ok\":" << (allFailed ? "false" : "true") << ","
        << "\"status\":" << jsonString(status) << ","
        << "\"op\":\"session_parameter_scan\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"session_handle\":" << sessionHandle << ","
        << "\"dimensions\":" << dims << ","
        << "\"scan_parameters\":[";
    for (std::size_t d = 0; d < dims; ++d) {
        if (d > 0) oss << ",";
        oss << "{\"name\":" << jsonString(axes[d].name) << ",\"values\":[";
        for (std::size_t k = 0; k < axes[d].values.size(); ++k) {
            if (k > 0) oss << ",";
            oss << jsonDouble(axes[d].values[k]);
        }
        oss << "]}";
    }
    oss << "],\"point_count\":" << pointCount << ","
        << "\"observable_names\":";
    appendStringArrayJson(oss, outObsNames);
    if (!pointErrors.empty()) {
        oss << ",\"point_errors\":[";
        for (std::size_t i = 0; i < pointErrors.size(); ++i) {
            if (i > 0) oss << ",";
            const auto& pe = pointErrors[i];
            oss << "{\"point_index\":" << pe.pointIndex
                << ",\"error\":{\"stage\":" << jsonString(pe.stage)
                << ",\"code\":" << jsonString(pe.code)
                << ",\"message\":" << jsonString(pe.message) << "}}";
        }
        oss << "]";
    }
    oss << ",\"buffers\":["
        << "{\"index\":1,\"name\":\"scan_grid\",\"role\":\"scan_grid\",\"dtype\":\"f64_le\","
        << "\"layout\":\"column_major\",\"rows\":" << pointCount << ",\"cols\":" << dims
        << ",\"headers\":";
    appendStringArrayJson(oss, axisNames);
    oss << "},"
        << "{\"index\":2,\"name\":\"observables\",\"role\":\"observables\",\"dtype\":\"f64_le\","
        << "\"layout\":\"column_major\",\"rows\":" << pointCount << ",\"cols\":" << obsCount
        << ",\"headers\":";
    appendStringArrayJson(oss, outObsNames);
    oss << "},"
        << "{\"index\":3,\"name\":\"scan_status\",\"role\":\"scan_status\",\"dtype\":\"u32_le\","
        << "\"layout\":\"contiguous\",\"rows\":" << pointCount << ",\"cols\":1,"
        << "\"headers\":[\"status_code\"]}"
        << "],\"warnings\":[],\"diagnostics\":[],\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";

    resp.setBuffer0(oss.takeHostBuffer());
    return resp;
}

BNG_HOST_NOINLINE HostResponse handleSessionExportText(HostContext& ctx, const JsonValue& req) {
    Provenance prov;
    std::string code, msg;
    HostedSession* sess = findSession(ctx, req, code, msg);
    if (!sess) {
        return makeJsonResponse(buildErrorJson(
            "session_export_text", "failed", "transport", code, msg, prov));
    }

    std::string format;
    if (!getOptionalString(req, "format", format) || format.empty()) {
        return makeJsonResponse(buildErrorJson(
            "session_export_text", "failed", "transport", "MISSING_FORMAT",
            "session_export_text requires string 'format'", prov));
    }

    std::string graphFormat = "gml";
    if (!getOptionalString(req, "output_format", graphFormat)) {
        getOptionalString(req, "graph_format", graphFormat);
    }
    for (char& ch : graphFormat) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }

    bng::actions::InMemoryExecutionOptions execOpts;
    execOpts.failClosedOnHostFs = true;

    std::string text;
    try {
        if (format == "bngl") {
            text = sess->executor->exportBngl(false, false);
        } else if (format == "net") {
            sess->executor->ensureNetwork(execOpts);
            if (!sess->executor->state().network.has_value()) {
                throw std::runtime_error("Network generation did not produce a network");
            }
            bng::io::NetWriterOptions netOpts;
            netOpts.precompiled = &sess->executor->document().model();
            text = bng::io::NetWriter::writeToString(
                sess->executor->model(), *sess->executor->state().network, netOpts);
        } else if (format == "contactmap" || format == "regulatory" ||
                   format == "rinf" || format == "reaction_network" ||
                   format == "process") {
            if (graphFormat == "json") {
                if (format == "contactmap") {
                    const auto& doc = sess->executor->document();
                    if (!doc.valid()) {
                        throw std::runtime_error(
                            "cannot build contact map from invalid compiled model");
                    }
                    const auto cm = bng::io::ContactMapWriter::buildContactMap(
                        doc.model());
                    text = bng::io::ContactMapWriter::toJSON(cm);
                } else {
                    sess->executor->ensureNetwork(execOpts);
                    if (!sess->executor->state().network.has_value()) {
                        throw std::runtime_error("Network generation did not produce a network");
                    }
                    const auto& net = *sess->executor->state().network;
                    if (format == "regulatory") {
                        const auto& doc = sess->executor->document();
                        if (!doc.valid()) {
                            throw std::runtime_error(
                                "cannot build regulatory graph from invalid compiled model");
                        }
                        const auto rg = bng::io::RegulatoryGraphWriter::build(
                            doc.model(), net);
                        text = bng::io::RegulatoryGraphWriter::toJSON(rg);
                    } else if (format == "rinf") {
                        const auto ri = bng::io::RuleInfluenceGraphWriter::build(net);
                        text = bng::io::RuleInfluenceGraphWriter::toJSON(ri);
                    } else if (format == "reaction_network") {
                        const auto rxg = bng::io::ReactionNetworkGraphWriter::build(net);
                        text = bng::io::ReactionNetworkGraphWriter::toJSON(rxg);
                    } else {
                        const auto pg = bng::io::ProcessGraphWriter::build(net);
                        text = bng::io::ProcessGraphWriter::toJSON(pg);
                    }
                }
            } else {
                text = sess->executor->exportGraph(format, graphFormat, execOpts);
            }
        } else {
            return makeJsonResponse(buildErrorJson(
                "session_export_text", "unsupported", "capability", "UNSUPPORTED_FORMAT",
                "Unsupported text export format: '" + format + "'", prov));
        }
    } catch (const std::exception& ex) {
        return makeJsonResponse(buildErrorJson(
            "session_export_text", "failed", "interchange",
            "EXPORT_ERROR", ex.what(), prov));
    }

    JsonWriter oss(text.size() + (text.size() >> 2) + 512);
    oss << "{"
        << "\"ok\":true,"
        << "\"status\":\"complete\","
        << "\"op\":\"session_export_text\","
        << "\"abi_version\":" << BNG_HOST_ABI_VERSION << ","
        << "\"format\":" << jsonString(format) << ","
        << "\"text\":" << jsonString(text) << ","
        << "\"buffers\":[{"
        << "\"index\":1,\"name\":\"text\",\"role\":\"text\",\"dtype\":\"utf8\","
        << "\"layout\":\"contiguous\",\"rows\":1,\"cols\":1,\"headers\":["
        << jsonString(format) << "]}],"
        << "\"warnings\":[],\"diagnostics\":[],"
        << "\"provenance\":";
    appendProvenanceJson(oss, prov);
    oss << "}";

    HostResponse resp(oss.takeHostBuffer());
    resp.pushBuffer(HostBuffer::fromString(std::move(text)));
    return resp;
}

}  // namespace

extern "C" {

BNG_HOST_EXPORT uint32_t bng_host_abi(void) {
    return BNG_HOST_ABI_VERSION;
}

BNG_HOST_EXPORT uint32_t bng_host_open(void) {
    auto& reg = registry();
    uint32_t id = reg.nextCtxId++;
    if (id == 0) id = reg.nextCtxId++;
    reg.contexts.insert(id, std::make_unique<HostContext>());
    return id;
}

BNG_HOST_EXPORT int32_t bng_host_call(uint32_t ctx,
                                      const uint8_t* req_json,
                                      uint32_t req_len,
                                      uint32_t* out_resp_handle) {
    if (!out_resp_handle) return BNG_HOST_ERR_INVALID_ARG;
    *out_resp_handle = 0;
    HostContext* context = findContext(ctx);
    if (!context) return BNG_HOST_ERR_INVALID_CTX;
    if (!req_json || req_len == 0) return BNG_HOST_ERR_INVALID_ARG;

    Provenance baseProv;

    try {
        std::string_view reqView(reinterpret_cast<const char*>(req_json), req_len);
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
        if (!opPtr) {
            auto resp = makeJsonResponse(buildErrorJson(
                "", "failed", "transport", "MISSING_OP",
                "JSON request must contain string field 'op'", baseProv));
            *out_resp_handle = storeResponse(*context, std::move(resp));
            return BNG_HOST_OK;
        }
        const std::string& op = *opPtr;

        HostResponse resp;
        if (op == "hello") {
            resp = handleHello();
        } else if (op == "session_open") {
            resp = handleSessionOpen(*context, parsed);
        } else if (op == "session_validate") {
            resp = handleSessionValidate(*context, parsed);
        } else if (op == "session_update") {
            resp = handleSessionUpdate(*context, parsed);
        } else if (op == "session_generate_network") {
            resp = handleSessionGenerateNetwork(*context, parsed);
        } else if (op == "session_run_actions") {
            resp = handleSessionRunActions(*context, parsed);
        } else if (op == "session_resume") {
            resp = handleSessionResume(*context, parsed);
        } else if (op == "session_eval_observable") {
            resp = handleSessionEvalObservable(*context, parsed);
        } else if (op == "session_parameter_scan") {
            resp = handleSessionParameterScan(*context, parsed);
        } else if (op == "session_export_text") {
            resp = handleSessionExportText(*context, parsed);
        } else {
            resp = makeJsonResponse(buildErrorJson(
                op, "unsupported", "capability", "UNSUPPORTED_OP",
                "Unsupported op in bng3_finite: '" + op + "'", baseProv));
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
    if (context->sessions.erase(handle)) return BNG_HOST_OK;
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
