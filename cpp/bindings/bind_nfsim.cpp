#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include <memory>
#include <random>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "actions/ActionDispatch.hpp"
#include "ast/Model.hpp"
#include "compile/Capabilities.hpp"
#include "io/XmlWriter.hpp"

#include "NFcore/NFcore.hh"
#include "NFinput/NFinput.hh"
#include "NFinput/NFinput_fromAst.hh"

namespace py = pybind11;
namespace fs = std::filesystem;
using namespace bng::ast;

namespace {

constexpr const char* kStageSystem = "bionetgen.nfcore.stage";
constexpr int kMaxSupportedSteps = 10000000;

struct NfSystemDeleter {
    void operator()(NFcore::System* ptr) const noexcept {
        if (ptr != nullptr) {
            std::lock_guard<std::recursive_mutex> lock(
                bng::actions::nfsimGlobalMutex());
            delete ptr;
        }
    }
};
using NfSystemPtr = std::unique_ptr<NFcore::System, NfSystemDeleter>;

struct StageSystem {
    NfSystemPtr system;
    std::string construction_path;
    std::string direct_unavailable_reason;
    std::string model_signature;
};

std::string buildNfModelSignature(const Model& model) {
    std::ostringstream out;
    out << "MT:";
    for (const auto& mt : model.getMoleculeTypes()) {
        out << mt.getName() << (mt.isPopulation() ? "[P]" : "") << "(";
        for (const auto& comp : mt.getComponents()) {
            out << comp.name;
            for (const auto& state : comp.allowedStates) {
                out << "~" << state;
            }
            out << ",";
        }
        out << ");";
    }
    out << "|C:";
    for (const auto& comp : model.getCompartments()) {
        out << comp.getName() << ":" << comp.getDimension() << ":" << comp.getParent() << ";";
    }
    out << "|P:";
    for (const auto& param : model.getParameters().all()) {
        out << param.getName() << ";";
    }
    out << "|O:";
    for (const auto& obs : model.getObservables()) {
        out << obs.getType() << ":" << obs.getName() << ":";
        for (const auto& pat : obs.getPatterns()) {
            out << pat << ",";
        }
        out << ";";
    }
    out << "|F:";
    for (const auto& fn : model.getFunctions()) {
        out << fn.getName() << "(";
        for (const auto& arg : fn.getArgs()) {
            out << arg << ",";
        }
        out << ")=" << fn.getExpression().toString() << ";";
    }
    out << "|PM:";
    for (const auto& pm : model.getPopulationMaps()) {
        out << pm.patternText << "->" << pm.populationName << ";";
    }
    out << "|R:";
    for (const auto& rule : model.getReactionRules()) {
        out << rule.getRuleName() << ":" << rule.getLabel() << ":"
            << (rule.isBidirectional() ? "bi" : "uni") << ":";
        for (const auto& r : rule.getReactants()) out << r << "+";
        out << "->";
        for (const auto& p : rule.getProducts()) out << p << "+";
        out << "|";
        for (const auto& rate : rule.getRates()) out << rate.toString() << ",";
        if (rule.getDelayExpression().has_value()) {
            out << "delay=" << rule.getDelayExpression()->toString();
        }
        out << ";";
    }
    return out.str();
}

fs::path resolveNfSourceDir(const Model& model, const std::string& sourcePathOverride) {
    if (!sourcePathOverride.empty() && sourcePathOverride != "<string>") {
        std::error_code ec;
        const fs::path p(sourcePathOverride);
        if (fs::is_directory(p, ec) && !ec) {
            return p;
        }
        if (p.has_parent_path()) {
            return p.parent_path();
        }
    }
    const auto& modelSource = model.getSourcePath();
    if (!modelSource.empty() && modelSource != "<string>" &&
        modelSource.has_parent_path()) {
        return modelSource.parent_path();
    }
    return {};
}

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() { if (!path.empty()) std::remove(path.c_str()); }
};

void write_temp_xml_file(TempFileGuard& guard, const std::string& xml_content) {
    const auto tmp_dir = fs::temp_directory_path();
#if defined(_WIN32)
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<std::uint64_t> dist;
    int fd = -1;
    std::string candidate;
    for (int attempt = 0; attempt < 128; ++attempt) {
        std::ostringstream oss;
        oss << "bng3_nfsim_" << std::hex << dist(gen) << dist(gen) << ".xml";
        candidate = (tmp_dir / oss.str()).string();
        fd = _open(candidate.c_str(),
                   _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY,
                   _S_IREAD | _S_IWRITE);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            throw std::runtime_error("Failed to create temp file for NFSim XML");
        }
    }
    if (fd < 0) {
        throw std::runtime_error("Failed to create unique temp file for NFSim XML");
    }
    guard.path = candidate;
    const char* ptr = xml_content.data();
    std::size_t remaining = xml_content.size();
    while (remaining > 0) {
        const unsigned int chunk = static_cast<unsigned int>(
            std::min<std::size_t>(remaining, 1u << 20));
        const int written = _write(fd, ptr, chunk);
        if (written <= 0) {
            _close(fd);
            throw std::runtime_error("Failed to write temp file for NFSim XML");
        }
        ptr += written;
        remaining -= static_cast<std::size_t>(written);
    }
    if (_close(fd) != 0) {
        throw std::runtime_error("Failed to close temp file for NFSim XML");
    }
#else
    const std::string tmpl = (tmp_dir / "bng3_nfsim_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    if (fd < 0) {
        throw std::runtime_error("Failed to create temp file for NFSim XML");
    }
    guard.path = std::string(buf.data());
    const char* ptr = xml_content.data();
    std::size_t remaining = xml_content.size();
    while (remaining > 0) {
        const ssize_t written = ::write(fd, ptr, remaining);
        if (written < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            throw std::runtime_error("Failed to write temp file for NFSim XML");
        }
        ptr += written;
        remaining -= static_cast<std::size_t>(written);
    }
    if (::close(fd) != 0) {
        throw std::runtime_error("Failed to close temp file for NFSim XML");
    }
#endif
}

} // anonymous namespace

void bind_nfsim(py::module_& m) {

        m.def("simulate_nf", [](Model& model, double t_end, int n_steps,
                            std::int64_t seed, double equilibrate, bool verbose,
                            const std::string& source_path,
                            const std::vector<double>& sample_times,
                            int traversal_limit, double t_start,
                            bool require_direct, const py::object& continuation,
                            bool retain_state) -> py::dict {
        if (model.getEventFormatVersion().has_value()) {
            throw std::runtime_error(bng::ast::kUnsupportedEventExecutionMessage);
        }
        if (!std::isfinite(t_start) || !std::isfinite(t_end)) {
            throw std::invalid_argument("t_start and t_end must be finite");
        }
        if (t_end < t_start) {
            throw std::invalid_argument(
                "t_end must be greater than or equal to t_start");
        }
        if (!std::isfinite(t_end - t_start)) {
            throw std::invalid_argument("t_end - t_start must be finite");
        }
        if (n_steps < 0 || (n_steps == 0 && sample_times.empty())) {
            throw std::invalid_argument(
                "n_steps must be positive unless sample_times is set");
        }
        if (n_steps > kMaxSupportedSteps) {
            throw std::invalid_argument(
                "n_steps exceeds maximum supported step count (" +
                std::to_string(kMaxSupportedSteps) + ")");
        }
        if (seed < 0) {
            throw std::invalid_argument("seed must be non-negative");
        }
        if (seed > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::invalid_argument("seed exceeds maximum supported uint32 value");
        }
        if (!std::isfinite(equilibrate) || equilibrate < 0.0) {
            throw std::invalid_argument(
                "equilibrate must be finite and non-negative");
        }
        if (traversal_limit < -1) {
            throw std::invalid_argument(
                "traversal_limit must be -1 (automatic) or non-negative");
        }

        const fs::path tfunBaseDir = resolveNfSourceDir(model, source_path);
        bng::actions::validateConfinedModelTfunPaths(model, tfunBaseDir);

        std::vector<double> output_times = sample_times;
        if (!output_times.empty()) {
            for (std::size_t index = 0; index < output_times.size(); ++index) {
                const double time = output_times[index];
                if (!std::isfinite(time) || time < t_start || time > t_end ||
                    (index > 0 && time <= output_times[index - 1])) {
                    throw std::invalid_argument(
                        "sample_times must be finite, strictly increasing, "
                        "and within [t_start, t_end]");
                }
            }
            if (output_times.back() < t_end) {
                output_times.push_back(t_end);
            }
        }

        // Refined hybrid models use NFcore's population-aware XML path when
        // direct construction declines, just as the action dispatcher does.
        // Other models retain the explicit compatibility opt-in.
        TempFileGuard tmp_guard;
        int suggestedTraversalLimit = -1;
        const bool resuming = !continuation.is_none();
        NfSystemPtr owner;
        NFcore::System* system = nullptr;
        std::string construction_path = "direct";
        bool direct_semantics_unsupported = false;
        const bool model_uses_units =
            bng::compile::featuresUsed(model).contains(bng::compile::Feature::Units);
        const bool model_has_refined_population =
            model.getPopulationMaps().empty() &&
            std::any_of(model.getMoleculeTypes().begin(), model.getMoleculeTypes().end(),
                [](const bng::ast::MoleculeType& type) { return type.isPopulation(); });
        // Carries the precise reason the direct adapter declined, so the
        // fail-closed error names the failing stage instead of only saying
        // that construction was "unavailable".
        std::string direct_unavailable_reason;
        const std::string model_signature = buildNfModelSignature(model);

        if (resuming) {
            auto* pointer = PyCapsule_GetPointer(continuation.ptr(), kStageSystem);
            if (!pointer) throw py::error_already_set();
            auto* previous = static_cast<StageSystem*>(pointer);
            if (!previous->system)
                throw std::invalid_argument("NFcore continuation has already been consumed");
            if (previous->model_signature != model_signature)
                throw std::invalid_argument("NFcore continuation requires a structurally identical model");
            {
                std::lock_guard<std::recursive_mutex> nfLock(
                    bng::actions::nfsimGlobalMutex());
                if (previous->system->getCurrentTime() != t_start)
                    throw std::invalid_argument("NFcore continuation start time must equal the previous end time");
            }
            if (equilibrate != 0 || traversal_limit != -1)
                throw std::invalid_argument("NFcore continuation uses the original traversal limit and cannot equilibrate");
            construction_path = previous->construction_path;
            direct_unavailable_reason = previous->direct_unavailable_reason;
            owner = std::move(previous->system);
        }

        std::vector<std::string> obs_names;
        std::vector<double> time_points;
        std::vector<std::vector<double>> obs_series;
        int n_obs = 0;

        {
            py::gil_scoped_release release;
            std::lock_guard<std::recursive_mutex> nfLock(
                bng::actions::nfsimGlobalMutex());

            if (!resuming) {
                owner.reset(NFinput::buildSystemFromAst(
                    model,
                    true,     // strict molecularity
                    -1,       // globalMoleculeLimit (unlimited)
                    verbose,
                    suggestedTraversalLimit,
                    fs::path(source_path),
                    &direct_unavailable_reason,
                    &direct_semantics_unsupported
                ));

                if (!owner) {
                    const std::string because =
                        direct_unavailable_reason.empty()
                            ? std::string()
                            : ": " + direct_unavailable_reason;
                    if (direct_semantics_unsupported) {
                        throw std::runtime_error(
                            "NFsim cannot preserve the requested reaction-rate semantics" +
                            because);
                    }
                    if (require_direct ||
                        std::getenv("BNG_NFSIM_REQUIRE_DIRECT") != nullptr) {
                        throw std::runtime_error(
                            "NFsim direct AST initialization required but unavailable" +
                            because);
                    }
                    if (!model_has_refined_population &&
                        std::getenv("BNG_NFSIM_ALLOW_XML_FALLBACK") == nullptr) {
                        throw std::runtime_error(
                            "NFsim direct AST initialization unavailable" + because +
                            "; XML fallback disabled "
                            "(set BNG_NFSIM_ALLOW_XML_FALLBACK=1 to opt in)");
                    }
                    if (model_uses_units) {
                        throw std::runtime_error(
                            "NFsim XML fallback cannot preserve physical units; refusing model");
                    }
                    construction_path = "in-memory-xml";
                    if (verbose) {
                        std::cerr << "[bind_nfsim] Direct AST initialization unavailable; "
                                     "using compatibility XML path...\n";
                    }
                    owner.reset(NFinput::initializeFromModel(
                        &model,
                        true,     // strict molecularity
                        -1,       // globalMoleculeLimit (unlimited)
                        verbose,
                        suggestedTraversalLimit
                    ));
                }

                if (!owner) {
                    if (model_uses_units) {
                        throw std::runtime_error(
                            "NFsim on-disk XML fallback cannot preserve physical units; refusing model");
                    }
                    construction_path = "on-disk-xml";
                    if (verbose) {
                        std::cerr << "[bind_nfsim] In-memory XML initialization failed; "
                                     "using on-disk XML fallback...\n";
                    }
                    const std::string xml_content = bng::io::XmlWriter::write(model, nullptr, /*retainRateExpressions=*/true);
                    write_temp_xml_file(tmp_guard, xml_content);
                    owner.reset(NFinput::initializeFromXML(
                        tmp_guard.path,
                        true,     // strict molecularity
                        -1,       // globalMoleculeLimit (unlimited)
                        verbose,
                        suggestedTraversalLimit,
                        true,     // evaluateComplexScopedLocalFunctions
                        false     // connectivityFlag
                    ));
                }
            }

            if (!owner) {
                throw std::runtime_error("Failed to initialize NFSim system from model XML");
            }

            system = owner.get();
            if (resuming) {
                NFinput::refreshSystemParameters(*system, model);
                if (seed > 0) {
                    system->setCurrentTime(t_start);
                    system->seedRNG(static_cast<unsigned long>(seed));
                }
            } else {
                const int automaticTraversalLimit = system->needsWholeComplexTraversal()
                    ? NFcore::ReactionClass::NO_LIMIT : suggestedTraversalLimit;
                const int effectiveTraversalLimit =
                    traversal_limit >= 0 ? traversal_limit : automaticTraversalLimit;
                system->setUniversalTraversalLimit(effectiveTraversalLimit);
                if (verbose) {
                    std::cerr << "[bind_nfsim] Universal traversal limit = "
                              << effectiveTraversalLimit << "\n";
                }

                system->setCurrentTime(t_start);

                if (seed > 0) {
                    system->seedRNG(static_cast<unsigned long>(seed));
                }

                system->prepareForSimulation();

                if (equilibrate > 0) {
                    system->equilibrate(equilibrate);
                }
            }

            for (auto* obs : system->getObsToOutput()) {
                if (obs) obs_names.push_back(obs->getName());
            }
            n_obs = static_cast<int>(obs_names.size());
            obs_series.resize(n_obs);

            const auto record_observables = [&]() {
                int idx = 0;
                for (auto* obs : system->getObsToOutput()) {
                    if (obs) {
                        obs_series[idx].push_back(static_cast<double>(obs->getCount()));
                        idx++;
                    }
                }
            };

            if (output_times.empty()) {
                const double span = t_end - t_start;
                const double step_count = static_cast<double>(n_steps);
                const double dt = span / step_count;
                if (!std::isfinite(dt)) {
                    throw std::invalid_argument("t_end - t_start step size must be finite");
                }
                // Keep the canonical NFsim accumulation unless the nominal step
                // is at or below the largest representable spacing in this range.
                const double max_abs_time = std::max(std::abs(t_start), std::abs(t_end));
                const double time_spacing = max_abs_time - std::nextafter(max_abs_time, 0.0);
                const bool use_indexed_grid = dt <= time_spacing;
                double checkpoint = t_start;
                time_points.reserve(static_cast<std::size_t>(n_steps) + 1);
                time_points.push_back(t_start);
                record_observables();
                for (int index = 0; index < n_steps; ++index) {
                    const int step = index + 1;
                    if (step == n_steps) {
                        checkpoint = t_end;
                    } else if (use_indexed_grid) {
                        const double fraction = static_cast<double>(step) / step_count;
                        checkpoint = std::clamp(std::fma(fraction, span, t_start), t_start, t_end);
                    } else {
                        checkpoint = std::min(checkpoint + dt, t_end);
                    }
                    system->stepTo(checkpoint);
                    time_points.push_back(checkpoint);
                    record_observables();
                }
            } else {
                time_points.reserve(output_times.size());
                for (std::size_t index = 0; index < output_times.size(); ++index) {
                    const double time = output_times[index];
                    system->stepTo(time);
                    time_points.push_back(time);
                    record_observables();
                }
            }
        }

        // Step 9: Build result dict matching ODE/SSA format
        int total_points = static_cast<int>(time_points.size());
        py::dict result;

        py::array_t<double> time_arr(total_points);
        auto time_buf = time_arr.mutable_unchecked<1>();
        for (int i = 0; i < total_points; ++i) time_buf(i) = time_points[i];
        result["time"] = time_arr;

        py::dict obs_dict;
        for (int i = 0; i < n_obs; ++i) {
            py::array_t<double> arr(total_points);
            auto buf = arr.mutable_unchecked<1>();
            for (int j = 0; j < total_points; ++j) buf(j) = obs_series[i][j];
            obs_dict[py::cast(obs_names[i])] = arr;
        }
        result["observables"] = obs_dict;
        result["construction_path"] = construction_path;
        // Empty on the direct path; set whenever a compatibility path was used
        // so validation harnesses can assert *why* rather than just *that*.
        result["direct_unavailable_reason"] = direct_unavailable_reason;
        if (retain_state) {
            auto stage = std::make_unique<StageSystem>(StageSystem{
                std::move(owner), construction_path, direct_unavailable_reason,
                model_signature});
            auto capsule = py::capsule(stage.get(), kStageSystem, [](void* pointer) {
                delete static_cast<StageSystem*>(pointer);
            });
            stage.release();
            result["_continuation"] = std::move(capsule);
        }

        return result;
    },
        py::arg("model"),
        py::arg("t_end") = 100.0,
        py::arg("n_steps") = 100,
        py::arg("seed") = 0,
        py::arg("equilibrate") = 0,
        py::arg("verbose") = false,
        py::arg("source_path") = "",
        py::arg("sample_times") = std::vector<double>{},
        py::arg("traversal_limit") = -1,
        py::arg("t_start") = 0.0,
        py::arg("require_direct") = false,
        py::arg("continuation") = py::none(),
        py::arg("retain_state") = false,
        "Run network-free (NFSim) simulation on a model.\n\n"
        "Returns a dict with 'time' (numpy array of time points) and\n"
        "'observables' (dict of name -> numpy array of values at each time point).");
}
