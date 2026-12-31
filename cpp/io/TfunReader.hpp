#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace bng::io {

struct TfunTable {
    std::vector<double> times;
    std::vector<double> values;
    std::string method = "linear";

    double interpolate(double t) const {
        return interpolateWithSlope(t).first;
    }

    std::pair<double, double> interpolateWithSlope(double t) const {
        if (times.empty()) return {0.0, 0.0};
        if (times.size() != values.size()) {
            throw std::runtime_error("TFUN table has mismatched time and value columns");
        }
        if (std::isnan(t)) return {std::numeric_limits<double>::quiet_NaN(), 0.0};
        if (times.size() == 1) return {values[0], 0.0};

        // Clamp to range (constant extrapolation); preserve right-continuity
        // when duplicate x-values occur at times.front().
        if (t < times.front()) return {values.front(), 0.0};
        if (t >= times.back()) return {values.back(), 0.0};

        // Select the interval to the left of t.  upper_bound makes an exact
        // knot use the new value for step interpolation, matching NFsim's
        // TFUN implementation.
        auto it = std::upper_bound(times.begin(), times.end(), t);
        if (it == times.begin()) return {values.front(), 0.0};
        if (it == times.end()) return {values.back(), 0.0};
        const size_t right = static_cast<size_t>(it - times.begin());
        const size_t i = right - 1;

        // Linear or step interpolation
        const double t0 = times[i], t1 = times[right];
        const double v0 = values[i], v1 = values[right];
        if (method == "step") return {v0, 0.0};
        if (t1 == t0) return {v0, 0.0};
        const double span = t1 - t0;
        const double slope = std::isfinite(span)
            ? ((v1 - v0) / span)
            : ((0.5 * v1 - 0.5 * v0) / (0.5 * t1 - 0.5 * t0));
        if (t == t0) return {v0, slope};
        const double alpha = std::isfinite(span)
            ? ((t - t0) / span)
            : ((0.5 * t - 0.5 * t0) / (0.5 * t1 - 0.5 * t0));
        return {(1.0 - alpha) * v0 + alpha * v1, slope};
    }
};

class TfunReader {
public:
    static TfunTable read(const std::string& filePath) {
        TfunTable table;
        std::ifstream file(filePath);
        if (!file.good()) {
            throw std::runtime_error("Cannot open tfun file: " + filePath);
        }

        std::string line;
        std::size_t lineNumber = 0;
        while (std::getline(file, line)) {
            ++lineNumber;
            // Strip comments starting with '#'
            const auto hashPos = line.find('#');
            if (hashPos != std::string::npos) {
                line.erase(hashPos);
            }
            // Skip blank / whitespace-only lines
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
                continue;
            }

            std::istringstream iss(line);
            std::string tTok;
            std::string vTok;
            std::string extraTok;
            if (!(iss >> tTok >> vTok)) {
                throw std::runtime_error(
                    "TFUN file has malformed row (expected 2 numeric columns) at line " +
                    std::to_string(lineNumber) + ": " + filePath);
            }
            if (iss >> extraTok) {
                throw std::runtime_error(
                    "TFUN file has unexpected trailing token at line " +
                    std::to_string(lineNumber) + ": " + filePath);
            }

            const auto parseFiniteDouble = [&](const std::string& tok) -> double {
                std::size_t consumed = 0;
                double val = 0.0;
                try {
                    val = std::stod(tok, &consumed);
                } catch (const std::exception&) {
                    throw std::runtime_error(
                        "TFUN file contains invalid numeric token at line " +
                        std::to_string(lineNumber) + ": " + filePath);
                }
                if (consumed != tok.size()) {
                    throw std::runtime_error(
                        "TFUN file contains invalid numeric token at line " +
                        std::to_string(lineNumber) + ": " + filePath);
                }
                if (!std::isfinite(val)) {
                    throw std::runtime_error(
                        "TFUN file contains non-finite value at line " +
                        std::to_string(lineNumber) + ": " + filePath);
                }
                return val;
            };

            const double t = parseFiniteDouble(tTok);
            const double v = parseFiniteDouble(vTok);
            if (!table.times.empty() && t < table.times.back()) {
                throw std::runtime_error(
                    "TFUN file x-values must be monotonically non-decreasing at line " +
                    std::to_string(lineNumber) + ": " + filePath);
            }
            table.times.push_back(t);
            table.values.push_back(v);
        }

        if (table.times.empty()) {
            throw std::runtime_error("Empty or invalid tfun file: " + filePath);
        }

        return table;
    }

    static std::filesystem::path resolvePathForModel(
        const std::string& rawPathStr,
        const std::filesystem::path& modelSourcePath,
        const std::filesystem::path& explicitBaseDir = {}) {
        const std::filesystem::path rawPath(rawPathStr);
        if (rawPath.empty()) {
            throw std::runtime_error("tfun: input path must not be empty");
        }
        std::filesystem::path baseDir;
        if (!explicitBaseDir.empty()) {
            baseDir = explicitBaseDir;
        } else if (!modelSourcePath.empty()) {
            baseDir = modelSourcePath.has_parent_path()
                ? modelSourcePath.parent_path()
                : std::filesystem::path(".");
        }
        if (rawPath.is_absolute() || baseDir.empty()) {
            return rawPath;
        }
        std::error_code ec;
        auto canonicalBase = std::filesystem::weakly_canonical(baseDir, ec);
        if (ec || canonicalBase.empty()) {
            canonicalBase = std::filesystem::absolute(baseDir, ec).lexically_normal();
        }
        const auto combined = (baseDir / rawPath).lexically_normal();
        std::error_code targetEc;
        auto canonicalTarget = std::filesystem::weakly_canonical(combined, targetEc);
        if (targetEc || canonicalTarget.empty()) {
            canonicalTarget = std::filesystem::absolute(combined, targetEc).lexically_normal();
        }
        const auto rel = canonicalTarget.lexically_relative(canonicalBase);
        if (rel.empty() || rel.is_absolute() || *rel.begin() == "..") {
            throw std::runtime_error(
                "tfun: input path '" + rawPathStr + "' escapes model directory '" +
                baseDir.string() + "'");
        }
        return combined;
    }

    static TfunTable readForModel(
        const std::string& rawPathStr,
        const std::filesystem::path& modelSourcePath,
        const std::filesystem::path& explicitBaseDir = {}) {
        const auto resolved = resolvePathForModel(rawPathStr, modelSourcePath, explicitBaseDir);
        return read(resolved.string());
    }
};

class TfunRegistry {
public:
    void load(const std::string& name,
              const std::string& filePath,
              std::string method = "linear") {
        auto table = TfunReader::read(filePath);
        if (!method.empty()) table.method = std::move(method);
        tables_[name] = std::move(table);
    }

    void addTable(const std::string& name, TfunTable table) {
        tables_[name] = std::move(table);
    }

    double evaluate(const std::string& name, double t) const {
        auto it = tables_.find(name);
        if (it == tables_.end()) {
            throw std::runtime_error("Unknown tfun: " + name);
        }
        return it->second.interpolate(t);
    }

    bool has(const std::string& name) const {
        return tables_.find(name) != tables_.end();
    }

    const TfunTable* find(const std::string& name) const {
        auto it = tables_.find(name);
        return (it == tables_.end()) ? nullptr : &it->second;
    }

private:
    std::unordered_map<std::string, TfunTable> tables_;
};

} // namespace bng::io
