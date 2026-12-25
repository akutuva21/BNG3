#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bng::io {

struct TfunTable {
    std::vector<double> times;
    std::vector<double> values;
    std::string method = "linear";

    double interpolate(double t) const;
};

class TfunReader {
public:
    static TfunTable read(const std::string& filePath);

    static std::filesystem::path resolvePathForModel(
        const std::string& rawPathStr,
        const std::filesystem::path& modelSourcePath,
        const std::filesystem::path& explicitBaseDir = {});

    static TfunTable readForModel(
        const std::string& rawPathStr,
        const std::filesystem::path& modelSourcePath,
        const std::filesystem::path& explicitBaseDir = {});
};

class TfunRegistry {
public:
    void load(const std::string& name,
              const std::string& filePath,
              std::string method = "linear");

    void addTable(const std::string& name, TfunTable table) {
        tables_[name] = std::move(table);
    }

    double evaluate(const std::string& name, double t) const;

    bool has(const std::string& name) const {
        return tables_.find(name) != tables_.end();
    }

private:
    std::unordered_map<std::string, TfunTable> tables_;
};

} // namespace bng::io
