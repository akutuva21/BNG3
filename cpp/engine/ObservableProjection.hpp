#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace BNGcore { class PatternGraph; }
namespace bng::compile { class CompiledModel; }

namespace bng::engine {

struct GeneratedNetwork;

// Shared structural observable projection used by network exporters/backends.
// Patterns are lowered exactly once from CompiledModel and then matched using
// the backend-neutral BioNetGen matcher; no BNGL reparsing occurs here.
class ObservableProjection {
public:
    struct Group {
        std::string name;
        std::string type;
        std::vector<std::pair<std::size_t, std::size_t>> entries; // (speciesIndex, weight)
    };

    explicit ObservableProjection(const compile::CompiledModel& model);
    ~ObservableProjection();
    ObservableProjection(ObservableProjection&&) noexcept;
    ObservableProjection& operator=(ObservableProjection&&) noexcept;
    ObservableProjection(const ObservableProjection&) = delete;
    ObservableProjection& operator=(const ObservableProjection&) = delete;

    std::size_t size() const noexcept;
    const std::string& name(std::size_t index) const;

    int weight(std::size_t observableIndex, const BNGcore::PatternGraph& species,
               std::string_view speciesCompartment) const;
    std::vector<int> weights(const BNGcore::PatternGraph& species,
                             std::string_view speciesCompartment) const;
    std::vector<Group> project(const GeneratedNetwork& network) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bng::engine
