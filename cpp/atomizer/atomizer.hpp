#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "atomizer/archive.hpp"
#include "atomizer/bng_xml.hpp"
#include "atomizer/core.hpp"
#include "atomizer/ir.hpp"
#include "atomizer/rulifier.hpp"
#include "atomizer/structures.hpp"
#include "atomizer/writer.hpp"

namespace bng::atomizer {

// Stage 1: Pure-C++ SBML IR parsing and COMBINE/OMEX archive extraction.
SBMLModel parse_sbml_ir(const std::string& sbml_xml, const ParseOptions& options = {});

// Stage 2: Species-to-molecule atomization, rulification, and BNG-XML conversion
// (declared via core.hpp, rulifier.hpp, and bng_xml.hpp).

// Stage 3–5: Stateful Atomizer facade and full SBML / OMEX to BNGL translation.
class Atomizer {
public:
    explicit Atomizer(AtomizerOptions options = default_atomizer_options(),
                      const WriterHooks* hooks = nullptr);

    void set_options(const AtomizerOptions& options);
    const AtomizerOptions& get_options() const noexcept { return options_; }
    void set_hooks(const WriterHooks* hooks) noexcept { hooks_ = hooks; }

    AtomizerResult atomize(const std::string& sbml_xml,
                           const std::optional<std::string>& source_path = std::nullopt);
    AtomizerResult atomize_archive(
        std::span<const uint8_t> archive_bytes,
        const std::optional<std::string>& member = std::nullopt);
    AtomizerResult flat_translation(const std::string& sbml_xml);
    AtomizerResult full_atomization(const std::string& sbml_xml);

    const std::optional<SBMLModel>& get_model() const noexcept { return model_; }
    const std::optional<CoreSCT>& get_sct() const noexcept { return sct_; }
    const Databases& get_databases() const noexcept { return databases_; }
    void clear();

private:
    friend AtomizerResult atomize_sbml(const std::string& sbml_xml,
                                       const AtomizerOptions& options);
    const NamingConventions* resolved_naming() const noexcept {
        return (options_.shared_naming_conventions != nullptr &&
                options_.naming_conventions.patterns.empty())
                   ? options_.shared_naming_conventions
                   : &options_.naming_conventions;
    }
    AtomizerResult atomize_impl(const std::string& sbml_xml,
                                const std::optional<std::string>& source_path,
                                bool move_model);

    AtomizerOptions options_;
    const WriterHooks* hooks_ = nullptr;
    std::optional<SBMLModel> model_;
    std::optional<CoreSCT> sct_;
    Databases databases_;
};

AtomizerResult atomize_sbml(const std::string& sbml_xml,
                            const AtomizerOptions& options = {});
AtomizerResult atomize_archive(std::span<const uint8_t> archive_bytes,
                               const AtomizerOptions& options = {},
                               const std::optional<std::string>& member = std::nullopt);

} // namespace bng::atomizer
