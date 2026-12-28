#include "atomizer/ir.hpp"

#include "atomizer/to_chars_compat.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace bng::atomizer {

namespace {

bool is_ascii_alnum_or_underscore(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_';
}

std::string_view sbml_char_translation(uint32_t cp) noexcept {
    switch (cp) {
        case '^': return "";
        case '\'': return "";
        case '*': return "m";
        case ' ': return "_";
        case '#': return "sh";
        case ':': return "_";
        case 0x03B1: return "a";   // α
        case 0x03B2: return "b";   // β
        case 0x03B3: return "g";   // γ
        case 0x03B4: return "d";   // δ
        case 0x03B5: return "e";   // ε
        case 0x03B6: return "z";   // ζ
        case 0x03B7: return "h";   // η
        case 0x03B8: return "th";  // θ
        case 0x03B9: return "i";   // ι
        case 0x03BA: return "k";   // κ
        case 0x03BB: return "l";   // λ
        case 0x03BC: return "u";   // μ
        case 0x03BD: return "n";   // ν
        case 0x03BE: return "x";   // ξ
        case 0x03BF: return "o";   // ο
        case 0x03C0: return "pi";  // π
        case 0x03C1: return "r";   // ρ
        case 0x03C2: return "s";   // ς
        case 0x03C3: return "s";   // σ
        case 0x03C4: return "t";   // τ
        case 0x03C5: return "u";   // υ
        case 0x03C6: return "ph";  // φ
        case 0x03C7: return "ch";  // χ
        case 0x03C8: return "ps";  // ψ
        case 0x03C9: return "o";   // ω
        case 0x0391: return "A";   // Α
        case 0x0392: return "B";   // Β
        case 0x0393: return "G";   // Γ
        case 0x0394: return "D";   // Δ
        case 0x0395: return "E";   // Ε
        case '+': return "pl";
        case '/': return "_";
        case '-': return "_";
        case '.': return "_";
        case '?': return "unkn";
        case ',': return "_";
        case '(': return "";
        case ')': return "";
        case '[': return "";
        case ']': return "";
        case '>': return "_";
        case '<': return "_";
        case '&': return "and";
        case '|': return "or";
        case '=': return "eq";
        case '%': return "pct";
        case '@': return "at";
        case '!': return "";
        case '~': return "";
        case '`': return "";
        case '"': return "";
        case '\\': return "_";
        default: return "\xFF"; // sentinel meaning: not in translation table
    }
}

uint32_t decode_utf8(std::string_view s, std::size_t& pos) noexcept {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b1 & 0xC0) == 0x80) {
            pos += 2;
            return ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        }
    } else if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            pos += 3;
            return ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        }
    } else if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            pos += 4;
            return ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                   ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        }
    }
    ++pos;
    return 0xFFFD;
}

void append_json_double(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    if (v == 0.0) {
        out += "0";
        return;
    }
    if (std::trunc(v) == v && std::abs(v) < 1e15) {
        char buf[32];
        auto res = std::to_chars(buf, buf + sizeof(buf), static_cast<long long>(v));
        out.append(buf, res.ptr);
        return;
    }
    char buf[64];
    auto res = bng::atomizer::double_to_chars_general(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}

void append_json_str(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char hex[7];
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_json_opt_str(std::string& out, const std::optional<std::string>& v) {
    if (v.has_value()) {
        append_json_str(out, *v);
    } else {
        out += "null";
    }
}

void append_json_opt_bool(std::string& out, const std::optional<bool>& v) {
    if (v.has_value()) {
        out += (*v ? "true" : "false");
    } else {
        out += "null";
    }
}

void append_json_opt_int(std::string& out, const std::optional<int>& v) {
    if (v.has_value()) {
        out += std::to_string(*v);
    } else {
        out += "null";
    }
}

void append_json_opt_double(std::string& out, const std::optional<double>& v) {
    if (v.has_value()) {
        append_json_double(out, *v);
    } else {
        out += "null";
    }
}

void append_json_str_list(std::string& out, const std::vector<std::string>& items) {
    out.push_back('[');
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_str(out, items[i]);
    }
    out.push_back(']');
}

void append_json_annotation(std::string& out, const AnnotationInfo& a) {
    out += "{\"qualifier_type\":";
    out += std::to_string(a.qualifier_type);
    out += ",\"biological_qualifier\":";
    append_json_opt_int(out, a.biological_qualifier);
    out += ",\"model_qualifier\":";
    append_json_opt_int(out, a.model_qualifier);
    out += ",\"resources\":";
    append_json_str_list(out, a.resources);
    out += ",\"qualifier\":";
    append_json_opt_str(out, a.qualifier);
    out.push_back('}');
}

void append_json_parameter(std::string& out, const SBMLParameter& p) {
    out += "{\"id\":";
    append_json_str(out, p.id);
    out += ",\"name\":";
    append_json_str(out, p.name);
    out += ",\"value\":";
    append_json_double(out, p.value);
    out += ",\"units\":";
    append_json_str(out, p.units);
    out += ",\"constant\":";
    out += (p.constant ? "true" : "false");
    out += ",\"value_set\":";
    out += (p.value_set ? "true" : "false");
    out += ",\"scope\":";
    append_json_str(out, p.scope);
    out += ",\"metaid\":";
    append_json_opt_str(out, p.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, p.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, p.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, p.annotation_xml);
    out.push_back('}');
}

void append_json_compartment(std::string& out, const SBMLCompartment& c) {
    out += "{\"id\":";
    append_json_str(out, c.id);
    out += ",\"name\":";
    append_json_str(out, c.name);
    out += ",\"spatial_dimensions\":";
    append_json_double(out, c.spatial_dimensions);
    out += ",\"size\":";
    append_json_double(out, c.size);
    out += ",\"units\":";
    append_json_str(out, c.units);
    out += ",\"constant\":";
    out += (c.constant ? "true" : "false");
    out += ",\"outside\":";
    append_json_opt_str(out, c.outside);
    out += ",\"compartment_type\":";
    append_json_opt_str(out, c.compartment_type);
    out += ",\"is_type\":";
    out += (c.is_type ? "true" : "false");
    out += ",\"size_set\":";
    out += (c.size_set ? "true" : "false");
    out += ",\"metaid\":";
    append_json_opt_str(out, c.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, c.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, c.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, c.annotation_xml);
    out.push_back('}');
}

void append_json_species(std::string& out, const SBMLSpecies& s) {
    out += "{\"id\":";
    append_json_str(out, s.id);
    out += ",\"name\":";
    append_json_str(out, s.name);
    out += ",\"compartment\":";
    append_json_str(out, s.compartment);
    out += ",\"initial_concentration\":";
    append_json_double(out, s.initial_concentration);
    out += ",\"initial_amount\":";
    append_json_double(out, s.initial_amount);
    out += ",\"substance_units\":";
    append_json_str(out, s.substance_units);
    out += ",\"has_only_substance_units\":";
    out += (s.has_only_substance_units ? "true" : "false");
    out += ",\"boundary_condition\":";
    out += (s.boundary_condition ? "true" : "false");
    out += ",\"constant\":";
    out += (s.constant ? "true" : "false");
    out += ",\"annotations\":[";
    for (std::size_t i = 0; i < s.annotations.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_annotation(out, s.annotations[i]);
    }
    out += "],\"initial_amount_set\":";
    append_json_opt_bool(out, s.initial_amount_set);
    out += ",\"initial_concentration_set\":";
    append_json_opt_bool(out, s.initial_concentration_set);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, s.sbo_term);
    out += ",\"conversion_factor\":";
    append_json_opt_str(out, s.conversion_factor);
    out += ",\"charge\":";
    append_json_opt_double(out, s.charge);
    out += ",\"species_type\":";
    append_json_opt_str(out, s.species_type);
    out += ",\"metaid\":";
    append_json_opt_str(out, s.metaid);
    out += ",\"notes_xml\":";
    append_json_str(out, s.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, s.annotation_xml);
    out.push_back('}');
}

void append_json_species_ref(std::string& out, const SBMLSpeciesReference& r) {
    out += "{\"species\":";
    append_json_str(out, r.species);
    out += ",\"stoichiometry\":";
    append_json_double(out, r.stoichiometry);
    out += ",\"constant\":";
    out += (r.constant ? "true" : "false");
    out += ",\"id\":";
    append_json_opt_str(out, r.id);
    out += ",\"stoichiometry_set\":";
    out += (r.stoichiometry_set ? "true" : "false");
    out += ",\"variable_stoichiometry\":";
    out += (r.variable_stoichiometry ? "true" : "false");
    out += ",\"stoichiometry_math\":";
    append_json_str(out, r.stoichiometry_math);
    out += ",\"compartment_reference\":";
    append_json_opt_str(out, r.compartment_reference);
    out += ",\"multi_component_maps\":[";
    for (std::size_t i = 0; i < r.multi_component_maps.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& m = r.multi_component_maps[i];
        out += "{\"reactant\":";
        append_json_str(out, m.reactant);
        out += ",\"reactant_component\":";
        append_json_str(out, m.reactant_component);
        out += ",\"product_component\":";
        append_json_str(out, m.product_component);
        out += ",\"id\":";
        append_json_opt_str(out, m.id);
        out += ",\"name\":";
        append_json_str(out, m.name);
        out.push_back('}');
    }
    out += "]}";
}

void append_json_reaction(std::string& out, const SBMLReaction& rxn) {
    out += "{\"id\":";
    append_json_str(out, rxn.id);
    out += ",\"name\":";
    append_json_str(out, rxn.name);
    out += ",\"reversible\":";
    out += (rxn.reversible ? "true" : "false");
    out += ",\"fast\":";
    out += (rxn.fast ? "true" : "false");
    out += ",\"reactants\":[";
    for (std::size_t i = 0; i < rxn.reactants.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_species_ref(out, rxn.reactants[i]);
    }
    out += "],\"products\":[";
    for (std::size_t i = 0; i < rxn.products.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_species_ref(out, rxn.products[i]);
    }
    out += "],\"modifiers\":";
    append_json_str_list(out, rxn.modifiers);
    out += ",\"kinetic_law\":";
    if (rxn.kinetic_law.has_value()) {
        out += "{\"math\":";
        append_json_str(out, rxn.kinetic_law->math);
        out += ",\"math_ml\":";
        append_json_str(out, rxn.kinetic_law->math_ml);
        out += ",\"local_parameters\":[";
        for (std::size_t i = 0; i < rxn.kinetic_law->local_parameters.size(); ++i) {
            if (i > 0) out.push_back(',');
            append_json_parameter(out, rxn.kinetic_law->local_parameters[i]);
        }
        out += "]}";
    } else {
        out += "null";
    }
    out += ",\"compartment\":";
    append_json_opt_str(out, rxn.compartment);
    out += ",\"conversion_factor\":";
    append_json_opt_str(out, rxn.conversion_factor);
    out += ",\"multi_intra_species\":";
    out += (rxn.multi_intra_species ? "true" : "false");
    out += ",\"metaid\":";
    append_json_opt_str(out, rxn.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, rxn.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, rxn.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, rxn.annotation_xml);
    out.push_back('}');
}

void append_json_rule(std::string& out, const SBMLRule& r) {
    out += "{\"type\":";
    append_json_str(out, r.type);
    out += ",\"variable\":";
    append_json_opt_str(out, r.variable);
    out += ",\"math\":";
    append_json_str(out, r.math);
    out += ",\"math_from_empty_boolean\":";
    out += (r.math_from_empty_boolean ? "true" : "false");
    out += ",\"metaid\":";
    append_json_opt_str(out, r.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, r.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, r.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, r.annotation_xml);
    out.push_back('}');
}

void append_json_func(std::string& out, const SBMLFunctionDefinition& f) {
    out += "{\"id\":";
    append_json_str(out, f.id);
    out += ",\"name\":";
    append_json_str(out, f.name);
    out += ",\"math\":";
    append_json_str(out, f.math);
    out += ",\"arguments\":";
    append_json_str_list(out, f.arguments);
    out += ",\"metaid\":";
    append_json_opt_str(out, f.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, f.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, f.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, f.annotation_xml);
    out.push_back('}');
}

void append_json_event(std::string& out, const SBMLEvent& e) {
    out += "{\"id\":";
    append_json_str(out, e.id);
    out += ",\"name\":";
    append_json_str(out, e.name);
    out += ",\"trigger\":";
    append_json_str(out, e.trigger);
    out += ",\"delay\":";
    append_json_opt_str(out, e.delay);
    out += ",\"use_values_from_trigger_time\":";
    out += (e.use_values_from_trigger_time ? "true" : "false");
    out += ",\"assignments\":[";
    for (std::size_t i = 0; i < e.assignments.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += "{\"variable\":";
        append_json_str(out, e.assignments[i].variable);
        out += ",\"math\":";
        append_json_str(out, e.assignments[i].math);
        out.push_back('}');
    }
    out += "],\"trigger_initial_value\":";
    append_json_opt_bool(out, e.trigger_initial_value);
    out += ",\"trigger_persistent\":";
    append_json_opt_bool(out, e.trigger_persistent);
    out += ",\"priority\":";
    append_json_opt_str(out, e.priority);
    out += ",\"metaid\":";
    append_json_opt_str(out, e.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, e.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, e.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, e.annotation_xml);
    out.push_back('}');
}

void append_json_initial_assignment(std::string& out, const SBMLInitialAssignment& ia) {
    out += "{\"symbol\":";
    append_json_str(out, ia.symbol);
    out += ",\"math\":";
    append_json_str(out, ia.math);
    out += ",\"metaid\":";
    append_json_opt_str(out, ia.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, ia.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, ia.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, ia.annotation_xml);
    out.push_back('}');
}

void append_json_unit(std::string& out, const SBMLUnit& u) {
    out += "{\"kind\":";
    append_json_str(out, u.kind);
    out += ",\"scale\":";
    out += std::to_string(u.scale);
    out += ",\"exponent\":";
    append_json_double(out, u.exponent);
    out += ",\"multiplier\":";
    append_json_double(out, u.multiplier);
    out.push_back('}');
}

void append_json_warning(std::string& out, const SBMLImportWarning& w) {
    out += "{\"category\":";
    append_json_str(out, w.category);
    out += ",\"message\":";
    append_json_str(out, w.message);
    out += ",\"count\":";
    out += std::to_string(w.count);
    out += ",\"severity\":";
    append_json_str(out, w.severity);
    out.push_back('}');
}

void append_json_inference(std::string& out, const StructuralInference& inf) {
    out += "{\"species_id\":";
    append_json_str(out, inf.species_id);
    out += ",\"name\":";
    append_json_str(out, inf.name);
    out += ",\"molecules\":";
    append_json_str_list(out, inf.molecules);
    out += ",\"sites\":";
    append_json_str_list(out, inf.sites);
    out += ",\"bonds\":[";
    for (std::size_t i = 0; i < inf.bonds.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('[');
        append_json_str(out, inf.bonds[i].first);
        out.push_back(',');
        append_json_str(out, inf.bonds[i].second);
        out.push_back(']');
    }
    out += "],\"states\":{";
    bool first = true;
    for (const auto& [k, v] : inf.states) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_str(out, v);
    }
    out += "},\"confidence\":";
    append_json_str(out, inf.confidence);
    out += ",\"reason\":";
    append_json_str(out, inf.reason);
    out += ",\"alternatives\":[";
    for (std::size_t i = 0; i < inf.alternatives.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& alt = inf.alternatives[i];
        if (!alt.raw_json.empty()) {
            out += alt.raw_json;
        } else {
            out += "{\"reaction_id\":";
            append_json_str(out, alt.reaction_id);
            out += ",\"partner\":";
            append_json_str(out, alt.partner);
            out += ",\"classification\":";
            append_json_str(out, alt.classification);
            out += ",\"reason\":";
            append_json_str(out, alt.reason);
            out += ",\"pattern\":";
            append_json_str(out, alt.pattern);
            out += ",\"score\":";
            append_json_double(out, alt.score);
            out.push_back('}');
        }
    }
    out += "],\"is_elemental\":";
    out += (inf.is_elemental ? "true" : "false");
    out.push_back('}');
}

} // namespace

bool SBMLModel::has_lossy_warnings() const {
    for (const auto& w : import_warnings) {
        if (w.severity == "dropped" || w.severity == "approximated") {
            return true;
        }
    }
    return false;
}

namespace {

constexpr std::array<std::string_view, 180> kBnglLexerKeywords = {
    "Arrhenius", "Counter", "DeleteMolecules", "FunctionProduct", "Hill", "MM", "MoveConnected", "Sat",
    "TFUN", "TextReaction", "TextSpecies", "TotalRate", "_e", "_pi", "abs", "acos",
    "acosh", "actions", "addConcentration", "argfile", "asin", "asinh", "atan", "atanh",
    "atol", "atomize", "avg", "background", "bdf", "begin", "bifurcate", "binary_output",
    "blocks", "check_iso", "collapse", "compartments", "complex", "continue", "cos", "cosh",
    "end", "energy", "equil", "evaluate_expressions", "exclude_products", "exclude_reactants", "execute", "exp",
    "exponentiale", "false", "file", "format", "functions", "generate_hybrid_model", "get_final_state", "gml",
    "groups", "if", "include_model", "include_network", "include_products", "include_reactants", "ln", "log10",
    "log2", "log_scale", "max", "maxOrder", "max_agg", "max_conv_fails", "max_err_test_fails", "max_iter",
    "max_num_steps", "max_sim_steps", "max_step", "max_stoich", "method", "min", "model", "molecular",
    "molecule_types", "molecules", "mratio", "n_output_steps", "n_scan_pts", "netfile", "nf", "nocslf",
    "notf", "observables", "ode", "opts", "output_step_interval", "overwrite", "par_max", "par_min",
    "param", "parameter", "parameter_scan", "parameters", "patterns", "pi", "pla", "pla_config",
    "pla_output", "population", "prefix", "pretty_formatting", "print_CDAT", "print_end", "print_functions", "print_iter",
    "print_net", "print_on_stop", "priority", "quit", "reaction", "reaction_rules", "readFile", "resetConcentrations",
    "resetParameters", "reset_conc", "rint", "rtol", "rules", "safe", "sample_times", "saveConcentrations",
    "saveParameters", "save_progress", "seed", "setConcentration", "setModelName", "setOption", "setParameter", "setVolume",
    "simulate", "simulate_nf", "simulate_ode", "simulate_pla", "simulate_psa", "simulate_rm", "sin", "sinh",
    "skip_actions", "sparse", "species", "sqrt", "ssa", "stats", "steady_state", "stiff",
    "stop_if", "substanceUnits", "suffix", "sum", "t", "t_end", "t_start", "tan",
    "tanh", "time", "true", "type", "types", "utl", "verbose", "version",
    "visu" "alize", "writeFile", "writeLatex", "writeMDL", "writeMexfile", "writeMfile", "writeModel", "writeNetwork",
    "writeSBML", "writeSSC", "writeSSCcfg", "writeXML",
};

constexpr std::size_t kMaxBnglLexerKeywordLen = []() constexpr {
    std::size_t max_len = 0;
    for (std::string_view kw : kBnglLexerKeywords) {
        if (kw.size() > max_len) max_len = kw.size();
    }
    return max_len;
}();

struct KeywordRange {
    uint8_t begin = 0;
    uint8_t end = 0;
};

constexpr std::array<KeywordRange, 128> kBnglKeywordRanges = []() constexpr {
    std::array<KeywordRange, 128> ranges{};
    for (std::size_t i = 0; i < kBnglLexerKeywords.size(); ++i) {
        const unsigned char c0 = static_cast<unsigned char>(kBnglLexerKeywords[i][0]);
        if (c0 < 128) {
            if (ranges[c0].end == 0) {
                ranges[c0].begin = static_cast<uint8_t>(i);
            }
            ranges[c0].end = static_cast<uint8_t>(i + 1);
        }
    }
    return ranges;
}();

static_assert([]() constexpr {
    for (std::size_t i = 1; i < kBnglLexerKeywords.size(); ++i) {
        if (!(kBnglLexerKeywords[i - 1] < kBnglLexerKeywords[i])) return false;
    }
    return true;
}(), "kBnglLexerKeywords must remain strictly ASCII-sorted");

} // namespace

const std::set<std::string>& bngl_lexer_keywords() {
    static const std::set<std::string> kKeywords = []() {
        std::set<std::string> out;
        for (std::string_view kw : kBnglLexerKeywords) {
            out.emplace(kw);
        }
        return out;
    }();
    return kKeywords;
}

bool is_bngl_lexer_keyword(std::string_view token) {
    if (token.empty() || token.size() > kMaxBnglLexerKeywordLen) {
        return false;
    }
    const unsigned char c0 = static_cast<unsigned char>(token[0]);
    if (c0 >= 128) {
        return false;
    }
    const KeywordRange r = kBnglKeywordRanges[c0];
    if (r.begin == r.end) {
        return false;
    }
    return std::binary_search(kBnglLexerKeywords.begin() + r.begin,
                              kBnglLexerKeywords.begin() + r.end,
                              token);
}

std::string standardize_name(std::string_view value) {
    if (!value.empty()) {
        const unsigned char first = static_cast<unsigned char>(value[0]);
        if ((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z') || first == '_') {
            bool allSimple = true;
            for (std::size_t i = 1; i < value.size(); ++i) {
                if (!is_ascii_alnum_or_underscore(static_cast<unsigned char>(value[i]))) {
                    allSimple = false;
                    break;
                }
            }
            if (allSimple) {
                if (is_bngl_lexer_keyword(value)) {
                    std::string out;
                    out.reserve(value.size() + 3);
                    out.append(value.data(), value.size());
                    out.append("_id", 3);
                    return out;
                }
                return std::string(value);
            }
        }
    }
    std::string result;
    result.reserve(value.size() + 8);
    std::size_t pos = 0;
    while (pos < value.size()) {
        uint32_t cp = decode_utf8(value, pos);
        std::string_view mapped = sbml_char_translation(cp);
        if (mapped.size() == 1 && mapped[0] == '\xFF') {
            if (cp < 128 && is_ascii_alnum_or_underscore(static_cast<unsigned char>(cp))) {
                result.push_back(static_cast<char>(cp));
            } else {
                result.push_back('_');
            }
        } else {
            for (unsigned char c : mapped) {
                if (is_ascii_alnum_or_underscore(c)) {
                    result.push_back(static_cast<char>(c));
                } else {
                    result.push_back('_');
                }
            }
        }
    }
    if (result.empty()) {
        result = "unnamed";
    }
    if (result[0] >= '0' && result[0] <= '9') {
        result.insert(result.begin(), '_');
    }
    if (is_bngl_lexer_keyword(result)) {
        result += "_id";
    }
    return result;
}

bool is_ghost_empty_set(std::string_view species_id, const SBMLModel* model) {
    if (species_id.empty()) {
        return true;
    }
    if (species_id != "EmptySet") {
        return false;
    }
    if (model != nullptr && model->species.contains(std::string(species_id))) {
        return false;
    }
    return true;
}

const NamingConventions& default_naming_conventions_ref() {
    static const NamingConventions kDefault = []() {
        static constexpr const char* kModList[] = {
            "Phosphorylation", "Double-Phosphorylation", "Triple-Phosphorylation",
            "Dephosphorylation", "Ubiquitination", "Deubiquitination",
            "Acetylation", "Deacetylation", "Methylation", "Demethylation",
            "Activation", "Inactivation", "Binding", "Unbinding",
            "Localization", "Translocation", "Dimerization", "Trimerization",
            "Oligomerization", "Cleavage", "Synthesis", "Degradation",
        };
        static constexpr const char* kReactionSite[] = {
            "phospho", "phos", "p", "ub", "ubiq", "ac", "acet",
            "me", "methyl", "act", "active", "inact", "inactive",
        };
        static constexpr const char* kReactionState[] = {
            "P", "PP", "PPP", "U", "UU", "Ac", "Me", "MeMe", "A", "I", "0", "1",
        };
        static constexpr struct { int rsi; int rst; } kDefs[] = {
            {0, 0}, {0, 1}, {1, 2},
        };
        // Each entry encodes "+ c1", "+ c2", ... as compact ASCII characters in `chars`.
        static constexpr struct { const char* chars; const char* mod; } kPatterns[] = {
            {"p", "Phosphorylation"},
            {"P", "Phosphorylation"},
            {"_p", "Phosphorylation"},
            {"_P", "Phosphorylation"},
            {"phos", "Phosphorylation"},
            {"phospho", "Phosphorylation"},
            {"pp", "Double-Phosphorylation"},
            {"PP", "Double-Phosphorylation"},
            {"_PP", "Double-Phosphorylation"},
            {"PP_", "Double-Phosphorylation"},
            {"_pp", "Double-Phosphorylation"},
            {"ppp", "Triple-Phosphorylation"},
            {"PPP", "Triple-Phosphorylation"},
            {"ub", "Ubiquitination"},
            {"Ub", "Ubiquitination"},
            {"_ub", "Ubiquitination"},
            {"_Ub", "Ubiquitination"},
            {"ubiq", "Ubiquitination"},
            {"ac", "Acetylation"},
            {"Ac", "Acetylation"},
            {"_ac", "Acetylation"},
            {"acet", "Acetylation"},
            {"me", "Methylation"},
            {"Me", "Methylation"},
            {"_me", "Methylation"},
            {"meth", "Methylation"},
            {"a", "Activation"},
            {"A", "Activation"},
            {"*", "Activation"},
            {"_a", "Activation"},
            {"_A", "Activation"},
            {"_act", "Activation"},
            {"active", "Activation"},
            {"i", "Inactivation"},
            {"I", "Inactivation"},
            {"_i", "Inactivation"},
            {"_I", "Inactivation"},
            {"inact", "Inactivation"},
            {"_", "Binding"},
            {"_bound", "Binding"},
            {"_cyt", "Localization"},
            {"_nuc", "Localization"},
            {"_mem", "Localization"},
            {"_pm", "Localization"},
            {"_er", "Localization"},
            {"2", "Dimerization"},
            {"_dim", "Dimerization"},
            {"_dimer", "Dimerization"},
            {"3", "Trimerization"},
            {"_trim", "Trimerization"},
        };

        NamingConventions nc;
        nc.modification_list.reserve(std::size(kModList));
        for (const char* s : kModList) nc.modification_list.emplace_back(s);
        nc.reaction_site.reserve(std::size(kReactionSite));
        for (const char* s : kReactionSite) nc.reaction_site.emplace_back(s);
        nc.reaction_state.reserve(std::size(kReactionState));
        for (const char* s : kReactionState) nc.reaction_state.emplace_back(s);
        nc.definitions.reserve(std::size(kDefs));
        for (const auto& d : kDefs) {
            std::map<std::string, int> entry;
            entry.emplace("rsi", d.rsi);
            entry.emplace("rst", d.rst);
            nc.definitions.push_back(std::move(entry));
        }
        nc.patterns.reserve(std::size(kPatterns));
        for (const auto& p : kPatterns) {
            std::vector<std::string> toks;
            for (const char* c = p.chars; *c != '\0'; ++c) {
                char buf[3] = {'+', ' ', *c};
                toks.emplace_back(buf, 3);
            }
            nc.patterns.emplace_back(std::move(toks), p.mod);
        }
        return nc;
    }();
    return kDefault;
}

NamingConventions default_naming_conventions() {
    return default_naming_conventions_ref();
}

AtomizerOptions default_atomizer_options() {
    AtomizerOptions opts;
    opts.naming_conventions = default_naming_conventions();
    return opts;
}

AtomizeSpeciesOptions default_atomize_species_options() {
    AtomizeSpeciesOptions opts;
    opts.naming_conventions = default_naming_conventions();
    return opts;
}

std::string json_escape(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 8);
    append_json_str(out, value);
    return out;
}

std::string to_json(const SBMLImportWarning& warning) {
    std::string out;
    append_json_warning(out, warning);
    return out;
}

std::string to_json(const SBMLModel& model) {
    std::string out;
    out.reserve(4096);
    out += "{\"id\":";
    append_json_str(out, model.id);
    out += ",\"name\":";
    append_json_str(out, model.name);

    out += ",\"compartments\":{";
    bool first = true;
    for (const auto& [k, c] : model.compartments) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_compartment(out, c);
    }

    out += "},\"species\":{";
    first = true;
    for (const auto& [k, s] : model.species) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_species(out, s);
    }

    out += "},\"parameters\":{";
    first = true;
    for (const auto& [k, p] : model.parameters) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_parameter(out, p);
    }

    out += "},\"reactions\":{";
    first = true;
    for (const auto& [k, rxn] : model.reactions) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_reaction(out, rxn);
    }

    out += "},\"rules\":[";
    for (std::size_t i = 0; i < model.rules.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_rule(out, model.rules[i]);
    }

    out += "],\"function_definitions\":{";
    first = true;
    for (const auto& [k, f] : model.function_definitions) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_func(out, f);
    }

    out += "},\"events\":[";
    for (std::size_t i = 0; i < model.events.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_event(out, model.events[i]);
    }

    out += "],\"initial_assignments\":[";
    for (std::size_t i = 0; i < model.initial_assignments.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_initial_assignment(out, model.initial_assignments[i]);
    }

    out += "],\"species_by_compartment\":{";
    first = true;
    for (const auto& [k, list] : model.species_by_compartment) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_str_list(out, list);
    }

    out += "},\"unit_definitions\":{";
    first = true;
    for (const auto& [k, units] : model.unit_definitions) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out += ":[";
        for (std::size_t i = 0; i < units.size(); ++i) {
            if (i > 0) out.push_back(',');
            append_json_unit(out, units[i]);
        }
        out.push_back(']');
    }

    out += "},\"level\":";
    append_json_opt_int(out, model.level);
    out += ",\"version\":";
    append_json_opt_int(out, model.version);
    out += ",\"substance_units\":";
    append_json_str(out, model.substance_units);
    out += ",\"time_units\":";
    append_json_str(out, model.time_units);
    out += ",\"volume_units\":";
    append_json_str(out, model.volume_units);
    out += ",\"area_units\":";
    append_json_str(out, model.area_units);
    out += ",\"length_units\":";
    append_json_str(out, model.length_units);
    out += ",\"extent_units\":";
    append_json_str(out, model.extent_units);
    out += ",\"conversion_factor\":";
    append_json_opt_str(out, model.conversion_factor);
    out += ",\"constraint_count\":";
    out += std::to_string(model.constraint_count);
    out += ",\"metaid\":";
    append_json_opt_str(out, model.metaid);
    out += ",\"sbo_term\":";
    append_json_opt_str(out, model.sbo_term);
    out += ",\"notes_xml\":";
    append_json_str(out, model.notes_xml);
    out += ",\"annotation_xml\":";
    append_json_str(out, model.annotation_xml);
    out += ",\"source_metadata_payload\":";
    append_json_str(out, model.source_metadata_payload);
    out += ",\"package_metadata\":";
    out += model.package_metadata_json.empty() ? "{}" : model.package_metadata_json;

    out += ",\"declared_packages\":{";
    first = true;
    for (const auto& [k, v] : model.declared_packages) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_str(out, v);
    }

    out += "},\"package_required\":{";
    first = true;
    for (const auto& [k, v] : model.package_required) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        out += (v ? "true" : "false");
    }

    out += "},\"package_counts\":{";
    first = true;
    for (const auto& [k, v] : model.package_counts) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        out += std::to_string(v);
    }

    out += "},\"multi_molecule_types\":";
    append_json_str_list(out, model.multi_molecule_types);
    out += ",\"multi_complex_patterns\":";
    append_json_str_list(out, model.multi_complex_patterns);
    out += ",\"multi_seed_patterns\":";
    append_json_str_list(out, model.multi_seed_patterns);

    out += ",\"multi_species_patterns\":{";
    first = true;
    for (const auto& [k, v] : model.multi_species_patterns) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_str(out, v);
    }

    out += "},\"multi_numeric_values\":{";
    first = true;
    for (const auto& [k, v] : model.multi_numeric_values) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_str(out, v);
    }

    out += "},\"multi_executable\":";
    out += (model.multi_executable ? "true" : "false");

    out += ",\"reaction_rate_functions\":{";
    first = true;
    for (const auto& [k, v] : model.reaction_rate_functions) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_str(out, v);
    }

    out += "},\"import_warnings\":[";
    for (std::size_t i = 0; i < model.import_warnings.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_warning(out, model.import_warnings[i]);
    }
    out += "]}";
    return out;
}

std::string to_json(const SpeciesCompositionTable& sct) {
    std::string out = "{\"entries\":{";
    bool first = true;
    for (const auto& [k, e] : sct.entries) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out += ":{\"structure\":";
        append_json_str(out, e.structure);
        out += ",\"components\":";
        append_json_str_list(out, e.components);
        out += ",\"sbml_id\":";
        append_json_str(out, e.sbml_id);
        out += ",\"is_elemental\":";
        out += (e.is_elemental ? "true" : "false");
        out += ",\"modifications\":{";
        bool mf = true;
        for (const auto& [mk, mv] : e.modifications) {
            if (!mf) out.push_back(',');
            mf = false;
            append_json_str(out, mk);
            out.push_back(':');
            append_json_str(out, mv);
        }
        out += "},\"weight\":";
        out += std::to_string(e.weight);
        out += ",\"bonds\":[";
        for (std::size_t i = 0; i < e.bonds.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.push_back('[');
            append_json_str(out, e.bonds[i].first);
            out.push_back(',');
            append_json_str(out, e.bonds[i].second);
            out.push_back(']');
        }
        out += "],\"inference\":";
        if (e.inference.has_value()) {
            append_json_inference(out, *e.inference);
        } else {
            out += "null";
        }
        out.push_back('}');
    }
    out += "},\"dependencies\":{";
    first = true;
    for (const auto& [k, deps] : sct.dependencies) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out += ":[";
        bool df = true;
        for (const auto& d : deps) {
            if (!df) out.push_back(',');
            df = false;
            append_json_str(out, d);
        }
        out.push_back(']');
    }
    out += "},\"reverse_dependencies\":{";
    first = true;
    for (const auto& [k, deps] : sct.reverse_dependencies) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out += ":[";
        bool df = true;
        for (const auto& d : deps) {
            if (!df) out.push_back(',');
            df = false;
            append_json_str(out, d);
        }
        out.push_back(']');
    }
    out += "},\"sorted_species\":";
    append_json_str_list(out, sct.sorted_species);
    out += ",\"weights\":[";
    for (std::size_t i = 0; i < sct.weights.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('[');
        append_json_str(out, sct.weights[i].first);
        out.push_back(',');
        out += std::to_string(sct.weights[i].second);
        out.push_back(']');
    }
    out += "],\"inferences\":{";
    first = true;
    for (const auto& [k, inf] : sct.inferences) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        append_json_inference(out, inf);
    }
    out += "}}";
    return out;
}

std::string to_json(const StructuralInferenceReport& report) {
    std::string out = "{\"species\":{";
    bool first = true;
    for (const auto& [k, sp] : report.species) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out += ":{\"species\":";
        append_json_str(out, sp.species);
        out += ",\"name\":";
        append_json_str(out, sp.name);
        out += ",\"molecules\":";
        append_json_str_list(out, sp.molecules);
        out += ",\"sites\":";
        append_json_str_list(out, sp.sites);
        out += ",\"bonds\":[";
        for (std::size_t i = 0; i < sp.bonds.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.push_back('[');
            append_json_str(out, sp.bonds[i].first);
            out.push_back(',');
            append_json_str(out, sp.bonds[i].second);
            out.push_back(']');
        }
        out += "],\"states\":{";
        bool sf = true;
        for (const auto& [sk, sv] : sp.states) {
            if (!sf) out.push_back(',');
            sf = false;
            append_json_str(out, sk);
            out.push_back(':');
            append_json_str(out, sv);
        }
        out += "},\"confidence\":";
        append_json_str(out, sp.confidence);
        out += ",\"reason\":";
        append_json_str(out, sp.reason);
        out += ",\"alternatives\":[";
        for (std::size_t i = 0; i < sp.alternatives.size(); ++i) {
            if (i > 0) out.push_back(',');
            const auto& alt = sp.alternatives[i];
            if (!alt.raw_json.empty()) {
                out += alt.raw_json;
            } else {
                out += "{\"reaction_id\":";
                append_json_str(out, alt.reaction_id);
                out += ",\"partner\":";
                append_json_str(out, alt.partner);
                out += ",\"classification\":";
                append_json_str(out, alt.classification);
                out += ",\"reason\":";
                append_json_str(out, alt.reason);
                out += ",\"pattern\":";
                append_json_str(out, alt.pattern);
                out += ",\"score\":";
                append_json_double(out, alt.score);
                out.push_back('}');
            }
        }
        out += "]}";
    }
    out += "},\"summary\":{\"species_total\":";
    out += std::to_string(report.summary.species_total);
    out += ",\"structural_species\":";
    out += std::to_string(report.summary.structural_species);
    out += ",\"elemental_species\":";
    out += std::to_string(report.summary.elemental_species);
    out += ",\"confidence\":{";
    first = true;
    for (const auto& [k, v] : report.summary.confidence) {
        if (!first) out.push_back(',');
        first = false;
        append_json_str(out, k);
        out.push_back(':');
        out += std::to_string(v);
    }
    out += "},\"uncertain_species\":";
    append_json_str_list(out, report.summary.uncertain_species);
    out += "}}";
    return out;
}

std::string to_json(const ArchiveMetadata& metadata) {
    std::string out = "{\"member\":";
    append_json_str(out, metadata.member);
    out += ",\"candidates\":";
    append_json_str_list(out, metadata.candidates);
    out += ",\"manifest_member\":";
    append_json_opt_str(out, metadata.manifest_member);
    out += ",\"manifest_entries\":[";
    for (std::size_t i = 0; i < metadata.manifest_entries.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        bool first = true;
        for (const auto& [k, v] : metadata.manifest_entries[i]) {
            if (!first) out.push_back(',');
            first = false;
            append_json_str(out, k);
            out.push_back(':');
            append_json_str(out, v);
        }
        out.push_back('}');
    }
    out += "],\"warnings\":";
    append_json_str_list(out, metadata.warnings);
    out.push_back('}');
    return out;
}

std::string to_json(const AtomizerResult& result) {
    std::string out = "{\"success\":";
    out += (result.success ? "true" : "false");
    out += ",\"bngl\":";
    append_json_str(out, result.bngl);
    out += ",\"error\":";
    append_json_str(out, result.error);
    out += ",\"observable_map\":{";
    for (std::size_t i = 0; i < result.observable_map.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_str(out, result.observable_map[i].first);
        out.push_back(':');
        append_json_str(out, result.observable_map[i].second);
    }
    out += "},\"reaction_rate_functions\":{";
    for (std::size_t i = 0; i < result.reaction_rate_functions.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_str(out, result.reaction_rate_functions[i].first);
        out.push_back(':');
        append_json_str(out, result.reaction_rate_functions[i].second);
    }
    out += "},\"import_warnings\":[";
    for (std::size_t i = 0; i < result.import_warnings.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_json_warning(out, result.import_warnings[i]);
    }
    out += "],\"log\":";
    append_json_str_list(out, result.log);
    out += ",\"unsupported_packages\":";
    append_json_str_list(out, result.unsupported_packages);
    out += ",\"has_lossy_warnings\":";
    out += (result.has_lossy_warnings ? "true" : "false");
    out += ",\"requires_ida\":";
    out += (result.requires_ida ? "true" : "false");
    out += ",\"algebraic_rules\":[";
    for (std::size_t i = 0; i < result.algebraic_rules.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('[');
        append_json_str(out, result.algebraic_rules[i].first);
        out.push_back(',');
        append_json_str(out, result.algebraic_rules[i].second);
        out.push_back(']');
    }
    out += "],\"fast_equilibrium_rules\":[";
    for (std::size_t i = 0; i < result.fast_equilibrium_rules.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('[');
        append_json_str(out, result.fast_equilibrium_rules[i].first);
        out.push_back(',');
        append_json_str(out, result.fast_equilibrium_rules[i].second);
        out.push_back(']');
    }
    out += "],\"source_metadata_payload\":";
    append_json_str(out, result.source_metadata_payload);
    out += ",\"package_metadata\":";
    out += result.package_metadata_json.empty() ? "{}" : result.package_metadata_json;
    out += ",\"model\":";
    if (result.model.has_value()) {
        out += to_json(*result.model);
    } else {
        out += "null";
    }
    out += ",\"sct\":";
    if (result.sct.has_value()) {
        out += to_json(*result.sct);
    } else {
        out += "null";
    }
    out += ",\"structural_inference\":";
    if (result.structural_inference.has_value()) {
        out += to_json(*result.structural_inference);
    } else {
        out += "null";
    }
    out += ",\"archive_metadata\":";
    if (result.archive_metadata.has_value()) {
        out += to_json(*result.archive_metadata);
    } else {
        out += "null";
    }
    out.push_back('}');
    return out;
}

} // namespace bng::atomizer
