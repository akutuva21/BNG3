#include "nfnext/cache.hpp"
#include "nfnext/nfir.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <type_traits>

namespace nfnext {
namespace {

constexpr char kMagic[8] = {'N','F','I','R','B','I','N','1'};

template<class T>
void writePod(std::ostream& out, const T& value) {
    static_assert(std::is_trivially_copyable<T>::value, "POD required");
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!out) throw std::runtime_error("NFIR cache write failed");
}

template<class T>
T readPod(std::istream& in) {
    static_assert(std::is_trivially_copyable<T>::value, "POD required");
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("NFIR cache truncated");
    return value;
}

void writeString(std::ostream& out, const std::string& s) {
    const std::uint64_t n = s.size(); writePod(out, n); out.write(s.data(), static_cast<std::streamsize>(n));
    if (!out) throw std::runtime_error("NFIR cache write failed");
}

std::string readString(std::istream& in) {
    const std::uint64_t n = readPod<std::uint64_t>(in);
    if (n > (1ULL << 31)) throw std::runtime_error("NFIR cache invalid string length");
    if (n == 0) return {};
    std::string s(static_cast<std::size_t>(n), '\0');
    in.read(s.data(), static_cast<std::streamsize>(n));
    if (!in) throw std::runtime_error("NFIR cache truncated");
    return s;
}

void writePredicate(std::ostream& out, const PredicateIR& p) {
    writePod(out, static_cast<std::uint8_t>(p.kind)); writePod(out, p.molecule_type);
    writePod(out, p.node); writePod(out, p.site); writePod(out, p.value); writePod(out, p.aux);
    writePod(out, static_cast<std::uint64_t>(p.state_set.size()));
    for (const auto state : p.state_set) writePod(out, state);
}

PredicateIR readPredicate(std::istream& in) {
    PredicateIR p; p.kind = static_cast<PredicateKind>(readPod<std::uint8_t>(in));
    p.molecule_type = readPod<TypeId>(in); p.node = readPod<PatternNodeId>(in);
    p.site = readPod<std::uint16_t>(in);
    p.value = readPod<std::int32_t>(in); p.aux = readPod<std::int32_t>(in);
    const auto nstates = readPod<std::uint64_t>(in);
    if (nstates > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid state-set length");
    p.state_set.reserve(static_cast<std::size_t>(nstates));
    for (std::uint64_t i = 0; i < nstates; ++i) p.state_set.push_back(readPod<std::int32_t>(in));
    return p;
}

void writeRateLaw(std::ostream& out, const RateLawIR& rate_law) {
    writePod(out, static_cast<std::uint8_t>(rate_law.kind));
    writeString(out, rate_law.expression);
}

RateLawIR readRateLaw(std::istream& in) {
    RateLawIR rate_law;
    rate_law.kind = static_cast<RateLawKind>(readPod<std::uint8_t>(in));
    rate_law.expression = readString(in);
    return rate_law;
}

template<class T, class Writer>
void writeVector(std::ostream& out, const std::vector<T>& v, Writer writer);

template<class T, class Reader>
std::vector<T> readVector(std::istream& in, Reader reader);

void writePattern(std::ostream& out, const PatternIR& pattern) {
    writePod(out, static_cast<std::uint64_t>(pattern.nodes.size()));
    for (const auto& node : pattern.nodes) {
        writePod(out, node.molecule_type);
        writePod(out, static_cast<std::uint8_t>(node.compartment.has_value() ? 1 : 0));
        if (node.compartment.has_value()) writePod(out, *node.compartment);
        writePod(out, static_cast<std::uint64_t>(node.constraints.size()));
        for (const auto& constraint : node.constraints) {
            writePod(out, static_cast<std::uint8_t>(constraint.kind));
            writePod(out, constraint.site);
            writePod(out, constraint.state);
            writePod(out, static_cast<std::uint64_t>(constraint.states.size()));
            for (const auto state : constraint.states) writePod(out, state);
        }
    }
    writePod(out, static_cast<std::uint64_t>(pattern.bonds.size()));
    for (const auto& bond : pattern.bonds) {
        writePod(out, static_cast<std::uint64_t>(bond.first));
        writePod(out, bond.first_site);
        writePod(out, static_cast<std::uint64_t>(bond.second));
        writePod(out, bond.second_site);
    }
    writePod(out, static_cast<std::uint64_t>(pattern.molecularity.size()));
    for (const auto& constraint : pattern.molecularity) {
        writePod(out, static_cast<std::uint8_t>(constraint.kind));
        writePod(out, constraint.left);
        writePod(out, constraint.right);
    }
    auto writePairVector = [&out](const auto& pairs) {
        writePod(out, static_cast<std::uint64_t>(pairs.size()));
        for (const auto& pair : pairs) {
            writePod(out, static_cast<std::uint64_t>(pair.first));
            writePod(out, static_cast<std::uint64_t>(pair.second));
        }
    };
    writePairVector(pattern.aliases);
    writePairVector(pattern.connected_to);
    writePod(out, static_cast<std::uint64_t>(pattern.interchangeable.size()));
    for (const auto& group : pattern.interchangeable) {
        writePod(out, static_cast<std::uint64_t>(group.size()));
        for (const auto node : group) writePod(out, static_cast<std::uint64_t>(node));
    }
}

PatternIR readPattern(std::istream& in) {
    PatternIR pattern;
    const auto nnodes = readPod<std::uint64_t>(in);
    if (nnodes > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid pattern-node length");
    pattern.nodes.reserve(static_cast<std::size_t>(nnodes));
    for (std::uint64_t i = 0; i < nnodes; ++i) {
        PatternIR::Node node;
        node.molecule_type = readPod<TypeId>(in);
        if (readPod<std::uint8_t>(in) != 0) node.compartment = readPod<CompartmentId>(in);
        const auto nconstraints = readPod<std::uint64_t>(in);
        if (nconstraints > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid constraint length");
        node.constraints.reserve(static_cast<std::size_t>(nconstraints));
        for (std::uint64_t j = 0; j < nconstraints; ++j) {
            PatternIR::SiteConstraint constraint;
            constraint.kind = static_cast<PatternIR::SiteConstraintKind>(readPod<std::uint8_t>(in));
            constraint.site = readPod<std::uint32_t>(in);
            constraint.state = readPod<std::int32_t>(in);
            const auto nstates = readPod<std::uint64_t>(in);
            if (nstates > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid state-set length");
            constraint.states.reserve(static_cast<std::size_t>(nstates));
            for (std::uint64_t k = 0; k < nstates; ++k)
                constraint.states.push_back(readPod<std::int32_t>(in));
            node.constraints.push_back(std::move(constraint));
        }
        pattern.nodes.push_back(std::move(node));
    }
    const auto nbonds = readPod<std::uint64_t>(in);
    if (nbonds > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid bond length");
    pattern.bonds.reserve(static_cast<std::size_t>(nbonds));
    for (std::uint64_t i = 0; i < nbonds; ++i) {
        PatternIR::Bond bond;
        bond.first = static_cast<std::size_t>(readPod<std::uint64_t>(in));
        bond.first_site = readPod<std::uint32_t>(in);
        bond.second = static_cast<std::size_t>(readPod<std::uint64_t>(in));
        bond.second_site = readPod<std::uint32_t>(in);
        pattern.bonds.push_back(bond);
    }
    const auto nmolecularity = readPod<std::uint64_t>(in);
    if (nmolecularity > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid molecularity length");
    pattern.molecularity.reserve(static_cast<std::size_t>(nmolecularity));
    for (std::uint64_t i = 0; i < nmolecularity; ++i) {
        MolecularityConstraint constraint;
        constraint.kind = static_cast<MolecularityKind>(readPod<std::uint8_t>(in));
        constraint.left = readPod<std::uint16_t>(in);
        constraint.right = readPod<std::uint16_t>(in);
        pattern.molecularity.push_back(constraint);
    }
    auto readPairVector = [&in](auto& pairs, const char* label) {
        const auto n = readPod<std::uint64_t>(in);
        if (n > (1ULL << 30)) throw std::runtime_error(std::string("NFIR cache invalid ") + label + " length");
        pairs.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i) {
            const auto first = readPod<std::uint64_t>(in);
            const auto second = readPod<std::uint64_t>(in);
            pairs.emplace_back(static_cast<std::size_t>(first), static_cast<std::size_t>(second));
        }
    };
    readPairVector(pattern.aliases, "alias");
    readPairVector(pattern.connected_to, "connected-to");
    const auto ngroups = readPod<std::uint64_t>(in);
    if (ngroups > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid interchangeable-group length");
    pattern.interchangeable.reserve(static_cast<std::size_t>(ngroups));
    for (std::uint64_t i = 0; i < ngroups; ++i) {
        const auto n = readPod<std::uint64_t>(in);
        if (n > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid interchangeable-group size");
        auto& group = pattern.interchangeable.emplace_back();
        group.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t j = 0; j < n; ++j)
            group.push_back(static_cast<std::size_t>(readPod<std::uint64_t>(in)));
    }
    return pattern;
}

void writeAction(std::ostream& out, const ActionIR& a) {
    writePod(out, static_cast<std::uint8_t>(a.kind)); writePod(out, a.molecule_type);
    writePod(out, a.site); writePod(out, a.value); writePod(out, a.aux);
    writePod(out, a.target_node); writePod(out, a.partner_node); writePod(out, a.partner_site);
}

ActionIR readAction(std::istream& in) {
    ActionIR a; a.kind = static_cast<ActionKind>(readPod<std::uint8_t>(in));
    a.molecule_type = readPod<TypeId>(in); a.site = readPod<std::uint16_t>(in);
    a.value = readPod<std::int32_t>(in); a.aux = readPod<std::int32_t>(in);
    a.target_node = readPod<PatternNodeId>(in); a.partner_node = readPod<PatternNodeId>(in);
    a.partner_site = readPod<std::uint16_t>(in); return a;
}

template<class T, class Writer>
void writeVector(std::ostream& out, const std::vector<T>& v, Writer writer) {
    writePod(out, static_cast<std::uint64_t>(v.size())); for (const auto& x : v) writer(out, x);
}

template<class T, class Reader>
std::vector<T> readVector(std::istream& in, Reader reader) {
    const std::uint64_t n = readPod<std::uint64_t>(in);
    if (n > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid vector length");
    std::vector<T> v; v.reserve(static_cast<std::size_t>(n));
    for (std::uint64_t i = 0; i < n; ++i) v.push_back(reader(in)); return v;
}

} // namespace

void ModelCache::save(const ModelIR& model, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open NFIR cache for writing");
    out.write(kMagic, sizeof(kMagic)); writePod(out, ModelIR::kFormatVersion);
    writeString(out, model.model_name); writePod(out, model.lattice_length);
    writePod(out, static_cast<std::uint8_t>(model.preferred_backend));

    writePod(out, static_cast<std::uint64_t>(model.molecule_types.size()));
    for (const auto& mt : model.molecule_types) {
        writePod(out, mt.id); writeString(out, mt.name); writePod(out, static_cast<std::uint64_t>(mt.sites.size()));
        for (const auto& site : mt.sites) {
            writeString(out, site.name); writePod(out, static_cast<std::uint64_t>(site.states.size()));
            for (const auto& state : site.states) writeString(out, state);
        }
    }

    writePod(out, static_cast<std::uint64_t>(model.rule_families.size()));
    for (const auto& f : model.rule_families) {
        writePod(out, f.id); writeString(out, f.name); writePod(out, f.begin_index); writePod(out, f.end_index);
        writePod(out, f.default_rate); writePod(out, static_cast<std::uint8_t>(f.coordinate_parameterized ? 1 : 0));
        writeRateLaw(out, f.rate_law);
        writeVector<double>(out, f.indexed_rates, [](std::ostream& o, double x){ writePod(o, x); });
        writeVector<PredicateIR>(out, f.predicates, writePredicate);
        writeVector<ActionIR>(out, f.actions, writeAction);
        writePattern(out, f.pattern);
        writeVector<RuleId>(out, f.source_rules, [](std::ostream& o, RuleId x){ writePod(o, x); });
        writePod(out, static_cast<std::uint8_t>(f.match_once ? 1 : 0));
        writePod(out, static_cast<std::uint8_t>(f.total_rate ? 1 : 0));
        writePod(out, static_cast<std::uint8_t>(f.move_connected ? 1 : 0));
        writePod(out, static_cast<std::uint64_t>(f.filters.size()));
        for (const auto& filter : f.filters) {
            writePod(out, static_cast<std::uint8_t>(filter.include ? 1 : 0));
            writePod(out, static_cast<std::uint8_t>(filter.products ? 1 : 0));
            writePod(out, static_cast<std::uint64_t>(filter.pattern_index));
            writePod(out, static_cast<std::uint64_t>(filter.patterns.size()));
            for (const auto& p : filter.patterns) writePattern(out, p);
        }
        writePod(out, f.delay_duration);
        writePod(out, static_cast<std::uint8_t>(f.non_consuming_delay ? 1 : 0));
    }

    writePod(out, static_cast<std::uint64_t>(model.dependencies.feature_to_families.size()));
    for (const auto& kv : model.dependencies.feature_to_families) {
        writePod(out, kv.first);
        writeVector<FamilyId>(out, kv.second, [](std::ostream& o, FamilyId x){ writePod(o, x); });
    }

    // Compartments (v6+)
    writePod(out, static_cast<std::uint64_t>(model.compartments.size()));
    for (const auto& c : model.compartments) {
        writePod(out, c.id); writeString(out, c.name);
        writePod(out, c.dimensions); writePod(out, c.volume);
        writePod(out, static_cast<std::uint8_t>(c.parent.has_value() ? 1 : 0));
        if (c.parent) writePod(out, *c.parent);
    }

    // Energy patterns (v6+)
    writePod(out, static_cast<std::uint64_t>(model.energy_patterns.size()));
    for (const auto& e : model.energy_patterns) {
        writeString(out, e.label); writePattern(out, e.pattern);
        writePod(out, e.energy); writeString(out, e.expression);
    }

    // Population maps (v6+)
    writePod(out, static_cast<std::uint64_t>(model.population_maps.size()));
    for (const auto& p : model.population_maps) {
        writePattern(out, p.pattern); writeString(out, p.population_name);
        writePod(out, p.rate); writeString(out, p.rate_expression);
    }

    // Expression delay slots (v7+)
    writePod(out, static_cast<std::uint64_t>(model.delay_slots.size()));
    for (const auto& slot : model.delay_slots) {
        writePod(out, slot.slot);
        writePod(out, slot.lag);
        writeString(out, slot.expression);
        writeVector<ObservableId>(out, slot.observable_ids, [](std::ostream& o, ObservableId x){ writePod(o, x); });
    }

    writePod(out, model.fingerprint());
}

ModelIR ModelCache::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open NFIR cache for reading");
    char magic[8]{}; in.read(magic, sizeof(magic));
    if (!in || !std::equal(std::begin(magic), std::end(magic), std::begin(kMagic))) throw std::runtime_error("invalid NFIR cache magic");
    const auto version = readPod<std::uint32_t>(in);
    if (version != ModelIR::kFormatVersion) throw std::runtime_error("unsupported NFIR cache version");

    ModelIR model; model.model_name = readString(in); model.lattice_length = readPod<std::uint32_t>(in);
    model.preferred_backend = static_cast<BackendKind>(readPod<std::uint8_t>(in));

    const auto ntypes = readPod<std::uint64_t>(in); model.molecule_types.reserve(static_cast<std::size_t>(ntypes));
    for (std::uint64_t i = 0; i < ntypes; ++i) {
        MoleculeTypeIR mt; mt.id = readPod<TypeId>(in); mt.name = readString(in);
        const auto nsites = readPod<std::uint64_t>(in); mt.sites.reserve(static_cast<std::size_t>(nsites));
        for (std::uint64_t j = 0; j < nsites; ++j) {
            SiteSpec site; site.name = readString(in); const auto nstates = readPod<std::uint64_t>(in);
            site.states.reserve(static_cast<std::size_t>(nstates)); for (std::uint64_t k = 0; k < nstates; ++k) site.states.push_back(readString(in));
            mt.sites.push_back(std::move(site));
        }
        model.molecule_types.push_back(std::move(mt));
    }

    const auto nfam = readPod<std::uint64_t>(in); model.rule_families.reserve(static_cast<std::size_t>(nfam));
    for (std::uint64_t i = 0; i < nfam; ++i) {
        RuleFamilyIR f; f.id = readPod<FamilyId>(in); f.name = readString(in);
        f.begin_index = readPod<std::uint32_t>(in); f.end_index = readPod<std::uint32_t>(in);
        f.default_rate = readPod<double>(in); f.coordinate_parameterized = readPod<std::uint8_t>(in) != 0;
        f.rate_law = readRateLaw(in);
        f.indexed_rates = readVector<double>(in, [](std::istream& x){ return readPod<double>(x); });
        f.predicates = readVector<PredicateIR>(in, readPredicate);
        f.actions = readVector<ActionIR>(in, readAction);
        f.pattern = readPattern(in);
        f.source_rules = readVector<RuleId>(in, [](std::istream& x){ return readPod<RuleId>(x); });
        f.match_once = readPod<std::uint8_t>(in) != 0;
        f.total_rate = readPod<std::uint8_t>(in) != 0;
        f.move_connected = readPod<std::uint8_t>(in) != 0;
        const auto nfilters = readPod<std::uint64_t>(in);
        if (nfilters > (1ULL << 20)) throw std::runtime_error("NFIR cache invalid filter length");
        f.filters.reserve(static_cast<std::size_t>(nfilters));
        for (std::uint64_t fi = 0; fi < nfilters; ++fi) {
            FilterIR filter;
            filter.include = readPod<std::uint8_t>(in) != 0;
            filter.products = readPod<std::uint8_t>(in) != 0;
            filter.pattern_index = static_cast<std::size_t>(readPod<std::uint64_t>(in));
            const auto npatterns = readPod<std::uint64_t>(in);
            if (npatterns > (1ULL << 20)) throw std::runtime_error("NFIR cache invalid filter pattern length");
            filter.patterns.reserve(static_cast<std::size_t>(npatterns));
            for (std::uint64_t pi = 0; pi < npatterns; ++pi) {
                filter.patterns.push_back(readPattern(in));
            }
            f.filters.push_back(std::move(filter));
        }
        f.delay_duration = readPod<double>(in);
        f.non_consuming_delay = readPod<std::uint8_t>(in) != 0;
        model.rule_families.push_back(std::move(f));
    }

    const auto ndeps = readPod<std::uint64_t>(in);
    for (std::uint64_t i = 0; i < ndeps; ++i) {
        const auto key = readPod<std::uint64_t>(in);
        model.dependencies.feature_to_families.emplace(key,
            readVector<FamilyId>(in, [](std::istream& x){ return readPod<FamilyId>(x); }));
    }

    // Compartments (v6+)
    const auto ncompartments = readPod<std::uint64_t>(in);
    if (ncompartments > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid compartment length");
    model.compartments.reserve(static_cast<std::size_t>(ncompartments));
    for (std::uint64_t i = 0; i < ncompartments; ++i) {
        CompartmentIR c;
        c.id = readPod<CompartmentId>(in); c.name = readString(in);
        c.dimensions = readPod<int>(in); c.volume = readPod<double>(in);
        if (readPod<std::uint8_t>(in) != 0) c.parent = readPod<CompartmentId>(in);
        model.compartments.push_back(std::move(c));
    }

    // Energy patterns (v6+)
    const auto nenergy = readPod<std::uint64_t>(in);
    if (nenergy > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid energy-pattern length");
    model.energy_patterns.reserve(static_cast<std::size_t>(nenergy));
    for (std::uint64_t i = 0; i < nenergy; ++i) {
        EnergyPatternIR e;
        e.label = readString(in); e.pattern = readPattern(in);
        e.energy = readPod<double>(in); e.expression = readString(in);
        model.energy_patterns.push_back(std::move(e));
    }

    // Population maps (v6+)
    const auto npop = readPod<std::uint64_t>(in);
    if (npop > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid population-map length");
    model.population_maps.reserve(static_cast<std::size_t>(npop));
    for (std::uint64_t i = 0; i < npop; ++i) {
        PopulationMapIR p;
        p.pattern = readPattern(in); p.population_name = readString(in);
        p.rate = readPod<double>(in); p.rate_expression = readString(in);
        model.population_maps.push_back(std::move(p));
    }

    // Expression delay slots (v7+)
    const auto ndelays = readPod<std::uint64_t>(in);
    if (ndelays > (1ULL << 30)) throw std::runtime_error("NFIR cache invalid delay-slot length");
    model.delay_slots.reserve(static_cast<std::size_t>(ndelays));
    for (std::uint64_t i = 0; i < ndelays; ++i) {
        DelaySlotIR slot;
        slot.slot = readPod<std::uint32_t>(in);
        slot.lag = readPod<double>(in);
        slot.expression = readString(in);
        slot.observable_ids = readVector<ObservableId>(in, [](std::istream& x){ return readPod<ObservableId>(x); });
        model.delay_slots.push_back(std::move(slot));
    }

    const auto expected = readPod<std::uint64_t>(in);
    if (model.fingerprint() != expected) throw std::runtime_error("NFIR cache fingerprint mismatch");
    return model;
}

} // namespace nfnext
