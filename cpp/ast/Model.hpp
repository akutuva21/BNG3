#pragma once
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "Compartment.hpp"
#include "BarrierPattern.hpp"
#include "EnergyPattern.hpp"
#include "Event.hpp"
#include "Expression.hpp"
#include "Function.hpp"
#include "GraphTypeRegistry.hpp"
#include "Molecule.hpp"
#include "MoleculeType.hpp"
#include "Observable.hpp"
#include "ParameterList.hpp"
#include "PopulationMap.hpp"
#include "ReactionRule.hpp"
#include "SeedSpecies.hpp"
#include "units/Unit.hpp"

namespace bng {
namespace ast {

// The message names a construct or a consumer that the native event
// runtime does not implement.  It keeps the "not implemented" marker so a
// tool that classifies a refusal by its text still reads it as an
// unsupported feature rather than a failure.
inline constexpr char kUnsupportedEventExecutionMessage[] =
    "BNG3 native event execution is not implemented for this consumer or "
    "construct; bng3_events models cannot be simulated here";

struct Action {
    std::string name;
    std::map<std::string, std::string> arguments;
};

class Model {
public:
    Model();
    ~Model();

    void addCompartment(const Compartment& comp);
    void addMolecule(const Molecule& mol);
    void addParameter(Parameter parameter);
    void addAction(Action action);
    void addFunction(Function function);
    void addEnergyPattern(EnergyPattern energyPattern);
    // Barrier patterns are move-only because they own a ReactionRule.
    void addBarrierPattern(BarrierPattern barrierPattern);
    void addObservable(Observable observable);
    void upsertObservable(Observable observable);
    void addMoleculeType(MoleculeType moleculeType);
    void addSeedSpecies(SeedSpecies seedSpecies);
    void addReactionRule(ReactionRule reactionRule);
    void addPopulationMap(PopulationMap populationMap);
    void addEvent(Event event);
    void setEventFormatVersion(unsigned version);
    void addProtocolAction(Action action);
    void setVersion(std::string version);
    void setSubstanceUnits(std::string units);
    void setModelName(std::string modelName);
    void setSourcePath(std::filesystem::path sourcePath);
    void setOption(std::string key, std::string value);
    void validateAbsoluteFluxRuleMetadata() const;
    void defineUnit(std::string id, std::string expression);
    void setUnitDefault(std::string role, std::string unit);
    void setParameterUnit(std::string parameter, std::string unit);
    void setParameterComment(std::string parameter, std::string comment);
    void setCompartmentUnit(std::string compartment, std::string unit);
    void setSeedUnit(std::size_t index, std::string unit);

    /// Merge all model elements from another model into this one.
    /// Takes a non-const reference because it moves reaction rules and
    /// transfers GraphTypeRegistry ownership to keep PatternGraph pointers valid.
    /// Actions from the other model are NOT merged.
    void merge(Model& other);

    const std::vector<Compartment>& getCompartments() const;
    std::vector<Compartment>& getCompartments();
    // Call after a successful ParameterList::evaluateAll() when parameters may
    // have changed; direct mutations through mutable getParameters() do not
    // refresh compartment volumes automatically.
    void refreshParameterDependentCompartments();
    // Evaluate a candidate parameter list and all parameter-backed compartment
    // volumes before replacing either part of the model state.
    void updateParameters(ParameterList parameters);
    const std::vector<Molecule>& getMolecules() const;
    const ParameterList& getParameters() const;
    ParameterList& getParameters();
    const std::vector<Action>& getActions() const;
    std::vector<Action>& getActions();
    const std::vector<Function>& getFunctions() const;
    const std::vector<EnergyPattern>& getEnergyPatterns() const;
    const std::vector<BarrierPattern>& getBarrierPatterns() const;
    std::vector<BarrierPattern>& getBarrierPatterns();
    const std::vector<Observable>& getObservables() const;
    const std::vector<MoleculeType>& getMoleculeTypes() const;
    MoleculeType* findMoleculeType(const std::string& name);
    const MoleculeType* findMoleculeType(const std::string& name) const;
    const std::vector<SeedSpecies>& getSeedSpecies() const;
    const std::vector<ReactionRule>& getReactionRules() const;
    std::vector<ReactionRule>& getReactionRules();
    const std::vector<PopulationMap>& getPopulationMaps() const;
    const std::vector<Event>& getEvents() const;
    const std::optional<unsigned>& getEventFormatVersion() const;
    const std::vector<Action>& getSimulationProtocol() const;
    const std::string& getVersion() const;
    const std::string& getSubstanceUnits() const;
    const std::string& getModelName() const;
    const std::filesystem::path& getSourcePath() const;
    const std::map<std::string, std::string>& getOptions() const;
    const units::UnitSystem& getUnitSystem() const;
    const std::map<std::string, std::string>& getUnitDefaults() const;
    const std::string* findParameterUnit(const std::string& name) const;
    const std::string* findParameterComment(const std::string& name) const;
    const std::string* findCompartmentUnit(const std::string& name) const;
    const std::string* findSeedUnit(std::size_t index) const;
    GraphTypeRegistry& getGraphTypeRegistry();

private:
    std::vector<Compartment> compartments;
    std::vector<Molecule> molecules;
    ParameterList parameters_;
    std::vector<Action> actions_;
    std::vector<Function> functions_;
    std::vector<EnergyPattern> energyPatterns_;
    std::vector<BarrierPattern> barrierPatterns_;
    std::vector<Observable> observables_;
    std::vector<MoleculeType> moleculeTypes_;
    std::vector<SeedSpecies> seedSpecies_;
    std::vector<ReactionRule> reactionRules_;
    std::vector<PopulationMap> populationMaps_;
    std::vector<Event> events_;
    std::optional<unsigned> eventFormatVersion_;
    std::vector<Action> simulationProtocol_;
    GraphTypeRegistry graphTypeRegistry_;
    std::string version_;
    std::string substanceUnits_;
    std::string modelName_;
    std::filesystem::path sourcePath_;
    std::map<std::string, std::string> options_;
    units::UnitSystem unitSystem_;
    std::map<std::string, std::string> unitDefaults_;
    std::map<std::string, std::string> parameterUnits_;
    std::map<std::string, std::string> parameterComments_;
    std::map<std::string, std::string> compartmentUnits_;
    std::map<std::size_t, std::string> seedUnits_;
};

} // namespace ast
} // namespace bng
