#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace bng::engine {

// Runtime state that belongs to one simulation trajectory.  It is carried by
// the generated network so separately constructed integrators used by a
// continuing protocol phase see the same DDE history, in-flight reactions,
// and stochastic stream.  Batch trajectories each receive their own session.
struct SimulationSession {
    struct HistoryPoint {
        double time = 0.0;
        std::vector<double> state;
        std::vector<double> derivative;
        std::unordered_map<std::string, double> parameters;
        std::unordered_map<std::string, double> eventParameters;
    };

    struct PendingCompletion {
        double time = 0.0;
        double origin = 0.0;
        double offset = 0.0;
        std::size_t reaction = 0;
        std::uint64_t order = 0;
        double count = 1.0;

        // Return completion time relative to `segmentOrigin` without losing
        // waiting-time precision when the clock origin is large.
        double localOffset(double segmentOrigin) const {
            return (origin - segmentOrigin) + offset;
        }
    };

    struct PendingNativeEvent {
        std::size_t event = 0;
        double executionTime = 0.0;
        std::vector<double> values;
    };

    struct PeriodicEventPhase {
        double origin = 0.0;
        std::uint64_t ticks = 0;
    };

    bool initialized = false;
    double startTime = 0.0;
    double currentTime = 0.0;
    std::vector<double> initialState;
    std::vector<double> state;
    std::vector<std::uint64_t> networkAmountVersions;
    std::unordered_map<std::string, std::uint64_t> parameterVersions;
    std::vector<HistoryPoint> history;
    std::vector<double> reactionDelays;
    std::vector<double> discontinuities;
    std::vector<PendingCompletion> pendingCompletions;
    std::vector<PendingNativeEvent> pendingNativeEvents;
    std::vector<double> eventTriggerRoseAt;
    std::unordered_map<std::string, double> eventParameterValues;
    std::unordered_map<std::string, PeriodicEventPhase> periodicEventPhases;
    std::mt19937_64 rng;
    bool rngInitialized = false;
    bool ssaHazardInitialized = false;
    double ssaRemainingHazard = 0.0;
    std::uint64_t nextCompletionOrder = 0;
    bool piecewiseConstantHistory = false;

    void reset() {
        initialized = false;
        startTime = 0.0;
        currentTime = 0.0;
        initialState.clear();
        state.clear();
        networkAmountVersions.clear();
        parameterVersions.clear();
        history.clear();
        reactionDelays.clear();
        discontinuities.clear();
        pendingCompletions.clear();
        pendingNativeEvents.clear();
        eventTriggerRoseAt.clear();
        eventParameterValues.clear();
        periodicEventPhases.clear();
        rngInitialized = false;
        ssaHazardInitialized = false;
        ssaRemainingHazard = 0.0;
        nextCompletionOrder = 0;
        piecewiseConstantHistory = false;
    }
};

}  // namespace bng::engine
