#include "analysis/FirstPassageTime.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "engine/DelayedSemanticsGuard.hpp"
#include "engine/OdeIntegrator.hpp"
#include "io/JsonUtils.hpp"

namespace bng::analysis {

namespace {

// These analyses simulate a time-homogeneous jump process. A clock, event
// or delayed completion can change the state or hazard between successive draws.
std::vector<double> initialState(const ast::Model& model,
                                 const engine::GeneratedNetwork& network,
                                 const engine::OdeIntegrator& integrator) {
    engine::requireNoDelayedSemantics(model, network, "direct SSA analysis");
    if (!model.getEvents().empty()) {
        throw std::runtime_error("Direct SSA analysis does not support native events");
    }
    std::vector<double> state(network.species.size());
    for (std::size_t i = 0; i < state.size(); ++i) {
        state[i] = network.species.get(i).getAmount();
        if (!std::isfinite(state[i]) || state[i] < 0) {
            throw std::runtime_error("Direct SSA analysis requires finite nonnegative initial counts");
        }
    }
    for (const auto& rxn : integrator.getCompiledReactions()) {
        if (rxn.isTimeDependent || rxn.isRateRuleChannel) {
            throw std::runtime_error("Direct SSA analysis requires time-independent jump rates");
        }
        // Match the native SSA convention for participating discrete species.
        for (auto i : rxn.reactantIndices) state[i] = std::round(state[i]);
        for (auto i : rxn.productIndices) state[i] = std::round(state[i]);
    }
    return state;
}

std::optional<std::size_t> advance(const engine::OdeIntegrator& integrator,
                                   std::vector<double>& state, std::vector<double>& propensities,
                                   double& time, double horizon, std::size_t remaining,
                                   std::mt19937_64& rng) {
    integrator.evaluateSsaPropensities(time, state, propensities);
    const double total = std::accumulate(propensities.begin(), propensities.end(), 0.0);
    if (!std::isfinite(total)) throw std::runtime_error("Non-finite total SSA propensity");
    if (total <= 0.0) return std::nullopt;

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double u;
    do { u = u01(rng); } while (u == 0.0);
    time -= std::log(u) / total;
    if (time > horizon) return std::nullopt;
    if (remaining == 0) throw std::runtime_error("SSA analysis event limit reached before horizon");

    const double target = std::min(u01(rng) * total, std::nextafter(total, 0.0));
    double cumulative = 0.0;
    for (std::size_t r = 0; r < propensities.size(); ++r) {
        cumulative += propensities[r];
        if (cumulative <= target) continue;
        const auto& rxn = integrator.getCompiledReactions()[r];
        const auto& fixed = integrator.getFixedSpecies();
        for (auto i : rxn.reactantIndices) if (!fixed[i]) state[i] -= 1.0;
        for (auto i : rxn.productIndices) if (!fixed[i]) state[i] += 1.0;
        return r;
    }
    throw std::runtime_error("SSA analysis could not select a reaction");
}

bool checkThreshold(double val, double threshold, const std::string& cmp) {
    if (cmp == ">=") return val >= threshold;
    if (cmp == ">") return val > threshold;
    if (cmp == "<=") return val <= threshold;
    if (cmp == "<") return val < threshold;
    throw std::runtime_error("FirstPassageTime: invalid threshold comparison");
}

double sortedQuantile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

} // namespace

FirstPassageTimeResult FirstPassageTime::analyze(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const FirstPassageTimeOptions& options) {
    FirstPassageTimeResult res;
    res.observableName = options.observableName;
    res.threshold = options.threshold;
    res.comparison = options.comparison;
    res.totalTrajectories = options.numTrajectories;

    if (!std::isfinite(options.tMax) || options.tMax < 0.0 ||
        !std::isfinite(options.threshold) || options.numTrajectories == 0) {
        throw std::runtime_error("FirstPassageTime: invalid horizon, threshold or trajectory count");
    }
    engine::OdeIntegrator integrator(model, network);
    const auto initial = initialState(model, network, integrator);
    const auto& groups = integrator.getCompiledGroups();
    const std::size_t count = groups.empty() ? initial.size() : groups.size();
    std::size_t obsIdx = 0;
    if (!options.observableName.empty()) {
        while (obsIdx < count) {
            const auto& name = groups.empty() ? network.species.get(obsIdx).canonicalName()
                                              : groups[obsIdx].name;
            if (name == options.observableName) break;
            ++obsIdx;
        }
    }
    if (obsIdx >= count) {
        throw std::runtime_error("FirstPassageTime: unknown observable '" + options.observableName + "'");
    }
    auto evalObs = [&](const std::vector<double>& state) {
        if (groups.empty()) return state[obsIdx];
        double v = 0.0;
        for (const auto& [sIdx, w] : groups[obsIdx].entries) v += w * state[sIdx];
        return v;
    };

    std::vector<double> propensities;
    res.hittingTimes.reserve(options.numTrajectories);

    for (std::size_t traj = 0; traj < options.numTrajectories; ++traj) {
        std::mt19937_64 rng(options.seed + traj * 1000003ULL);
        auto state = initial;
        double t = 0.0;

        if (checkThreshold(evalObs(state), options.threshold, options.comparison)) {
            res.hittingTimes.push_back(0.0);
            continue;
        }

        for (std::size_t step = 0; t < options.tMax; ++step) {
            if (!advance(integrator, state, propensities, t, options.tMax,
                         options.maxEventsPerTrajectory - step, rng)) break;
            if (checkThreshold(evalObs(state), options.threshold, options.comparison)) {
                res.hittingTimes.push_back(t);
                break;
            }
        }
    }

    res.absorbedCount = res.hittingTimes.size();
    res.absorbedFraction = static_cast<double>(res.absorbedCount) / static_cast<double>(options.numTrajectories);

    std::vector<double> sorted = res.hittingTimes;
    std::sort(sorted.begin(), sorted.end());
    if (!sorted.empty()) {
        double sum = 0.0;
        for (double v : sorted) sum += v;
        res.mean = sum / static_cast<double>(sorted.size());
        double var = 0.0;
        for (double v : sorted) var += (v - res.mean) * (v - res.mean);
        res.stdDev = (sorted.size() > 1)
            ? std::sqrt(var / static_cast<double>(sorted.size() - 1)) : 0.0;
        res.minTime = sorted.front();
        res.maxTime = sorted.back();
        res.q10 = sortedQuantile(sorted, 0.10);
        res.q25 = sortedQuantile(sorted, 0.25);
        res.median = sortedQuantile(sorted, 0.50);
        res.q75 = sortedQuantile(sorted, 0.75);
        res.q90 = sortedQuantile(sorted, 0.90);
    }

    const std::size_t nCurve = std::max<std::size_t>(options.survivalCurvePoints, 2);
    res.survivalTimes.resize(nCurve);
    res.survivalProbabilities.resize(nCurve);
    for (std::size_t i = 0; i < nCurve; ++i) {
        const double ti = options.tMax * (static_cast<double>(i) / static_cast<double>(nCurve - 1));
        res.survivalTimes[i] = ti;
        const auto it = std::upper_bound(sorted.begin(), sorted.end(), ti);
        const std::size_t absorbedByT = static_cast<std::size_t>(it - sorted.begin());
        res.survivalProbabilities[i] =
            1.0 - static_cast<double>(absorbedByT) / static_cast<double>(options.numTrajectories);
    }
    return res;
}

ReactionInfoResult FirstPassageTime::analyzeReactionInformation(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const ReactionInfoOptions& options) {
    ReactionInfoResult res;
    if (!std::isfinite(options.tEnd) || options.tEnd <= 0.0) {
        throw std::runtime_error("Reaction information requires a finite positive horizon");
    }
    engine::OdeIntegrator integrator(model, network);
    auto state = initialState(model, network, integrator);
    const auto& reactions = network.reactions.all();
    if (reactions.empty()) return res;

    // Group reactions by channel (origin rule name)
    std::unordered_map<std::string, std::size_t> channelMap;
    std::vector<std::size_t> rxnToChannel(reactions.size(), 0);
    for (std::size_t r = 0; r < reactions.size(); ++r) {
        const auto name = reactions[r].getOriginRuleName().empty()
            ? "rxn_" + std::to_string(r) : reactions[r].getOriginRuleName();
        auto [it, inserted] = channelMap.emplace(name, res.channelNames.size());
        if (inserted) res.channelNames.push_back(name);
        rxnToChannel[r] = it->second;
    }

    const std::size_t nCh = res.channelNames.size();
    res.firingCounts.assign(nCh, 0);
    res.meanInterEventTime.assign(nCh, 0.0);
    res.interEventCv.assign(nCh, 0.0);
    const std::size_t nBins = std::max<std::size_t>(options.numTimeBins, 2);
    res.pianoRollBins.assign(nCh, std::vector<double>(nBins, 0.0));

    std::vector<std::vector<double>> eventTimes(nCh);
    std::vector<FiringEvent> events;
    std::vector<double> propensities;
    std::mt19937_64 rng(options.seed);
    double t = 0.0;
    while (t < options.tEnd) {
        const auto chosen = advance(integrator, state, propensities, t, options.tEnd,
                                    options.maxEvents - events.size(), rng);
        if (!chosen) break;
        const std::size_t ch = rxnToChannel[*chosen];
        events.push_back({t, ch});
        eventTimes[ch].push_back(t);
        res.firingCounts[ch] += 1;
        const std::size_t bIdx = std::min(
            nBins - 1,
            static_cast<std::size_t>((t / options.tEnd) * static_cast<double>(nBins)));
        res.pianoRollBins[ch][bIdx] += 1.0;
    }

    res.totalEvents = events.size();
    for (std::size_t ch = 0; ch < nCh; ++ch) {
        const auto& ts = eventTimes[ch];
        if (ts.size() >= 2) {
            double sumDt = 0.0;
            std::vector<double> dts;
            dts.reserve(ts.size() - 1);
            for (std::size_t i = 1; i < ts.size(); ++i) {
                const double dt = ts[i] - ts[i - 1];
                dts.push_back(dt);
                sumDt += dt;
            }
            const double meanDt = sumDt / static_cast<double>(dts.size());
            res.meanInterEventTime[ch] = meanDt;
            double var = 0.0;
            for (double dt : dts) var += (dt - meanDt) * (dt - meanDt);
            const double sd = (dts.size() > 1)
                ? std::sqrt(var / static_cast<double>(dts.size() - 1)) : 0.0;
            res.interEventCv[ch] = (meanDt > 0.0) ? (sd / meanDt) : 0.0;
        }
    }

    TemporalInfoOptions tiOpts;
    tiOpts.numTimeBins = nBins;
    tiOpts.stateQuantizationLevels = options.stateQuantizationLevels;
    tiOpts.lagSteps = options.lagSteps;
    res.infoTheory = ParameterEstimation::analyzeFiringLog(
        events, res.channelNames, 0.0, options.tEnd, tiOpts);

    return res;
}

std::string FirstPassageTimeResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"observableName\": \"" << io::escapeJsonString(observableName) << "\",\n"
        << "  \"threshold\": " << io::formatJsonDouble(threshold) << ",\n"
        << "  \"comparison\": \"" << io::escapeJsonString(comparison) << "\",\n"
        << "  \"totalTrajectories\": " << totalTrajectories << ",\n"
        << "  \"absorbedCount\": " << absorbedCount << ",\n"
        << "  \"absorbedFraction\": " << io::formatJsonDouble(absorbedFraction) << ",\n"
        << "  \"mean\": " << io::formatJsonDouble(mean) << ",\n"
        << "  \"stdDev\": " << io::formatJsonDouble(stdDev) << ",\n"
        << "  \"median\": " << io::formatJsonDouble(median) << ",\n"
        << "  \"q10\": " << io::formatJsonDouble(q10) << ",\n"
        << "  \"q25\": " << io::formatJsonDouble(q25) << ",\n"
        << "  \"q75\": " << io::formatJsonDouble(q75) << ",\n"
        << "  \"q90\": " << io::formatJsonDouble(q90) << ",\n"
        << "  \"minTime\": " << io::formatJsonDouble(minTime) << ",\n"
        << "  \"maxTime\": " << io::formatJsonDouble(maxTime) << ",\n"
        << "  \"survivalTimes\": [";
    for (std::size_t i = 0; i < survivalTimes.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(survivalTimes[i]);
    }
    oss << "],\n  \"survivalProbabilities\": [";
    for (std::size_t i = 0; i < survivalProbabilities.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(survivalProbabilities[i]);
    }
    oss << "]\n"
        << "}\n";
    return oss.str();
}

std::string ReactionInfoResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"totalEvents\": " << totalEvents << ",\n"
        << "  \"channelNames\": [";
    for (std::size_t i = 0; i < channelNames.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << io::escapeJsonString(channelNames[i]) << "\"";
    }
    oss << "],\n  \"firingCounts\": [";
    for (std::size_t i = 0; i < firingCounts.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << firingCounts[i];
    }
    oss << "],\n  \"meanInterEventTime\": [";
    for (std::size_t i = 0; i < meanInterEventTime.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(meanInterEventTime[i]);
    }
    oss << "],\n  \"interEventCv\": [";
    for (std::size_t i = 0; i < interEventCv.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(interEventCv[i]);
    }
    oss << "],\n  \"pianoRollBins\": [";
    for (std::size_t ch = 0; ch < pianoRollBins.size(); ++ch) {
        if (ch > 0) oss << ", ";
        oss << "[";
        for (std::size_t b = 0; b < pianoRollBins[ch].size(); ++b) {
            if (b > 0) oss << ", ";
            oss << io::formatJsonDouble(pianoRollBins[ch][b]);
        }
        oss << "]";
    }
    oss << "],\n  \"infoTheory\": " << infoTheory.toJSON() << "}\n";
    return oss.str();
}

} // namespace bng::analysis
