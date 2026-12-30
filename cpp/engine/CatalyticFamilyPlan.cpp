#include "CatalyticFamilyPlan.hpp"

#include <map>
#include <tuple>

namespace bng::engine {

CatalyticFamilyPlan CatalyticFamilyPlan::build(
    const std::vector<Edge>& edges, const std::vector<Id>& constantIndices, Id reactionCount) {
    using Column = std::tuple<std::string, double, Id, Id>;
    using Signature = std::tuple<std::string, double, std::vector<Id>>;
    std::map<Column, std::vector<std::pair<Id, Id>>> columns;
    for (const auto& e : edges)
        columns[{e.source, e.k, e.substrate, e.product}].emplace_back(e.catalyst, e.reaction);

    // No guessed edges: columns must have exactly equal catalyst lists.
    // Duplicate catalysts in a column are left to the unfactored engine.
    std::map<Signature, std::vector<decltype(columns)::const_iterator>> rectangles;
    for (auto it = columns.begin(); it != columns.end(); ++it) {
        auto& entries = it->second;
        if (entries.size() < 2) continue;
        std::sort(entries.begin(), entries.end());
        std::vector<Id> catalysts;
        for (const auto& edge : entries) catalysts.push_back(edge.first);
        if (std::adjacent_find(catalysts.begin(), catalysts.end()) != catalysts.end()) continue;
        rectangles[{std::get<0>(it->first), std::get<1>(it->first), std::move(catalysts)}].push_back(it);
    }
    CatalyticFamilyPlan plan;
    std::vector<bool> used(reactionCount, false);
    for (const auto& [signature, cols] : rectangles) {
        if (cols.size() < 2) continue;
        Family f{std::get<1>(signature), std::get<2>(signature), {}};
        for (const auto it : cols) {
            f.conversions.emplace_back(std::get<2>(it->first), std::get<3>(it->first));
            for (const auto& edge : it->second) used[edge.second] = true;
        }
        plan.count += f.catalysts.size() * f.conversions.size();
        plan.families.push_back(std::move(f));
    }
    if (plan.count) {
        for (auto i : constantIndices) if (!used[i]) plan.remainder.push_back(i);
    }
    return plan;
}

} // namespace bng::engine
