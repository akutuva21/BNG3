#pragma once

#include <optional>
#include <string>
#include <vector>

#include "Expression.hpp"

namespace bng {
namespace ast {

struct EventAssignment {
    std::string target;
    Expression value;
};

struct Event {
    std::string id;
    Expression trigger;
    bool initialValue = false;
    bool persistent = true;
    bool useValuesFromTriggerTime = true;
    std::optional<Expression> delay;
    std::optional<Expression> priority;
    std::vector<EventAssignment> assignments;
};

} // namespace ast
} // namespace bng
