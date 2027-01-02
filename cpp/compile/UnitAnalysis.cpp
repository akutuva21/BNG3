#include "UnitAnalysis.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include "CompiledModel.hpp"
#include "ast/Model.hpp"

namespace bng::compile {
namespace {

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

std::string stripQuotes(std::string value) {
    if (value.size() >= 2 &&
        ((value.front() == '"' && value.back() == '"') ||
         (value.front() == '\'' && value.back() == '\''))) {
        return value.substr(1, value.size() - 2);
    }
    return value;
}

std::string trimWhitespace(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::optional<double> parseNumericLiteral(const std::string& text) {
    if (text.empty()) return std::nullopt;
    try {
        std::size_t consumed = 0;
        const double value = std::stod(text, &consumed);
        if (consumed == text.size()) return value;
    } catch (...) {
    }
    return std::nullopt;
}

void addUnitDiagnostic(std::vector<Diagnostic>& diagnostics, Severity severity,
                       const std::string& entity, std::string message) {
    Diagnostic diagnostic;
    diagnostic.code = DiagnosticCode::InvalidModel;
    diagnostic.severity = severity;
    diagnostic.category = ValidationCategory::Units;
    diagnostic.entity = entity;
    diagnostic.message = std::move(message);
    diagnostics.push_back(std::move(diagnostic));
}

bool hasUnitAnnotations(const ast::Model& model) {
    for (const auto& parameter : model.getParameters().all())
        if (parameter.hasUnit()) return true;
    for (const auto& compartment : model.getCompartments())
        if (compartment.hasUnit()) return true;
    for (const auto& seed : model.getSeedSpecies())
        if (seed.hasUnit()) return true;
    if (!model.getUnitDefaults().empty()) return true;
    return std::any_of(model.getUnitSystem().definitions().begin(),
                       model.getUnitSystem().definitions().end(),
                       [](const auto& definition) { return !definition.builtin; });
}

struct InferredUnit {
    std::optional<units::Unit> unit;
    bool hasKnownOperand = false;
    bool hasUnknownOperand = false;
};

class Analyzer {
public:
    Analyzer(const ast::Model& model, UnitAnalysisResult& result)
        : model_(model), result_(result) {
        std::string npqError;
        const auto resolved = resolveNumberPerQuantityUnit(model_, &npqError);
        if (resolved.has_value()) {
            context_.numberPerQuantityUnit = resolved;
        } else if (!npqError.empty()) {
            addUnitDiagnostic(result_.diagnostics, Severity::Error, "model", npqError);
        }
    }

    std::optional<units::Unit> inferStandaloneExpression(const ast::Expression& expr) {
        const auto inferred = expressionUnit(expr, "expression");
        if (inferred.unit.has_value() && inferred.hasKnownOperand) {
            const auto& d = inferred.unit->dimension;
            const bool isDimensionless = d.substance == 0 && d.length == 0 && d.time == 0;
            if (isDimensionless && inferred.hasUnknownOperand) {
                return std::nullopt;
            }
            return inferred.unit;
        }
        return std::nullopt;
    }

    void run() {
        if (result_.mode == UnitMode::Off) {
            if (hasUnitAnnotations(model_)) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, "model",
                                  "unit annotations require units=permissive or units=strict");
            }
            return;
        }

        const std::map<std::string, units::Dimension> defaultDimensions = {
            {"timeUnits", {0, 0, 1}},
            {"substanceUnits", {1, 0, 0}},
            {"volumeUnits", {0, 3, 0}},
            {"areaUnits", {0, 2, 0}},
            {"lengthUnits", {0, 1, 0}},
            {"extentUnits", {1, 0, 0}},
        };
        for (const auto& [role, authored] : model_.getUnitDefaults()) {
            const auto expected = defaultDimensions.find(role);
            const auto parsed = model_.getUnitSystem().parse(authored);
            if (expected != defaultDimensions.end() && parsed &&
                parsed.unit->dimension != expected->second) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, role,
                                  "unit '" + authored + "' has the wrong dimensions for " + role);
            }
        }

        for (const auto& parameter : model_.getParameters().all()) {
            auto inferred = parameterUnit(parameter.getName());
            if (inferred.unit.has_value()) result_.inferredParameters[parameter.getName()] = *inferred.unit;
            if (result_.mode == UnitMode::Strict && inferred.hasUnknownOperand) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, parameter.getName(),
                                  "cannot infer a complete unit expression in strict mode");
            }
        }

        for (const auto& function : model_.getFunctions()) {
            if (function.getArgs().empty()) {
                auto inferred = userFunctionUnit(function.getName());
                if (inferred.unit.has_value()) {
                    result_.inferredExpressions[function.getName() + "()"] = *inferred.unit;
                }
            } else {
                // Validate dimensional consistency inside parameterized function bodies.
                (void)expressionUnit(function.getExpression(), function.getName());
            }
        }

        for (const auto& compartment : model_.getCompartments()) {
            if (!compartment.hasUnit()) continue;
            const auto& dim = compartment.getUnit()->dimension;
            const int expectedLength = compartment.getDimension();
            // 1D/2D compartments in cBNGL may declare either matching spatial
            // dimension or effective volume (L^3) before simulation-stage checks.
            const bool validDim =
                (dim.length == expectedLength) ||
                ((expectedLength == 1 || expectedLength == 2) && dim.length == 3);
            if (!validDim || dim.substance != 0 || dim.time != 0) {
                std::string expectedKind = "spatial";
                if (expectedLength == 3) expectedKind = "volume";
                else if (expectedLength == 2) expectedKind = "area";
                else if (expectedLength == 1) expectedKind = "length";
                else if (expectedLength == 0) expectedKind = "dimensionless";
                addUnitDiagnostic(result_.diagnostics, Severity::Error, compartment.getName(),
                                  "compartment size must have " + expectedKind + " dimensions");
            }
        }
        const auto isValidSeedQuantityDimension = [](const units::Dimension& dimension) {
            return dimension.substance == 1 && dimension.time == 0 &&
                   dimension.length <= 0 && dimension.length >= -3;
        };
        for (const auto& seed : model_.getSeedSpecies()) {
            const auto inferred = expressionUnit(seed.getAmount(), seed.getPattern());
            if (seed.hasUnit()) {
                const auto& dimension = seed.getUnit()->dimension;
                if (dimension.substance == 0) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, seed.getPattern(),
                                      "seed species quantity must have substance dimensions");
                } else if (!isValidSeedQuantityDimension(dimension)) {
                    addUnitDiagnostic(
                        result_.diagnostics, Severity::Error, seed.getPattern(),
                        "seed species quantity must have substance amount or concentration dimensions");
                } else if (inferred.unit.has_value() && inferred.hasKnownOperand) {
                    const auto conversion = units::conversionFactor(
                        *inferred.unit, *seed.getUnit(), context_);
                    if (!conversion) {
                        addUnitDiagnostic(result_.diagnostics, Severity::Error, seed.getPattern(),
                                          "declared seed unit '" + seed.getUnitName() +
                                          "' is incompatible with the inferred expression unit: " +
                                          conversion.error);
                    } else if (!std::isfinite(*conversion.factor) ||
                               std::abs(*conversion.factor - 1.0) > 1e-12) {
                        addUnitDiagnostic(result_.diagnostics, Severity::Error, seed.getPattern(),
                                          "declared seed unit '" + seed.getUnitName() +
                                          "' has a different scale from the inferred expression unit '" +
                                          units::formatUnit(*inferred.unit) + "'");
                    }
                }
            } else if (inferred.unit.has_value() && inferred.hasKnownOperand) {
                const auto& dimension = inferred.unit->dimension;
                if (dimension.substance == 0) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, seed.getPattern(),
                                      "seed species quantity must have substance dimensions");
                } else if (!isValidSeedQuantityDimension(dimension)) {
                    addUnitDiagnostic(
                        result_.diagnostics, Severity::Error, seed.getPattern(),
                        "seed species quantity must have substance amount or concentration dimensions");
                } else {
                    result_.inferredExpressions[seed.getAmount().toString()] = *inferred.unit;
                }
            }
        }

        // Elementary BNGL rule rates are concentration-based by convention:
        // an n-th order rate constant has concentration^(1-n)/time units.
        // Accept either mole- or item-based substance units, but reject a
        // known rate whose spatial/time dimensions cannot be reconciled with
        // the rule molecularity.  Built-in nonlinear rate laws remain
        // unknown until their backend-specific contracts are modeled.
        for (const auto& rule : model_.getReactionRules()) {
            const auto& rates = rule.getRates();
            for (std::size_t rateIndex = 0; rateIndex < rates.size(); ++rateIndex) {
                const auto& rate = rates[rateIndex];
                const bool isReverse = rule.isBidirectional() && rateIndex == 1;
                const auto& reactantSide = isReverse
                    ? rule.getProductPatterns()
                    : rule.getReactantPatterns();
                const auto& productSide = isReverse
                    ? rule.getReactantPatterns()
                    : rule.getProductPatterns();
                const auto molecularity = reactantSide.size();
                const auto expected = expectedRateUnitForDirection(
                    reactantSide, productSide, "mole");
                if (!expected.has_value()) continue;
                const auto inferred = expressionUnit(rate, rule.getRuleName());
                if (inferred.unit.has_value()) {
                    result_.inferredExpressions[rate.toString()] = *inferred.unit;
                }
                if (!inferred.unit.has_value()) {
                    if (result_.mode == UnitMode::Strict && inferred.hasUnknownOperand) {
                        addUnitDiagnostic(
                            result_.diagnostics, Severity::Error, rule.getRuleName(),
                            "cannot infer a complete rate unit expression in strict mode");
                    }
                    continue;
                }
                const auto countExpected = expectedRateUnitForDirection(
                    reactantSide, productSide, "item");
                const auto moleConversion = units::conversionFactor(
                    *inferred.unit, *expected, context_);
                const auto itemConversion = countExpected
                    ? units::conversionFactor(*inferred.unit, *countExpected, context_)
                    : units::ConversionResult{std::nullopt, "no item rate basis"};
                bool concentrationRateCompatible =
                    units::dimensionallyCompatible(*inferred.unit, *expected) &&
                    (moleConversion || itemConversion);
                bool zeroOrderCountRateCompatible = false;
                if (molecularity == 0) {
                    const auto item = model_.getUnitSystem().parse("item");
                    const auto second = model_.getUnitSystem().parse("second");
                    if (item && second) {
                        const auto countRate = units::divideUnits(*item.unit, *second.unit);
                        const auto countRateConversion = units::conversionFactor(
                            *inferred.unit, countRate, context_);
                        zeroOrderCountRateCompatible =
                            units::dimensionallyCompatible(*inferred.unit, countRate) &&
                            countRateConversion;
                    }
                }
                if (!concentrationRateCompatible && !zeroOrderCountRateCompatible) {
                    addUnitDiagnostic(
                        result_.diagnostics, Severity::Error, rule.getRuleName(),
                        "rate expression has unit '" + units::formatUnit(*inferred.unit) +
                        "' but molecularity " + std::to_string(molecularity) +
                        " requires concentration^(1-molecularity)/time");
                }
            }
        }
    }

private:
    const ast::Model& model_;
    UnitAnalysisResult& result_;
    units::ConversionContext context_;
    std::map<std::string, InferredUnit> cache_;
    std::set<std::string> visiting_;
    std::map<std::string, InferredUnit> functionCache_;
    std::set<std::string> visitingFunctions_;

    bool isObservableName(const std::string& name) const {
        for (const auto& observable : model_.getObservables()) {
            if (observable.getName() == name) return true;
        }
        return false;
    }

    const ast::Function* findZeroArgFunction(const std::string& name) const {
        for (const auto& fn : model_.getFunctions()) {
            if (fn.getName() == name && fn.getArgs().empty()) return &fn;
        }
        return nullptr;
    }

    InferredUnit userFunctionUnit(const std::string& name) {
        const auto cached = functionCache_.find(name);
        if (cached != functionCache_.end()) return cached->second;
        const auto* fn = findZeroArgFunction(name);
        if (fn == nullptr) return {std::nullopt, false, true};
        if (!visitingFunctions_.insert(name).second) {
            addUnitDiagnostic(result_.diagnostics, Severity::Error, name,
                              "circular unit dependency detected");
            return {};
        }
        auto inferred = expressionUnit(fn->getExpression(), name);
        visitingFunctions_.erase(name);
        functionCache_[name] = inferred;
        return inferred;
    }

    InferredUnit parameterUnit(const std::string& name) {
        const auto cached = cache_.find(name);
        if (cached != cache_.end()) return cached->second;
        if (!model_.getParameters().contains(name)) return {};
        if (!visiting_.insert(name).second) {
            addUnitDiagnostic(result_.diagnostics, Severity::Error, name,
                              "circular unit dependency detected");
            return {};
        }

        const auto& parameter = model_.getParameters().get(name);
        auto inferred = expressionUnit(parameter.getExpression(), name);
        if (parameter.hasUnit()) {
            const auto declared = *parameter.getUnit();
            if (inferred.unit.has_value() && inferred.hasKnownOperand) {
                const auto conversion = units::conversionFactor(
                    *inferred.unit, declared, context_);
                if (!conversion) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, name,
                                      "declared unit '" + parameter.getUnitName() +
                                      "' is incompatible with the inferred expression unit: " +
                                      conversion.error);
                } else if (!std::isfinite(*conversion.factor) ||
                           std::abs(*conversion.factor - 1.0) > 1e-12) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, name,
                                      "declared unit '" + parameter.getUnitName() +
                                      "' has a different scale from the inferred expression unit '" +
                                      units::formatUnit(*inferred.unit) + "'");
                }
            }
            // A bare numeric RHS is a quantity literal in declaration context;
            // its declared unit supplies the missing dimension.
            inferred.unit = declared;
            inferred.hasKnownOperand = true;
            inferred.hasUnknownOperand = false;
        }
        visiting_.erase(name);
        cache_[name] = inferred;
        return inferred;
    }

    int patternSpatialDimension(const ast::SpeciesGraph& pattern) const {
        std::string compName = pattern.getCompartment();
        if (compName.empty()) {
            compName = pattern.inferCompartment(model_.getCompartments());
        }
        if (!compName.empty()) {
            for (const auto& comp : model_.getCompartments()) {
                if (comp.getName() != compName) continue;
                if (comp.hasUnit()) return comp.getUnit()->dimension.length;
                const int dim = comp.getDimension();
                if (dim == 2) {
                    if (model_.getUnitDefaults().count("areaUnits") != 0) return 2;
                    if (model_.getUnitDefaults().count("volumeUnits") != 0) return 3;
                    return 2;
                }
                if (dim == 1) {
                    if (model_.getUnitDefaults().count("lengthUnits") != 0) return 1;
                    if (model_.getUnitDefaults().count("volumeUnits") != 0) return 3;
                    return 1;
                }
                return dim;
            }
        }
        return 3;
    }

    std::optional<units::Unit> expectedRateUnitForDirection(
        const std::vector<ast::SpeciesGraph>& reactantPatterns,
        const std::vector<ast::SpeciesGraph>& productPatterns,
        const std::string& substance) const {
        const std::size_t molecularity = reactantPatterns.size();
        if (molecularity > static_cast<std::size_t>(std::numeric_limits<int>::max() - 1)) {
            return std::nullopt;
        }
        const auto mole = model_.getUnitSystem().parse(substance);
        const auto metre = model_.getUnitSystem().parse("metre");
        const auto second = model_.getUnitSystem().parse("second");
        if (!mole || !metre || !second) return std::nullopt;

        const int substanceExponent = 1 - static_cast<int>(molecularity);
        int lengthExponent = 0;
        if (molecularity == 0) {
            int prodDim = 3;
            for (const auto& pattern : productPatterns) {
                std::string compName = pattern.getCompartment();
                if (compName.empty()) {
                    compName = pattern.inferCompartment(model_.getCompartments());
                }
                if (!compName.empty()) {
                    prodDim = patternSpatialDimension(pattern);
                    break;
                }
            }
            lengthExponent = -prodDim;
        } else if (molecularity >= 2) {
            std::vector<int> dims;
            dims.reserve(reactantPatterns.size());
            for (const auto& pattern : reactantPatterns) {
                dims.push_back(patternSpatialDimension(pattern));
            }
            auto anchorIt = std::find(dims.begin(), dims.end(), 2);
            if (anchorIt == dims.end()) anchorIt = std::find(dims.begin(), dims.end(), 3);
            if (anchorIt == dims.end()) anchorIt = dims.begin();
            dims.erase(anchorIt);
            for (const int d : dims) lengthExponent += d;
        }

        return units::multiplyUnits(
            units::multiplyUnits(
                units::powerUnit(*mole.unit, substanceExponent),
                units::powerUnit(*metre.unit, lengthExponent)),
            units::powerUnit(*second.unit, -1));
    }

    std::optional<units::Unit> defaultTimeUnit() const {
        std::string timeUnitName = "second";
        const auto it = model_.getUnitDefaults().find("timeUnits");
        if (it != model_.getUnitDefaults().end() && !it->second.empty()) {
            timeUnitName = it->second;
        }
        const auto parsed = model_.getUnitSystem().parse(timeUnitName);
        return parsed ? parsed.unit : std::optional<units::Unit>{};
    }

    InferredUnit expressionUnit(const ast::Expression& expression, const std::string& entity) {
        using Kind = ast::ExpressionKind;
        if (expression.kind() == Kind::Number) {
            auto dimensionless = model_.getUnitSystem().parse("dimensionless");
            return {dimensionless.unit, false, false};
        }
        if (expression.kind() == Kind::Identifier) {
            const auto& name = expression.name();
            if (model_.getParameters().contains(name)) {
                auto result = parameterUnit(name);
                result.hasKnownOperand = result.unit.has_value();
                return result;
            }
            if (!isObservableName(name) && findZeroArgFunction(name) != nullptr) {
                auto result = userFunctionUnit(name);
                result.hasKnownOperand = result.unit.has_value();
                return result;
            }
            if (name == "time" || name == "TIME") {
                return {defaultTimeUnit(), true, false};
            }
            return {std::nullopt, false, true};
        }
        if (expression.kind() == Kind::ObservableRef) {
            if (expression.args().empty() && !isObservableName(expression.name()) &&
                findZeroArgFunction(expression.name()) != nullptr) {
                auto result = userFunctionUnit(expression.name());
                result.hasKnownOperand = result.unit.has_value();
                return result;
            }
            return {std::nullopt, false, true};
        }
        if (expression.kind() == Kind::TableFunction) {
            return {std::nullopt, false, true};
        }
        if (expression.kind() == Kind::Unary) {
            auto operand = expression.args().empty()
                               ? InferredUnit {}
                               : expressionUnit(expression.args().front(), entity);
            if (expression.name() == "!" || expression.name() == "~" ||
                lower(expression.name()) == "not") {
                auto dimensionless = model_.getUnitSystem().parse("dimensionless");
                return {dimensionless.unit, operand.hasKnownOperand, operand.hasUnknownOperand};
            }
            return operand;
        }
        if (expression.kind() == Kind::Binary) return binaryUnit(expression, entity);
        if (expression.kind() == Kind::Function) return functionUnit(expression, entity);
        return {std::nullopt, false, true};
    }

    InferredUnit binaryUnit(const ast::Expression& expression, const std::string& entity) {
        using Kind = ast::ExpressionKind;
        if (expression.args().size() < 2) return {};
        const auto lhs = expressionUnit(expression.args()[0], entity);
        const auto rhs = expressionUnit(expression.args()[1], entity);
        InferredUnit result;
        result.hasKnownOperand = lhs.hasKnownOperand || rhs.hasKnownOperand;
        result.hasUnknownOperand = lhs.hasUnknownOperand || rhs.hasUnknownOperand;
        const auto& op = expression.name();
        if (!lhs.unit.has_value() || !rhs.unit.has_value()) return result;

        const auto lowerOp = lower(op);
        if (op == "&&" || op == "||" || op == "^^" ||
            lowerOp == "and" || lowerOp == "or" || lowerOp == "xor") {
            result.unit = model_.getUnitSystem().parse("dimensionless").unit;
            return result;
        }

        if (op == "+" || op == "-" || op == "%" || op == "==" || op == "!=" || op == "~=" ||
            op == ">" || op == ">=" || op == "<" || op == "<=") {
            if (!units::dimensionallyCompatible(*lhs.unit, *rhs.unit)) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "cannot combine '" + units::formatUnit(*lhs.unit) +
                                  "' with '" + units::formatUnit(*rhs.unit) + "' using '" + op + "'");
                return result;
            }
            const auto conversion = units::conversionFactor(*lhs.unit, *rhs.unit, context_);
            if (!conversion) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "cannot convert '" + units::formatUnit(*rhs.unit) +
                                  "' to '" + units::formatUnit(*lhs.unit) + "': " +
                                  conversion.error);
                return result;
            }
            // Numeric evaluation does not rescale operands of additive or
            // relational operators, so combining differently scaled units
            // (e.g. `1 [s] + 1 [min]`) would silently add raw numbers without
            // conversion. Reject scale mismatches unless conversion factor == 1.
            if (lhs.hasKnownOperand && rhs.hasKnownOperand &&
                (!std::isfinite(*conversion.factor) ||
                 std::abs(*conversion.factor - 1.0) > 1e-12)) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "cannot combine differently scaled units '" +
                                  units::formatUnit(*lhs.unit) + "' and '" +
                                  units::formatUnit(*rhs.unit) + "' using '" + op +
                                  "' without explicit unit conversion");
                return result;
            }
            if (op == "==" || op == "!=" || op == "~=" || op == ">" || op == ">=" ||
                op == "<" || op == "<=") {
                result.unit = model_.getUnitSystem().parse("dimensionless").unit;
            } else {
                result.unit = lhs.unit;
            }
            return result;
        }
        if (op == "*") {
            try {
                result.unit = units::multiplyUnits(*lhs.unit, *rhs.unit);
            } catch (const std::exception& error) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity, error.what());
            }
        } else if (op == "/") {
            try {
                result.unit = units::divideUnits(*lhs.unit, *rhs.unit);
            } catch (const std::exception& error) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity, error.what());
            }
        } else if (op == "^" || op == "**") {
            if (!rhs.unit->isDimensionless()) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "unit exponent must be dimensionless");
                return result;
            }
            const auto extractLiteralExponent = [](const ast::Expression& expExpr,
                                                   double& value) -> bool {
                if (expExpr.kind() == Kind::Number) {
                    value = expExpr.numberValue();
                    return true;
                }
                if (expExpr.kind() == Kind::Unary && expExpr.args().size() == 1 &&
                    expExpr.args()[0].kind() == Kind::Number &&
                    (expExpr.name() == "-" || expExpr.name() == "+")) {
                    value = expExpr.args()[0].numberValue();
                    if (expExpr.name() == "-") value = -value;
                    return true;
                }
                return false;
            };
            double exponent = 0.0;
            if (!extractLiteralExponent(expression.args()[1], exponent)) {
                if (!lhs.unit->isDimensionless()) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                      "dimensionful powers require an integer literal exponent");
                } else {
                    result.unit = model_.getUnitSystem().parse("dimensionless").unit;
                }
                return result;
            }
            if (!std::isfinite(exponent) ||
                exponent < static_cast<double>(std::numeric_limits<int>::min()) ||
                exponent > static_cast<double>(std::numeric_limits<int>::max()) ||
                std::trunc(exponent) != exponent) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "unit exponents must be signed integers");
                return result;
            }
            const int integer = static_cast<int>(exponent);
            try {
                result.unit = units::powerUnit(*lhs.unit, integer);
            } catch (const std::exception& error) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity, error.what());
            }
        }
        return result;
    }

    InferredUnit functionUnit(const ast::Expression& expression, const std::string& entity) {
        const auto name = lower(expression.name());
        std::vector<InferredUnit> arguments;
        for (const auto& argument : expression.args()) arguments.push_back(expressionUnit(argument, entity));
        if (arguments.empty() && findZeroArgFunction(expression.name()) != nullptr) {
            auto result = userFunctionUnit(expression.name());
            result.hasKnownOperand = result.unit.has_value();
            return result;
        }
        InferredUnit result;
        for (const auto& argument : arguments) {
            result.hasKnownOperand = result.hasKnownOperand || argument.hasKnownOperand;
            result.hasUnknownOperand = result.hasUnknownOperand || argument.hasUnknownOperand;
        }
        const auto dimensionless = model_.getUnitSystem().parse("dimensionless").unit;
        if (name == "time" && arguments.empty()) {
            return {defaultTimeUnit(), true, false};
        }
        if (name == "abs") {
            if (!arguments.empty()) result.unit = arguments.front().unit;
            return result;
        }
        if (name == "min" || name == "max" || name == "avg" || name == "sum") {
            if (arguments.empty()) return result;
            result.unit = arguments.front().unit;
            for (std::size_t index = 1; index < arguments.size(); ++index) {
                if (result.unit.has_value() && arguments[index].unit.has_value() &&
                    !units::dimensionallyCompatible(*result.unit, *arguments[index].unit)) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                      "function '" + name + "' requires compatible argument units");
                } else if (result.unit.has_value() && arguments[index].unit.has_value()) {
                    const auto conv =
                        units::conversionFactor(*result.unit, *arguments[index].unit, context_);
                    if (!conv) {
                        addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                          "function '" + name +
                                          "' requires convertible argument units");
                    } else if (arguments.front().hasKnownOperand &&
                               arguments[index].hasKnownOperand &&
                               (!std::isfinite(*conv.factor) ||
                                std::abs(*conv.factor - 1.0) > 1e-12)) {
                        addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                          "function '" + name +
                                          "' cannot combine differently scaled argument units");
                    }
                }
            }
            return result;
        }
        if (name == "if") {
            if (arguments.size() != 3) return result;
            if (arguments[0].unit.has_value() && !arguments[0].unit->isDimensionless()) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "if condition must be dimensionless");
            }
            if (arguments[1].unit.has_value() && arguments[2].unit.has_value() &&
                !units::dimensionallyCompatible(*arguments[1].unit, *arguments[2].unit)) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "if branches must have compatible units");
            } else if (arguments[1].unit.has_value() && arguments[2].unit.has_value()) {
                const auto conv =
                    units::conversionFactor(*arguments[1].unit, *arguments[2].unit, context_);
                if (!conv) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                      "if branches must have convertible units");
                } else if (arguments[1].hasKnownOperand && arguments[2].hasKnownOperand &&
                           (!std::isfinite(*conv.factor) ||
                            std::abs(*conv.factor - 1.0) > 1e-12)) {
                    addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                      "if branches cannot have differently scaled units");
                }
            }
            result.unit = arguments[1].unit;
            return result;
        }
        static const std::set<std::string> dimensionlessFunctions = {
            "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
            "asinh", "acosh", "atanh", "exp", "ln", "log10", "log2"};
        if (dimensionlessFunctions.find(name) != dimensionlessFunctions.end()) {
            if (!arguments.empty() && arguments.front().unit.has_value() &&
                !arguments.front().unit->isDimensionless()) {
                addUnitDiagnostic(result_.diagnostics, Severity::Error, entity,
                                  "function '" + name + "' requires a dimensionless argument");
            }
            result.unit = dimensionless;
            return result;
        }
        // sqrt and arbitrary/user-defined functions need richer contracts than
        // the initial unit algebra currently carries.  Unknown functions stay
        // unknown rather than being silently treated as dimensionless.
        result.unit.reset();
        result.hasUnknownOperand = true;
        return result;
    }
};

} // namespace

UnitMode unitMode(const ast::Model& model) {
    const auto found = model.getOptions().find("units");
    if (found == model.getOptions().end()) {
        return hasUnitAnnotations(model) ? UnitMode::Permissive : UnitMode::Off;
    }
    const auto value = lower(stripQuotes(found->second));
    if (value == "off" || value.empty()) return UnitMode::Off;
    if (value == "permissive") return UnitMode::Permissive;
    if (value == "strict") return UnitMode::Strict;
    return UnitMode::Strict;
}

double timeUnitToSeconds(const ast::Model& model) {
    const auto it = model.getUnitDefaults().find("timeUnits");
    if (it == model.getUnitDefaults().end() || it->second.empty()) return 1.0;
    const auto parsed = model.getUnitSystem().parse(it->second);
    const auto second = model.getUnitSystem().parse("second");
    if (!parsed || !second) return 1.0;
    const auto conversion = units::conversionFactor(*parsed.unit, *second.unit);
    if (!conversion || !conversion.factor.has_value() ||
        !std::isfinite(*conversion.factor) || *conversion.factor <= 0.0) {
        return 1.0;
    }
    return *conversion.factor;
}

std::optional<double> resolveNumberPerQuantityUnit(
    const ast::Model& model,
    std::string* error) {
    const auto found = model.getOptions().find("NumberPerQuantityUnit");
    if (found == model.getOptions().end()) return std::nullopt;
    const std::string raw = trimWhitespace(stripQuotes(found->second));
    std::optional<double> value = parseNumericLiteral(raw);
    if (!value.has_value() && !raw.empty() && model.getParameters().contains(raw)) {
        if (model.getParameters().isTimeDependent(raw)) {
            if (error != nullptr) {
                *error = "NumberPerQuantityUnit parameter '" + raw + "' must be constant";
            }
            return std::nullopt;
        }
        try {
            value = model.getParameters().evaluate(raw, 0.0);
        } catch (...) {
            value.reset();
        }
    }
    if (!value.has_value()) {
        if (error != nullptr) *error = "NumberPerQuantityUnit must be numeric";
        return std::nullopt;
    }
    if (!std::isfinite(*value) || *value <= 0.0) {
        if (error != nullptr) *error = "NumberPerQuantityUnit must be finite and positive";
        return std::nullopt;
    }
    return value;
}

std::optional<double> resolveNumberPerQuantityUnit(
    const CompiledModel& model,
    std::string* error) {
    const auto found = model.metadata().options.find("NumberPerQuantityUnit");
    if (found == model.metadata().options.end()) return std::nullopt;
    const std::string raw = trimWhitespace(stripQuotes(found->second));
    std::optional<double> value = parseNumericLiteral(raw);
    if (!value.has_value() && !raw.empty()) {
        if (const auto paramId = model.symbols().resolveParameter(raw)) {
            const auto* param = model.parameter(*paramId);
            if (param != nullptr) {
                if (param->timeDependent) {
                    if (error != nullptr) {
                        *error = "NumberPerQuantityUnit parameter '" + raw + "' must be constant";
                    }
                    return std::nullopt;
                }
                value = param->constantValue;
            }
        }
    }
    if (!value.has_value()) {
        if (error != nullptr) *error = "NumberPerQuantityUnit must be numeric";
        return std::nullopt;
    }
    if (!std::isfinite(*value) || *value <= 0.0) {
        if (error != nullptr) *error = "NumberPerQuantityUnit must be finite and positive";
        return std::nullopt;
    }
    return value;
}

UnitAnalysisResult analyzeUnits(const ast::Model& model) {
    UnitAnalysisResult result;
    result.mode = unitMode(model);
    result.enabled = result.mode != UnitMode::Off || hasUnitAnnotations(model);
    result.timeUnitToSeconds = timeUnitToSeconds(model);
    if (result.mode == UnitMode::Strict) {
        const auto found = model.getOptions().find("units");
        if (found != model.getOptions().end() &&
            lower(stripQuotes(found->second)) != "strict") {
            addUnitDiagnostic(result.diagnostics, Severity::Error, "model",
                              "units option must be off, permissive, or strict");
        }
    }
    Analyzer analyzer(model, result);
    analyzer.run();
    return result;
}

std::optional<units::Unit> inferExpressionUnit(
    const ast::Model& model,
    const ast::Expression& expr) {
    UnitAnalysisResult result;
    result.mode = unitMode(model);
    result.enabled = true;
    result.timeUnitToSeconds = timeUnitToSeconds(model);
    Analyzer analyzer(model, result);
    analyzer.run();
    return analyzer.inferStandaloneExpression(expr);
}

} // namespace bng::compile
