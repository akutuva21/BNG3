#include "CompiledRule.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "SymbolTable.hpp"
#include "ast/Model.hpp"
#include "ast/ReactionRule.hpp"

namespace bng::compile {

namespace {

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

ModifierKind translateModifier(const std::string& rawModifier) {
    const auto modifier = lower(rawModifier);
    if (modifier == "deletemolecules") return ModifierKind::DeleteMolecules;
    if (modifier == "moveconnected") return ModifierKind::MoveConnected;
    if (modifier == "matchonce") return ModifierKind::MatchOnce;
    if (modifier == "totalrate") return ModifierKind::TotalRate;
    if (modifier.rfind("include_reactants(", 0) == 0) return ModifierKind::IncludeReactants;
    if (modifier.rfind("exclude_reactants(", 0) == 0) return ModifierKind::ExcludeReactants;
    if (modifier.rfind("include_products(", 0) == 0) return ModifierKind::IncludeProducts;
    if (modifier.rfind("exclude_products(", 0) == 0) return ModifierKind::ExcludeProducts;
    return ModifierKind::Unknown;
}

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::vector<std::string> splitTopLevel(const std::string& text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    int parentheses = 0;
    int brackets = 0;
    int braces = 0;
    char quote = '\0';
    bool escaped = false;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char character = text[index];
        if (quote != '\0') {
            if (escaped) {
                escaped = false;
            } else if (character == '\\') {
                escaped = true;
            } else if (character == quote) {
                quote = '\0';
            }
            continue;
        }
        if (character == '\'' || character == '"') {
            quote = character;
        } else if (character == '(') {
            ++parentheses;
        } else if (character == ')') {
            --parentheses;
        } else if (character == '[') {
            ++brackets;
        } else if (character == ']') {
            --brackets;
        } else if (character == '{') {
            ++braces;
        } else if (character == '}') {
            --braces;
        } else if (character == ',' && parentheses == 0 && brackets == 0 && braces == 0) {
            parts.push_back(trim(text.substr(start, index - start)));
            start = index + 1;
        }
    }
    parts.push_back(trim(text.substr(start)));
    return parts;
}

void addRuleDiagnostic(std::vector<Diagnostic>* diagnostics,
                       const std::string& ruleName,
                       const std::string& message) {
    if (diagnostics == nullptr) return;
    const auto duplicate = std::find_if(
        diagnostics->begin(), diagnostics->end(),
        [&](const Diagnostic& existing) {
            return existing.code == DiagnosticCode::InvalidModel &&
                   existing.severity == Severity::Error &&
                   existing.category == ValidationCategory::Rules &&
                   existing.entity == ruleName && existing.message == message;
        });
    if (duplicate != diagnostics->end()) return;
    Diagnostic diagnostic;
    diagnostic.code = DiagnosticCode::InvalidModel;
    diagnostic.severity = Severity::Error;
    diagnostic.category = ValidationCategory::Rules;
    diagnostic.entity = ruleName;
    diagnostic.message = message;
    diagnostics->push_back(std::move(diagnostic));
}

void parseFilter(const std::string& modifier,
                 const std::string& ruleName,
                 std::vector<CompiledFilter>& filters,
                 std::vector<Diagnostic>* diagnostics) {
    const auto open = modifier.find('(');
    const auto close = modifier.rfind(')');
    if (open == std::string::npos) return;

    if (close <= open || close != modifier.size() - 1) {
        addRuleDiagnostic(diagnostics, ruleName,
                          "malformed reaction filter modifier '" + modifier + "'");
        return;
    }

    const auto name = lower(trim(modifier.substr(0, open)));
    const bool known = name == "include_reactants" || name == "exclude_reactants" ||
                       name == "include_products" || name == "exclude_products";
    if (!known) return;

    const auto parts = splitTopLevel(modifier.substr(open + 1, close - open - 1));
    if (parts.size() < 2 || parts.front().empty()) {
        addRuleDiagnostic(diagnostics, ruleName,
                          "reaction filter modifier needs a pattern index and pattern: '" +
                              modifier + "'");
        return;
    }

    std::size_t consumed = 0;
    std::size_t patternIndex = 0;
    try {
        if (!std::all_of(parts.front().begin(), parts.front().end(), [](unsigned char c) {
                return std::isdigit(c) != 0;
            })) {
            throw std::invalid_argument("index");
        }
        const auto rawIndex = std::stoull(parts.front(), &consumed);
        if (consumed != parts.front().size() || rawIndex == 0 ||
            rawIndex > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
            throw std::invalid_argument("index");
        }
        patternIndex = static_cast<std::size_t>(rawIndex - 1);
    } catch (const std::exception&) {
        addRuleDiagnostic(diagnostics, ruleName,
                          "reaction filter index must be a positive integer: '" +
                              modifier + "'");
        return;
    }

    CompiledFilter filter;
    filter.include = name.rfind("include_", 0) == 0;
    filter.products = name.rfind("include_products", 0) == 0 ||
                      name.rfind("exclude_products", 0) == 0;
    filter.patternIndex = patternIndex;
    for (std::size_t index = 1; index < parts.size(); ++index) {
        if (parts[index].empty()) {
            addRuleDiagnostic(diagnostics, ruleName,
                              "reaction filter contains an empty pattern: '" + modifier + "'");
            return;
        }
        try {
            filter.sourcePatterns.push_back(parts[index]);
            filter.patterns.push_back(Pattern::parse(parts[index]));
        } catch (const std::invalid_argument& error) {
            addRuleDiagnostic(diagnostics, ruleName,
                              "invalid reaction filter pattern '" + parts[index] + "': " +
                                  error.what());
            return;
        }
    }
    // Coalesce repeated clauses targeting the same (include, products, patternIndex)
    // slot into one CompiledFilter so separate include_reactants(1, B())
    // include_reactants(1, C()) clauses are disjunctive (B OR C), matching BNG2.pl's
    // per-slot Rinclude/Pinclude/Rexclude/Pexclude lists and NetworkGenerator.
    auto existing = std::find_if(filters.begin(), filters.end(), [&](const CompiledFilter& f) {
        return f.include == filter.include && f.products == filter.products &&
               f.patternIndex == filter.patternIndex;
    });
    if (existing != filters.end()) {
        existing->sourcePatterns.insert(
            existing->sourcePatterns.end(),
            std::make_move_iterator(filter.sourcePatterns.begin()),
            std::make_move_iterator(filter.sourcePatterns.end()));
        existing->patterns.insert(
            existing->patterns.end(),
            std::make_move_iterator(filter.patterns.begin()),
            std::make_move_iterator(filter.patterns.end()));
    } else {
        filters.push_back(std::move(filter));
    }
}

void parseFilters(const ast::ReactionRule& rule,
                  std::vector<CompiledFilter>& filters,
                  std::vector<Diagnostic>* diagnostics) {
    filters.clear();
    for (const auto& modifier : rule.getModifiers()) {
        parseFilter(modifier, rule.getRuleName(), filters, diagnostics);
    }
}

MutationKind translateMutationKind(ast::ReactionRule::TransformOp::Type type) {
    using Type = ast::ReactionRule::TransformOp::Type;
    switch (type) {
    case Type::AddBond: return MutationKind::AddBond;
    case Type::DeleteBond: return MutationKind::DeleteBond;
    case Type::ChangeState: return MutationKind::ChangeState;
    case Type::AddMolecule: return MutationKind::AddMolecule;
    case Type::DeleteMolecule: return MutationKind::DeleteMolecule;
    }
    throw std::invalid_argument("unknown AST mutation kind");
}

PatternSiteRef siteRef(const ast::ReactionRule::ComponentRef& ref, PatternSide side) {
    return PatternSiteRef{side, ref.patternIndex, ref.moleculeIndex, ref.componentIndex};
}

PatternMoleculeRef moleculeRef(const ast::ReactionRule::ComponentRef& ref, PatternSide side) {
    return PatternMoleculeRef{side, ref.patternIndex, ref.moleculeIndex};
}

void addAffectedComponent(std::vector<PatternSiteRef>& refs, const PatternSiteRef& ref) {
    if (std::find(refs.begin(), refs.end(), ref) == refs.end()) refs.push_back(ref);
}

std::vector<CompiledLocalScope> collectLocalScopes(
    const ast::ReactionRule& rule,
    std::vector<Diagnostic>* diagnostics,
    PatternSide preferredSide) {
    std::vector<CompiledLocalScope> scopes;
    const auto collectSide = [&](const std::vector<std::string> &patterns,
                               PatternSide side) {
    for (std::size_t patternIndex = 0; patternIndex < patterns.size(); ++patternIndex) {
        const auto& pattern = patterns[patternIndex];
        const std::size_t leadingPatternStart = pattern.find_first_not_of(" \t\r\n");
        std::size_t leadingScopeStart = leadingPatternStart;
        if (leadingScopeStart != std::string::npos && pattern[leadingScopeStart] == '@') {
            std::size_t compEnd = leadingScopeStart + 1;
            while (compEnd < pattern.size() &&
                   (std::isalnum(static_cast<unsigned char>(pattern[compEnd])) ||
                    pattern[compEnd] == '_')) {
                ++compEnd;
            }
            if (compEnd > leadingScopeStart + 1 && compEnd < pattern.size() &&
                pattern[compEnd] == ':') {
                ++compEnd;
                if (compEnd < pattern.size() && pattern[compEnd] == ':') ++compEnd;
                while (compEnd < pattern.size() &&
                       (pattern[compEnd] == ' ' || pattern[compEnd] == '\t')) {
                    ++compEnd;
                }
                leadingScopeStart = compEnd;
            }
        }
        std::size_t moleculeIndex = 0;
        int depth = 0;
        for (std::size_t cursor = 0; cursor < pattern.size(); ++cursor) {
            const char ch = pattern[cursor];
            if (ch == '(') { ++depth; continue; }
            if (ch == ')') { --depth; continue; }
            if (ch == '.' && depth == 0) { ++moleculeIndex; continue; }
            if (ch != '%') continue;

            const std::size_t begin = cursor + 1;
            if (begin >= pattern.size() ||
                !(std::isalpha(static_cast<unsigned char>(pattern[begin])) ||
                  pattern[begin] == '_')) {
                // Numeric %1/%2 labels are mapping tags, not local-function scopes.
                continue;
            }
            std::size_t end = begin + 1;
            while (end < pattern.size() &&
                   (std::isalnum(static_cast<unsigned char>(pattern[end])) ||
                    pattern[end] == '_')) ++end;
            const std::string name = pattern.substr(begin, end - begin);
            const bool leadingSingleColonScope =
                (cursor == leadingPatternStart || cursor == leadingScopeStart) &&
                end < pattern.size() && pattern[end] == ':';
            const bool speciesScope = pattern.compare(end, 2, "::") == 0 ||
                                      leadingSingleColonScope;
            // Named component labels live inside a molecule's component list;
            // suffix tags are molecule-local, while a leading %x: / %x:: is
            // the SpeciesGraph label used by local functions.
            if (!speciesScope && depth != 0) {
                cursor = end - 1;
                continue;
            }
            CompiledLocalScope candidate;
            candidate.name = name;
            candidate.side = side;
        candidate.patternIndex = patternIndex;
            candidate.kind = speciesScope ? LocalScopeKind::Species : LocalScopeKind::Molecule;
            if (!speciesScope) candidate.moleculeOccurrence = moleculeIndex;

            const auto found = std::find_if(scopes.begin(), scopes.end(),
                [&](const auto& scope) { return scope.name == name; });
            if (found == scopes.end()) {
                scopes.push_back(std::move(candidate));
            } else if (found->side != candidate.side) {
                // A repeated tag may anchor both sides. Resolve each rule
                // direction against its own reactants: forward prefers the
                // source reactants, reverse prefers the source products.
                if (candidate.side == preferredSide &&
                    found->side != preferredSide) {
                    *found = std::move(candidate);
                }
        } else if (found->patternIndex != candidate.patternIndex ||
                       found->kind != candidate.kind ||
                       found->moleculeOccurrence != candidate.moleculeOccurrence) {
                addRuleDiagnostic(diagnostics, rule.getRuleName(),
                    "local scope identifier '" + name +
                    "' is ambiguous across reactant patterns/molecules");
            }
            cursor = end - 1;
        }
    }
  };
  collectSide(rule.getReactants(), PatternSide::Reactant);
  collectSide(rule.getProducts(), PatternSide::Product);
  return scopes;
}

std::vector<std::string> localScopeNames(const std::vector<CompiledLocalScope>& scopes) {
    std::vector<std::string> names;
    names.reserve(scopes.size());
    for (const auto& scope : scopes) names.push_back(scope.name);
    return names;
}

std::optional<StateId> resolveStateId(const PatternSiteDescriptor& site,
                                      const std::string& state,
                                      const ast::Model* model) {
    if (model == nullptr || !site.componentType.has_value() || state.empty()) return std::nullopt;
    const auto componentId = *site.componentType;
    if (!componentId.moleculeType.valid() ||
        componentId.moleculeType.value() >= model->getMoleculeTypes().size()) return std::nullopt;
    const auto& molecule = model->getMoleculeTypes()[componentId.moleculeType.value()];
    if (componentId.index >= molecule.getComponents().size()) return std::nullopt;
    const auto& states = molecule.getComponents()[componentId.index].allowedStates;
    const auto found = std::find(states.begin(), states.end(), state);
    if (found == states.end()) return std::nullopt;
    return StateId{componentId,
                   static_cast<std::size_t>(std::distance(states.begin(), found))};
}

const PatternSiteDescriptor* referencedSite(const std::vector<Pattern>& patterns,
                                            const PatternSiteRef& ref) {
    if (ref.patternIndex >= patterns.size()) return nullptr;
    const auto& molecules = patterns[ref.patternIndex].molecules();
    if (ref.moleculeIndex >= molecules.size()) return nullptr;
    if (ref.siteIndex >= molecules[ref.moleculeIndex].sites.size()) return nullptr;
    return &molecules[ref.moleculeIndex].sites[ref.siteIndex];
}

std::string sourceState(const std::vector<Pattern>& patterns, const PatternSiteRef& ref) {
    if (const auto* site = referencedSite(patterns, ref)) return site->stateConstraint;
    return {};
}

std::vector<CompiledFilter> reversedFilters(const std::vector<CompiledFilter>& filters) {
    auto result = filters;
    for (auto& filter : result) filter.products = !filter.products;
    return result;
}

bool resolvedExpressionHasDynamicRef(const ResolvedExpression& expr) {
    switch (expr.kind) {
    case ResolvedExpressionKind::TimeRef:
    case ResolvedExpressionKind::ObservableRef:
    case ResolvedExpressionKind::FunctionRef:
    case ResolvedExpressionKind::LocalRef:
    case ResolvedExpressionKind::ReactantCountRef:
    case ResolvedExpressionKind::TableFunction:
    case ResolvedExpressionKind::Unresolved:
        return true;
    case ResolvedExpressionKind::BuiltinCall:
        if (expr.builtin == BuiltinFunction::Time ||
            expr.builtin == BuiltinFunction::TableFunction) {
            return true;
        }
        break;
    default:
        break;
    }
    for (const auto& arg : expr.arguments) {
        if (resolvedExpressionHasDynamicRef(arg)) return true;
    }
    return false;
}

bool resolvedExpressionUsesLocal(const ResolvedExpression& expr, const std::string& localName) {
    if (expr.kind == ResolvedExpressionKind::LocalRef && expr.localName == localName) {
        return true;
    }
    for (const auto& arg : expr.arguments) {
        if (resolvedExpressionUsesLocal(arg, localName)) return true;
    }
    return false;
}

bool astExpressionUsesIdentifier(const ast::Expression& expr, const std::string& name) {
    if (expr.kind() == ast::ExpressionKind::Identifier && expr.name() == name) {
        return true;
    }
    for (const auto& arg : expr.args()) {
        if (astExpressionUsesIdentifier(arg, name)) return true;
    }
    return false;
}

void pruneUnusedLocalScopes(CompiledRuleDirection& direction,
                            const ast::Expression* rawRate) {
    if (!direction.rateLaw.has_value()) return;
    if (direction.rateLaw->kind == RateLawKind::FunctionProduct) return;
    const auto& resolved = direction.rateLaw->resolvedExpression();
    direction.localScopes.erase(
        std::remove_if(direction.localScopes.begin(), direction.localScopes.end(),
                       [&](const CompiledLocalScope& scope) {
                           if (resolvedExpressionUsesLocal(resolved, scope.name)) {
                               return false;
                           }
                           if (rawRate != nullptr &&
                               astExpressionUsesIdentifier(*rawRate, scope.name)) {
                               return false;
                           }
                           return true;
                       }),
        direction.localScopes.end());
}

// BNG2 RxnRule.pm: a reactant pattern whose molecules all map onto one product
// pattern (and vice versa) moves the whole species when both patterns carry
// distinct species-prefix compartments. Such transport is only defined between
// compartments of equal spatial dimension (volume->volume, surface->surface).
bool hasUnequalDimensionSpeciesTransport(const CompiledRuleDirection& direction,
                                         const ast::Model& model) {
    const auto dimensionOf = [&](const std::string& name) -> std::optional<int> {
        for (const auto& compartment : model.getCompartments()) {
            if (compartment.getName() == name) return compartment.getDimension();
        }
        return std::nullopt;
    };
    const auto& reactants = direction.reactantPatterns;
    const auto& products = direction.productPatterns;
    for (std::size_t rpi = 0; rpi < reactants.size(); ++rpi) {
        std::set<std::size_t> productPatterns;
        std::size_t mappedReactantMols = 0;
        for (const auto& [prodRef, reacRef] : direction.moleculeMappings) {
            if (reacRef.patternIndex != rpi) continue;
            productPatterns.insert(prodRef.patternIndex);
            ++mappedReactantMols;
        }
        const std::size_t molCount = reactants[rpi].molecules().size();
        if (molCount == 0 || mappedReactantMols != molCount || productPatterns.size() != 1) {
            continue;
        }
        const std::size_t ppi = *productPatterns.begin();
        if (ppi >= products.size() || products[ppi].molecules().size() != molCount) continue;
        const auto& reactant = reactants[rpi];
        const auto& product = products[ppi];
        if (!reactant.compartmentIsPrefix() || !product.compartmentIsPrefix()) continue;
        if (reactant.compartment().empty() || product.compartment().empty() ||
            reactant.compartment() == product.compartment()) {
            continue;
        }
        const auto dimR = dimensionOf(reactant.compartment());
        const auto dimP = dimensionOf(product.compartment());
        if (dimR && dimP && *dimR != *dimP) return true;
    }
    return false;
}

} // namespace

namespace detail {

class RuleCompiler {
public:
    static CompiledRule run(const ast::ReactionRule& rule,
                            const ast::Model* model,
                            const SymbolTable* symbols,
                            std::vector<Diagnostic>* diagnostics) {
        CompiledRule compiled;
        compiled.name_ = rule.getRuleName();
        compiled.label_ = rule.getLabel();
        compiled.conservativeInvalidation_ = rule.getOperations().empty();
        compiled.bidirectional_ = rule.isBidirectional();
        compiled.delayExpression_ = rule.getDelayExpression();
        compiled.nonConsuming_ = rule.isNonConsuming();
        compiled.absoluteFlux_ = rule.isAbsoluteFlux();
        if (compiled.delayExpression_.has_value()) {
            SymbolTable emptySymbols;
            const SymbolTable* syms = symbols != nullptr ? symbols : &emptySymbols;
            auto resolved = CompiledRateLaw::compile(*compiled.delayExpression_, *syms);
            if (diagnostics != nullptr) {
                diagnostics->insert(diagnostics->end(), resolved.diagnostics().begin(), resolved.diagnostics().end());
            }
            compiled.resolvedDelayExpression_ = resolved.resolvedExpression();
        }

        // Reservoir work must be statically evaluable: a time- or
        // observable-dependent drive would change the cycle affinity during a
        // trajectory, which no backend implements. Record the expression
        // either way so an unevaluable drive fails closed downstream rather
        // than silently becoming zero work.
        if (rule.hasDrivingWork()) {
            compiled.hasDrivingWork_ = true;
            compiled.drivingWorkExpression_ = rule.drivingWorkExpression().toString();
            bool driveIsDynamic = false;
            if (symbols != nullptr) {
                const auto resolvedDrive = model != nullptr
                    ? CompiledRateLaw::compile(
                          rule.drivingWorkExpression(), *symbols, {}, model->getFunctions())
                    : CompiledRateLaw::compile(rule.drivingWorkExpression(), *symbols);
                if (resolvedExpressionHasDynamicRef(resolvedDrive.resolvedExpression())) {
                    driveIsDynamic = true;
                }
            }
            if (!driveIsDynamic && model != nullptr &&
                model->getParameters().expressionIsTimeDependent(rule.drivingWorkExpression())) {
                driveIsDynamic = true;
            }
            if (!driveIsDynamic && model != nullptr) {
                try {
                    const double value = rule.drivingWorkExpression().evaluate(
                        [&](const std::string& name) -> double {
                            return model->getParameters().evaluate(name, 0.0);
                        }, 0.0);
                    if (std::isfinite(value)) {
                        compiled.drivingWorkValue_ = value;
                    }
                } catch (...) {
                    compiled.drivingWorkValue_.reset();
                }
            }
            if (!compiled.drivingWorkValue_.has_value()) {
                addRuleDiagnostic(diagnostics, rule.getRuleName(),
                                  "driven_by() work expression '" +
                                      compiled.drivingWorkExpression_ +
                                      "' is not statically evaluable");
            }
        }

        compiled.modifiers_.reserve(rule.getModifiers().size());
        for (const auto& modifier : rule.getModifiers()) {
            compiled.modifiers_.push_back(
                CompiledModifier{translateModifier(modifier), modifier});
        }

        parseFilters(rule, compiled.forward_.filters, diagnostics);
        if (model != nullptr && symbols != nullptr) {
            for (auto& filter : compiled.forward_.filters) {
                for (auto& pattern : filter.patterns) {
                    pattern.resolve(*model, *symbols, diagnostics);
                }
            }
        }

        compiled.forward_.reactantPatterns.reserve(rule.getReactantPatterns().size());
        for (const auto& pattern : rule.getReactantPatterns()) {
            if (model != nullptr && symbols != nullptr) {
                compiled.forward_.reactantPatterns.push_back(
                    Pattern::fromSpeciesGraph(pattern, *model, *symbols, diagnostics));
            } else {
                compiled.forward_.reactantPatterns.push_back(Pattern::fromSpeciesGraph(pattern));
            }
        }
        compiled.forward_.productPatterns.reserve(rule.getProductPatterns().size());
        for (const auto& pattern : rule.getProductPatterns()) {
            if (model != nullptr && symbols != nullptr) {
                compiled.forward_.productPatterns.push_back(
                    Pattern::fromSpeciesGraph(pattern, *model, *symbols, diagnostics));
            } else {
                compiled.forward_.productPatterns.push_back(Pattern::fromSpeciesGraph(pattern));
            }
        }

        for (const auto& filter : compiled.forward_.filters) {
            if (!filter.products) {
                if (filter.patternIndex >= compiled.forward_.reactantPatterns.size()) {
                    addRuleDiagnostic(
                        diagnostics, rule.getRuleName(),
                        "reactant filter pattern index " +
                            std::to_string(filter.patternIndex + 1) +
                            " is out of range (rule has " +
                            std::to_string(compiled.forward_.reactantPatterns.size()) +
                            " reactant pattern(s))");
                }
            } else {
                if (filter.patternIndex >= compiled.forward_.productPatterns.size()) {
                    addRuleDiagnostic(
                        diagnostics, rule.getRuleName(),
                        "product filter pattern index " +
                            std::to_string(filter.patternIndex + 1) +
                            " is out of range (rule has " +
                            std::to_string(compiled.forward_.productPatterns.size()) +
                            " product pattern(s))");
                }
            }
        }

        for (std::size_t index = 0; index < rule.getReactantPatterns().size(); ++index) {
            if (rule.deletesWholeReactantPattern(index))
                compiled.forward_.wholeSpeciesDeletions.push_back(index);
        }

        compiled.forward_.localScopes = collectLocalScopes(
            rule, diagnostics, PatternSide::Reactant);
        const auto rateLocalScopeNames = localScopeNames(compiled.forward_.localScopes);
        compiled.rateLaws_.reserve(rule.getRates().size());
        for (const auto& rate : rule.getRates()) {
            CompiledRateLaw compiledRate;
            if (symbols == nullptr) {
                compiledRate = CompiledRateLaw::compile(rate);
            } else if (model != nullptr) {
                compiledRate = CompiledRateLaw::compile(
                    rate, *symbols, rateLocalScopeNames, model->getFunctions());
            } else {
                compiledRate = CompiledRateLaw::compile(
                    rate, *symbols, rateLocalScopeNames);
            }
            if (diagnostics != nullptr) {
                diagnostics->insert(diagnostics->end(),
                                    compiledRate.diagnostics().begin(),
                                    compiledRate.diagnostics().end());
            }
            compiled.rateLaws_.push_back(std::move(compiledRate));
        }
        if (!compiled.rateLaws_.empty()) compiled.forward_.rateLaw = compiled.rateLaws_.front();
        const ast::Expression* forwardRawRate =
            rule.getRates().empty() ? nullptr : &rule.getRates().front();
        pruneUnusedLocalScopes(compiled.forward_, forwardRawRate);

        const bool anyArrheniusRate = std::any_of(
            compiled.rateLaws_.begin(), compiled.rateLaws_.end(),
            [](const CompiledRateLaw& rl) {
                return rl.kind == RateLawKind::ArrheniusEnergy;
            });
        if (compiled.bidirectional_ && compiled.rateLaws_.size() >= 2 && anyArrheniusRate) {
            const bool identicalArrhenius =
                compiled.rateLaws_.size() == 2 &&
                compiled.rateLaws_[0].kind == RateLawKind::ArrheniusEnergy &&
                compiled.rateLaws_[1].kind == RateLawKind::ArrheniusEnergy &&
                compiled.rateLaws_[0].sourceExpression == compiled.rateLaws_[1].sourceExpression;
            if (identicalArrhenius) {
                // Normalize identical duplicate bidirectional Arrhenius rates to a
                // single shared rate entry (phi forward, 1 - phi reverse).
                compiled.rateLaws_.pop_back();
            } else {
                addRuleDiagnostic(
                    diagnostics, rule.getRuleName(),
                    "Found second ratelaw, but Arrhenius rate law is sufficient for both directions");
            }
        }
        const bool hasTotalRateModifier = std::any_of(
            compiled.modifiers_.begin(), compiled.modifiers_.end(),
            [](const CompiledModifier& mod) {
                return mod.kind == ModifierKind::TotalRate;
            });
        const auto directionUsesLocalScope = [](const CompiledRuleDirection& dir) {
            if (!dir.rateLaw.has_value() || dir.localScopes.empty()) return false;
            const auto& resolved = dir.rateLaw->resolvedExpression();
            return std::any_of(
                dir.localScopes.begin(), dir.localScopes.end(),
                [&](const CompiledLocalScope& scope) {
                    return resolvedExpressionUsesLocal(resolved, scope.name);
                });
        };
        if (hasTotalRateModifier) {
            if (anyArrheniusRate) {
                addRuleDiagnostic(
                    diagnostics, rule.getRuleName(),
                    "TotalRate keyword is not compatible with Arrhenius type RateLaw");
            }
            for (const auto& rl : compiled.rateLaws_) {
                if (rl.kind == RateLawKind::MichaelisMenten) {
                    addRuleDiagnostic(
                        diagnostics, rule.getRuleName(),
                        "TotalRate keyword is not compatible with Michaelis-Menten (MM) type RateLaw");
                } else if (rl.kind == RateLawKind::Hill) {
                    addRuleDiagnostic(
                        diagnostics, rule.getRuleName(),
                        "TotalRate keyword is not compatible with Hill type RateLaw");
                } else if (rl.kind == RateLawKind::FunctionProduct) {
                    addRuleDiagnostic(
                        diagnostics, rule.getRuleName(),
                        "TotalRate keyword is not compatible with FunctionProduct type RateLaw");
                }
            }
            if (directionUsesLocalScope(compiled.forward_)) {
                addRuleDiagnostic(
                    diagnostics, rule.getRuleName(),
                    "TotalRate keyword is not compatible with local functions");
            }
        }

        compiled.forward_.hasPerPatternMatchOnce = rule.hasAnyPatternMatchOnce();
        compiled.forward_.reactantMatchOnce.resize(compiled.forward_.reactantPatterns.size(), false);
        for (std::size_t ri = 0; ri < compiled.forward_.reactantPatterns.size(); ++ri) {
            compiled.forward_.reactantMatchOnce[ri] = rule.isReactantMatchOnce(ri);
        }

        // Preserve resolved product->reactant identity maps. These mappings are
        // part of rule semantics and should not be rediscovered by each backend.
        compiled.moleculeMappings_.reserve(rule.getMoleculeMappings().size());
        compiled.forward_.moleculeMappings.reserve(rule.getMoleculeMappings().size());
        for (const auto& [product, reactant] : rule.getMoleculeMappings()) {
            const auto prodRef = moleculeRef(product, PatternSide::Product);
            const auto reacRef = moleculeRef(reactant, PatternSide::Reactant);
            compiled.moleculeMappings_.push_back({prodRef, reacRef});
            compiled.forward_.moleculeMappings.push_back({prodRef, reacRef});
        }
        if (model != nullptr &&
            hasUnequalDimensionSpeciesTransport(compiled.forward_, *model)) {
            addRuleDiagnostic(
                diagnostics, rule.getRuleName(),
                "Reaction Rule attempts to transfer a species between compartments "
                "of non-equal SpatialDimensions");
        }
        for (const auto& [product, reactant] : rule.getComponentMappings()) {
            compiled.componentMappings_.push_back({
                siteRef(product, PatternSide::Product),
                siteRef(reactant, PatternSide::Reactant)});
        }

        compiled.forward_.mutations.reserve(rule.getOperations().size());
        for (const auto& operation : rule.getOperations()) {
            MutationSignature mutation;
            mutation.kind = translateMutationKind(operation.type);
            mutation.source = siteRef(operation.source, PatternSide::Reactant);
            mutation.partner = siteRef(operation.partner, PatternSide::Reactant);
            mutation.molecule = PatternMoleculeRef{
                operation.type == ast::ReactionRule::TransformOp::Type::AddMolecule
                    ? PatternSide::Product : PatternSide::Reactant,
                operation.patternIndex,
                operation.moleculeIndex};
            mutation.newState = operation.newState;
            if (mutation.kind == MutationKind::ChangeState) {
                if (const auto* site = referencedSite(compiled.forward_.reactantPatterns,
                                                      mutation.source)) {
                    mutation.newStateId = resolveStateId(*site, mutation.newState, model);
                }
            }
            compiled.forward_.mutations.push_back(std::move(mutation));

            using Type = ast::ReactionRule::TransformOp::Type;
            switch (operation.type) {
            case Type::AddBond:
            case Type::DeleteBond:
                addAffectedComponent(compiled.affectedComponents_,
                                     siteRef(operation.source, PatternSide::Reactant));
                addAffectedComponent(compiled.affectedComponents_,
                                     siteRef(operation.partner, PatternSide::Reactant));
                break;
            case Type::ChangeState:
                addAffectedComponent(compiled.affectedComponents_,
                                     siteRef(operation.source, PatternSide::Reactant));
                break;
            case Type::AddMolecule:
            case Type::DeleteMolecule:
                compiled.conservativeInvalidation_ = true;
                break;
            }
        }
        compiled.forward_.transformationsComplete = true;
        // The legacy execution engine has a small class of product-only edits
        // that are not exposed through ReactionRule::getOperations(): setting a
        // state when the reactant site was unconstrained, or forcing an
        // otherwise-unconstrained site free. Detect those cases here for both
        // directions so strict compiled backends never assume an incomplete
        // mutation program is a valid no-op.
        const auto checkProductOnlyEdits = [&](CompiledRuleDirection& direction,
                                               bool reverseDirection) {
            for (const auto& [productRefRaw, reactantRefRaw] : compiled.componentMappings_) {
                const auto& dirProductRaw = reverseDirection ? reactantRefRaw : productRefRaw;
                const auto& dirReactantRaw = reverseDirection ? productRefRaw : reactantRefRaw;
                const PatternSiteRef productRef{PatternSide::Product,
                                                dirProductRaw.patternIndex,
                                                dirProductRaw.moleculeIndex,
                                                dirProductRaw.siteIndex};
                const PatternSiteRef reactantRef{PatternSide::Reactant,
                                                 dirReactantRaw.patternIndex,
                                                 dirReactantRaw.moleculeIndex,
                                                 dirReactantRaw.siteIndex};
                const auto* productSite = referencedSite(direction.productPatterns,
                                                         productRef);
                const auto* reactantSite = referencedSite(direction.reactantPatterns,
                                                          reactantRef);
                if (productSite == nullptr || reactantSite == nullptr) {
                    direction.transformationsComplete = false;
                    continue;
                }

                const bool hasStateMutation = std::any_of(
                    direction.mutations.begin(), direction.mutations.end(),
                    [&](const auto& mutation) {
                        return mutation.kind == MutationKind::ChangeState &&
                               mutation.source == reactantRef;
                    });
                if (productSite->stateConstraintResolved.kind == StateConstraintKind::Exact) {
                    const bool sameExactState =
                        reactantSite->stateConstraintResolved.kind == StateConstraintKind::Exact &&
                        reactantSite->stateConstraintResolved.exact ==
                            productSite->stateConstraintResolved.exact;
                    if (!sameExactState && !hasStateMutation)
                        direction.transformationsComplete = false;
                }

                const bool productForcesFree = [&]() {
                    if (!productSite->bondConstraints.empty()) {
                        return std::any_of(productSite->bondConstraints.begin(),
                                           productSite->bondConstraints.end(),
                                           [](const auto& bond) {
                                               return bond.kind == BondConstraintKind::Unbound;
                                           });
                    }
                    return productSite->bondKind == BondConstraintKind::Unbound;
                }();
                const bool reactantAlreadyFree = [&]() {
                    if (!reactantSite->bondConstraints.empty()) {
                        return std::any_of(reactantSite->bondConstraints.begin(),
                                           reactantSite->bondConstraints.end(),
                                           [](const auto& bond) {
                                               return bond.kind == BondConstraintKind::Unbound;
                                           });
                    }
                    return reactantSite->bondKind == BondConstraintKind::Unbound;
                }();
                const bool hasDeleteBondMutation = std::any_of(
                    direction.mutations.begin(), direction.mutations.end(),
                    [&](const auto& mutation) {
                        return mutation.kind == MutationKind::DeleteBond &&
                               (mutation.source == reactantRef || mutation.partner == reactantRef);
                    });
                if (productForcesFree && !reactantAlreadyFree && !hasDeleteBondMutation)
                    direction.transformationsComplete = false;
            }
        };
        checkProductOnlyEdits(compiled.forward_, false);
        std::sort(compiled.affectedComponents_.begin(), compiled.affectedComponents_.end());

        if (compiled.bidirectional_) {
            CompiledRuleDirection reverse;
            reverse.reactantPatterns = compiled.forward_.productPatterns;
            reverse.productPatterns = compiled.forward_.reactantPatterns;
            reverse.hasPerPatternMatchOnce = rule.hasAnyPatternMatchOnce();
            reverse.reactantMatchOnce.resize(reverse.reactantPatterns.size(), false);
            for (std::size_t ri = 0; ri < reverse.reactantPatterns.size(); ++ri) {
                reverse.reactantMatchOnce[ri] = rule.isProductMatchOnce(ri);
            }
            reverse.filters = reversedFilters(compiled.forward_.filters);
            reverse.moleculeMappings.reserve(compiled.moleculeMappings_.size());
            for (const auto& [fwdProd, fwdReac] : compiled.moleculeMappings_) {
                reverse.moleculeMappings.push_back({
                    PatternMoleculeRef{PatternSide::Product, fwdReac.patternIndex,
                                       fwdReac.moleculeIndex},
                    PatternMoleculeRef{PatternSide::Reactant, fwdProd.patternIndex,
                                       fwdProd.moleculeIndex}});
            }
            // Compile reverse scopes from the source products first so tags
            // shared across both sides bind to reverse reactants. Then flip
            // side labels into the reverse direction's coordinate system.
            reverse.localScopes = collectLocalScopes(
                rule, diagnostics, PatternSide::Product);
            for (auto& scope : reverse.localScopes) {
                scope.side = scope.side == PatternSide::Reactant
                    ? PatternSide::Product
                    : PatternSide::Reactant;
            }
      // A reversible BNGL rule with one rate law uses that same law for
      // both directions (for example, a single Arrhenius expression).
      // Keep an explicit second rate when present, but do not silently
      // turn the reverse direction into a zero-rate reaction.
            if (compiled.rateLaws_.size() >= 2) {
                reverse.rateLaw = compiled.rateLaws_[1];
            } else if (!compiled.rateLaws_.empty()) {
                reverse.rateLaw = compiled.rateLaws_.front();
            }
            const ast::Expression* reverseRawRate =
                rule.getRates().size() >= 2
                    ? &rule.getRates()[1]
                    : (rule.getRates().empty() ? nullptr : &rule.getRates().front());
            pruneUnusedLocalScopes(reverse, reverseRawRate);
            reverse.transformationsComplete = true;

            auto productSiteForReactant = [&](const PatternSiteRef& reactantRef)
                -> std::optional<PatternSiteRef> {
                for (const auto& [product, reactant] : compiled.componentMappings_) {
                    if (reactant.patternIndex == reactantRef.patternIndex &&
                        reactant.moleculeIndex == reactantRef.moleculeIndex &&
                        reactant.siteIndex == reactantRef.siteIndex) {
                        return PatternSiteRef{PatternSide::Reactant,
                                              product.patternIndex,
                                              product.moleculeIndex,
                                              product.siteIndex};
                    }
                }
                return std::nullopt;
            };

            for (const auto& forwardMutation : compiled.forward_.mutations) {
                MutationSignature inverse;
                switch (forwardMutation.kind) {
                case MutationKind::AddBond:
                case MutationKind::DeleteBond: {
                    const auto source = productSiteForReactant(forwardMutation.source);
                    const auto partner = productSiteForReactant(forwardMutation.partner);
                    if (!source.has_value() || !partner.has_value()) {
                        reverse.transformationsComplete = false;
                        continue;
                    }
                    inverse.kind = forwardMutation.kind == MutationKind::AddBond
                        ? MutationKind::DeleteBond : MutationKind::AddBond;
                    inverse.source = *source;
                    inverse.partner = *partner;
                    break;
                }
                case MutationKind::ChangeState: {
                    const auto source = productSiteForReactant(forwardMutation.source);
                    if (!source.has_value()) {
                        reverse.transformationsComplete = false;
                        continue;
                    }
                    inverse.kind = MutationKind::ChangeState;
                    inverse.source = *source;
                    inverse.newState = sourceState(compiled.forward_.reactantPatterns,
                                                   forwardMutation.source);
                    if (inverse.newState.empty() || inverse.newState == "?") {
                        reverse.transformationsComplete = false;
                        addRuleDiagnostic(
                            diagnostics, rule.getRuleName(),
                            "bidirectional rule has ambiguous reverse state change: "
                            "reactant site has wildcard or unspecified state");
                        continue;
                    }
                    if (const auto* site = referencedSite(reverse.reactantPatterns,
                                                          inverse.source)) {
                        inverse.newStateId = resolveStateId(*site, inverse.newState, model);
                    }
                    break;
                }
                case MutationKind::AddMolecule:
                    inverse.kind = MutationKind::DeleteMolecule;
                    inverse.molecule = PatternMoleculeRef{
                        PatternSide::Reactant,
                        forwardMutation.molecule.patternIndex,
                        forwardMutation.molecule.moleculeIndex};
                    break;
                case MutationKind::DeleteMolecule:
                    inverse.kind = MutationKind::AddMolecule;
                    inverse.molecule = PatternMoleculeRef{
                        PatternSide::Product,
                        forwardMutation.molecule.patternIndex,
                        forwardMutation.molecule.moleculeIndex};
                    break;
                }
                reverse.mutations.push_back(std::move(inverse));
            }

            for (const auto& modifier : compiled.modifiers_) {
                if (modifier.kind == ModifierKind::Unknown) {
                    reverse.transformationsComplete = false;
                }
            }
            checkProductOnlyEdits(reverse, true);
            if (hasTotalRateModifier && directionUsesLocalScope(reverse)) {
                addRuleDiagnostic(
                    diagnostics, rule.getRuleName(),
                    "TotalRate keyword is not compatible with local functions");
            }
            // Reverse mutations are rebuilt in reverse coordinates. Resolve
            // their default whole-pattern deletion just as for the forward rule.
            if (std::none_of(compiled.modifiers_.begin(), compiled.modifiers_.end(),
                            [](const auto& modifier) {
                                return modifier.kind == ModifierKind::DeleteMolecules;
                            })) {
                for (std::size_t index = 0; index < reverse.reactantPatterns.size(); ++index) {
                    std::set<std::size_t> deleted;
                    for (const auto& mutation : reverse.mutations) {
                        if (mutation.kind == MutationKind::DeleteMolecule &&
                            mutation.molecule.patternIndex == index)
                            deleted.insert(mutation.molecule.moleculeIndex);
                    }
                    const auto count = reverse.reactantPatterns[index].molecules().size();
                    if (ast::ReactionRule::removesWholeSpecies(
                            false, count, deleted.size(),
                            reverse.productPatterns.empty() && reverse.mutations.empty()))
                        reverse.wholeSpeciesDeletions.push_back(index);
                }
            }
            compiled.reverse_ = std::move(reverse);
        }

        return compiled;
    }
};

} // namespace detail

CompiledRule CompiledRule::compile(const ast::ReactionRule& rule) {
    return detail::RuleCompiler::run(rule, nullptr, nullptr, nullptr);
}

CompiledRule CompiledRule::compile(const ast::ReactionRule& rule,
                                   const SymbolTable& symbols,
                                   std::vector<Diagnostic>* diagnostics) {
    return detail::RuleCompiler::run(rule, nullptr, &symbols, diagnostics);
}

CompiledRule CompiledRule::compile(const ast::ReactionRule& rule,
                                   const ast::Model& model,
                                   const SymbolTable& symbols,
                                   std::vector<Diagnostic>* diagnostics) {
    return detail::RuleCompiler::run(rule, &model, &symbols, diagnostics);
}

namespace {

std::string effectivePatternCompartment(const Pattern& pat,
                                        const PatternMoleculeDescriptor& mol) {
    return !mol.compartment.empty() ? mol.compartment : pat.compartment();
}

std::vector<PatternBondDescriptor> normalizedSiteBonds(
    const PatternSiteDescriptor& site) {
    if (!site.bondConstraints.empty()) return site.bondConstraints;
    return {{site.bondConstraint, site.bondKind, site.bondGroup}};
}

BondConstraintKind normalizedBondKind(BondConstraintKind kind) {
    return kind == BondConstraintKind::Unspecified
        ? BondConstraintKind::Unbound
        : kind;
}

std::pair<std::vector<BondConstraintKind>, std::size_t> siteBondSignature(
    const PatternSiteDescriptor& site) {
    std::vector<BondConstraintKind> nonExact;
    std::size_t exactCount = 0;
    for (const auto& bond : normalizedSiteBonds(site)) {
        const auto kind = normalizedBondKind(bond.kind);
        if (kind == BondConstraintKind::Exact) {
            ++exactCount;
        } else {
            nonExact.push_back(kind);
        }
    }
    std::sort(nonExact.begin(), nonExact.end());
    return {std::move(nonExact), exactCount};
}

bool sitesIsomorphismCompatible(const PatternSiteDescriptor& a,
                                const PatternSiteDescriptor& b) {
    return a.componentName == b.componentName &&
           a.stateConstraint == b.stateConstraint &&
           a.label == b.label &&
           siteBondSignature(a) == siteBondSignature(b);
}

using BondEndpoint = std::pair<std::size_t, std::size_t>;
using BondTopology = std::vector<std::vector<BondEndpoint>>;

BondTopology patternExactBondTopology(const Pattern& pat) {
    std::map<std::size_t, std::vector<BondEndpoint>> groups;
    const auto& mols = pat.molecules();
    for (std::size_t mi = 0; mi < mols.size(); ++mi) {
        for (std::size_t si = 0; si < mols[mi].sites.size(); ++si) {
            for (const auto& bond : normalizedSiteBonds(mols[mi].sites[si])) {
                if (normalizedBondKind(bond.kind) == BondConstraintKind::Exact) {
                    groups[bond.group.value].emplace_back(mi, si);
                }
            }
        }
    }
    BondTopology topo;
    topo.reserve(groups.size());
    for (auto& [groupId, endpoints] : groups) {
        (void)groupId;
        std::sort(endpoints.begin(), endpoints.end());
        topo.push_back(std::move(endpoints));
    }
    std::sort(topo.begin(), topo.end());
    return topo;
}

struct PatternIso {
    std::vector<std::size_t> molMap;
    std::vector<std::vector<std::size_t>> siteMap;
};

PatternIso identityPatternIso(const Pattern& pat) {
    PatternIso iso;
    const auto& mols = pat.molecules();
    iso.molMap.resize(mols.size());
    std::iota(iso.molMap.begin(), iso.molMap.end(), 0);
    iso.siteMap.resize(mols.size());
    for (std::size_t mi = 0; mi < mols.size(); ++mi) {
        iso.siteMap[mi].resize(mols[mi].sites.size());
        std::iota(iso.siteMap[mi].begin(), iso.siteMap[mi].end(), 0);
    }
    return iso;
}

std::vector<PatternIso> enumeratePatternIsomorphisms(const Pattern& a,
                                                     const Pattern& b,
                                                     std::size_t maxIsos) {
    std::vector<PatternIso> results;
    const auto& ma = a.molecules();
    const auto& mb = b.molecules();
    const std::size_t mCount = ma.size();
    if (mCount != mb.size()) return results;
    if (mCount > 1) {
        if (a.compartmentIsPrefix() != b.compartmentIsPrefix()) return results;
        if (a.compartmentIsPrefix() && a.compartment() != b.compartment()) {
            return results;
        }
    }

    const auto topoA = patternExactBondTopology(a);
    const auto topoB = patternExactBondTopology(b);
    if (topoA.size() != topoB.size()) return results;

    std::vector<std::size_t> molMap(mCount, 0);
    std::vector<bool> usedMol(mCount, false);
    std::vector<std::vector<std::size_t>> siteMap(mCount);

    const auto checkExactBonds = [&]() -> bool {
        if (topoA.empty()) return true;
        BondTopology mapped;
        mapped.reserve(topoA.size());
        for (const auto& group : topoA) {
            std::vector<BondEndpoint> mappedGroup;
            mappedGroup.reserve(group.size());
            for (const auto& [mi, si] : group) {
                mappedGroup.emplace_back(molMap[mi], siteMap[mi][si]);
            }
            std::sort(mappedGroup.begin(), mappedGroup.end());
            mapped.push_back(std::move(mappedGroup));
        }
        std::sort(mapped.begin(), mapped.end());
        return mapped == topoB;
    };

    const auto searchSites = [&](const auto& selfSites,
                                 std::size_t mi,
                                 std::size_t si,
                                 std::vector<bool>& usedSite,
                                 const auto& nextMol) -> void {
        if (results.size() >= maxIsos) return;
        const auto& sitesA = ma[mi].sites;
        const auto& sitesB = mb[molMap[mi]].sites;
        if (si == sitesA.size()) {
            nextMol();
            return;
        }
        for (std::size_t sj = 0; sj < sitesB.size(); ++sj) {
            if (usedSite[sj]) continue;
            if (!sitesIsomorphismCompatible(sitesA[si], sitesB[sj])) continue;
            usedSite[sj] = true;
            siteMap[mi][si] = sj;
            selfSites(selfSites, mi, si + 1, usedSite, nextMol);
            usedSite[sj] = false;
            if (results.size() >= maxIsos) return;
        }
    };

    const auto searchMols = [&](const auto& selfMols, std::size_t mi) -> void {
        if (results.size() >= maxIsos) return;
        if (mi == mCount) {
            if (checkExactBonds()) {
                results.push_back(PatternIso{molMap, siteMap});
            }
            return;
        }
        const auto& molA = ma[mi];
        const std::string compA = effectivePatternCompartment(a, molA);
        for (std::size_t mj = 0; mj < mCount; ++mj) {
            if (usedMol[mj]) continue;
            const auto& molB = mb[mj];
            if (molA.moleculeType != molB.moleculeType ||
                molA.sites.size() != molB.sites.size() ||
                compA != effectivePatternCompartment(b, molB)) {
                continue;
            }
            usedMol[mj] = true;
            molMap[mi] = mj;
            siteMap[mi].assign(molA.sites.size(), 0);
            std::vector<bool> usedSite(molB.sites.size(), false);
            searchSites(searchSites, mi, 0, usedSite, [&]() {
                selfMols(selfMols, mi + 1);
            });
            usedMol[mj] = false;
            if (results.size() >= maxIsos) return;
        }
    };

    searchMols(searchMols, 0);
    return results;
}

bool arePatternsIsomorphic(const Pattern& a, const Pattern& b) {
    return !enumeratePatternIsomorphisms(a, b, 1).empty();
}

bool filterPatternListsMatch(const std::vector<Pattern>& a,
                             const std::vector<Pattern>& b) {
    if (a.size() != b.size()) return false;
    std::vector<bool> matched(b.size(), false);
    for (const auto& pa : a) {
        bool found = false;
        for (std::size_t j = 0; j < b.size(); ++j) {
            if (matched[j]) continue;
            if (pa == b[j] || arePatternsIsomorphic(pa, b[j])) {
                matched[j] = true;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

} // namespace

double CompiledRuleDirection::wholeReactantPermutationFactor(
    bool reactionCenterOnly) const noexcept {
    try {
        const std::size_t n = reactantPatterns.size();
        if (n < 2 || n > 8 || !transformationsComplete) return 1.0;

        // An added molecule that shares a product pattern with surviving
        // reactant molecules may bond asymmetrically to one specific reactant
        // via new-molecule bonds. A product pattern consisting purely of newly
        // added molecules is disjoint from all reactants and preserves symmetry.
        std::vector<std::set<std::size_t>> addedInProduct(productPatterns.size());
        for (const auto& mutation : mutations) {
            if (mutation.kind == MutationKind::AddMolecule &&
                mutation.molecule.side == PatternSide::Product &&
                mutation.molecule.patternIndex < productPatterns.size()) {
                addedInProduct[mutation.molecule.patternIndex].insert(
                    mutation.molecule.moleculeIndex);
            }
        }
        for (std::size_t pIdx = 0; pIdx < productPatterns.size(); ++pIdx) {
            const std::size_t addedCount = addedInProduct[pIdx].size();
            if (addedCount > 0 &&
                addedCount < productPatterns[pIdx].molecules().size()) {
                return 1.0;
            }
        }

        std::vector<bool> wholeDeleted(n, false);
        for (const std::size_t idx : wholeSpeciesDeletions) {
            if (idx < n) wholeDeleted[idx] = true;
        }
        const auto isReactantMolDeleted = [&](std::size_t pi, std::size_t mi) -> bool {
            if (wholeDeleted[pi]) return true;
            return std::any_of(mutations.begin(), mutations.end(), [&](const auto& m) {
                return m.kind == MutationKind::DeleteMolecule &&
                       m.molecule.side == PatternSide::Reactant &&
                       m.molecule.patternIndex == pi &&
                       m.molecule.moleculeIndex == mi;
            });
        };

        bool hasSurvivingReactant = false;
        for (std::size_t pi = 0; pi < n && !hasSurvivingReactant; ++pi) {
            for (std::size_t mi = 0; mi < reactantPatterns[pi].molecules().size(); ++mi) {
                if (!isReactantMolDeleted(pi, mi)) {
                    hasSurvivingReactant = true;
                    break;
                }
            }
        }

        using MolKey = std::pair<std::size_t, std::size_t>;
        std::map<MolKey, MolKey> reactantToProduct;
        std::vector<std::vector<MolKey>> productSurvivingReactants(
            productPatterns.size());
        for (const auto& [prodRef, reacRef] : moleculeMappings) {
            if (prodRef.side == PatternSide::Product &&
                reacRef.side == PatternSide::Reactant &&
                prodRef.patternIndex < productPatterns.size() &&
                prodRef.moleculeIndex <
                    productPatterns[prodRef.patternIndex].molecules().size() &&
                reacRef.patternIndex < n &&
                reacRef.moleculeIndex <
                    reactantPatterns[reacRef.patternIndex].molecules().size()) {
                const MolKey rk{reacRef.patternIndex, reacRef.moleculeIndex};
                const MolKey pk{prodRef.patternIndex, prodRef.moleculeIndex};
                reactantToProduct[rk] = pk;
                productSurvivingReactants[prodRef.patternIndex].push_back(rk);
            }
        }

        bool allSurvivingMapped =
            !hasSurvivingReactant || productPatterns.empty() ||
            !reactantToProduct.empty();
        if (allSurvivingMapped && hasSurvivingReactant && !productPatterns.empty()) {
            for (std::size_t pi = 0; pi < n && allSurvivingMapped; ++pi) {
                for (std::size_t mi = 0; mi < reactantPatterns[pi].molecules().size(); ++mi) {
                    if (!isReactantMolDeleted(pi, mi) &&
                        reactantToProduct.find(MolKey{pi, mi}) ==
                            reactantToProduct.end()) {
                        allSurvivingMapped = false;
                        break;
                    }
                }
            }
        }

        const bool hasProductFilters = std::any_of(
            filters.begin(), filters.end(), [](const auto& f) { return f.products; });
        if (!allSurvivingMapped) {
            if (!reactionCenterOnly && hasProductFilters && productPatterns.size() > 1) return 1.0;
            // Conservative compartment fallback when provenance mappings are absent.
            std::vector<std::pair<std::string, std::string>> survivingReactants;
            std::vector<std::pair<std::string, std::string>> nonAddedProducts;
            bool anyCompartment = false;
            for (std::size_t pi = 0; pi < n; ++pi) {
                const auto& pat = reactantPatterns[pi];
                if (!pat.compartment().empty()) anyCompartment = true;
                for (std::size_t mi = 0; mi < pat.molecules().size(); ++mi) {
                    const auto& mol = pat.molecules()[mi];
                    if (!mol.compartment.empty()) anyCompartment = true;
                    if (!isReactantMolDeleted(pi, mi)) {
                        survivingReactants.emplace_back(
                            mol.moleculeType, effectivePatternCompartment(pat, mol));
                    }
                }
            }
            for (std::size_t pi = 0; pi < productPatterns.size(); ++pi) {
                const auto& pat = productPatterns[pi];
                if (!pat.compartment().empty()) anyCompartment = true;
                for (std::size_t mi = 0; mi < pat.molecules().size(); ++mi) {
                    const auto& mol = pat.molecules()[mi];
                    if (!mol.compartment.empty()) anyCompartment = true;
                    if (addedInProduct[pi].count(mi) == 0) {
                        nonAddedProducts.emplace_back(
                            mol.moleculeType, effectivePatternCompartment(pat, mol));
                    }
                }
            }
            if (anyCompartment) {
                std::sort(survivingReactants.begin(), survivingReactants.end());
                std::sort(nonAddedProducts.begin(), nonAddedProducts.end());
                if (survivingReactants != nonAddedProducts) return 1.0;
            }
        }

        using CompSig = std::pair<std::string, std::string>;
        std::vector<std::vector<std::optional<CompSig>>> targetComp(n);
        if (allSurvivingMapped && !productPatterns.empty()) {
            for (std::size_t pi = 0; pi < n; ++pi) {
                const std::size_t mc = reactantPatterns[pi].molecules().size();
                targetComp[pi].resize(mc);
                for (std::size_t mi = 0; mi < mc; ++mi) {
                    const auto it = reactantToProduct.find(MolKey{pi, mi});
                    if (it != reactantToProduct.end()) {
                        const auto [pPatIdx, pMolIdx] = it->second;
                        const auto& pPat = productPatterns[pPatIdx];
                        const auto& pMol = pPat.molecules()[pMolIdx];
                        const std::string speciesComp =
                            (pPat.molecules().size() > 1 && pPat.compartmentIsPrefix())
                                ? pPat.compartment()
                                : std::string{};
                        targetComp[pi][mi] = CompSig{
                            effectivePatternCompartment(pPat, pMol), speciesComp};
                    }
                }
            }
        }

        // In legacy XML mode, any reactant pattern bound to a scoped function is pinned.
        // In canonical BioNetGen reaction-center symmetry (reactionCenterOnly),
        // %tag scopes and per-pattern {MatchOnce} do not alter reaction-center symmetry.
        std::vector<bool> pinned(n, false);
        if (!reactionCenterOnly) {
            for (const auto& scope : localScopes) {
                if (scope.side == PatternSide::Reactant && scope.patternIndex < n) {
                    pinned[scope.patternIndex] = true;
                }
            }
        }

        // Group isomorphic, unpinned reactant patterns into equivalence classes.
        std::vector<std::vector<std::size_t>> classes;
        std::vector<bool> assigned(n, false);
        for (std::size_t i = 0; i < n; ++i) {
            if (assigned[i] || pinned[i]) continue;
            std::vector<std::size_t> group = {i};
            assigned[i] = true;
            for (std::size_t j = i + 1; j < n; ++j) {
                if (!assigned[j] && !pinned[j] &&
                    wholeDeleted[i] == wholeDeleted[j] &&
                    (reactionCenterOnly ||
                     reactantPatterns[i].isMatchOnce() == reactantPatterns[j].isMatchOnce()) &&
                    arePatternsIsomorphic(reactantPatterns[i], reactantPatterns[j])) {
                    group.push_back(j);
                    assigned[j] = true;
                }
            }
            if (group.size() > 1) {
                classes.push_back(std::move(group));
            }
        }
        if (classes.empty()) return 1.0;

        constexpr std::size_t kMaxIsosPerPair = 64;
        std::vector<PatternIso> identities;
        identities.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            identities.push_back(identityPatternIso(reactantPatterns[i]));
        }
        std::map<std::pair<std::size_t, std::size_t>, std::vector<PatternIso>> isosTable;
        for (const auto& group : classes) {
            for (const std::size_t a : group) {
                for (const std::size_t b : group) {
                    if (a == b) continue;
                    isosTable[{a, b}] = enumeratePatternIsomorphisms(
                        reactantPatterns[a], reactantPatterns[b], kMaxIsosPerPair);
                }
            }
        }

        struct CanonicalMutation {
            MutationKind kind = MutationKind::ChangeState;
            PatternSiteRef a;
            PatternSiteRef b;
            PatternMoleculeRef mol;
            std::string newState;

            bool operator==(const CanonicalMutation& other) const noexcept {
                return kind == other.kind && a == other.a && b == other.b &&
                       mol == other.mol && newState == other.newState;
            }
            bool operator<(const CanonicalMutation& other) const noexcept {
                if (kind != other.kind) return kind < other.kind;
                if (!(a == other.a)) return a < other.a;
                if (!(b == other.b)) return b < other.b;
                if (mol.side != other.mol.side) return mol.side < other.mol.side;
                if (mol.patternIndex != other.mol.patternIndex) {
                    return mol.patternIndex < other.mol.patternIndex;
                }
                if (mol.moleculeIndex != other.mol.moleculeIndex) {
                    return mol.moleculeIndex < other.mol.moleculeIndex;
                }
                return newState < other.newState;
            }
        };

        const auto canonicalizeMutations =
            [&](const std::vector<std::size_t>& perm,
                const std::vector<const PatternIso*>& phi) {
                const auto mapSite = [&](PatternSiteRef ref) {
                    if (ref.side == PatternSide::Reactant && ref.patternIndex < n) {
                        const std::size_t p = ref.patternIndex;
                        const std::size_t m = ref.moleculeIndex;
                        const std::size_t s = ref.siteIndex;
                        const auto& iso = *phi[p];
                        if (m < iso.molMap.size() && m < iso.siteMap.size() &&
                            s < iso.siteMap[m].size()) {
                            ref.patternIndex = perm[p];
                            ref.moleculeIndex = iso.molMap[m];
                            ref.siteIndex = iso.siteMap[m][s];
                        }
                    }
                    return ref;
                };
                const auto mapMol = [&](PatternMoleculeRef ref) {
                    if (ref.side == PatternSide::Reactant && ref.patternIndex < n) {
                        const std::size_t p = ref.patternIndex;
                        const std::size_t m = ref.moleculeIndex;
                        const auto& iso = *phi[p];
                        if (m < iso.molMap.size()) {
                            ref.patternIndex = perm[p];
                            ref.moleculeIndex = iso.molMap[m];
                        }
                    }
                    return ref;
                };
                std::vector<CanonicalMutation> out;
                out.reserve(mutations.size());
                for (const auto& m : mutations) {
                    CanonicalMutation cm;
                    cm.kind = m.kind;
                    switch (m.kind) {
                    case MutationKind::AddBond:
                    case MutationKind::DeleteBond: {
                        auto sa = mapSite(m.source);
                        auto sb = mapSite(m.partner);
                        if (sb < sa) std::swap(sa, sb);
                        cm.a = sa;
                        cm.b = sb;
                        break;
                    }
                    case MutationKind::ChangeState:
                        cm.a = mapSite(m.source);
                        cm.newState = m.newState;
                        break;
                    case MutationKind::DeleteMolecule:
                        cm.mol = mapMol(m.molecule);
                        break;
                    case MutationKind::AddMolecule:
                        cm.mol = m.molecule;
                        break;
                    }
                    out.push_back(std::move(cm));
                }
                std::sort(out.begin(), out.end());
                return out;
            };

        const auto filtersInvariant =
            [&](const std::vector<std::size_t>& perm,
                const std::vector<std::size_t>& permProd) -> bool {
                if (filters.empty()) return true;
                std::vector<bool> matched(filters.size(), false);
                for (const auto& f : filters) {
                    std::size_t mappedIndex = f.patternIndex;
                    if (f.products) {
                        if (f.patternIndex < permProd.size()) {
                            mappedIndex = permProd[f.patternIndex];
                        }
                    } else if (f.patternIndex < n) {
                        mappedIndex = perm[f.patternIndex];
                    }
                    bool found = false;
                    for (std::size_t j = 0; j < filters.size(); ++j) {
                        if (matched[j]) continue;
                        const auto& g = filters[j];
                        if (g.include == f.include && g.products == f.products &&
                            g.patternIndex == mappedIndex &&
                            filterPatternListsMatch(f.patterns, g.patterns)) {
                            matched[j] = true;
                            found = true;
                            break;
                        }
                    }
                    if (!found) return false;
                }
                return true;
            };

        std::vector<std::size_t> identity(n);
        std::iota(identity.begin(), identity.end(), 0);
        std::vector<const PatternIso*> idPhi(n);
        for (std::size_t i = 0; i < n; ++i) idPhi[i] = &identities[i];
        const auto baseMutations = canonicalizeMutations(identity, idPhi);

        const auto validateAssignment =
            [&](const std::vector<std::size_t>& perm,
                const std::vector<const PatternIso*>& phi) -> bool {
                if (allSurvivingMapped && !productPatterns.empty()) {
                    for (std::size_t pi = 0; pi < n; ++pi) {
                        if (perm[pi] == pi) continue;
                        const auto& iso = *phi[pi];
                        const std::size_t mc = reactantPatterns[pi].molecules().size();
                        for (std::size_t mi = 0; mi < mc; ++mi) {
                            if (targetComp[pi][mi] !=
                                targetComp[perm[pi]][iso.molMap[mi]]) {
                                return false;
                            }
                        }
                    }
                }

                std::vector<std::size_t> permProd(productPatterns.size());
                std::iota(permProd.begin(), permProd.end(), 0);
                if (productPatterns.size() > 1 && allSurvivingMapped) {
                    const std::size_t m = productPatterns.size();
                    std::vector<bool> usedProd(m, false);
                    for (std::size_t p = 0; p < m; ++p) {
                        if (productSurvivingReactants[p].empty()) {
                            permProd[p] = p;
                            usedProd[p] = true;
                        }
                    }
                    for (std::size_t p = 0; p < m; ++p) {
                        if (productSurvivingReactants[p].empty()) continue;
                        std::optional<std::size_t> destP;
                        for (const auto& [rPat, rMol] : productSurvivingReactants[p]) {
                            const MolKey mappedKey{
                                perm[rPat], phi[rPat]->molMap[rMol]};
                            const auto it = reactantToProduct.find(mappedKey);
                            if (it == reactantToProduct.end()) return false;
                            const std::size_t targetP = it->second.first;
                            if (!destP.has_value()) {
                                destP = targetP;
                            } else if (*destP != targetP) {
                                return false;
                            }
                        }
                        if (!destP.has_value() || *destP >= m || usedProd[*destP]) {
                            return false;
                        }
                        permProd[p] = *destP;
                        usedProd[*destP] = true;
                    }
                }

                if (!reactionCenterOnly) {
                    for (const auto& scope : localScopes) {
                        if (scope.side == PatternSide::Product &&
                            scope.patternIndex < permProd.size() &&
                            permProd[scope.patternIndex] != scope.patternIndex) {
                            return false;
                        }
                    }

                    if (!filtersInvariant(perm, permProd)) return false;
                }
                return canonicalizeMutations(perm, phi) == baseMutations;
            };

        const auto permIsAutomorphism =
            [&](const std::vector<std::size_t>& perm) -> bool {
                std::vector<std::size_t> moved;
                for (std::size_t i = 0; i < n; ++i) {
                    if (perm[i] != i) moved.push_back(i);
                }
                if (moved.empty()) return true;
                std::vector<const PatternIso*> phi = idPhi;
                const auto searchPhi =
                    [&](const auto& self, std::size_t idx) -> bool {
                        if (idx == moved.size()) {
                            return validateAssignment(perm, phi);
                        }
                        const std::size_t r = moved[idx];
                        const auto it = isosTable.find({r, perm[r]});
                        if (it == isosTable.end() || it->second.empty()) {
                            return false;
                        }
                        for (const auto& candidate : it->second) {
                            phi[r] = &candidate;
                            if (self(self, idx + 1)) return true;
                        }
                        phi[r] = &identities[r];
                        return false;
                    };
                return searchPhi(searchPhi, 0);
            };

        std::size_t automorphisms = 0;
        std::vector<std::size_t> perm = identity;
        const auto search = [&](const auto& self, std::size_t classIdx) -> void {
            if (classIdx == classes.size()) {
                if (permIsAutomorphism(perm)) {
                    ++automorphisms;
                }
                return;
            }
            const auto& group = classes[classIdx];
            auto target = group;
            do {
                for (std::size_t k = 0; k < group.size(); ++k) {
                    perm[group[k]] = target[k];
                }
                self(self, classIdx + 1);
            } while (std::next_permutation(target.begin(), target.end()));
            for (const std::size_t idx : group) {
                perm[idx] = idx;
            }
        };
        search(search, 0);
        return automorphisms > 1 ? (1.0 / static_cast<double>(automorphisms)) : 1.0;
    } catch (...) {
        return 1.0;
    }
}

} // namespace bng::compile
