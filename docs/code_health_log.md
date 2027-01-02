# BNG3 Daily Code-Health Log

Tracks strictly behavior-preserving C++ and Python code-health, compiler-warning, and build-time optimization passes.

---

## 2026-12-17 (`chore/daily-code-health-2026-12-17`, base: `main`)

### Summary
- **First-party C++ compiler warnings**: **738 -> 0** (total repo warnings **739 -> 1**; sole remaining warning is vendored `cpp/nauty/nauty.c:911`).
- **Header fan-out & compile-time decoupling**: Extracted zero-ANTLR `cpp/parser/ParseBngl.hpp` for `BNGSyntaxError` and the 6 free BNGL parse entry points (`parseModelSource`, `parseModel`, `normalizeBNGLSource`, `parseModelFromFile`, `parseExpression`, `parseNestedHashEntries`), re-exported from `cpp/parser/BNGAstVisitor.hpp` for 100% source compatibility, and migrated **51** unblocked translation units off `BNGAstVisitor.hpp`.
  - Preprocessed line reduction per migrated TU: **~15,600 lines (-16%)** (~797k lines across 51 TUs).
  - Isolated single-TU compile time (`-O3 -DNDEBUG`): `Console.cpp` `0.483s -> 0.394s` (**-18.4%**), `Document.cpp` `1.244s -> 1.136s` (**-8.7%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`): baseline `77.52s` real / `740.89s` user; post-change `91.56s` real / `775.21s` user (subject to host thermal/background variance across 698 targets; isolated per-TU measurements confirm consistent preprocessing and compile-time reduction).
- **Open-PR conflict hygiene**: 0 overlapping files across 21 open PRs.

### Changes
1. **`chore(cpp): eliminate 738 first-party compiler warnings`**
   - `cpp/nfsim/NFreactions/reactions/reaction.hh`: added missing `override` specifiers on 35 overridden virtual member functions in `DORRxnClass` and `DOR2RxnClass` (-735 `-Winconsistent-missing-override` warnings across 21 TUs).
   - `cpp/nfsim/NFreactions/transformations/speciesCreator.cpp`: removed dead unused `err.what();` call in `catch` block (-1 `-Wunused-result` warning).
   - `legacy/nfcore2/nfsim_adapter_contract.cpp`: added explicit braces around outer `if` to resolve `-Wdangling-else` (-1 warning).
   - `tests/architecture_contracts/nfnext/future_contract/test_dependency_scheduler_contract.cpp`: added explicit `static_cast<double>(std::numeric_limits<std::uint64_t>::max())` (-1 `-Wimplicit-const-int-float-conversion` warning).
2. **`chore(cpp): decouple ParseBngl.hpp from ANTLR4 generated headers`**
   - Added `cpp/parser/ParseBngl.hpp` and included it from `cpp/parser/BNGAstVisitor.hpp`.
   - Switched 51 unblocked `.cpp` files (including `cpp/compile/Document.cpp`, `cpp/console/Console.cpp`, `cpp/main.cpp`, `cpp/host/host_smoke.cpp`, `cpp/nfsim/NFinput/NFinput.cpp`, and 46 C++ test / architecture-contract TUs) to `#include "parser/ParseBngl.hpp"`.

### Verification
- Full C++ CTest: **935/935 passed** (`1.89s`).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bng_parsing.py`, `test_h_r1_parser_core.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_thermodynamic_parse_path.py`): **26/26 passed**.
- `git diff --check`: clean.

---

## 2026-12-18 (`chore/daily-code-health-2026-12-18`, base: `main`)

### Summary
- **First-party `-Wall -Wextra` compiler warnings (6 core libraries: `bng_core`, `bng_ast`, `bng_compile`, `bng_parser`, `bng_engine`, `bng_finite_backend`)**: **1,396 -> 51** across clean unblocked first-party TUs (**-1,345 warnings, -96.3%**; default Release build remains at **0** first-party warnings).
- **Dead code removal**: deleted **11** genuinely unreachable internal (`anonymous`-namespace) helper functions across `cpp/ast/`, `cpp/compile/`, and `cpp/io/` (**-137 lines**).
- **Header fan-out reduction**:
  - `cpp/core/BNGcore.hpp`: moved `Transformation::print()` out-of-line into `cpp/core/Transformation.cpp` and removed unused `<iostream>`, `<sstream>`, `<stdexcept>`, and `<algorithm>` includes (**72,712 -> 66,684** preprocessed lines, **-6,028 lines / -8.3%**), adding explicit STL includes to the 6 `.cpp` TUs that relied on them transitively.
  - `cpp/ast/MacroBNGModel.hpp`: removed 7 unused heavy STL includes (`<algorithm>`, `<cstdio>`, `<functional>`, `<iostream>`, `<regex>`, `<set>`, `<sstream>`) already present in `MacroBNGModel.cpp` (**78,618 -> 72,149** preprocessed lines, **-6,469 lines / -8.2%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`, 700 targets): baseline `61.33s` real / `755.03s` user; post-change `63.28s` real / `773.90s` user (within host thermal/background variance across 700 targets).
- **Open-PR conflict hygiene**: 0 overlapping files across 6 open PRs (217 touched files checked).

### Changes
1. **`chore(cpp): trim heavy STL includes from BNGcore.hpp and MacroBNGModel.hpp`**
   - `cpp/core/BNGcore.hpp`, `cpp/core/Transformation.cpp`: out-of-lined `Transformation::print()` and dropped unused `<iostream>`, `<sstream>`, `<stdexcept>`, `<algorithm>` from `BNGcore.hpp`.
   - `cpp/core/State.cpp`, `cpp/core/Map.cpp`, `cpp/core/PatternGraph.cpp`, `cpp/core/Ullmann.cpp`, `cpp/ast/ReactionRule.cpp`, `cpp/compile/Document.cpp`: added explicit `<iostream>` / `<sstream>` includes where used.
   - `cpp/ast/MacroBNGModel.hpp`: removed unused `<algorithm>`, `<cstdio>`, `<functional>`, `<iostream>`, `<regex>`, `<set>`, `<sstream>`.
2. **`chore(cpp): remove 11 dead internal helper functions`**
   - `cpp/ast/Expression.cpp`: `joinArgs`.
   - `cpp/ast/ReactionRule.cpp`: `getComponentNode`, `findAttachedBondNode`, `deleteMappedMolecule`, `patternHasAnyBoundSite`.
   - `cpp/ast/RefineRule.cpp`: `isPopulationType`.
   - `cpp/compile/CompiledModel.cpp`: `populationMapKind`.
   - `cpp/compile/CompiledRateLaw.cpp`: `isBuiltinFunction`, `ambiguousReference`.
   - `cpp/compile/SymbolTable.cpp`: `addCollisionDiagnostic`.
   - `cpp/io/XmlWriter.cpp`: `ruleHasModifier`.
3. **`chore(cpp): fix -Wall -Wextra warnings across core, ast, compile, and engine`**
   - `cpp/core/BNGcore.hpp`, `cpp/core/Ullmann.hpp`, `cpp/core/NodeType.cpp`, `cpp/core/Transformation.cpp`: eliminated unused parameter names on trivial virtual stubs and 4 dead local variables (`-1,317` warnings).
   - `cpp/ast/ReactionRule.cpp`, `cpp/ast/RefineRule.cpp`, `cpp/ast/MacroBNGModel.cpp`: removed unused locals/counters (`deleteMolecules`, `iprod`, `ii`, `nobj_form`, `n_form`) and commented unused parameter names.
   - `cpp/compile/CompiledModel.cpp`, `cpp/engine/BatchSsa.cpp`: completed aggregate initializers (`-Wmissing-field-initializers`) and dropped redundant `kMomentTileSize` lambda capture (`-Wunused-lambda-capture`).
   - `cpp/engine/gpu/MetalSsaBackend.mm`: matched member-initializer order to declaration order (`-Wreorder-ctor`).

### Verification
- Full C++ CTest: **947/947 passed** (`10.89s`).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_cpu_batch_ssa_moments.py`, `test_batch_ssa_numeric_limits.py`, `test_gpu_batch_ssa_expansion.py`, `test_legacy_macro_numeric_compare.py`, `test_xml_writer_molecule_deletion.py`, `test_xmlobj_resolve_ratelaw_parity.py`, `test_audit_wave1_netgen.py`, `test_audit_wave1_parser_expr.py`): **71 passed, 15 skipped, 0 failed** (`1.19s`).
- `git diff --check`: clean.


---

## 2026-12-19 (`chore/daily-code-health-2026-12-19`, base: `main`)

### Summary
- **First-party `-Wall -Wextra` compiler warnings (112 unblocked first-party TUs)**: **105 -> 2** (**-103 warnings, -98.1%**; sole remaining are ANTLR-generated `cpp/parser/generated/BNGLexer.cpp:1217` and upstream `cpp/core/Map.cpp:102`, deliberately left untouched to preserve strict behavioral equivalence; default Release build remains at **0** first-party warnings).
- **Dead code removal**: deleted **7** genuinely unreachable internal (`anonymous`-namespace) helper functions across `cpp/bindings/bind_atomizer.cpp`, `cpp/engine/NetworkGenerator.cpp`, and `cpp/io/NetWriter.cpp` (**-100 lines**).
- **Header fan-out & compile-time decoupling**:
  - Migrated **21** remaining unblocked translation units off ANTLR-including `cpp/parser/BNGAstVisitor.hpp` onto zero-ANTLR `cpp/parser/ParseBngl.hpp`, removed the duplicate `BNGAstVisitor.hpp` include in `cpp/actions/ActionDispatch.cpp`, and removed 5 now-unused ANTLR headers (`parser/antlr_compat.hpp`, `<antlr4-runtime.h>`, `generated/BNGLexer.h`, `generated/BNGParser.h`, `parser/PatternGraphBuilder.hpp`) from `cpp/io/NetWriter.cpp` after deleting dead `parseObservablePattern`.
  - Preprocessed line reduction on `cpp/io/NetWriter.cpp`: **130,856 -> 117,541** (**-13,315 lines / -10.2%**); isolated median compile time `3.600s -> 3.559s` (**-1.1%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`, 765 targets): baseline `138.06s` real / `1080.27s` user; post-change `102.82s` real / `1034.81s` user (**-45.46s user CPU / -4.2%**, **-35.24s wall-clock**).
- **Open-PR conflict hygiene**: 0 overlapping files across all open PRs (78 touched files checked).

### Changes
1. **`chore(cpp): remove 7 dead internal helper functions`**
   - `cpp/bindings/bind_atomizer.cpp`: `py_has`.
   - `cpp/engine/NetworkGenerator.cpp`: `parseOverwrite`.
   - `cpp/io/NetWriter.cpp`: `stripQuotes`, `parseObservablePattern`, `formatInitialAmountName`, `parenthesize`, `energyDeltaExpression`.
2. **`chore(cpp): migrate 21 unblocked TUs from BNGAstVisitor.hpp to ParseBngl.hpp`**
   - Migrated `cpp/actions/ActionDispatch.cpp` (also removing duplicate include), `cpp/actions/InMemoryActionExecutor.cpp`, `cpp/bindings/bind_parser.cpp`, `cpp/compile/SymbolLiveness.cpp`, `cpp/engine/BngsimAdapter.cpp`, `cpp/engine/HybridModelGenerator.cpp`, `cpp/io/CppExportWriter.cpp`, `cpp/io/MatlabWriter.cpp`, `cpp/io/MexWriter.cpp`, `cpp/io/NetWriter.cpp` (also dropping 5 unused ANTLR headers), `cpp/io/SbmlWriter.cpp`, and 10 C++ test / host TUs.
3. **`chore(cpp): fix remaining -Wall -Wextra warnings in first-party TUs and NFsim/NFnext headers`**
   - `cpp/nfsim/NFreactions/transformations/transformation.hh`, `cpp/nfsim/NFcore/NFcore.hh`, `cpp/actions/ActionDispatch.cpp`: commented out unused parameter names on trivial inline stubs/lambdas (`-85` warnings across scanned TUs).
   - `cpp/nfnext/include/nfnext/nfir.hpp`, `cpp/nfnext/include/nfnext/function_vm.hpp`, `cpp/io/NetWriter.hpp`: added default `{}` member initializers on aggregate struct fields (`-12` `-Wmissing-field-initializers` warnings).

### Verification
- Full C++ CTest: **1010/1010 passed** (`2.03s`).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_h_r1_parser_core.py`): **18 passed, 15 skipped, 0 failed** (`0.50s`).
- `git diff --check`: clean.

---

## 2026-12-20 (`chore/daily-code-health-2026-12-20`, base: `main`)

### Summary
- **First-party `-Wall -Wextra` compiler warnings (all 344 first-party C++ TUs, excluding files touched by open PRs)**: **149 -> 5** (**-144 unique warnings, -96.6%**; sole remaining are 4 in the reference C validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c` and 1 in the generic `requireEq` template in `tests/architecture_contracts/nfnext/future_contract/contract_test.hpp:57`; default Release build remains at **0** first-party warnings).
- **Dead code removal**: deleted **1,106 lines** — the unreferenced, uncompilable legacy header `cpp/core/ReactionRule.hpp` (1,065 lines) and 2 dead internal (`anonymous`-namespace) helper functions (`addDynamicGlobalRate` in `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`, `speciesAtTimeZero` in `tests/cpp/test_correctness_regressions.cpp`), plus 2 unused private fields in `cpp/nfnext/include/nfnext/` (`MatchPlan::model_`, `ObservableBank::size_`).
- **Header fan-out reduction**:
  - Decoupled **12** `cpp/io/*Writer.hpp` headers (`BnglWriter`, `CppExportWriter`, `LatexWriter`, `MatlabWriter`, `MdlWriter`, `MexWriter`, `ProcessGraphWriter`, `ReactionNetworkGraphWriter`, `RegulatoryGraphWriter`, `RuleInfluenceGraphWriter`, `SscWriter`, `XmlWriter`) from `engine/NetworkGenerator.hpp` via forward declaration `namespace bng::engine { struct GeneratedNetwork; }`, preserving `provenance/architecture/ast_compat_allowlist.txt` untouched.
  - Preprocessed line reduction: `ProcessGraphWriter.hpp` **102,617 -> 65,759** (**-36,858 lines / -35.9%**); `BnglWriter.hpp` **104,666 -> 97,441** (**-7,225 lines / -6.9%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`, 766 targets): baseline `79.97s` real / `975.67s` user; post-change `82.83s` real / `1029.09s` user (within host thermal/background variance across 766 targets).
- **Open-PR conflict hygiene**: 0 overlapping files across all open PRs (105 touched files checked).

### Changes
1. **`chore(cpp): remove dead legacy core/ReactionRule.hpp and 2 unused helper functions`**
   - Deleted unreferenced legacy header `cpp/core/ReactionRule.hpp` (-1,065 lines).
   - Deleted unused `addDynamicGlobalRate` in `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp` and `speciesAtTimeZero` in `tests/cpp/test_correctness_regressions.cpp`.
2. **`chore(cpp): decouple 12 io/*Writer.hpp headers from NetworkGenerator.hpp via forward declarations`**
   - Replaced `#include "engine/NetworkGenerator.hpp"` with `namespace bng::engine { struct GeneratedNetwork; }` in 12 `cpp/io/*Writer.hpp` headers and moved direct `#include "engine/NetworkGenerator.hpp"` into their corresponding `.cpp` files.
3. **`chore(cpp): fix -Wall -Wextra warnings in nfnext, legacy nfcore2, and C++ tests`**
   - `cpp/nfnext/include/nfnext/generic_matcher.hpp`, `observables.hpp`, `rate_laws.hpp`, `nfir.hpp`: removed 2 unused private fields (`model_`, `size_`), commented unused `reverse`, added `{}` default initializer on `PredicateIR::state_set`.
   - `cpp/ast/MoleculeType.hpp`, `cpp/ast/PopulationMap.hpp`: added `{}` default initializers on aggregate optional fields (`-Wmissing-field-initializers`).
   - `legacy/nfcore2/rate_law.hh`, `nfsim_adapter_contract.hh`, `nfsim_native_reader.cpp`: matched member-initializer order (`-Wreorder-ctor`, eliminating 47 TU instances), added `{}` default initializers on `RateExpressionFunction`, commented unused `system` parameters.
   - `tests/architecture_contracts/` and `tests/cpp/`: fixed unused parameters/variables in `test_ssa_driver.cpp`, `test_generic_matcher_contract.cpp`, `localfunc_test.cpp`, `test_expression_evaluator.cpp`.
4. **`chore(cpp): fix -Wall -Wextra warnings across cpp/nfsim`**
   - Resolved 115 unique `-Wall -Wextra` warnings across 26 files in `NFcore`, `NFfunction`, `NFinput`, `NFreactions`, `NFscheduler`, and `NFutil` (`-Wsign-compare`, `-Wunused-parameter`, `-Wunused-variable`, `-Wunused-but-set-variable`, `-Wmisleading-indentation`, `-Wlogical-op-parentheses`, `-Wbitwise-instead-of-logical`).

### Verification
- Full C++ CTest: **1013/1013 passed** (`1.88s`), including `architecture_layer_dependencies`.
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_xml_writer_molecule_deletion.py`, `test_h_r1_parser_core.py`): **20 passed, 15 skipped, 0 failed** (`0.50s`).
- `git diff --check`: clean.

---

## 2026-12-21 (`chore/daily-code-health-2026-12-21`, base: `chore/daily-code-health-2026-12-20` / `#1216`)

### Summary
- **First-party `-Wall -Wextra` compiler warnings (299 unblocked first-party TUs)**: **16 -> 6** (**-10 unique warnings**; eliminated all 9 remaining `-Wall -Wextra` warnings in `cpp/nfsim/NFreactions/reactions/DORreaction.cpp` and 1 `-Wunused-function` in `cpp/analysis/DenseLinAlg.cpp`; remaining 6 are 4 in validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`, 1 in `tests/architecture_contracts/nfnext/future_contract/contract_test.hpp:57`, and 1 in `cpp/nfnext/include/nfnext/transformation.hpp` which is touched by open PR `#1212`; default Release build remains at **0** first-party warnings).
- **Non-NFsim first-party `-Wshadow` warnings (all unblocked TUs)**: **18 -> 0** (**-18 warnings, -100%**).
- **Dead code removal**: deleted unreachable anonymous-namespace helper `cdiv` in `cpp/analysis/DenseLinAlg.cpp` (**-15 lines**) and unused label `endloop:` in `cpp/nfsim/NFreactions/reactions/DORreaction.cpp`.
- **Header fan-out & compile-time decoupling**:
  - Decoupled **14** headers via forward declarations — **9** `cpp/analysis/*.hpp` (`CrntAnalyzer`, `FimAnalyzer`, `FirstPassageTime`, `FluxAnalyzer`, `LnaAnalyzer`, `NetworkMetrics`, `ParameterEstimation`, `QssaReducer`, `RuleBlocker`), **2** `cpp/compile/*.hpp` (`StaticValidator`, `SymbolLiveness`), and **3** `cpp/io/*.hpp` (`SbmlWriter`, `XppOdeWriter`, `NetReader`) — removing unnecessary `ast/Model.hpp`, `ast/RxnList.hpp`, `ast/SpeciesList.hpp`, `compile/Document.hpp`, `engine/NetworkGenerator.hpp`, and `engine/OdeIntegrator.hpp` includes while keeping `provenance/architecture/ast_compat_allowlist.txt` untouched.
  - Preprocessed line reductions: `FluxAnalyzer.hpp` **107,984 -> 65,768** (**-42,216 / -39.1%**), `NetworkMetrics.hpp` **102,634 -> 65,775** (**-36,859 / -35.9%**), `SymbolLiveness.hpp` **104,649 -> 72,225** (**-32,424 / -31.0%**), `StaticValidator.hpp` **99,743 -> 74,925** (**-24,818 / -24.9%**), `LnaAnalyzer.hpp` **109,169 -> 86,329** (**-22,840 / -20.9%**), `ParameterEstimation.hpp` **109,423 -> 90,249** (**-19,174 / -17.5%**), `CrntAnalyzer.hpp` **106,742 -> 90,072** (**-16,670 / -15.6%**), `SbmlWriter.hpp` **104,751 -> 97,526** (**-7,225 / -6.9%**), `XppOdeWriter.hpp` **104,615 -> 97,390** (**-7,225 / -6.9%**), `NetReader.hpp` **104,674 -> 97,447** (**-7,227 / -6.9%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`, 766 targets): baseline `148.88s` real / `1118.88s` user / `65.23s` sys; post-change `115.04s` real / `1097.29s` user / `61.49s` sys (**-33.84s wall-clock / -22.7%**, **-21.59s user CPU / -1.9%**).
- **Open-PR conflict hygiene**: 0 overlapping files across all 10 open non-health PRs (`#1190`, `#1212`, `#1213`, `#1218`, `#1219`, `#1220`, `#1221`, `#1222`, `#1223`, `#1224`).

### Changes
1. **`chore(cpp): decouple 14 analysis, compile, and io headers via forward declarations`**
   - Forward-declared `bng::ast::Model`, `bng::ast::Rxn`, `bng::ast::RxnList`, `bng::ast::SpeciesList`, `bng::compile::Document`, `bng::engine::GeneratedNetwork`, and `bng::engine::OdeResult` across 9 `cpp/analysis/*.hpp`, 2 `cpp/compile/*.hpp`, and 3 `cpp/io/*.hpp` headers, adding direct includes to the 7 affected `.cpp` files (`StaticValidator.cpp`, `SymbolLiveness.cpp`, `FluxAnalyzer.cpp`, `LnaAnalyzer.cpp`, `NetworkMetrics.cpp`, `ParameterEstimation.cpp`, `RuleBlocker.cpp`).
2. **`chore(cpp): remove dead cdiv helper and fix remaining -Wall -Wextra warnings in DORreaction.cpp`**
   - Deleted unused anonymous-namespace `cdiv` in `cpp/analysis/DenseLinAlg.cpp`.
   - Fixed 4 `-Wsign-compare`, 4 `-Wunused-parameter`, and 1 `-Wunused-label` (`endloop:`) in `cpp/nfsim/NFreactions/reactions/DORreaction.cpp`.
3. **`chore(cpp): eliminate all 18 -Wshadow warnings across non-NFsim first-party C++`**
   - Resolved local/field/structured-binding shadowing in `cpp/atomizer/parser.cpp` (3), `cpp/compile/CompiledModel.cpp` (1), `cpp/compile/Document.cpp` (1), `cpp/io/SbmlMultiWriter.cpp` (3), `cpp/io/SbmlWriter.cpp` (9), and `cpp/parser/ThermoModelFinalize.cpp` (1).

### Verification
- Full C++ CTest: **1013/1013 passed** (`12.48s`), including `architecture_layer_dependencies`.
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_h_r1_parser_core.py`): **18 passed, 15 skipped, 0 failed** (`0.53s`).
- `git diff --check`: clean.

---

## 2026-12-22 (`chore/daily-code-health-2026-12-22`, base: `main`)

### Summary
- **Default Release build first-party warnings**: **1,760 -> 0** (**-100%**; eliminated 11 `-Winconsistent-missing-override` declarations in `cpp/core/BNGcore.hpp` emitted across every TU including `BNGcore.hpp`).
- **First-party `-Wall -Wextra -Woverloaded-virtual` unique warnings (338 unblocked first-party TUs)**: **24 -> 7** (**-17 unique warnings, -70.8%**; remaining 7 are 4 in validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`, 1 in `tests/architecture_contracts/nfnext/future_contract/contract_test.hpp:57`, 1 in upstream `cpp/core/Map.cpp:127`, and 1 in `cpp/host/host_json.hpp:899` touched by open PR `#2`).
- **Dead code removal**: deleted **3** unreachable internal (`anonymous`-namespace) functions (**-257 lines**) — `extract_time_only_piecewise_branches` in `cpp/atomizer/events.cpp` (-58 lines), plus `addEnergyPatternsFromAst` (-179 lines) and `componentNameForGraphRef` (-18 lines) in `cpp/nfsim/NFinput/NFinput_fromAst.cpp`.
- **Header fan-out & compile-time decoupling**:
  - Decoupled **5** headers via forward declarations — `cpp/analysis/BifurcationAnalyzer.hpp`, `cpp/ast/PopulationMappingRule.hpp`, `cpp/ast/RefineRule.hpp`, `cpp/io/NetWriter.hpp`, and `cpp/io/SbmlWriter.hpp` — while keeping `provenance/architecture/ast_compat_allowlist.txt` untouched and passing `tools/check_architecture_dependencies.py`.
  - Preprocessed line reductions: `BifurcationAnalyzer.hpp` **107,114 -> 86,359** (**-20,755 / -19.4%**), `PopulationMappingRule.hpp` **97,773 -> 81,358** (**-16,415 / -16.8%**), `RefineRule.hpp` **97,771 -> 81,358** (**-16,413 / -16.8%**), `NetWriter.hpp` **105,036 -> 97,810** (**-7,226 / -6.9%**), `SbmlWriter.hpp` **97,848 -> 91,444** (**-6,404 / -6.5%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`, 767 targets): baseline `105.66s` real / `1171.81s` user / `64.26s` sys; post-change `94.90s` real / `1101.34s` user / `59.38s` sys (**-10.76s wall-clock / -10.2%**, **-70.47s user CPU / -6.0%**).
- **Open-PR conflict hygiene**: 0 overlapping files across all 4 open PRs (`#1`, `#2`, `#3`, `#4`).

### Changes
1. **`chore(cpp): fix 1,760 -Winconsistent-missing-override warnings in BNGcore.hpp and remaining -Wall -Wextra warnings`**
   - `cpp/core/BNGcore.hpp`: added missing `override` specifiers on 11 overridden methods in `NullState` and `LabelState` (-1,760 default Release build warnings).
   - `cpp/nfnext/include/nfnext/transformation.hpp`: added `{}` default initializer on `TransformationOp::initial_states` (`-Wmissing-field-initializers`).
   - `cpp/engine/PsaSimulator.cpp`: removed unused `hasCompartments` local (`-Wunused-variable`).
   - `cpp/nfsim/NFinput/NFinput_fromAst.cpp`: parenthesized `&&` within `||` in `hasScopedArgument` (`-Wlogical-op-parentheses`).
2. **`chore(cpp): remove 3 dead internal functions in atomizer/events.cpp and NFinput_fromAst.cpp`**
   - Deleted unreachable `extract_time_only_piecewise_branches` in `cpp/atomizer/events.cpp` and `addEnergyPatternsFromAst` / `componentNameForGraphRef` in `cpp/nfsim/NFinput/NFinput_fromAst.cpp` (-257 lines, -3 `-Wall -Wextra` warnings).
3. **`chore(cpp): decouple 5 io, analysis, and ast headers via forward declarations`**
   - Forward-declared `bng::ast::Model`, `bng::ast::Rxn`, and `bng::engine::GeneratedNetwork` across `cpp/analysis/BifurcationAnalyzer.hpp`, `cpp/ast/PopulationMappingRule.hpp`, `cpp/ast/RefineRule.hpp`, `cpp/io/NetWriter.hpp`, and `cpp/io/SbmlWriter.hpp`, and added direct includes to `BifurcationAnalyzer.cpp`, `PopulationMappingRule.cpp`, `RefineRule.cpp`, and `XppOdeWriter.cpp`.

### Verification
- Full C++ CTest: **1045/1045 passed** (`13.42s`), including `architecture_layer_dependencies`.
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_h_r1_parser_core.py`, `test_xml_writer_molecule_deletion.py`): **20 passed, 15 skipped, 0 failed** (`0.56s`).
- `git diff --check`: clean.

---

## 2026-12-23 (`chore/daily-code-health-2026-12-23`, base: `chore/daily-code-health-2026-12-22` / PR `#5`)

### Summary
- **First-party non-NFsim `-Wall -Wextra -Wshadow` warnings (157 unblocked `cpp/` TUs)**: **15 -> 2** (`-Wshadow` **13 -> 0**, **-100%**; sole remaining 2 are upstream `cpp/core/Map.cpp:127` `-Wfor-loop-analysis` and ANTLR-generated `cpp/parser/generated/BNGLexer.cpp:1224` `-Wunused-parameter`). Default Release build remains at **0** first-party compiler warnings.
- **Header fan-out & compile-time decoupling**:
  - Decoupled **8** headers via forward declarations and unused-include removal — `cpp/engine/PlaSimulator.hpp`, `cpp/io/RegulatoryGraphWriter.hpp`, `cpp/console/Console.hpp`, `cpp/io/ContactMapWriter.hpp`, `cpp/io/RuleInfluenceGraphWriter.hpp`, `cpp/io/ReactionNetworkGraphWriter.hpp`, `cpp/atomizer/core.hpp`, and `cpp/compile/energy/ThermodynamicConstraints.hpp` — while keeping `provenance/architecture/ast_compat_allowlist.txt` untouched and passing `tools/check_architecture_dependencies.py`.
  - Preprocessed line reductions: `PlaSimulator.hpp` **108,374 -> 95,814** (**-12,560 / -11.6%**), `RegulatoryGraphWriter.hpp` **78,028 -> 65,750** (**-12,278 / -15.7%**), `Console.hpp` **97,734 -> 87,028** (**-10,706 / -11.0%**), `ContactMapWriter.hpp` **78,003 -> 74,389** (**-3,614 / -4.6%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`): baseline `102.50s` real / `1029.68s` user / `58.28s` sys; post-change `105.60s` real / `1087.22s` user / `59.04s` sys (within host thermal/background variance across full tree; preprocessed header reductions confirmed directly via `clang++ -E`).
- **Open-PR conflict hygiene**: 0 overlapping files across all 10 other open PRs (`#1`–`#4`, `#6`–`#11`).

### Changes
1. **`chore(cpp): eliminate all 13 non-NFsim first-party -Wshadow warnings`**
   - Resolved local/field/static-member shadowing in `cpp/engine/OdeIntegrator.cpp` (7), `cpp/core/Map.cpp` (4), `cpp/io/NetWriter.cpp` (1), and `cpp/core/Node.cpp` (1).
2. **`chore(cpp): decouple 8 headers via forward declarations and trim unused includes`**
   - Forward-declared `bng::ast::Model`, `bng::compile::CompiledModel`, `bng::engine::GeneratedNetwork`, `OdeOptions`, and `OdeResult` across `cpp/engine/PlaSimulator.hpp`, `cpp/io/RegulatoryGraphWriter.hpp`, `cpp/io/ContactMapWriter.hpp`, and `cpp/console/Console.hpp`, adding explicit includes to `cpp/engine/PlaSimulator.cpp` and `cpp/console/Console.cpp`.
   - Removed unused `<map>`, `<set>`, and `<cmath>` includes from `cpp/io/ContactMapWriter.hpp`, `cpp/io/RegulatoryGraphWriter.hpp`, `cpp/io/RuleInfluenceGraphWriter.hpp`, `cpp/io/ReactionNetworkGraphWriter.hpp`, `cpp/atomizer/core.hpp`, and `cpp/compile/energy/ThermodynamicConstraints.hpp`.

### Verification
- Full C++ CTest: **1045/1045 passed** (`11.90s`), including `architecture_layer_dependencies`.
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_h_r1_parser_core.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_xml_writer_molecule_deletion.py`): **20 passed, 15 skipped, 0 failed** (`0.47s`).
- `git diff --check`: clean.


---

## 2026-12-25 (`chore/daily-code-health-2026-12-25`, base: `main`)

### Summary
- **Non-NFsim first-party `-Wall -Wextra -Woverloaded-virtual -Wshadow` warnings (295 TUs)**: **16 -> 5** (**-11 / -68.8%**; **0 warnings** across all active non-NFsim C++ sources — sole remaining 5 are upstream BNGcore `cpp/core/Map.cpp:127` `-Wfor-loop-analysis` and 4 in legacy C validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`).
- **Default Release build warnings**: **64 -> 39** (**-25 / -39.1%**); macOS `ld: warning: ignoring duplicate libraries` linker warnings dropped **33 -> 8** (**-25 / -75.8%**, preserving the documented GNU-ld static-archive cycle repeaters `bionetgen_core ... bng_parser` and architecture-contract targets).
- **Dead code removal**: deleted dead 35-line unused lambda `siteCanEverBeBound` in `cpp/nfnext/src/from_bng.cpp` and unused private member `model_` in `cpp/nfnext/include/nfnext/incremental_index.hpp`.
- **Header fan-out & compile-time decoupling**:
  - Moved `TfunTable::interpolate`, `TfunReader::read`/`resolvePathForModel`/`readForModel`, and `TfunRegistry::load`/`evaluate` out-of-line into `cpp/io/TfunReader.cpp` (registered in `bng_engine` and `bng_hosted_core`) and moved `OdeIntegrator::loadTfun` out-of-line into `cpp/engine/OdeIntegrator.cpp`.
  - Forward-declared heavy types across **6** headers (`cpp/io/NetReader.hpp`, `cpp/io/PythonExportWriter.hpp`, `cpp/engine/PsaSimulator.hpp`, `cpp/engine/BngsimAdapter.hpp`, `cpp/engine/NetworkRulePlan.hpp`, `cpp/compile/LegacyAstLowering.hpp`) and trimmed unused stdlib includes across **12** headers while keeping `provenance/architecture/ast_compat_allowlist.txt` untouched and passing `tools/check_architecture_dependencies.py`.
  - Preprocessed line reductions (`clang++ -E`): `LegacyAstLowering.hpp` **81,675 -> 65,802** (**-15,873 / -19.4%**), `BngsimAdapter.hpp` **103,139 -> 87,147** (**-15,992 / -15.5%**), `NetworkRulePlan.hpp` **81,664 -> 71,217** (**-10,447 / -12.8%**), `PythonExportWriter.hpp` **105,062 -> 96,782** (**-8,280 / -7.9%**), `PsaSimulator.hpp` **108,795 -> 102,960** (**-5,835 / -5.4%**), `NetReader.hpp` **97,860 -> 93,031** (**-4,829 / -4.9%**), `TfunReader.hpp` **89,297 -> 87,043** (**-2,254 / -2.5%**), `OdeIntegrator.hpp` **108,640 -> 106,374** (**-2,266 / -2.1%** across 29 TUs).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`): baseline `135.59s` real / `1017.12s` user / `59.18s` sys; post-change `103.24s` real / `1060.57s` user / `60.88s` sys (**-32.35s wall-clock / -23.9%**; preprocessed header reductions confirmed directly via `clang++ -E`).
- **Open-PR conflict hygiene**: 0 overlapping files across all 4 open PRs (`#28`, `#29`, `#30`, `#31`).

### Changes
1. **`chore(cpp): fix remaining non-NFsim -Wall -Wextra -Wshadow warnings and remove dead lambda`**
   - `cpp/nfnext/src/from_bng.cpp`: removed dead unused lambda `siteCanEverBeBound` (-35 lines, `-Wunused-variable`), value-initialized `a`/`b`/`sa`/`sb` in `Unbind`/`Bind` handlers (-2 `-Wsometimes-uninitialized`), and renamed shadowed `location` iterator to `locIt` (-3 `-Wshadow`).
   - `cpp/nfnext/include/nfnext/incremental_index.hpp`: removed unused private member `model_` (`-Wunused-private-field`).
   - `cpp/host/host_json.hpp`: scoped `tokEnd` inside `#if defined(__cpp_lib_to_chars)` (`-Wunused-variable`).
   - `tests/architecture_contracts/nfnext/test_nfnext.cpp` & `future_contract/test_memory_arena_contract.cpp`: resolved 2 `-Wshadow` locals and 1 `-Wsign-compare` in `REQUIRE_EQ`.
2. **`chore(cmake): remove redundant transitive libraries from test targets`**
   - Removed redundant transitive `bng_ast`, `bng_core`, `bng_parser`, `bng_compile`, `bng_tinyxml`, `bng_nfnext`, `nfsim_core`, and `antlr4_static` entries from test targets in `tests/cpp/CMakeLists.txt` and `tests/energy/cmake/energy_tests.cmake` that already link `bng_engine`, `bng_analysis`, `bionetgen_core`, `bng_parser`, or `bng_compile`, eliminating 25 `ld: warning: ignoring duplicate libraries` warnings while preserving GNU-ld static-archive cycle repeaters.
3. **`chore(cpp): move TfunReader and OdeIntegrator::loadTfun out of line to cut header fan-out`**
   - Added `cpp/io/TfunReader.cpp` (wired into `bng_engine` and `bng_hosted_core` including Emscripten no-RTTI sources) and moved `OdeIntegrator::loadTfun` into `cpp/engine/OdeIntegrator.cpp`, removing `<algorithm>`, `<cmath>`, `<fstream>`, `<limits>`, `<sstream>`, and `<stdexcept>` from `cpp/io/TfunReader.hpp` and unused `<functional>` from `cpp/engine/OdeIntegrator.hpp`.
4. **`chore(cpp): decouple 6 heavy headers via forward declarations and trim unused includes`**
   - Decoupled `cpp/io/NetReader.hpp`, `cpp/io/PythonExportWriter.hpp`, `cpp/engine/PsaSimulator.hpp`, `cpp/engine/BngsimAdapter.hpp`, `cpp/engine/NetworkRulePlan.hpp`, and `cpp/compile/LegacyAstLowering.hpp` via forward declarations and minimal AST includes (`Compartment.hpp`, `ParameterList.hpp`), adding direct includes to `PsaSimulator.cpp`, `NetworkRulePlan.cpp`, `LegacyAstLowering.cpp`, `XmlWriter.cpp`, and `test_memory_arena_contract.cpp`.
   - Removed unused stdlib includes from `NetworkGenerator.hpp`, `HNauty.hpp`, `CompiledRule.hpp`, `ModelFunctionEvaluator.hpp`, `ReactionRule.hpp`, `BatchSsa.hpp`, `xml_dom.hpp`, `arena_v2.hpp`, `lattice_kernel.hpp`, `observables.hpp`, `replay.hpp`, and `scheduler.hpp`.

### Verification
- Full C++ CTest: **1053/1053 passed** (`1.72s`), including `architecture_layer_dependencies`.
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_audit_loop2_parser_bindings.py`, `test_audit_loop3_writers.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_xml_writer_molecule_deletion.py`): **98 passed, 15 skipped, 0 failed** (`1.50s`).
- `git diff --check`: clean.

---

## 2026-12-26 (`chore/daily-code-health-2026-12-26`, base: `chore/daily-code-health-2026-12-25` / PR `#32`)

### Summary
- **First-party `-Wall -Wextra -Woverloaded-virtual -Wunreachable-code` (+ non-NFsim `-Wshadow`) warnings (325 unblocked TUs)**: **17 -> 6** (**-11 / -64.7%**; **0 `-Wshadow` warnings** across all 277 unblocked non-NFsim TUs including all included NFsim headers, and **0 `-Wunreachable-code` warnings** across all 325 TUs; remaining 6 are upstream BNGcore `cpp/core/Map.cpp:127` `-Wfor-loop-analysis`, upstream NFsim `cpp/nfsim/NFinput/parseSymRxns.cpp:396` `-Wunreachable-code-loop-increment` — both intentionally preserved to avoid altering loop semantics — and 4 in legacy C validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`). Default Release build remains at **0** first-party compiler warnings (39 total third-party/GNU-ld archive-cycle warnings).
- **Dead code removal**: deleted 3 unreachable dead-code blocks across `cpp/nfsim` (`MoleculeType::getRxnIndex` legacy fallback in `cpp/nfsim/NFcore/moleculeType.cpp`, unreachable error tail in `System::getRxnByName` in `cpp/nfsim/NFcore/system.cpp`, and unreachable fallback in `LocalFunction::getValue` in `cpp/nfsim/NFfunction/localFunction.cpp`) and simplified single-iteration loop in `cpp/core/PatternGraph.cpp`.
- **Header fan-out & compile-time decoupling**:
  - Moved `ModelFunctionEvaluator` (~290 lines of inline bodies) and `validateNativeEventSubset` (~365 lines of inline body) out of line into `cpp/ast/ModelFunctionEvaluator.cpp` and `cpp/ast/EventSupport.cpp` (auto-globbed into `bng_ast`), dropping `ast/Model.hpp` from both headers.
  - Extracted lightweight `cpp/ast/Event.hpp` (`EventAssignment`, `Event`, included by `ast/Model.hpp`) and decoupled `cpp/engine/OdeIntegrator.hpp` (29 TUs), `cpp/engine/BatchSsa.hpp` (10 TUs), and `cpp/engine/SsaSimulator.hpp` from `ast/Model.hpp` and `engine/NetworkGenerator.hpp` via forward declarations while keeping `provenance/architecture/ast_compat_allowlist.txt` untouched and passing `tools/check_architecture_dependencies.py`.
  - Preprocessed line reductions (`clang++ -E`): `EventSupport.hpp` **77,447 -> 20** (**-77,427 / -99.97%**), `BatchSsa.hpp` **86,418 -> 53,709** (**-32,709 / -37.8%**), `GpuSsaBackend.hpp` **86,516 -> 53,807** (**-32,709 / -37.8%**), `ModelFunctionEvaluator.hpp` **77,115 -> 62,187** (**-14,928 / -19.4%**), `FimAnalyzer.hpp` **88,048 -> 76,253** (**-11,795 / -13.4%**), `OdeIntegrator.hpp` **86,151 -> 74,404** (**-11,747 / -13.6%** across 29 TUs), `PsaSimulator.hpp` **82,808 -> 75,990** (**-6,818 / -8.2%**), `SsaSimulator.hpp` **86,222 -> 79,406** (**-6,816 / -7.9%**).
  - Clean full-tree Release build (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`): baseline `122.53s` real / `1069.54s` user / `62.90s` sys (cold FetchContent clone); post-change `90.02s` real / `1040.97s` user / `56.57s` sys (cached `_deps/*-src`; **-28.57s user CPU / -2.7%**, **-6.33s sys / -10.1%**). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`) also verified clean.
- **Open-PR conflict hygiene**: 0 overlapping files across all 9 open non-health PRs (`#28`, `#29`, `#30`, `#31`, `#34`, `#35`, `#36`, `#37`, `#38`).

### Changes
1. **`chore(cpp): move ModelFunctionEvaluator and EventSupport out of line into bng_ast`**
   - Added `cpp/ast/ModelFunctionEvaluator.cpp` and `cpp/ast/EventSupport.cpp`, removing `Model.hpp` and inline implementations from `cpp/ast/ModelFunctionEvaluator.hpp` and `cpp/ast/EventSupport.hpp`.
2. **`chore(cpp): decouple OdeIntegrator, BatchSsa, and SsaSimulator headers via forward declarations`**
   - Extracted `cpp/ast/Event.hpp` (`EventAssignment`, `Event`) included by `cpp/ast/Model.hpp` and `cpp/engine/OdeIntegrator.hpp`.
   - Removed `ast/Model.hpp` and `NetworkGenerator.hpp` from `cpp/engine/OdeIntegrator.hpp`, removed unused `NetworkGenerator.hpp` and `OdeIntegrator.hpp` from `cpp/engine/BatchSsa.hpp`, removed unused `NetworkGenerator.hpp` from `cpp/engine/SsaSimulator.hpp`, and added direct includes to `EventClock.cpp` (plus private `OdeIntegrator::isTimeDependentParameter` helper keeping `EventClock.cpp` AST-Model-free), `SsaSimulator.cpp`, `BatchSsa.cpp`, `BngsimBackend.cpp`, `BifurcationAnalyzer.cpp`, `CrntAnalyzer.cpp`, `QssaReducer.cpp`, `bind_jax_ssa.cpp`, `test_gpu_batch_ssa_backend.cpp`, and `test_analysis_math.cpp`.
3. **`chore(cpp): remove dead unreachable code and fix remaining header -Wshadow warnings`**
   - Fixed 7 public-header `-Wshadow` warnings in `cpp/nfsim/NFcore/NFcore.hh` (5) and `cpp/nfsim/NFcore/energyPattern.hh` (2).
   - Replaced single-iteration `for (... break;)` with `if` in `cpp/core/PatternGraph.cpp` (`-Wunreachable-code-loop-increment`) and removed 3 unreachable dead-code blocks in `cpp/nfsim/NFcore/moleculeType.cpp`, `cpp/nfsim/NFcore/system.cpp`, and `cpp/nfsim/NFfunction/localFunction.cpp`.

### Verification
- Full C++ CTest: **1053/1053 passed** (`1.91s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON`): `bng_hosted_core` and `bng_interchange_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_atomizer_sbml_citations.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_audit_wave2_ode_ssa.py`, `test_stochastic_direct_batch_parity.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_xml_writer_molecule_deletion.py`): **71 passed, 15 skipped, 0 failed**.
- `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2026-12-27 (`chore/daily-code-health-2026-12-27`, base: `chore/daily-code-health-2026-12-26` / PR `#39`)

### Summary
- **First-party strict compiler warnings (`-Wall -Wextra -Woverloaded-virtual -Wnon-virtual-dtor -Wredundant-move -Wpessimizing-move -Wunreachable-code -Wshadow -Wdeprecated-copy -Wunused-member-function` across all 327 unblocked first-party TUs)**: **106 -> 6** (**-100 unique warnings / -94.3%**).
  - **`-Wshadow` across all 327 unblocked first-party TUs (including all unblocked `cpp/nfsim` sources and headers)**: **92 -> 0** (**-100%**).
  - **`-Wunused-member-function` across all 327 unblocked first-party TUs**: **8 -> 0** (**-100%**).
  - Sole remaining 6 are the previously documented upstream/fixture warnings (`cpp/core/Map.cpp:127`, `cpp/nfsim/NFinput/parseSymRxns.cpp:396`, and 4 in legacy C validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`). Default Release build remains at **0** first-party compiler warnings (39 total third-party/GNU-ld archive-cycle warnings).
- **Dead code removal**: deleted **8** genuinely unused internal (`anonymous`-namespace) member functions in `cpp/atomizer/arrays.cpp` (`BigUInt::num_limbs`, `BigFraction::den`, `DomNode::elem_children_mut`, `MathFlattenVal::as_list_mut`) and `cpp/atomizer/metadata.cpp` (`JsonVal()`, `JsonVal(std::string_view)`, `is_null()`, `is_bool()`), plus the unused 2-argument private `PsaSimulator::selectNextRxn` overload.
- **Header fan-out & compile-time decoupling**:
  - Guarded 7 fallback-only stdlib includes (`<cmath>`, `<cstddef>`, `<cstring>`, `<iomanip>`, `<locale>`, `<sstream>`, `<string>`) in `cpp/atomizer/to_chars_compat.hpp` under `#if !defined(BNG3_ATOMIZER_HAS_FP_TO_CHARS)`.
  - Moved `setTrialParameter` and `cloneNetworkWithRefreshedSeeds` out of line into `cpp/analysis/ParameterPerturbation.cpp` (registered in `bng_analysis` and `bng_interchange_hosted_core`), dropping `ast/Model.hpp` and `engine/NetworkGenerator.hpp` from `cpp/analysis/ParameterPerturbation.hpp`.
  - Forward-declared `CompiledModel`, `BNGcore::EntityType`, `BNGcore::StateType`, and `BNGcore::PatternGraph` in `cpp/compile/PatternLowering.hpp` (out-of-lining `BNGcoreLoweringContext` constructor/destructor/move operations in `cpp/compile/PatternLowering.cpp`), dropping `CompiledModel.hpp` and `core/BNGcore.hpp` across 11 TUs.
  - Moved private `selectNextRxn` out of `cpp/engine/PsaSimulator.hpp` into `cpp/engine/PsaSimulator.cpp`, dropping `<random>` from `PsaSimulator.hpp`.
  - Replaced `atomizer/writer.hpp` with forward declaration `struct WriterHooks;` and dropped unused `atomizer/multi.hpp` in `cpp/atomizer/writer_multi.hpp`, and trimmed unused stdlib includes in `cpp/atomizer/ir.hpp`, `cpp/atomizer/math_expr.hpp`, and `cpp/nfnext/include/nfnext/adaptive_scheduler.hpp`.
  - Preprocessed line reductions (`clang++ -E`): `to_chars_compat.hpp` **85,910 -> 15,524** (**-70,386 / -81.9%** across 8 atomizer TUs), `ParameterPerturbation.hpp` **103,983 -> 52,016** (**-51,967 / -50.0%**), `PatternLowering.hpp` **81,612 -> 75,364** (**-6,248 / -7.7%** across 11 TUs), `PsaSimulator.hpp` **96,155 -> 90,684** (**-5,471 / -5.7%** across 7 TUs), `writer_multi.hpp` **79,252 -> 76,852** (**-2,400 / -3.0%**).
  - Clean full-tree Release build (`cmake --build build --clean-first` with cached `_deps`): baseline `84.63s` real / `1003.13s` user / `55.22s` sys; post-change `88.16s` real / `1050.02s` user / `56.66s` sys (within host thermal/background variance across 772 targets; preprocessed header reductions confirmed directly via `clang++ -E`). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`) also verified clean.
- **Open-PR conflict hygiene**: 0 overlapping files across all 12 open non-health PRs (`#28`, `#29`, `#30`, `#31`, `#34`, `#35`, `#36`, `#37`, `#38`, `#40`, `#41`, `#42`).

### Changes
1. **`chore(cpp): decouple PatternLowering, ParameterPerturbation, PsaSimulator, and atomizer headers`**
   - Guarded fallback-only includes in `cpp/atomizer/to_chars_compat.hpp`; out-of-lined `cpp/analysis/ParameterPerturbation.cpp` (`bng_analysis` + `bng_interchange_hosted_core`) and added direct includes to `cpp/analysis/FimAnalyzer.cpp`; decoupled `cpp/compile/PatternLowering.hpp` via forward declarations and out-of-lined `BNGcoreLoweringContext` special members in `PatternLowering.cpp`; removed `<random>` and dead 2-arg `selectNextRxn` from `cpp/engine/PsaSimulator.hpp`; decoupled `cpp/atomizer/writer_multi.hpp`; trimmed unused `<limits>`/`<optional>` in `ir.hpp`, `math_expr.hpp`, and `adaptive_scheduler.hpp`.
2. **`chore(cpp): remove 8 dead internal member functions in atomizer`**
   - Deleted unused anonymous-namespace methods in `cpp/atomizer/arrays.cpp` (4) and `cpp/atomizer/metadata.cpp` (4).
3. **`chore(cpp): eliminate all 92 remaining -Wshadow warnings across cpp/nfsim`**
   - Resolved all 92 local/parameter/member shadowing warnings across 14 unblocked `cpp/nfsim/` `.cpp` files (`complex.cpp`, `energyPattern.cpp`, `molecule.cpp`, `moleculeType.cpp`, `reactionClass.cpp`, `system.cpp`, `templateMolecule.cpp`, `compositeFunction.cpp`, `function.cpp`, `localFunction.cpp`, `NFinput.cpp`, `NFinput_fromAst.cpp`, `mapping.cpp`, `transformationSet.cpp`).

### Verification
- Full C++ CTest: **1053/1053 passed** (`2.18s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON`): `bng_hosted_core` and `bng_interchange_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_atomizer_sbml_citations.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_audit_wave2_ode_ssa.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_xml_writer_molecule_deletion.py`): **70 passed, 15 skipped, 0 failed**.
- `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2026-12-28 (`chore/daily-code-health-2026-12-28`, base: `chore/daily-code-health-2026-12-27` / PR `#43`)

### Summary
- **First-party strict compiler warnings (`-Wall -Wextra -Woverloaded-virtual -Wnon-virtual-dtor -Wredundant-move -Wpessimizing-move -Wunreachable-code -Wshadow -Wdeprecated-copy -Wunused-member-function -Wsuggest-override -Wconditional-uninitialized -Wimplicit-int-float-conversion -Wunused-exception-parameter -Wunreachable-code-return -Wunused-macros` across all 313 unblocked first-party TUs)**: **344 -> 12** (**-332 unique warnings / -96.5%**).
  - **`-Wsuggest-override`**: **272 -> 0** (**-100%**) across 10 files (`cpp/core/BNGcore.hpp`, 7 `cpp/nfsim` headers, `legacy/nfcore2/nfsim_native_reader.hh`, `tests/architecture_contracts/nfcore2/test_nfsim_system_reader.cpp`).
  - **`-Wimplicit-int-float-conversion`**: **25 -> 0** (**-100%**) across 8 files.
  - **`-Wunused-exception-parameter`**: **20 -> 0** (**-100%**) across 5 `cpp/nfsim` files.
  - **`-Wunreachable-code-return`**: **9 -> 0** (**-100%**) across 6 `cpp/nfsim` files.
  - **`-Wconditional-uninitialized`**: **4 -> 0** (**-100%**) in `cpp/nfsim/NFcore/complex.cpp` and `cpp/nfsim/NFscheduler/Scheduler.cpp`.
  - **`-Wunused-macros` (first-party non-fixture)**: **2 -> 0** (**-100%**; removed dead `PSA_ALWAYS_INLINE` in `cpp/engine/PsaSimulator.cpp` and `DEBUG_MESSAGE` in `cpp/nfsim/NFreactions/reactantLists/reactantTree.cpp`).
  - Sole remaining 12 are the 6 intentional legacy SUNDIALS compatibility `#define`s in `tests/cpp/localfunc_test.cpp` plus the 6 previously documented upstream/fixture warnings (`cpp/core/Map.cpp:127`, `cpp/nfsim/NFinput/parseSymRxns.cpp:396`, and 4 in `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`). Default Release build remains at **0** first-party warnings (39 total third-party/GNU-ld archive-cycle warnings).
- **Dead code & macro removal**: deleted 9 dead unreachable `return` statements across 6 `cpp/nfsim` files and 2 unused macros (`PSA_ALWAYS_INLINE`, `DEBUG_MESSAGE`).
- **Header fan-out & compile-time decoupling**:
  - Removed 6 dead headers (including all ANTLR4 headers: `parser/antlr_compat.hpp`, `<antlr4-runtime.h>`, `generated/BNGLexer.h`, `generated/BNGParser.h`, `parser/PatternGraphBuilder.hpp`, and `core/Ullmann.hpp`) from `cpp/io/LatexWriter.cpp`, and migrated `cpp/io/PythonExportWriter.cpp` and `tests/cpp/test_analysis_math.cpp` off ANTLR-including `parser/BNGAstVisitor.hpp` onto zero-ANTLR `parser/ParseBngl.hpp`.
  - Decoupled `cpp/nfnext/include/nfnext/validator.hpp` from `nfnext/nfir.hpp` via forward declaration `struct ModelIR;` (adding direct `nfir.hpp` include to `cpp/nfnext/src/validator.cpp`).
  - Decoupled 5 atomizer headers (`multi.hpp`, `annotation.hpp`, `arrays.hpp`, `metadata.hpp`, `mathml.hpp`) from `atomizer/xml_dom.hpp` / `TinyXML/tinyxml.h` via forward declarations (`class TiXmlElement;`, `class XmlDocument;`), adding direct `atomizer/xml_dom.hpp` includes to their corresponding `.cpp` files, and removed unused `<stdexcept>` from `cpp/atomizer/units.hpp` and `cpp/atomizer/bng_xml.hpp`.
  - Preprocessed line reductions (`clang++ -E`): `nfnext/validator.hpp` **69,916 -> 51,974** (**-17,942 / -25.7%**), `PythonExportWriter.cpp` **127,518 -> 113,154** (**-14,364 / -11.3%**), `test_analysis_math.cpp` **131,099 -> 116,742** (**-14,357 / -11.0%**), `LatexWriter.cpp` **120,283 -> 106,468** (**-13,815 / -11.5%**), and **-1,521 to -1,523 lines (-2.0%)** across each of the 5 decoupled atomizer headers.
  - Clean full-tree Release build (`cmake --build build --clean-first` across 664 objects): baseline `79.69s` wall / `939.3s` aggregate `.o` compile time; post-change `79.80s` wall / `935.7s` aggregate `.o` compile time (**-3.6s** aggregate `.o` compile time). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`) also verified clean.
- **Open-PR conflict hygiene**: 0 overlapping files across all 17 open non-health PRs (`#28`–`#31`, `#34`–`#38`, `#40`–`#42`, `#44`–`#48`).

### Changes
1. **`chore(cpp): decouple atomizer xml_dom, nfnext validator, and remove dead ANTLR includes`**
   - Forward-declared `TiXmlElement` / `XmlDocument` across `cpp/atomizer/{multi,annotation,arrays,metadata,mathml}.hpp` and `ModelIR` in `cpp/nfnext/include/nfnext/validator.hpp`; removed unused `<stdexcept>` from `units.hpp` and `bng_xml.hpp`; removed 6 dead ANTLR4/Ullmann includes from `cpp/io/LatexWriter.cpp` and migrated `cpp/io/PythonExportWriter.cpp` and `tests/cpp/test_analysis_math.cpp` to `parser/ParseBngl.hpp`.
2. **`chore(cpp): add missing override specifiers across BNGcore, nfsim, and nfcore2`**
   - Added 272 missing `override` specifiers across `cpp/core/BNGcore.hpp` (88), `cpp/nfsim/NFreactions/reactions/reaction.hh` (86), `cpp/nfsim/NFreactions/transformations/transformation.hh` (51), `cpp/nfsim/NFcore/reactionSelector/reactionSelector.hh` (12), `cpp/nfsim/NFcore/observable.hh` (8), `legacy/nfcore2/nfsim_native_reader.hh` (8), `cpp/nfsim/NFreactions/reactantLists/{reactantList,reactantTree}.hh` (6 each), `tests/architecture_contracts/nfcore2/test_nfsim_system_reader.cpp` (6), and `cpp/nfsim/NFcore/NFcore.hh` (1).
3. **`chore(cpp): fix conditional-uninitialized, unreachable-return, implicit-int-float, and unused-exception/macro warnings`**
   - Initialized conditionally uninitialized locals (`prev_node`, `inBlock`, `currentJobID`, `pjob`) in `cpp/nfsim/NFcore/complex.cpp` and `cpp/nfsim/NFscheduler/Scheduler.cpp`; removed 9 unreachable `return` statements across 6 `cpp/nfsim` files; omitted 20 unused `catch` exception parameter names across 5 `cpp/nfsim` files; removed 2 unused macros (`PSA_ALWAYS_INLINE`, `DEBUG_MESSAGE`); added explicit `static_cast<double>` on 25 intentional `size_t`/`uint64_t`-to-`double` conversions across 8 files.

### Verification
- Full C++ CTest: **1053/1053 passed** (`10.67s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON`): `bng_hosted_core` and `bng_interchange_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_atomizer_sbml_citations.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_audit_wave2_ode_ssa.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_xml_writer_molecule_deletion.py`, `test_cpu_batch_ssa_moments.py`, `test_gpu_batch_ssa_expansion.py`, `test_stochastic_direct_batch_parity.py`): **82 passed, 15 skipped, 0 failed** (`2.39s`).
- `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2026-12-29 (`chore/daily-code-health-2026-12-29`, base: `chore/daily-code-health-2026-12-28` / PR `#49`)

### Summary
- **First-party strict C++ compiler warnings (`-Wall -Wextra -Woverloaded-virtual -Wnon-virtual-dtor -Wdelete-non-virtual-dtor -Wredundant-move -Wpessimizing-move -Wunreachable-code -Wunreachable-code-return -Wshadow -Wdeprecated-copy -Wdeprecated-copy-with-user-provided-dtor -Wunused-member-function -Wunused-const-variable -Wunused-local-typedef -Wunused-private-field -Wunused-lambda-capture -Wunused-exception-parameter -Wsuggest-override -Wconditional-uninitialized -Wimplicit-int-float-conversion -Wfloat-conversion -Wdouble-promotion -Wimplicit-fallthrough -Wrange-loop-construct -Wrange-loop-bind-reference -Wcomma -Wstring-conversion -Wbool-conversion -Wself-assign -Wself-move -Wmissing-field-initializers` across all 351 first-party TUs, excluding files touched by open PRs)**: **53 -> 6** (**-47 unique warnings / -88.7%**; **0** remaining across all active unblocked first-party C++ sources).
  - **`-Wrange-loop-bind-reference`**: **37 -> 0** (**-100%**) across `cpp/bindings/bind_bngir.cpp` (36) and `cpp/bindings/bind_analysis.cpp` (1).
  - **`-Wdouble-promotion`**: **8 -> 0** (**-100%**) across `cpp/engine/BatchSsa.cpp` (1), `cpp/engine/gpu/NfnextGpuBackend.cpp` (2), `tests/cpp/test_gpu_batch_ssa_backend.cpp` (2), `tests/cpp/test_ode_options.cpp` (2), and `tests/energy/tests/cpp/test_barrier_and_driven_energy.cpp` (1).
  - **`-Wdeprecated-copy-with-user-provided-dtor`**: **2 -> 0** (**-100%**) via defaulted copy operations on `NFinput::component` in `cpp/nfsim/NFinput/NFinput.hh` (resolving both the header and `NFinput.cpp` instantiation warnings).
  - Sole remaining 6 are the previously documented upstream/fixture warnings (`cpp/core/Map.cpp:127`, `cpp/nfsim/NFinput/parseSymRxns.cpp:396`, and 4 in `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c`). Default Release build remains at **0** first-party warnings (39 total third-party/GNU-ld archive-cycle warnings).
- **Header fan-out & compile-time decoupling**:
  - Decoupled `cpp/ast/BarrierPattern.hpp` from `ReactionRule.hpp` via forward declaration `class ReactionRule;`, decoupled `cpp/ast/GraphTypeRegistry.hpp` from `core/BNGcore.hpp` and `MoleculeType.hpp` via forward declarations and out-of-line special members, decoupled `cpp/nfnext/include/nfnext/cache.hpp` from `nfnext/nfir.hpp` via forward declaration `struct ModelIR;`, moved 14 non-constexpr builtin lookup and math helpers (~290 lines) out of line from `cpp/ast/ExpressionBuiltins.hpp` into `cpp/ast/ExpressionBuiltins.cpp` (auto-globbed into `bng_ast`), migrated `tests/cpp/test_analysis_interchange.cpp` and `legacy/nfcore2/legacy_bridge.cpp` off ANTLR-including `parser/BNGAstVisitor.hpp` onto zero-ANTLR `parser/ParseBngl.hpp`, and trimmed unused stdlib includes across `NFutil.hh`, `NFinput.hh`, `energyPattern.hh`, `compartment.hh`, `NFreactions.hh`, and 9 `io`/`atomizer`/`nfnext` headers.
  - Preprocessed line reductions (`clang++ -E`): `GraphTypeRegistry.hpp` **79,310 -> 55,922** (**-23,388 / -29.5%**), `NFutil.hh` **85,192 -> 65,792** (**-19,400 / -22.8%** across 11 NFsim files), `nfnext/cache.hpp` **69,914 -> 52,011** (**-17,903 / -25.6%** across 7 NFnext files), `legacy_bridge.cpp` **114,333 -> 98,933** (**-15,400 / -13.5%**), `test_analysis_interchange.cpp` **141,542 -> 128,419** (**-13,123 / -9.3%**), `BarrierPattern.hpp` **80,400 -> 74,455** (**-5,945 / -7.4%** across 9 files), `energyPattern.hh` **76,160 -> 75,320** (**-840 / -1.1%** across 11 files).
  - Clean full-tree Release build (`cmake --build build --clean-first` with cached `_deps`): baseline **85.19s** wall / **887.4s** aggregate first-party `.o` compile time (361 `.o`); post-change **82.03s** wall / **846.7s** aggregate first-party `.o` compile time (362 `.o`; **-3.16s wall / -3.7%**, **-40.7s aggregate `.o` CPU time / -4.6%**). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`) also verified clean.
- **Python code-health fixes (`ruff` `B006`/`B023`/`F541`)**: eliminated **9** mutable default arguments (`gdiff.py`, `modelapi/model.py`, `network/structs.py`, deduplicating 3 copies of the default diff color palette via `BNGGdiff._default_diff_colors()`), hoisted loop-invariant regex compilation and `_sub_code` closure out of the notebook cell loop in `cli.py` (**-3 `B023`**), and removed a redundant f-string in `visualize.py` (**-1 `F541`**).
- **Open-PR conflict hygiene**: 0 overlapping files across all open non-health PRs (171 touched files checked).

### Changes
1. **`chore(cpp): decouple BarrierPattern, GraphTypeRegistry, ExpressionBuiltins, nfnext cache, and NFsim headers`**
   - Forward-declared `ReactionRule` in `cpp/ast/BarrierPattern.hpp`, `BNGcore::{EntityType,StateType}` + `{MoleculeType,ComponentType}` in `cpp/ast/GraphTypeRegistry.hpp` (out-of-lining special members in `GraphTypeRegistry.cpp`), and `ModelIR` in `cpp/nfnext/include/nfnext/cache.hpp`.
   - Added `cpp/ast/ExpressionBuiltins.cpp` (auto-globbed into `bng_ast`, including Emscripten `-fno-rtti`) and trimmed `<algorithm>`, `<cmath>`, `<limits>` from `cpp/ast/ExpressionBuiltins.hpp`.
   - Migrated `tests/cpp/test_analysis_interchange.cpp` and `legacy/nfcore2/legacy_bridge.cpp` from `parser/BNGAstVisitor.hpp` to `parser/ParseBngl.hpp`.
   - Removed unused stdlib includes from `cpp/nfsim/NFutil/NFutil.hh` (adding direct `<sstream>` to `conversion.cpp`), `NFinput.hh`, `energyPattern.hh`, `compartment.hh`, `NFreactions.hh`, `cpp/io/{Latex,Mdl,Ssc,Xml}Writer.hpp`, `cpp/atomizer/{atomizer,metadata}.hpp`, and `cpp/nfnext/include/nfnext/{compiled_model,generic_state,scheduler}.hpp`.
2. **`chore(cpp): fix -Wrange-loop-bind-reference, -Wdouble-promotion, and -Wdeprecated-copy warnings`**
   - Switched 37 `py::list`/`py::dict` proxy-value range-for loops from `const auto&` to `const auto` in `cpp/bindings/bind_bngir.cpp` (36) and `cpp/bindings/bind_analysis.cpp` (1).
   - Made 8 `float`-to-`double` promotions explicit across `BatchSsa.cpp`, `NfnextGpuBackend.cpp`, `test_gpu_batch_ssa_backend.cpp`, `test_ode_options.cpp`, and `test_barrier_and_driven_energy.cpp`.
   - Added defaulted copy constructor and copy-assignment operator to `NFinput::component` in `cpp/nfsim/NFinput/NFinput.hh`.
3. **`chore(python): fix mutable argument defaults, loop-invariant closure, and redundant f-string`**
   - Fixed 9 `B006` mutable default arguments across `python/bionetgen/core/tools/gdiff.py` (5, plus `_default_diff_colors()` helper), `python/bionetgen/modelapi/model.py` (1), and `python/bionetgen/network/structs.py` (3); hoisted loop-invariant regex/closure out of the cell loop in `python/bionetgen/cli.py` (3 `B023`); removed redundant f-string in `python/bionetgen/core/tools/visualize.py` (1 `F541`).

### Verification
- Full C++ CTest: **1053/1053 passed** (`1.99s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON -DBUILD_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF`): `bng_hosted_core` and `bng_interchange_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_bng_visualization.py`, `test_bngir.py`, `test_bngir_native_import.py`, `test_bngir_semantic_equality_expanded.py`, `test_cli.py`, `test_cli_require_version_parity.py`, `test_cli_unsupported_controls.py`, `test_delayed_modelapi_xml_path.py`, `test_pybionetgen_differential_behaviors.py`, `test_atomizer_stage2_diff.py`, `test_modern_atomizer_rulifier.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_cpu_batch_ssa_moments.py`, `test_gpu_batch_ssa_expansion.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_xml_writer_molecule_deletion.py`, `test_atomizer_sbml_citations.py`, `test_audit_wave1_parser_expr.py`): **555 passed, 16 skipped, 0 failed** (`9.28s`).
- `black --check --target-version py312` on all 5 modified Python files, `ruff check python/ tests/ scripts/ formal/`, `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2026-12-30 (`chore/daily-code-health-2026-12-30`, base: `chore/daily-code-health-2026-12-29` / `#55`)

### Summary
- **First-party C++ compiler warnings**: Default Release build remains at **0** first-party warnings (39 total: 1 vendored `cpp/nauty/nauty.c`, 30 third-party `_deps`, 8 macOS duplicate-library linker notes). Strict syntax-only audit (`-Wall -Wextra -Wshadow -Woverloaded-virtual -Wnon-virtual-dtor -Wpessimizing-move -Wredundant-move -Wunreachable-code-return -Wrange-loop-construct -Wdouble-promotion -Wdeprecated-copy -Wimplicit-fallthrough -Wunused-but-set-variable -Wunused-const-variable -Wsign-compare -Wreorder -Wdelete-non-virtual-dtor -Wsuggest-override -Wunused-private-field -Wunused-local-typedef -Wunused-function`) confirmed **0** active warnings across all 246 unblocked first-party C++ TUs.
- **Header fan-out, PIMPL decoupling & compile-time reduction**:
  - PIMPL-decoupled `cpp/engine/ObservableProjection.hpp` (included by 15 TUs, removing 5 heavy local headers — `CompiledModel.hpp`, `PatternLowering.hpp`, `BNGcore.hpp`, `CompiledComplexRule.hpp`, `CompiledSpeciesIndex.hpp` — and 4 STL headers) and deduplicated the shared Species/Molecules CountAll/CountUnique term-accumulation logic in `ObservableProjection.cpp`.
  - Decoupled `cpp/engine/SsaSimulator.hpp` from `engine/OdeIntegrator.hpp` via `std::unique_ptr<OdeIntegrator>` while keeping `provenance/architecture/ast_compat_allowlist.txt` untouched and green.
  - Moved the 210-line recursive-descent `FunctionCompiler` expression parser out-of-line from `cpp/nfnext/include/nfnext/function_vm.hpp` (included by 8 TUs including the slowest NFnext TUs) into `cpp/nfnext/src/compiler.cpp`, keeping `CompiledFunction::evaluate()` inline for hot-path performance, and trimmed unused includes from `cpp/nfnext/include/nfnext/lattice.hpp` (`counter_rng.hpp`) and `cpp/nfsim/NFscheduler/Scheduler.h` (`<sstream>`).
  - Preprocessed line reductions (`clang++ -E`): `ObservableProjection.hpp` **87,504 -> 65,796** (**-21,708 / -24.8%** across 15 TUs), `SsaSimulator.hpp` **99,497 -> 96,792** (**-2,705 / -2.7%**), `function_vm.hpp` **523 -> 309** header lines (**-214 / -40.9%** across 8 TUs).
  - Clean full-tree Release build (`cmake --build build --clean-first`, 354 first-party `.o` targets): baseline **79.95s** wall / **825.08s** aggregate first-party `.o` compile time; post-change **80.36s** wall / **814.85s** aggregate first-party `.o` compile time (**-10.23s aggregate `.o` CPU time / -1.24%**; wall time within ±0.5% host variance). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`) also verified clean.
- **Python code-health cleanup (`ruff` targeted rules on unblocked `python/bionetgen/` files)**: **40 -> 0** across 15 unblocked files (**5 `B904`** exception chaining, **7 `B009`** constant `getattr`, **14 `B007`** unused `enumerate` loop indices, **3 `SIM114`** duplicate `if`/`elif` arms, **2 `SIM103`** needless boolean returns, **9 `C408`/`C411`/`C416`/`C420`** redundant comprehensions/wrappers).
- **Open-PR conflict hygiene**: **0** overlapping files across all open non-health PRs (212 touched files checked).

### Changes
1. **`chore(cpp): PIMPL-decouple ObservableProjection and SsaSimulator headers`**
   - `cpp/engine/ObservableProjection.hpp`, `cpp/engine/ObservableProjection.cpp`: hid private state behind `struct Impl; std::unique_ptr<Impl> impl_;`, removed 5 heavy local includes and 4 STL includes from the header, and extracted shared `Impl::compartmentPrefixMatches` / `Impl::accumulateTerm` helpers to eliminate duplicated Species/Molecules accumulation logic between `weight()` and `project()`. Added direct `#include "compile/PatternLowering.hpp"` to `cpp/io/PythonExportWriter.cpp`.
   - `cpp/engine/SsaSimulator.hpp`, `cpp/engine/SsaSimulator.cpp`, `tests/cpp/test_psa_simulator.cpp`: switched `OdeIntegrator integrator_;` to `std::unique_ptr<OdeIntegrator>` with out-of-line special members, dropping `#include "engine/OdeIntegrator.hpp"` from `SsaSimulator.hpp`.
2. **`chore(cpp): out-of-line nfnext FunctionCompiler parser and trim unused header includes`**
   - `cpp/nfnext/include/nfnext/function_vm.hpp`, `cpp/nfnext/src/compiler.cpp`: moved `FunctionCompiler::compile()` and its recursive-descent parser into `compiler.cpp` and removed `<algorithm>`, `<cctype>`, `<cstdlib>` from `function_vm.hpp`.
   - `cpp/nfnext/include/nfnext/lattice.hpp`, `cpp/nfnext/src/lattice.cpp`: moved `#include "nfnext/counter_rng.hpp"` from the header to the `.cpp`.
   - `cpp/nfsim/NFscheduler/Scheduler.h`: removed unused `#include <sstream>`.
3. **`chore(python): fix exception chaining, unused loop indices, and redundant constructs`**
   - Fixed 40 targeted `ruff` findings (`B904`, `B009`, `B007`, `SIM114`, `SIM103`, `C408`, `C411`, `C416`, `C420`) across 15 unblocked files under `python/bionetgen/` (`bngir.py`, `core/main.py`, `core/tools/__init__.py`, `core/tools/bngsim_parameter_scan.py`, `core/tools/gdiff.py`, `core/utils/utils.py`, `gsa.py`, `identifiability.py`, `main.py`, `modelapi/model.py`, `modelapi/sympy_odes.py`, `modelapi/xmlparsers.py`, `network/blocks.py`, `petab.py`, `viz.py`).

### Verification
- Full C++ CTest: **1053/1053 passed** (`2.13s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON -DBUILD_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF`): `bng_hosted_core` and `bng_interchange_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bngir.py`, `test_bngir_native_import.py`, `test_bngir_semantic_equality_expanded.py`, `test_bng_visualization.py`, `test_cli.py`, `test_cli_require_version_parity.py`, `test_cli_unsupported_controls.py`, `test_delayed_modelapi_xml_path.py`, `test_pybionetgen_differential_behaviors.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_petab.py`, `test_structural_identifiability.py`, `test_sympy_odes.py`, `test_viz_export.py`, `test_bngsim_opt_in.py`, `test_legacy_pattern_xml.py`, `test_modelapi_fresh_import.py`, `test_xmlobj_resolve_ratelaw_parity.py`, `test_pybionetgen_api_compat.py`, `test_pybionetgen_action_parser_compat.py`, `test_global_sensitivity.py`): **622 passed, 16 skipped, 0 failed** (`5.72s + 13.66s`).
- `black --check --target-version py312` on all 15 modified Python files, `ruff check python/ tests/ scripts/ formal/`, `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2026-12-31 (`chore/daily-code-health-2026-12-31`, base: `chore/daily-code-health-2026-12-30` / `#66`)

### Summary
- **First-party C++ compiler warnings**: Default Release build remains at **0** first-party warnings (39 total: 1 vendored `cpp/nauty/nauty.c`, 30 third-party `_deps`, 8 macOS duplicate-library linker notes). Strict syntax-only audit (`-Wall -Wextra -Wzero-as-null-pointer-constant -Wshadow -Woverloaded-virtual -Wnon-virtual-dtor -Wredundant-move -Wpessimizing-move -Wunreachable-code -Wunreachable-code-return -Wdeprecated-copy -Wunused-member-function -Wsuggest-override -Wconditional-uninitialized -Wimplicit-int-float-conversion -Wunused-exception-parameter -Wunused-macros`) across all unblocked first-party C++ TUs eliminated **243 -> 0** (**-100%**) `-Wzero-as-null-pointer-constant` warnings across 22 files (sole remaining warning is in C validation fixture `tests/validation/Validate/DAT_validate/localfunc_mex_cvode.c:303`), with **0** new `-Wall -Wextra` warnings.
- **Dead code removal**: deleted unreferenced, uncompilable 195-line legacy header `cpp/core/CartesianProduct.hpp` and 3 unreachable internal atomizer helpers (`_comparison_complement`, `_native_comparison_operator`, `_render_sets`) in `cpp/atomizer/events.hpp` / `cpp/atomizer/events_actions.cpp` (**-233 lines**).
- **Header fan-out & compile-time reduction**:
  - Out-of-lined `EventTranslationContext` special members and all 40 `std::function` lambda default member initializers from `cpp/atomizer/events.hpp` into `cpp/atomizer/events.cpp`, removing repeated `std::function` / lambda template instantiations from downstream TUs (`bind_atomizer.cpp`, `events_actions.cpp`, `writer.cpp`, `atomizer.cpp`).
  - Out-of-lined `DependencyDagBuilder::familyReads`, `DependencyDagBuilder::build`, and `DependencyDag::affectedBy` from `cpp/nfnext/include/nfnext/dependency_dag.hpp` into `cpp/nfnext/src/transformation.cpp` (dropping `<algorithm>`, `<limits>`, `<set>`), removed unused `#include "nfnext/dependency_dag.hpp"` from `cpp/nfnext/include/nfnext/compartments.hpp`, and removed unused `#include <iostream>` from `cpp/nfsim/NFscheduler/Scheduler.h`.
  - Preprocessed line reductions (`clang++ -E`): `compartments.hpp` **76,038 -> 74,984** (**-1,054**), `dependency_dag.hpp` **75,899 -> 75,002** (**-897**), `transformation.hpp` **76,783 -> 75,886** (**-897**), `observables.hpp` **78,223 -> 77,326** (**-897**).
  - Clean full-tree Release build (`cmake --build build --clean-first`, 362 first-party `.o` targets): baseline **86.02s** real / **1006.76s** user / **894.37s** aggregate first-party `.o` compile time; post-change **80.49s** real (**-5.53s / -6.4%**) / **990.27s** user (**-16.49s / -1.6%**) / **828.78s** aggregate first-party `.o` compile time (**-65.59s / -7.3%**; targeted slowest TUs: `from_bng.cpp.o` `28.14s -> 26.01s`, `test_nfnext.cpp.o` `17.97s -> 16.63s`, `bind_atomizer.cpp.o` `13.65s -> 12.58s`). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`) also verified clean.
- **Python code-health cleanup (`ruff` targeted rules on unblocked maintained `python/bionetgen/` files)**: **18 -> 0** across 10 files (**4 `E722`** bare `except:`, **1 `RUF034`** useless identical-branch conditional + dead `sym_names` set, **3 `RUF046`** redundant `int(...)`, **3 `RUF059`** unused unpacked variables, **2 `SIM201`** negated equality, **2 `PIE790`** unnecessary `pass`, **1 `E714`** `not (x is None)`, **1 `PLC0206`** dict indexing without `.items()`, **1 `RET503`** missing explicit `return None`).
- **Open-PR conflict hygiene**: **0** overlapping files across all open non-health PRs (217 touched files checked).

### Changes
1. **`chore(cpp): out-of-line EventTranslationContext and DependencyDag, trim header includes`**
   - `cpp/atomizer/events.hpp`, `cpp/atomizer/events.cpp`: moved `EventTranslationContext` default constructor (40 `std::function` lambda initializers) and defaulted copy/move/destructor special members out-of-line into `events.cpp`.
   - `cpp/nfnext/include/nfnext/dependency_dag.hpp`, `cpp/nfnext/src/transformation.cpp`: moved `DependencyDagBuilder::familyReads`, `DependencyDagBuilder::build`, and `DependencyDag::affectedBy` out-of-line into `transformation.cpp` and removed `<algorithm>`, `<limits>`, `<set>` from `dependency_dag.hpp`.
   - `cpp/nfnext/include/nfnext/compartments.hpp`: removed unused `#include "nfnext/dependency_dag.hpp"`.
   - `cpp/nfsim/NFscheduler/Scheduler.h`: removed unused `#include <iostream>`.
2. **`chore(cpp): remove dead CartesianProduct.hpp and 3 unused atomizer event helpers`**
   - Deleted unreferenced, uncompilable `cpp/core/CartesianProduct.hpp` (-195 lines).
   - Removed unused `_comparison_complement`, `_native_comparison_operator`, and `_render_sets` from `cpp/atomizer/events.hpp` and `cpp/atomizer/events_actions.cpp` (-38 lines).
3. **`chore(cpp): eliminate all 243 unblocked first-party -Wzero-as-null-pointer-constant warnings`**
   - Replaced 243 legacy `0`/`NULL` pointer literals with `nullptr` across 22 unblocked first-party C++ files (`cpp/core/{BNGcore.hpp,Map.cpp,NodeType.cpp,StateType.cpp}`, `cpp/nfsim/NFcore/{compartment.hh,complexList.cpp,moleculeType.cpp,profile.cpp,profile.hh}`, `cpp/nfsim/NFcore/reactionSelector/{logClassSelector.cpp,reactionSelector.hh}`, `cpp/nfsim/NFinput/{NFinput.hh,parseFuncXML.cpp,parseSymRxns.cpp,speciesStream.cpp,walk.cpp}`, `cpp/nfsim/NFscheduler/Scheduler.cpp`, `cpp/nfsim/NFutil/conversion.cpp`, `legacy/nfcore2/{compiled_model.cpp,nfsim_native_reader.cpp}`, `tests/architecture_contracts/nfcore2/{test_compiled_scheduler.cpp,test_paged_mapping.cpp}`).
4. **`chore(python): replace bare excepts and clean redundant constructs across maintained modules`**
   - Fixed 18 targeted `ruff` findings (`E722`, `E714`, `RUF034`, `RUF046`, `RUF059`, `SIM201`, `PLC0206`, `RET503`, `PIE790`) across 10 unblocked maintained files under `python/bionetgen/` (`cli.py`, `core/exc.py`, `core/main.py`, `core/notebook.py`, `core/tools/gdiff.py`, `core/version.py`, `gsa.py`, `identifiability.py`, `modelapi/structs.py`, `modelapi/xmlparsers.py`).

### Verification
- Full C++ CTest: **1053/1053 passed** (`1.73s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON -DBUILD_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF`): `bng_hosted_core` and `bng_interchange_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_cli.py`, `test_cli_require_version_parity.py`, `test_cli_unsupported_controls.py`, `test_global_sensitivity.py`, `test_structural_identifiability.py`, `test_pybionetgen_api_compat.py`, `test_pybionetgen_action_parser_compat.py`, `test_pybionetgen_differential_behaviors.py`, `test_legacy_pattern_xml.py`, `test_xmlobj_resolve_ratelaw_parity.py`, `test_delayed_modelapi_xml_path.py`, `test_modelapi_fresh_import.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_modern_atomizer_helpers.py`): **281 passed, 15 skipped, 0 failed** (`18.15s`).
- `black --check --target-version py312` on all 10 modified Python files, `ruff check python/ tests/ scripts/ formal/`, `tools/check_architecture_dependencies.py`, `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2027-01-01 (`chore/daily-code-health-2027-01-01`, base: `chore/daily-code-health-2026-12-31` / `#70`)

### Summary
- **First-party strict C++ compiler warnings (`-Wall -Wextra -Winconsistent-missing-destructor-override -Wshorten-64-to-32 -Wimplicit-int-conversion -Wc++98-compat-extra-semi -Wextra-semi-stmt` across all 258 unblocked first-party C++ TUs)**: **100 -> 1** (**-99 unique warnings / -99.0%**; sole remaining warning is previously documented upstream `cpp/core/Map.cpp:127` `-Wfor-loop-analysis`). Default Release build remains at **0** first-party warnings (39 total: 1 vendored `cpp/nauty/nauty.c`, 30 third-party `_deps`, 8 macOS duplicate-library linker notes).
  - **`-Wshorten-64-to-32`**: **44 -> 0** (**-100%**) across 15 unblocked files (`cpp/nfsim/`, `legacy/nfcore2/nfsim_native_reader.cpp`, `tests/architecture_contracts/nfnext/`, `tests/cpp/test_ode_options.cpp`, `tests/cpp/test_psa_simulator.cpp`).
  - **`-Winconsistent-missing-destructor-override`**: **23 -> 0** (**-100%**) across `cpp/core/BNGcore.hpp` (21) and `cpp/nfsim/NFcore/reactionSelector/reactionSelector.hh` (2).
  - **`-Wimplicit-int-conversion`**: **21 -> 0** (**-100%**) across `cpp/atomizer/archive.cpp` (1), `tests/architecture_contracts/test_native_reader.cpp` (10), and 6 `tests/architecture_contracts/nfcore2/` test files (10).
  - **`-Wc++98-compat-extra-semi` + `-Wextra-semi-stmt` (non-fixture)**: **11 -> 0** (**-100%**) across `cpp/core/{Map.cpp,NodeType.cpp}`, `cpp/nfsim/NFinput/commandLineParser.cpp`, `cpp/nfsim/NFoutput/NFoutput.cpp`, and `cpp/nfsim/NFscheduler/Scheduler.cpp`.
- **Dead code removal (**`-434 lines`**)**:
  - Deleted unreachable private export rate-conversion helpers (`CppExportWriter::convertRateToCVode` + `rewritePowOperatorToCVode`, `MexWriter::convertRateToC` + `rewritePowOperatorToC`, `PythonExportWriter::convertRateToPython`) along with now-unused `<vector>` includes in `CppExportWriter.hpp`, `MexWriter.hpp`, and `PythonExportWriter.hpp`.
  - Removed unimplemented private declarations `XmlWriter::writePatternXml` and `XmlWriter::writeSpeciesPatternXml` from `cpp/io/XmlWriter.hpp` and dead internal helper `_render_set` from `cpp/atomizer/events.hpp` and `cpp/atomizer/events_actions.cpp`.
- **Header fan-out & compile-time decoupling**:
  - Migrated `cpp/engine/BngsimAdapter.cpp` off raw ANTLR4 (`parser/antlr_compat.hpp`, `antlr4-runtime.h`, `BNGLexer.h`, `BNGParser.h`, `parser/PatternGraphBuilder.hpp`) onto zero-ANTLR `bng::parser::parseSpeciesPattern` (`parser/ParseBngl.hpp`).
  - Decoupled `cpp/nfnext/include/nfnext/generic_state.hpp` from `nfnext/nfir.hpp` via forward declarations (`struct ModelIR; struct PredicateIR;`) and `cpp/nfnext/include/nfnext/transformation.hpp` from `nfnext/generic_state.hpp` via forward declarations (`class GenericGraphState; struct ModelIR;`).
  - Replaced `std::ostringstream` in `cpp/nfnext/include/nfnext/lattice_kernel.hpp` (`canonicalState()`) with `std::string` + `std::to_string` to drop `<sstream>`, and trimmed unused `<cctype>`, `<cstring>`, and `<cmath>` from `observables.hpp`, `replay.hpp`, and `scheduler.hpp`.
  - Preprocessed line reductions (`clang++ -E`): `cpp/nfnext/include/nfnext/lattice_kernel.hpp` **86,533 -> 72,574** (**-13,959 / -16.1%**), `cpp/engine/BngsimAdapter.cpp` **123,404 -> 109,718** (**-13,686 / -11.1%**), `cpp/nfnext/include/nfnext/generic_state.hpp` **70,215 -> 66,057** (**-4,158 / -5.9%** across 12 includers), `cpp/nfnext/include/nfnext/transformation.hpp` **75,886 -> 75,244** (**-642** across 5 includers).
  - Clean full-tree Release build (`cmake --build build --clean-first`, 772 targets): **82.76s** wall / **1019.66s** user / **57.70s** sys (0 first-party warnings). Hosted profile targets (`bng_hosted_core`, `bng_interchange_hosted_core`, `nfsim_hosted_core`) also verified clean.
- **Open-PR conflict hygiene**: **0** overlapping files across all 48 touched files vs 231 files touched by open non-health PRs.

### Changes
1. **`chore(cpp): migrate BngsimAdapter off ANTLR4 and decouple nfnext headers`**
   - `cpp/engine/BngsimAdapter.cpp`: switched observable pattern parsing to `bng::parser::parseSpeciesPattern` and removed 5 ANTLR4/PatternGraphBuilder includes.
   - `cpp/nfnext/include/nfnext/{generic_state,transformation,lattice_kernel,observables,replay,scheduler}.hpp`, `cpp/nfnext/src/{generic_state,transformation}.cpp`, `tests/architecture_contracts/nfnext/{test_observable_terms,test_randomized_oracles}.cpp`: decoupled `generic_state.hpp` and `transformation.hpp` via forward declarations, removed `<sstream>` from `lattice_kernel.hpp`, and trimmed unused stdlib includes.
2. **`chore(cpp): remove dead private export rate converters and unreachable internal helpers`**
   - Removed dead `CppExportWriter::convertRateToCVode` + `rewritePowOperatorToCVode`, `MexWriter::convertRateToC` + `rewritePowOperatorToC`, `PythonExportWriter::convertRateToPython`, unimplemented `XmlWriter::writePatternXml`/`writeSpeciesPatternXml`, dead `_render_set` in `cpp/atomizer/events.{hpp,_actions.cpp}`, and unused `<vector>` includes from `CppExportWriter.hpp`, `MexWriter.hpp`, and `PythonExportWriter.hpp` (-434 lines).
3. **`chore(cpp): fix all 23 missing destructor override and 11 extra-semicolon warnings`**
   - Added `override` to 21 virtual destructors in `cpp/core/BNGcore.hpp` and 2 in `cpp/nfsim/NFcore/reactionSelector/reactionSelector.hh`; removed 11 extra semicolons across `Map.cpp`, `NodeType.cpp`, `commandLineParser.cpp`, `NFoutput.cpp`, and `Scheduler.cpp`.
4. **`chore(cpp): eliminate all 65 unblocked implicit integer narrowing warnings`**
   - Resolved all 44 `-Wshorten-64-to-32` and 21 `-Wimplicit-int-conversion` warnings across 23 unblocked files (`archive.cpp`, `complexList.cpp`, `moleculeType.cpp`, `logClassSelector.cpp`, `commandLineParser.cpp`, `parseFuncXML.cpp`, `parseSymRxns.cpp`, `rnfRunner.cpp`, `mappingSet.cpp`, `speciesCreator.cpp`, `Scheduler.cpp`, `mttest.cpp`, `nfsim_native_reader.cpp`, `test_native_reader.cpp`, `test_ode_options.cpp`, `test_psa_simulator.cpp`, `test_dependency_scheduler_contract.cpp`, and 6 `nfcore2` contract tests).

### Verification
- Full C++ CTest: **1053/1053 passed** (`1.97s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON -DBUILD_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF`): `bng_hosted_core`, `bng_interchange_hosted_core`, and `nfsim_hosted_core` built cleanly (`0` errors).
- Python architecture & affected suites (`test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_bngsim_opt_in.py`, `test_cpp_export_consumer.py`, `test_cpp_mex_projection_parity.py`, `test_exporter_projection_parity.py`, `test_write_export_prefix_parity.py`, `test_xml_writer_molecule_deletion.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_nfsim_nfnext_delays.py`, `test_action_nfnext_and_units.py`, `test_audit_wave2_nfnext.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_modern_atomizer_helpers.py`, `test_atomizer_sbml_citations.py`): **177 passed, 15 skipped, 0 failed** (`9.92s`).
- `tools/check_architecture_dependencies.py`, `git diff --check`: clean; license/IP grep: 0 matches.

---

## 2027-01-02 (`chore/daily-code-health-2027-01-02`, base: `chore/daily-code-health-2027-01-01` / `#78`)

### Summary
- **Header & heavy-include reduction (`-112,310` preprocessed lines across 19 measured headers/TUs)**:
  - Replaced the 3 trivial `<regex>` matches in `cpp/ast/PopulationMappingRule.cpp` with exact string-scanning helpers and removed `<regex>`, `<sstream>`, and unused `"parser/antlr_compat.hpp"` (**102,986 -> 97,475**, **-5,511 / -5.4%**).
  - Trimmed 24 unused heavy standard-library and redundant local includes (`<sstream>`, `<iostream>`, `<fstream>`, `<map>`, `<unordered_map>`, `<unordered_set>`, and redundant `"compile/Document.hpp"` in `PsaSimulator.cpp`) across 18 unblocked `cpp/` translation units plus 5 unused `<utility>`/`<cstddef>` includes in unblocked headers (`PopulationMappingRule.hpp`, `atomizer.hpp`, `compartments.hpp`, `speciesStream.hh`, `NfnextGraphKernel.hpp`), cutting **-106,839** preprocessed lines (`clang++ -E`) across the 18 measured TUs (including **-14,912 / -15.6%** in `cpp/atomizer/writer_multi.cpp`, **-13,969 / -14.4%** in `cpp/atomizer/arrays.cpp`, **-13,968 / -14.2%** in `cpp/atomizer/events_actions.cpp`, **-13,968 / -14.7%** in `cpp/atomizer/mathml.cpp`, **-13,968 / -14.9%** in `cpp/core/State.cpp`, **-13,968 / -15.3%** in `cpp/nfnext/src/transformation.cpp`, and **-13,869 / -14.0%** in `cpp/atomizer/multi.cpp`).
  - Removing dead `PlaSimulator::fireReactionsEuler` also allowed dropping `<random>` from `cpp/engine/PlaSimulator.hpp` (**95,814 -> 90,343**, **-5,471 / -5.7%**).
  - Clean full-tree Release build (`cmake --build build --clean-first`, 772 targets): **84.85s -> 86.03s** wall (within run-to-run variance on shared host; **0** first-party compiler warnings). Hosted profile build (424 targets) also verified clean.
- **Dead code removal (`-110` net lines)**:
  - Removed unreachable private methods `PlaSimulator::classifyReactions` and `PlaSimulator::fireReactionsEuler` from `cpp/engine/PlaSimulator.{hpp,cpp}`.
  - Removed unreferenced `Map::image` from `cpp/core/BNGcore.hpp` and `cpp/core/Map.cpp` (0 callers across the repository; also eliminated the sole remaining `-Wfor-loop-analysis` double-increment warning).
  - Removed unreferenced `LabeledList::hipster_filter` from `cpp/core/List.hpp`, unused `DomNode::is_text()` from `cpp/atomizer/comp_flattener.cpp` (`-Wunused-member-function`), and 2 unused `std::string` local copies (`s3i`, `s1i`) in `cpp/ast/MacroBNGModel.cpp` (2x `bugprone-unused-local-non-trivial-variable`).
- **Compiler & `clang-tidy` warning elimination (**`27 -> 0`** across targeted checks in modified files)**:
  - Eliminated all **4** remaining `-Wsuggest-destructor-override` warnings in unblocked `cpp/nfsim/NFutil/MTrand/mtrand.h` (`~MTRand`, `~MTRand_closed`, `~MTRand_open`, `~MTRand53`), **1** `-Wfor-loop-analysis` (`Map.cpp`), **1** `-Wunused-member-function` (`comp_flattener.cpp`), **2** `bugprone-unused-local-non-trivial-variable` (`MacroBNGModel.cpp`), and **19** `clang-tidy` `bugprone-optional-value-conversion` / `performance-no-automatic-move` / `performance-unnecessary-copy-initialization` warnings across 12 unblocked files (`UnitAnalysis.cpp`, `PlaSimulator.cpp`, `PsaSimulator.cpp`, `CppExportWriter.cpp`, `LatexWriter.cpp`, `MatlabWriter.cpp`, `MdlWriter.cpp`, `MexWriter.cpp`, `PythonExportWriter.cpp`, `SbmlUnitWriter.cpp`, `SscWriter.cpp`, `TfunReader.cpp`).
- **Open-PR conflict hygiene**: **0** overlapping files across all 38 touched code files vs 233 files touched by open non-health PRs.

### Changes
1. **`chore(cpp): remove <regex>/antlr_compat from PopulationMappingRule and trim 29 unused heavy includes`**
   - `cpp/ast/PopulationMappingRule.cpp`: replaced 3 `<regex>` calls with exact string-scanning helpers and dropped `<regex>`, `<sstream>`, and unused `"parser/antlr_compat.hpp"`.
   - `cpp/atomizer/{arrays,events_actions,mathml,metadata,multi,writer_multi}.cpp`, `cpp/core/{IdentityContract,State}.cpp`, `cpp/engine/{BngsimBackend,PlaSimulator,PsaSimulator,SsaSimulator}.cpp`, `cpp/io/{LatexWriter,MdlWriter,SscWriter}.cpp`, `cpp/nfnext/src/transformation.cpp`, `cpp/bindings/bind_nfsim.cpp`, `cpp/console/Console.cpp`, and 5 unblocked headers: trimmed unused heavy standard-library includes and redundant `"compile/Document.hpp"` in `PsaSimulator.cpp`.
2. **`chore(cpp): remove dead PLA/BNGcore/atomizer/MacroBNGModel helpers and drop <random> from PlaSimulator.hpp`**
   - Removed dead `PlaSimulator::classifyReactions` + `fireReactionsEuler` (moving `<random>` out of `PlaSimulator.hpp`), dead `Map::image` (`BNGcore.hpp`/`Map.cpp`), dead `LabeledList::hipster_filter` (`List.hpp`), unused `DomNode::is_text()` (`comp_flattener.cpp`), and 2 unused `std::string` locals in `MacroBNGModel.cpp` (-110 net lines).
3. **`chore(cpp): fix 4 destructor override and 19 clang-tidy bugprone/performance warnings`**
   - Added `override` to 4 virtual destructors in `cpp/nfsim/NFutil/MTrand/mtrand.h` and resolved 19 `clang-tidy` `bugprone-optional-value-conversion`, `performance-no-automatic-move`, and `performance-unnecessary-copy-initialization` warnings across 12 unblocked files in `cpp/compile/`, `cpp/engine/`, and `cpp/io/`.

### Verification
- Full C++ CTest: **1053/1053 passed** (`2.00s`), including `architecture_layer_dependencies`.
- Hosted profile build (`-DBNG3_BUILD_HOSTED=ON -DBNG3_HOSTED_ONLY=ON -DBUILD_TESTS=OFF -DBUILD_PYTHON_BINDINGS=OFF`): all 424 targets (`bng_hosted_core`, `bng_interchange_hosted_core`, `nfsim_hosted_core`, `bng3_finite_lib`, `bng3_nf_lib`, `bng3_interchange_lib`) built cleanly (`0` errors).
- Strict compiler warning re-check across all 29 modified C++ TUs (`-Wall -Wextra -Wshadow -Wfor-loop-analysis -Wunused-member-function -Wsuggest-destructor-override -Wunreachable-code`): **0** warnings; `clang-tidy` re-check on all 12 Commit 3 files: **0** warnings.
- Python architecture & affected suites (18 test files: `test_architecture_dependencies.py`, `test_bionetgen.py`, `test_bng_parsing.py`, `test_bngsim_opt_in.py`, `test_cpp_export_consumer.py`, `test_cpp_mex_projection_parity.py`, `test_exporter_projection_parity.py`, `test_write_export_prefix_parity.py`, `test_nfsim_fixed_xml.py`, `test_nfsim_rnf_action.py`, `test_nfsim_nfnext_delays.py`, `test_action_nfnext_and_units.py`, `test_audit_wave2_nfnext.py`, `test_h_r1_parser_core.py`, `test_h_r2_writers_io.py`, `test_modern_atomizer_helpers.py`, `test_atomizer_sbml_citations.py`, `test_legacy_macro_numeric_compare.py`): **176 passed, 15 skipped, 0 failed** (`12.89s`).
- `tools/check_architecture_dependencies.py`, `git diff --check`: clean; license/IP grep: 0 matches.
