# BNG3 WASM Optimization Ledger

Chronological ledger of profile-guided WebAssembly binary size, cold-init, and JS↔WASM marshaling optimizations for BNG3's hosted Emscripten targets (`bng3_finite`, `bng3_nf`, `bng3_interchange`).

---

## 2026-12-17 — Skipped (Active WASM v1 Feature PR #1161 Open & Conflicting)

*Folded from local pending log.*

- **Base (`origin/main`)**: `76189f65`
- **Reason**: PR [#1161](https://github.com/RuleWorld/BNG3/pull/1161) (`feat/bng3-wasm-v1`) introducing the ABI v1 modules (`bng3_finite`, `bng3_nf`, `bng3_interchange`) was still open and conflicting with `main`. Skipped editing legacy B0 smoke targets to avoid merge conflicts.

---

## 2026-12-18 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-18`)

- **Base**: `origin/main` (`0995e171`, immediately after PR #1161 merged)
- **Toolchain**: `emcc 6.0.10-git` (matches `scripts/wasm/versions.json` CI pin `6.0.10`), `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions`

### Profiling Findings
1. **SUNDIALS 7.x Object Libraries Missed `-Oz -flto`**: `cpp/CMakeLists.txt` applied `bng3_apply_hosted_wasm_size_flags` to wrapper static targets (`sundials_cvode_static`, etc.), leaving the underlying `sundials_*_obj_static` object libraries compiled at `-O3` without `-Oz` or `-flto`.
2. **RTTI Metadata Bloat**: `bng3_interchange.wasm` contained 58 KB of mangled C++ RTTI typeinfo strings (25.8 KB from `bng::atomizer` alone) plus RTTI vtables and `std::function` RTTI thunks across targets with zero `dynamic_cast`/`typeid` usage. `host_finite.cpp`, `host_nf.cpp`, and `host_interchange.cpp` also pulled in `parser/BNGAstVisitor.hpp` (and transitively ANTLR4 RTTI headers) when they only needed `parser/ParseBngl.hpp`.
3. **JS Glue & Linker Code Folding**: Emscripten JS glue (`.mjs`) was emitted without Closure Compiler (`--closure=1`, 43.3 KB raw across 3 modules), and LTO ran without `-Wl,-mllvm,-enable-merge-functions` or hidden default visibility (`-fvisibility=hidden -fvisibility-inlines-hidden`).
4. **Oversized Initial Linear Memory**: All three modules reserved `INITIAL_MEMORY=33554432` (32 MiB each = 96 MiB combined) upfront despite `ALLOW_MEMORY_GROWTH=1` and ~2.3–2.7 MiB of static stack + data.
5. **Duplicated `std::ostringstream` / `std::map` Host ABI JSON Marshaling**: `host_finite.cpp`, `host_nf.cpp`, and `host_interchange.cpp` duplicated ~300 lines each of recursive-descent JSON parsing (`std::map<std::string, JsonValue>`, char-by-char string parsing, heap `std::string` per number, `const std::string&` lookup keys causing ~360+ temporary `std::string`s and WasmEH cleanup pads) and emitted JSON via `std::ostringstream` + per-double `std::ostringstream` (`jsonDouble`, `bng::io::formatJsonDouble`).

### Optimizations Implemented
1. **`perf(wasm): optimize hosted WASM codegen, SUNDIALS LTO, selective -fno-rtti, and Closure JS minification`** (`cmake/HostedProfile.cmake`, `cpp/CMakeLists.txt`, `cpp/atomizer/CMakeLists.txt`, `cpp/host/CMakeLists.txt`, `cpp/host/host_*.cpp`)
   - Applied `bng3_apply_hosted_wasm_size_flags` to SUNDIALS 7.x object libraries (`sundials_*_obj_static`) and `sundials_core_static`.
   - Enabled `-fvisibility=hidden -fvisibility-inlines-hidden` on hosted WASM targets and `-Wl,-mllvm,-enable-merge-functions` on LTO WASM links.
   - Added `BNG3_WASM_ENABLE_CLOSURE` (`AUTO`/`ON`/`OFF`, default `AUTO` with configure-time probe) enabling `--closure=1` whenever Closure Compiler executes cleanly.
   - Switched `host_finite.cpp`, `host_nf.cpp`, and `host_interchange.cpp` from `parser/BNGAstVisitor.hpp` to `parser/ParseBngl.hpp`, and applied `-fno-rtti` strictly to Emscripten targets/TUs with zero RTTI or ANTLR4 header dependencies (`bng_atomizer`, `bng_tinyxml`, `bng_units`, `bng3_*_lib`, and non-RTTI TUs of `bng_hosted_core` and `bng_interchange_hosted_core`).
2. **`perf(wasm): reduce initial WASM linear memory from 32 MiB to 8 MiB for faster cold-start`** (`cmake/HostedProfile.cmake`, `cpp/host/CMakeLists.txt`, `scripts/wasm/generate_manifest.mjs`)
   - Reduced `INITIAL_MEMORY` from 32 MiB (`33554432`) to 8 MiB (`8388608`) across `bng3_finite`, `bng3_nf`, and `bng3_interchange` while preserving `ALLOW_MEMORY_GROWTH=1` and `MAXIMUM_MEMORY` (256 MiB / 512 MiB).
3. **`perf(wasm): deduplicate Host ABI JSON parser/emitter with zero-ostringstream marshaling`** (`cpp/host/host_json.hpp`, `cpp/host/host_finite.cpp`, `cpp/host/host_nf.cpp`, `cpp/host/host_interchange.cpp`, `cpp/io/JsonUtils.hpp`)
   - Extracted shared `cpp/host/host_json.hpp` (net `-330` lines): flat `std::vector<std::pair<std::string, JsonValue>>` objects with `std::string_view` field lookups, span-copy string parsing/escaping, stack-buffered number parsing and formatting (`std::to_chars` / `std::snprintf("%.17g")`), zero-`ostringstream` `JsonWriter`, and cached static `hello` responses.
   - Replaced `std::ostringstream` in `cpp/io/JsonUtils.hpp` (`escapeJsonString`, `formatJsonDouble`) with span-copy escaping and stack `std::snprintf("%.15g")`.

### Rejected / Deferred Experiments
- **`-Wl,--icf=all`**: Rejected — `wasm-ld` fails with exit code 1 under current Emscripten LTO + WasmEH link flags.
- **`-sEVAL_CTORS=2`**: Rejected — increased `.wasm` size (`bng3_finite`: +21.3 KB, `bng3_interchange`: +27.0 KB) by materializing pre-evaluated constructor heap into static data segments.
- **`-sEVAL_CTORS=1` / `-sSUPPORT_LONGJMP=0`**: Neutral (<0.01% delta); omitted to keep link configuration minimal.
- **`wasm-opt --outlining`**: Rejected — Binaryen `stringify-walker` asserts on legacy WasmEH `try-delegate` instructions.
- **`wasm-opt -Oz --converge` / `--merge-similar-functions` post-pass**: Only `-0.1%` beyond Emscripten's built-in `-Oz` pass; omitted.

### Measured Results (Baseline `0995e171` vs. Candidate `perf/daily-wasm-2026-12-18`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,300,915 B | 2,270,978 B | **-1.30%** (-29,937 B) | 852,312 B | 841,166 B | **-1.31%** (-11,146 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 6,401 B | **-56.34%** (-8,260 B) | 5,033 B | 3,045 B | **-39.50%** (-1,988 B) |
| `bng3_nf` | `.wasm` | 2,075,033 B | 2,067,432 B | **-0.37%** (-7,601 B) | 776,849 B | 774,720 B | **-0.27%** (-2,129 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 6,361 B | **-55.66%** (-7,986 B) | 4,955 B | 3,034 B | **-38.77%** (-1,921 B) |
| `bng3_interchange` | `.wasm` | 4,886,917 B | 4,645,631 B | **-4.94%** (-241,286 B) | 1,779,660 B | 1,742,791 B | **-2.07%** (-36,869 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 6,371 B | **-55.58%** (-7,971 B) | 4,957 B | 3,036 B | **-38.75%** (-1,921 B) |
| **Total WASM** | **3 `.wasm`** | **9,262,865 B** | **8,984,041 B** | **-3.01%** (-278,824 B) | **3,408,821 B** | **3,358,677 B** | **-1.47%** (-50,144 B) |
| **Total JS Glue** | **3 `.mjs`** | **43,350 B** | **19,133 B** | **-55.86%** (-24,217 B) | **14,945 B** | **9,115 B** | **-39.01%** (-5,830 B) |
| **Total Bundle** | **WASM + JS** | **9,306,215 B** | **9,003,174 B** | **-3.26%** (-303,041 B) | **3,423,766 B** | **3,367,792 B** | **-1.63%** (-55,974 B) |

#### Interleaved Node.js Cold-Init & Memory Footprint (11 alternating subprocess pairs, median)
| Module | Cold Total (import + init + open/close) | Delta | Initial Linear Memory | Delta |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` | 4.98 ms → 4.79 ms | **-3.7%** | 32 MiB → 8 MiB | **-75.0%** |
| `bng3_nf` | 4.49 ms → 4.41 ms | **-1.9%** | 32 MiB → 8 MiB | **-75.0%** |
| `bng3_interchange` | 7.51 ms → 7.45 ms | **-0.8%** | 32 MiB → 8 MiB | **-75.0%** |

#### Interleaved Node.js Host ABI & JSON Marshaling Timings (7 alternating pairs, median)
| Workload | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `bng3_finite` `hello` × 500 | 7.08 ms | 3.71 ms | **-47.6%** |
| `bng3_nf` `hello` × 500 | 6.30 ms | 2.30 ms | **-63.5%** |
| `bng3_interchange` `hello` × 500 | 4.97 ms | 2.38 ms | **-52.0%** |
| `bng3_interchange` LNA time-course JSON × 10 | 96.81 ms | 76.56 ms | **-20.9%** |
| `bng3_finite` `session_export_text` JSON × 50 | 2.75 ms | 2.70 ms | **-2.2%** |
| `bng3_finite` 50-pt CVODE scan × 5 | 326.58 ms | 321.52 ms | **-1.5%** |
| `bng3_interchange` `sbml_to_bngl` × 10 | 14.61 ms | 14.25 ms | **-2.5%** |
| `bng3_nf` `nf_run` × 5 | 11.03 ms | 10.90 ms | **-1.2%** |

### Pre-Existing CI Fix Included
- **`fix(ci): resolve pre-existing O(F*R) atomizer function-lookup and amt-collision scaling`** (`cpp/atomizer/writer_math.hpp`, `cpp/atomizer/writer_math.cpp`, `cpp/atomizer/writer.cpp`): wired up `WriterModelCache`'s declared `fn_lookup_*`, `reserved_model_amt_names`, and `parameter_amt_names` cache fields to fix the pre-existing `test_large_function_heavy_sbml_atomizes_fast_and_deterministically` CI failure (`10.13x–10.36x` vs `< 10.0x` on Ubuntu Python 3.9).

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Native Release `cmake --build build && ctest --test-dir build --output-on-failure`: **1010/1010 tests passed (0 failures)**, including all `host::` C++ ABI contract tests.
- Native hosted smoke (`SKIP_WASM=1 bash scripts/wasm/build_host_smoke.sh`): **passed**.

---

## 2026-12-19 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-19`)

- **Base**: `origin/main` (`6d4a9134`)
- **Toolchain**: `emcc 6.0.10-git` (matches `scripts/wasm/versions.json` CI pin `6.0.10`), `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions --closure=1`

### Profiling Findings
1. **Remaining RTTI Across Core/AST/Compile/NFsim/Interchange**: `bng_core`, `bng_ast`, `bng_compile`, `nfsim_hosted_core`, `PlaSimulator.cpp`, `PsaSimulator.cpp`, `NetworkRulePlan.cpp`, `SbmlWriter.cpp`, and `ResidualAnalyzer.cpp` were still compiled with RTTI solely due to 6 `dynamic_cast<const BNGcore::LabelStateType*>` calls, 1 `dynamic_cast<const EnergyRxnClass*>` call, and 4 unnecessary `#include "parser/BNGAstVisitor.hpp"` / `<antlr4-runtime.h>` includes (`SbmlWriter.cpp`, `SymbolLiveness.cpp`, `PlaSimulator.cpp`, `PsaSimulator.cpp`).
2. **Initial Linear Memory Headroom**: Static stack (`2 MiB`) + static data occupied `2.36–2.57 MiB` across all three modules (`__stack_pointer` = `2.47–2.70 MB`), leaving `INITIAL_MEMORY=8 MiB` twice as large as necessary for cold start while `ALLOW_MEMORY_GROWTH=1` handles larger runs dynamically.
3. **Host ABI Dispatch Frame & Response/JSON Marshaling Overhead**:
   - In `bng3_finite.wasm`, LLVM LTO inlined all 10 `handle*` operations into a single 50.3 KB `bng_host_call` function, penalizing lightweight ops like `hello` (`2.46 ms` vs `1.32 ms` in `bng3_interchange`).
   - `JsonValue` stored `std::string`, `std::vector<JsonValue>`, and `std::vector<Member>` side-by-side (`56 B` on `wasm32`, `88 B` on 64-bit native) and parsed numbers via `memcpy` + `std::strtod`; `appendJsonDouble` / `formatJsonDouble` formatted via `std::snprintf`.
   - `ResponseObject` copied every JSON response (`JsonWriter::str()` → `std::vector<uint8_t>`) and `memcpy`-packed every `std::vector<double>` / `std::vector<uint32_t>` output buffer.
4. **Speculative ANTLR4 `parseExpression` Stderr Syscall Spam**: `parseExpressionImpl` in `cpp/parser/BNGAstVisitor.cpp` removed error listeners from `BNGLexer` but left `ConsoleErrorListener` attached to `BNGParser`, and did not fast-path empty or plain numeric literals. During `session_run_actions` and `session_parameter_scan`, speculative parses triggered repeated ~2.2 KB `line 1:0 mismatched input '<EOF>'` writes to `stderr` across the WASM `fd_write` boundary.

### Optimizations Implemented
1. **`perf(wasm): expand -fno-rtti across core/ast/compile/nfsim/interchange and halve initial memory to 4 MiB`** (`cpp/core/BNGcore.hpp`, `cpp/ast/ReactionRule.cpp`, `cpp/compile/{PatternDescriptor,PatternLowering,SymbolLiveness}.cpp`, `cpp/engine/{NetworkRulePlan,PlaSimulator,PsaSimulator}.cpp`, `cpp/io/SbmlWriter.cpp`, `cpp/parser/PatternGraphBuilder.cpp`, `cpp/nfsim/{NFcore/NFcore.hh,NFreactions/reactions/{reaction.hh,DORreaction.cpp}}`, `cpp/CMakeLists.txt`, `cmake/HostedProfile.cmake`, `cpp/host/CMakeLists.txt`, `scripts/wasm/generate_manifest.mjs`)
   - Replaced all 6 `dynamic_cast<const BNGcore::LabelStateType*>` calls with `virtual const LabelStateType* StateType::asLabelStateType() const noexcept` and the 1 `dynamic_cast<const EnergyRxnClass*>` call with `virtual bool ReactionClass::usesSimpleEnergyMembership() const`.
   - Switched `SbmlWriter.cpp`, `SymbolLiveness.cpp`, `PlaSimulator.cpp`, and `PsaSimulator.cpp` to `parser/ParseBngl.hpp` (removing transitive ANTLR4 RTTI headers) and applied `-fno-rtti` across `bng_core`, `bng_compile`, `bng_interchange_hosted_core`, `bng_ast` (except `PopulationMappingRule.cpp`), `nfsim_hosted_core` (except `NFinput_fromAst.cpp`), and `bng_hosted_core` (except `OdeIntegrator.cpp`, `NetWriter.cpp`, `InMemoryActionExecutor.cpp`).
   - Reduced `INITIAL_MEMORY` from `8 MiB` (`8388608`) to `4 MiB` (`4194304`) across all three modules (`-50%` initial linear memory, `24 MiB → 12 MiB` combined) while keeping `ALLOW_MEMORY_GROWTH=1` and existing `MAXIMUM_MEMORY` caps.
2. **`perf(wasm): compact JsonValue/HostBuffer, charconv number marshaling, zero-copy responses, and outlined Host ABI dispatch`** (`cpp/host/host_json.hpp`, `cpp/host/host_finite.cpp`, `cpp/host/host_nf.cpp`, `cpp/host/host_interchange.cpp`, `cpp/io/JsonUtils.hpp`)
   - Replaced `JsonValue` side-by-side container members with a compact tagged union (`56 B → 24 B` on `wasm32`) and constructed JSON array elements in-place.
   - Switched `JsonParser` number parsing to zero-copy `std::from_chars` (with exact `strtod` fallback for out-of-range edge cases) and switched `appendJsonDouble` / `bng::io::formatJsonDouble` to `std::to_chars` (with `snprintf` fallback).
   - Introduced tagged-union `HostBuffer` for zero-copy ownership transfer of `JsonWriter` strings, static `hello` views, and little-endian `std::vector<double>` / `std::vector<uint32_t>` output buffers.
   - Annotated Host ABI `handle*` dispatch targets with `BNG_HOST_NOINLINE` so `bng_host_call` avoids inlining all handlers into one oversized frame.
3. **`perf(wasm): fast-path empty/numeric parseExpression and silence speculative ANTLR stderr syscalls`** (`cpp/parser/BNGAstVisitor.cpp`)
   - Fast-rejected empty/whitespace-only expressions and fast-parsed plain non-negative decimal literals before constructing ANTLR4 lexer/parser instances, and detached `BNGParser` console error listeners (`parser.removeErrorListeners()`) while preserving `_syntaxErrors` tracking and identical exception behavior.

### Rejected / Deferred Experiments
- **`bng::atomizer::OrderedMap<std::string, V>` out-of-line `StringIndex` with `TransparentHash` + `noinline`**: Rejected — increased `bng3_interchange.wasm` by `+20.0 KB` raw and `+6.5 KB` gzip-9 because the heterogeneous `std::unordered_map<std::string, std::size_t, TransparentHash, std::equal_to<>>` instantiated a second `std::__hash_table` specialization alongside existing `std::unordered_map<std::string, ...>` tables in atomizer.
- **`-sMALLOC=emmalloc`**: Deferred — saved only `~7.1 KB` raw (`~0.23%`) per module while risking allocation throughput regressions on small-object-heavy workloads.
- **`-Wl,-mllvm,-inline-threshold=0` / `5` and `-Wl,--lto-O3 -Wl,-mllvm,-mergefunc-use-aliases`**: Rejected — `<0.05%` gzip delta beyond `-Oz -flto -Wl,-mllvm,-enable-merge-functions`.
- **`-sWASM_LEGACY_EXCEPTIONS=0` (ExnRef `try_table`)**: Deferred — not universally enabled by default on Node 22 (CI baseline) and older Safari releases.

### Measured Results (Baseline `6d4a9134` vs. Candidate `perf/daily-wasm-2026-12-19`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,272,104 B | 2,244,259 B | **-1.23%** (-27,845 B) | 841,314 B | 837,304 B | **-0.48%** (-4,010 B) |
| `bng3_finite` | `.mjs` | 6,401 B | 6,401 B | 0.00% (0 B) | 3,045 B | 3,045 B | 0.00% (0 B) |
| `bng3_nf` | `.wasm` | 2,067,581 B | 2,028,390 B | **-1.90%** (-39,191 B) | 774,797 B | 767,182 B | **-0.98%** (-7,615 B) |
| `bng3_nf` | `.mjs` | 6,361 B | 6,361 B | 0.00% (0 B) | 3,034 B | 3,034 B | 0.00% (0 B) |
| `bng3_interchange` | `.wasm` | 4,672,028 B | 4,644,267 B | **-0.59%** (-27,761 B) | 1,753,146 B | 1,749,519 B | **-0.21%** (-3,627 B) |
| `bng3_interchange` | `.mjs` | 6,371 B | 6,371 B | 0.00% (0 B) | 3,036 B | 3,036 B | 0.00% (0 B) |
| **Total WASM** | **3 `.wasm`** | **9,011,713 B** | **8,916,916 B** | **-1.05%** (-94,797 B) | **3,369,257 B** | **3,354,005 B** | **-0.45%** (-15,252 B) |

#### Interleaved Node.js Cold-Init & Memory Footprint (15 alternating subprocess pairs, quiet CPU, median)
| Module | Cold Total (import + init + open/close) | Delta | Initial Linear Memory | Delta |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` | 4.73 ms → 4.68 ms | **-1.1%** | 8 MiB → 4 MiB | **-50.0%** |
| `bng3_nf` | 4.35 ms → 4.34 ms | **-0.1%** | 8 MiB → 4 MiB | **-50.0%** |
| `bng3_interchange` | 7.38 ms → 7.40 ms | +0.3% | 8 MiB → 4 MiB | **-50.0%** |

#### Interleaved Node.js Host ABI & Marshaling Timings (9 alternating pairs, quiet CPU, median)
| Workload | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `bng3_finite` `hello` × 500 | 2.46 ms | 1.60 ms | **-35.0%** |
| `bng3_nf` `hello` × 500 | 1.41 ms | 1.18 ms | **-16.4%** |
| `bng3_finite` 500-step CVODE + species binary output × 10 | 27.36 ms | 23.31 ms | **-14.8%** |
| `bng3_finite` 30-pt CVODE parameter scan × 3 | 73.73 ms | 62.99 ms | **-14.6%** |
| `bng3_interchange` `hello` × 500 | 1.32 ms | 1.27 ms | **-3.5%** |
| `bng3_interchange` LNA time-course (50 steps) × 10 | 34.29 ms | 33.70 ms | **-1.7%** |
| `bng3_nf` `nf_run` × 5 | 6.44 ms | 6.38 ms | **-1.0%** |

### Pre-Existing CI Fix Included
- **`fix(ci): resolve pre-existing O(F*R) atomizer function-lookup and amt-collision scaling`** (`cpp/atomizer/writer_math.hpp`, `cpp/atomizer/writer_math.cpp`, `cpp/atomizer/writer.cpp`): wired up `WriterModelCache`'s declared `fn_lookup_*`, `reserved_model_amt_names`, and `parameter_amt_names` cache fields to fix the pre-existing `test_large_function_heavy_sbml_atomizes_fast_and_deterministically` CI failure (`10.13x–10.36x` vs `< 10.0x` on Ubuntu Python 3.9).

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json` (with zero ANTLR stderr noise).
- Native Release `cmake --build build-native && ctest --test-dir build-native --output-on-failure`: **956/956 tests passed (0 failures)**, including all `host::` C++ ABI contract tests.
- Native hosted smoke (`SKIP_WASM=1 bash scripts/wasm/build_host_smoke.sh`): **passed**.

---

## 2026-12-20 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-20`)

- **Base**: `origin/main` (`a9beab2a`)
- **Toolchain**: `emcc 6.0.10-git` (matches `scripts/wasm/versions.json` CI pin `6.0.10`), `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions --closure=1`

### Profiling Findings
1. **ANTLR Static Tables**: `BNGLexer.cpp` / `BNGParser.cpp` (ANTLR 4.13.2 output) store the serialized ATN as `static const int32_t` arrays — 22,354 + 15,663 values (152 KB of data in every module) whose range is `[-1, 2718]` — and build their rule/literal/symbolic name tables from `std::vector<std::string>{...}` initializer lists, emitting per-element string construction plus WasmEH cleanup code (`bnglexerLexerInitialize` 12.5 KB, `bngparserParserInitialize` 10.1 KB of code per module).
2. **Remaining RTTI Holdouts**: `OdeIntegrator.cpp`, `InMemoryActionExecutor.cpp`, `PopulationMappingRule.cpp`, and `NFinput_fromAst.cpp` stayed RTTI-enabled only because each re-implemented ANTLR `species_def` / `observable_pattern` parsing inline (`NetWriter.cpp` was still excluded although it no longer included ANTLR). These TUs contributed ~30 KB of mangled typeinfo names (mostly `std::function` lambda targets) to `bng3_finite` / `bng3_interchange` and ~6.5 KB to `bng3_nf`.
3. **Cold-start split** (Node, `bng3_finite`): `WebAssembly.compile` scales ~1.15 ms/MB of `.wasm`; the remainder is instantiation, static constructors (libc++ iostream/locale init), and data-segment initialization.

### Optimizations Implemented
1. **`perf(wasm): compact ANTLR serialized ATN to int16 and name tables to const char* lists`** (`scripts/compact_antlr_generated.py`, `cpp/parser/generated/BNGLexer.cpp`, `cpp/parser/generated/BNGParser.cpp`)
   - ATN segments are stored as `int16_t` (any out-of-range literal is a C++ narrowing compile error) and widened once at first parser use into a `std::vector<int32_t>` owned by the generator static data, so `getSerializedATN()` remains valid for the process lifetime.
   - Name tables are built from `std::initializer_list<const char*>` (the generated names contain no embedded NULs); resulting strings are identical.
   - The rewrite is a small idempotent script (`--check` mode) to reapply after regenerating the parser; `tests/python/test_compact_antlr_generated.py` fails if regenerated sources are committed uncompacted.
2. **`perf(wasm): route species/observable pattern parsing through ParseBngl.hpp and drop RTTI holdouts`** (`cpp/parser/ParseBngl.hpp`, `cpp/parser/PatternGraphBuilder.cpp`, `cpp/engine/OdeIntegrator.cpp`, `cpp/actions/InMemoryActionExecutor.cpp`, `cpp/ast/PopulationMappingRule.cpp`, `cpp/nfsim/NFinput/NFinput_fromAst.cpp`, `cpp/CMakeLists.txt`)
   - Added ANTLR-free `bng::parser::parseSpeciesPattern` (options preserve each call site's console-error-listener, trailing-token/EOF, and bond-wildcard behaviour exactly) and `bng::parser::parseObservablePatternSyntax`, replacing six duplicated inline ANTLR parse blocks.
   - Every `bng_hosted_core`, `bng_ast`, and `nfsim_hosted_core` TU is now compiled with `-fno-rtti` in hosted WASM builds; only the ANTLR runtime and `bng_parser` keep RTTI (the generated visitor `accept()` uses `dynamic_cast`).

### Rejected / Deferred Experiments
- **`-fno-c++-static-destructors`**: Rejected — only `-372 B` (`bng3_finite`) because `EXIT_RUNTIME=0` already leaves few reachable static destructors.
- **`-fno-threadsafe-statics`**: Rejected — byte-identical output (Emscripten already omits guard locking without `-pthread`).
- **Removing iostream/locale (~84–98 KB per module incl. wide-char facets)**: Deferred — pulled in by any `std::ostringstream` / `std::locale` use across core writers; not surgical.

### Measured Results (Baseline `a9beab2a` vs. Candidate `perf/daily-wasm-2026-12-20`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,261,967 B | 2,161,779 B | **-4.43%** (-100,188 B) | 842,828 B | 822,196 B | **-2.45%** (-20,632 B) |
| `bng3_finite` | `.mjs` | 6,401 B | 6,401 B | 0.00% | 3,045 B | 3,045 B | 0.00% |
| `bng3_nf` | `.wasm` | 2,029,688 B | 1,957,661 B | **-3.55%** (-72,027 B) | 769,598 B | 753,777 B | **-2.06%** (-15,821 B) |
| `bng3_nf` | `.mjs` | 6,361 B | 6,361 B | 0.00% | 3,034 B | 3,034 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,669,439 B | 4,571,937 B | **-2.09%** (-97,502 B) | 1,757,236 B | 1,737,105 B | **-1.15%** (-20,131 B) |
| `bng3_interchange` | `.mjs` | 6,371 B | 6,371 B | 0.00% | 3,036 B | 3,036 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **8,961,094 B** | **8,691,377 B** | **-3.01%** (-269,717 B) | **3,369,662 B** | **3,313,078 B** | **-1.68%** (-56,584 B) |

Per optimization (raw `.wasm`): ANTLR table compaction `-197,950 B` (`-65,974` / `-65,990` / `-65,986`); RTTI holdout removal `-71,767 B` (`-34,214` / `-6,037` / `-31,516`).

#### Interleaved Node.js Cold-Init, Host ABI & First-Parse Timings (21 alternating subprocess pairs, median)
| Module | Cold Total (import + init + open/close) | `hello` × 500 | First BNGL parse call (ATN deserialization) |
| --- | ---: | ---: | ---: |
| `bng3_finite` | 5.086 ms → 4.855 ms (**-4.5%**) | 0.721 → 0.721 ms (0.0%) | 21.27 → 20.74 ms (**-2.5%**, `session_open`) |
| `bng3_nf` | 4.901 ms → 4.822 ms (**-1.6%**) | 0.713 → 0.714 ms (+0.1%) | 34.93 → 34.79 ms (-0.4%, `nf_run`) |
| `bng3_interchange` | 8.418 ms → 8.223 ms (**-2.3%**) | 0.689 → 0.686 ms (-0.4%) | 28.85 → 28.58 ms (-0.9%, `bngl_to_export` sbml) |

Initial linear memory unchanged (4 MiB); the widened ATN vectors (152 KB) are heap-allocated only on first parse, replacing 152 KB of always-resident static data.

### Pre-Existing CI Fix Included
- **`fix(ci): resolve pre-existing test_host_interchange build break against compact JsonValue`** (`tests/host/test_host_interchange.cpp`): #1197 added FIM matrix assertions using `JsonValue`'s former `objVal` / `arrVal` / `numVal` members, which #1209 replaced with `asObject()` / `asArray()` / `asNumber()`; every C++ CI job on `origin/main` (`a9beab2a`) failed to compile the test. Assertions unchanged.

### Verification
- Clean `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Native Release `cmake --build build && ctest --test-dir build --output-on-failure`: **1034/1034 tests passed (0 failures)**.
- Native hosted smoke (`SKIP_WASM=1 bash scripts/wasm/build_host_smoke.sh`): **passed**.
- Targeted pytest (99 files covering population maps, setConcentration targets, NFsim observables/reaction filters): 2528 passed; 2 local-environment failures unrelated to this change (JAX float32 underflow guard; notebook kernel resolving a different interpreter).

---

## 2026-12-21 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-21`)

- **Base**: `origin/main` (`20440ab1`)
- **Toolchain**: `emcc 6.0.10-git` (matches `scripts/wasm/versions.json` CI pin `6.0.10`), `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions --closure=1`

### Profiling Findings
1. **Unconditional Multi-Pass BNGL Normalization on Every Host ABI Parse**: `bng::parser::normalizeBNGLSource` ran 28 sequential full-text string passes on every `session_open`, `session_validate`, `nf_run`, `bngl_to_export`, and `analyze` call, accounting for ~15–18% of total `parseModelSource` time. Eighteen passes lacked cheap-rejection guards and repeatedly copied the entire source string (and allocated `std::istringstream` / `std::ostringstream` per pass or per line) even when their target syntax (`population`, `protocol`, `tfun`, `units`, `$@`, `readNetwork`/`readModel`, `actions=>[]`, `\`, `,`, `#`) was absent.
2. **Per-Call Host ABI Response Heap Churn & Request String Copies**: Across `host_finite.cpp`, `host_nf.cpp`, and `host_interchange.cpp`, every `bng_host_call` allocated a `std::unique_ptr<ResponseObject>`, a `std::vector<HostBuffer>`, and a `std::unordered_map` hash node (3 heap allocations + frees per call even for single-buffer responses), copied `"op"` into a new `std::string`, and copied full `bngl_source` / `sbml_xml` payloads out of `JsonValue` (and again into `HostedSession::bnglSource`).

### Optimizations Implemented
1. **`perf(wasm,parser): add fast-reject guards and remove stringstream overhead in normalizeBNGLSource`** (`cpp/parser/BNGAstVisitor.cpp`)
   - Added zero-allocation `containsAsciiInsensitive`, `asciiEqualsLower`, `extractFirstTwoWords`, and `joinLines` helpers.
   - Added exact cheap-rejection guards to `normalizePopulationMapRates`, `normalizePopulationTypesBlock`, `normalizeFixedSeedCompartmentMarkers`, `normalizeTopLevelProtocolBlocks`, `normalizeTrailingCommasInLists`, `normalizeEmptyReactantFunctionDeclarations`, `normalizeLegacyActionNames`, `normalizeEmptyHybridActionList`, `normalizeUnitSyntax`, `normalizeTfunSyntax`, `normalizeCommentedSimulateContinuations`, `joinLineContinuations`, and `captureParameterComments`.
   - Made `normalizeLegacyBlockHeaders` and `normalizeLooseActionsInsideModel` scan via `std::string_view` without allocating or copying when no line changes, and replaced `std::ostringstream`/`std::istringstream` usage in normalization passes and `captureParameterComments`.
2. **`perf(wasm,host): inline Buffer 0, flat ResponseStore, and zero-copy request string lookups`** (`cpp/host/host_json.hpp`, `cpp/host/host_finite.cpp`, `cpp/host/host_nf.cpp`, `cpp/host/host_interchange.cpp`)
   - Added shared `bng::host::HostResponse` (inline `buf0_` + optional `extra_` vector for buffers 1..N) and flat `bng::host::ResponseStore` in `host_json.hpp`, replacing duplicated `std::unordered_map<uint32_t, std::unique_ptr<ResponseObject>>` stores across all three Host ABI modules.
   - Added `getOptionalStringPtr` for zero-copy `"op"`, `"bngl_source"`, and `"sbml_xml"` access, and moved `bnglSource`/`sourceName` into `HostedSession` in `handleSessionOpen`.

### Rejected / Deferred Experiments
- **`wasm-ld --icf=all`**: Rejected — `0 B` delta (`wasm-ld` does not implement ICF beyond LLVM LTO `-enable-merge-functions`).
- **Extra `wasm-opt --merge-similar-functions` / `--duplicate-function-elimination` / `--converge` passes**: Rejected — only `-0.05%` raw (`-4.7 KB` total across 3 modules) because `em++ -Oz` already runs `wasm-opt -Oz`.
- **Stripping ANTLR4 `ParseTreeListener` (`enterRule`/`exitRule`)**: Deferred — only ~12.5 KB/module (~0.4%) and alters generated ANTLR listener API surface.

### Measured Results (Baseline `20440ab1` vs. Candidate `perf/daily-wasm-2026-12-21`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,312,032 B | 2,311,840 B | -0.01% (-192 B) | 882,504 B | 883,398 B | +0.10% (+894 B) |
| `bng3_finite` | `.mjs` | 6,401 B | 6,401 B | 0.00% | 3,045 B | 3,045 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,980,260 B | 1,981,221 B | +0.05% (+961 B) | 761,713 B | 762,324 B | +0.08% (+611 B) |
| `bng3_nf` | `.mjs` | 6,361 B | 6,361 B | 0.00% | 3,034 B | 3,034 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,727,762 B | 4,727,717 B | -0.00% (-45 B) | 1,801,230 B | 1,802,491 B | +0.07% (+1,261 B) |
| `bng3_interchange` | `.mjs` | 6,371 B | 6,371 B | 0.00% | 3,036 B | 3,036 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,020,054 B** | **9,020,778 B** | **+0.01%** (+724 B) | **3,445,447 B** | **3,448,213 B** | **+0.08%** (+2,766 B) |

#### Interleaved Node.js Cold-Init Timings (15 alternating subprocess pairs, median)
| Module | Cold Total (import + init + open/close) | Delta |
| --- | ---: | ---: |
| `bng3_finite` | 7.552 ms → 7.663 ms | +1.5% (noise) |
| `bng3_nf` | 6.521 ms → 6.578 ms | +0.9% (noise) |
| `bng3_interchange` | 11.186 ms → 11.339 ms | +1.4% (noise) |

#### Interleaved Node.js Host ABI & Marshaling Timings (15 alternating pairs, median)
| Workload | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `bng3_interchange` `bngl_to_export(sbml)` × 10 | 10.928 ms | 8.674 ms | **-20.6%** |
| `bng3_finite` `session_open` (small) × 10 | 5.894 ms | 5.350 ms | **-9.2%** |
| `bng3_finite` `hello` × 500 | 1.512 ms | 1.413 ms | **-6.6%** |
| `bng3_finite` `session_open` (large, 30-rule) × 5 | 25.352 ms | 23.992 ms | **-5.4%** |
| `bng3_interchange` `analyze(crnt)` × 10 | 7.712 ms | 7.350 ms | **-4.7%** |
| `bng3_nf` `nf_run` (50 steps) × 5 | 6.889 ms | 6.579 ms | **-4.5%** |

### Verification
- Clean `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Native Release `cmake --build build-native && ctest --test-dir build-native --output-on-failure`: **1045/1045 tests passed (0 failures)**, including all `host::` C++ ABI contract tests.

---

## 2026-12-22 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-22`)

- **Base**: `origin/perf/daily-wasm-2026-12-21` (`6569d313`)
- **Toolchain**: `emcc 6.0.10-git` (matches `scripts/wasm/versions.json` CI pin `6.0.10`), `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions --closure=1`

### Profiling Findings
1. **Per-Identifier ANTLR Lexer Instantiations & Unconditional `LL` Parsing**: `tokenizesAsPlainString()` in `cpp/parser/BNGAstVisitor.cpp` constructed a fresh `ANTLRInputStream` + `BNGLexer` + `LexerATNSimulator` + heap `Token`s for every parameter, molecule type, compartment, function, observable, and species-pattern identifier during `normalizeBNGLSource` / `normalizeSpeciesPatternForParser` (25–250+ lexer instantiations per model), and `parseModelSource` / `parseExpressionImpl` always ran full context-sensitive `PredictionMode::LL` despite `BNGParser.g4` having zero semantic predicates.
2. **Per-Call Atomizer `NamingConventions` & `SBMLModel` Deep Copies + Static Table Bloat**: Every `sbml_to_bngl` Host ABI call reconstructed `default_naming_conventions()` (~250 strings/vectors/maps; `12.9 KB` of WASM code from inline brace-initialized WasmEH unwind pads), copied it again into `Atomizer::options_`, allocated a heap `std::string` per `is_bngl_lexer_keyword()` check in `standardize_name()` (`bngl_lexer_keywords()` also emitted ~9 KB of WasmEH init code), and deep-copied `gen.bngl` and `SBMLModel` into `AtomizerResult` even in the one-shot `atomize_sbml()` helper.
3. **Host ABI Hash-Table Context/Session Lookups & Redundant Request/LNA Allocations**: Every `bng_host_call` / `bng_host_buffer_size` / `bng_host_copy` / `bng_host_release` hashed into `std::unordered_map<uint32_t, std::unique_ptr<HostContext>>` (and `HostedSession` in `bng3_finite`), `handleSessionOpen` / `handleSessionValidate` / `handleAnalyze` still copied `bngl_source` out of `JsonValue`, `JsonParser::parseObject` grew member vectors from 0 capacity, `buildErrorJson` copied via `oss.str()`, and LNA time-course JSON allocated a temporary `std::string` per double via `bng::io::formatJsonDouble()`.

### Optimizations Implemented
1. **`perf(wasm,parser): replace per-identifier ANTLR lexer probes with O(log K) keyword table and two-stage SLL->LL parsing`** (`cpp/parser/BNGAstVisitor.cpp`, `tests/cpp/test_parser_units.cpp`)
   - Replaced `tokenizesAsPlainString()`'s per-identifier `BNGLexer` instantiation with a compile-time sorted 198-entry `std::array<std::string_view, 198>` matching every `BNGLexer.g4` identifier keyword, and switched `normalizeSpeciesPatternForParser` to zero-copy `std::string_view` probes.
   - Added canonical ANTLR4 two-stage `PredictionMode::SLL` (with `BailErrorStrategy` and detached error listeners) → `PredictionMode::LL` fallback (with `tokens.reset()`, `parser.reset()`, restored listener/strategy) in `parseModelSource` and `parseExpressionImpl`.
   - Added Catch2 test `keyword identifier normalization matches BNGLexer vocabulary` checking 100% parity against `BNGLexer::getVocabulary()`.
2. **`perf(wasm,atomizer): compact static keyword/naming tables and zero-copy atomize_sbml results`** (`cpp/atomizer/ir.hpp`, `cpp/atomizer/ir.cpp`, `cpp/atomizer/atomizer.hpp`, `cpp/atomizer/atomizer.cpp`, `cpp/host/host_interchange.cpp`)
   - Replaced `bngl_lexer_keywords()` and `default_naming_conventions()` inline brace-initialized containers with compact `constexpr` `std::string_view` / `const char*` tables, making `is_bngl_lexer_keyword()` zero-allocation `std::binary_search` and exposing cached `default_naming_conventions_ref()`.
   - Added `AtomizerOptions::shared_naming_conventions` (used by `handleSbmlToBngl` for zero-copy defaults) and moved `gen.bngl` (always) and `SBMLModel` (in one-shot `atomize_sbml()`) into `AtomizerResult`.
3. **`perf(wasm,host): flat HandleMap context/session stores, zero-copy request strings, and stack-formatted LNA JSON`** (`cpp/host/host_json.hpp`, `cpp/host/host_finite.cpp`, `cpp/host/host_nf.cpp`, `cpp/host/host_interchange.cpp`)
   - Added flat `bng::host::HandleMap<T>` replacing `std::unordered_map` context registries across all three modules and the session store in `bng3_finite`.
   - Added `getMutableStringPtr` to move `bngl_source`/`source_name` out of request `JsonValue` in `handleSessionOpen`, switched `handleSessionValidate`/`handleAnalyze` to zero-copy `getOptionalStringPtr`, pre-reserved `JsonParser::parseObject` (`reserve(4)`), switched LNA time-course doubles to stack `jsonDouble()`, and used `takeString()` in error/LNA builders.

### Rejected / Deferred Experiments
- **`-sMALLOC=emmalloc`**: Only `-0.31%` raw / `-0.33%` gzip-9 on `bng3_finite`; omitted.
- **`-sSUPPORT_ERRNO=0`**: `0.00%` delta (`0 B`); omitted.
- **Extra Binaryen passes (`--gufa-optimizing`, `--dae-optimizing,--merge-similar-functions,--converge`)**: `-0.06%` raw / `-0.13%` gzip-9; omitted.
- **LLVM LTO tuning (`--lto-O2 -inline-threshold=0 -inlinehint-threshold=0`, `-tail-merge-threshold=1 -jump-threading-threshold=0`, `-Os`)**: `+0.08%` to `+1.17%` gzip-9 regression; rejected.

### Measured Results (Baseline `6569d313` vs. Candidate `perf/daily-wasm-2026-12-22`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,311,797 B | 2,313,180 B | +0.06% (+1,383 B) | 883,308 B | 884,180 B | +0.10% (+872 B) |
| `bng3_finite` | `.mjs` | 6,401 B | 6,401 B | 0.00% | 3,045 B | 3,045 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,981,221 B | 1,984,139 B | +0.15% (+2,918 B) | 762,335 B | 763,122 B | +0.10% (+787 B) |
| `bng3_nf` | `.mjs` | 6,361 B | 6,361 B | 0.00% | 3,034 B | 3,034 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,727,676 B | 4,713,577 B | **-0.30%** (-14,099 B) | 1,802,472 B | 1,798,737 B | **-0.21%** (-3,735 B) |
| `bng3_interchange` | `.mjs` | 6,371 B | 6,371 B | 0.00% | 3,036 B | 3,036 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,020,694 B** | **9,010,896 B** | **-0.11%** (-9,798 B) | **3,448,115 B** | **3,446,039 B** | **-0.06%** (-2,076 B) |

#### Interleaved Node.js Cold-Init & First-Parse Timings (17 alternating subprocess pairs, median)
| Module | Cold Init (import + init + open/hello/close) | Cold First Parse / Op |
| --- | ---: | ---: |
| `bng3_finite` | 5.228 ms → 5.279 ms (+1.0%) | 22.793 ms → 21.640 ms (**-5.1%**, `session_open`) |
| `bng3_nf` | 4.827 ms → 4.794 ms (-0.7%) | 35.762 ms → 34.945 ms (**-2.3%**, `nf_run`) |
| `bng3_interchange` | 8.008 ms → 8.078 ms (+0.9%) | 31.634 ms → 30.503 ms (**-3.6%**, `bngl_to_export(sbml)`) |

#### Interleaved Node.js Host ABI & Marshaling Timings (17 alternating pairs, median)
| Workload | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `bng3_finite` `session_open` (large, 20-param/30-rule) × 5 | 20.885 ms | 17.915 ms | **-14.2%** |
| `bng3_finite` `session_open` (small) × 10 | 8.442 ms | 7.462 ms | **-11.6%** |
| `bng3_finite` `session_validate` (source) × 10 | 8.292 ms | 7.393 ms | **-10.8%** |
| `bng3_interchange` `analyze(crnt)` × 10 | 13.911 ms | 12.636 ms | **-9.2%** |
| `bng3_interchange` `bngl_to_export(sbml)` × 10 | 13.697 ms | 12.568 ms | **-8.2%** |
| `bng3_nf` `nf_run` (50 steps) × 5 | 6.294 ms | 5.795 ms | **-7.9%** |
| `bng3_interchange` `sbml_to_bngl` × 10 | 26.034 ms | 24.590 ms | **-5.5%** |
| `bng3_interchange` `analyze(lna, 50 steps)` × 10 | 35.880 ms | 34.315 ms | **-4.4%** |
| `bng3_interchange` `hello` × 500 | 2.355 ms | 2.281 ms | **-3.1%** |
| `bng3_finite` `hello` × 500 | 2.120 ms | 2.108 ms | -0.6% |
| `bng3_nf` `hello` × 500 | 1.776 ms | 1.784 ms | +0.4% |

### Verification
- Clean `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Native Release `cmake --build build-native && ctest --test-dir build-native --output-on-failure`: **1046/1046 tests passed (0 failures)**, including `keyword identifier normalization matches BNGLexer vocabulary` and all `host::` C++ ABI contract tests.
- Native hosted smoke (`SKIP_WASM=1 bash scripts/wasm/build_host_smoke.sh`): **ALL CHECKS PASSED**.

---

## 2026-12-23 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-23`)

- **Base**: `origin/main` (`3a7e2aa4`)
- **Toolchain**: `emcc 6.0.10-git` (matches `scripts/wasm/versions.json` CI pin `6.0.10`), `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions --closure=1`

### Profiling Findings
1. **Repeated `dynamic_cast` Parse-Tree Traversals in `BNGAstVisitor`**: V8 `--cpu-prof` on `--profiling-funcs` WASM builds showed `__dynamic_cast` (4.8%) + `__cxxabiv1::__si_class_type_info::search_below_dst` (3.2%) + `collectParseContexts<T>` (2.1%) consuming ~10% of `session_open` CPU time. `BNGAstVisitor::visitProg` walked the entire parse tree 5 separate times via `collectParseContexts` (`dynamic_cast` on every node and token leaf), constructed and sorted a `MoleculeType` via `inferMoleculeTypeFromPattern` for every `molecule_pattern` even when already explicitly declared, walked the tree a 6th time via `visitChildren`/`accept()` (`dynamic_cast<BNGParserVisitor*>` on every node), and called `ctx->getRuleContexts<ChildT>()` (`std::vector` heap allocation + `dynamic_cast` + `std::function`) at every tier of `buildLeftAssociativeExpression` / `buildEqualityWithRelationalPrecedence` even for single-child pass-through nodes.
2. **Redundant SBML XML Parses & DOM Walks in `bng::atomizer`**: On every `sbml_to_bngl` call for standard SBML Core models, `SBMLParser::parse` parsed the full XML with TinyXML **three times** (`has_arrays_constructs` → `flatten_arrays_package` → `XmlDocument::parse`), built two redundant `DomNode` trees, copied the full XML string twice, ran `check_req` and `scan_pkgs` full DOM walks with `XmlNsScope` map copies even when `req`/packages were absent, built a full `DomNode` copy in `parse_multi_package` before checking for `/multi/`, serialized unused `source_metadata_payload` / `package_metadata_json` / `to_ir_sct` / `structural_report` in hosted `sbml_to_bngl`, ran `decode_utf8` + `sbml_char_translation` per character in `standardize_name` even for plain ASCII IDs, and allocated `std::vector<std::string>` per builtin in `convert_math_function` even when no `(` was present.
3. **Host ABI Marshaling & `handleAnalyze` Frame Size**: `host_nf.cpp` copied `bngl_source` out of `JsonValue`, allocated two `std::ostringstream`s per `nf_run` for `CoutCaptureGuard`, grew `obsSeries` vectors without reserving `nSteps + 1`, and re-queried `getObsToOutput()` per step. In `bng3_interchange.wasm`, `handleAnalyze` was a single 98 KB / 70,843-line function with 636 `catch_all` pads, and `parseAndApplyOverrides` constructed empty override `std::map`s unconditionally.

### Optimizations Implemented
1. **`perf(wasm,parser): single-pass rule-index AST prescan, direct dispatch, and zero-dynamic_cast expression builders`** (`cpp/parser/BNGAstVisitor.cpp`, `cpp/parser/BNGAstVisitor.hpp`, `cpp/CMakeLists.txt`)
   - Replaced the 5 `collectParseContexts<T>` walks with a single `prescanProgTree` pass switching on `ParserRuleContext::getRuleIndex()` (skipping terminal leaves and non-matching blocks) and short-circuited `inferMoleculeTypeFromPattern` when the molecule name is already in `explicitNames`.
   - Added direct rule-index `dispatchSubtree` for `visitProg`, `visitBng3_events_block`, and `visitProtocol_block`, and invoked `visitor.visitProg(tree)` directly from `parseModelSource`.
   - Replaced `ctx->getRuleContexts<ChildT>()` and `std::function` in `buildLeftAssociativeExpression` / `buildEqualityWithRelationalPrecedence` with a zero-allocation single-child fast path, non-template `collectDirectRuleChildren`, and plain function pointers.
   - Applied `-fno-rtti` in Emscripten to non-visitor parser and WASM entry TUs (`ThermoSourceNormalization.cpp`, `ThermoModelFinalize.cpp`, `bng3_*` executable entry targets).
2. **`perf(wasm,atomizer): fast-reject comp/arrays/multi/req XML passes, skip unused hosted metadata, and optimize standardize_name/math_builtins`** (`cpp/atomizer/{ir.hpp,ir.cpp,parser.cpp,atomizer.cpp,arrays.cpp,multi.cpp,math_builtins.cpp}`, `cpp/host/host_interchange.cpp`)
   - Added exact ASCII/NUL-safe fast-reject guards in `has_arrays_constructs`, `parse_multi_package`, and `SBMLParser::parse` (`comp`, `arrays`, `listOfChangedMaths`, and `scan_pkgs` when `declared_pkgs` is empty), avoiding duplicate XML copies and two redundant TinyXML + `DomNode` parses on standard SBML models.
   - Added opt-out `AtomizerOptions::populate_result_metadata` / `ParseOptions::extract_metadata` (default `true`; set `false` in hosted `handleSbmlToBngl`) to skip unused `source_metadata_payload`, `package_metadata_json`, `to_ir_sct`, and `structural_report` construction while preserving `import_warnings`, `unsupported_packages`, `has_lossy_warnings`, and `requires_ida`.
   - Added an ASCII `[A-Za-z_][A-Za-z0-9_]*` fast path in `standardize_name`, compacted `math_builtins()` via `constexpr` descriptor tables, switched builtin/intrinsic lookups to zero-alloc `std::string_view` keys, and guarded `convert_math_function` call/word passes with cached lowering rules and `(` / alpha scans.
3. **`perf(wasm,host): zero-copy Host ABI marshaling, NullStreamBuf stdout capture, and outlined handleAnalyze branches`** (`cpp/host/host_nf.cpp`, `cpp/host/host_finite.cpp`, `cpp/host/host_interchange.cpp`)
   - Replaced `CoutCaptureGuard`'s per-call `std::ostringstream` in `host_nf.cpp` with a static zero-allocation `NullStreamBuf`, switched `handleNfRun` to zero-copy `getOptionalStringPtr`, hoisted `getObsToOutput()`, and pre-reserved `obsSeries` to `nSteps + 1`.
   - Pre-reserved `allTimePoints`, `bufMetas`, `resp`, and `JsonWriter` in `host_finite.cpp`'s `packExecutionResult`.
   - Outlined the heaviest `handleAnalyze` branches (`lna`, `fit_parameters`, `profile_likelihood`, `abc_smc`, `sobol`, `residuals`, `posterior_predictive`) with `BNG_HOST_NOINLINE`, avoided empty override map setup in `parseAndApplyOverrides`, and used zero-copy string lookups / `takeString()`.

### Rejected / Deferred Experiments
- **`-Wl,-mllvm,-inline-threshold=-25`**: Saved `-22.3 KB` raw (`-0.94%`) / `-4.6 KB` gzip-9 on `bng3_finite`, but risks regressing hot simulation/parse loops and stays well below the 3% binary-size bar; omitted.
- **`-Wl,-mllvm,-enable-machine-outliner=always` / `-Wl,--lto-O2 -Wl,-mllvm,-unroll-threshold=0`**: Neutral (`0 B` raw / `-6 B` gzip-9); omitted.

### Measured Results (Baseline `3a7e2aa4` vs. Candidate `perf/daily-wasm-2026-12-23`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,380,088 B | 2,379,254 B | -0.04% (-834 B) | 901,832 B | 901,857 B | +0.00% (+25 B) |
| `bng3_finite` | `.mjs` | 6,401 B | 6,401 B | 0.00% | 3,045 B | 3,045 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,979,885 B | 1,978,750 B | -0.06% (-1,135 B) | 761,533 B | 760,334 B | -0.16% (-1,199 B) |
| `bng3_nf` | `.mjs` | 6,361 B | 6,361 B | 0.00% | 3,034 B | 3,034 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,721,776 B | 4,717,879 B | -0.08% (-3,897 B) | 1,803,722 B | 1,803,842 B | +0.01% (+120 B) |
| `bng3_interchange` | `.mjs` | 6,371 B | 6,371 B | 0.00% | 3,036 B | 3,036 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,081,749 B** | **9,075,883 B** | **-0.06%** (-5,866 B) | **3,467,087 B** | **3,466,033 B** | **-0.03%** (-1,054 B) |

#### Interleaved Node.js Cold-Init & First-Op Timings (15 alternating subprocess pairs, quiet CPU, median)
| Module | Cold Init (import + init + open/hello/close) | Cold First Parse / Op |
| --- | ---: | ---: |
| `bng3_finite` | 5.573 ms → 5.555 ms (-0.3%) | 23.258 ms → 23.272 ms (+0.1%, `session_open`) |
| `bng3_nf` | 5.394 ms → 5.427 ms (+0.6%) | 37.800 ms → 37.641 ms (-0.4%, `nf_run`) |
| `bng3_interchange` | 8.464 ms → 8.351 ms (**-1.3%**) | 32.221 ms → 32.437 ms (+0.7%, `bngl_to_export(sbml)`) |

#### Interleaved Node.js Host ABI & Marshaling Timings (15 alternating pairs, quiet CPU, median)
| Workload | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `bng3_interchange` `sbml_to_bngl` × 10 | 29.221 ms | 23.117 ms | **-20.9%** |
| `bng3_interchange` `analyze(crnt)` × 10 | 22.245 ms | 18.855 ms | **-15.2%** |
| `bng3_interchange` `bngl_to_export(sbml)` × 10 | 15.073 ms | 13.002 ms | **-13.7%** |
| `bng3_finite` `session_open` (small) × 10 | 8.407 ms | 7.648 ms | **-9.0%** |
| `bng3_finite` `session_validate` × 10 | 8.140 ms | 7.408 ms | **-9.0%** |
| `bng3_nf` `nf_run` (50 steps) × 5 | 6.096 ms | 5.622 ms | **-7.8%** |
| `bng3_interchange` `analyze(lna, 50 steps)` × 10 | 64.295 ms | 61.937 ms | **-3.7%** |
| `bng3_nf` `hello` × 500 | 1.730 ms | 1.678 ms | **-3.0%** |
| `bng3_interchange` `hello` × 500 | 1.918 ms | 1.863 ms | **-2.9%** |
| `bng3_finite` `hello` × 500 | 2.021 ms | 2.007 ms | -0.7% |
| `bng3_finite` `session_run_actions(ssa, 200 steps)` × 10 | 14.943 ms | 14.887 ms | -0.4% |

### Verification
- Clean `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Native Release `cmake --build build-native && ctest --test-dir build-native --output-on-failure`: **1050/1050 tests passed (0 failures)**, including all `host::` C++ ABI contract tests.

## 2026-12-24 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-24`)

- **Base**: `origin/main` (`1e777d78`)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions`. Both baseline and candidate were built with `-DBNG3_WASM_ENABLE_CLOSURE=OFF` because the local Closure Compiler cannot run (no Java runtime and no native `google-closure-compiler` binary), so local `.mjs` sizes are unminified; the `.wasm` comparison is unaffected.

### Profiling Findings
1. **Binary size**: a `--profiling-funcs` relink shows the remaining code is dominated by real logic rather than toolchain bloat: ANTLR runtime + generated parser (~335 KB per module), iostream/locale facets (~95 KB per module, incl. ~31 KB `wchar_t` facets), `std::sort` instantiations (~180 KB across 59 comparators in `bng3_interchange`), and very large atomizer functions (`synthesize_event_actions` 122 KB, `SBMLParser::parse` 94 KB, `parse_multi_package` 90 KB). `std::regex` and `std::filesystem` are not materially reachable. No surgical change reached the 3% size bar.
2. **Cold first-op latency** (`bng3_finite` first `session_open` ≈ 21 ms): ~17 ms is V8 Liftoff lazy compilation of touched functions (a second instance from the cached module pays ~4.5 ms, of which ~2.6 ms is ANTLR adaptive-prediction warm-up). Not reducible without large code-size cuts.
3. **`sbml_to_bngl` Host ABI steady state** (V8 `--cpu-prof`): `convert_math_expression` (~10% of call time) copied the whole expression for each of ~70 rewrite passes even when the target name was absent, and built a `std::vector<std::string>` per builtin per call; `declared_package_uris` (~3.5%) ran a full TinyXML parse just to collect `xmlns` attributes on documents that declare no SBML L3 package.

### Optimizations Implemented
1. **`perf(wasm,atomizer): skip no-op rewrite passes in convert_math_expression`** (`cpp/atomizer/writer_math.cpp`)
   - Each nested-function, word-literal, call-prefix, `--`, and placeholder rewrite is guarded by a substring presence check (ASCII case-insensitive where the rewrite is case-insensitive); absence of the substring makes the rewrite a provable no-op. Builtin lowering names are iterated directly in `lowering_names()` order. Rewrite order and placeholder numbering are unchanged.
2. **`perf(wasm,atomizer): conservative raw-text pre-scan before declared_package_uris XML walk`** (`cpp/atomizer/comp_flattener.cpp`, `tests/cpp/test_atomizer_stage1.cpp`)
   - Returns the (provably empty) result without parsing when the document has no `&` entity, no NUL / UTF-16 BOM, and no case-insensitive `level3/version<d>/<pkg>/version<d>` shape. Any candidate falls back to the exact walk. A new regression test covers upper-case URIs, entity-encoded URIs (`&#47;`), and URI text inside comments.

### Rejected / Deferred Experiments
- **Consolidating `std::sort` comparators / `std::function` lambdas**: `std::function` cost is almost entirely lambda bodies (`operator()` ≈ 217 KB of 238 KB in `bng3_interchange`), not vtable thunks; sort consolidation would touch dozens of files for an estimated ≤2%. Deferred.
- **Closure-probe robustness**: `cmake/HostedProfile.cmake`'s `AUTO` Closure probe passes on a trivial C file even when Closure cannot run on the real targets (link then fails). Noted only; not a size/latency change.

### Measured Results (Baseline `1e777d78` vs. Candidate `perf/daily-wasm-2026-12-24`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,406,751 B | 2,406,751 B | 0 (byte-identical) | 914,021 B | 914,021 B | 0 |
| `bng3_nf` | `.wasm` | 1,976,296 B | 1,976,296 B | 0 (byte-identical) | 759,138 B | 759,138 B | 0 |
| `bng3_interchange` | `.wasm` | 4,758,153 B | 4,759,183 B | +0.02% (+1,030 B) | 1,821,612 B | 1,822,209 B | +0.03% (+597 B) |
| all | `.mjs` | unchanged | unchanged | 0 | unchanged | unchanged | 0 |

#### Interleaved Node.js Host ABI Timings (`bng3_interchange`, median)
| Workload | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `sbml_to_bngl` warm steady state, per call (400 calls/process, 9 alternating process pairs; candidate faster in 9/9 pairs) | 0.5123 ms | 0.4712 ms | **-8.0%** |
| `sbml_to_bngl` × 200 incl. first-call warm-up (9 alternating pairs) | 172.931 ms | 164.365 ms | **-5.0%** |
| cold init / `hello` × 500 / `bngl_to_export(sbml)` × 10 / `analyze(crnt, lna)` × 10 (11 pairs) | — | — | within ±3% noise (paths not touched) |

---

## 2026-12-26 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-26`)

- **Base**: `origin/perf/daily-wasm-2026-12-24` (`74b4d083`, PR #28)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions` (`-DBNG3_WASM_ENABLE_CLOSURE=OFF` locally because Closure Compiler requires a JVM/native binary; `.wasm` comparisons are unaffected).

### Profiling Findings
1. **Redundant `CompiledModel` & `ObservableProjection` Constructions Across Writers and Host ABI**: V8 `--cpu-prof` on `--profiling-funcs` builds showed `CompiledModel::CompiledModel` accounting for **52.0%** of `session_export_text(net)` (`bng3_finite`), **26.7%** of `bngl_to_export(sbml)` (`bng3_interchange`), and **19.6%** of `session_open` (`bng3_finite`):
   - `NetWriter::write` constructed `CompiledModel` + `ObservableProjection` at entry and then called `NetWriter::buildDerivedRateParams`, which constructed a second `CompiledModel` + `ObservableProjection`.
   - `SbmlWriter::write` constructed `CompiledModel` three separate times (`write`, `computeObservableGroups`, and `writeReactions` → `NetWriter::buildDerivedRateParams`) on top of `InMemoryActionExecutor`'s already-compiled model in `bngl_to_export`.
   - `handleSessionOpen` constructed `InMemoryActionExecutor(*model)` (building `compile::Document` inside `NetworkGenerator`) and immediately built a second `compile::Document(*model)`; `handleSessionValidate` also rebuilt `Document` when validating by `session_handle`.
2. **Per-Seed & Per-Reaction O(N) Table Rebuilds and Eager Ryū Formatting in `bng::atomizer`**: V8 `--cpu-prof` on `sbml_to_bngl` showed `write_reaction_rules` (23.9%), `_seed_symbol_values` (20.4%), and `process_reaction_rate` (20.2%) dominating:
   - `_seed_symbol_values` copied the entire `symbols` `std::unordered_map` on every seed species in its fixpoint loop (`resolved_values()`), `prepare_seed_expression` rebuilt the model-wide `defined` set and scanned all reactions even for plain numeric literals, and `substitute_seed_symbols` eagerly formatted every symbol in `symbols` with Ryū (`format_number`) on every call.
   - `_rate_for_reaction` rebuilt model-wide `assignment_variables`, `rate_rule_variables`, `lowerable_species_std`, and `concentration_names`, scanned all `N` species in `*reactant_structures`, deep-copied 8 whole-model containers into `BnglFunctionContext`, and `bngl_function` recomputed `amt_collision_names` and `sbml_keys` per reaction.
3. **`std::ostringstream` / `std::locale` Churn in `Expression::renderExpression`**: `Expression::renderExpression` accounted for 11.3% of `session_export_text(net)` and 4.0% of `session_open` (`fmt_fp` + `std::locale::locale()`) by constructing a fresh `std::ostringstream` for every numeric literal and argument join.

### Optimizations Implemented
1. **`perf(wasm,io): eliminate redundant CompiledModel/ObservableProjection builds in writers and Host ABI`** (`cpp/actions/InMemoryActionExecutor.hpp`, `cpp/io/NetWriter.{hpp,cpp}`, `cpp/io/SbmlWriter.{hpp,cpp}`, `cpp/host/host_finite.cpp`, `cpp/host/host_interchange.cpp`)
   - Added an optional `precompiled` pointer to `NetWriterOptions` and `SbmlWriter::Options` and a 4-argument `NetWriter::buildDerivedRateParams` overload sharing one `CompiledModel` + `ObservableProjection`.
   - Exposed `InMemoryActionExecutor::document()` and reused it in `handleSessionOpen` (when no parameter/compartment overrides are present), `handleSessionExportText(net)`, and `handleBnglToExport(net/sbml/omex)`.
2. **`perf(wasm,atomizer): eliminate per-seed/per-reaction O(N) table rebuilds and eager formatting`** (`cpp/atomizer/writer.cpp`, `cpp/atomizer/writer_math.{hpp,cpp}`)
   - Maintained `merged` incrementally in `_seed_symbol_values`, fast-pathed plain numeric literals in `prepare_seed_expression` / `substitute_seed_symbols`, prebuilt `SeedPrepCache` once per `_seed_symbol_values`, and lazily formatted only symbols present in the expression.
   - Added count-guarded model-wide rate sets and `amt_collision_names` to `WriterModelCache`, added optional non-owning `*_ref` pointers on `BnglFunctionContext`, replaced the O(S) `*reactant_structures` scan with O(|reactants| + |products|) lookups, and guarded no-op `bngl_function` passes (`standardize_declared_id_runs`, compartments, `Sat`/`MM`/`Hill`).
3. **`perf(wasm,ast): zero-ostringstream Expression::renderExpression and session_validate Document reuse`** (`cpp/ast/Expression.cpp`, `cpp/host/host_finite.cpp`)
   - Rewrote `Expression::renderExpression` to append into one pre-reserved `std::string` using stack `std::snprintf("%.17g")` (verified 0 diffs vs `std::ostringstream` + `setprecision(17)` on both native clang++ and Emscripten).
   - Reused `sess->executor->document()` in `handleSessionValidate` when validating an existing `session_handle`.

### Measured Results (Baseline `74b4d083` vs. Candidate `perf/daily-wasm-2026-12-26`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,406,751 B | 2,406,750 B | -0.00% (-1 B) | 913,979 B | 913,889 B | -0.01% (-90 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 14,661 B | 0.00% | 5,049 B | 5,049 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,976,296 B | 1,975,550 B | -0.04% (-746 B) | 759,152 B | 758,942 B | -0.03% (-210 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 14,347 B | 0.00% | 4,967 B | 4,967 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,759,183 B | 4,765,135 B | +0.13% (+5,952 B) | 1,822,281 B | 1,825,825 B | +0.19% (+3,544 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 14,342 B | 0.00% | 4,978 B | 4,978 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,142,230 B** | **9,147,435 B** | **+0.06%** (+5,205 B) | **3,495,412 B** | **3,498,656 B** | **+0.09%** (+3,244 B) |

#### Interleaved Node.js Cold-Init & First-Op Timings (11 alternating subprocess pairs, median)
| Module | Cold Init (import + init + open/hello/close) | Cold First Op |
| --- | ---: | ---: |
| `bng3_finite` | 5.186 ms → 5.131 ms (-1.1%) | 20.458 ms → 19.882 ms (**-2.8%**, 10/11 wins, `session_open`) |
| `bng3_nf` | 4.540 ms → 4.538 ms (-0.0%) | 32.375 ms → 31.905 ms (-1.5%, 9/11 wins, `nf_run`) |
| `bng3_interchange` | 11.810 ms → 11.764 ms (-0.4%) | 25.926 ms → 24.818 ms (**-4.3%**, 11/11 wins, `sbml_to_bngl`) |

#### Interleaved Node.js Steady-State Host ABI Timings (11 alternating pairs with per-workload TurboFan warmup, median)
| Workload | Baseline | Candidate | Delta | Pair Wins |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` `session_validate` (handle, 30-rule) × 20 | 3.521 ms | 0.857 ms | **-75.7%** | 11/11 |
| `bng3_finite` `session_export_text(net)` (30-rule) × 20 | 9.432 ms | 3.110 ms | **-67.0%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (15-sp/20-rxn) × 20 | 36.383 ms | 28.190 ms | **-22.5%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml)` (30-rule) × 10 | 20.924 ms | 16.652 ms | **-20.4%** | 11/11 |
| `bng3_interchange` `bngl_to_export(net)` (30-rule) × 10 | 15.416 ms | 12.517 ms | **-18.8%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (small) × 20 | 26.932 ms | 22.863 ms | **-15.1%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml)` (small) × 20 | 17.157 ms | 14.629 ms | **-14.7%** | 11/11 |
| `bng3_finite` `session_open` (30-rule) × 10 | 12.940 ms | 11.149 ms | **-13.8%** | 11/11 |
| `bng3_finite` `session_open` (small) × 20 | 12.143 ms | 11.153 ms | **-8.2%** | 10/11 |
| `bng3_nf` `nf_run` (50 steps) × 10 | 8.028 ms | 7.877 ms | -1.9% | 6/11 |
| untouched paths (`session_validate` by source, `analyze(crnt/lna)`, `hello`) | — | — | within ±0.8% noise | — |

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Byte-for-byte JSON/BNGL/NET/SBML output parity verified against baseline `74b4d083` across all tested Host ABI ops (`session_open`, `session_validate`, `session_export_text(net)`, `bngl_to_export(sbml/net)`, `sbml_to_bngl`).
- Native Release `cmake --build` + `ctest --output-on-failure`: **1054/1054 tests passed (0 failures)**, including all `host::` and atomizer C++ tests.

---

## 2026-12-27 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-27`)

- **Base**: `origin/perf/daily-wasm-2026-12-26` (`65e08483`, PR #40)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions` (`-DBNG3_WASM_ENABLE_CLOSURE=OFF` locally because Closure Compiler requires a JVM/native binary; `.wasm` comparisons are unaffected).

### Profiling Findings
1. **Cubic `O((S+R)^3)` Pattern Identity & Sixfold Pass Redundancy in `SbmlMultiWriter`**: V8 `--cpu-prof` on `--profiling-funcs` builds showed `SbmlMultiWriter::write` taking **61.9%** of `bngl_to_export(sbml_multi)`:
   - `multiPatternIdentityKey` linearly scanned every seed species and reaction rule, reconstructing `SpeciesGraph::canonicalLabel()` and `get_BNG2_string_with_compartments()` on every lookup, while `multiPatternSpeciesId` called `multiPatternIdentityKey` across all seeds and rules for every reactant/product.
   - `SbmlMultiWriter::write` constructed a fresh `CompiledModel` even when `InMemoryActionExecutor` had already compiled it, called `computeMultiSymbolIds` **6 times**, `multiObservableSpecies` / `visitMultiPatterns` (a template instantiated across 6 call sites) repeatedly, `multiBindingComponents` 3 times, and `computeParameterizedFunctionExtraGlobals` 3 times.
2. **Redundant `CompiledModel` / `Document` Rebuilds in Finite Graph Exports, `XppOdeWriter`, and `session_eval_observable`**:
   - V8 `--cpu-prof` showed `compile::Document` / `CompiledModel` accounting for **35.2%** of `session_export_text` graph exports (`contactmap` / `regulatory`): both `host_finite.cpp` (`handleSessionExportText`) and `InMemoryActionExecutor::exportGraph` invoked the `ast::Model` overloads of `ContactMapWriter::buildContactMap` and `RegulatoryGraphWriter::build` instead of passing the already-compiled `document().model()`. `RegulatoryGraphWriter::build` also performed double RB-tree lookups per `(reaction, observable)` pair.
   - `XppOdeWriter::write` constructed a fresh `CompiledModel` (**20.6%** of `bngl_to_export(ode)`) and eagerly built `ObservableProjection` even when no observables were referenced, plus allocated a `std::ostringstream` per formatted number in `fmtNum`.
   - `handleSessionEvalObservable` copied all model parameters and compartment volume expressions into `tmpModel`, forcing `compile::Document` (**25.0%** of `session_eval_observable`, incl. `CompiledRateLaw::compile` and `printf_core`) to recompile every parameter even though `ObservableProjection` only depends on molecule types, compartment IDs, and the target observable.
3. **Per-Reaction O(S+P+C) Rebuilds & Seed Substitution Scans in `bng::atomizer`**: V8 `--cpu-prof` on `sbml_to_bngl` showed `_extract_symbolic_mass_action_rate` (**9.4%**), `write_functions` (**8.5%**), and `substitute_seed_symbols` (**8.0%**) dominating remaining atomizer time:
   - `_extract_symbolic_mass_action_rate` ignored `WriterModelCache`'s cached `amt_collision_names_cache` and rebuilt `state_vars`, `amt_token_to_var`, `conc_call_to_var_comp`, and `eval_context` across all species/parameters/compartments for every reaction.
   - `reaction_rate_expression` (called per reaction in `write_functions` and `writer_math.cpp`) deep-copied all 8 whole-model containers into `BnglFunctionContext` and recomputed `amt_collision_names` per reaction.
   - `write_seed_species` called `prepare_seed_expression` without a shared `SeedPrepCache` and ran `convert_math_expression` twice per seed; `substitute_seed_symbols` scanned all `symbols` via `result.find(sym)`, sorted, and built a `by_first` hash map on every pass.

### Optimizations Implemented
1. **`perf(wasm,io): eliminate O(R^3) pattern-identity recomputation and redundant passes in SbmlMultiWriter`** (`cpp/io/SbmlMultiWriter.{hpp,cpp}`, `cpp/host/host_interchange.cpp`)
   - Added optional `precompiled` pointer to `SbmlMultiWriter::Options` and passed `&pm.exec->document().model()` from `handleBnglToExport`.
   - Built a single `SbmlMultiWriter::ExportContext` per `write()` call caching `patternTextToIdentity`, `identityToSpeciesId`, `seedIndicesByIdentity`, `molTypeByName`, `parsedPatterns`, `observableSpecies`, `uniquePatterns` (replacing 6 `visitMultiPatterns` template instantiations), `binding`, `symbols`, and `extraGlobals`.
2. **`perf(wasm,host): reuse CompiledModel across graph/XPP exports and skip parameter compilation in session_eval_observable`** (`cpp/host/host_finite.cpp`, `cpp/actions/InMemoryActionExecutor.cpp`, `cpp/io/RegulatoryGraphWriter.cpp`, `cpp/io/XppOdeWriter.{hpp,cpp}`, `cpp/host/host_interchange.cpp`)
   - Switched `handleSessionExportText` and `InMemoryActionExecutor::exportGraph` to call `ContactMapWriter::buildContactMap(doc.model())` and `RegulatoryGraphWriter::build(doc.model(), net)` directly (preserving the `doc.valid()` error check).
   - Replaced per-observable `std::map` lookups in `RegulatoryGraphWriter::build` with flat per-species non-zero `(obsIdx, weight)` vectors.
   - Added optional `precompiled` pointer to `XppOdeOptions`, passed `&pm.exec->document().model()` from `host_interchange.cpp`, populated `obsIndex` directly from `compiled.observables()`, deferred `ObservableProjection` construction until `!usedObservables.empty()`, and used stack `std::snprintf("%.15g")` in `fmtNum`.
   - Omitted unused parameters and compartment volume expressions from `tmpModel` in `handleSessionEvalObservable`.
3. **`perf(wasm,atomizer): cache symbolic mass-action tables, share reaction_rate_expression context, and O(|expr|) substitute_seed_symbols`** (`cpp/atomizer/writer_math.{hpp,cpp}`, `cpp/atomizer/writer.cpp`)
   - Cached `sym_ma_state_vars`, `sym_ma_amt_token_to_var`, `sym_ma_conc_call_to_var_comp`, and `sym_ma_eval_context` in `WriterModelCache` (strictly guarded by container sizes and assignment/rate set identity) and reused `cached_amt_collisions` in `_extract_symbolic_mass_action_rate`.
   - Switched `reaction_rate_expression` in `writer.cpp` and `writer_math.cpp` to non-owning `BnglFunctionContext` `*_ref` pointers and prebuilt `compute_amt_collision_names` / `rxn_species_map_all_std` hoisted outside the `write_functions` reaction loop.
   - Added a single-pass `O(|result|)` word-token scan fast path in `substitute_seed_symbols` when all keys are ASCII word tokens, shared `SeedPrepCache` in `write_seed_species`, and avoided redundant `convert_math_expression` when `already_converted` is true.

### Measured Results (Baseline `65e08483` vs. Candidate `perf/daily-wasm-2026-12-27`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,406,750 B | 2,406,844 B | +0.00% (+94 B) | 913,866 B | 913,583 B | -0.03% (-283 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 14,661 B | 0.00% | 5,033 B | 5,033 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,975,550 B | 1,975,550 B | 0.00% (0 B) | 758,924 B | 758,925 B | +0.00% (+1 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 14,347 B | 0.00% | 4,955 B | 4,955 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,765,135 B | 4,763,951 B | -0.02% (-1,184 B) | 1,825,786 B | 1,825,984 B | +0.01% (+198 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 14,342 B | 0.00% | 4,957 B | 4,957 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,147,435 B** | **9,146,345 B** | **-0.01%** (-1,090 B) | **3,498,576 B** | **3,498,492 B** | **-0.00%** (-84 B) |

#### Interleaved Node.js Cold-Init & First-Op Timings (11 alternating subprocess pairs, median)
| Module | Cold Init (import + init + open/hello/close) | Cold First Op |
| --- | ---: | ---: |
| `bng3_finite` | 5.275 ms → 5.160 ms (-2.2%, 9/11 wins) | 25.392 ms → 25.344 ms (-0.2%, `session_open`) |
| `bng3_nf` | 4.575 ms → 4.554 ms (-0.5%) | 32.562 ms → 32.534 ms (-0.1%, `nf_run`) |
| `bng3_interchange` | 7.931 ms → 7.940 ms (+0.1%) | 25.987 ms → 24.791 ms (**-4.6%**, 11/11 wins, `sbml_to_bngl`) |

#### Interleaved Node.js Steady-State Host ABI Timings (11 alternating pairs, median)
| Workload | Baseline | Candidate | Delta | Pair Wins |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` `session_export_text(contactmap, gml, 30-rule)` × 20 | 6.026 ms | 1.071 ms | **-82.2%** | 11/11 |
| `bng3_finite` `session_export_text(contactmap, json, 30-rule)` × 20 | 15.898 ms | 5.689 ms | **-64.2%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml_multi, homodimer)` × 20 | 30.704 ms | 11.695 ms | **-61.9%** | 11/11 |
| `bng3_finite` `session_export_text(regulatory, json, 30-rule)` × 20 | 9.313 ms | 4.131 ms | **-55.6%** | 11/11 |
| `bng3_finite` `session_export_text(regulatory, gml, 30-rule)` × 20 | 8.102 ms | 3.814 ms | **-52.9%** | 11/11 |
| `bng3_finite` `session_eval_observable` (30-rule) × 20 | 3.493 ms | 2.035 ms | **-41.7%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml_multi, 30-rule)` × 10 | 74.760 ms | 54.734 ms | **-26.8%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (15-sp/20-rxn) × 20 | 46.875 ms | 41.660 ms | **-11.1%** | 11/11 |
| `bng3_interchange` `bngl_to_export(ode, 30-rule)` × 10 | 29.874 ms | 27.382 ms | **-8.3%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (small) × 20 | 7.711 ms | 7.422 ms | **-3.7%** | 10/11 |
| untouched controls (`bngl_to_export(sbml)` isolated -0.16%, `hello`, `nf_run`) | — | — | within noise | — |

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Byte-for-byte output parity verified against baseline `65e08483` across all tested `bng3_interchange` (`sbml_multi`, `ode`, `sbml`, `sbml_to_bngl` incl. `comp`/`multi`/`events`) and `bng3_finite` (`contactmap`/`regulatory`/`net` JSON & GML, `session_eval_observable`) workloads.
- Native Release `cmake --build` + `ctest --output-on-failure`: **1054/1054 tests passed (0 failures)**, including all `host::`, writer, and atomizer C++ tests.

---

## 2026-12-28 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-28`)

- **Base**: `origin/perf/daily-wasm-2026-12-27` (`472d2528`, PR #45)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions` (`-DBNG3_WASM_ENABLE_CLOSURE=OFF` locally because Closure Compiler requires a JVM/native binary; `.wasm` comparisons are unaffected).

### Profiling Findings
1. **Eager & Repeated `CompiledModel` Rebuilds in `InMemoryActionExecutor`, `NetworkGenerator`, and `handleSessionOpen`**:
   - V8 `--cpu-prof` on `--profiling-funcs` builds showed `NetworkGenerator::refreshCompiledModel` / `CompiledModel::CompiledModel` accounting for **63.8%** of `session_update` (`RuleCompiler::run` 22.0%, `Pattern::fromSpeciesGraph` 11.0%): `applyParameterOverrides` looped per override calling `setParameter(name, formatScalar(val))` (round-tripping `double → string → double` and rebuilding `CompiledModel` N times), `refreshModelSeedAmounts` queried `generator_.document().model()` even for unitless models, `handleSessionOpen` built a redundant `overriddenDoc` on top of `InMemoryActionExecutor`'s already-compiled document, and `bngl_to_export` (`bngl`, `bngl_formatted`, `sedml`, `omex`) / `analyze(mass_balance)` eagerly compiled `Document` inside `InMemoryActionExecutor` without ever reading it.
2. **Per-Reaction `O(S log S)` Rebuilds & Keyword Binary Searches in `bng::atomizer`**:
   - V8 `--cpu-prof` on `sbml_to_bngl` showed `write_reaction_rules` (26.2%), `process_reaction_rate` (22.6%), `_rate_for_reaction` (16.7%), and `standardize_name` (6.8%; `memcmp` 6.3% self, `string_view::compare` 2.3% self) dominating:
   - `prepared_kinetic_math_impl` rebuilt `assignment_variables`, `_lowerable_species_assignment_rules`, and `concentration_names` (`standardize_name` per species) on every reaction even when `_inline_reaction_fluxes` had no reaction alias in the kinetic law; `process_reaction_rate_impl` rebuilt `known_species_names` (`std::set<std::string>` over all species) and `reactant_compartments` (`std::set<std::string>`) per reaction and copied `_protected_math_names(model)` by value on reversible reactions.
   - `is_bngl_lexer_keyword` binary-searched all 180 keywords (`memcmp`) on every `standardize_name` call even for prefixes with zero matching keywords.
3. **Unused `OdeIntegrator` Construction in `analyzeConservationLaws`, Quadratic `RuleInfluenceGraphWriter`, and `std::ostringstream` Graph Writers**:
   - `CrntAnalyzer::analyzeConservationLaws` constructed a full `OdeIntegrator` (running rate-law compilation and ANTLR expression parsing) solely to read `network.species.get(i).isConstant()` and reaction reactant/product stoichiometry indices.
   - `RuleInfluenceGraphWriter::build` scanned reactions twice and ran an `O(R^2 * S log S)` nested `std::map`/`std::set` loop; all 5 graph writers (`ContactMapWriter`, `RegulatoryGraphWriter`, `RuleInfluenceGraphWriter`, `ReactionNetworkGraphWriter`, `ProcessGraphWriter`) serialized GML/JSON via `std::ostringstream` and per-string temporary allocations, and `appendJsonEscaped` was 8.2% self CPU in graph exports.

### Optimizations Implemented
1. **`perf(wasm,host): lazy CompiledModel refresh and batched overrides in NetworkGenerator & InMemoryActionExecutor`** (`cpp/engine/NetworkGenerator.{hpp,cpp}`, `cpp/actions/InMemoryActionExecutor.{hpp,cpp}`, `cpp/host/host_finite.cpp`)
   - Added `NetworkGenerator::LazyCompileTag` and `markCompiledModelDirty` so `InMemoryActionExecutor` compiles `compile::Document` lazily on first `document()` / `generateNative()` access while keeping the external `NetworkGenerator(ast::Model&)` constructor eager.
   - Batched `applyParameterOverrides` (direct `ast::Expression::number(value)` updates, single `ParameterList::evaluateAll`, single `SimulationSession` snapshot) and `applyCompartmentOverrides` (single dirty mark), evaluated unitless seed amounts directly in `refreshModelSeedAmounts` / `ensurePreNetworkOverridesFromModel` (falling back to `document().model()` whenever any unit annotation/default is present), and removed the duplicate `overriddenDoc` build in `handleSessionOpen`.
2. **`perf(wasm,atomizer): cache reaction-rate species sets, fast-reject flux inlining, and bucketed keyword lookup`** (`cpp/atomizer/writer_math.{hpp,cpp}`, `cpp/atomizer/ir.cpp`)
   - Added zero-allocation `has_any_reaction_alias_token` fast-reject guard before building rule/concentration tables and calling `_inline_reaction_fluxes` in `prepared_kinetic_math_impl` (with size-guarded `rxn_alias_to_id` cache).
   - Cached `known_species_names` in `WriterModelCache` (guarded by `model.species.size()`), reused `cache->protected_math_names` by `const&` on reversible reactions, and replaced `std::set<std::string> reactant_compartments` with a pointer comparison in `process_reaction_rate_impl`.
   - Added a compile-time `constexpr` first-byte bucket range table (with sortedness `static_assert`) to `is_bngl_lexer_keyword` in `cpp/atomizer/ir.cpp`.
3. **`perf(wasm,io,analysis): direct stoichiometry in analyzeConservationLaws, O(R+E) RuleInfluenceGraph, and zero-ostringstream graph writers`** (`cpp/analysis/CrntAnalyzer.cpp`, `cpp/io/JsonUtils.hpp`, `cpp/host/host_json.hpp`, `cpp/io/{RuleInfluenceGraphWriter,ProcessGraphWriter,ReactionNetworkGraphWriter,RegulatoryGraphWriter,ContactMapWriter}.cpp`)
   - Read species constancy and reaction stoichiometry directly from `GeneratedNetwork` in `CrntAnalyzer::analyzeConservationLaws` (and replaced `std::ostringstream` in `ConservationLawsResult::toJSON`).
   - Replaced `RuleInfluenceGraphWriter::build`'s `O(R^2 * S log S)` RB-tree intersection with a single-pass species→consumer inverted index and cached species string rendering, preserving exact `(ruleA, ruleB)` and lowest mediating species order.
   - Added zero-allocation `appendJsonEscaped`, `appendGmlEscaped`, `appendInt`, and `appendJsonDouble` in `cpp/io/JsonUtils.hpp`, switched all 5 graph writers (`toGML`/`toJSON`/`toDOT`) to direct pre-reserved `std::string` output, and added an ASCII fast-skip branch in `appendJsonEscaped` (`JsonUtils.hpp` and `host_json.hpp`).

### Measured Results (Baseline `472d2528` vs. Candidate `perf/daily-wasm-2026-12-28`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,406,844 B | 2,408,263 B | +0.06% (+1,419 B) | 913,653 B | 915,167 B | +0.17% (+1,514 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 14,661 B | 0.00% | 5,049 B | 5,049 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,975,550 B | 1,975,498 B | -0.00% (-52 B) | 758,945 B | 758,913 B | -0.00% (-32 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 14,347 B | 0.00% | 4,967 B | 4,967 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,763,951 B | 4,764,259 B | +0.01% (+308 B) | 1,825,990 B | 1,826,638 B | +0.04% (+648 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 14,342 B | 0.00% | 4,978 B | 4,978 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,146,345 B** | **9,148,020 B** | **+0.02%** (+1,675 B) | **3,498,588 B** | **3,500,718 B** | **+0.06%** (+2,130 B) |

#### Interleaved Node.js Cold-Init & First-Op Timings (11 alternating subprocess pairs, median)
| Module | Cold Init (import + init + open/hello/close) | Cold First Op |
| --- | ---: | ---: |
| `bng3_finite` | 5.305 ms → 5.263 ms (-0.8%) | 18.731 ms → 18.872 ms (+0.8%, `session_open`) |
| `bng3_nf` | 4.625 ms → 4.539 ms (-1.9%) | 30.503 ms → 30.321 ms (-0.6%, `nf_run`) |
| `bng3_interchange` | 7.960 ms → 7.888 ms (-0.9%) | 45.892 ms → 46.169 ms (+0.6%, `sbml` + `sbml_to_bngl`) |

#### Interleaved Node.js Steady-State Host ABI Timings (11 alternating pairs, median)
| Workload | Baseline | Candidate | Delta | Pair Wins |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` `session_update` (5 param overrides, 30-rule) × 50 | 43.813 ms | 3.119 ms | **-92.9%** | 11/11 |
| `bng3_finite` `session_update` (1 param override, 30-rule) × 50 | 19.876 ms | 2.698 ms | **-86.4%** | 11/11 |
| `bng3_interchange` `analyze(conservation_laws, 30-rule)` × 15 | 77.942 ms | 45.688 ms | **-41.4%** | 11/11 |
| `bng3_finite` `session_export_text(rinf, json, 30-rule)` × 30 | 2.720 ms | 1.693 ms | **-37.8%** | 11/11 |
| `bng3_finite` `session_export_text(rinf, gml, 30-rule)` × 30 | 2.523 ms | 1.680 ms | **-33.4%** | 11/11 |
| `bng3_finite` `session_open` (3 param overrides, 30-rule) × 15 | 31.030 ms | 21.109 ms | **-32.0%** | 11/11 |
| `bng3_finite` `session_export_text(reaction_network, gml, 30-rule)` × 30 | 2.143 ms | 1.459 ms | **-31.9%** | 11/11 |
| `bng3_finite` `session_export_text(process, gml, 30-rule)` × 30 | 4.180 ms | 2.949 ms | **-29.5%** | 11/11 |
| `bng3_finite` `session_export_text(process, json, 30-rule)` × 30 | 2.668 ms | 2.057 ms | **-22.9%** | 11/11 |
| `bng3_finite` `session_export_text(reaction_network, json, 30-rule)` × 30 | 1.972 ms | 1.635 ms | **-17.1%** | 11/11 |
| `bng3_finite` `session_export_text(regulatory, gml, 30-rule)` × 30 | 4.969 ms | 4.149 ms | **-16.5%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sedml, 30-rule)` × 15 | 17.358 ms | 14.875 ms | **-14.3%** | 11/11 |
| `bng3_interchange` `analyze(mass_balance, 30-rule)` × 15 | 16.287 ms | 14.231 ms | **-12.6%** | 11/11 |
| `bng3_finite` `session_export_text(contactmap, json, 30-rule)` × 30 | 2.750 ms | 2.407 ms | **-12.5%** | 11/11 |
| `bng3_interchange` `bngl_to_export(omex, 30-rule)` × 15 | 17.116 ms | 15.061 ms | **-12.0%** | 11/11 |
| `bng3_interchange` `bngl_to_export(bngl_formatted, 30-rule)` × 15 | 19.052 ms | 16.817 ms | **-11.7%** | 11/11 |
| `bng3_finite` `session_export_text(regulatory, json, 30-rule)` × 30 | 6.522 ms | 5.811 ms | **-10.9%** | 11/11 |
| `bng3_finite` `session_export_text(contactmap, gml, 30-rule)` × 30 | 0.763 ms | 0.681 ms | **-10.7%** | 10/11 |
| `bng3_interchange` `bngl_to_export(bngl, 30-rule)` × 15 | 20.132 ms | 18.302 ms | **-9.1%** | 10/11 |
| `bng3_finite` `session_parameter_scan` (10-pt CVODE, 30-rule) × 5 | 95.410 ms | 89.993 ms | **-5.7%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (30-rule) × 15 | 114.429 ms | 109.380 ms | **-4.4%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (small) × 30 | 5.466 ms | 5.358 ms | **-2.0%** | 9/11 |
| untouched controls (`nf_run` -0.5%, `hello` within ±43 µs/500 calls) | — | — | within noise | — |

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Byte-for-byte SHA-256 output parity verified (**27/27 exact matches**) against baseline `472d2528` across `session_open` (with overrides), `session_update`, `session_parameter_scan`, all 10 finite graph exports (`contactmap`/`regulatory`/`rinf`/`reaction_network`/`process` × JSON/GML), `net`, all 8 `bngl_to_export` formats, `sbml_to_bngl`, and `analyze` (`conservation_laws`, `crnt`, `mass_balance`, `network_metrics`).
- Native Release `cmake --build` + `ctest --output-on-failure`: **1054/1054 tests passed (0 failures)**, including all `host::`, graph writer, analysis, and atomizer C++ tests.

---

## 2026-12-29 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-29`)

- **Base**: `origin/perf/daily-wasm-2026-12-28` (`3effbbae`, PR #52)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions` (`-DBNG3_WASM_ENABLE_CLOSURE=OFF` locally because Closure Compiler requires a JVM/native binary; `.wasm` comparisons are unaffected).

### Profiling Findings
1. **ANTLR4 Construction Overhead on Simple Expressions in `parseExpressionImpl`**: V8 `--cpu-prof` on `--profiling-funcs` builds showed `parseExpressionImpl` accounting for **10.3%** of `analyze(crnt)` and `ATNConfigSet::add` consuming **6.6% self** in `session_parameter_scan` (2D) and **7.1% self** in `analyze(flux)`: `parseExpressionImpl` only fast-pathed plain unsigned numbers, so every bare identifier (`kf_0`, `kp`), signed number, or simple arithmetic rate expression (`0.5*kp`, `k1/V`) ran 5 string normalization passes and constructed a full ANTLR4 lexer/parser/token stream.
2. **Atomizer XML Attribute Double-Scans, Unnecessary `XmlNsScope` Copies, Unguarded `convert_math_expression` Passes, and 5-Pass Full-Model Warning Scan**: V8 `--cpu-prof` on `sbml_to_bngl` (30-rule) showed `SBMLParser::parse` (**20.7%**, incl. `attribute_opt` **4.2%** / **2.7% self** and `XmlNsScope::push_element` **0.8%**), `convert_math_expression` (**6.9%**), `contains_call_literal` (**3.4%** / **2.7% self**), and `elemental_species` (**2.7%**) dominating remaining hot spots:
   - `attribute_opt` walked every TinyXML element's attribute linked list twice on every absent attribute (80%+ of calls), and `children()`/`first_child()`/`resolve_ns_scope()` copied `XmlNsScope`'s prefix map even for elements with no `xmlns` attributes.
   - `convert_math_expression` ran ~48 `nested(...)` function-lowering scans, `min`/`max` call-prefix scans, and a full string-copying `0()` loop even when `'('` was absent, and called libc `std::tolower` per character in `contains_ci`.
   - `generate_bngl` scanned the entire generated BNGL text 5 separate times via `contains_call_literal` (calling `std::tolower` per byte) to check for `gcd`/`lcm`/`rint`/`delay`/`rateOf`.
   - `elemental_species` invoked `read_from_string` on every species name even when `'('` was absent (guaranteeing no components or `M_...(...)` pattern).
3. **Redundant `PatternGraph::toString()` & `std::ostringstream` Formatting in Validators, `BnglWriter`, and `CrntAnalyzer`**: V8 `--cpu-prof` on `session_validate` (by handle, 30-rule) showed `buildBNG2String` + `Node::append_BNG2_string` (**15.3%**) and `std::ostream::operator<<(int)` / `num_put::do_put` (**6.1%**) dominating: both `SymbolLiveness::analyze` and `StaticValidator::validate` materialized `rp.toString()` / `pp.toString()` for every reaction rule pattern just to inspect molecule names/bonds, `StaticValidator::compareMoleculeCounts` constructed `std::ostringstream` per differing molecule and a temporary `std::set`, and `BnglWriter::formatNumber` / `CrntResult::toJSON` / `internComplex` used `std::ostringstream`.

### Optimizations Implemented
1. **`perf(wasm,parser): fast-path pure arithmetic and identifier expressions in parseExpressionImpl`** (`cpp/parser/BNGAstVisitor.cpp`)
   - Added `tryFastParseArithmeticExpression`, a bounded recursive-descent fast path for pure arithmetic expressions over numbers (`std::from_chars`), plain non-keyword identifiers (validated against `tokenizesAsPlainString` and `kKeywordIdentPrefix`, not followed by `(`), parentheses, unary `+`/`-`, and binary `+`/`-`/`*`/`/` (excluding `**`), falling back cleanly to the exact ANTLR4 pipeline on any other construct, keyword, or numeric overflow.
2. **`perf(wasm,atomizer): single-pass attribute_opt, fast-reject convert_math_expression, single-pass warning scan, and elemental_species guard`** (`cpp/atomizer/xml_dom.cpp`, `cpp/atomizer/writer_math.cpp`, `cpp/atomizer/writer.cpp`, `cpp/atomizer/core.cpp`)
   - Converted unprefixed `attribute_opt` to a single pass, skipped `XmlNsScope` copies in `children()`/`first_child()` when no `xmlns` attribute is present, and mutated `XmlNsScope` in-place in `resolve_ns_scope()`.
   - Fast-exited pure numeric literals in `convert_math_expression`, gated all ~48 `nested(...)` passes and `min`/`max` call-prefix rewrites on `'('` presence, made the `0()` pass zero-allocation when absent, and replaced libc `std::tolower` with inline ASCII folding in `contains_ci`.
   - Rewrote `contains_call_literal` to jump between `'('` positions via `std::string_view::find('(')` with inline ASCII folding, and replaced `generate_bngl`'s 5 full-model scans with a single `'('`-jumping pass over `model_text`.
   - Skipped `read_from_string` in `elemental_species` when `name_without_comp` contains no `'('`.
3. **`perf(wasm,compile,io,analysis): direct graph walks in SymbolLiveness/StaticValidator and zero-ostringstream BnglWriter/CrntAnalyzer`** (`cpp/compile/SymbolLiveness.cpp`, `cpp/compile/StaticValidator.cpp`, `cpp/io/BnglWriter.cpp`, `cpp/analysis/CrntAnalyzer.cpp`)
   - Walked `SpeciesGraph::getGraph().node_vector()` directly in `SymbolLiveness::analyze`, `StaticValidator::validate`, and `StaticValidator::accumulateStoichiometry` (preserving exact `toString()` fallbacks for empty-node raw strings or malformed hyper-bonds).
   - Replaced `std::set` + `std::ostringstream` in `StaticValidator::compareMoleculeCounts` with a zero-allocation sorted two-pointer merge + `io::detail::appendInt`, and removed `std::ostringstream` from `StaticValidator::validate`, `BnglWriter::formatNumber`, `CrntAnalyzer` complex labeling, and `CrntResult::toJSON()`.

### Measured Results (Baseline `3effbbae` vs. Candidate `perf/daily-wasm-2026-12-29`)

#### Binary & JS Glue Sizes
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,408,263 B | 2,410,398 B | +0.09% (+2,135 B) | 915,166 B | 915,757 B | +0.06% (+591 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 14,661 B | 0.00% | 5,033 B | 5,033 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,975,498 B | 1,977,428 B | +0.10% (+1,930 B) | 758,904 B | 759,895 B | +0.13% (+991 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 14,347 B | 0.00% | 4,955 B | 4,955 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,764,259 B | 4,767,627 B | +0.07% (+3,368 B) | 1,826,692 B | 1,828,388 B | +0.09% (+1,696 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 14,342 B | 0.00% | 4,957 B | 4,957 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,148,020 B** | **9,155,453 B** | **+0.08%** (+7,433 B) | **3,500,762 B** | **3,504,040 B** | **+0.09%** (+3,278 B) |

#### Interleaved Node.js Cold-Init Timings (11 alternating subprocess pairs, median)
| Module | Cold Init (import + init + open/close) | Delta |
| --- | ---: | ---: |
| `bng3_finite` | 4.789 ms → 4.859 ms | +1.5% (noise) |
| `bng3_nf` | 4.216 ms → 4.154 ms | -1.5% (noise) |
| `bng3_interchange` | 7.297 ms → 7.322 ms | +0.3% (noise) |

#### Interleaved Node.js Steady-State Host ABI Timings (11 alternating pairs with per-workload TurboFan warmup, median)
| Workload | Baseline | Candidate | Delta | Pair Wins |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` `session_validate` (handle, 30-rule) × 20 | 3.406 ms | 2.386 ms | **-29.9%** | 11/11 |
| `bng3_interchange` `analyze(flux, 30-rule)` × 10 | 45.734 ms | 37.981 ms | **-17.0%** | 11/11 |
| `bng3_finite` `session_parameter_scan` (2D 4×4 CVODE, small) × 5 | 28.856 ms | 24.696 ms | **-14.4%** | 10/11 |
| `bng3_interchange` `analyze(stiffness, small)` × 10 | 3.700 ms | 3.237 ms | **-12.5%** | 11/11 |
| `bng3_interchange` `analyze(crnt, 30-rule)` × 10 | 32.417 ms | 29.058 ms | **-10.4%** | 11/11 |
| `bng3_interchange` `analyze(lna time-course, small)` × 10 | 7.699 ms | 6.928 ms | **-10.0%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (30-rule) × 15 | 80.280 ms | 74.236 ms | **-7.5%** | 11/11 |
| `bng3_interchange` `sbml_to_bngl` (small) × 25 | 7.891 ms | 7.661 ms | **-2.9%** | 8/11 |
| `bng3_interchange` `analyze(mass_balance, 30-rule)` × 15 | 17.880 ms | 17.433 ms | **-2.5%** | 10/11 |
| untouched controls (`hello`, `nf_run`, `bngl_to_export`, isolated `session_export_text(net)` +0.50%, isolated `regulatory` +0.90%) | — | — | within noise | — |

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Byte-for-byte SHA-256 output parity verified (**36/36 exact matches**, excluding `bng3_commit`) against baseline `3effbbae` across `bng3_finite`, `bng3_nf`, and `bng3_interchange` workloads.
- Native Release `cmake --build` + `ctest --output-on-failure`: **1054/1054 tests passed (0 failures)**, including all `host::`, parser, validator, writer, analysis, and atomizer C++ tests.

## 2026-12-30 — Large Host ABI JSON requests

Base `876eeda35dc003e0600e9ef954ba45b6f4bb7c9c` (PR #57). The JSON parser checked every earlier key for each new object member. In an isolated Node/WASM profile, doubling a numeric object from 512 to 1,024 fields increased parsing time from 520 to 1,889 µs.

`cpp/host/host_json.hpp` keeps the linear lookup for small objects. After 32 distinct keys it builds a temporary hash table with owned keys and vector indices. This costs temporary memory proportional to the keys in a large object. Vector growth preserves indices, and duplicate decoded keys still replace the value in the first slot. An earlier trial with a 64-key cutoff and an index-based linear loop slowed 64-override updates by 5–6%, so the final version uses the original range loop.

The candidate was faster in all 20 pairs at each tested size from 96 to 1,024 overrides. At 33 overrides the index setup cost 1.24 µs (+4.85%). The win is in large-request marshaling. Cold initialization showed no consistent improvement.

### Artifact sizes

Bytes per file with gzip -9 and Brotli quality 11, base → candidate. The builds used the same embedded base revision to isolate the code change.

| Artifact | Raw | Gzip | Brotli |
| --- | ---: | ---: | ---: |
| `bng3_finite.wasm` | 2,410,107 → 2,410,370 | 915,710 → 915,894 | 690,009 → 689,561 |
| `bng3_interchange.wasm` | 4,767,337 → 4,768,607 | 1,828,331 → 1,828,837 | 1,356,357 → 1,357,018 |
| `bng3_nf.wasm` | 1,977,428 → 1,978,692 | 759,889 → 760,731 | 570,892 → 571,262 |
| `bng3_finite.mjs` | 6,401 → 6,401 | 3,045 → 3,045 | 2,754 → 2,754 |
| `bng3_interchange.mjs` | 6,371 → 6,371 | 3,036 → 3,036 | 2,739 → 2,739 |
| `bng3_nf.mjs` | 6,361 → 6,361 | 3,034 → 3,034 | 2,740 → 2,740 |

Total WASM grew by 2,797 raw bytes (+0.031%), 1,532 gzip bytes and 583 Brotli bytes. Initial linear memory stayed at 4,194,304 bytes per module.

### Node.js timings

Medians of 20 fresh process pairs per module on Apple Silicon with Node 26.10.0 and Emscripten 6.0.10-git. The first process alternated between base and candidate. Cold time covers import, module creation and context open/close. Calls use the v1 smoke helper, including JS encoding, heap copies, response decoding and release.

| Module and operation | Base | Candidate | Time change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| finite cold | 5.020 ms | 5.146 ms | +2.52% | 7/20 |
| finite hello | 2.253 µs | 2.273 µs | +0.91% | 9/20 |
| finite session_update, no overrides, N = 8 | 4.609 µs | 4.588 µs | -0.45% | 8/20 |
| finite session_update, overrides = 8 | 8.155 µs | 8.152 µs | -0.04% | 10/20 |
| finite session_update, no overrides, N = 32 | 10.915 µs | 10.886 µs | -0.27% | 10/20 |
| finite session_update, overrides = 32 | 25.283 µs | 25.713 µs | +1.70% | 1/20 |
| finite session_update, no overrides, N = 33 | 10.676 µs | 10.704 µs | +0.26% | 14/20 |
| finite session_update, overrides = 33 | 25.618 µs | 26.861 µs | +4.85% | 1/20 |
| finite session_update, no overrides, N = 48 | 14.308 µs | 14.269 µs | -0.27% | 12/20 |
| finite session_update, overrides = 48 | 37.044 µs | 36.822 µs | -0.60% | 14/20 |
| finite session_update, no overrides, N = 64 | 18.171 µs | 18.323 µs | +0.84% | 10/20 |
| finite session_update, overrides = 64 | 48.959 µs | 47.537 µs | -2.90% | 19/20 |
| finite session_update, no overrides, N = 65 | 18.478 µs | 18.394 µs | -0.46% | 9/20 |
| finite session_update, overrides = 65 | 49.751 µs | 48.356 µs | -2.80% | 20/20 |
| finite session_update, no overrides, N = 96 | 26.539 µs | 26.460 µs | -0.30% | 11/20 |
| finite session_update, overrides = 96 | 75.203 µs | 68.771 µs | -8.55% | 20/20 |
| finite session_update, no overrides, N = 128 | 34.333 µs | 34.325 µs | -0.02% | 11/20 |
| finite session_update, overrides = 128 | 102.753 µs | 89.323 µs | -13.07% | 20/20 |
| finite session_update, no overrides, N = 256 | 67.923 µs | 66.995 µs | -1.37% | 13/20 |
| finite session_update, overrides = 256 | 235.505 µs | 179.030 µs | -23.98% | 20/20 |
| finite session_update, no overrides, N = 512 | 128.981 µs | 128.138 µs | -0.65% | 10/20 |
| finite session_update, overrides = 512 | 589.977 µs | 355.880 µs | -39.68% | 20/20 |
| finite session_update, no overrides, N = 1024 | 266.960 µs | 258.186 µs | -3.29% | 13/20 |
| finite session_update, overrides = 1024 | 1712.553 µs | 762.951 µs | -55.45% | 20/20 |
| nf cold | 4.501 ms | 4.549 ms | +1.07% | 10/20 |
| nf hello | 2.039 µs | 2.033 µs | -0.32% | 11/20 |
| interchange cold | 7.843 ms | 7.832 ms | -0.14% | 7/20 |
| interchange hello | 2.024 µs | 2.044 µs | +0.96% | 8/20 |

Each finite case opened one A → B model with N parameters named `rate0000` onward, initialized to 1. The rule used `rate0000`. For each N, `session_update` first returned the parameter list without overrides, then set all N values to 1 through N on every call. Each measurement averaged max(10, floor(12000/N)) calls after twice that many warmups. Each hello measurement used 1,000 calls after 2,000 warmups.

### Local verification

- All v1 module and manifest checks and the native and WASM B0 smoke tests passed. Module imports, exports, JS surface, ABI version and glue bytes matched. Buffer 0 matched byte for byte on 405 requests (167 finite, 119 per other module), including malformed JSON, escaped duplicates and nested objects. The benchmark also checked returned parameter names and values.
- Native Release CTest passed 1,055 of 1,055. The new test checks duplicate keys across vector growth, changed value types, nested objects and member order.
- Python tests in batches had 6,038 passes, 32 skips, two expected failures and one failure. The same JAX float32 overflow in `test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative` reproduced on a separately built base. One earlier batch crashed inside libRoadRunner. All 23 tests in that writer file passed separately. The Python extension does not compile the changed Host ABI header.

---

## 2026-12-31 — Daily WASM Optimization Pass (`perf/daily-wasm-2026-12-31`)

- **Base**: `origin/perf/daily-wasm-2026-12-30` (`c2a9890e`, PR #67)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions` (`-DBNG3_WASM_ENABLE_CLOSURE=OFF` locally because Closure Compiler requires a JVM/native binary; `.wasm` comparisons are unaffected).

### Profiling Findings
1. **Redundant `CompiledModel` Construction & `std::stod` Exceptions in Export Writers**: V8 `--cpu-prof` on `--profiling-funcs` builds showed `bng::io::requireNoEnergySemantics(const ast::Model&, ...)` taking **6.6%** of `bngl_to_export(sbml)` by building a second `CompiledModel` from scratch even when `options.precompiled` was already supplied (same pattern in `SbmlWriter`, `SbmlMultiWriter`, and `XppOdeWriter`). In `SbmlWriter`, `formatXmlDouble` constructed a `std::ostringstream` per double and `rateLawToMathML` threw two `std::stod` C++ exceptions per named-parameter reaction rate.
2. **Repeated `getRuleContexts`/`dynamic_cast` Walks, `ReactionRule::initialize` Symmetry Overhead, and ANTLR `parseSpeciesPattern` Cost**: V8 `--cpu-prof` showed `BNGAstVisitor::visitReaction_rule_def` (**17.4%** of `session_open`, **12.2%** of `nf_run`, incl. `ReactionRule::initialize` **9.3%** and `computeRuleSymmetryFactor` **3.1%**), `__dynamic_cast` (**3.1% self**), and `bng::parser::parseSpeciesPattern` (**11.1%** of `session_run_actions` setup) dominating parse/setup paths. `visitReaction_rule_def` called `species_def()` three times per side and `rule_modifiers()` twice; `PatternGraphBuilder` called `getRuleContexts`-backed accessors on every molecule/component/state/bond/tag; `ReactionRule::moleculeKey` used `std::ostringstream` and `describePattern` allocated `"!+"` strings per bond; `computeRuleSymmetryFactor` ran full isomorphism enumeration even for single-reactant rules with all-distinct molecule and component names.
3. **Host ABI Firing-Log Hash Lookups & Parameter JSON Churn**: In `cpp/host/host_finite.cpp`, `packFiringLogBinary` performed an `std::unordered_map<std::string, uint32_t>` lookup per firing event instead of precomputing a reaction-to-rule index table once in `O(R)`; `appendParametersJson` allocated a temporary `std::string` (`Expression::toString()`) and ran JSON-escape scans for every plain numeric parameter without pre-reserving `JsonWriter`; `handleSessionGenerateNetwork` materialized an intermediate `std::vector<std::string>` before writing `species_names`.

### Optimizations Implemented
1. **`perf(wasm,io): reuse precompiled CompiledModel in EnergyExportGuard and avoid exceptions/ostringstream in SbmlWriter`** (`cpp/io/SbmlWriter.cpp`, `cpp/io/SbmlMultiWriter.cpp`, `cpp/io/XppOdeWriter.cpp`)
   - Resolved `options.precompiled` (or constructed a single `CompiledModel`) before calling `requireNoEnergySemantics(compiled, ...)` in all three writers.
   - Switched `SbmlWriter`'s `formatXmlDouble` to stack `std::snprintf("%.17g")` and replaced throwing `std::stod` checks in `rateLawToMathML` with a zero-exception `tryParseFullDouble` fast-rejecting identifier names.
2. **`perf(wasm,parser,ast): avoid dynamic_cast in PatternGraphBuilder/visitReaction_rule_def, fast-path parseSpeciesPattern and single-reactant symmetry`** (`cpp/parser/BNGAstVisitor.cpp`, `cpp/parser/PatternGraphBuilder.cpp`, `cpp/ast/ReactionRule.cpp`)
   - Cached `species_def()` / `rule_modifiers()` vectors and checked `scope_prefix` via direct `getRuleIndex()` child walks in `visitReaction_rule_def`.
   - Replaced `getRuleContexts`-backed calls in `buildPatternGraph`, `extractSpeciesCompartment`, and `isSpeciesCompartmentPrefix` with single-pass `getRuleIndex()` child walks, and added a zero-ANTLR fast path (`tryFastParseSpeciesPattern`) in `parseSpeciesPattern` for standard declared-type patterns (delegating exotic/undeclared syntax to ANTLR4).
   - Replaced `std::ostringstream` in `ReactionRule::moleculeKey`, avoided temporary `get_BNG2_string()` allocations and per-component `unordered_set` allocations in `describePattern`, and added an exact `1.0` fast path in `computeRuleSymmetryFactor` for single-reactant rules whose molecules and per-molecule components have all-distinct names.
3. **`perf(wasm,host): precompute firing-log rule indices, zero-alloc parameter JSON, and stream network species names`** (`cpp/host/host_finite.cpp`)
   - Precomputed `rxnToRuleIdx` once in `O(R)` in `packFiringLogBinary` so packing `O(E)` firing events uses direct array indexing.
   - Fast-pathed `ExpressionKind::Number` (stack `snprintf("%.17g")`) and `ExpressionKind::Identifier` in `appendParametersJson`, pre-reserved `JsonWriter` in `handleSessionOpen`, `handleSessionUpdate`, and `handleSessionGenerateNetwork`, and streamed `species_names`/`observable_names` directly.

### Rejected / Deferred Experiments
- **Exception-free `eval_arithmetic_node` / `eval_safe_numeric_node` and cached `_requires_explicit_compartment_flux` in `cpp/atomizer/writer_math.cpp`**: Rejected — added `+34 KB` bitcode (`+5 KB` `.wasm` on `bng3_interchange`) and measured `+1.20%` (`2/11` pair wins) on isolated 11-pair `sbml_to_bngl`; reverted before final benchmark.

### Measured Results (Baseline `c2a9890e` vs. Candidate `perf/daily-wasm-2026-12-31`)

#### Binary & JS Glue Sizes (raw / gzip -9 / brotli -q 11)
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 | Baseline Brotli-11 | Candidate Brotli-11 | Delta Brotli-11 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,410,661 B | 2,418,849 B | +0.34% (+8,188 B) | 915,937 B | 918,614 B | +0.29% (+2,677 B) | 689,945 B | 691,635 B | +0.24% (+1,690 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 14,661 B | 0.00% | 5,049 B | 5,049 B | 0.00% | 4,618 B | 4,618 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,978,692 B | 1,981,223 B | +0.13% (+2,531 B) | 760,738 B | 760,976 B | +0.03% (+238 B) | 571,029 B | 571,692 B | +0.12% (+663 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 14,347 B | 0.00% | 4,967 B | 4,967 B | 0.00% | 4,530 B | 4,530 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,768,898 B | 4,775,144 B | +0.13% (+6,246 B) | 1,828,821 B | 1,830,602 B | +0.10% (+1,781 B) | 1,357,545 B | 1,358,481 B | +0.07% (+936 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 14,342 B | 0.00% | 4,978 B | 4,978 B | 0.00% | 4,526 B | 4,526 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,158,251 B** | **9,175,216 B** | **+0.19%** (+16,965 B) | **3,505,496 B** | **3,510,192 B** | **+0.13%** (+4,696 B) | **2,618,519 B** | **2,621,808 B** | **+0.13%** (+3,289 B) |

#### Interleaved Node.js Cold-Init Timings (11 alternating fresh-process pairs, median)
| Module | Cold Init (import + init + open/close) | Delta | Pair Wins |
| --- | ---: | ---: | ---: |
| `bng3_finite` | 5.015 ms → 5.120 ms | +2.09% (noise) | 5/11 |
| `bng3_nf` | 4.404 ms → 4.364 ms | -0.91% (noise) | 6/11 |
| `bng3_interchange` | 7.655 ms → 7.631 ms | -0.31% (noise) | 5/11 |

#### Interleaved Node.js Steady-State Host ABI Timings (11 alternating pairs, TurboFan-warmed, median)
| Workload | Baseline | Candidate | Delta | Pair Wins |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` `session_run_actions` (`record_firings: true`, isolated) × 15 | 27.123 ms | 19.734 ms | **-27.24%** | 11/11 |
| `bng3_interchange` `bngl_to_export(ode, 30-rule)` × 15 | 23.892 ms | 19.927 ms | **-16.60%** | 11/11 |
| `bng3_interchange` `analyze(crnt, 30-rule)` × 15 | 32.893 ms | 27.571 ms | **-16.18%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml_multi, 30-rule)` × 15 | 28.435 ms | 24.623 ms | **-13.40%** | 11/11 |
| `bng3_interchange` `analyze(flux, 30-rule)` × 10 | 32.950 ms | 28.714 ms | **-12.86%** | 11/11 |
| `bng3_interchange` `analyze(network_metrics, 30-rule)` × 15 | 18.286 ms | 16.420 ms | **-10.21%** | 11/11 |
| `bng3_finite` `session_update` (no overrides, 512 params) × 50 | 10.846 ms | 10.098 ms | **-6.90%** | 10/11 |
| `bng3_interchange` `bngl_to_export(sbml, 30-rule)` × 20 (isolated) | 46.543 ms | 43.561 ms | **-6.41%** | 11/11 |
| `bng3_finite` `session_update` (64 overrides, 512 params) × 50 | 18.015 ms | 17.327 ms | **-3.82%** | 10/11 |
| `bng3_finite` `session_update` (`setConcentration`, 30-rule) × 40 | 0.815 ms | 0.789 ms | **-3.14%** | 9/11 |
| `bng3_finite` `session_open` (30-rule) × 15 | 25.674 ms | 25.034 ms | **-2.49%** | 8/11 |
| untouched controls (`hello` +0.17%, `nf_run(30-rule)` -0.10%, `sbml_to_bngl` +0.99%) | — | — | within noise | — |

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Byte-for-byte SHA-256 output parity verified (**26/26 exact matches**, excluding `bng3_commit` and `session_handle`) against baseline `c2a9890e` across `bng3_finite`, `bng3_nf`, and `bng3_interchange` workloads (including `firing_log` binary buffers and 512-parameter `session_update`).
- Native Release `cmake --build build-native && ctest --test-dir build-native -j8 --output-on-failure`: **1,055/1,055 tests passed (0 failures)**.

---

## 2027-01-01 — Daily WASM Optimization Pass (`perf/daily-wasm-2027-01-01`)

- **Base**: `origin/perf/daily-wasm-2026-12-31` (`a05b9c99`, PR #73)
- **Toolchain**: `emcc 6.0.10-git`, `node v26.10.0`, `Ninja`, `Release` + `-Oz -flto -fwasm-exceptions` (`-DBNG3_WASM_ENABLE_CLOSURE=OFF` locally because Closure Compiler requires a JVM/native binary; `.wasm` comparisons are unaffected).

### Profiling Findings
1. **`std::ostringstream` Formatting & O(R × N_rules) Scans in `NetWriter` and `BnglWriter`**: V8 `--cpu-prof` on `--profiling-funcs` builds showed `NetWriter::write(std::ostream&, ...)` accounting for **63.5%** of `session_export_text(net)` (with `std::basic_ostream::__put_character_sequence`, `operator<<(double)`, `std::__pad_and_output` consuming ~25%, and `bng::compile::isTotalRateReaction` consuming **2.8% self**), and `BnglWriter::write` spending **~87% of its own time** (`19.0%` out of `21.8%` total) in `std::basic_ostream` calls across 15 separate `std::ostringstream` instances.
   - `NetWriter::write` called `isAbsoluteFluxReaction` and `isTotalRateReaction` (each linearly scanning `model.getReactionRules()`) up to three times per reaction, copied `occupiedParameterNames` into `occupiedFuncNames` and scanned all reactions for dynamic compartment conversions even when no dynamic compartments existed, computed `canonicalLabel()` + scanned all seed species in `formatSpeciesAmount` even for zero-amount generated species, and cloned/partially-evaluated simple `Identifier`/`Number` rate expressions twice per reaction when no model functions existed.
   - `BnglWriter::writeSeedSpecies` evaluated `evalSeedAmount(seed.getAmount())` for every seed species even when `network == nullptr && !opts.evaluateExpressions` (where the evaluated value was discarded).
2. **`std::ostringstream` & Per-Reaction `std::map` Churn in Interchange Writers**: `SbmlWriter.cpp` (16 `std::ostringstream`s, including per-AST-node `std::ostringstream` in `exprToMathML` and two `std::map<size_t, size_t>` per reaction), `SbmlMultiWriter.cpp` (9 `std::ostringstream`s), `XppOdeWriter.cpp` (6 `std::ostringstream`s + per-reaction `std::map<size_t, double>` + O(R × N_rules) modifier scans), `SedmlWriter.cpp`, and `OmexManifestWriter.cpp` all incurred heavy libc++ stream/locale and RB-tree heap churn during `bngl_to_export`.
3. **Host ABI Export JSON Reallocations & NFsim Observable Double-Buffering**: `handleBnglToExport` and `handleSbmlToBngl` in `cpp/host/host_interchange.cpp` reserved only `text.size() + 512` bytes before JSON-escaping quote/newline-heavy XML/BNGL payloads (triggering mid-escape buffer reallocations); `handleNfRun` in `cpp/host/host_nf.cpp` allocated `nObs` separate `std::vector<double>` columns (`obsSeries`) and then copied all samples into a second flat `obsCols` vector, and allocated two `std::function` objects in `registerClockBreakpoints`.

### Optimizations Implemented
1. **`perf(wasm,io): zero-ostringstream NetWriter and BnglWriter with O(1) rule-flag lookups`** (`cpp/io/NetWriter.cpp`, `cpp/io/BnglWriter.cpp`)
   - Switched `NetWriter::writeToString` to a direct pre-reserved `std::string` writer (`NetTextWriter` using `std::to_chars` and `std::snprintf("%.17g")`) with `NetWriter::write(std::ostream&, ...)` writing the resulting buffer once, and replaced `std::ostringstream` in `formatFactor`, `formatSpeciesAmount`, and `formatNetExpression`.
   - Precomputed `anyModelAbsoluteFluxRule`/`anyModelTotalRateRule` booleans once per export, guarded the `dynamicCompRateFunctions` pass with `hasAnyDynamicCompartment`, short-circuited `formatSpeciesAmount` for zero-amount generated species, and avoided redundant `partialEvaluate` / `directModelFunctionName` scans when `model.getFunctions().empty()`.
   - Eliminated all 15 `std::ostringstream` instances in `BnglWriter.cpp` (`BnglTextWriter` + pre-reserved string output in `formatSource`), skipped unused `evalSeedAmount` evaluations when `!liveAmount && !evaluateExpressions`, and removed per-modifier string allocation in `isMatchOnceModifier`.
2. **`perf(wasm,io): eliminate std::ostringstream and per-reaction map churn across SBML, XPP, SED-ML, and OMEX writers`** (`cpp/io/SbmlWriter.cpp`, `cpp/io/SbmlMultiWriter.cpp`, `cpp/io/XppOdeWriter.cpp`, `cpp/io/SedmlWriter.cpp`, `cpp/io/OmexManifestWriter.cpp`)
   - Replaced all `std::ostringstream` instances with direct pre-reserved string writers (`SbmlTextWriter`, `SbmlMultiTextWriter`, direct `std::string` appends with `std::to_chars` / `std::snprintf`), cached `species.getSpeciesGraph().toString()` in `SbmlWriter::writeSpecies`, replaced per-reaction stoichiometry `std::map`s with flat small vectors in `SbmlWriter` and `XppOdeWriter`, and precomputed rule modifier flags in `XppOdeWriter`.
3. **`perf(wasm,host): zero-copy NFsim observable packing and pre-reserved export JSON buffers`** (`cpp/host/host_nf.cpp`, `cpp/host/host_interchange.cpp`)
   - Recorded NFsim observable trajectories directly into a single flat column-major `std::vector<double>` (`obsCols`, with in-place compaction on `maxEvents` truncation), eliminating `nObs` per-observable vectors and post-run copy, and replaced the two `std::function` lambdas in `registerClockBreakpoints` with plain helper functions.
   - Pre-reserved `JsonWriter` headroom (`text.size() + (text.size() >> 2) + 512`, plus full archive entry sum for `omex`) in `handleSbmlToBngl` and `handleBnglToExport`.

### Rejected / Deferred Experiments
- **Two-pass pointer-write `appendJsonEscaped` for strings >= 128 B (`cpp/host/host_json.hpp`, `cpp/io/JsonUtils.hpp`)**: Rejected — scanning the string twice and copying byte-by-byte was slower than single-pass span `memcpy` (`+2.75%`, `3/11` wins on `bngl_to_export(sbml)`) and added `+0.75–1.0 KB` per `.wasm` module; reverted.
- **Atomizer `_rate_for_reaction` vector sets + fused `has_arrays_constructs` scan (`cpp/atomizer/writer_math.cpp`, `cpp/atomizer/arrays.cpp`)**: Deferred — measured only `-1.99%` to `-2.46%` (`6/11` pair wins, below the 5% threshold) while adding `+1.5 KB` to `bng3_interchange.wasm`; reverted to keep the PR focused on verified >5% wins.

### Measured Results (Baseline `a05b9c99` vs. Candidate `perf/daily-wasm-2027-01-01`)

#### Binary & JS Glue Sizes (raw / gzip -9 / brotli -q 11)
| Module | Artifact | Baseline Raw | Candidate Raw | Delta Raw | Baseline Gzip-9 | Candidate Gzip-9 | Delta Gzip-9 | Baseline Brotli-11 | Candidate Brotli-11 | Delta Brotli-11 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bng3_finite` | `.wasm` | 2,418,888 B | 2,419,165 B | +0.01% (+277 B) | 918,621 B | 918,954 B | +0.04% (+333 B) | 692,252 B | 692,054 B | **-0.03%** (-198 B) |
| `bng3_finite` | `.mjs` | 14,661 B | 14,661 B | 0.00% | 5,049 B | 5,049 B | 0.00% | 4,618 B | 4,618 B | 0.00% |
| `bng3_nf` | `.wasm` | 1,981,223 B | 1,980,949 B | **-0.01%** (-274 B) | 760,981 B | 760,638 B | **-0.05%** (-343 B) | 571,378 B | 571,131 B | **-0.04%** (-247 B) |
| `bng3_nf` | `.mjs` | 14,347 B | 14,347 B | 0.00% | 4,967 B | 4,967 B | 0.00% | 4,530 B | 4,530 B | 0.00% |
| `bng3_interchange` | `.wasm` | 4,775,193 B | 4,780,281 B | +0.11% (+5,088 B) | 1,830,560 B | 1,832,634 B | +0.11% (+2,074 B) | 1,358,847 B | 1,359,563 B | +0.05% (+716 B) |
| `bng3_interchange` | `.mjs` | 14,342 B | 14,342 B | 0.00% | 4,978 B | 4,978 B | 0.00% | 4,526 B | 4,526 B | 0.00% |
| **Total WASM** | **3 `.wasm`** | **9,175,304 B** | **9,180,395 B** | **+0.06%** (+5,091 B) | **3,510,162 B** | **3,512,226 B** | **+0.06%** (+2,064 B) | **2,622,477 B** | **2,622,748 B** | **+0.01%** (+271 B) |

#### Interleaved Node.js Cold-Init Timings (11 alternating fresh-process pairs, median)
| Module | Cold Init (import + init + open/close) | Delta | Pair Wins |
| --- | ---: | ---: | ---: |
| `bng3_finite` | 5.013 ms → 4.896 ms | -2.33% (noise) | 6/11 |
| `bng3_nf` | 4.221 ms → 4.281 ms | +1.44% (noise) | 6/11 |
| `bng3_interchange` | 7.778 ms → 7.659 ms | -1.54% (noise) | 5/11 |

#### Interleaved Node.js Steady-State Host ABI Timings (11 alternating pairs, TurboFan-warmed, median)
| Workload | Baseline | Candidate | Delta | Pair Wins |
| --- | ---: | ---: | ---: | ---: |
| `bng3_finite` `session_export_text(net, 30-rule)` × 40 | 9.979 ms | 6.883 ms | **-31.02%** | 11/11 |
| `bng3_finite` `session_export_text(bngl, 30-rule)` × 80 | 2.413 ms | 1.782 ms | **-26.16%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml_multi, 30-rule)` × 15 | 24.767 ms | 22.257 ms | **-10.13%** | 11/11 |
| `bng3_interchange` `bngl_to_export(sbml, 30-rule)` × 15 | 29.505 ms | 26.877 ms | **-8.91%** | 11/11 |
| `bng3_interchange` `bngl_to_export(net, 30-rule)` × 15 | 25.497 ms | 24.577 ms | **-3.61%** | 9/11 |
| `bng3_interchange` `bngl_to_export(bngl_formatted, 30-rule)` × 15 | 13.833 ms | 13.371 ms | -3.34% | 6/11 |
| `bng3_interchange` `bngl_to_export(sedml, 30-rule)` × 15 | 12.685 ms | 12.270 ms | -3.27% | 6/11 |
| `bng3_interchange` `bngl_to_export(ode, 30-rule)` × 15 | 20.868 ms | 20.382 ms | **-2.33%** | 8/11 |
| `bng3_interchange` `bngl_to_export(bngl, 30-rule)` × 15 | 13.333 ms | 13.056 ms | -2.08% | 7/11 |
| `bng3_interchange` `bngl_to_export(omex, 30-rule)` × 15 | 13.057 ms | 12.937 ms | -0.92% | 6/11 |
| untouched controls (`hello` -1.24%, `sbml_to_bngl` -0.52%, `analyze(crnt)` +0.63%, `nf_run(200 steps)` +1.66% 4/11) | — | — | within noise | — |

### Verification
- `scripts/wasm/build_hosted_modules.sh` + `scripts/wasm/smoke_node_v1.mjs`: **ALL CHECKS PASSED** across `bng3_finite`, `bng3_nf`, `bng3_interchange`, and `bng3-wasm-manifest.json`.
- Byte-for-byte SHA-256 output parity verified (**33/33 exact matches**, excluding `bng3_commit` and `session_handle`) against baseline `a05b9c99` across `bng3_finite`, `bng3_nf` (including `max_events` truncation), and `bng3_interchange` workloads.
- Native Release `cmake --build build-native && ctest --test-dir build-native -j8 --output-on-failure`: **1,055/1,055 tests passed (0 failures)**.
