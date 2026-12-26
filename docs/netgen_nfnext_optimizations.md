# Network Generation & NFnext Optimization Ledger

Daily profile-guided optimization ledger strictly scoped to BNG3's unique performance surfaces:
1. **Network Generation & Pattern Matching** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`)
2. **Network-Free `NFnext`** (`cpp/nfnext/`)

---

## 2026-12-16 — Network Generation & Pattern Matching Pass (3 Optimizations)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-16`
- **Base**: `main` (`6402d637`)
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline and candidate worktrees
- **Methodology**: Per-model warmup (1 run each) followed by interleaved A/B/A/B timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`) and verifying byte-identical `.net` outputs.

### Accepted Optimizations

1. **`977aa5ed` — `perf(netgen): eliminate redundant graph copies and hash churn in product splitting`** (`cpp/ast/ReactionRule.cpp`)
   - Moved `componentGraph` into `products.emplace_back(std::move(componentGraph))` instead of copying an lvalue `PatternGraph` (which previously deep-cloned every product graph a second time).
   - Replaced `std::set<Node*>` and per-component `std::unordered_map<Node*, Node*>` in `splitIntoSpeciesGraphsImpl` with dense temporary node indices (`0..N-1`, saving and restoring original indices on both source and cloned nodes) and flat `std::vector` visited/clone arrays.
   - Reserved `clones` and hoisted source-clone lookups out of the inner edge loop in `cloneGraphIntoTarget`.
   - Individual interleaved gain vs baseline: **+5.8% to +20.0%** across all 10 models.

2. **`ad6ff0a6` — `perf(core): replace Ullmann std::map matrix with flat dense rows and lazy stack`** (`cpp/core/Ullmann.hpp`, `cpp/core/Ullmann.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Replaced `ullmann_M_t` (`std::map<Node*, node_container_t*>`) and eager `pa * pa` heap allocations in `UllmannBase` with flat `std::vector<node_container_t>` rows indexed by deterministic `rowOrder` (`0..pa-1`).
   - Added immediate early exit in `build_M0()` when any pattern node has zero compatible targets, and lazily initialized `ga_out_adj`/`ga_in_adj` (dense `Ga` adjacency lists with safe index save/restore for `&Ga == &Gb` self-automorphism calls) and `M_vec` only when `M0` and initial refinement succeed.
   - Replaced `std::map::find` and `vector::erase` in `refine_M()` with O(1) dense array indexing and order-preserving in-place compaction.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering empty pattern, infeasible `M0` early exit, and `&Ga == &Gb` self-automorphism aliasing.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs baseline: **+23.1% to +79.0%** across all benchmarked models.

3. **`21c01106` — `perf(core): add NodeType/StateType pointer fast paths and speed up BNG2/label serialization`** (`cpp/core/BNGcore.hpp`, `cpp/core/NodeType.cpp`, `cpp/core/Node.cpp`, `cpp/core/PatternGraph.cpp`)
   - Added pointer-identity fast paths (`this == &type2`) to `NodeType::operator==`, `NodeType::less`, `NodeType::operator<`, `StateType::operator==` (also eliminating two `std::string` value copies from `get_label()`), and `compareNodeTypesStrict` (with `NodeType::has_parent_type()`).
   - Deduplicated `PatternGraph::get_BNG2_string()` overloads, removed the redundant full-graph `Node::less` sort over component/bond nodes before filtering root molecules, skipped sorting for single-molecule species, lazily cached sorted component lists per root molecule during multi-molecule sorting, and replaced `std::stringstream` with direct `std::string` assembly in `get_BNG2_string` and `get_label`.

### Interleaved A/B/A/B Results (Cumulative vs Baseline `6402d637`)

| Model | Class | Species / Rxns | Baseline (ms) | Candidate (ms) | Speedup | `.net` vs Baseline | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 7.97 | 4.72 | **+40.7%** (1.69x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 54.32 | 26.25 | **+51.7%** (2.07x) | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 34.98 | 24.29 | **+30.5%** (1.44x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 588.10 | 327.46 | **+44.3%** (1.80x) | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 481.85 | 257.71 | **+46.5%** (1.87x) | Byte-EXACT | N/A (Perl error)* |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 559.91 | 343.29 | **+38.7%** (1.63x) | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 2,983.97 | 1,968.74 | **+34.0%** (1.52x) | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 13,268.60 | 8,354.95 | **+37.0%** (1.59x) | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 741.14 | 293.94 | **+60.3%** (2.52x) | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 563.86 | 166.71 | **+70.4%** (3.38x) | Byte-EXACT | MATCH (64/480) |

\* `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate output is byte-identical to BNG3 baseline.

### Verification Summary
- **C++ CTest**: `936/936` passed (100%, 0 failures).
- **Python `tests/python`**: `5,400` passed, `28` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—reproduced identically on unmodified `origin/main`).
- **Diff hygiene**: `git diff --check` clean.

### Rejected / Deferred Experiments
- None rejected on this pass.
- **Next alternating focus**: `NFnext` (`cpp/nfnext/`) was baselined at ~6.29s on the receptor-enzyme model (`t_end=1000`, `seed=17`) and is queued as the primary target for the next daily pass so neither surface starves.

---

## 2026-12-16 (Pass 2) — Network Generation & Pattern Matching Follow-Up (3 Optimizations, Stacked on #1150)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-16-2`
- **Base**: `perf/daily-netgen-nfnext-2026-12-16` (#1150 @ `b5df9dce`)
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (#1150) and candidate worktrees
- **Methodology**: Per-model warmup (1 run each) followed by interleaved A/B/A/B timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`).

### Accepted Optimizations

1. **`72573e24` — `perf(core): cache NodeType ancestor flags and stream Node::append_BNG2_string`** (`cpp/core/BNGcore.hpp`, `cpp/core/NodeType.cpp`, `cpp/core/Node.cpp`, `cpp/core/PatternGraph.cpp`)
   - Cached `is_entity_subtype_`, `is_link_subtype_`, and `is_bond_type_` on `NodeType` (set directly in `EntityType`/`BondType` constructors to avoid cross-TU static initialization order issues), enabling O(1) subtype checks in `NodeType::operator<` against `ENTITY_NODE_TYPE` / `LINK_NODE_TYPE`.
   - Added `Node::append_BNG2_string` using a flat `std::vector<std::pair<const Node*, int>>` bond table (no `std::map` allocations), direct append into the output buffer, `out_degree() <= 1` fast path, and precomputed `(bonds, min_bond)` sort keys.

2. **`cc4d3424` — `perf(core): defer Ullmann Gb indexing, check selective M0 rows first, skip duplicate type check`** (`cpp/core/BNGcore.hpp`, `cpp/core/Node.cpp`, `cpp/core/Ullmann.cpp`)
   - Deferred `targets_mask` allocation and `Gb` node indexing until both `build_M0()` and initial `refine_M()` succeed.
   - Evaluated more selective `Ga` rows (non-wildcard components and bond nodes) first in `build_M0()` for faster infeasible bail-out while still writing `M[row_idx]` in exact `Gb` order.
   - Added `Node::matches_without_type_check` so `build_M0()` avoids repeating `NodeType::operator==` after verifying `type_equal`, and fast-pathed pointer-identical `NodeType*` checks.

3. **`5d30844f` — `perf(netgen): add single-pass structural pre-filter and flat searched-species bitset`** (`cpp/ast/ReactionRule.cpp`)
   - Replaced `std::unordered_set<std::size_t> alreadySearchedSpecies` in `ReactionRule::findEmbeddingsForSpecies` with a flat `std::vector<unsigned char>` bitset and switched `isBondNode` to O(1) `is_bond_type()`.
   - Replaced the multi-pass molecule-only `std::unordered_map` pre-filter with a single-pass O(|target|) structural pre-filter checking required molecule counts, required bound-bond counts, and concrete (non-wildcard) component states before constructing `UllmannSGIso`.

### Interleaved A/B/A/B Results (Incremental vs PR #1150 `b5df9dce`)

| Model | Class | Species / Rxns | PR #1150 (ms) | Candidate (ms) | Speedup vs #1150 | `.net` Parity | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 2.20 | 2.05 | **+6.9%** | Isomorphic 19/29* | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 10.82 | 10.33 | **+4.5%** | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 10.72 | 9.65 | **+10.1%** | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 137.49 | 122.77 | **+10.7%** | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 103.87 | 93.56 | **+9.9%** | Byte-EXACT | N/A (Perl error) |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 133.84 | 120.66 | **+9.8%** | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 739.13 | 660.11 | **+10.7%** | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 3,903.93 | 3,468.36 | **+11.2%** | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 135.04 | 113.80 | **+15.7%** | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 79.14 | 57.36 | **+27.5%** | Byte-EXACT | MATCH (64/480) |

\* On `tlbr_gen`, all 19 species and 29 reactions/rates are identical; species 18 has an equivalent bond renumbering because `UllmannBase` no longer mutates `Gb`'s canonical `Node::index` values on failed matches.

### Verification Summary
- **C++ CTest**: `936/936` passed (100%, 12.31s).
- **Python netgen/pattern/species/compartment/energy/symmetry tests**: `1,054` passed, `22` skipped, `0` failed.
- **Oracle parity**: `7/7` compatible benchmark models match `BNG2.pl` species and reaction counts exactly.
- **Next alternating surface**: `NFnext` (`cpp/nfnext/`) is next so it does not starve for >2 consecutive runs.


---

## 2026-12-17 — Network-Free `NFnext` Pass (4 Optimizations)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-17`
- **Base**: `main` (`dcbfa44b`)
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline and candidate worktrees
- **Methodology**: Per-model warmup (1 run each) followed by interleaved A/B/A/B timing (5 reps per model, alternating order per rep, isolated subprocess per run), measuring `cpp.simulate_nfnext` wall time across 10 diverse model classes, plus 32-seed ensemble Welch z-score parity against baseline and independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`0503b344` — `perf(nfnext): add inline slot accessors, O(1) bound-site counts, and fast GenericMatcher hot paths`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/include/nfnext/generic_matcher.hpp`, `cpp/nfnext/src/generic_matcher.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Maintained `bound_site_counts_` per slot in `GenericGraphState`, making `anySiteBound` and `boundSiteCount` O(1) inline array reads instead of per-site loops, and skipped the unbind loop in `destroy()` for unbound particles.
   - Added inline unchecked slot-indexed accessors (`typeAtSlot`, `compartmentAtSlot`, `slotBase`, `siteStateAtOffset`, `boundAtOffset`, `bondAtOffset`, `anySiteBoundAtSlot`, `complexIdAtSlot`) to eliminate cross-TU `requireSite()` / `alive()` overhead during `liveSlotsOfType` scans.
   - Precomputed `types_by_id_` and `type_has_dup_sites_` in `GenericMatcher`, reused `bond_hits_scratch_` in `countAndSampleSimpleBond`, and removed `std::function` / per-depth allocation overhead in `enumerateCore`.
   - Individual interleaved gain vs baseline: **+51.6% to +63.9%** on `e4`/`simple_system`/`PushPull`, **+16.3% to +17.9%** on `tlbr_gen`/`fceri_ji`, **10/10 bit-exact**.

2. **`83c0851c` — `perf(nfnext): use flat site-map buffers, zero-alloc factored collapse, and hoisted per-event scratch`** (`cpp/nfnext/include/nfnext/generic_matcher.hpp`, `cpp/nfnext/src/generic_matcher.cpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Replaced per-candidate `std::vector<std::vector<std::uint16_t>>` site maps in `NodeCandidatePool` / `IndependentMatchCount` with a flat contiguous `flat_site_maps` buffer (`site_map_stride`), eliminating ~12,000 tiny heap allocations per rule per event on duplicate-site models (`fceri_ji`, `tlbr_gen`), and unified `countIndependentInto` with `collectSingleNodeCandidates`.
   - Replaced `std::unordered_map` and per-group `std::vector<std::size_t>` allocations in `tryFactoredDisconnected` collapse and `countDistinctPairs` with hoisted epoch-stamped flat arrays and an intrusive linked list, and precomputed `"observable_<id>"` keys outside the event loop.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs baseline: `fceri_ji` **+57.5% (2.35x)**, `tlbr_gen` **+37.1% (1.59x)**, `CaOscillate_Func` **+12.3% (1.14x)**, **10/10 bit-exact**.

3. **`b943922f` — `perf(nfnext): handle 1-node DestroyComplex, MatchOnce, and filtered rules in O(N) factored fast path`** (`cpp/nfnext/src/from_bng.cpp`)
   - Extended `tryFactoredDisconnected` to `nReactNodes == 1` so 1-node degradation/MatchOnce/filtered rules (`Ca() -> 0`, `Cell() -> 0`) no longer fall through to full `matcher.enumerate` + `std::set<DelKey>` red-black tree allocations on every event.
   - Cumulative interleaved gain (Opt 1–3) vs baseline: `CaOscillate_Func` **+77.8% (4.51x)**, `clonal_expansion` **+74.3% (3.89x)**, **bit-exact**.

4. **`8c1d78c6` — `perf(nfnext): add IncrementalRuleIndex for O(1) per-event candidate/bond maintenance and deferred sampling`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Added opt-in dirty-slot tracking on `GenericGraphState` across all 6 mutation entry points (`create`, `destroy`, `setCompartment`, `setSiteState`, `bind`, `unbind`).
   - Added `IncrementalRuleIndex` maintaining O(1) swap-remove `SingleNodeList`s (for both normal and duplicate-site molecules via flat `IntrusiveSlotPool`, plus `boundParticles()` subsets for O(1) `DifferentComplex` invalid-pair skipping) and O(1) `SimpleBondList`s for 2-node 1-bond rules, shared across rules and single-node `Molecules` observables.
   - Deferred match sampling until after `FamilyChoice` selects `selected_rule`, eliminating wasted sampling on the `R - 1` unchosen rules per event.
   - Added a 300-step randomized C++ equivalence fuzz test in `test_nfnext.cpp` verifying 100% set-equality between `IncrementalRuleIndex` and brute-force `GenericMatcher` across all 9 pattern/bond classes after every random mutation.

### Interleaved A/B/A/B Results (Cumulative vs Baseline `dcbfa44b`)

| Model | Class | Events | Baseline (ms) | Candidate (ms) | Speedup | Parity vs Baseline | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `fceri_ji` | Large signaling complexes | 1,137 / 1,130* | 1,060.88 | 59.52 | **+94.4%** (17.83x) | Dist. eq. (`max\|z\|=0.72`) | MATCH (`max\|z\|=0.72`) |
| `PushPull` | Enzymatic signaling | 8,508 | 569.48 | 43.14 | **+92.4%** (13.20x) | BIT-EXACT (`max\|z\|=0.00`) | MATCH (`max\|z\|=1.20`) |
| `simple_system` | Small binding/signaling | 3,444 | 401.14 | 44.03 | **+89.0%** (9.11x) | BIT-EXACT (`max\|z\|=0.00`) | MATCH (`max\|z\|=1.93`) |
| `e4` | Combinatorial multisite | 1,745 | 358.57 | 43.45 | **+87.9%** (8.25x) | BIT-EXACT (`max\|z\|=0.00`) | MATCH (`max\|z\|=1.97`) |
| `CaOscillate_Func` | Global functional rates | 1,728 | 222.37 | 40.84 | **+81.6%** (5.45x) | BIT-EXACT (`max\|z\|=0.00`) | N/A (NFsim XML) |
| `clonal_expansion` | Immune synthesis/decay | 777 | 168.35 | 45.58 | **+72.9%** (3.69x) | BIT-EXACT | — |
| `tlbr_gen` | Polyvalent / dup-sites | 613 | 510.00 | 187.50 | **+63.2%** (2.72x) | Dist. eq. (`max\|z\|=0.22`) | MATCH (`max\|z\|=2.26`) |
| `test_comp_XML` | Compartmental | 2,795 | 103.67 | 98.32 | **+5.2%** (1.05x) | BIT-EXACT | — |
| `isingspin_localfcn` | Local functions | 153 | 54.18 | 52.99 | **+2.2%** (1.02x) | BIT-EXACT | — |
| `isingspin_energy` | Energy / Arrhenius | 2,078 | 51.79 | 50.81 | **+1.9%** (1.02x) | BIT-EXACT | — |

\* On `fceri_ji` and `tlbr_gen`, swap-remove maintenance in `IncrementalRuleIndex` stores matching candidates in a permutation of the baseline scan order while preserving exact propensities, exact waiting-time/rule-choice distributions, uniform match sampling, and deterministic self-reproducibility (`10/10` models identical across repeated runs with the same seed). Both match baseline NFnext (`max|z| <= 0.72`) and independent native `NFsim` (`max|z| <= 2.26`) across 32 seeds.

### Verification Summary
- **C++ CTest**: `947/947` passed (100%, 2.95s, including new `GenericGraphState`, `flat_site_maps`, and 300-step randomized `IncrementalRuleIndex` equivalence fuzz tests).
- **Python NFnext suites** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_audit_loop3_nfnext_gpu.py`, `test_audit_wave2_nfnext.py`, `test_h_r{1,2,3}_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`, `tests/validation/test_nfnext_boundary.py`): `175/175` passed (100%, 45.67s).
- **Oracle & stochastic parity**: `10/10` deterministic self-reproducibility; `8/10` bit-exact single-seed parity vs baseline; `6/6` 32-seed ensemble parity vs baseline (`max|z| <= 0.72`); `5/5` compatible models match independent native `NFsim` (`max|z| <= 2.26`).
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- None rejected on this pass.
- **Next alternating focus**: Either **Network Generation** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`) or further `NFnext` multi-molecule complex incremental matching / GPU Metal graph kernel optimization (alternating back to Network Generation next keeps both surfaces balanced).

---

## 2026-12-18 — Network Generation & Pattern Matching Pass (4 Optimizations, Stacked on #1188)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-18`
- **Base**: `perf/daily-netgen-nfnext-2026-12-17` (#1188 @ `e58690f1`)
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#1188`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `isingspin_localfcn`, `isingspin_energy`), followed by per-model warmup (1 run each) and interleaved A/B/B/A timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`) and verifying section-by-section `.net` parity (`parameters`, `reactions`, `groups`) plus independent `BNG2.pl` oracle counts.

### Accepted Optimizations

1. **`2ec434fe` — `perf(core,ast): preserve Gb canonical indices in Ullmann, early-exit sameMoleculeGraph, and cache exact dedup aliases`** (`cpp/core/Ullmann.hpp`, `cpp/core/Ullmann.cpp`, `cpp/core/IdentityContract.cpp`, `cpp/ast/SpeciesList.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Saved and restored `Gb`'s `Node::index` values on exit from `UllmannSGIso::find_maps` / `find_first_map` so matching a species no longer clobbers its Nauty canonical vertex indices; this restores O(N) `indexCorrespondenceIsWitness` hits inside `sameMoleculeGraph` (previously 24%–60% of total runtime across signaling and lattice models).
   - Added `UllmannSGIso::find_first_map(predicate)` and wired `max_maps_` early exit, so `sameMoleculeGraph` stops on the first valid labeled isomorphism instead of enumerating all automorphisms; removed per-node string and `std::unordered_map` allocations in `indexCorrespondenceIsWitness` and `mapIsExactLabeledIsomorphism`.
   - Cached pre-canonical `toStringForDedup()` aliases on confirmed duplicate hits in `SpeciesList::addChecked` and skipped redundant `indicesByExactString_` lookups when `exact` did not change.
   - Added focused regression tests in `tests/cpp/test_ullmann.cpp` for `Gb` canonical index preservation, `find_first_map` early exit + predicate rejection, and `set_max_maps(1)`.
   - Individual interleaved gain vs baseline: **+23.6% to +52.1%** on `isingspin_localfcn`, `fceri_ji_gen`, `egfr_net_gen`, `blbr_gen`, `isingspin_energy`; **+7.2% to +11.0%** on `Motivating_cBNGL`, `tlbr_gen`.

2. **`0faf1df9` — `perf(core): bit-parallel Ullmann refinement and flat backtracking stack`** (`cpp/core/Ullmann.hpp`, `cpp/core/Ullmann.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Replaced `std::vector<node_container_t>` rows, `pa * pa` heap-allocated `M_vec` snapshot matrices, and cross-TU `Node::find_out_edge`/`find_in_edge` loops in `UllmannSGIso` with flat `uint64_t` bitsets (`SingleWord` fast path for `pb <= 64`, general multi-word path for `pb > 64`) and precomputed `gb_out_bits` / `gb_in_bits` adjacency masks.
   - Replaced per-branch `BNGcore::Map` (`std::map`) insertions/erasures during backtracking with a flat `cur_map` vector and precomputed mandatory sibling bond row indices, materializing `Map` only at complete leaf matches, and replaced `get_BNG2_string()` wildcard-bond checks with O(1) `is_bond_type()` / `is_wildcard()`.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` exercising the `pb > 64` multi-word bitset path on an 81-node 16-molecule chain.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs baseline: `isingspin_localfcn` **+51.1% (2.05x)**, `tlbr_gen` **+28.0% (1.39x)**, `fceri_ji_gen` **+35.8% (1.56x)**, `e6_gen` **+9.5%**.

3. **`1413dbf2` — `perf(core): eliminate stringstream/map overhead in State formatting and PatternGraph canonicalization`** (`cpp/core/BNGcore.hpp`, `cpp/core/State.cpp`, `cpp/core/Node.cpp`, `cpp/core/PatternGraph.cpp`)
   - Eliminated `std::stringstream` and `std::string("?")` temporaries in `State`, `LabelState`, `BondState`, and `CounterState` (`operator==`, `is_wildcard`, `get_label`, `get_BNG2_string`), adding direct `append_label` / `append_BNG2_string` streaming helpers used by `Node` and `PatternGraph` with C++17 `std::to_chars`.
   - Replaced `std::map<Node*, int> node_index` and per-call `new int[nv]` / `new setword[10*m]` heap allocations in `PatternGraph::find_canonical_order` with in-place temporary vertex indices (after `Node::less` sorting) and stack buffers (`<= 128` vertices) with vector fallback, plus O(N) direct placement by canonical index in `PatternGraph::get_label`.
   - Cumulative interleaved gain (Opt 1–3) vs baseline: `e5_gen` **+21.1%**, `e7_gen` **+18.2%**, `egfr_net_gen` **+42.4%**, `fceri_ji_gen` **+43.4%**, `isingspin_energy` **+63.3%**.

4. **`e7874aa1` — `perf(netgen): move-split aggregate graphs, cache rule metadata, and remove ostringstream in RxnList`** (`cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/ast/ReactionRule.cpp`, `cpp/ast/RxnList.cpp`, `tests/cpp/test_network_generator.cpp`)
   - Added `PatternGraph::release_nodes()` and `splitIntoSpeciesGraphsByMove()` so `ReactionRule::buildReaction` transfers `Node*` ownership directly from the consumed `aggregateGraph` into product graphs in exact DFS node order — eliminating the second full deep clone, edge relinking, and teardown of every product graph.
   - Replaced `std::unordered_map<Node*, Node*>` in `cloneGraphIntoTarget` and `aggNodeToComp` with dense-indexed `FlatNodeMap` / `FlatNodeIndexMap` (eliminating per-node hash-table allocations).
   - Cached rule-constant metadata on `ReactionRule::PatternCache` (`baseRateLawStr`, modifier flags, `isPureBondRule`, `deletesWholePattern`, flat 2D `prodMolToReactRef`) and replaced `std::ostringstream` and double reactant/product sorting in `RxnList::add` / `reactionLabel` with direct `std::string` + `std::to_chars` assembly.
   - Added focused regression test in `tests/cpp/test_network_generator.cpp` covering `PatternGraph::release_nodes` ownership transfer and `RxnList::add` deduplication semantics (null-reaction drop, order-independent merging, local/Arrhenius rule-boundary preservation).

### Interleaved A/B/A/B Results (Cumulative vs Stacked Base #1188 `e58690f1`)

| Model | Class | Species / Rxns | Base #1188 (ms) | Candidate (ms) | Speedup | `.net` Parity vs Base* | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 5.19 | 2.47 | **+52.4%** (2.10x) | Byte-EXACT params/rxns/groups | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 20.40 | 6.83 | **+66.5%** (2.99x) | Byte-EXACT params/rxns/groups | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 22.15 | 14.90 | **+32.8%** (1.49x) | Byte-EXACT params/rxns/groups | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 293.31 | 121.26 | **+58.7%** (2.42x) | Byte-EXACT params/rxns/groups | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 220.29 | 89.13 | **+59.5%** (2.47x) | Byte-EXACT params/rxns/groups | N/A (Perl error) |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 427.19 | 288.49 | **+32.5%** (1.48x) | Byte-EXACT params/rxns/groups | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 1,441.71 | 998.35 | **+30.8%** (1.44x) | Byte-EXACT params/rxns/groups | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 7,767.76 | 5,262.43 | **+32.3%** (1.48x) | Byte-EXACT params/rxns/groups | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 279.84 | 127.40 | **+54.5%** (2.20x) | Byte-EXACT params/rxns/groups | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 119.75 | 35.29 | **+70.5%** (3.39x) | Byte-EXACT params/rxns/groups | MATCH (64/480) |

\* Across all 10 models, `parameters`, `reactions`, and `groups` sections are byte-identical to baseline and every species index maps to the identical species; only equivalent bond numbering on symmetric multi-copy species reflects true Nauty canonical vertex indices instead of indices clobbered by `UllmannSGIso`.

### Verification Summary
- **C++ CTest**: `949/949` passed (100%, 0 failures, 19.59s, including new `UllmannSGIso` canonical index preservation, `find_first_map`, `pb > 64` multi-word bitset, `PatternGraph::release_nodes`, and `RxnList::add` tests).
- **Python full `tests/python`**: `5,482` passed, `28` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—reproduced identically on unmodified baseline `#1188`).
- **Oracle & `.net` parity**: `10/10` models have byte-identical `parameters`, `reactions`, and `groups` sections vs baseline; `7/7` compatible models match `BNG2.pl` species and reaction counts exactly.
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- **Single-component node-order bypass in `splitIntoSpeciesGraphsByMove`**: Bypassing DFS ordering on single-component products avoided a tiny pointer-vector copy, but changed `Gb` node iteration order on symmetric lattice models (`isingspin_localfcn`, `isingspin_energy`), permuting species discovery order and local-rate parameter numbering. Rejected in favor of preserving exact DFS node order while still transferring `Node*` ownership with zero node/state clones or edge relinking.
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` — multi-molecule complex incremental matching, dependency graph propagation, and Metal GPU kernels) so both surfaces remain balanced.

---

## 2026-12-18 (Pass 2) — Network-Free `NFnext` Pass (4 Optimizations, Stacked on #1193)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-18-2`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-18` (`#1193`, `8e1b5a1e`)
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline and candidate worktrees
- **Methodology**: Per-model warmup (plus short in-process warmup to exclude one-time static initialization) followed by 5-rep interleaved A/B/A/B timing (alternating order per rep, isolated subprocess per run), measuring pure `cpp.simulate_nfnext` wall time across 12 diverse model classes, plus deterministic self-reproducibility checks and 32-seed ensemble Welch z-score parity against unmodified baseline `#1193` and independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`7bf167d8` — `perf(nfnext): incremental complex IDs, O(1) cycle tracking, and expanded incremental rule eligibility`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Maintained exact per-component minimum-slot `complex_id_` incrementally across `create`, `destroy`, `bind`, and `unbind` (O(1) for monomers, dimers, and leaf unbinds; local-component-only BFS on merges/splits), making `complexId()`, `complexIdAtSlot()`, and `sameComplex()` O(1) without global `topology_version_` cache invalidation.
   - Maintained exact graph `cyclomatic_number_` (`E - V + C`) incrementally with zero extra BFS, making `hasNoCycles()`, `hasCycleInCurrentState()`, and acyclic `stillConnectedWithoutBond()` O(1).
   - Expanded `RuleIncPlan` eligibility to handle static creation `product_molecularity` (newly created unbound molecules guaranteed `DifferentComplex`), single-compartment models (`test_comp_XML` `TwoNodeIndep` and single-reactant `SimpleBond` with precomputed constant `extraVolumeFactor`), and dynamic acyclic `SimpleBond` unbinding even when `modelCanFormCycle` is true.
   - Added a 400-step randomized C++ equivalence test in `test_nfnext.cpp` verifying `complexId`, `sameComplex`, `cyclomaticNumber`, `hasNoCycles`, and `stillConnectedWithoutBond` against brute-force BFS (including cycles, self-bonds, and multi-bonds).
   - Individual interleaved gain vs `#1193`: `test_comp_XML` **+74.1% (3.86x)** (including cold init), **bit-exact**.

2. **`408eb47b` — `perf(nfnext): add incremental ConnectedPatternList and TwoCompIndep fast paths`** (`cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Added `ConnectedPatternList` to `IncrementalRuleIndex` for arbitrary connected patterns (`k >= 2` nodes), using per-slot intrusive occurrence linked lists for O(k) swap-remove invalidation on dirty slots and bounded-radius (`diameter`) local BFS + molecule-type-count prefiltering for local rediscovery, with full support for duplicate-site relevant-site deduplication and context-node `RelKey` deduplication.
   - Added `RuleIncPlan::Kind::ConnectedPattern` (including acyclic single-bond cut-edge `product_molecularity` rules like `tlbr` unbinding and `egfr_net` multi-node dissociation) and `RuleIncPlan::Kind::TwoCompIndep` (eliminating O(N1 * N2) Cartesian product enumeration on 2-component multi-node rules such as `egfr.Shc + Grb2.Sos` and `egfr + Shc.Grb2.Sos`), plus zero-cost sharing with connected `Molecules` observables.
   - Added a 300-step randomized C++ equivalence fuzz test in `test_nfnext.cpp` verifying `ConnectedPatternList` against brute-force `GenericMatcher::enumerate` across a 3-node chain, a TLBR-style dup-site multi-mentioned bond, and a 3-node context-node deduplicated pattern.

3. **`110043c9` — `perf(nfnext): add zero-alloc compiled spanning-tree matcher to ConnectedPatternList`** (`cpp/nfnext/include/nfnext/incremental_index.hpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Precompiled a spanning-tree DFS plan (`order`, `parent_depth`, `parent_site`, `child_site`, `back_edges`, and `same_name_masks`) inside `ConnectedPatternList::registerConnectedPattern`, eliminating per-event `validatePatternOnly`, `buildNodeSiteSpec`, `unordered_map`/`unordered_set` allocations, and rejected `Embedding` allocations inside `syncConnectedList`.
   - Extended the 300-step randomized fuzz test in `test_nfnext.cpp` with a cyclic 3-node triangle pattern to exercise `back_edges`.
   - Additional speedup over Commit 2 on `fceri_ji`: **180.22 ms -> 56.67 ms (3.18x)** (including cold init).

4. **`8f38b0e4` — `perf(nfnext): add O(1) local-observable matching, SingleNodePerMatch, and inline Arrhenius accessors`** (`cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Added O(1) direct molecule-scoped and zero-alloc complex-scoped fast paths in `evaluateObservableLocally` for non-dup 1-node and 2-node 1-bond observable terms (skipping `state.complexMembers` BFS altogether when all bindings are fast molecule-scoped, and caching `complexMembers` per anchor otherwise).
   - Added `RuleIncPlan::Kind::SingleNodePerMatch` for 1-node non-dup local-function and runtime-Arrhenius rules, precomputed `localObsEnvNames` and `typesById` outside the event loop, and replaced checked out-of-line `state.*` calls in `evaluateRuntimeArrheniusRate` with inline unchecked slot accessors.
   - Added focused regression test `executesFastLocalFunctionAndArrheniusSingleNodePaths()` in `test_bng_lowering_bridge.cpp`.

### Interleaved A/B/A/B Results (Cumulative vs Stacked Base #1193 `8e1b5a1e`)

| Model | Class | Events (B/C) | Base #1193 (ms) | Candidate (ms) | Speedup | Parity vs Base* | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `egfr_net` | Large signaling (18.5k mols) | 558 / 558 | 2,242.20 | 4.29 | **+99.8%** (522.12x) | BIT-EXACT (`max\|z\|=0.00`) | MATCH (`max\|z\|=2.07`, t=5.0) |
| `tlbr_gen` | Polyvalent / dup-sites (gen) | 1,190 / 1,190 | 314.59 | 3.36 | **+98.9%** (93.53x) | Dist. eq. (`max\|z\|=0.67`) | MATCH (`max\|z\|=1.71`) |
| `tlbr` | Polyvalent / dup-sites | 810 / 810 | 182.89 | 2.46 | **+98.7%** (74.26x) | BIT-EXACT | MATCH (`max\|z\|=1.44`) |
| `test_comp_XML` | Compartmental | 4,579 / 4,579 | 69.61 | 1.11 | **+98.4%** (62.51x) | BIT-EXACT | MATCH (no obs) |
| `fceri_ji` | Large signaling complexes | 49,956 / 41,121* | 1,295.91 | 33.15 | **+97.4%** (39.10x) | Dist. eq. (`max\|z\|=2.01`) | MATCH (`max\|z\|=1.45`) |
| `isingspin_localfcn` | Local functions (3x3 torus) | 2,093 / 2,093 | 124.48 | 4.16 | **+96.7%** (29.89x) | BIT-EXACT | N/A (local fcn) |
| `isingspin_energy` | Energy / Arrhenius (3x3 torus) | 20,617 / 20,619* | 102.23 | 78.56 | **+23.2%** (1.30x) | Dist. eq. (`max\|z\|=1.07`) | N/A (energy) |
| `e4` | Combinatorial multisite | 46,891 / 46,891 | 25.59 | 25.23 | +1.4% (1.01x) | BIT-EXACT | MATCH (`max\|z\|=0.21`) |
| `CaOscillate_Func` | Global functional rates | 27,722 / 27,722 | 11.41 | 11.61 | -1.7% (0.98x) | BIT-EXACT | N/A (NFsim XML) |
| `simple_system` | Small binding/signaling | 59,923 / 59,923 | 16.66 | 16.94 | -1.7% (0.98x) | BIT-EXACT | MATCH (`max\|z\|=1.03`) |
| `PushPull` | Enzymatic signaling | 43,016 / 43,016 | 12.12 | 12.54† | -3.4%† (0.97x) | BIT-EXACT | MATCH (`max\|z\|=0.67`) |
| `clonal_expansion` | Immune synthesis/decay | 800 / 800 | 0.28 | 0.29 | -4.2% (0.01 ms noise) | BIT-EXACT | — |

\* On `fceri_ji`, `tlbr_gen`, and `isingspin_energy`, swap-remove maintenance in `ConnectedPatternList` / `SingleNodePerMatch` stores matching candidates in a permutation of the baseline enumeration order while preserving exact propensities, exact waiting-time/rule-choice distributions, uniform/weight-proportional match sampling, and deterministic self-reproducibility (`12/12` models identical across repeated runs with the same seed). All three match unmodified baseline (`max|z| <= 2.01`, N=32) and compatible models match independent native `NFsim` (`max|z| <= 2.07`, N=32 across all 13 observables of `egfr_net` at `t=5.0`, and `max|z| <= 1.71` across `fceri_ji`, `tlbr_gen`, `tlbr`, `PushPull`, `simple_system`, `e4`).
† Dedicated 7-rep interleaved re-check on `PushPull` measured `11.95 ms` vs `12.02 ms` (`-0.5%`, within sub-millisecond noise).

### Verification Summary
- **C++ CTest**: `1,013/1,013` passed (100%, 0 failures, 2.29s, including new 400-step incremental `complexId`/`cyclomaticNumber` fuzz test, 300-step `ConnectedPatternList` + cyclic triangle fuzz test, and `executesFastLocalFunctionAndArrheniusSingleNodePaths`).
- **Python NFnext suites** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_audit_loop3_nfnext_gpu.py`, `test_audit_wave2_nfnext.py`, `test_audit_r3_nf.py`, `test_h_r{1,2,3}_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`, `tests/validation/test_nfnext_boundary.py`): `239/239` passed (100%, 0 failures).
- **Oracle & stochastic parity**: `12/12` deterministic self-reproducibility; `9/12` bit-exact single-seed parity vs baseline; `4/4` 32-seed baseline parity (`max|z| <= 2.01`); `7/7` compatible models match independent native `NFsim` (`max|z| <= 2.07`, N=32).
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- None rejected on this pass.
- **Next alternating focus**: **Network Generation** (`cpp/engine/`, `cpp/ast/`, `cpp/core/` — e.g. `NetworkGenerator` symmetry/dedup and large combinatorial networks `e6`/`e7`) or **Metal GPU `NFnext`** (`cpp/engine/gpu/NfnextMetalBackend.mm` graph-kernel throughput), alternating to keep both surfaces balanced.


---

## 2026-12-19 — Network Generation & Pattern Matching Pass (4 Optimizations, Stacked on #1199)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-19`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-18-2` (`#1199`, `31d3f20e`)
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS 27.2.1)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#1199`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `isingspin_localfcn`, `isingspin_energy`), followed by per-model warmup (1 run each) and interleaved A/B/B/A timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`), checking byte-exact `.net` parity against unmodified baseline `#1199`, and verifying species/reaction counts against independent `BNG2.pl`.

### Accepted Optimizations

1. **`495fa62e` — `perf(core): reusable Ullmann matcher, O(1) active Gb adjacency, and dirty-row singleton refinement`** (`cpp/core/BNGcore.hpp`, `cpp/core/Map.cpp`, `cpp/core/Ullmann.hpp`, `cpp/core/Ullmann.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Added `noexcept` move constructor and move assignment to `BNGcore::Map` and direct `PatternGraph::node_vector()` access (eliminating redundant `rowOrder`/`gb_nodes` copies and `List::push_back` deep `Map::clone()` copies in `find_maps`).
   - Made `UllmannSGIso` reusable across target species via `reset_target()`, `constrain_node()`, and zero-`Map`-allocation `for_each_match()`, precomputing pattern metadata once and replacing per-call `std::vector` type caches with a stack buffer.
   - Replaced `NodeIndexLookup` sort/binary-search in `build_gb_adjacency()` with a read-only, thread-safe O(1) canonical-index lookup (`canon_to_b`) restricted to `active_b_words` (the union of rows in `M_bits`), cutting `build_gb_adjacency` CPU samples by ~8x.
   - Replaced full-matrix fixed-point sweeps in `refine_M_1w()` and `refine_M_mw()` with AC-3 dirty-row worklists and O(nWords) singleton-neighbor bitwise-AND pruning.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering target reuse across `>64` and `<=64` node graphs, `constrain_node`, `for_each_match`, and `Map` move semantics.
   - Individual interleaved gain vs `#1199`: **+12.6% to +15.2%** on `e5_gen`, `e6_gen`, `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `isingspin_localfcn`, **10/10 Byte-EXACT**.

2. **`6cdd736c` — `perf(netgen,core): reuse UllmannSGIso across species, anchor scoped matching, and add 1-match dedup fast path`** (`cpp/core/PatternMatching.cpp`, `cpp/core/IdentityContract.cpp`, `cpp/ast/ReactionRule.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Pinned `firstPatternMolecule` to `scopedMolecule` via `constrain_node()` in `countPatternMatchesForScopedMoleculeImpl` and switched `PatternMatching` and `IdentityContract::sameMoleculeGraph` to zero-`Map` `for_each_match` (with stack-backed `indexCorrespondenceIsWitness`).
   - Hoisted a single reusable `UllmannSGIso` across all candidate species in `ReactionRule::findEmbeddingsForSpecies`, cached `ReactantMatchPlan` (pre-filter specs, bond-cardinality checks, reaction-center rows, and `DeleteBond` pair specs) on `PatternCache`, replaced `std::ostringstream` with `std::to_chars`, and added a 1-match fast path that avoids signature construction and hash-table lookups for single-match species while materializing `BNGcore::Map` only for retained unique embeddings.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` for anchored `countPatternMatchesForScopedMolecule` and wildcard-bond deduplication.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `#1199`: `isingspin_localfcn` **+47.6% (1.91x)**, `e5_gen` **+42.4% (1.73x)**, `e6_gen` **+39.0% (1.64x)**, `e7_gen` **+37.3% (1.59x)**, `egfr_net_gen`/`fceri_ji_gen` **+27.0%–+27.6%**, **10/10 Byte-EXACT**.

3. **`df04c12e` — `perf(core): inline NodeType/StateType hash fast paths and fast LabelState/build_M0 matching`** (`cpp/core/BNGcore.hpp`, `cpp/core/NodeType.cpp`, `cpp/core/State.cpp`, `cpp/core/Ullmann.hpp`, `cpp/core/Ullmann.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Cached 64-bit FNV-1a type hashes on `NodeType` (respecting cross-TU static-init safety for `BondType`) and `StateType`, inlining `NodeType::operator==` so unequal types reject in a single integer compare without cross-TU calls or `memcmp`.
   - Cached `LabelState::is_wildcard_` and added `LabelState::equals_same_type()` with a 1-byte direct compare fast path, plus preclassified trivial (`NullState`/wildcard) and concrete `LabelState` rows in `UllmannBase::build_ga_metadata()` to skip virtual `matches_without_type_check()` dispatch inside `build_M0()`.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering `NodeType` hash equality across distinct instances and parent types, and `LabelState` wildcard/1-char/multi-char transitions.
   - Cumulative interleaved gain (Opt 1–3) vs `#1199`: `e5_gen`/`e6_gen`/`e7_gen` **+46.5%–+47.0% (1.87x–1.89x)**, `isingspin_localfcn` **+50.7% (2.03x)**, `egfr_net_gen`/`fceri_ji_gen` **+33.6%–+34.1%**, **10/10 Byte-EXACT**.

4. **`d7669a93` — `perf(core,netgen): zero-alloc BNG2 serialization, pre-reserved cloned edges, stack RxnList dedup, and fast pre-filter`** (`cpp/core/BNGcore.hpp`, `cpp/core/Node.cpp`, `cpp/core/PatternGraph.cpp`, `cpp/ast/SpeciesGraph.hpp`, `cpp/ast/SpeciesGraph.cpp`, `cpp/ast/SpeciesList.hpp`, `cpp/ast/SpeciesList.cpp`, `cpp/ast/RxnList.cpp`, `cpp/ast/ReactionRule.cpp`, `tests/cpp/test_network_generator.cpp`)
   - Stack-allocated root-molecule arrays (`<=16`) in `PatternGraph::buildBNG2String`, skipped component-sort cache allocations when all root molecules have distinct types, streamed compartment suffixes directly in `get_BNG2_string_with_compartments()` without allocating a temporary `molComps` vector, and stack-allocated child sort buffers (`<=16`) in `Node::append_BNG2_string`.
   - Pre-reserved cloned node edge vectors (`Node::reserve_edges`) in `cloneGraphIntoTarget`, removed `get_BNG2_string()` allocation in `findAttachedUnboundBondNode`, added `SpeciesList::addAfterExactMiss` and `PatternGraph::get_label_ref` / `SpeciesGraph::canonicalLabelRef` to eliminate redundant exact-key hashes and product canonical-label copies, stack-sorted reactant/product index lists (`<=8`) in `RxnList::add` and `reactionLabel`, and upgraded `findEmbeddingsForSpecies`'s pre-filter to inline `LabelState` comparison with early exit.
   - Added focused regression tests in `tests/cpp/test_network_generator.cpp` covering `RxnList::add` `>8`-species heap fallback, `PatternGraph::get_label_ref`, `get_BNG2_string_with_compartments`, and `SpeciesList::addAfterExactMiss`.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base #1199 `31d3f20e`)

| Model | Class | Species / Rxns | Base #1199 (ms) | Candidate (ms) | Speedup | `.net` Parity vs Base | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 0.95 | 0.81 | **+15.4%** (1.18x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 3.39 | 2.76 | **+18.6%** (1.23x) | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 6.56 | 4.77 | **+27.3%** (1.38x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 60.66 | 37.31 | **+38.5%** (1.63x) | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 43.58 | 26.89 | **+38.3%** (1.62x) | Byte-EXACT | N/A (Perl error)* |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 88.86 | 42.90 | **+51.7%** (2.07x) | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 485.95 | 230.06 | **+52.7%** (2.11x) | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 2,599.71 | 1,266.69 | **+51.3%** (2.05x) | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 48.82 | 23.35 | **+52.2%** (2.09x) | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 16.57 | 14.13 | **+14.7%** (1.17x) | Byte-EXACT | MATCH (64/480) |

\* `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate output is byte-identical to BNG3 baseline `#1199`.

### Verification Summary
- **C++ CTest**: `1,016/1,016` passed (100%, 0 failures, 13.15s, including new `UllmannSGIso` reuse/anchor/move, anchored `PatternMatching`, `NodeType`/`LabelState` hash/comparison, `RxnList` `>8`-species fallback, and `SpeciesList::addAfterExactMiss` tests).
- **Python full `tests/python`**: `6,222` passed, `28` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—reproduced identically on unmodified baseline `#1199`).
- **Oracle & `.net` parity**: `10/10` models are byte-identical to baseline `#1199`; `7/7` compatible models match independent `BNG2.pl` species and reaction counts exactly.
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- None rejected on this pass.
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` and Metal GPU `cpp/engine/gpu/NfnextMetalBackend.mm`) so both surfaces remain balanced.

---

## 2026-12-20 — Network Generation & Core Pattern Matching Pass (4 Optimizations, Stacked on #1213)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-20`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-19-clean` (`#1213`, `82a3b214`)
- **Deduplication note**: Open PR `#1212` (`perf/nfnext-evolve-combo-2026-12-20`) already carries the combined `NFnext` CPU and Metal GPU optimizations onto `main`; this pass targets strictly non-overlapping Network Generation and `cpp/core/` surfaces stacked cleanly on `#1213`.
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS 27.2.1)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#1213`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `isingspin_localfcn`, `isingspin_energy`), followed by per-model warmup (1 run each) and interleaved A/B/B/A timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`), checking byte-exact `.net` parity against unmodified baseline `#1213`, and verifying species/reaction counts against independent `BNG2.pl`.

### Accepted Optimizations

1. **`7b2dc712` — `perf(core,netgen): add lazy PatternGraph::MatchIndex for O(bucket) matching and pre-filter`** (`cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/core/Ullmann.hpp`, `cpp/core/Ullmann.cpp`, `cpp/ast/ReactionRule.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Added a lazy, lock-free thread-safe `PatternGraphMatchIndex` (`std::atomic` acquire/release publication, invalidated on every `PatternGraph` structural mutation and preserved across moves) that buckets target graph nodes by `NodeType::type_hash()` in deterministic `b_idx` order (recording `in_deg`, `out_deg`, and molecule count) and caches single-buffer contiguous bitset adjacency (`AdjBits`) on first refinement.
   - Replaced `O(pa * pb)` full-graph scans in `UllmannSGIso::build_M0()` and per-call `build_gb_adjacency()` with `O(bucket)` lookups and cached `Gb` bitset adjacency, and replaced `O(|target|)` node scans in `ReactionRule::findEmbeddingsForSpecies()` pre-filtering with `O(requirements)` bucket lookups.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering `PatternGraphMatchIndex` invalidation across `add_node`/`add_edge`/`delete_edge` mutations and move semantics.
   - Individual interleaved gain vs `#1213`: **+5.0% to +20.8%** across `e7_gen`, `e6_gen`, `e5_gen`, `egfr_net_gen`, `Motivating_cBNGL`, `blbr_gen`, `isingspin_localfcn`, `isingspin_energy`, **10/10 Byte-EXACT**.

2. **`f1991bef` — `perf(core): compact 24-byte SmallNodeVector edges and inline/shared Node State storage`** (`cpp/core/BNGcore.hpp`, `cpp/core/Node.cpp`, `cpp/core/PatternGraph.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Replaced `std::vector<Node*>` in `BNGcore::Node::edges_in` and `edges_out` with a 24-byte union `SmallNodeVector` (`kInlineCap = 2`, same `sizeof` as `std::vector`), eliminating heap allocations for 100% of `edges_in` and ~95% of `edges_out` while spilling cleanly to heap for higher-degree molecules.
   - Eliminated per-node heap `State` allocations in `BNGcore::Node` by sharing static `NullState`/`BOUND_STATE`/`UNBOUND_STATE` instances and placement-constructing exact `LabelState` values in an inline buffer (`inline_label_buf_`), cutting per-node allocations during `cloneGraphIntoTarget`/`~PatternGraph` by ~4x.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering inline `LabelState` lifecycle, shared `BondState` isolation, and `SmallNodeVector` heap spill (`>2` in-edges and `>8` out-edges) with swap-remove deletion.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `#1213`: **+7.7% to +21.5%** across all 10 models, **10/10 Byte-EXACT**.

3. **`d2c2baa0` — `perf(ast,core): skip redundant fingerprint and Ullmann dedup for Nauty-complete species`** (`cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/ast/SpeciesList.hpp`, `cpp/ast/SpeciesList.cpp`, `cpp/ast/ReactionRule.cpp`, `tests/cpp/test_network_generator.cpp`)
   - Added `PatternGraph::has_nauty_complete_label()` (true when `rawString_` is empty and no edge connects two nodes of the same strict `NodeType` color class, which holds for all BioNetGen species graphs because Molecule -> Component -> Bond strictly descends in type).
   - Skipped `computeFingerprint()`, `indicesByFingerprint_` insertions, and false-positive `UllmannSGIso` comparisons against fingerprint-colliding non-isomorphic species in `SpeciesList::addChecked()` when all species have Nauty-complete canonical labels (with lazy backfill of `indicesByFingerprint_` if any raw-string or same-type-edge species arrives), and switched to zero-copy `canonicalLabelRef()`.
   - Added focused regression test in `tests/cpp/test_network_generator.cpp` covering `has_nauty_complete_label()`, `rawString_` override, and lazy fingerprint backfill on a same-type-edge graph.
   - Cumulative interleaved gain (Opt 1–3) vs `#1213`: `isingspin_localfcn` **+35.0% (1.54x)**, `isingspin_energy` **+33.8% (1.51x)**, `egfr_net_gen` **+17.8% (1.22x)**, `e5_gen` **+17.0% (1.20x)**, **10/10 Byte-EXACT**.

4. **`72e97f72` — `perf(core,netgen): unify BNGcore type/state singletons across TUs for O(1) pointer identity`** (`cpp/core/BNGcore.hpp`, `cpp/core/NodeType.cpp`, `cpp/core/Ullmann.cpp`, `cpp/ast/ReactionRule.cpp`, `cpp/core/PatternGraph.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Replaced header-scope `static` definitions of `BOND_NODE_TYPE`, `BOND_STATE_TYPE`, `NULL_STATE_TYPE`, `BOUND_STATE`, `UNBOUND_STATE`, and ancestor `NodeType`/`StateType` constants in `BNGcore.hpp` (which previously instantiated distinct copies per translation unit, defeating cross-TU pointer-identity fast paths and forcing `NodeType::equals_slow`, `matches_without_type_check`, `LabelState::operator==`, and `memcmp` on every bond comparison) with `extern` declarations defined once in strict dependency order in `cpp/core/NodeType.cpp`.
   - Removed the unused non-const `Node::get_state()` overload (preventing accidental copy-on-write clones on read-only accesses through non-const `Node*` pointers) and added pointer-identity state fast paths in `UllmannSGIso::build_M0()` and `ReactionRule::findEmbeddingsForSpecies()`.
   - Added cross-TU singleton-address assertions in `tests/cpp/test_ullmann.cpp`.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base #1213 `82a3b214`)

| Model | Class | Species / Rxns | Base #1213 (ms) | Candidate (ms) | Speedup vs #1213 | `.net` Parity vs Base | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 0.78 | 0.64 | **+18.0%** (1.22x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 2.80 | 2.12 | **+24.3%** (1.32x) | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 4.79 | 3.77 | **+21.2%** (1.27x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 37.52 | 27.82 | **+25.9%** (1.35x) | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 27.35 | 20.57 | **+24.8%** (1.33x) | Byte-EXACT | N/A (Perl error)* |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 43.16 | 32.50 | **+24.7%** (1.33x) | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 235.25 | 178.63 | **+24.1%** (1.32x) | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 1,318.59 | 1,044.96 | **+20.8%** (1.26x) | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 22.66 | 14.23 | **+37.2%** (1.59x) | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 13.62 | 8.38 | **+38.5%** (1.63x) | Byte-EXACT | MATCH (64/480) |

\* `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate output is byte-identical to BNG3 baseline `#1213`.

### Verification Summary
- **C++ CTest**: `1,039/1,039` passed (100%, 0 failures, 12.29s, including new `PatternGraphMatchIndex` mutation/move tests, `SmallNodeVector` spill & inline/shared `State` tests, cross-TU singleton-address tests, and `has_nauty_complete_label` + lazy fingerprint backfill tests).
- **Python full `tests/python`**: `5,896` passed, `32` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—reproduced identically on unmodified baseline `#1213`).
- **Oracle & `.net` parity**: `10/10` models are byte-identical to baseline `#1213`; `7/7` compatible models match independent `BNG2.pl` species and reaction counts exactly.
- **Diff hygiene**: `git diff --check` clean (no Python files modified, zero `dynamic_cast`/`typeid` introduced for `-fno-rtti` compatibility).

### Rejected / Deferred Experiments
- **`SmallNodeVector<8>` for `Node::edges_out`**: Inline storage for 8 out-edges bloated `sizeof(Node)` from 128 B to 240 B (+64 B wasted on 92% of nodes that are bonds or components with `out_degree <= 1`), hurting L2 cache footprint on `e7_gen` (only `+3.2%` vs `+5.0%` after Opt 1). Rejected and replaced with the compact 24-byte union `SmallNodeVector` (`kInlineCap = 2`, same size as `std::vector<Node*>`), which immediately lifted `e7_gen` to `+9.1%` (and `+20.8%` after Opt 4).
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` and Metal GPU `cpp/engine/gpu/NfnextMetalBackend.mm`) once `#1212` lands, so both surfaces stay balanced.

---

## 2026-12-20 (Pass 2) — Network-Free `NFnext` Pass (4 Optimizations, Stacked on #1219)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-20-2`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-20` (`#1219`, `88159ba3`)
- **Deduplication note**: Strictly orthogonal to open PR `#1212` (`perf/nfnext-evolve-combo-2026-12-20`, which covers `TwoCompIndep`, `SingleNodePerMatch`, `FunctionEnvironment`/`FunctionVM` slot indexing, `applyTransformationDirect`, and `NfnextMetalBackend.mm`). This pass targets `stillConnectedWithoutBond`, incremental O(1) `ComplexPairTracker` (`DifferentComplex` & `SameComplex` ring closure), static-unbound `DifferentComplex` pruning, and zero-alloc `ConnectedPatternList`-backed evaluation for multi-node local-function and cyclic `product_molecularity` rules.
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#1219`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `ANx`, `blbr`, `tlbr`, `fceri_ji`, `e4`), followed by per-model warmup and interleaved A/B/B/A timing (5 reps per model, 3 reps on `blbr`, alternating order per rep, isolated subprocess per run), measuring `cpp.simulate_nfnext` wall time across 12 diverse model classes, verifying bit-exact parity vs baseline (`12/12`), 16-seed ensemble parity on `ANx` (`max|z| = 0.00`), and 32-seed Welch z-score parity against independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`8b07ea14` — `perf(nfnext): add 1-hop parallel-bond fast path and bidirectional BFS to stillConnectedWithoutBond`** (`cpp/nfnext/src/generic_state.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Swapped endpoints so `stillConnectedWithoutBond` always starts from the lower-degree particle, added an O(deg) 1-hop parallel-bond fast path (skipping BFS/epoch traffic for doubly bound pairs), and replaced unidirectional BFS with interleaved bidirectional BFS reusing `split_qa_`/`split_qb_` (`O(min(|compA|, |compB|))`).
   - Added focused regression test in `tests/architecture_contracts/nfnext/test_nfnext.cpp` covering leaf bridges, asymmetric-degree parallel bonds, ring vs broken-ring edges, and self-bonds.
   - Individual interleaved gain vs `#1219`: `ANx` **+3.3%**, bit-exact.

2. **`9a08dbb3` — `perf(nfnext): add O(1) incremental ComplexPairTracker, static-unbound pruning, and TwoNodeSameComplex`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Added opt-in epoch-deduplicated `complex_moved_slots_` tracking and `complexHead`/`complexNext` accessors on `GenericGraphState`.
   - Added `ComplexPair` incremental tracking (`sum_{bound cid} cnt0[cid] * cnt1[cid]` and active-complex list for exact uniform `sampleComplexPair`) to `IncrementalRuleIndex`, turning `computeTwoNodeIncCount` (`DifferentComplex`) and the new `TwoNodeSameComplex` plan (ring closure, e.g. `blbr`'s `R(r).L(l) -> R(r!1).L(l!1)`) into O(1) lookups.
   - Reused `siteCanBeBound` via `nodeCanEverBeBound()` to statically prove when a reactant pattern can never be bound (e.g. `E(s)`, `K(s)`, `L(r,r,r)`), eliding `DifferentComplex` complex-tracking and `boundParticles()` overhead completely on monomer-binding models (`e4`, `PushPull`).
   - Added a 300-step randomized C++ equivalence fuzz test in `tests/architecture_contracts/nfnext/test_nfnext.cpp` verifying `ComplexPair` counts and `sampleComplexPair` against brute-force `GenericMatcher::enumerate` across dup-site molecules, merges, splits, cycles, and destroys.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `#1219`: `tlbr` **+29.5% (1.42x)**, `e4` **+22.3% (1.29x)**, `tlbr_perf` **+7.9%**, `PushPull` **+4.0%**, bit-exact.

3. **`5f4c0af0` — `perf(nfnext): back general connected fallback rules with incremental ConnectedPatternList`** (`cpp/nfnext/src/from_bng.cpp`)
   - Registered `ruleFallbackConnList` (`ConnectedPatternList`) for general multi-node connected rules that fall outside `RuleIncPlan` (such as multi-node local-function rules in `ANx` and cyclic `product_molecularity` rules in `blbr`), replacing full-state `GenericMatcher::enumerate` scans on every event.
   - Cumulative interleaved gain (Opt 1–3) vs `#1219`: `blbr` **+96.2% (26.07x)**, `ANx` **+59.1% (2.44x)** (`16-seed max|z| = 0.00`).

4. **`b45d3611` — `perf(nfnext): zero-alloc ConnectedPatternList filtering/local-rate evaluation and 2-hop stillConnectedWithoutBond`** (`cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Added a 2-hop degree-2 triangle fast path to `stillConnectedWithoutBond` (avoiding BFS/stamp traffic when a degree-2 bridge molecule like `CheR`/`CheB` binds two adjacent cluster nodes).
   - Extended `satisfiesProductMolecularity`'s single-unbind fast path to handle `SameComplex` (ring opening in `blbr`) alongside `DifferentComplex`.
   - Cached `lastComplexAnchor` in per-match local-observable evaluation (avoiding 9x redundant `state.complexMembers` walks per match on `ANx`'s `pOn(x)`).
   - Added a zero-allocation `ConnectedPatternList` evaluation and single-embedding sampling path for connected fallback rules with local functions and/or single-unbind `product_molecularity`, eliminating per-match `Embedding` heap allocations across all unchosen matches.
   - Added focused C++ regression tests for the 2-hop degree-2 triangle fast path (`test_nfnext.cpp`) and end-to-end connected local-function + cyclic `SameComplex` ring closure/opening (`executesConnectedLocalFunctionAndCyclicSameComplexUnbind` in `test_bng_lowering_bridge.cpp`).

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base #1219 `88159ba3`)

| Model | Class | Events (B/C) | Base #1219 (ms) | Candidate (ms) | Speedup vs #1219 | Parity vs Base | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `blbr` | Polyvalent ring-closure (600k mols, `t=5e-10`) | 175 / 175 | 1,663.14 | 56.38 | **+96.6%** (29.50x) | BIT-EXACT | — |
| `ANx` | Chemotaxis cluster + local fcns | 2,000 / 2,000 | 228.70 | 21.16 | **+90.7%** (10.81x) | BIT-EXACT (`max\|z\|=0.00`, N=16) | — |
| `tlbr` | Polyvalent / dup-sites | 6,710 / 6,710 | 11.32 | 7.82 | **+31.0%** (1.45x) | BIT-EXACT | MATCH (`max\|z\|=1.58`) |
| `e4` | Combinatorial multisite | 94,184 / 94,184 | 19.21 | 14.86 | **+22.7%** (1.29x) | BIT-EXACT | MATCH (`max\|z\|=0.83`) |
| `PushPull` | Enzymatic signaling | 88,146 / 88,146 | 10.13 | 9.41 | **+7.1%** (1.08x) | BIT-EXACT | MATCH (`max\|z\|=0.58`) |
| `tlbr_perf` | Polyvalent / dup-sites (perf) | 548 / 548 | 1.97 | 1.83 | **+6.9%** (1.07x) | BIT-EXACT | — |
| `simple_system` | Small binding/signaling | 60,952 / 60,952 | 7.45 | 7.32 | +1.8% (1.02x) | BIT-EXACT | MATCH (`max\|z\|=1.03`) |
| `isingspin_localfcn` | Local functions (3x3 torus) | 45 / 45 | 0.59 | 0.58 | +1.6% (1.02x) | BIT-EXACT | — |
| `isingspin_energy` | Energy / Arrhenius (3x3 torus) | 1,055 / 1,055 | 1.63 | 1.65 | -1.1% (0.99x) | BIT-EXACT | — |
| `fceri_ji` | Large signaling complexes | 107,752 / 107,752 | 23.92 | 24.32 | -1.6% (0.98x) | BIT-EXACT | MATCH (`max\|z\|=1.44`) |
| `ANx_noAct` | Chemotaxis cluster (no local fcn) | 10,890 / 10,890 | 2.81 | 2.86 | -1.8% (0.98x) | BIT-EXACT | — |
| `clonal_expansion` | Immune synthesis/decay | 800 / 800 | 0.27 | 0.30 | -8.3% (0.03 ms noise) | BIT-EXACT | — |

### Verification Summary
- **C++ CTest**: `1,039/1,039` passed (100%, 0 failures, 13.06s, including new `stillConnectedWithoutBond` 1-hop/2-hop/bidirectional tests, 300-step randomized `ComplexPair` equivalence fuzz test, and `executesConnectedLocalFunctionAndCyclicSameComplexUnbind`).
- **Python NFnext suites** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_audit_loop3_nfnext_gpu.py`, `test_audit_wave2_nfnext.py`, `test_h_r{1,2,3}_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`, `tests/validation/test_nfnext_boundary.py`): `232/232` passed (100%, 0 failures, 22.13s).
- **Oracle & stochastic parity**: `12/12` bit-exact single-seed parity vs `#1219`; `16/16` seeds on `ANx` (`max|z| = 0.00`); `5/5` compatible models match independent native `NFsim` across 32 seeds (`max|z| <= 1.58`).
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- **Eager `ComplexPair` registration without static-unbound pruning**: Initial Opt 2 prototype activated `complex_tracking_` on monomer-binding models (`e4`, `PushPull`, `simple_system`), causing -13% to -22% regressions because baseline never activated `complex_tracking_` when `b0.empty() || b1.empty()`. Fixed by reusing `siteCanBeBound` (`nodeCanEverBeBound()`) to statically elide `DifferentComplex` when either reactant cannot be bound, turning `e4` from -22.1% into **+22.7%** and `PushPull` from -13.1% into **+7.1%**.
- **Next alternating focus**: **Network Generation** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`) to keep both surfaces balanced.

---

## 2026-12-21 — Network Generation & Core Pattern Matching Pass (4 Optimizations, Stacked on #1222)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-21`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-20-2` (`#1222`, `ea9c5aec`)
- **Deduplication note**: Strictly orthogonal to open PR `#1223` (`perf/evolve-2026-12-20`, which covers `cpp/engine/` and `cpp/io/NetWriter.cpp`) and `#1212` (`perf/nfnext-evolve-combo-2026-12-20`). This pass targets `cpp/core/` and `cpp/ast/` (`Node`, `State`, `PatternGraph`, `Ullmann`, `PatternMatching`, `ReactionRule`, `Rxn`, `RxnList`).
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#1222`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `e7_gen`, `egfr_net_gen`, `isingspin_localfcn`, `isingspin_energy`, `blbr_gen`), followed by per-model warmup (1 run each) and interleaved A/B/B/A timing (5 reps per model, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`), checking byte-exact `.net` parity against unmodified baseline `#1222`, and verifying species/reaction counts against independent `BNG2.pl`.

### Accepted Optimizations

1. **`494f8d71` — `perf(core): fast strict node/state comparison, stack canonicalization, and reusable Nauty buffers`** (`cpp/core/BNGcore.hpp`, `cpp/core/State.cpp`, `cpp/core/Node.cpp`, `cpp/core/PatternGraph.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Unified duplicated `compareNodeTypesStrict`/`compareStatesStrict` into shared inline helpers in `BNGcore.hpp` with 1-byte first-character early exit (`compare_strings_fast`), pointer-identity fast path in `compare_states_strict` (eliminating double virtual `State::less` + `memcmp` on singleton `NullState`/`BOUND_STATE`/`UNBOUND_STATE`), and direct same-type `LabelState`/`BondState` comparison.
   - Added `Node::less_ignoring_index` and stack-backed `node_vec`/`edge_vec` + `sg` sparse-graph buffers (`<=128` nodes, `<=512` edges) and a persistent mutex-protected Nauty `cg` output buffer in `PatternGraph::find_canonical_order` / `build_canonical_label`, eliminating 6 `malloc`/`free` pairs per canonicalization and the discarded `std::string` copy in `get_label_ref()`.
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering strict compare helpers and repeated stack + `>128`-node heap Nauty canonicalization.
   - Individual interleaved gain vs `#1222`: `isingspin_energy` **+26.4% (1.36x)**, `isingspin_localfcn` **+11.8%**, `e7_gen` **+6.9%**, `tlbr_gen` **+5.0%**, `fceri_ji_gen` **+4.1%**, **10/10 Byte-EXACT**.

2. **`79cd1aca` — `perf(core,netgen): cache NodeType in MatchIndex, register-only build_M0, and epoch-stamped findEmbeddings`** (`cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/core/Ullmann.cpp`, `cpp/ast/ReactionRule.cpp`)
   - Cached immutable `const NodeType* type` on `PatternGraphMatchIndex::NodeEntry` and `uniform_type` on `TypeBucket`, allowing `ReactionRule::findEmbeddingsForSpecies` molecule-count pre-filtering to skip inner bucket loops on uniform buckets and eliminating per-entry `Node::get_type()` dereferences in `build_M0()` and stateful-component pre-filtering.
   - Added register-only single-word (`nWords == 1`) `build_M0()` row assembly (skipping `std::memset` and hoisting `match_kind` + `uniform_same_type` + `BOUND_STATE`/`UNBOUND_STATE` fast paths outside the inner bucket loop).
   - Replaced per-call `std::vector<unsigned char> alreadySearched(speciesList.size(), 0)` with a reusable epoch-stamped array on `ExecutionState::Impl` and skipped copying/sorting `candidateSpecies` when already sorted.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `#1222`: `Motivating_cBNGL` **+7.8%**, `e5_gen` **+6.8%**, `fceri_ji_gen` **+6.3%**, `egfr_net_gen` **+5.6%**, `isingspin_localfcn` **+15.6%**, **10/10 Byte-EXACT**.

3. **`38ca1c27` — `perf(core): cache reusable UllmannSGIso and PatternSpec per PatternGraph in PatternMatching`** (`cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/core/PatternMatching.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Added an ABA-free globally monotonic `PatternGraph::structure_version()` bumped on construction and every mutation (`add_node`, `delete_node`, `add_edge`, `delete_edge`, `set_node_state`, `release_nodes`, move).
   - Added a 16-entry `thread_local` cache of `(CompiledPatternSpec, UllmannSGIso)` in `PatternMatching.cpp` keyed by `(const PatternGraph*, structure_version)`, eliminating per-call `compilePatternSpec`, `build_ga_metadata`, `build_ga_adjacency`, and 17 vector alloc/free pairs in `patternMatchesSpecies`, `countPatternMatches`, and `countPatternMatchesForScopedMoleculeImpl`.
   - Added focused cache-invalidation regression test in `tests/cpp/test_ullmann.cpp`.
   - Cumulative interleaved gain (Opt 1–3) vs `#1222`: `isingspin_localfcn` **+30.5% (1.44x)**, **Byte-EXACT**.

4. **`f932c78e` — `perf(ast): open-addressed FastRxnKey dedup table in RxnList and noexcept Rxn/Expression moves`** (`cpp/ast/Expression.hpp`, `cpp/ast/Rxn.hpp`, `cpp/ast/RxnList.hpp`, `cpp/ast/RxnList.cpp`, `tests/cpp/test_network_generator.cpp`)
   - Added a compact open-addressed hash table in `RxnList` for standard reactions (`<=2` reactants, `<=2` products, no delay expression, no rule-origin signature boundary — strictly disjoint from `indexBySignature_`), eliminating per-reaction heap-allocated signature strings and `std::unordered_map` node allocations.
   - Explicitly defaulted `noexcept` move constructors/assignments on `Expression` and `Rxn` so `std::vector<Rxn>` moves instead of copying on growth.
   - Added focused regression test in `tests/cpp/test_network_generator.cpp` covering fast-table growth (`100` reactions), reversed-reactant merging, `totalRate`/`absoluteFlux` flag separation, and `>2`-reactant fallback coexistence.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base #1222 `ea9c5aec`)

| Model | Class | Species / Rxns | Base #1222 (ms) | Candidate (ms) | Speedup vs #1222 | `.net` Parity vs Base | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 0.63 | 0.60 | **+4.8%** (1.05x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 2.17 | 2.11 | +2.7% (1.03x) | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 3.74 | 3.60 | **+3.8%** (1.04x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 26.27 | 24.79 | **+5.6%** (1.06x) | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 25.51 | 23.37 | **+8.4%** (1.09x) | Byte-EXACT | N/A (Perl error)* |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 33.30 | 31.59 | **+5.1%** (1.05x) | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 193.81 | 171.97 | **+11.3%** (1.13x) | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 1,044.62 | 969.15 | **+7.2%** (1.08x) | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 15.29 | 9.77 | **+36.1%** (1.56x) | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 8.52 | 6.60 | **+22.5%** (1.29x) | Byte-EXACT | MATCH (64/480) |

\* `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate output is byte-identical to BNG3 baseline `#1222`.

### Verification Summary
- **C++ CTest**: `1,042/1,042` passed (100%, 0 failures, 14.49s, including new strict compare + large-ring Nauty reuse, `PatternGraph::structure_version` cache invalidation, and `RxnList` fast-table growth/dedup tests).
- **Python full `tests/python`**: `5,896` passed, `32` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—reproduced identically on unmodified baseline).
- **Oracle & `.net` parity**: `10/10` models are byte-identical to baseline `#1222`; `7/7` compatible models match independent `BNG2.pl` species and reaction counts exactly.
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- None rejected on this pass.
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` and Metal GPU `cpp/engine/gpu/NfnextMetalBackend.mm`) to keep both surfaces balanced.

---

## 2026-12-21 (Pass 2) — Network-Free `NFnext` CPU & Metal GPU Pass (4 Optimizations)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-21-2`
- **Base**: `main` (`cf9ff62c`; no open `perf/daily-netgen-nfnext-*` PRs)
- **Deduplication note**: Alternates cleanly from Pass 1 (`#1226`, Network Generation & Core Pattern Matching) onto `NFnext` CPU (`cpp/nfnext/`) and Metal GPU (`cpp/engine/gpu/NfnextMetalBackend.mm`). Completely orthogonal to open PRs `#1` (`PythonExportWriter.cpp`) and `#2` (`cpp/host/`, `BNGAstVisitor.cpp`).
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`cf9ff62c`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `fceri_ji`, `e4`, `PushPull`, `ANx`, `blbr`, `tlbr`), followed by per-model warmup (`warmup=1`, `iters=3` per child; `iters=1` on `blbr`) and interleaved A/B/B/A timing (5 reps per model, 3 reps on `blbr`, alternating order per rep, isolated subprocess per arm) across 12 diverse CPU models and 3 Metal GPU graph-mode workloads (`simulate_nfnext_gpu(..., backend="metal", mode="graph")`), verifying bit-exact parity vs baseline (`12/12` CPU + `3/3` Metal GPU) and 32-seed Welch z-score parity against independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`842fdd55` — `perf(nfnext): pre-reserve GenericGraphState/IncrementalRuleIndex and optimize monomer init`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Added `GenericGraphState::reserve()` and `reserveType()`, pre-reserving state arrays and `IncrementalRuleIndex::initialize()` pools for initial seed populations and hoisting the seed `particles` scratch vector out of the per-copy loop (eliminating `memmove`/`madvise` reallocations on 600k-molecule `blbr`).
   - Tracked `total_bound_sites_` for an O(1) monomer-only fast path in `hasCycleInCurrentState()` and sequential `cid` assignment in `ensureComplexTracking()` (avoiding 600k `free_cids_` push/pops and `bfs_stamp_` writes).
   - Added focused regression test in `tests/architecture_contracts/nfnext/test_nfnext.cpp`.
   - Individual interleaved gain vs `main`: `blbr` **+23.8%**, `tlbr_perf` **+9.6%**, `isingspin_energy` **+6.9%**, `tlbr` **+4.5%**, `e4` **+3.2%**, bit-exact.

2. **`be53691a` — `perf(nfnext): cache stillConnectedWithoutBond per complex topology epoch and hoist fallback scratch`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Added per-complex bond-topology epoch tracking to `GenericGraphState`, cached `stillConnectedWithoutBond` results in `ruleFallbackConnList` keyed by `(p1, p2, s1, s2, complexTopoEpoch)`, hoisted `scratchValidW`/`scratchValidCis` out of the event loop, and switched fallback local/global observable environment writes to slot-indexed `setSlot`/`setObservableEnv`.
   - Eliminated `stillConnectedWithoutBond` (previously ~75% of `ANx` samples) and `malloc`/`free` completely from `ANx`'s top hotspots.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `main`: `ANx` **+25.6%**, `blbr` **+17.4%**, bit-exact.

3. **`85d4d6e0` — `perf(nfnext): opt-in packed ComplexEpochs and per-complex local-rate cache in connected fallback`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Packed `{uint32_t topo, uint32_t mut}` into a single opt-in 8-byte `ComplexEpochs` struct (`enableComplexEpochTracking()`), ensuring zero memory or mutation overhead on models that do not use fallback caches (`tlbr`, `fceri_ji`, `e4`, `PushPull`).
   - Added per-complex mutation-epoch local-rate caching for pure local-function connected fallback rules (`!hasExpressionDelays && observableDependencies().empty() && n_nodes <= 3`), skipping redundant `complexMembers` + `evaluateObservableLocally` + `FunctionVM::evaluate` across unchanged complexes, plus an O(1) direct pick path when `!singleUnbindCheck`.
   - Added focused `ComplexEpochs` regression assertions in `tests/architecture_contracts/nfnext/test_nfnext.cpp`.
   - Cumulative interleaved gain (Opt 1–3) vs `main`: `ANx` **+29.4% (1.42x)**, `blbr` **+23.4% (1.31x)**, `tlbr_perf` **+9.3%**, `tlbr` **+8.5%**, `ANx_noAct` **+6.6%**, `simple_system` **+4.8%**, `PushPull` **+4.1%**, bit-exact.

4. **`67e4bcfa` — `perf(nfnext,gpu): cache static rule propensities in thread-private registers in Metal graph kernel`** (`cpp/engine/gpu/NfnextMetalBackend.mm`)
   - Cached per-rule static propensities in a thread-private `float localProps[64]` array when `!hasDynamicRules && params.numRules <= 64u` in `nfnext_graph_batch`, eliminating the second pass of global-memory `mlCounts` reads during reaction selection on every GPU event.
   - Interleaved Metal GPU gain vs `main`: `e4_gpu` (B=64) **+5.1%**, `PushPull_gpu` (B=128) **+3.2%**, `simple_system_gpu` (B=256) **+1.7%**, bit-exact.

### Interleaved A/B/B/A Results (Cumulative vs Base `cf9ff62c`)

#### CPU `simulate_nfnext` (12 Models)

| Model | Class | Events (B/C) | Base `cf9ff62c` (ms) | Candidate (ms) | Speedup vs Base | Parity vs Base | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `ANx` | Chemotaxis cluster + local fcns | 2,000 / 2,000 | 27.57 | 19.47 | **+29.4%** (1.42x) | BIT-EXACT | — |
| `blbr` | Polyvalent ring-closure (600k mols, `t=5e-10`) | 168 / 168 | 65.15 | 49.91 | **+23.4%** (1.31x) | BIT-EXACT | — |
| `tlbr_perf` | Polyvalent / dup-sites (perf) | 522 / 522 | 2.21 | 2.01 | **+9.3%** (1.10x) | BIT-EXACT | — |
| `tlbr` | Polyvalent / dup-sites | 4,170 / 4,170 | 6.32 | 5.78 | **+8.5%** (1.09x) | BIT-EXACT | MATCH (`max\|z\|=0.71`) |
| `ANx_noAct` | Chemotaxis cluster (no local fcn) | 3,012 / 3,012 | 2.45 | 2.29 | **+6.6%** (1.07x) | BIT-EXACT | — |
| `simple_system` | Small binding/signaling | 59,923 / 59,923 | 8.87 | 8.45 | **+4.8%** (1.05x) | BIT-EXACT | MATCH (`max\|z\|=1.02`) |
| `PushPull` | Enzymatic signaling | 86,684 / 86,684 | 11.05 | 10.59 | **+4.1%** (1.04x) | BIT-EXACT | MATCH (`max\|z\|=0.56`) |
| `isingspin_energy` | Energy / Arrhenius (3x3 torus) | 946 / 946 | 1.60 | 1.57 | +2.0% (1.02x) | BIT-EXACT | — |
| `e4` | Combinatorial multisite | 94,452 / 94,452 | 18.27 | 18.18 | +0.5% (1.00x) | BIT-EXACT | MATCH (`max\|z\|=0.94`) |
| `fceri_ji` | Large signaling complexes | 289,388 / 289,388 | 79.24 | 79.64 | -0.5% (1.00x) | BIT-EXACT | MATCH (`max\|z\|=0.97`) |
| `isingspin_localfcn` | Local functions (3x3 torus) | 9 / 9 | 0.36 | 0.38 | -4.1% (0.02 ms noise) | BIT-EXACT | — |
| `clonal_expansion` | Immune synthesis/decay | 800 / 800 | 0.15 | 0.16 | -6.1% (0.01 ms noise) | BIT-EXACT | — |

#### Metal GPU `simulate_nfnext_gpu` (`mode="graph"`, Apple M5 Pro)

| Workload | Batch / Horizon | Base `cf9ff62c` (ms) | Candidate (ms) | Speedup vs Base | Parity vs Base |
|---|---|---:|---:|---:|---|
| `e4_gpu` | B=64, `t=0.5` | 225.79 | 214.23 | **+5.1%** (1.05x) | BIT-EXACT |
| `PushPull_gpu` | B=128, `t=5.0` | 165.13 | 159.78 | **+3.2%** (1.03x) | BIT-EXACT |
| `simple_system_gpu` | B=256, `t=5.0` | 654.88 | 643.70 | +1.7% (1.02x) | BIT-EXACT |

### Verification Summary
- **C++ CTest**: `1,045/1,045` passed (100%, 0 failures, 14.72s, including new `GenericGraphState::reserve` / `total_bound_sites_` / `ComplexEpochs` regression tests).
- **Python NFnext & Metal GPU pytest suite** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_h_r1_stoch_nfnext.py`, `test_h_r2_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`): `180/180` passed (100%, 0 failures, 9.43s).
- **Oracle & stochastic parity**: `12/12` CPU + `3/3` Metal GPU bit-exact single-seed parity vs baseline; `5/5` compatible models match independent native `NFsim` across 32 seeds (`max|z| <= 1.02`).
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- **Unconditional separate `complex_topo_epoch_` + `complex_mut_epoch_` vectors**: Allocating and updating two 8-byte epoch vectors on every `bind`/`unbind` regressed `tlbr` (-15.6%) and `ANx_noAct` (-7.5%). Replaced with opt-in packed 8-byte `ComplexEpochs` (`enableComplexEpochTracking()`), restoring `tlbr` to **+8.5%** and `ANx_noAct` to **+6.6%**.
- **Inlined `TwoCompIndep` direct path in `sampleAndApplyDirect`**: Added ~110 lines to the hot `sampleAndApplyDirect` lambda, yielding only +1.4% on `fceri_ji` while regressing `PushPull` by -5.3% due to I-cache pressure. Reverted cleanly.
- **Next alternating focus**: **Network Generation** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`) to keep both surfaces balanced.

---

## 2026-12-22 — Network Generation & Compiled Complex Engine Pass (4 Optimizations, Stacked on #3)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-22`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-21-2` (`#3`, `4566b55b`)
- **Deduplication note**: Alternates cleanly from PR `#3` (`NFnext` CPU & Metal GPU) back onto Network Generation (`cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/engine/NetworkRulePlan.cpp`, `cpp/engine/NetworkGenerator.cpp`, `cpp/ast/SpeciesList.*`, `cpp/ast/Rxn.*`, `cpp/ast/RxnList.*`, `cpp/ast/ReactionRule.cpp`). Completely orthogonal to open PRs `#1`/`#4` (`PythonExportWriter.cpp`, `MexWriter.cpp`, `sympy_odes.py`), `#2` (`cpp/host/`, `BNGAstVisitor.cpp`), and `#5` (code-health cleanup).
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`4566b55b`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms before and after Opt 1–2 across `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `isingspin_localfcn`, `isingspin_energy`, `Motivating_cBNGL`, `blbr_gen`), followed by per-model warmup (1 run each) and interleaved A/B/B/A timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`), checking `.net` section parity against unmodified baseline `#3`, and verifying species/reaction counts against independent `BNG2.pl`.

### Accepted Optimizations

1. **`7dc286cf` — `perf(netgen): lazy SpeciesList indexing and zero-Nauty addKnownUnique for exact-CanonKey species`** (`cpp/ast/SpeciesList.hpp`, `cpp/ast/SpeciesList.cpp`, `cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/engine/NetworkRulePlan.cpp`, `tests/cpp/test_network_generator.cpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Added `SpeciesList::addKnownUnique()` with lazy index backfill (`ensureIndicesPopulated()` triggered transparently on any subsequent `findExact`, `add`, `addWithExactKey`, `addAfterExactMiss`, `containsLabel`, `indexOfLabel`, or `setCheckIso` call), skipping redundant `toStringForDedup()`, Nauty `canonicalLabelRef()`, and hash-table insertions during pure compiled network generation.
   - Tracked `validCompactCount_` (`allSpeciesCompactValid()`) in `CompiledSpeciesIndex`: because `computeExactCanonKey` is strictly isomorphism-invariant in both success/failure and output, any candidate with `hasCanonKey == true` that misses `byCanonKey_` is guaranteed unique when all existing species are compact-valid (with symmetric two-product `A.A -> A + A` re-checked after product 0 registers).
   - Prioritized `CompiledComplexRule::tryCompile` ahead of legacy monomer-only `directUnaryStateChange` / `directBinaryBinding` / `directBinaryUnbinding` paths when `!pruneZeroRates` (falling back cleanly to those paths before `LegacyNetworkRuleKernel`), preventing cytosolic monomer rules in `egfr_net_gen` from forcing Nauty backfill over all 356 species.
   - Added focused regression tests covering `SpeciesList::addKnownUnique` lazy backfill (`test_network_generator.cpp`) and end-to-end symmetric dimer dissociation `A(a!1).A(a!1) -> A(a) + A(a)` (`test_reaction_rule_expansion.cpp`).
   - Individual interleaved gain vs `#3`: `isingspin_energy` **+39.4%**, `egfr_net_gen` **+31.2%**, `isingspin_localfcn` **+30.4%**, `fceri_ji_gen` **+28.5%**, `e6_gen` **+28.1%**, `e5_gen` **+27.4%**, `e7_gen` **+25.9%**.

2. **`502ebafb` — `perf(ast,engine): share Rxn rate expressions, shrink RxnList FastSlot, and replace pendingRxnMap with flat hash table`** (`cpp/ast/Rxn.hpp`, `cpp/ast/Rxn.cpp`, `cpp/ast/RxnList.hpp`, `cpp/ast/RxnList.cpp`, `cpp/engine/CompiledComplexRule.hpp`, `tests/cpp/test_network_generator.cpp`)
   - Stored `Rxn::rateExpression_` as a `std::shared_ptr<const std::optional<Expression>>` and added a shared-expression constructor used by `CompiledComplexRule`, eliminating per-reaction recursive AST deep copies (previously 18.2% of `isingspin_localfcn` CPU samples) while preserving the `const std::optional<Expression>& getRateExpression() const` API.
   - Deferred `Rxn::originRuleNames_` vector allocation until `getOriginRuleNames()` or a second distinct rule merges in, eliminating 172k single-element vector allocations on `e7_gen`.
   - Shrunk `RxnList::FastSlot` from 80 bytes (duplicating `std::string rateLaw` in every slot) to a 32-byte trivially-copyable struct comparing `reactions_[slot.rxnIdx].getRateLaw()` on key match, added geometric `RxnList::reserve()`, replaced `CompiledComplexRule::pendingRxnMap_` (`std::unordered_map`) with a reusable epoch-stamped open-addressed `FlatPendingRxnMap`, and stack-formatted short `rxnLabel` strings to stay within SSO.
   - Added focused regression tests in `tests/cpp/test_network_generator.cpp` covering shared `rateExpression`, lazy `originRuleNames_`, `RxnList::reserve()`, and 32-byte `FastSlot` rate-law discrimination.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `#3`: `isingspin_localfcn` **+44.5% (1.80x)**, `isingspin_energy` **+42.2% (1.73x)**, `e5_gen` **+39.0% (1.64x)**, `e6_gen` **+38.2% (1.62x)**, `fceri_ji_gen` **+37.6% (1.60x)**, `e7_gen` **+36.7% (1.58x)**, `egfr_net_gen` **+36.7% (1.58x)**.

3. **`48b8bd88` — `perf(engine): zero-alloc stack canonicalization, inline small sorts, and pre-reserved materializeGraph in CompiledSpeciesIndex`** (`cpp/engine/CompiledSpeciesIndex.hpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Replaced out-of-line `libc++` `std::__introsort` calls in `hashMolIntrinsic`, `emitDiscreteCanonKey`, `refineWL1`, and `computeExactCanonKey` with single-pass already-sorted checks plus inline `sortSmall` insertion sort (`<=24` elements, `std::sort` fallback for `>24`) over stack buffers.
   - Eliminated per-branch `std::vector<std::uint16_t> next = curColor` heap allocations inside `computeExactCanonKey`'s symmetry search using a flat depth-indexed stack/scratch color array (`<=512` slots on stack) and swapped `bestWords`/`candWords` instead of copying.
   - Pre-reserved `PatternGraph` nodes, stack-allocated `siteNodes` (`<=64`), and pre-reserved `mNode->reserve_edges(0, m.siteCount)` (`>2`) in `CompactSpecies::materializeGraph`.
   - Added a 4-molecule symmetric cyclic ring ($C_4$) canonicalization and factor-sum regression test in `tests/cpp/test_reaction_rule_expansion.cpp`.
   - Cumulative interleaved gain (Opt 1–3) vs `#3`: `isingspin_localfcn` **+47.3% (1.90x)**, `isingspin_energy` **+43.7% (1.78x)**, `e5_gen` **+42.1% (1.73x)**, `egfr_net_gen` **+40.7% (1.69x)**, `fceri_ji_gen` **+40.3% (1.67x)**, `e6_gen` **+39.8% (1.66x)**.

4. **`e7c5fe48` — `perf(netgen,ast): prehashed RxnList::addCompiled fast path and static-cached debug getenv checks`** (`cpp/ast/RxnList.hpp`, `cpp/ast/RxnList.cpp`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/ast/ReactionRule.cpp`, `cpp/engine/NetworkGenerator.cpp`, `tests/cpp/test_network_generator.cpp`)
   - Added `RxnList::hashRateLaw()` and `RxnList::addCompiled()` sharing the exact same `hashFastRxn` hash function as `RxnList::add()`, avoiding per-reaction `rateLaw` hashing, `|local:`/`arrhenius`/`functionproduct` scans, and `Rxn`/vector/label allocations on duplicate merges.
   - Marked hot inner-loop debug `std::getenv("BNG_DEBUG_RULES")` and `std::getenv("BNG_DEBUG_EMBEDDINGS")` checks `static const bool` in `ReactionRule.cpp` and `NetworkGenerator.cpp` (previously ~6% of `Motivating_cBNGL` CPU samples in `__findenv_locked`).
   - Added focused `RxnList::addCompiled` cross-path dedup, null-reaction drop, and `totalRate` flag regression tests in `tests/cpp/test_network_generator.cpp`.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base `#3` `4566b55b`)

| Model | Class | Species / Rxns | Base `#3` (ms) | Candidate (ms) | Speedup vs `#3` | `.net` Parity vs Base* | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 0.571 | 0.564 | +1.23% (1.01x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 1.426 | 1.406 | +1.40% (1.01x) | EXACT params/rxns/groups | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 1.830 | 1.694 | **+7.43%** (1.08x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 6.358 | 3.698 | **+41.84%** (1.72x) | EXACT params/rxns/groups | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 4.272 | 2.535 | **+40.66%** (1.69x) | EXACT params/rxns/groups | N/A (Perl error)† |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 6.933 | 4.042 | **+41.70%** (1.72x) | EXACT params/rxns/groups | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 34.189 | 20.592 | **+39.77%** (1.66x) | EXACT params/rxns/groups | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 169.518 | 104.865 | **+38.14%** (1.62x) | EXACT params/rxns/groups | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 2.195 | 1.182 | **+46.15%** (1.86x) | EXACT params/rxns/groups | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 1.693 | 0.947 | **+44.06%** (1.79x) | EXACT params/rxns/groups | MATCH (64/480) |

\* On all 10 models, `parameters`, `reactions`, and `groups` sections are byte-identical to baseline `#3` and every species index maps to the identical species; `tlbr_gen` and `Motivating_cBNGL` are byte-identical end-to-end, while on the remaining models skipping redundant Nauty labeling leaves equivalent bond numbering on symmetric multi-copy species.
† `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate matches BNG3 baseline `#3` on all `parameters`, `reactions`, and `groups`.

### Verification Summary
- **C++ CTest**: `1,046/1,046` passed (100%, 0 failures, 1.92s, including `architecture_layer_dependencies` and new tests for `SpeciesList::addKnownUnique`, symmetric dimer dissociation, shared `Rxn` rate expressions, lazy `originRuleNames_`, 32B `FastSlot`, $C_4$ ring canonicalization, and `RxnList::addCompiled`).
- **Python full `tests/python`**: `5,967` passed, `32` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—reproduced identically on unmodified baseline `#3`).
- **Oracle & `.net` parity**: `10/10` models have byte-identical `parameters`, `reactions`, and `groups` sections vs baseline `#3` (`tlbr_gen` and `Motivating_cBNGL` fully byte-identical); `7/7` compatible models match independent `BNG2.pl` species and reaction counts exactly.
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- **Exact-size `reactions_.reserve(expectedTotal)` in `RxnList::reserve()`**: Calling exact-size `std::vector::reserve()` on every rule expansion turned geometric growth into quadratic copying on `e5`/`e6`/`e7` (-289% to -1233%). Fixed by growing `reactions_` geometrically by powers of 2, lifting `e5_gen` to **+41.7%** and `e7_gen` to **+38.1%**.
- **Eager mid-iteration `speciesIndex.sync(speciesList, speciesList.size())` inside `applyMutationsAndEmit`**: Triggered unnecessary `ingest()`/`computeExactCanonKey()` on final-iteration species added by `LegacyNetworkRuleKernel` rules in mixed models (`tlbr_gen` -3.5%, and swapped 3 symmetric species index pairs in `Motivating_cBNGL`). Removed cleanly in favor of relying on `allSpeciesCompactValid(speciesList.size())`, turning `tlbr_gen` to **+1.2%** (Byte-EXACT) and restoring `Motivating_cBNGL` to **+7.4%** (Byte-EXACT).
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` and Metal GPU `cpp/engine/gpu/NfnextMetalBackend.mm`) to keep both surfaces balanced.

---

## 2026-12-22 (Pass 2) — Network-Free `NFnext` CPU & Metal GPU Pass (4 Optimizations, Stacked on #6)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-22-2`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-22` (`#6`, `0823067c`)
- **Deduplication note**: Alternates cleanly from PR `#6` (Network Generation & Compiled Complex Engine) back onto `NFnext` CPU (`cpp/nfnext/`) and Metal GPU (`cpp/engine/gpu/NfnextMetalBackend.mm`). Completely orthogonal to open PRs `#1`/`#4` (`PythonExportWriter.cpp`, `MexWriter.cpp`, `sympy_odes.py`), `#2`/`#7` (`cpp/host/`, `cpp/atomizer/`, `BNGAstVisitor.cpp`), and `#5` (code-health cleanup; touches `transformation.hpp`, untouched here).
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#6` @ `0823067c`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `egfr_net`, `ANx`, `blbr`, `fceri_ji`, `e4`, `PushPull`, `tlbr`), followed by per-model warmup and 5-rep interleaved A/B/B/A timing (3 reps on `blbr`, alternating order per rep, isolated subprocess per arm) across 14 diverse CPU models (`cpp.simulate_nfnext`) and 5 Metal GPU graph-mode workloads (`cpp.simulate_nfnext_gpu(..., backend="metal", mode="graph")`), plus 32-seed Welch z-score parity against unmodified baseline and independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`9b00259b` — `perf(nfnext): generalize single-unbind product-molecularity equivalence across surviving pattern bonds`** (`cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Added `analyzeSingleUnbindProductMolecularity(rule)` to compute surviving connected components of `rule.pattern` after removing a single `Unbind` bond, proving when `product_molecularity` constraints between non-endpoint nodes (such as 3- and 4-node complex dissociations `egfr.Grb2.Sos -> egfr.Grb2 + Sos` and `egfr.Shc.Grb2.Sos -> egfr + Shc.Grb2.Sos` in `egfr_net`) reduce identically to the single cut-edge connectivity check on `(u, su)-(v, sv)`.
   - Generalized `isNodeDegreeOneAtSite` to `isComponentExternalDegreeZero` across surviving components and wired the helper into `singleUnbindProdMolGuaranteed`, `satisfiesProductMolecularity`, and `ruleFallbackConnList`, enabling `ConnectedPatternList` + `allRulesStaticInc` on multi-node complex dissociation models.
   - Added focused regression test `executesMultiNodeSingleUnbindProductMolecularityFastPaths()` in `test_bng_lowering_bridge.cpp` covering both acyclic 3-node dissociation and cyclic 3-ring vs 3-chain `DifferentComplex`/`SameComplex` discrimination.
   - Individual interleaved gain vs `#6`: `egfr_net` **+99.30% (142.7x)** (`1,222.08 ms -> 8.56 ms`; Welch `max|z| = 0.94` vs baseline, `2.21` vs native `NFsim`).

2. **`541a3307` — `perf(nfnext): pre-sum seed capacities, bulk monomer seeding, and dup-site pool reservation`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Pre-summed total and per-type seed particle counts across all seeds before populating `GenericGraphState`, eliminating mid-seeding vector reallocations (`_platform_memmove`/`madvise`) on multi-seed large-population models (`blbr`).
   - Added `GenericGraphState::createMonomerBatch()` for contiguous bulk monomer seeding, direct-fill monomer `ensureComplexTracking()` (skipping double-write `assign` + overwrite when all slots are live monomers), `hasNoBonds()` gating in `IncrementalRuleIndex::initialize()`, and exact duplicate-site multiplicity reservation in `dup_pool`.
   - Added focused regression assertions for `createMonomerBatch` (both fresh fast path and post-tracking/reused-slot fallback) in `tests/architecture_contracts/nfnext/test_nfnext.cpp`.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `#6`: `blbr` **+18.45%**, `e4` **+4.29%**, `ANx_noAct` **+3.12%**, bit-exact.

3. **`36d2e428` — `perf(nfnext): dirty-complex incremental propensity cache and deferred embedding sampling for connected fallback rules`** (`cpp/nfnext/include/nfnext/generic_state.hpp`, `cpp/nfnext/src/generic_state.cpp`, `cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Extended opt-in `enableComplexEpochTracking()` on `GenericGraphState` to maintain epoch-deduplicated `dirtyMutComplexIds()` and `dirtyTopoComplexIds()`, and added monotonic `ConnectedPatternList::version` tracking on every `addMatch`/`removeEntryAt`.
   - Cached per-entry weights/passes (`FallbackConnRuleCache`) for pure local-function and static-rate unbind connected fallback rules: when `cl.version` is unchanged, only matches anchored inside the 1–2 dirty complexes are re-evaluated via `complexHead`/`complexNext` + `cl.slot_head`, and `cl.buildEmbeddingAt()` is deferred until the winning rule is chosen (`ruleUsedInc` modes 3–6).
   - Added focused dirty-complex tracking regression assertions in `tests/architecture_contracts/nfnext/test_nfnext.cpp`.
   - Cumulative interleaved gain (Opt 1–3) vs `#6`: `ANx` **+37.66% (1.60x)** (`14.70 ms -> 9.17 ms`), bit-exact.

4. **`81ef2e71` — `perf(nfnext,gpu): add site-bitmask match-list filtering and partner-list neighbor pruning in Metal graph kernel`** (`cpp/engine/gpu/NfnextMetalBackend.mm`)
   - Precomputed `mlAnchorSiteMask[numMatchLists]` (30 site bits + bit 30 for partner-inspecting 2-node match lists + bit 31 for create/destroy lifecycle) and `typeHasPartnerMl[numTypes]` in `constant` `typeMeta` (zero new Metal buffer bindings, zero extra thread-private register arrays).
   - Pruned unaffected pre-reaction bond neighbors (`typeHasPartnerMl == 0`), filtered `refreshMolecule` via `(mlAnchorSiteMask[mlIdx] & dirtyMask) != 0` with narrow `otherMask = 0x40000000u` on non-lifecycle rules, passed `ml`/`typeOffset` directly into `updateMatchListForMol`, and removed redundant `alive`/`molType` re-reads in `particleMatchesList`.
   - Interleaved Metal GPU gain vs `#6`: `clonal_gpu` **+9.89%** (peak +20.9%), `tlbr_gpu` **+8.97%**, `e4_gpu` **+8.56%**, `simple_system_gpu` **+2.67%**, `PushPull_gpu` **+1.74%**, **5/5 bit-exact**.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base `#6` `0823067c`)

#### CPU `simulate_nfnext` (14 Models)

| Model | Class | Events (B/C) | Base `#6` (ms) | Candidate (ms) | Speedup vs `#6` | Parity vs Base* | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `egfr_net` | Large signaling (complex dissoc.) | 11,983 / 11,977* | 1,199.779 | 8.377 | **+99.30%** (143.2x) | Dist. eq. (`max\|z\|=0.94`) | MATCH (`max\|z\|=2.21`) |
| `ANx` | Chemotaxis cluster + local fcns | 2,000 / 2,000 | 14.554 | 9.128 | **+37.28%** (1.59x) | BIT-EXACT | — |
| `blbr` | Polyvalent ring-closure (600k mols) | 175 / 175 | 42.764 | 35.277 | **+17.51%** (1.21x) | BIT-EXACT | — |
| `ANx_noAct` | Chemotaxis cluster (no local fcn) | 2,986 / 2,986 | 1.573 | 1.461 | **+7.13%** (1.08x) | BIT-EXACT | — |
| `tlbr_perf` | Polyvalent / dup-sites (perf) | 36 / 36 | 1.404 | 1.309 | **+6.75%** (1.07x) | BIT-EXACT | — |
| `fceri_ji` | Large signaling complexes | 272,293 / 272,293 | 61.755 | 60.845 | +1.47% (1.01x) | BIT-EXACT | MATCH (`max\|z\|=2.95`) |
| `isingspin_localfcn` | Local functions (3x3 torus) | 17 / 17 | 0.341 | 0.336 | +1.36% (1.01x) | BIT-EXACT | — |
| `simple_system` | Small binding/signaling | 60,952 / 60,952 | 6.735 | 6.677 | +0.86% (1.01x) | BIT-EXACT | MATCH (`max\|z\|=1.04`) |
| `e4` | Combinatorial multisite | 94,184 / 94,184 | 14.673 | 14.740 | -0.45% (1.00x) | BIT-EXACT | MATCH (`max\|z\|=2.72`) |
| `tlbr` | Polyvalent / dup-sites | 3,104 / 3,104 | 3.877 | 3.904 | -0.69% (0.99x) | BIT-EXACT | MATCH (`max\|z\|=1.41`) |
| `test_comp_XML` | Compartmental | 4,580 / 4,580 | 0.421 | 0.426 | -1.23% (0.99x) | BIT-EXACT | — |
| `CaOscillate_Func` | Global functional rates | 154 / 154 | 0.169 | 0.171 | -1.33% (0.99x) | BIT-EXACT | — |
| `isingspin_energy` | Energy / Arrhenius (3x3 torus) | 95 / 95 | 0.408 | 0.416 | -1.86% (0.98x) | BIT-EXACT | — |
| `PushPull` | Enzymatic signaling | 88,146 / 88,146 | 9.375 | 9.585 | -2.24% (0.98x) | BIT-EXACT | MATCH (`max\|z\|=1.07`) |

\* On `egfr_net`, the 7 multi-node complex dissociation rules now use O(1) swap-remove `ConnectedPatternList` instead of full-state `GenericMatcher::enumerate`, storing the exact same match sets in a permutation of scan order while preserving exact propensities, exact waiting-time/rule-choice distributions, uniform match sampling, and deterministic self-reproducibility. Ensemble parity across all 13 observables matches unmodified baseline (`max|z| = 0.94`, N_cand=32 vs N_base=16) and independent native `NFsim` (`max|z| = 2.21`, N=32). All 13 other CPU models are 100% bit-exact vs baseline `#6`.

#### Metal GPU `simulate_nfnext_gpu` (`mode="graph"`, Apple M5 Pro)

| Workload | Batch / Horizon | TotEvents | Base `#6` (ms) | Candidate (ms) | Speedup vs `#6` | Parity vs Base |
|---|---|---:|---:|---:|---:|---|
| `clonal_gpu` | B=128, `t=10.0` | 98,983 | 13.279 | 11.967 | **+9.89%** (1.11x) | BIT-EXACT |
| `tlbr_gpu` | B=32, `t=10.0` | 55,978 | 620.112 | 564.457 | **+8.97%** (1.10x) | BIT-EXACT |
| `e4_gpu` | B=64, `t=0.5` | 279,844 | 205.017 | 187.469 | **+8.56%** (1.09x) | BIT-EXACT |
| `simple_system_gpu` | B=256, `t=5.0` | 7,702,803 | 624.731 | 608.048 | +2.67% (1.03x) | BIT-EXACT |
| `PushPull_gpu` | B=128, `t=5.0` | 509,998 | 151.613 | 148.977 | +1.74% (1.02x) | BIT-EXACT |

### Verification Summary
- **C++ CTest**: `1,046/1,046` passed (100%, 0 failures, 2.37s, including `architecture_layer_dependencies` and new tests for multi-node acyclic/cyclic single-unbind `product_molecularity`, `GenericGraphState::createMonomerBatch`, and dirty complex ID tracking).
- **Python NFnext & Metal GPU pytest suite** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_audit_loop3_nfnext_gpu.py`, `test_audit_wave2_nfnext.py`, `test_audit_r3_nf.py`, `test_h_r{1,2,3}_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`, `tests/validation/test_nfnext_boundary.py`): `239/239` passed (100%, 0 failures, 22.39s).
- **Oracle & stochastic parity**: `13/14` CPU + `5/5` Metal GPU bit-exact single-seed parity vs baseline `#6`; `egfr_net` matches baseline (`max|z| = 0.94`) and native `NFsim` (`max|z| = 2.21`); all `6/6` compatible models match independent native `NFsim` across 32 seeds (`max|z| <= 2.95`).
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- **Large thread-private arrays in Metal GPU graph kernel (`localMlCounts[64]` + `localTouched[16]` + `mState[16]`/`mBondMol[16]`/`mBondSite[16]` kept live across the event loop)**: Passed all 38 GPU tests bit-exact but spilled thread-private registers to device stack memory and reduced Apple M5 Pro SIMD occupancy, regressing `e4_gpu` (-22.4%) and `PushPull_gpu` (-20.4%). Rejected.
- **Unrolled 4-slot scalar `SmallTouchedSet` with 5 inlined `refreshMolecule` call sites & per-action neighbor loops in Metal GPU graph kernel**: Improved low-divergence `tlbr_gpu` (+10.2%) and `clonal_gpu` (+18.0%), but bloated kernel code size and increased warp divergence on multi-rule models (`e4_gpu` -20.2%, `PushPull_gpu` -14.2%, `simple_system_gpu` -21.5%). Replaced with the single-call-site `mlAnchorSiteMask`/`typeHasPartnerMl` design (`81ef2e71`), turning all 5 Metal GPU workloads positive (+1.74% to +9.89%, bit-exact).
- **Next alternating focus**: **Network Generation & Pattern Matching** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`) to keep both surfaces balanced.

---

## 2026-12-23 — Network Generation & Core Pattern Graph Pass (4 Optimizations)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-23`
- **Base**: `main` (`3a7e2aa4`; no open `perf/daily-netgen-nfnext-*` PRs)
- **Deduplication note**: Alternates cleanly from the previous `NFnext` CPU & Metal GPU pass (`#8`, merged into `main` via `#3`) back onto **Network Generation & Core Pattern Matching** (`cpp/ast/Rxn.*`, `cpp/ast/RxnList.*`, `cpp/ast/ReactionRule.cpp`, `cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/engine/NetworkGenerator.cpp`). Strictly orthogonal to open PRs `#12` (`chore/daily-code-health-2026-12-23`, which touches `cpp/core/Node.cpp` and `Map.cpp` — both untouched here), `#15`, and `#16`.
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`3a7e2aa4`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `blbr_gen`, `Motivating_cBNGL`, `isingspin_localfcn`, `isingspin_energy`, both before and after Opt 1–2), followed by per-model warmup (1 run each) and interleaved A/B/B/A timing (5 reps per model, 3 reps on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total time (`BNG_NG_TIMING=1`), checking byte-exact `.net` parity against unmodified baseline `3a7e2aa4`, and verifying species/reaction counts against independent `BNG2.pl`.

### Accepted Optimizations

1. **`4fcfe118` — `perf(ast,netgen): shrink Rxn with outlined delay, lazy labels, and prefetched addCompiledBatch`** (`cpp/ast/Rxn.hpp`, `cpp/ast/Rxn.cpp`, `cpp/ast/RxnList.hpp`, `cpp/ast/RxnList.cpp`, `cpp/engine/CompiledComplexRule.hpp`, `tests/cpp/test_network_generator.cpp`)
   - Outlined `Rxn::delayExpression_` from an inline 168-byte `std::optional<Expression>` to a 16-byte `std::shared_ptr<const std::optional<Expression>>` (matching `rateExpression_`), shrinking `sizeof(Rxn)` from 344 B to 192 B (-44%) and cutting `std::vector<Rxn>` memory/reallocation traffic nearly in half.
   - Added `Rxn::CompiledLazyLabelTag` so compiled reactions defer `"ruleLabel|sortedR->products"` string formatting until `Rxn::getLabel()` is actually called, eliminating 172k `to_chars` formatting + string allocations on `e7_gen`.
   - Added `RxnList::addCompiledBatch()` called in L1-resident 64-entry chunks from `CompiledComplexRule::expand()`, hoisting table capacity checks and issuing `__builtin_prefetch` 8 slots ahead to hide L2/SLC cache misses on large open-addressed `fastTable_` buffers.
   - Added focused regression tests in `tests/cpp/test_network_generator.cpp` covering `addCompiledBatch` (>8-entry prefetch ring, cross-path dedup, null-reaction drop, lazy label materialization) and outlined `delayExpression_` copy/move preservation.
   - Individual interleaved gain vs `main`: `e6_gen` **+16.47%**, `e7_gen` **+14.95%**, `e5_gen` **+12.37%**, `isingspin_localfcn` **+7.87%**, `fceri_ji_gen` **+5.44%**, **10/10 Byte-EXACT**.

2. **`bc68f570` — `perf(netgen): prepack CanonKey triples, CSR WL-1, distinct-type rank, and zero-copy pure ChangeState`** (`cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Added direct `M == 1`, `M == 2` distinct-type/compartment, and `M >= 3` pairwise-distinct-`typeId` O(M) fast paths in `detail::computeExactCanonKey()`, bypassing intrinsic hashing and WL-1 refinement whenever molecule types alone uniquely determine canonical rank.
   - Pre-packed `rawSiteTriples` and per-molecule `sortedSiteTriples` once per `computeExactCanonKey()` call (with direct pointer writes in `emitDiscreteCanonKeyPrepacked`) and built a compact bound-only CSR adjacency table for `refineWL1CSR()`, skipping all unbound sites and eliminating redundant site packing/sorting across root WL-1 and symmetry-search leaves.
   - Added a zero-copy in-place mutate-and-restore fast path in `CompiledComplexRule::applyUnary()` for pure `ChangeState` rules (with instant no-op null-reaction early exit and restoration prior to any `productFilter` or `registerSpecies` call), plus single-`resize` + `memcpy` concatenation in `applyBinary()`.
   - Added focused regression test in `tests/cpp/test_reaction_rule_expansion.cpp` covering all-distinct-type `M >= 3` canonicalization, wildcard no-op `ChangeState` dropping, and multi-site pure `ChangeState` in-place restore.
   - Cumulative interleaved gain (Opt 1 + Opt 2) vs `main`: `isingspin_localfcn` **+23.00%**, `e7_gen` **+20.75%**, `e6_gen` **+16.47%**, `fceri_ji_gen` **+12.40%**, `egfr_net_gen` **+8.92%**, `isingspin_energy` **+8.11%**, **10/10 Byte-EXACT**.

3. **`ba92a805` — `perf(core,netgen): bulk-build PatternGraph without per-edge atomics, inline typed Node ctors, and fast stoich limits`** (`cpp/core/BNGcore.hpp`, `cpp/core/PatternGraph.cpp`, `cpp/ast/ReactionRule.cpp`, `cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/NetworkGenerator.cpp`, `tests/cpp/test_ullmann.cpp`)
   - Guarded `PatternGraph::invalidate_match_index()` with a relaxed `match_index_.load()` check before issuing an `acq_rel` atomic `exchange`, and added inline `add_node_bulk`/`add_edge_bulk`/`finish_bulk_build()` helpers used in `CompactSpecies::materializeGraph()`, `PatternGraph::copy_from_source()`, `cloneGraphIntoTarget()`, and `splitIntoSpeciesGraphsByMove()`, cutting per-node/per-edge ARM64 atomic barriers by ~55x.
   - Added inline `Node(const NodeType&, const LabelState&)` and `Node(const NodeType&, const BondState&)` constructors in `BNGcore.hpp`, eliminating default-`LabelState` construct-then-destroy churn during `materializeGraph()`.
   - Replaced `std::map<std::string, std::size_t>` allocations in `NetworkGenerator.cpp`'s `withinStoichLimits()` / `withinAggLimit()` with pointer-indexed `EntityType*` stack counters (preserving negative-limit semantics).
   - Added focused regression test in `tests/cpp/test_ullmann.cpp` covering bulk graph construction, inline typed `Node` constructors, and `finish_bulk_build()` `MatchIndex` invalidation.
   - Cumulative interleaved gain (Opt 1–3) vs `main`: `e7_gen` **+24.49%**, `e6_gen` **+17.93%**, `e5_gen` **+14.25%**, `egfr_net_gen` **+12.48%**, `isingspin_energy` **+11.18%**, `blbr_gen` **+10.14%**, **10/10 Byte-EXACT**.

4. **`ae1fc5c0` — `perf(ast,netgen): extend RxnList fastTable to local/Arrhenius rules and add O(1) anchored local-obs cache`** (`cpp/ast/RxnList.hpp`, `cpp/ast/RxnList.cpp`, `cpp/engine/CompiledComplexRule.hpp`, `tests/cpp/test_network_generator.cpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Extended `RxnList::fastTable_` (using bit 2 of `FastSlot::flags` for `keepOriginRule`, keeping `FastSlot` at 32 bytes) and `addCompiled`/`addCompiledBatch` to support origin-rule-preserving local-function, Arrhenius, and `FunctionProduct` reactions without allocating `reactionSignature` strings or `indexBySignature_` hash nodes.
   - Added O(1) `FastAnchorTerm` evaluation for 2-node 1-bond molecule-anchored local observables and a packed `uint64_t` count-tuple cache (`localCountsCache_`) in `CompiledComplexRule::computeLocalRateIdForEmbedding()`, eliminating recursive pattern-matching setup and per-embedding `std::string` suffix allocations.
   - Added focused regression tests covering origin-rule boundary preservation inside `RxnList::fastTable_` (`test_network_generator.cpp`) and 2-node anchored local observables + tuple caching (`test_reaction_rule_expansion.cpp`).

### Interleaved A/B/B/A Results (Cumulative vs Base `3a7e2aa4`)

| Model | Class | Species / Rxns | Base `3a7e2aa4` (ms) | Candidate (ms) | Speedup vs Base | `.net` Parity vs Base | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 0.615 | 0.607 | +1.30% (1.01x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 1.453 | 1.315 | **+9.50%** (1.10x) | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 1.540 | 1.490 | **+3.25%** (1.03x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 3.929 | 3.638 | **+7.41%** (1.08x) | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 2.704 | 2.343 | **+13.35%** (1.15x) | Byte-EXACT | N/A (Perl error)* |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 4.132 | 3.702 | **+10.41%** (1.12x) | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 22.227 | 18.685 | **+15.94%** (1.19x) | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 111.968 | 89.787 | **+19.81%** (1.25x) | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 1.214 | 0.906 | **+25.37%** (1.34x) | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 0.999 | 0.835 | **+16.42%** (1.20x) | Byte-EXACT | MATCH (64/480) |

\* `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate output is byte-identical to BNG3 baseline `3a7e2aa4`.

### Verification Summary
- **C++ CTest**: `1,051/1,051` passed (100%, 0 failures, 13.04s, including `architecture_layer_dependencies` and new tests for `RxnList::addCompiledBatch`, lazy compiled labels, outlined `delayExpression_`, `fastTable_` origin-rule preservation, distinct-type canonicalization + in-place `ChangeState`, `PatternGraph` bulk build + typed `Node` ctors, and 2-node anchored local-observable caching).
- **Python full `tests/python`**: `5,996` passed, `32` skipped, `2` xfailed, `0` regressions (the 3 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative`, `test_generated_notebooks_execute_in_qualified_kernel`, and `test_formal_lean_crnt_export_bridge`—are unchanged pre-existing local environment failures).
- **Oracle & `.net` parity**: `10/10` models are **Byte-EXACT** vs unmodified baseline `3a7e2aa4`; `7/7` compatible models match independent `BNG2.pl` species and reaction counts exactly.
- **Diff hygiene**: `git diff --check` clean (no Python files modified).

### Rejected / Deferred Experiments
- **Admitting omitted-duplicate-site binary binding rules (`rejectOmittedDupSites = false`) into `CompiledComplexRule`**: Speeds up `tlbr_gen` (+71.3%) and `blbr_gen` (+77.5%) with isomorphic networks (exact species/reaction counts), but fails the frozen negative-control test `test_reaction_rule_expansion.cpp:717` (`Negative control: omitted-site binding rule retains legacy kernel`). Reverted cleanly to preserve frozen test contracts; `blbr_gen` still achieved **+9.50%** (Byte-EXACT) via `PatternGraph` bulk-build + pointer-indexed `withinCompiledStoichLimits`.
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` and Metal GPU `cpp/engine/gpu/NfnextMetalBackend.mm`) to keep both surfaces balanced.

---

## 2026-12-23 (Pass 2) — Network-Free `NFnext` CPU & Metal GPU Pass (4 Optimizations, Stacked on #19)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-23-2`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-23` (`#19`, `ac74158a`)
- **Deduplication note**: Alternates cleanly from PR `#19` (Network Generation & Core Pattern Graph) onto `NFnext` CPU (`cpp/nfnext/src/from_bng.cpp`, `cpp/nfnext/include/nfnext/incremental_index.hpp`) and Metal GPU (`cpp/engine/gpu/NfnextMetalBackend.mm`). Completely orthogonal to open PRs `#12` (`cpp/core/`, `cpp/engine/OdeIntegrator.cpp`, `cpp/io/`), `#15` (`test_audit_loop2_actions.py`), `#16` (`BNGAstVisitor.cpp`, `bngfile.py`), `#18` (`SsaSimulator`, `PsaSimulator`, `OdeIntegrator`), and `#19` (netgen).
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#19` @ `ac74158a`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `fceri_ji`, `e4`, `PushPull`, `isingspin_energy`, `isingspin_localfcn`, `ANx`, `blbr`, `egfr_net`), followed by per-model warmup and 5-rep interleaved A/B/B/A timing (isolated subprocess per arm, alternating order per rep) across 14 diverse CPU models (`cpp.simulate_nfnext`) and 5 Metal GPU graph-mode workloads (`cpp.simulate_nfnext_gpu(..., backend="metal", mode="graph")`), verifying bit-exact single-seed parity vs stacked baseline `#19` (`14/14` CPU + `5/5` Metal GPU) and 32-seed Welch z-score parity against independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`ffd41e67` — `perf(nfnext): compile local static energy-pattern deltaG evaluator and exact per-rule Arrhenius exp cache`** (`cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Compiled static local 1-node and 2-node 1-bond energy patterns (`CompiledSimpleEnergyPattern`) with per-node site-state bitmasks (`n0StateMask`/`n1StateMask`), evaluating exact local $\Delta G$ for single-action `SetSiteState` Arrhenius rules directly against the mutated particle and its immediate bond partners—eliminating per-miss neighborhood BFS, `arrKeyBuf` serialization, `FlatArrCache` hashing/`memcmp`, `GenericMatcher::enumerateInParticles`, and state mutation/undo.
   - Added a 64-slot exact direct-mapped per-rule `(uint64_t deltaGBits -> double k)` cache (`arrRuleExpCache`) keyed on exact IEEE-754 bit patterns of `deltaG`, skipping redundant `std::exp(-exponent)` evaluations with zero floating-point drift.
   - Added focused analytical Boltzmann-equilibrium regression test `executesCompiledSimpleEnergyPatternArrheniusParity()` (covering 1-node, asymmetric 2-node, and symmetric `aut=2` 2-node energy patterns) in `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`.
   - Individual interleaved gain vs `#19`: `isingspin_energy` **+58.72% (2.42x)**, bit-exact.

2. **`8632281d` — `perf(nfnext): add radius-bounded/complex-epoch per-slot and tuple rate caches for SingleNodePerMatch local functions`** (`cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Added per-slot rate caching for `SingleNodePerMatch` pure local-function rules (`!hasExpressionDelays && observableDependencies().empty()`): Mode 1 caches molecule-scoped bond-connected observables per slot invalidated via shared radius-bounded BFS from `state.dirtySlots()`, and Mode 2 caches complex-scoped observables per complex ID stamped by opt-in `ComplexEpochs`.
   - Added a 64-slot exact IEEE-754 local-observable tuple-to-weight cache (`localRuleTupleCache`, up to 8 local observable bindings) avoiding repeated `FunctionVM::evaluate` + `std::exp()` calls when identical local counts recur.
   - Added focused regression test `executesSingleNodePerMatchLocalFunctionCaches()` exercising both molecule-scoped radius-1 neighbor invalidation and complex-scoped epoch invalidation against exact analytical survival laws.
   - Individual interleaved gain vs `#19`: `isingspin_localfcn` **+43.06% (1.76x)**, bit-exact.

3. **`9a04d42b` — `perf(nfnext): zero-waste noBonds init, allSitesFree/isClosedComplex disjointness, and TwoCompIndep topoSensitiveRules fix`** (`cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Precomputed `SingleNodeList::requires_bound` and `all_sites_free` and `ConnectedPatternList::is_closed_complex`.
   - On `state.hasNoBonds()` initialization, skipped reserving/scanning `requires_bound` lists (e.g. `L(l,l!+)` on 600k-molecule `blbr`), avoided eager `fast_bound_pos`/`dup_bound` allocations, sized per-type slot arrays to `maxSlotForType + 1`, and added direct list-outer fill loops while preserving the single-pass `!noBonds` loop for pre-bonded seed models (`ANx`, `ANx_noAct`).
   - Disabled unnecessary `track_bound` / `topoSensitiveRules` / `ensureComplexTrackingReady` work when a `TwoNodeIndep` reactant is `allSitesFree()`, and proved O(1) complex disjointness (`disjointComplexes`) for `TwoCompIndep` rules where either component is a closed complex whose molecule types are disjoint from the other component (eliminating O(N) `computeTwoCompIncCount` scans on all 7 `TwoCompIndep` rules in `egfr_net`). Also fixed a latent `topoSensitiveRules` bug that previously indexed `singleList()` with a `connList` ID on `TwoCompIndep` rules.
   - Added focused regression tests in `test_nfnext.cpp` (`allSitesFree`/`isClosedComplex`/lazy `requires_bound` population) and `test_bng_lowering_bridge.cpp` (`executesTwoCompIndepDisjointAndOverlappingTopology()`).
   - Cumulative interleaved gain (Opt 1–3) vs `#19`: `blbr` **+24.90%**, `tlbr_perf` **+22.97%**, `egfr_net` **+21.08%**, bit-exact.

4. **`03506d59` — `perf(nfnext,gpu): bidirectional BFS in areInSameComplex, O(N) Species observables, and zero-touch-buffer event fast path`** (`cpp/engine/gpu/NfnextMetalBackend.mm`, `tests/python/test_audit_loop3_nfnext_gpu.py`)
   - Replaced unidirectional BFS in `areInSameComplex` with a single-loop smaller-frontier bidirectional BFS using both ends of the existing `bfsQ` buffer (`0..tailA` and `tailB..totalCapacity-1`, zero extra device memory), stopping in $O(\min(|C_A|, |C_B|))$ when checking `DifferentComplex` molecularity on polymers (`tlbr_gpu`).
   - Replaced the $O(|C|^2)$ per-molecule `isRoot` BFS in `evalObservable` (`obs.isSpecies != 0`) with a single shared-epoch $O(N)$ connected-component pass.
   - Eliminated 4–6 uncoalesced global `touchedMark`/`touchedBuf` reads/writes per event by keeping `nodes[0]`/`nodes[1]` in registers via a single `refreshMolecule` loop (`ti = 0 .. 2 + extraTouchedCount - 1`), guarded the `Create` action scan with `if (rule.createdCount != 0u)`, and gated the pre-reaction neighbor bond scan with host-computed `anyTypeHasPartnerMl` in `params.pad0`.
   - Added focused Metal GPU regression test `test_gpu_bidirectional_bfs_and_single_pass_species_observables()` in `tests/python/test_audit_loop3_nfnext_gpu.py`.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base `#19` `ac74158a`)

#### CPU `simulate_nfnext` (14 Models)

| Model | Class | Events (B/C) | Base `#19` (ms) | Candidate (ms) | Speedup vs `#19` | Parity vs Base | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `isingspin_energy` | Energy / Arrhenius (3x3 torus, `t=5e4`) | 102,247 / 102,247 | 134.549 | 56.575 | **+57.95%** (2.38x) | BIT-EXACT | — |
| `isingspin_localfcn` | Local functions (3x3 torus, `t=1e5`) | 10,167 / 10,167 | 12.148 | 7.180 | **+40.90%** (1.69x) | BIT-EXACT | — |
| `blbr` | Polyvalent ring-closure (600k mols) | 168 / 168 | 39.303 | 30.663 | **+21.98%** (1.28x) | BIT-EXACT | — |
| `egfr_net` | Large signaling (`TwoCompIndep`) | 11,874 / 11,874 | 8.350 | 6.698 | **+19.78%** (1.25x) | BIT-EXACT | MATCH (`max\|z\|=1.47`) |
| `tlbr_perf` | Polyvalent / dup-sites (perf) | 115 / 115 | 1.631 | 1.391 | **+14.72%** (1.17x) | BIT-EXACT | — |
| `ANx_noAct` | Chemotaxis cluster (no local fcn) | 3,012 / 3,012 | 1.432 | 1.257 | **+12.20%** (1.14x) | BIT-EXACT | — |
| `test_comp_XML` | Compartmental | 957 / 957 | 0.118 | 0.108 | **+8.24%** (1.09x) | BIT-EXACT | — |
| `tlbr` | Polyvalent / dup-sites | 1,795 / 1,795 | 2.974 | 2.797 | **+5.96%** (1.06x) | BIT-EXACT | MATCH (`max\|z\|=1.44`) |
| `ANx` | Chemotaxis cluster + local fcns | 2,000 / 2,000 | 11.426 | 10.979 | **+3.92%** (1.04x) | BIT-EXACT | — |
| `e4` | Combinatorial multisite | 94,452 / 94,452 | 18.269 | 17.731 | +2.94% (1.03x) | BIT-EXACT | MATCH (`max\|z\|=1.39`) |
| `simple_system` | Small binding/signaling | 59,923 / 59,923 | 7.111 | 6.992 | +1.67% (1.02x) | BIT-EXACT | MATCH (`max\|z\|=1.79`) |
| `fceri_ji` | Large signaling complexes | 289,388 / 289,388 | 74.267 | 74.649 | -0.51% (0.99x) | BIT-EXACT | MATCH (`max\|z\|=1.16`) |
| `PushPull` | Enzymatic signaling | 86,684 / 86,684 | 11.217 | 11.296 | -0.70% (0.99x) | BIT-EXACT | MATCH (`max\|z\|=1.20`) |
| `CaOscillate_Func` | Global functional rates | 55 / 55 | 0.111 | 0.119 | -7.05% (0.008 ms noise) | BIT-EXACT | — |

#### Metal GPU `simulate_nfnext_gpu` (`mode="graph"`, Apple M5 Pro)

| Workload | Batch / Horizon | TotEvents (B/C) | Base `#19` (ms) | Candidate (ms) | Speedup vs `#19` | Parity vs Base |
|---|---|---:|---:|---:|---:|---|
| `tlbr_gpu` | B=32, `t=10.0` | 55,927 / 55,927 | 473.842 | 376.116 | **+20.62%** (1.26x) | BIT-EXACT |
| `simple_system_gpu` | B=256, `t=5.0` | 7,708,127 / 7,708,127 | 451.357 | 410.552 | **+9.04%** (1.10x) | BIT-EXACT |
| `PushPull_gpu` | B=128, `t=5.0` | 512,807 / 512,807 | 80.196 | 73.393 | **+8.48%** (1.09x) | BIT-EXACT |
| `e4_gpu` | B=64, `t=0.5` | 277,677 / 277,677 | 168.854 | 166.054 | +1.66% (1.02x) | BIT-EXACT |
| `clonal_gpu` | B=128, `t=10.0` | 99,020 / 99,020 | 13.039 | 13.140 | -0.77% (0.10 ms noise) | BIT-EXACT |

### Verification Summary
- **C++ CTest**: `1,051/1,051` passed (100%, 0 failures, 2.17s, including `architecture_layer_dependencies`, `bng3_nfnext_reference_tests`, `bng3_nfnext_bng_lowering_bridge`, and new regression tests for compiled local Arrhenius $\Delta G$, `SingleNodePerMatch` radius/complex-epoch local-function caches, `allSitesFree`/`isClosedComplex`/lazy `noBonds` init, and `TwoCompIndep` disjoint/overlapping topology).
- **Python NFnext & Metal GPU pytest suite** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_audit_loop3_nfnext_gpu.py`, `test_audit_wave2_nfnext.py`, `test_audit_r3_nf.py`, `test_h_r{1,2,3}_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`, `tests/validation/test_nfnext_boundary.py`): `240/240` passed (100%, 0 failures, 21.75s, including new `test_gpu_bidirectional_bfs_and_single_pass_species_observables`).
- **Oracle & stochastic parity**: `14/14` CPU + `5/5` Metal GPU **100% BIT-EXACT** single-seed parity vs stacked baseline `#19`; `6/6` compatible models (`egfr_net`, `fceri_ji`, `e4`, `PushPull`, `tlbr`, `simple_system`) match independent native `NFsim` across 32 seeds (`max|z| <= 1.79`).
- **Lint & diff hygiene**: `black --check --target-version py312` and `ruff check` passed on `tests/python/test_audit_loop3_nfnext_gpu.py`; `git diff --check` clean.

### Rejected / Deferred Experiments
- **Three-pass `initialize()` applied unconditionally to `!noBonds` models**: Splitting `IncrementalRuleIndex::initialize()` into separate `maxSlotForType`, `SingleNodeList`, and bond/connected passes regressed pre-bonded seed models (`ANx_noAct` -3.92%) by ~0.045 ms due to extra scans over `slots`. Restored the original single-pass loop for `!noBonds` while retaining the list-outer `noBonds` fast path (`9a04d42b`), lifting `ANx_noAct` to **+12.20%** and `ANx` to **+3.92%** (both bit-exact).
- **Next alternating focus**: **Network Generation & Pattern Matching** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`) to keep both surfaces balanced.

---

## 2026-12-25 — Network Generation, Canonicalization & Pattern Matching Pass (4 Optimizations)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-25`
- **Base**: `main` (`1e777d78`; no open `perf/daily-netgen-nfnext-*` PRs)
- **Deduplication note**: Alternates cleanly from the previous `NFnext` CPU & Metal GPU pass (`#21`, merged into `main`) back onto **Network Generation, Canonicalization & Pattern Matching** (`cpp/ast/Rxn.*`, `cpp/ast/SpeciesList.*`, `cpp/ast/ReactionRule.*`, `cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/engine/LegacyNetworkRuleKernel.*`, `cpp/engine/NetworkRulePlan.*`, `cpp/engine/NetworkGenerator.cpp`). Strictly clean-room inside BNG3 and scoped away from ODE/SSA solvers.
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`1e777d78`) and candidate worktrees
- **Methodology**: CPU call-stack sampling (`sample` at 1 ms across `e7_gen`, `egfr_net_gen`, `fceri_ji_gen`, `blbr_gen`, `Motivating_cBNGL`, and `isingspin_localfcn`, both before and after Opt 1–2), followed by isolated subprocess per-model warmup (1 run) + interleaved A/B/B/A timing (5 reps × 5 inner runs on small/medium models, 5 reps × 2 inner runs on `e6_gen`, 3 reps × 1 inner run on `e7_gen`, alternating order per rep), measuring `NetworkGenerator::generateNative` total C++ time (`BNG_NG_TIMING=1`), checking SHA-256 byte-exact `.net` parity against unmodified baseline `1e777d78`, and verifying exact species/reaction counts against independent `BNG2.pl`.

### Accepted Optimizations

1. **`0bebd683` — `perf(ast,netgen): zero-malloc RxnIndexList, compact ColdExtra, and inline compiled Rxn ctor`** (`cpp/ast/Rxn.hpp`, `cpp/ast/Rxn.cpp`, `tests/cpp/test_network_generator.cpp`)
   - Replaced `std::vector<std::size_t>` for `Rxn::reactants_` and `Rxn::products_` with a 24-byte `RxnIndexList` storing up to 2 species indices inline with zero heap allocation (spilling to heap `std::vector<std::size_t>` only when `size > 2`), eliminating 344k `malloc`/`free` pairs on `e7_gen`.
   - Outlined rarely-populated `originRuleNames_` and `delayExpression_` into a lazily allocated `ColdExtra*` (shrinking `sizeof(Rxn)` from 192 B to 160 B) and inlined the compiled lazy-label constructor, move constructor/assignment, and destructor in `Rxn.hpp`.
   - Added focused regression test covering inline (0/1/2) and overflow (3+) `RxnIndexList` copy/move/conversion and `ColdExtra` copy/move independence.
   - Individual interleaved gain vs `main`: `fceri_ji_gen` **+10.91%**, `e6_gen` **+5.96%**, `isingspin_localfcn` **+5.72%**, `e5_gen` **+5.29%**, `e7_gen` **+5.28%**, `blbr_gen` **+3.82%**, **10/10 Byte-EXACT**.

2. **`96ffa935` — `perf(netgen): singleton-anchored leaf CanonKey fast path, singleton-skip WL-1, and pruned symmetry search`** (`cpp/engine/CompiledSpeciesIndex.hpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Added an O(M) isomorphism-invariant fast path in `detail::computeExactCanonKey()` for `M >= 3` complexes whose repeated-type molecules are single-site leaves bonded to unique-type hubs (bypassing intrinsic site hashing, CSR construction, and WL-1 refinement on multisite hub complexes like `e5_gen`/`e6_gen`/`e7_gen`).
   - Built CSR adjacency directly from `sp.bonds` (skipping unbound sites), skipped singleton color classes inside `refineWL1CSR()`, added on-the-fly lexicographical prefix pruning in `emitDiscreteCanonKeyPrepackedPruned()` during symmetry search, and switched `hashCanonWords()` to 64-bit word folding.
   - Added focused regression test covering singleton-anchored degree-1 leaf permutation invariance and 6-molecule directed ring symmetry deduplication.
   - Cumulative interleaved gain (Opt 1–2) vs `main`: `e7_gen` **+24.52%**, `e6_gen` **+24.17%**, `e5_gen` **+23.43%**, `isingspin_energy` **+8.67%**, `isingspin_localfcn` **+8.01%**, `egfr_net_gen` **+5.88%**, `fceri_ji_gen` **+5.84%**, `Motivating_cBNGL` **+5.58%**, **10/10 Byte-EXACT**.

3. **`1e36836f` — `perf(netgen): canonical-slot matching, direct detached-leaf split, single-BFS split, and 16B CanonTable slots`** (`cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Tracked `CompactSpecies::allSitesCanonicalSlot` and `PatMol::allSitesFixedSlot` so `CompiledComplexRule::matchRecursive()` checks non-duplicate molecule sites directly at O(1) schema offsets without scanning `sm.siteCount` or recursing through `matchSitesRecursive()`.
   - Added zero-intermediate-copy `CompactSpecies::splitDetachedLeafDeletingBond()` for unary single-bond dissociation/catalysis (avoiding copying the reactant species into `scratchAgg_` before splitting), returned per-molecule component IDs from `splitComponentsReuse()` to eliminate two redundant `molsConnected()` BFS traversals, and shrank `FlatCanonTable::Slot` from 24 B to 16 B.
   - Added focused regression test covering canonical-slot vs non-canonical site order parity, simultaneous leaf+hub state-change dissociation, and 2+2 non-leaf dissociation.
   - Cumulative interleaved gain (Opt 1–3) vs `main`: `e7_gen` **+26.28%**, `e6_gen` **+24.92%**, `e5_gen` **+22.32%**, `isingspin_localfcn` **+10.12%**, `egfr_net_gen` **+10.21%**, `isingspin_energy` **+6.70%**, **10/10 Byte-EXACT**.

4. **`cf8f0e6d` — `perf(ast,netgen): pre-clone stoich/compartment pruning, two-watermark SpeciesList, and stack graph buffers`** (`cpp/ast/SpeciesList.*`, `cpp/ast/ReactionRule.*`, `cpp/engine/LegacyNetworkRuleKernel.*`, `cpp/engine/NetworkRulePlan.*`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/engine/NetworkGenerator.cpp`, `tests/cpp/test_network_generator.cpp`, `tests/cpp/test_reaction_rule_expansion.cpp`)
   - Split `SpeciesList::indexedUpTo_` into two watermarks (`exactIndexedUpTo_` for cheap exact-string dedup in `findExact()`, and `labelIndexedUpTo_` for lazy Nauty canonical labeling only on exact miss or label queries).
   - Hoisted Perl `interactingSet` compartment compatibility checks above `cloneGraphIntoTarget()` in `ReactionRule::buildReaction()`, added O(1) pre-clone `max_stoich` / `max_agg` pruning for pure bimolecular binding merges (with lazily cached per-species molecule counts in `NetworkGenerator::generateNative()`), and replaced per-call heap scratch vectors in `cloneGraphIntoTarget()` and `splitIntoSpeciesGraphsByMove()` with 128-entry stack buffers.
   - Added focused regression tests covering two-watermark compartmented `SpeciesList` dedup, pre-clone `max_stoich` pruning, and negative-limit pruning.

### Interleaved A/B/B/A Results (Cumulative vs Base `1e777d78`)

| Model | Class | Species / Rxns | Base `1e777d78` (ms) | Candidate (ms) | Speedup vs Base | `.net` Parity vs Base | `BNG2.pl` Oracle |
|---|---|---:|---:|---:|---:|---|---|
| `tlbr_gen` | Small / polyvalent | 19 / 29 | 0.361 | 0.349 | **+3.32%** (1.03x) | Byte-EXACT | MATCH (19/29) |
| `blbr_gen` | Medium / polyvalent | 20 / 92 | 1.035 | 0.643 | **+37.87%** (1.61x) | Byte-EXACT | MATCH (20/92) |
| `Motivating_cBNGL` | Compartmental | 78 / 354 | 1.120 | 1.033 | **+7.77%** (1.08x) | Byte-EXACT | MATCH (78/354) |
| `egfr_net_gen` | Large signaling | 356 / 3,749 | 3.016 | 2.808 | **+6.90%** (1.07x) | Byte-EXACT | MATCH (356/3,749) |
| `fceri_ji_gen` | Large signaling | 354 / 3,680 | 1.796 | 1.702 | **+5.23%** (1.06x) | Byte-EXACT | N/A (Perl error)* |
| `e5_gen` | Combinatorial multisite | 1,026 / 7,680 | 2.979 | 2.382 | **+20.04%** (1.25x) | Byte-EXACT | MATCH (1,026/7,680) |
| `e6_gen` | Large combinatorial | 4,098 / 36,864 | 16.689 | 12.457 | **+25.36%** (1.34x) | Byte-EXACT | — |
| `e7_gen` | Very large combinatorial | 16,386 / 172,032 | 84.338 | 62.237 | **+26.21%** (1.36x) | Byte-EXACT | — |
| `isingspin_localfcn` | Local functions | 64 / 496 | 0.685 | 0.596 | **+12.99%** (1.15x) | Byte-EXACT | MATCH (64/496) |
| `isingspin_energy` | Energy / Arrhenius | 64 / 480 | 0.542 | 0.498 | **+8.12%** (1.09x) | Byte-EXACT | MATCH (64/480) |

\* `fceri_ji_gen.bngl` exits nonzero under legacy `BNG2.pl`; BNG3 candidate output is byte-identical to BNG3 baseline `1e777d78`.

### Verification Summary
- **C++ CTest**: `1,055/1,055` passed (100%, 0 failures, 1.46s, including `architecture`, `dependency-ratchet`, `execution-boundary`, `energy`, `nfcore2`, `nfnext`, and new regression tests for `RxnIndexList`/`ColdExtra`, singleton-anchored leaf canonicalization + 6-ring symmetry, canonical-slot matching + direct detached-leaf catalysis + 2+2 non-leaf split, and two-watermark `SpeciesList` + pre-clone `max_stoich` pruning).
- **Python full `tests/python`**: `6,037` passed, `32` skipped, `2` xfailed, `0` regressions (the 2 environment-specific failures—`test_b18_jax_ssa_never_fires_zero_propensity_or_goes_negative` and `test_formal_lean_crnt_export_bridge`—are unchanged pre-existing local environment failures).
- **Oracle & `.net` parity**: `10/10` models are **Byte-EXACT** (SHA-256 identical) vs unmodified baseline `1e777d78`; `7/7` compatible models match independent `BNG2.pl` species and reaction counts exactly.
- **Diff & license hygiene**: `git diff --check` clean (no Python files modified); forbidden-attribution grep returned 0 matches.

### Rejected / Deferred Experiments
- **Sorting `CompactSpecies` sites by `compSlot` unconditionally in `ingest()`**: Deferred to avoid perturbing `.net` component printing order on models whose seed species list components in a different order than `molecule types` (`CompactSpecies::materializeGraph` emits component nodes in `sites` order); tracking `allSitesCanonicalSlot` preserves 100% byte-exact `.net` output while activating the O(1) direct-slot fast path on all canonical-order models.
- **Next alternating focus**: `NFnext` (`cpp/nfnext/` and Metal GPU `cpp/engine/gpu/NfnextMetalBackend.mm`) to keep both surfaces balanced.

---

## 2026-12-26 — Network-Free `NFnext` CPU Pass (4 Optimizations, Stacked on #35)

- **Branch**: `perf/daily-netgen-nfnext-2026-12-26`
- **Stacked Base**: `perf/daily-netgen-nfnext-2026-12-25` (`#35`, `1beeb181`)
- **Deduplication note**: Alternates cleanly from PR `#35` (4 Network Generation optimizations) onto CPU `NFnext` (`cpp/nfnext/include/nfnext/incremental_index.hpp`, `cpp/nfnext/src/generic_matcher.cpp`, `cpp/nfnext/src/from_bng.cpp`). Leaves `cpp/engine/gpu/NfnextMetalBackend.mm` untouched to remain strictly orthogonal to open PR `#36`, and stays strictly clean-room inside BNG3 away from ODE/SSA solvers.
- **Hardware**: Apple M5 Pro, 15 CPU cores, 24 GiB RAM (macOS, arm64, Apple clang 21.0.0)
- **Build configuration**: Identical Release builds (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`) in isolated baseline (`#35` @ `1beeb181`) and candidate worktrees
- **Methodology**: Phase-level microsecond profiling across 18 diverse NFnext models (measuring `initialize`, `sync`, propensity update, rule selection, rule apply, and observable evaluation), followed by per-model warmup and interleaved A/B/B/A timing (5 reps per model, 3 reps on `blbr`, alternating order per rep, isolated subprocess per arm) measuring pure `cpp.simulate_nfnext` wall time, verifying SHA-256 bit-exact single-seed parity vs unmodified baseline `#35` across all 18 models and 32-seed Welch z-score parity against independent native `NFsim` (`/Users/akutuva/Documents/BioNetGen/nfsim/build/NFsim` fed BNG-XML from `BNG2.pl`).

### Accepted Optimizations

1. **`eb4e0f2d` — `perf(nfnext): deduplicate SimpleBond/ConnectedPattern lists and optimize IncrementalRuleIndex sync`** (`cpp/nfnext/include/nfnext/incremental_index.hpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Deduplicated `registerSimpleBond()` and `registerConnectedPattern()` against already-registered lists (cutting `SimpleBondList` count in half on catalysis+dissociation pairs in `e4`, `e5`, `PushPull`) and added `findExistingSimpleBond()` (supporting reversed endpoints for pure count queries) and `findExistingConnectedPattern()`.
   - Precompiled inline 4-slot 8-byte `CompactNodeMatcher` constraints on `SingleNodeList`, `SimpleBondList`, and `ConnectedPatternList`, pre-indexed `conn_by_type_site_[type][site]` for `siteOnlyMask` dirty slots, added bitmask `same_name_mask` in `NodeSpec`, checked `bondAtOffset` first in `syncHalfBondKnownAliveType()`, and bulk-filled `noBonds` single-mentioned dup-site pools directly via resized pointers.
   - Added a zero-recursion `deterministic_tree` spanning-tree fast path in `syncConnectedAnchor()` covering non-dup patterns and bivalent 2-copy dup-site bridges (such as `Lig(l!1,l!2)` in `fceri_ji`/`fceri_fyn`), plus `single_match_dedup` early exit.
   - Added focused regression tests in `tests/architecture_contracts/nfnext/test_nfnext.cpp`.
   - Individual interleaved gain vs `#35`: `e5` **+18.45%**, `fceri_fyn` **+17.31%**, `ANx` **+16.74%**, `fceri_ji` **+16.55%**, `e4` **+16.23%**, `blbr` **+11.50%**, `PushPull` **+8.74%**, `simple_system` **+6.27%**, `egfr_net` **+5.84%**, **100% BIT-EXACT**.

2. **`e2dd454b` — `perf(nfnext): share existing index lists with observables and add O(N) countMatches fast paths`** (`cpp/nfnext/src/from_bng.cpp`, `cpp/nfnext/src/generic_matcher.cpp`, `tests/architecture_contracts/nfnext/test_nfnext.cpp`)
   - Bound non-hot `Molecules` observable terms to already-registered rule `SimpleBondList`/`ConnectedPatternList`s after rule registration (zero extra per-event sync cost, O(1) lookup at sample time).
   - Added O(N) zero-allocation fast paths in `GenericMatcher::countMatches()` for 2-node 0-bond `SameComplex` patterns (same-type ordered/interchangeable and distinct-type via packed epoch counters), 2-node 1-bond simple bonds, and 3..16-node non-dup connected bond patterns (min-population anchored spanning-tree count with `extra_bonds` cycle verification).
   - Added focused `countMatches` vs `enumerate().size()` regression tests in `tests/architecture_contracts/nfnext/test_nfnext.cpp`.
   - Cumulative interleaved gain (Opt 1–2) vs `#35`: `egfr_net` **+34.53%** (`12.907 ms -> 8.450 ms`), `ANx_noAct` **+31.41%** (`1.147 ms -> 0.787 ms`), `simple_system` **+15.74%**, **100% BIT-EXACT**.

3. **`0a3e9e46` — `perf(nfnext): prove static same-type TwoNodeIndep disjointness and extend incremental fast loop to global dynamic rules`** (`cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Added `nodesAreStaticallyDisjoint()` to prove static particle-disjointness for same-type `TwoNodeIndep` rules with contradictory `Free`/`Bound`, `State`, or compartment constraints (making `computeTwoNodeIncCount()` O(1) and skipping rejection sampling on `poly` and similar polymerization rules, and registering `ComplexPair` when `differentComplex` holds).
   - Extended the zero-allocation dirty-rule incremental fast loop (`allRulesStaticInc`) to cover global dynamic functional rates whose `Molecules` observable dependencies are backed by `incIndex` (with lazy 0/0 guard when `incCount == 0`), always-free `SingleNodeFactored`/`TwoNodeFactoredUnbound` rules, and direct zero-alloc `Create`/`Destroy`/`DestroyComplex` actions in `sampleAndApplyDirect`.
   - Added focused regression test `executesDisjointSameTypeAndDynamicGlobalIncFastPaths()` in `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`.
   - Cumulative interleaved gain (Opt 1–3) vs `#35`: `poly` **+77.17% (4.38x)** (`2.751 ms -> 0.628 ms`), `CaOscillate_Func` **+69.17% (3.24x)** (`25.453 ms -> 7.847 ms`), **100% BIT-EXACT**.

4. **`112a8240` — `perf(nfnext): add zero-alloc fast loop and compact Arrhenius bond evaluator for 1-node per-match rules`** (`cpp/nfnext/src/from_bng.cpp`, `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`)
   - Added a dedicated `allRulesSingleNodePerMatch` zero-allocation event loop for models whose rules are 1-node cached local Arrhenius or `SingleNodePerMatch` (mode 1/2) pure `SetSiteState` rules—eliminating per-event `matches` vector resets, `currentObservableValues` map clears, and 207k `Embedding` heap allocations, and adding direct 1-hop invalidation without BFS/stamp overhead when `maxInvRadius <= 1`.
   - Precompiled per-rule `CompactArrSideTerm` lists with a direct 1-constraint `fastBondPair` evaluator for bonded state-energy patterns (avoiding `SiteConstraint` vector chasing during $\Delta G$ evaluation).
   - Added focused regression test `executesSingleNodePerMatchFastLoopParity()` in `tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp`.

### Interleaved A/B/B/A Results (Cumulative vs Stacked Base `#35` `1beeb181`)

| Model | Class | Events (B/C) | Base `#35` (ms) | Candidate (ms) | Speedup vs `#35` | Parity vs `#35` | Native `NFsim` Oracle (N=32) |
|---|---|---:|---:|---:|---:|---|---|
| `poly` | Polymerization (`sameTypePair` disjoint) | 3,760 / 3,760 | 2.809 | 0.680 | **+75.78%** (4.13x) | BIT-EXACT | MATCH (`max\|z\|=1.09`) |
| `CaOscillate_Func` | Global functional rates | 105,756 / 105,756 | 25.415 | 7.963 | **+68.67%** (3.19x) | BIT-EXACT | N/A (NFsim XML) |
| `egfr_net` | Large signaling + observables | 26,134 / 26,134 | 13.148 | 8.710 | **+33.76%** (1.51x) | BIT-EXACT | MATCH (`max\|z\|=1.64`) |
| `ANx_noAct` | Chemotaxis cluster (no local fcn) | 1,173 / 1,173 | 1.149 | 0.813 | **+29.22%** (1.41x) | BIT-EXACT | — |
| `isingspin_energy` | Energy / Arrhenius (3x3 torus) | 103,518 / 103,518 | 48.488 | 36.475 | **+24.78%** (1.33x) | BIT-EXACT | N/A (energy) |
| `ANx` | Chemotaxis cluster + local fcns | 2,000 / 2,000 | 8.860 | 7.463 | **+15.77%** (1.19x) | BIT-EXACT | — |
| `simple_system` | Small binding/signaling | 60,952 / 60,952 | 6.705 | 5.670 | **+15.44%** (1.18x) | BIT-EXACT | MATCH (`max\|z\|=0.92`) |
| `fceri_fyn` | Large signaling complexes (Fyn) | 274,750 / 274,750 | 69.086 | 58.925 | **+14.71%** (1.17x) | BIT-EXACT | — |
| `e5` | Combinatorial multisite (5-site) | 46,869 / 46,869 | 8.267 | 7.165 | **+13.34%** (1.15x) | BIT-EXACT | — |
| `e4` | Combinatorial multisite (4-site) | 94,184 / 94,184 | 14.623 | 12.761 | **+12.73%** (1.15x) | BIT-EXACT | MATCH (`max\|z\|=2.18`) |
| `fceri_ji` | Large signaling complexes | 272,293 / 272,293 | 61.368 | 53.599 | **+12.66%** (1.14x) | BIT-EXACT | MATCH (`max\|z\|=1.73`) |
| `PushPull` | Enzymatic signaling | 88,146 / 88,146 | 9.419 | 8.592 | **+8.78%** (1.10x) | BIT-EXACT | MATCH (`max\|z\|=1.87`) |
| `isingspin_localfcn` | Local functions (3x3 torus) | 10,183 / 10,183 | 5.690 | 5.407 | **+4.97%** (1.05x) | BIT-EXACT | N/A (local fcn) |
| `tlbr` | Polyvalent / dup-sites | 3,104 / 3,104 | 3.639 | 3.583 | +1.53% (1.02x) | BIT-EXACT | MATCH (`max\|z\|=1.37`) |
| `tlbr_perf` | Polyvalent / dup-sites (perf) | 36 / 36 | 0.924 | 0.932 | -0.93% (0.008 ms noise) | BIT-EXACT | — |
| `blbr` | Polyvalent ring-closure (600k mols) | 175 / 175 | 24.801 | 25.188 | -1.56% (0.39 ms noise) | BIT-EXACT | — |
| `tlmr` | Polyvalent trivalent/monovalent | 9,766 / 9,766 | 3.695 | 3.772 | -2.07% (0.077 ms noise) | BIT-EXACT | — |
| `test_comp_XML` | Compartmental | 4,580 / 4,580 | 0.385 | 0.396 | -2.88% (0.011 ms noise) | BIT-EXACT | — |

### Verification Summary
- **C++ CTest**: `1,055/1,055` passed (100%, 0 failures, 2.07s, including `architecture_layer_dependencies`, `bng3_nfnext_reference_tests`, `bng3_nfnext_bng_lowering_bridge`, and all new regression tests).
- **Python NFnext & Metal GPU pytest suite** (`tests/python/nfnext`, `test_action_nfnext_and_units.py`, `test_audit_loop2_nfnext_gpu.py`, `test_audit_loop3_nfnext_gpu.py`, `test_audit_wave2_nfnext.py`, `test_audit_r3_nf.py`, `test_h_r{1,2,3}_stoch_nfnext.py`, `test_nfsim_nfnext_delays.py`, `tests/validation/test_nfnext_boundary.py`): `240/240` passed (100%, 0 failures, 20.50s).
- **Oracle & stochastic parity**: `18/18` CPU models **100% BIT-EXACT** (SHA-256 identical) vs stacked baseline `#35`; `7/7` compatible models (`egfr_net`, `fceri_ji`, `e4`, `PushPull`, `simple_system`, `tlbr`, `poly`) match independent native `NFsim` across 32 seeds (`max|z| <= 2.18`).
- **Diff & license hygiene**: `git diff --check` clean (no Python files modified); forbidden-attribution grep returned `0` matches.

### Rejected / Deferred Experiments
- **BFS bond-site filtering (`conn_bond_site_mask_`) in `IncrementalRuleIndex::sync()`**: Skipping non-pattern bond sites during connected-pattern BFS added ~+6.8% on `egfr_net`, but stopped baseline's unnecessary remove-and-re-add of unaffected anchors, permuting `ConnectedPatternList` storage order after `t > 1.0`. Deferred in favor of preserving **100% single-seed BIT-EXACT** parity across all 18 models (while `egfr_net` still achieved **+33.76% BIT-EXACT** via Commit 1 + Commit 2).
- **Next alternating focus**: **Network Generation & Pattern Matching** (`cpp/engine/`, `cpp/ast/`, `cpp/core/`) to keep both surfaces balanced.
