# BNG3 Daily Red-Team Ledger

Persistent log of daily adversarial bug-hunting and bug-fixing passes across `RuleWorld/BNG3`.

---

## 2026-12-17

- **Base**: `origin/main` (`6402d637`) — fresh stack (`PREV_PR=none`)
- **Branch**: `fix/daily-redteam-2026-12-17`
- **Hunted lanes**:
  - **Lane 3**: Compartments & cBNGL (3D/2D volume scaling, surface/volume transport, `@COMP:` vs suffix compartments, membrane-anchored complexes across ODE/SSA/PLA/PSA/NFcore/NFnext/writeSBML)
  - **Lane 2**: Network Generation, Symmetry & Pattern Matching (symmetry factors, `MatchOnce`, `DeleteMolecules`, `MoveConnected`, `include_reactants`/`exclude_products`, local functions, polyvalent bonds, bond rewiring)
  - **Targeted Lane 1**: Action state machine (`saveConcentrations`/`resetConcentrations`/`setConcentration`/`addConcentration`/`setVolume`/`parameter_scan`/`bifurcate`, expressions/builtins)
- **Open PRs deduplicated against**: #1137 (IDA Jacobian), #1139 (NFsim mratio/factorial), #1140/#1147–#1149 (PLA/PSA/NFsim/NFnext delays), #1142 (Euler/RK4 DAE), #1143 (JAX TFUN), #1144 (BNGsim adapter), #1145 (CP1252 parser), #1146/#1151 (exporter refactor), #1150/#1152 (netgen/NFnext perf), #1153–#1157 (WASM/interchange/MCP/atomizer), #1158 (CI).

### Fixed Bugs

1. **RT-2026-12-17-01 (High — `cpp/nfnext/src/from_bng.cpp`)**: NFnext silently teleports molecules across compartments and fails to match cross-compartment reactants when a non-prefix multi-molecule pattern annotates only a subset of its molecules.
   - **Minimal reproducers**:
     - Binding: `A(b)@PM + B(a) -> A(b!1)@PM.B(a!1) k` with `A@PM`, `B@EC`, `B@PM`, `B@CP` (and homodimer `A(b)@PM + A(b) -> A(b!1)@PM.A(b!1) k`).
     - Dissociation: `A(b!1)@PM.B(a!1) -> A(b)@PM + B(a) k` with `A(b!1)@PM.B(a!1)@EC` and `A(b!1)@PM.B(a!1)@CP`.
   - **Independent oracle comparison**:
     - `BNG2.pl` and BNG3 `ODE` agree to `0.00e+00`: in binding, `B` counts remain conserved (`B_pm=B_ec=B_cp=400.0`) and cross-compartment complexes form (`AB_pm=225.6, AB_ec_pm=61.2, AB_cp_pm=113.0`); in dissociation, `AB_pm_any` decays from `800.0` to `294.3` (`B_ec_free=252.8, B_cp_free=252.8`).
     - Before fix, `NFnext` (default `method=>"nf"`) teleported `B` into `@PM` (`B_pm=574.0, B_ec=336.0, B_cp=290.0, AB_ec_pm=0.0, AB_cp_pm=0.0`) and fired zero dissociations (`AB_pm_any=800.0, B_ec_free=0.0, B_cp_free=0.0`).
   - **Root cause**: `extractSpeciesCompartment` infers `pat.compartmentId()` from annotated molecules even when `pat.compartmentIsPrefix() == false`, and `Pattern::resolve()` populates `molecule.compartmentId` from `pat.compartment_`. Both `appendPattern()` and `effectiveMolComp()` in `cpp/nfnext/src/from_bng.cpp` inherited that inferred pattern compartment onto unannotated molecules in non-prefix patterns, adding spurious compartment constraints on reactants and emitting spurious `ActionKind::SetCompartment` transport actions on products.
   - **Fix commit**: `18109483` (`fix(nfnext): preserve wildcard molecule compartments in non-prefix patterns`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_17.py::test_nfnext_wildcard_product_preserves_molecule_compartments`
     - `tests/python/test_redteam_2026_12_17.py::test_nfnext_wildcard_reactant_matches_cross_compartment_complexes`

2. **RT-2026-12-17-02 (Medium — `cpp/actions/ActionDispatch.cpp`)**: Calling `saveConcentrations()` before `simulate({method=>"nf"})` unconditionally invokes `ensureNetwork()`, forcing subsequent `simulate({method=>"nf"})` calls onto NFcore and breaking `continue=>1`.
   - **Minimal reproducer**: `saveConcentrations("init")` followed by `simulate({method=>"nf",t_end=>2,n_steps=>4,seed=>42})` and `simulate({method=>"nf",t_end=>4,n_steps=>4,seed=>42,continue=>1})`.
   - **Independent oracle / cross-path comparison**: Without the leading `saveConcentrations("init")`, `simulate({method=>"nf"})` routes to NFnext and succeeds on `continue=>1` (9 rows, `t=0..4`). With `saveConcentrations("init")`, `ensureNetwork()` populated `network`, triggering the `network.has_value()` NFcore fallback guard and failing with `NFsim does not support 'continue' option`.
   - **Root cause**: `setConcentration` and `addConcentration` already checked `hasUpcomingNetworkFreeAction(actionsToExecute, loopIdx + 1)` to avoid calling `ensureNetwork()` before network-free runs, but `saveConcentrationsByLabel` lacked the same guard.
   - **Fix commit**: `675bd477` (`fix(actions): avoid forcing ensureNetwork on saveConcentrations before NFsim`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_17.py::test_save_concentrations_before_nf_does_not_break_nf_continue`
     - `tests/python/test_redteam_2026_12_17.py::test_save_and_reset_concentrations_before_nf_restores_seed_without_netgen`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **cBNGL ODE vs `BNG2.pl`** (all passed to `<= 1e-12`): 3D/2D volume scaling, surface/volume synthesis & trimolecular scaling, `@EC:A() -> @CP:A()` with and without `MoveConnected`, bidirectional `MoveConnected`, compartment wildcard rules, 3-compartment membrane-anchored complexes (`L@EC.R@PM.S@CP`), cross-compartment `DeleteMolecules`, 5-compartment hierarchy (`EC->PM->CP->NM->NU`), sibling organelles (`EM1/EN1`, `EM2/EN2`), algebraic compartment volume expressions updated via `setParameter`, `setVolume` across ODE/SSA/PLA/PSA/NF, compartment observables (`Species`/`Molecules`, `@COMP:`/`@COMP::`/suffix, stoichiometric quantifiers), compartment functional rates, compartment `include_reactants`/`exclude_reactants`, compartment-specific Arrhenius energy patterns.
- **Netgen, Symmetry & Pattern Matching vs `BNG2.pl`** (all passed to `<= 1e-9`): bivalent homodimer + ring closure symmetry, 4-member ring `A-B-A-B` symmetry, head-to-tail dimer/ring symmetry, trimolecular identical reactants, asymmetric state change / deletion / filters / compartments / `{MatchOnce}` / 2-arg local functions on identical reactant patterns, `include_reactants`/`exclude_reactants`/`include_products`/`exclude_products` (forward & bidirectional, multi-pattern, index 2 bond patterns), `DeleteMolecules` (partial, homodimer, 4-molecule hub, double bond, bidirectional), intramolecular `.` vs intermolecular `+`, bond rewiring/partner exchange, polyvalent double bonds, duplicate rule summing, `max_agg`, `max_stoich` hash, `Sat`/`MM`/`Hill` rates, `%tag` local functions (1-arg and 2-arg, bidirectional).
- **Cross-backend & Independent Oracles**: `writeSBML()` -> `libRoadRunner` on cBNGL/symmetry/functional/`if()`/`Sat`/`Hill`/fixed-species (all `< 6e-6`), `NetWriter` -> `readFile(.net)` -> ODE round-trip (`0.00e+00`), `writeXML()` -> native `NFsim` on local functions & compartments, `parameter_scan` & `bifurcate` vs `BNG2.pl`, NFnext/NFcore/SSA/PLA/PSA parity on cBNGL and Netgen models.
- **Documented BNG3 contracts verified (not bugs)**: `TotalRate` omitting compartment volume scaling (`A09-01`), `{MatchOnce}` proportional multiplicity weighting across distinct products, molecule-level `!+` wildcard enforcement (#1135), `R1-ODE-07` / `R2-ODE-10` `resetConcentrations()` session and `t_start` reset semantics.

---

## 2026-12-18

- **Base**: `origin/fix/daily-redteam-2026-12-18-df` (`95558586`) — stacked on `#1189`
- **Branch**: `fix/daily-redteam-2026-12-18`
- **Hunted lanes**:
  - **Lane 7**: Exporters & Cross-Backend Serialization (`PythonExportWriter`, `MatlabWriter`, `CppExportWriter`, `MexWriter`, `NetWriter`/`NetReader`, `SbmlWriter`, `XmlWriter`, and `python/bionetgen/jax_ode.py`)
  - **Lane 4 & non-NFnext Lane 5**: ODE/DAE/IDA analytical Jacobians, Euler/RK4 DAE manifold projection, `delay()` / `delay=tau` across ODE/SSA/PLA/PSA, and time-indexed `tfun` discontinuities
- **Open PRs deduplicated against**: #1189 (native event trigger piecewise-constant parameter factors, stack base), #1188 (NFnext perf), #1187 (MCP server), #1185 (C++ atomizer), #1161 (WASM Host ABI v1).

### Fixed Bugs

1. **RT-2026-12-18-01 (High — `cpp/engine/PsaSimulator.cpp`)**: `PsaSimulator::flushDueCompletions()` calls `rebuildPropensityTotals()` (which only re-sums the stale `a[]` array) without recomputing dependent reaction propensities `a[j]` and scaling factors `s[j]` after delayed completions modify species populations.
   - **Minimal reproducer**: `A() -> B() 20.0 delay=1.0`, `B() -> C() 5.0` starting from `A(0)=10`, simulated to `t_end=4.0` with `method=>"psa"`.
   - **Independent oracle comparison**: Exact analytical solution, native ODE, SSA, and PLA all yield `A(4)=0.0, B(4)=0.0, C(4)=10.0`. Before fix, PSA froze `B -> C` at zero propensity after `A` depleted and produced `B(4)=10.0, C(4)=0.0`.
   - **Root cause**: `flushDueCompletions()` updated `c[]` and called `rebuildPropensityTotals()` directly instead of re-evaluating `evalPropensity(jrxn, s[jrxn])` across `rxnUpdateRxn_[completedRxn]` for every completed reaction.
   - **Fix commit**: `4d70e45d` (`fix(psa): recompute dependent propensities after delayed reaction completions`).
   - **Regression test**: `tests/python/test_redteam_2026_12_18.py::test_psa_delayed_completion_updates_downstream_propensities`.

2. **RT-2026-12-18-02 (High — `cpp/engine/SimulationSession.hpp`, `cpp/engine/PlaSimulator.cpp`, `cpp/engine/PsaSimulator.cpp`, `cpp/engine/OdeIntegrator.cpp`)**: PLA and PSA store pending delayed reaction completions in a local stack priority queue and never persist or restore them via `network_.simulationSession`, silently losing all in-flight mass across `continue=>1`.
   - **Minimal reproducer**: `A() -> B() 1.0 delay=1.0` starting from `A(0)=200`, `simulate({method=>"pla"|"psa",t_end=>0.5,n_steps=>5,seed=>42})` followed by `simulate({method=>"pla"|"psa",t_end=>10.0,n_steps=>19,continue=>1,seed=>42})`.
   - **Independent oracle comparison**: Exact mass conservation requires `A(10) + B(10) = 200` (satisfied by ODE DDE to `4e-8` and SSA `continue=>1`). Before fix, both PLA and PSA dropped all 88 in-flight molecules at `t=0.5`, leaving `A(10) + B(10) = 112.0`.
   - **Root cause**: `PlaSimulator::simulate` and `PsaSimulator::simulate` already snapshotted/replaced `SimulationSession` for RNG state, but kept `pendingCompletions` local instead of serializing them (with multiplicity `count`) into `SimulationSession::pendingCompletions`.
   - **Fix commit**: `866167b8` (`fix(pla,psa): persist pending delayed completions across continue=>1`).
   - **Regression tests**: `tests/python/test_redteam_2026_12_18.py::test_pla_and_psa_preserve_delayed_completions_across_continue[pla|psa]`.

3. **RT-2026-12-18-03 (High — `cpp/io/PythonExportWriter.cpp`)**: `writeCPYfile()` emits runtime helper function definitions (`_bng_truthy`, `_bng_min`, `_bng_max`, etc.) before rendering reaction `delay=` expressions, causing exported Python DDE scripts whose `delay=` uses any helper builtin to crash with `NameError`.
   - **Minimal reproducer**: `A() -> B() k delay=if(flag, min(t1, t2), max(t1, t2))` exported via `writeCPYfile()`.
   - **Independent oracle comparison**: Native ODE DDE matches the analytical delayed exponential (`B(t) = 10*(1 - exp(-0.5*(t-1)))` for `t > 1`). Before fix, executing the exported `*_pyode.py` crashed with `NameError: name '_bng_truthy' is not defined` (and omitted `_bng_min`/`_bng_max`).
   - **Root cause**: `lagExprs` were rendered via `renderExprToPython(expandedDelay, ..., helpers)` after the `if (helpers.need...)` helper-emission block had already written to `py`.
   - **Fix commit**: `08803cbc` (`fix(io): emit Python export helpers referenced by reaction delay expressions`).
   - **Regression test**: `tests/python/test_redteam_2026_12_18.py::test_python_dde_export_emits_helpers_used_in_delay_expression`.

4. **RT-2026-12-18-04 (High — `cpp/io/PythonExportWriter.cpp`)**: Exported Python ODE/DDE scripts do not split integration at time-indexed `tfun(..., time, method=>"step")` discontinuity knots, causing adaptive SciPy integrators (`odeint` / `solve_ivp`) to step completely over narrow step pulses.
   - **Minimal reproducer**: `src() = tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], time, method=>"step")`, `0 -> A() src()`, exported with `writeCPYfile({t_end=>10,n_steps=>10,stiff=>1|0})`.
   - **Independent oracle comparison**: Exact analytical integral is `5.0`, and native CVODE yields `5.000000`. Before fix, exported Python scripts produced `0.0` for both `stiff=1` and `stiff=0`.
   - **Root cause**: `PythonExportWriter` recorded `_bng_tfun` table arrays in `calc_ratelaws` without collecting time-indexed step jump knots or splitting `simulate()` into smooth sub-intervals with left-limit right endpoints.
   - **Fix commit**: `2122e91d` (`fix(io): split Python ODE/DDE export integration at step-TFUN discontinuity knots`).
   - **Regression tests**: `tests/python/test_redteam_2026_12_18.py::test_python_export_respects_tfun_step_discontinuity_knots[1|0]`.

5. **RT-2026-12-18-05 (High — `python/bionetgen/jax_ode.py`)**: JAX ODE TFUN fails with `FileNotFoundError` on model-relative TFUN file paths and integrates across time-indexed `method=>"step"` discontinuity knots without splitting RK4 steps or using left-limits, causing severe numerical errors.
   - **Minimal reproducers**:
     - Relative file: `tfun('pulse.tfun', time, method=>"step")` inside a `.bngl` loaded from a non-CWD directory.
     - Narrow pulse: `tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], time, method=>"step")` with `t_end=10, n_steps=10`.
     - Grid-aligned jump: `tfun([2.0, 4.0], [3.0, 7.0], time, method=>"step")` with `t_end=5, n_steps=50`.
   - **Independent oracle comparison**: Native CVODE and exact analytical integrals give `5.0` (relative file), `5.0` (narrow pulse), and `19.0` (grid-aligned jump). Before fix, `simulate_jax_ode` raised `FileNotFoundError` on relative files, produced `33.3333` (`+567%` error) on the narrow pulse, and produced `19.0667` (`+0.067` error) on the grid-aligned jump.
   - **Root cause**: `_eval_expr` only checked `os.path.exists(tfun_path)` relative to CWD instead of `model.source_path`'s directory, and `simulate_jax_ode` ran a uniform `lax.scan` RK4 loop whose `k4` stage evaluated post-jump values at step boundaries and skipped interior sub-interval pulses.
   - **Fix commit**: `47ebee44` (`fix(jax): resolve relative TFUN files and split RK4 steps at step-TFUN knots`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_18.py::test_jax_ode_resolves_relative_tfun_file_from_model_directory`
     - `tests/python/test_redteam_2026_12_18.py::test_jax_ode_respects_step_tfun_discontinuity_knots_and_left_limit`

### Deferred / Reproduced Only

- **Step-TFUN knot splitting in MATLAB (`MatlabWriter.cpp`), C++ (`CppExportWriter.cpp`), and MEX (`MexWriter.cpp`) exporters**: Inspected generated outputs for narrow step-TFUN pulses; like `PythonExportWriter` prior to `2122e91d`, those three exporters embed the TFUN table arrays without explicit step-knot breakpoints. Deferred to a follow-up pass to keep this PR focused (5 verified fixes) and because MATLAB/MEX execution oracles are not installed locally for end-to-end runtime verification.

### Probed / Clean Surfaces

- **ODE Analytical Jacobians & Dense vs Sparse/GMRES CVODE** (`cpp/engine/OdeIntegrator.cpp`): `pow(A, B)` with state-dependent exponent, `A^1.5 + sqrt(A)` from `A(0)=0`, homodimer multiplicity functional rates (`Molecules` vs `Species`), stiff Robertson with `TotalRate` functional rates, `Sat`/`Hill`/`min`/`max`/`if`/`mratio`/`factorial` — all dense vs sparse agreed to `<= 1.01e-8`.
- **DAE Algebraic Rules across IDA (dense & sparse), RK4, and Euler** (`cpp/engine/OdeIntegrator.cpp`): nonlinear time-varying quadratic DAE (`Z^2 + Z - X - 1 - 0.5*t = 0`), negative algebraic variable (`Z = X - 5`), coupled 2-variable nonlinear DAE — all satisfied algebraic residual `<= 9.3e-12` and matched IDA dense within solver order tolerances.
- **SBML Export (`writeSBML`) vs `libRoadRunner`**: `rint`/`quotient`/`rem`/`factorial`/`^` associativity, inline linear & step `tfun`, `Sat`/`Hill`/`MM` (4-arg), nested logical `&&`/`!`/`^^`/`if` — all passed `<= 1.2e-8`.
- **`.net` Round-Trip (`NetWriter` -> `NetReader` -> ODE)**: consuming & catalytic `NonConsuming` delayed reactions, observable-indexed step `tfun`, `2^3^2` & `-2^2`, `Sat`/`Hill`/`MM`, compartments + `TotalRate` — all passed `<= 5e-13`.
- **XML Export (`writeXML`) vs Native `NFsim`**: bidirectional `%tag` local function and bivalent homodimer symmetry — both ran cleanly and matched BNG3 NF trajectories.
- **Delayed Reaction Edge Cases**: fixed species `$A` with `delay=tau` (ODE/SSA/PLA/PSA), compartment volume scaling with `delay=tau` (ODE exact `50/7` & `40.0`, SSA/PLA/PSA 30-run ensemble means consistent), ODE & SSA `continue=>1` with both `delay=tau` and `delay(expr, tau)`, fail-closed rejection of `delay(x, tau)` in PLA/PSA and consuming `NonConsuming` negative net stoichiometry.
- **JAX ODE**: observable-indexed linear `tfun` (`1.73e-4` vs native ODE) and math builtins (`rint`, `quotient`, `rem`, `2^3^2`, `-2^2`, `factorial`, `mratio`: `5.51e-6` vs native ODE).


## 2026-12-19

- **Base**: `origin/fix/daily-redteam-2026-12-19-df` (`decf5336`) — stacked on `#1202`
- **Branch**: `fix/daily-redteam-2026-12-19`
- **Hunted lanes**:
  - **Lane 9**: ASan / UBSan Native C++ Fuzzing (`build-asan` with `-fsanitize=address,undefined -fno-omit-frame-pointer`: full CTest, core pytest suites under ASan/UBSan, structured & mutational fuzzing of `bng_cpp` and `_bionetgen_cpp` across BNGL, `.net`, BNG-XML, SBML, TFUN, BNGIR, NFcore/NFnext, PLA/PSA, RuleMonkey, HPP, exporters, and math builtins)
  - **Lane 8**: Python API, CLI & Bindings (`identifiability.py`, `petab.py`, `bngir.py`, `modelapi/sympy_odes.py`, `modelapi/bngmodel`, `gsa.py`, `scan.py`, `sensitivity.py`, `cli.py`, `model.py`, `compat/runner.py`, `simulator/`, `crnt.py`)
- **Open PRs deduplicated against**: #1203 (XppOdeWriter, ResolvedExpressionMathML, NetReader, BpslEvaluator), #1202 (SBML atomizer delay constant-folding, stack base), #1201/#1199 (NFnext & C++ atomizer perf), #1200 (C++ analysis math), #1198 (Playground analysis/MCP ports), #1193 (netgen/core perf), #1190 (2026-12-18 red-team pass: PLA/PSA delays, PythonExportWriter, jax_ode).

### Fixed Bugs

1. **RT-2026-12-19-01 (High — `python/bionetgen/identifiability.py`)**: `extract_symbolic_ode_system()` and `structural_identifiability()` with default `parameters=None` include derived BNGL parameters (e.g., `k2 = 3 * k1`, `A0 = 20 * k1`, `k_prod = k1 * k2`, `V2 = 3 * V0`, `k1 = exp(a)`) as independent free symbols instead of symbolically expanding them in terms of free parameters, causing base parameters to disappear from the ODEs and be falsely classified as `non_identifiable` (and silently bypassing non-rational derived-parameter guards).
   - **Minimal reproducers**:
     - `k1 0.5`, `k2 3 * k1`, `A0 20 * k1`, `A() A0`, `A() -> B() k2` with default `structural_identifiability(model)`.
     - `k1 0.2`, `k2 0.5`, `k_prod k1 * k2`, `X() -> 0 k_prod` and `V0 2.0`, `V2 3 * V0`, `CP 3 V2` and `a 1.0`, `k1 exp(a)` with default `parameters=None`.
   - **Independent oracle comparison**: Exact analytical solution `B(t) = 20*k1*(1 - exp(-3*k1*t))` uniquely determines `k1` (`globally_identifiable`). Before fix, `structural_identifiability(model)` returned `k1: non_identifiable`, `k2: globally_identifiable`, `A0: globally_identifiable`, and silently accepted `k1 = exp(a)` instead of raising `UnsupportedModelError`.
   - **Root cause**: When `parameters is None`, `target_param_names` defaulted to `[p.name for p in model.parameters]`, placing every derived parameter into `target_param_set` so `raw_fixed` was empty and derived expressions were never substituted.
   - **Fix commit**: `533a5285` (`fix(identifiability): expand derived parameters by default instead of treating them as independent targets`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_19.py::test_identifiability_default_parameters_expands_derived_parameters`
     - `tests/python/test_redteam_2026_12_19.py::test_identifiability_default_parameters_product_derived_volume_and_nonrational_guard`

2. **RT-2026-12-19-02 (High — `python/bionetgen/petab.py`)**: In PEtab v1 `evaluate_nll()` with `preequilibrationConditionId`, BNGL parameter overrides applied during preequilibration (`pre_id`) permanently leak into the simulation condition (`sim_id`) whenever a parameter overridden in `pre_id` is absent from `parameters.tsv` and left empty in `sim_id` (and derived parameter formulas overwritten in `pre_id` are never restored).
   - **Minimal reproducer**: `0 -> A() k_prod (1.0)`, `A() -> 0 k_deg (0.5)`; `pre_c` sets `k_prod = 10.0` (`A_ss = 20.0`), `sim_c` leaves `k_prod` empty (nominal `1.0`), measured at `t = 2.0` (plus derived `k_prod = 2 * k_base` with empty vs `NaN`).
   - **Independent oracle comparison**: Exact analytical trajectory `A(2.0) = 2.0 + 18.0 * exp(-1.0) = 8.62182994` (and `8.0 + 12.0 * exp(-1.0) = 12.41455329` for derived restore). Before fix, `petab.evaluate_nll()` returned `20.00000000` (`+132%` error).
   - **Root cause**: `_apply_param_overrides(model, pre_params, pre_override_keys)` mutated `model` in-place; transitioning to `sim_id` only updated keys present in `sim_params` without restoring `model.snapshot_parameters()` first.
   - **Fix commit**: `d4488ba4` (`fix(petab): restore baseline model parameters after PEtab v1 preequilibration`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_19.py::test_petab_v1_preequilibration_does_not_leak_overrides_into_simulation_condition`
     - `tests/python/test_redteam_2026_12_19.py::test_petab_v1_preequilibration_nan_retains_pre_value_and_empty_restores_derived_formula`

3. **RT-2026-12-19-03 (High — `python/bionetgen/petab.py`)**: In both PEtab v1 (`preequilibrationConditionId`) and PEtab v2 (`time = -inf` preequilibration), `evaluate_nll()` continues the simulation phase from `t_start = t_offset` (where `t_offset` is the preequilibration elapsed time, up to `1e4`) instead of resetting `time` to `0.0`, causing time-dependent rate laws (`time`, `tfun(..., time)`, etc.) to evaluate at `t_offset + t` rather than `t`.
   - **Minimal reproducer**: `inp() = k_prod * (1 + if(time >= 1.0, 1.0, 0.0))`, `0 -> A() inp()`, `A() -> 0 0.5`; preequilibrate at `k_prod = 0.0`, then simulate at `k_prod = 1.0` to `t = 0.5` and `t = 1.5` in both PEtab v1 and PEtab v2.
   - **Independent oracle comparison**: Exact analytical solution at `t = 0.5` is `2*(1 - exp(-0.25)) = 0.44239843`. Before fix, both PEtab v1 and v2 returned `0.88479686` (`+100%` error) because `time` started at `t_offset >= 1.0`.
   - **Root cause**: `evaluate_nll()` and `_evaluate_nll_v2()` left `t_offset = float(pre_res["time"][-1])` and ran the simulation phase with `continue_simulation=True` from `t_offset` instead of transferring preequilibrated species amounts via `_cpp.continue_simulation_from(net, net)` and resetting the ODE clock via `_cpp.reset_simulation(net)`.
   - **Fix commit**: `19bfa810` (`fix(petab): reset simulation time clock to zero after PEtab v1 and v2 preequilibration`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_19.py::test_petab_v1_and_v2_preequilibration_resets_simulation_time_clock_to_zero`

4. **RT-2026-12-19-04 (High — `python/bionetgen/petab.py`)**: PEtab v1 and v2 `evaluate_nll()` fail with `PEtabError: Unknown symbol '<param>'` whenever `observableFormula` or `noiseFormula` references a BNGL model parameter (including derived model parameters or PEtab v2 mapped aliases) not repeated in `parameters.tsv` or `conditions.tsv`.
   - **Minimal reproducer**: BNGL model with `k_base 1.0`, `scale_derived 3.0 * k_base`, `sigma_bngl 0.25`, condition `k_base = 2.0`, `observableFormula = scale_derived * Atot` (or mapped `pe_scale * Atot` in v2), `noiseFormula = sigma_bngl`.
   - **Independent oracle comparison**: Exact analytical simulated value is `6.0 * 4.0 * (1 - exp(-1.0)) = 15.17089341` with `sigma = 0.25`. Before fix, both PEtab v1 and v2 raised `PEtabError: Unknown symbol 'scale_derived'`.
   - **Root cause**: Formula evaluation `env` was populated exclusively from `sim_params` / `current_params` rather than merging evaluated BNGL model parameters (`_model_param_env(model)`).
   - **Fix commit**: `a89e4d41` (`fix(petab): expose evaluated BNGL model parameters to PEtab observable and noise formulas`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_19.py::test_petab_v1_and_v2_formulas_resolve_bngl_model_and_derived_parameters`

### Deferred / Reproduced Only

- **BNGIR v0.2 stoichiometric count-relation observables on non-bare patterns (`python/bionetgen/bngir.py:1666-1678`)**: Valid canonical BNGL observable filters such as `Species Dim A(b!+)==2`, `Species TwoPhos A(s~p)==2`, `Species GeqOne A(s~p)>=1`, `Species CompA @CP:A(b)==1`, and `Species ComplexOne A(b!1).B(a!1)==1` are accepted by `BNG2.pl` (`rc=0`), BNG3's native parser/netgen/ODE, and BNGIR v0.1 (`0.0` round-trip diff), but `to_bngir(..., version="0.2")` and `semantic_equal()` reject them with `ValueError: count relation '==' requires a bare molecule pattern`. Deferred without altering behavior because an existing unit test (`tests/python/test_bngir_structural_helpers.py::test_v02_refuses_sited_count_relation_patterns`) explicitly asserts that rejection, requiring a maintainer contract decision on relaxing that v0.2 schema rule.

### Probed / Clean Surfaces

- **Lane 9 ASan + UBSan (`build-asan`, `-fsanitize=address,undefined -fno-omit-frame-pointer`)**:
  - Full C++ CTest under ASan+UBSan: **1010/1010 passed** (`0` sanitizer errors).
  - Core pytest suites under ASan+UBSan (`DYLD_INSERT_LIBRARIES=libclang_rt.asan_osx_dynamic.dylib`): **181/181 passed** (`0` sanitizer errors) across `test_audit_2026_12_01_nf`, `test_audit_2026_12_07_nfsim_rnf`, `test_audit_loop2_nfcore`, `test_audit_loop3_nfcore`, `test_audit_loop2_ode_events`, `test_audit_loop2_writers_sbml`, `test_native_events`, and `test_delayed_simulation_api`.
  - Structured & mutational fuzzing of `bng_cpp` (3 waves: extreme float/int counts & seeds across ODE/SSA/PLA/PSA/NFcore/NFnext/RuleMonkey, malformed `pla_config`/`poplevel`, math builtins `rem`/`quotient`/`factorial`/`mratio`/`rint`/`pow`/`if`/`tfun`, malformed `.net`/`.tfun` files, compartment cycles/zero-volume, HPP, all exporters & `visualize`, cyclic params/funcs, and 120 random byte/token-mutated BNGL files): **0 crashes / 0 ASan / 0 UBSan hits**.
  - Structured & mutational fuzzing of `_bionetgen_cpp` pybind11 bindings under ASan+UBSan (`convert_bng_xml_to_bngl` on 75 mutated BNG-XML inputs, `io.read_sbml`/`parse_sbml_ir`/`read_from_string_with_diagnostics`/`mathml_to_formula_xml` on 67 mutated SBML inputs, `_model_from_bngir_v02`, `analysis.network_metrics_adjacency`, mismatched `(model, network)` solver calls, `simulate_batch_ssa_cpu`, `viz.*`, `evaluate_math_builtin`, `evaluate_real_root`, `evaluate_static_arithmetic`, `io.format_bngl`): **0 crashes / 0 ASan / 0 UBSan hits**.
- **Lane 8 Python API, CLI & Bindings**:
  - `bionetgen.modelapi.sympy_odes.export_sympy_odes`: derivative parity vs native ODE (`<= 1e-5` rel) on nested & reverse-order user functions, `Sat`/`Hill`/`MM`, `if`/`min`/`max`/`&&`/`||`/`^^`/`!`/`rint`/`rem`/`quotient`/`factorial`/`mratio`, 2-arg local functions, `TotalRate` homodimers, and reverse-order derived parameters.
  - `bionetgen.modelapi.bngmodel` & `bionetgen.run` / `compat.runner` & `setup_simulator("libRR")`: round-trip & mutation parity (`<= 2.2e-7`) across compartments, modifiers, `MoveConnected`, local functions, `delay=`/`NonConsuming`, `Arrhenius`, `{MatchOnce}`, `Sat`/`MM`/`Hill`, `tfun`, and `include_products`/`exclude_products`.
  - `BioNetGenModel.set_parameter`, `set_seed_species_amount`, `add_reaction_rule`/`remove_reaction_rule`, `move_species_to_compartment`: cache invalidation & export parity (`0.00e+00` ODE/NF/`to_bngl`/`to_bngir`, `<= 3.2e-6` `write_sbml` -> `libRoadRunner`).
  - `parameter_scan`, `parameter_scan_2d`, `sensitivity_analysis`, `global_sensitivity` (Sobol & Morris): exact analytical & serial-vs-parallel parity including derived parameters, compartment volumes, and formula restoration after scanning derived parameters.
  - `bionetgen.bngir` v0.1/v0.2 round-trip & `semantic_equal`: verified on compartments, `DeleteMolecules`, `MoveConnected`, `{MatchOnce}`, `NonConsuming`, fixed species, energy patterns, and 2-arg local functions.
  - `bionetgen.cli`: verified `check`, `run`, `export`, `info`, `scan`, `sensitivity`, `visualize`, `notebook`.

---

## 2026-12-20

- **Base**: `origin/fix/daily-redteam-2026-12-20-df` (`707e29d8`) — stacked on `#1214`
- **Branch**: `fix/daily-redteam-2026-12-20`
- **Hunted lanes**:
  - **Lane 6**: SBML Atomizer Import/Export & Round-Tripping (`cpp/atomizer/`, `cpp/io/SbmlWriter*`, `cpp/io/SbmlMultiWriter*` vs `libRoadRunner`, `libsbml`, and analytical oracles)
  - **Lane 1**: Parser, Lexer, Expressions & Actions (`cpp/parser/`, `cpp/ast/Expression.cpp`, `cpp/actions/` vs `BNG2.pl` and analytical oracles)
  - **Targeted Lane 5**: Stochastic & Network-Free Solvers (SSA, NFnext, NFcore, RuleMonkey, HPP vs ODE and native `NFsim`)
- **Open PRs deduplicated against**: #1214 (base: piecewise dense Jacobian in `OdeIntegrator`), #1213/#1212/#1211/#1210/#1199/#1193 (NetGen/NFnext perf), #1209 (WASM host ABI), #1207 (lint/CI), #1206 (FIM JSON), #1204 (`fix/daily-redteam-2026-12-19`: `identifiability.py`, `petab.py`, `to_chars_compat.hpp`), #1203 (`XppOdeWriter`, `ResolvedExpressionMathML`, `NetReader`, `BpslEvaluator`), #1200 (`cpp/analysis/*`), #1190 (`fix/daily-redteam-2026-12-18`: PLA/PSA delays, `PythonExportWriter`, `jax_ode`).

### Fixed Bugs

1. **RT-2026-12-20-01 (High — `cpp/atomizer/events.cpp`)**: Mixed fixed-time/scheduled SBML events and state-dependent SBML events split across imperative `begin actions` and native `begin bng3_events` silently drop `t=0` event cascades and invert priority ordering at shared execution timestamps.
   - **Minimal reproducers**:
     - `t=0` cascade: `E1` (`S1 > 5`, `initialValue="false"`, firing at `t = 0`) sets `S2 = 10`; `E2` (`S2 > 5`, `initialValue="true"`) sets `S3 = 42`.
     - Shared-time priority inversion: `E_time` (`time >= 1.0`, `priority = 1`) sets `S2 = 10` while `E_state` (`S1 < 6.065306597126334`, `priority = 10`, `useValuesFromTriggerTime="false"`, crossing at `t = 1.0`) sets `S2 = S2 * 3` (initial `S2 = 1`).
   - **Independent oracle comparison (`libRoadRunner` 2.10.0)**:
     - Cascade: `libRoadRunner` yields `S3 = 42.0`; BNG3 before fix yielded `S3 = 0.0` (100% error) because imperative `setConcentration("S2", "10")` ran before `simulate()`, hiding the `false -> true` edge of `S2 > 5` from `bng3_events`.
     - Priority: `libRoadRunner` yields `S2 = 10.0` (`E_state` executes first at priority 10 setting `S2 = 3`, then `E_time` executes second at priority 1 setting `S2 = 10`); BNG3 before fix executed imperative `E_time` first and `E_state` second, yielding `S2 = 30.0` (200% error).
   - **Root cause**: `cpp/atomizer/events.cpp` kept scheduled imperative `setConcentration`/`setParameter` actions alongside `begin bng3_events` even when a scheduled event fired at `t = 0` or carried an explicit `<priority>`, causing imperative actions to execute before native `bng3_events` initialization or out of priority order.
   - **Fix commit**: `6e090c13` (`fix(atomizer): unify mixed scheduled and native SBML events in native runtime`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_20.py::test_sbml_cascading_t0_event_into_state_event`
     - `tests/python/test_redteam_2026_12_20.py::test_sbml_mixed_time_and_state_event_priority_ordering`

2. **RT-2026-12-20-02 (High — `cpp/atomizer/events.cpp`)**: Simultaneous fixed-time SBML events with read-after-write hazards silently fold stale pre-priority values into static imperative `setConcentration`/`setParameter` actions.
   - **Minimal reproducer**: Two events at `time >= 1`: `E_high` (`priority = 10`) sets `S1 = S1 * 3`, `E_low` (`priority = 1`) sets `S1 = S1 + 10` (both `useValuesFromTriggerTime="false"` and `"true"`), followed by `E_later` at `time >= 2` setting `S1 = S1 * 2` (with initial `S1 = 1`).
   - **Independent oracle comparison (`libRoadRunner` 2.10.0)**:
     - With `useValuesFromTriggerTime="false"`: `libRoadRunner` yields `S1(1.5) = 13.0`, `S1(2.5) = 26.0`; BNG3 before fix folded both against `S1(0)=1` and emitted `setConcentration(S1, "3"); setConcentration(S1, "11")`, yielding `11.0` and `6.0`.
     - With `useValuesFromTriggerTime="true"`: `libRoadRunner` yields `S1(1.5) = 11.0`, `S1(2.5) = 22.0`; BNG3 before fix recorded `scheduled_values` in XML order rather than priority order, so `E_later` folded against `3.0` instead of `11.0`, yielding `S1(2.5) = 6.0`.
   - **Root cause**: `synthesize_event_actions` folded simultaneous fixed-time event RHS expressions against strictly earlier `scheduled_values` (`et < time_value`) prior to priority sorting and recorded simultaneous writes in declaration order.
   - **Fix commit**: `84d36ff6` (`fix(atomizer): defer simultaneous execution-time SBML events with read-after-write hazards`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_20.py::test_sbml_simultaneous_fixed_time_events_eval_at_exec_time[false]`
     - `tests/python/test_redteam_2026_12_20.py::test_sbml_simultaneous_fixed_time_events_eval_at_exec_time[true]`

3. **RT-2026-12-20-03 (Medium-High — `cpp/parser/BNGAstVisitor.cpp`, `cpp/parser/ParseBngl.hpp`, direct `species_def()` callers)**: BNG3 rejects dozens of `BNG2.pl`-valid molecule, compartment, and observable names colliding with BNGL lexer keywords (`min`, `max`, `if`, `sin`, `time`, `ode`, `type`, `model`, `species`, `rules`, `end`, `delay`, `tfun`, etc.), and `normalizeTfunSyntax` mis-rewrites a molecule named `tfun(a)` as a `TFUN(...)` rate-law call.
   - **Minimal reproducers**: Models declaring molecules `min(a)`/`tfun(a)`/`end(a)`, compartments `min`/`end`/`delay` (including parent compartments and `setConcentration("@min:type(a)", 20)`), and observables `ode`/`min`/`end` (including references inside `begin functions`).
   - **Independent oracle comparison (`BNG2.pl` + closed-form ODE)**: Across a 50-keyword differential sweep against `BNG2.pl`, BNG3 previously failed on 39 molecule names, 46 compartment names, and 47 observable names where `BNG2.pl` succeeded; after the fix, `BNG2=OK / BNG3=FAIL` dropped to `0` across all 5 roles (`mol`, `comp`, `obs`, `param`, `func`) and ODE trajectories match exact analytical solutions to `< 1e-5`.
   - **Root cause**: `normalizeKeywordIdentifiersAndFunctions` only scanned `begin parameters` and `begin functions`, `normalizeTfunSyntaxImpl` rewrote `tfun(...)` without checking whether `tfun` was declared as a molecule type, `parseBlockTransition`/`isBlockBoundary` mistook `end <dim> <vol>` inside `begin compartments` for a block terminator, and direct `BNGParser::species_def()`/`observable_pattern()` re-parsers in `OdeIntegrator`, `NFinput_fromAst`, `ActionDispatch`, `InMemoryActionExecutor`, `BngsimAdapter`, `PopulationMappingRule`, and `HybridModelGenerator` re-parsed unmangled pattern strings without mangling keyword molecule/compartment tokens.
   - **Fix commit**: `1e52ba88` (`fix(parser): allow BNG2-valid keyword names for molecules, compartments, and observables`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_20.py::test_parser_accepts_bng2_keyword_molecule_names` (10 cases)
     - `tests/python/test_redteam_2026_12_20.py::test_parser_accepts_bng2_keyword_compartment_names` (10 cases)
     - `tests/python/test_redteam_2026_12_20.py::test_parser_accepts_bng2_keyword_observable_names` (10 cases)
     - `tests/python/test_redteam_2026_12_20.py::test_parser_keyword_observable_in_function_and_rule`
     - `tests/python/test_redteam_2026_12_20.py::test_parser_keyword_parent_compartment_and_set_concentration`

4. **RT-2026-12-20-04 (Medium-High — `cpp/parser/BNGAstVisitor.cpp`)**: BNG3 rejects 21 `BNG2.pl`-valid parameter names colliding with structural, rate-law, action, or rule-modifier BNGL keywords (`Species`, `Molecules`, `DeleteMolecules`, `MoveConnected`, `MatchOnce`, `include_reactants`, `Sat`, `Hill`, `Arrhenius`, `simulate`, `setParameter`, etc.), and naive keyword mangling in reaction rules would clobber trailing rule modifiers sharing the same name.
   - **Minimal reproducers**: Parameters named `Species`/`Molecules` alongside `Species`/`Molecules` observables, and `DeleteMolecules`/`MoveConnected`/`TotalRate` alongside `A(b!1).B(a!1) -> B(a) DeleteMolecules DeleteMolecules`.
   - **Independent oracle comparison (`BNG2.pl` + closed-form ODE)**: `BNG2.pl` accepted all 21 structural/modifier/rate-law/action parameter names and produced exact trajectories; after the fix, `BNG2=OK / BNG3=FAIL` is `0` across all 43 tested structural keywords and all trajectories match analytical/`BNG2.pl` solutions to `< 1e-5`.
   - **Root cause**: `isBlockedParamKeyword` used an incomplete hardcoded lowercase list instead of checking whether `BNGParser::param_name()` accepts the identifier, and `ScanBlock::ReactionRules` mangled the entire post-product tail instead of splitting `rate_law` from trailing `rule_modifiers*`.
   - **Fix commit**: `92765f9a` (`fix(parser): support parameter names colliding with structural BNGL keywords`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_20.py::test_parser_structural_keyword_param_with_observables`
     - `tests/python/test_redteam_2026_12_20.py::test_parser_rule_modifier_keyword_param_with_modifier`
     - `tests/python/test_redteam_2026_12_20.py::test_parser_rate_law_and_action_keyword_params` (7 cases)

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 6 — SBML Atomizer Import & Export vs `libRoadRunner`, `libsbml`, & analytical oracles**:
  - Events (`<= 1e-7`): `useValuesFromTriggerTime="false"` with delay, `persistent="false"` cancellation and 3x re-triggering, `initialValue="false"` with delay, re-entrant delayed events (2 instances in flight), execution-time dynamic priority with delay, high-priority event cancelling low-priority `persistent="false"` event, simultaneous event swaps (`S1<->S2`, `k1<->k2`), dynamic compartment volume + concentration species + event, simultaneous compartment-size + concentration assignment, `speciesReference` stoichiometry event assignment, event + `conversionFactor`, event jump preserved in `delay()` history.
  - Rules, `initialAssignment`, MathML, fast reactions & units (`<= 1e-9`): `rateRule` on concentration species in dynamic compartment, `assignmentRule` overriding compartment size at `t=0` and reverse-order chains, `initialAssignment` on compartment/stoichiometry/concentration species, `delay()` on composite/concentration/state-dependent `tau`/`csymbol time`, `rateOf()` in `rateRule` & `assignmentRule`, `csymbol avogadro`, 0-arg `functionDefinition` and param shadowing species ID, 0D compartments, autocatalytic & fractional stoichiometries, `constant="true"` species in reactions, `kineticLaw` referencing `speciesReference` ID, `fast` reactions (unimolecular, bimolecular nonlinear, homodimer `2A<->B`, 2 coupled fast chain, concentration species in non-unit compartment; fast+event explicitly refused), unit normalization (`mmol`/`mL`/`min`/`item`/`uL`; mixed incompatible units explicitly refused).
  - SBML `comp`, `multi`, `arrays` packages vs `libsbml` `CompFlatteningConverter` + `libRoadRunner`: `timeConversionFactor` & `extentConversionFactor`, `replacedElement` with `conversionFactor`, `replacedBy`, `ports`, `deletion` (reactions and events via `metaIdRef`), 2-level nested submodels, `delay()` & `rateOf()` with `timeConversionFactor`, hand-crafted SBML-multi `subListOfSpeciesFeatures` (`relation="or"`), 1D & 2D arrays with arithmetic indices, `<vector>` `initialAssignment`, arrayed events & `rateRule`s.
  - SBML Export (`writeSBML` & `writeSBMLMulti`, `0` `libsbml` errors, `<= 1e-8` vs `libRoadRunner` / round-trip): `TotalRate` homodimers & compartments, `Sat`/`MM`/`Hill`, `tfun` (linear & step), local functions, derived compartment volumes, time-dependent parameters, post-`setParameter`/`setVolume`/`setConcentration` state, `Species` count-filter observables, multi-arg `min`/`max`/`sum`/`avg`/`sign`/`floor`/`ceil`/`rem`/`quotient`/`rint`/trig/hyperbolic/modulo/XOR/`log2`/factorial, `bng3_events` export (L2 and L3V2 with delay/priority/`initialValue=false`/param assignments), `writeSBMLMulti` round-trip on single-compartment 3D & wildcards (clean refusals on energy patterns, `mratio`, `DeleteMolecules`, non-ground `Species` obs).
- **Lane 1 — Parser, Expressions & Actions vs `BNG2.pl`** (`<= 1e-11`): `setParameter` (derived params, expressions, seed species, compartment volume), `saveParameters`/`resetParameters`, `setConcentration`/`addConcentration` (complexes, compartments, generated species, fixed `$` species, symbolic vs numeric overrides, post-`setParameter`), `saveConcentrations`/`resetConcentrations` (named labels + `setParameter`), `setVolume` + `continue=>1`, `parameter_scan` (`reset_conc=>0/1`, `log_scale=>1`, `par_scan_vals`, compartment volume scan), `bifurcate`, `quit()`, `stop_if` + `print_on_stop`, `sample_times`, `substanceUnits("Concentration")`, `readFile(.net)` + `setParameter` + `simulate`, `writeModel({evaluate_expressions=>1})`, `Sat`/`MM`, zero-arg functions without parens, parameter named `t`.
- **Targeted Lane 5 — Stochastic & NFsim vs ODE & native `NFsim`**: SSA, NFnext, NFcore, RuleMonkey, and HPP (`generate_hybrid_model`) parity on 2-arg local functions, `DeleteMolecules`, `include_reactants`/`exclude_reactants`, `{MatchOnce}`, `Arrhenius` energy rules (compartments & homodimer symmetry), fixed `$Species`, `MoveConnected`, zero-order compartmental synthesis, `setParameter`/`setConcentration`/`setVolume` + `continue=>1` in NFsim, `equil`, SSA `stop_if`, and HPP basic/homodimer/functional-rate.

---

## 2026-12-21

- **Base**: `origin/main` (`f649b290`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2026-12-21`
- **Hunted lanes**:
  - **Lane 3**: Compartments & cBNGL (`setVolume`, `setParameter` on volume params, 3D/2D volume-surface & surface-surface scaling, `MoveConnected`, `DeleteMolecules`, `substanceUnits("Concentration")`, `Sat`/`MM`/`Hill` in compartments across ODE/SSA/PLA/PSA/NFnext/NFcore/RM)
  - **Lane 4**: ODE, DAE/IDA, Analytical Jacobians, Native Events (`bng3_events`), Delays (`delay()`, `delay=`), and TFUN (dense/sparse/RK4, `continue=>1`, `stop_if`, SSA events)
  - **Lane 7**: Exporters & Cross-Backend Serialization (`PythonExportWriter`, compiled `CppExportWriter`, `NetWriter`/`NetReader`, `SbmlWriter`, `XmlWriter`, `jax_ode`, `sympy_odes`)

### Fixed Bugs

1. **RT-2026-12-21-01 (High — `cpp/io/PythonExportWriter.cpp`)**: Exported Python ODE scripts (`writeCPYfile`) permanently freeze `Hill()` reactions at `0.0` whenever a Hill substrate starts at `0.0` or is replenished after depleting to `0.0`, and skip `_TFUN_STEP_KNOTS` splitting whenever a model combines `Hill()` with time-indexed step-TFUNs.
   - **Minimal reproducers**:
     - Compartmental `Sat`/`MM`/`Hill` model with `@CP:P() 0` produced by `@CP:S() -> @CP:P()` and consumed by `@CP:P() -> @CP:S() Hill(Vmax, Kh, nh)` (`nh = 2` and `nh = -1`).
     - Cascade `A -> B -> P`, `P -> Q Hill(Vmax, Kh, 2)` with `B(0) = 0, P(0) = 0` (`dy/dt(0) = 0`).
     - `P(0) = 3.0` depleting to `0` under `P -> Q Hill(10, 5, -1)` followed by a narrow `step`-TFUN pulse `[1.0, 1.01]` of height `1000` (exact total mass `13.0`).
   - **Independent oracle comparison (`BNG2.pl` 2.9.3 + native CVODE + `libRoadRunner` + compiled `CppExportWriter`)**:
     - In `sat_mm_hill_comp` (`nh = 2`), `BNG2.pl`, native ODE, `writeSBML -> libRoadRunner`, and compiled `CppExportWriter` all agree to `<= 2e-7` (`P_cp(2) = 8.899842, S_cp(2) = 47.751967`), whereas exported Python ODE produced `P_cp(2) = 9.965984, S_cp(2) = 46.685824` (`12.0%` error on `P_cp`).
     - In `hill_tfun_replenish`, exact final mass is `P+Q = 13.0` (`Q(3) = 13.0`); before fix, exported Python ODE skipped the step-TFUN pulse and never reactivated `Hill()` after depletion.
   - **Root cause**: `_hill_exhausted = {sp for sp in _HILL_SUBSTRATE_SPECIES if y_curr[sp] <= 0.0}` added zero-initialized and depleted Hill substrates without ever removing them when `dy[sp] > 0` or when `y[sp]` later crossed above `0` (`direction = +1`), and `if (!helpers.hillSubstrateSpecies.empty())` bypassed `_TFUN_STEP_KNOTS` segmentation.
   - **Fix commit**: `a557681e` (`fix(export): reactivate Hill substrates and split step-TFUN knots in Python export`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_21.py::test_python_export_hill_zero_initial_substrate_not_frozen` (`nh = 2, -1`)
     - `tests/python/test_redteam_2026_12_21.py::test_python_export_hill_cascade_delayed_activation`
     - `tests/python/test_redteam_2026_12_21.py::test_python_export_hill_depletion_then_step_tfun_replenishment`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 3 — Compartments & cBNGL**: Zero-order compartmental synthesis, `Sat`/`MM`/`Hill` in compartments (`<= 2e-13` vs `BNG2.pl`), `setVolume` before & across `continue=>1` (ODE dense/sparse, SSA, PLA, PSA, NFnext, NFcore, RuleMonkey), `setParameter` on derived volume param, `MoveConnected` endocytosis (`@PM -> @EN`, ODE/BNG2/NFnext/NFcore), `DeleteMolecules` on cross-compartment complexes, `substanceUnits("Concentration")`, vol-surf & surf-surf binding.
- **Lane 4 — ODE, DAE/IDA, Jacobians, Native Events, Delays & TFUN**: `bng3_events` updating derived params & compartment volumes, delayed events across `continue=>1` (ODE & SSA), `persistent=false` / `priority` / `use_values_from_trigger_time=false` in SSA, `stop_if` + `bng3_events`, `saveParameters`/`resetParameters` + `saveConcentrations`/`resetConcentrations` + `bng3_events`, `delay()` across `continue=>1` with `setConcentration` and `bng3_events` jumps, analytical Jacobian (`sparse=>0` vs `sparse=>1` vs `rk4`) on `abs`/`min`/`max`/`floor`/`rem`/`if`, index-1 DAE/IDA (`sparse=>1`, `continue_simulation` + `set_parameter` on rate & constraint params, delayed event, `stop_if`), observable-indexed `tfun` (ODE/SSA/PLA/PSA/NFnext/NFcore).
- **Lane 7 — Exporters**: Compiled `CppExportWriter` (`m_cvode.h` linked against SUNDIALS) on `Sat`/`MM`/`Hill` in compartments, `Hill(n=-1)`, `setVolume`, `fixed $Species`, `tfun` obs-step, math builtins, time-dependent functions (`<= 3.6e-6` vs native ODE); `NetWriter`/`NetReader` round-trip (`0.0`); `SbmlWriter -> libRoadRunner`; `jax_ode` & `sympy_odes` derivative parity.

---

## 2026-12-22

- **Base**: `origin/fix/daily-redteam-2026-12-21` (`b5605632`) — stacked on `#1`
- **Branch**: `fix/daily-redteam-2026-12-22`
- **Hunted lanes**:
  - **Lane 2**: Network Generation, Symmetry & Pattern Matching (`cpp/engine/NetworkGenerator.cpp`, `NetworkRulePlan.cpp`, `CompiledComplexRule.hpp`, `CompiledSpeciesIndex.hpp`, `cpp/core/Ullmann.cpp` vs `BNG2.pl` + `libRoadRunner`)
  - **Lane 8**: Python API, CLI & Bindings (`python/bionetgen/modelapi/sympy_odes.py`, `cpp/io/MexWriter.cpp`, `jax_ssa.py`, `jax_ode.py`, `scan.py`, `gsa.py`, `sensitivity.py`, `crnt.py`, `identifiability.py`, `petab.py`, `bngir.py`, `model.py`, `modelapi/bngmodel`, `network/network.py`, `cli.py`)
  - **Lane 9**: ASan / UBSan Native C++ Fuzzing (`build-asan` with `-fsanitize=address,undefined -fno-omit-frame-pointer`: full CTest + structured & 120-iteration mutational fuzzing of `bng_cpp`)
- **Open PRs deduplicated against**: `#1` (`fix/daily-redteam-2026-12-21`: `PythonExportWriter` Hill reactivation & step-TFUN knots, stack base), `#2` (`perf/daily-wasm-2026-12-21`: WASM Host ABI & `BNGAstVisitor` normalization), `#3` (`perf/daily-netgen-nfnext-2026-12-21-2`: `cpp/nfnext/` & `NfnextMetalBackend.mm`).

### Fixed Bugs

1. **RT-2026-12-22-01 (High — `cpp/io/MexWriter.cpp`, `python/bionetgen/modelapi/sympy_odes.py`)**: `export_sympy_odes()` crashed with `SympifyError: 'Disallowed function call in mathematical expression: isnan'` on any BNGL model containing a state-dependent `sign(...)` expression, and `MexWriter` inline-expanded `sign(x)` evaluating its argument four times in generated C code.
   - **Minimal reproducer**: `f() = k0 * (2 + sign(Atot - 30))` in `A() -> B() f()`, passed to `export_sympy_odes(model)` (plus legacy inline `isnan(...)` ternary MEX input passed to `extract_odes_from_mexfile`).
   - **Independent oracle comparison (native CVODE + analytical `sign(x)` at `x > 0, x == 0, x < 0`)**: Native CVODE and analytical `0.1 * (2 + sign(A - 30)) * A` give `15.0` at `A = 50`, `6.0` at `A = 30`, and `1.0` at `A = 10`; before fix, `export_sympy_odes()` raised `SympifyError`.
   - **Root cause**: `MexWriter.cpp` emitted `(isnan(x) ? (x) : ((x) > 0.0 ? 1.0 : ((x) < 0.0 ? -1.0 : 0.0)))` instead of a single-evaluation `bng_sign(x)` helper, and `sympy_odes.py` neither whitelisted `bng_sign`/`isnan` in `_ALLOWED_MEX_FUNCS` nor mapped them in `_math_local_dict`.
   - **Fix commit**: `332309fb` (`fix(export,sympy): emit bng_sign helper in MexWriter and support sign/isnan in sympy_odes`).
   - **Regression tests**:
     - `tests/python/test_sympy_odes.py::test_sympy_odes_state_dependent_sign_matches_native_ode`
     - `tests/python/test_sympy_odes.py::test_sympy_odes_legacy_isnan_ternary_in_mex`

2. **RT-2026-12-22-02 (High — `python/bionetgen/modelapi/sympy_odes.py`)**: `export_sympy_odes()` crashed with `SympifyError: 'Disallowed function call in mathematical expression: bng_tfun'` on any BNGL model using `tfun(...)` (inline or file-backed, `step` or `linear`, time-indexed or observable-indexed), even though `MexWriter.cpp` already exports the complete `bng_tfun_x_<i>[]` / `bng_tfun_y_<i>[]` tables and `bng_tfun(...)` calls.
   - **Minimal reproducer**: `f() = k0 * tfun([0.5, 1.5, 2.5], [0.2, 1.4, 0.6], time, method=>"step"|"linear")` and observable-indexed `tfun([20.0, 60.0], [0.1, 0.5], Atot, method=>"linear")` passed to `export_sympy_odes(model)`.
   - **Independent oracle comparison (native CVODE + closed-form piecewise integrals)**: Lowered `sp.Piecewise` derivatives match analytical step/linear values at below-range clamping, exact knots, interior points, and above-range clamping to `<= 1e-12`, and match native CVODE (`rel <= 1e-3`).
   - **Root cause**: `_extract_odes_from_cpp_mex` never parsed the `static const double bng_tfun_[xy]_<i>[]` arrays emitted by `MexWriter.cpp`, and `_ALLOWED_MEX_FUNCS` rejected `bng_tfun`.
   - **Fix commit**: `0a5d93de` (`fix(sympy): lower MexWriter bng_tfun tables to exact Piecewise expressions`).
   - **Regression tests**:
     - `tests/python/test_sympy_odes.py::test_sympy_odes_inline_time_tfun_matches_native_ode` (`step`, `linear`)
     - `tests/python/test_sympy_odes.py::test_sympy_odes_observable_indexed_linear_tfun`

3. **RT-2026-12-22-03 (Medium — `python/bionetgen/modelapi/sympy_odes.py`)**: `export_sympy_odes(model)` ignored a `BioNetGenModel`'s already-generated bounded network (`model._network`, e.g., from `model.generate_network(max_iter=1)`) and unconditionally re-ran unbounded `model.generate_network()`, returning the wrong network size or hanging indefinitely on infinite-polymerization models.
   - **Minimal reproducer**: 5-state chain `A(s~0) -> A(s~1) -> A(s~2) -> A(s~3) -> A(s~4)` with `model.generate_network(max_iter=1)` (2 species) followed by `export_sympy_odes(model)` (returned 5 species before fix; infinite hang on `A(b,b) + A(b,b) -> A(b!1,b).A(b!1,b)`).
   - **Independent oracle comparison**: `model.simulate(method="ode")` on the same `BioNetGenModel` uses the cached 2-species bounded network; after fix, `export_sympy_odes(model)` produces 2 ODEs matching native ODE derivatives.
   - **Root cause**: `_export_modern_sympy_odes` called `model.generate_network()` unconditionally instead of checking `model._network if model._network is not None else model.generate_network()`.
   - **Fix commit**: `3d035fd5` (`fix(sympy): reuse cached BioNetGenModel network in export_sympy_odes`).
   - **Regression test**:
     - `tests/python/test_sympy_odes.py::test_sympy_odes_reuses_bounded_cached_network`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 2 — Network Generation, Symmetry & Pattern Matching (vs `BNG2.pl` + `libRoadRunner`)**: 42 differential models covering homodimer/homotrimer symmetry, parallel vs antiparallel rings, `{MatchOnce}` (unimolecular, bimolecular one-side/both-sides, `TotalRate`, observable), wildcard bonds (`!+`, `!?`) and wildcard states (`~?`), `include_reactants`/`exclude_reactants`/`include_products`/`exclude_products` (including symmetric 1->2 cleavage), `DeleteMolecules` (partial, symmetric ring molecularity rejection, 2-of-3 chain), `%x::` / `%x` local functions (unimolecular, bidirectional, 2-tag bimolecular, identical species), polyvalent identical components, 4-way bond exchange, double bond-break staying connected vs splitting, energy BNGL `Arrhenius`, `max_agg`/`max_stoich`, bivalent-ligand/trivalent-receptor, 4-site scaffold double-ring, and compartmental `CompiledComplexRule` fast paths — all matched `BNG2.pl` species/reaction counts and `libRoadRunner` trajectories (`<= 1.7e-5`).
- **Lane 8 — Python API, CLI & Bindings**: `jax_ssa` (homodimer, fixed `$A`, compartments, `TotalRate`, fail-closed on functional/time/Sat/delay/events), `jax_ode` (`sign`, `log2`/`log10`, `%`, `floor`/`ceil`, `Hill(n<0)`, `MM`, `Sat` in compartments, `^^`, unary-neg power), `scan.parameter_scan` (serial vs `parallel=2`, derived params), `sensitivity_analysis` (exact analytical `k1`/`V`/`A0`), `gsa.global_sensitivity` (Sobol & Morris serial vs `parallel=2`), `crnt.compute_crnt_eligibility` & `export_crnt_lean_network_data` (fixed `$A`, `$A=0`, `TotalRate`, `Sat`, delays, events, `tfun`, compartments), `identifiability.structural_identifiability` (symbolic fixed `$A`, compartments, derived params), `petab.evaluate_nll` (all 6 `normal`/`laplace` x `lin`/`log`/`log10` NLL formulas vs closed form, preequilibration, scaled space, `observableFormula`), `bngir` v0.1/v0.2 round-trip, `BioNetGenModel` live mutations (`continue_simulation`, `add_reaction_rule`, `set_seed_species_amount`, `to_bngl`), `bionetgen.bngmodel` + `setup_simulator()`, `bionetgen.network.Network` `.net` round-trip, and CLI (`--help`, `run`, `info`).
- **Lane 9 — ASan / UBSan Native C++ Fuzzing**: 1045/1045 CTest tests passed under `-fsanitize=address,undefined`, plus 24 structured adversarial BNGL/`.net` probes and 120 random mutational BNGL fuzz runs against `build-asan/cpp/bng_cpp` with 0 sanitizer hits or crashes.


---

## 2026-12-23

- **Base**: `origin/fix/daily-redteam-2026-12-22` (`3bcbb98c`) — stacked on `#4` (independent single-fix PR `#10` `fix/daily-redteam-2026-12-23-df` branched off `main` without `docs/redteam_log.md` was left unconflicted and deduplicated against)
- **Branch**: `fix/daily-redteam-2026-12-23`
- **Hunted lanes**:
  - **Lane 1**: Parser, Lexer, Expressions & Actions (`cpp/parser/`, `cpp/ast/Expression*`, `cpp/actions/ActionDispatch.cpp` vs `BNG2.pl` 2.9.5)
  - **Lane 5**: Stochastic & Network-Free Solvers (`cpp/engine/PlaSimulator.cpp`, `PsaSimulator.cpp`, `BatchSsa.cpp`, `HybridModelGenerator.cpp`, `NetworkRulePlan.cpp`, `cpp/nfsim/`, `cpp/nfnext/` vs `BNG2.pl` 2.9.5, native `NFsim`, ODE, and exact analytical laws)
  - **Targeted Lane 6**: SBML Atomizer edge cases (`log` with `<logbase>`, cube `<root>`, reciprocal trig `sec`/`coth`, `conversionFactor`, `boundaryCondition` + `rateRule`, dynamic compartment + `hasOnlySubstanceUnits="true"` vs `libRoadRunner` 2.10.0 and `libsbml` 5.21.1)
- **Open PRs deduplicated against**: `#1` (`fix/daily-redteam-2026-12-21`), `#2`/`#7` (`perf/daily-wasm-*`), `#3`/`#6`/`#8` (`perf/daily-netgen-nfnext-*`), `#4` (`fix/daily-redteam-2026-12-22`, stack base), `#5` (`chore/daily-code-health-2026-12-22`), `#9` (`perf/evolve-2026-12-22`: `PsaSimulator`), `#10` (`fix/daily-redteam-2026-12-23-df`: `cpp/atomizer/writer.*` algebraic parameter initialization).

### Fixed Bugs

1. **RT-2026-12-23-01 (High — `cpp/nfsim/NFcore/system.cpp`, `cpp/nfsim/NFinput/NFinput_fromAst.cpp`, `cpp/nfsim/NFinput/NFinput_fromCompiled.cpp`)**: Fixed population seed species (`$P_A() 100`, `$@C:P_A() 100`, and HPP models generated from `$A(b)` seed species) were silently not held constant in NFcore and RuleMonkey, and were rejected by direct AST/compiled NFsim initialization (`require_direct=True`).
   - **Minimal reproducer**: `P_A population`, `$P_A() 100`, `B() 0`, `P_A() -> B() 0.5`, `B() -> 0 0.2` (and HPP binding `$A(b) 100`, `B(a) 200`, `A(b) -> P_A() 100`, `A(b) + B(a) <-> A(b!1).B(a!1) 0.01, 0.5`) simulated with `method=>"nfcore"` and `method=>"rm"`.
   - **Independent oracle comparison (exact analytical solution, BNG3 ODE/SSA/NFnext)**: Exact analytical `P_A(t) = 100.0` and `B(1.5) = 250 * (1 - exp(-0.3)) = 64.795`; HPP binding ODE gives `Atot(1.5) = 219.28, AB(1.5) = 119.28`. Before fix, NFcore and RuleMonkey depleted `P_A` to `46.3` (`53.7%` error, `B(1.5) = 45.8`) and gave `Atot = 100.0, AB = 67.9` on HPP.
   - **Root cause**: `addSpeciesFromAstWithOverrides` (`NFinput_fromAst.cpp`) and `addSpeciesFromCompiledWithOverrides` (`NFinput_fromCompiled.cpp`) rejected `seed.isConstant()` when `population` was true, and `System::replenishFixedSpeciesInFiring()` (`system.cpp`) only counted/created particle molecules rather than restoring `popMol->setPopulation(target)` and refreshing molecule/species observables, reaction membership/propensities, and Type-I local functions.
   - **Fix commit**: `a0b89f64` (`fix(nfcore): preserve fixed population seed species during NFcore/RM firing`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_23.py::test_fixed_population_species_held_constant_in_nfcore_and_rm` (`nfcore`, `rm`, plus `require_direct=True`)
     - `tests/python/test_redteam_2026_12_23.py::test_fixed_population_species_suppression_and_compartment_in_nfcore` (`nfcore`, `rm`)
     - `tests/python/test_redteam_2026_12_23.py::test_hpp_fixed_seed_species_matches_ode_in_nfcore`

2. **RT-2026-12-23-02 (High — `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`)**: Product filters (`exclude_products` / `include_products`) on symmetric within-pattern rules produced a 2x erroneous reaction rate (`53.9%`–`90%` trajectory error) in NFcore and RuleMonkey — even when both products carried identical symmetric filters.
   - **Minimal reproducer**: Trimer `A(b!1,b).A(b!1,b!2).A(b!2,b) 200` with `A(b!1).A(b!1) -> A(b) + A(b) 0.5 exclude_products(1,A(b,b))` (also `include_products(1,A(b,b))`, `exclude_products(2,A(b,b))`, and symmetric `exclude_products(1,X()) exclude_products(2,X())`).
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 ODE, exact analytical `400 * exp(-0.75) = 188.947`, BNG3 ODE/SSA/NFnext)**: `BNG2.pl`, BNG3 ODE/SSA, and NFnext all yield `Tri(1.5) = 188.95, Mon(1.5) = 211.05` for `exclude_products(1,A(b,b))` and `Mon(1.5) = 349.74` for `include_products(1,A(b,b))`. Before fix, NFcore and RuleMonkey produced `Tri(1.5) = 88.4` (`k_eff = 2k = 1.0`) and `Mon(1.5) = 664.0` (`+90%` error).
   - **Root cause**: `withinPatternSymmetryFactor()` included `prodFilterSigs` (keyed by `f.patternIndex`) as a per-molecule automorphism invariant, breaking the 2-fold reaction-center symmetry whenever product filters were attached. In canonical BioNetGen (`BNG2.pl`, `NetworkGenerator`, `NFnext`), product filters accept/reject matched embeddings dynamically without removing reaction-center symmetry.
   - **Fix commit**: `9e7f3281` (`fix(nfcore): preserve within-pattern symmetry factor with product filters`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_23.py::test_within_pattern_symmetry_preserved_with_product_filters_in_nfcore_and_rm` (`exclude_p1_monomer`, `include_p1_monomer`, `symmetric_exclude_absent` x `nfcore`, `rm`)

3. **RT-2026-12-23-03 (High — `cpp/engine/NetworkRulePlan.cpp`)**: `generate_network()` (and therefore ODE, SSA, PLA, PSA, and BatchSSA) failed with `network local function observable '...' uses stoichiometric relation '==', which is not yet representable by the compiled network local-rate fingerprint` whenever a local function referenced a `Species` observable with a stoichiometric count relation (`==`, `>=`, `<=`, `>`, `<`, `!=`), breaking valid canonical `BNG2.pl` models that already executed in `BNG2.pl`, NFcore, and NFnext.
   - **Minimal reproducer**: `Species IsDim A()==2` (or `A()>=2`, `Species NoB B()==0`), `loc(x) = k * (1 + 3 * IsDim(x))`, `%x::A(s~0) -> A(s~1) loc(x)` (and molecule-scoped `A(s~0)%x -> A(s~1)%x loc(x)` and `SpeciesObservables => "CountUnique"`).
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 ODE + closed-form analytical)**: `BNG2.pl` and exact analytical solutions give `A1(1.5) = 269.187603` (`A()==2` / `A()>=2`), `311.445552` (`B()==0`), `184.671707` (molecule-scoped `A(s~0)%x`), and `242.805929` (`CountUnique` with `Species Q A()==2 A()>=1`). Before fix, `generate_network()` threw a `RuntimeError`.
   - **Root cause**: `RuntimeObservable` in `NetworkRulePlan.cpp` unconditionally rejected any observable term with `!term.relation.empty()` instead of storing `(term.relation, term.quantity)` and evaluating `compile::observablePatternCountMatches(raw, relation, quantity)` with the same `speciesCountUnique` short-circuit rule used by `ObservableProjection` and `NFnext`.
   - **Fix commit**: `506ecb8f` (`fix(netgen): evaluate stoichiometric-relation Species observables in local functions`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_23.py::test_network_local_function_with_stoichiometric_relation_observable` (`A()==2`, `A()>=2`, `B()==0`, molecule-scoped `A(s~0)%x`, plus SSA cross-check)
     - `tests/python/test_redteam_2026_12_23.py::test_network_local_function_stoichiometric_relation_count_unique`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 1 — Parser, Lexer, Expressions & Actions vs `BNG2.pl` 2.9.5**: power precedence & associativity (`2^3^2`, `-2^2`, `(-2)^2`, `2^-3`), `rint()` half-integers (`±0.5, ±1.5, ±2.5`), `mratio()`, lazy `if(Atot > 1, 1/Atot, 0.5)`, variadic `min`/`max`/`sum`/`avg`, comparison/logical precedence (`==`, `!=`, `<=`, `&&`, `||`), zero-arg nested functions, forward parameter references + `setParameter`, `saveParameters`/`resetParameters` with derived params, `setConcentration`/`addConcentration` with expressions, fixed `$Species`, uncanonical complex order, suffix `@C` syntax, `saveConcentrations`/`resetConcentrations` with labels, `parameter_scan` (derived seed species, `reset_conc=>0/1`, compartment volume `Vc` across ODE/SSA/PLA/PSA/NFnext/NFcore), `bifurcate`, `steady_state=>1`, `sample_times` + `t_start`, `stop_if` + `print_on_stop=>0/1`, `substanceUnits("Concentration")`, `writeModel({evaluate_expressions=>1})`, `readFile(.net)` + `setParameter`, line continuations & scientific notation.
- **Lane 5 — Stochastic & Network-Free Solvers (vs `BNG2.pl`, native `NFsim`, ODE, exact laws)**:
  - **PLA** (`fEuler|pre-neg:sb` and `fEuler|post-eps:sb`): homodimer, 3D compartment, fixed `$Species`, functional obs rate, consuming & catalytic `NonConsuming` delayed reactions, local functions, observable-indexed `tfun`, `setParameter`/`setConcentration`/`addConcentration`/`setVolume` + `continue=>1`, `print_functions=>1`, `sample_times`, `stop_if`.
  - **PSA** (`poplevel=>5`): `setParameter`/`setConcentration`/`addConcentration`/`setVolume` + `continue=>1`, `Sat`/`MM`/`Hill` in compartments, catalytic `NonConsuming` delayed reactions, `print_functions=>1`, `sample_times`, `stop_if`.
  - **BatchSSA CPU** (`simulate_batch_ssa(..., backend="cpu")`): 12 models (homodimer, 3D compartment, fixed `$Species`, `Hill(n=-2)`, 4-arg `MM`, functional rate, `TotalRate`, `Arrhenius` in compartment, obs-indexed `tfun`, `Sat` in compartment, local function, trimolecular).
  - **NFcore / NFnext / RuleMonkey**: homodimer symmetry, 3D/2D surface-volume compartments, 2D homodimer, membrane-anchored 3-compartment complex, fixed particle/compartmental/state/complex species, partial `DeleteMolecules`, symmetric dimer deletion, `Arrhenius` in compartment, `Sat`/`MM`/`Hill` in compartments (NFcore/RM), time-indexed `tfun`, `{MatchOnce}` bimolecular, `MoveConnected`, multi-pattern `include_reactants`/`exclude_reactants`, bimolecular `include_products`, polyvalent homodimer & ring closure, 4-way bond exchange, 0th-order compartmental synthesis, bound complex synthesis, wildcard states/bonds (`~?`, `!+`), consuming & catalytic `NonConsuming` delayed reactions, `MoleculesObservables=CountUnique`, direct population species (`homodimer`, `comp3d`, `pop_to_pop`, `zero_order_synth`, `comp_transport`, `setConcentration` + `continue=>1`), and NFnext `setParameter`/`setConcentration`/`addConcentration`/`setVolume`/`saveConcentrations`/`resetConcentrations` + `continue=>1`.
  - **HPP (`generate_hybrid_model`)**: homodimer pop, zero-order synthesis pop, compartmental ligand-receptor pop, `DeleteMolecules`, local function on particle & on pop, `Arrhenius` in compartment (NFcore), `Species` count-relation observables, `MoveConnected` pop, `{MatchOnce}` pop.
- **Targeted Lane 6 — SBML Atomizer vs `libRoadRunner` 2.10.0 & `libsbml` 5.21.1**: MathML `<log>` with `<logbase>`, cube `<root>`, `sec`/`coth`, model & species `conversionFactor`, `boundaryCondition="true"` + `rateRule`, dynamic compartment `rateRule` + `hasOnlySubstanceUnits="true"`.


---

## 2026-12-24

- **Base**: `origin/main` (`3a7e2aa4`) in `akutuva21/BNG3` — fresh stack (`PREV_PR=none`, no open `fix/daily-redteam-*` PRs)
- **Branch**: `fix/daily-redteam-2026-12-24`
- **Hunted lanes**:
  - **Lane 4**: ODE, DAE/IDA, Analytical Jacobians, Native Events (`bng3_events`), Delays (`delay=`, `delay()`), and TFUN (`cpp/engine/OdeIntegrator.cpp` vs exact closed-form laws and `libRoadRunner`)
  - **Lane 7**: Exporters & Cross-Backend Serialization (`CppExportWriter.cpp` compiled & executed against SUNDIALS, `PythonExportWriter.cpp` executed via SciPy, `SbmlWriter.cpp` vs `libRoadRunner`, `NetWriter`/`NetReader`, `BnglWriter`, `XppOdeWriter`, `MatlabWriter`, `MexWriter`, and `python/bionetgen/jax_ode.py`)
  - **Lane 3 & Lane 6 intersections**: Compartments with `bng3_events`/`substanceUnits("Concentration")` and SBML Atomizer DAE/`assignmentRule` round-tripping (`cpp/atomizer/writer.cpp` vs `libRoadRunner`)
- **Open PRs deduplicated against**: `#23` (`perf/evolve-2026-12-23`: `MetalSsaBackend.mm`), `#22` (`perf/daily-wasm-2026-12-23`: WASM Host ABI & parser/atomizer perf), `#21`/`#19` (`perf/daily-netgen-nfnext-2026-12-23*`: NetGen/NFnext perf), `#18` (`perf/ssa-functional-vm`: `SsaSimulator`/`SsaFunctionalVm`/`PsaSimulator`), `#16` (`fix/parser-non-utf8-and-addconc`: `bngfile.py`), `#15` (`fix/continue-absolute-t-end`), `#12` (`chore/daily-code-health-2026-12-23`: `-Wshadow`).

### Fixed Bugs

1. **RT-2026-12-24-01 (High — `cpp/atomizer/writer.cpp`)**: SBML `<assignmentRule>` parameters whose RHS is an additive linear combination of species referencing a species eliminated into a BNGL function (by a species `<assignmentRule>` or a linearly-solved `<algebraicRule>`) were still lowered to `Molecules` observables matching that eliminated species's dead molecule pattern, evaluating permanently to `0.0` (`100%` error on `P = S2` and `P = 2 * S2`, `-66.7%` error on `P = S1 + S2`, and `100%` error on `write_sbml` -> `from_sbml` DAE round-trips).
   - **Minimal reproducers**:
     - Core SBML L3V2 with `S1(0)=10`, `S1 -> 0` at `0.5*S1`, `<assignmentRule variable="S2"> k * S1 </assignmentRule>` (or `<algebraicRule> S2 - k * S1 = 0 </algebraicRule>`), `<assignmentRule variable="P"> S2 | 2*S2 | S1+S2 </assignmentRule>`, and `0 -> S3` at rate `P`.
     - BNG3 DAE `Ztot - 2 * Xtot = 0`, `X -> 0 0.5`, `0 -> W Ztot` exported via `write_sbml()` and re-imported via `from_sbml()`.
   - **Independent oracle comparison (`libRoadRunner` 2.10.0 + exact closed-form `40*(1 - exp(-1)) = 25.284822`)**: `libRoadRunner` and closed-form analysis yield `S3(2) = 25.284822` (`P = S2`), `50.569645` (`P = 2*S2`), and `37.927234` (`P = S1 + S2`); before fix, BNG3 produced `0.0`, `0.0`, and `12.642411`, and `0.0` on the DAE SBML round-trip.
   - **Root cause**: `write_observables()` in `cpp/atomizer/writer.cpp` fell back to `sct.entries` (`_pattern(entry->structure, species->compartment)`) whenever `species_to_pattern` omitted an eliminated species, without checking `species_assignment_targets.contains(species_id)`.
   - **Fix commit**: `44a7afb6` (`fix(atomizer): skip observable lowering for assignment rules referencing eliminated species`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_24.py::test_sbml_assignment_rule_referencing_assigned_species` (`bare`, `scaled`, `sum`, cross-checked against `libRoadRunner`)
     - `tests/python/test_redteam_2026_12_24.py::test_sbml_assignment_rule_referencing_algebraic_species_and_dae_roundtrip`

2. **RT-2026-12-24-02 (High — `cpp/io/CppExportWriter.cpp`, `cpp/io/NetWriter.hpp`, `cpp/io/NetWriter.cpp`)**: Exported C++ CVODE headers (`writeCPPfile`) did not split CVODE integration at time-indexed or affine-time `step`-TFUN discontinuity knots (`time`, `time - 0.5`, `2*time`, `10 - time`, `k_scale * time - t_shift`) and did not register `CVodeRootInit` roots for state-indexed `step`-TFUN crossings (`Atot`), causing compiled SUNDIALS CVODE executables to step completely over narrow pulses (`0.0` vs exact `5.0`/`2.5`/`0.9995`, `100%` error).
   - **Minimal reproducers**:
     - `pulse() = tfun([0, 1, 1.05, 10], [0, 100, 0, 0], <counter>, method=>"step")`, `0 -> A() pulse()` for `<counter>` in `{time, time - 0.5, 2.0 * time, 10.0 - time, k_scale * time - t_shift}` with `t_end=10, n_steps=10`, both `stiff=>1` and `stiff=>0`.
     - `pulse() = tfun([0, 5.0, 5.005, 20], [0, 1000, 0, 0], Atot, method=>"step")`, `A() -> 0 1.0`, `0 -> B() pulse()`, `t_end=3, n_steps=3`.
   - **Independent oracle comparison (exact closed-form integrals + native CVODE)**: Exact integrals are `5.0`, `5.0`, `2.5`, `5.0`, `2.5`, and `1000 * ln(5.005 / 5.0) = 0.999500`; before fix, compiled `m_cvode.h` returned `0.0` on every case.
   - **Root cause**: `CppExportWriter` embedded `bng_tfun` table arrays without collecting affine time step breakpoints (`CVodeSetStopTime` + left/right interior `std::nextafter` limits + `CVodeReInit`) or state-indexed step-TFUN roots (`CVodeRootInit` + finite-difference root clearing). Shared affine-time AST decomposition was placed in `bng::io::detail` (`NetWriter.hpp`/`.cpp`) to satisfy `architecture_layer_dependencies` while preserving full thread-safety via stack-local `BngCvodeData`.
   - **Fix commits**: `360c76ae` (`fix(export): split C++ CVODE export at affine time and state step-TFUN knots`) and `5b63a4d9` (`refactor(export): move affine step-TFUN helpers into NetWriter::detail`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_24.py::test_cpp_export_respects_time_and_affine_step_tfun_knots` (10 cases: 5 counters x `stiff=1, 0`)
     - `tests/python/test_redteam_2026_12_24.py::test_cpp_export_respects_observable_indexed_step_tfun_roots`

3. **RT-2026-12-24-03 (High — `cpp/io/PythonExportWriter.cpp`)**: Exported Python ODE and DDE scripts (`writeCPYfile`) only split at step-TFUN knots when the counter was a bare `time` identifier, completely missing narrow pulses for affine time-indexed counters (`time - 0.5`, `2*time`, `10 - time`, `k_scale * time - t_shift`) and state-indexed counters (`Atot`, including alongside `Hill()`), returning `0.0` (`100%` error).
   - **Minimal reproducers**:
     - ODE (`stiff=>1` and `stiff=>0`) with affine counters (`time - 0.5`, `2.0 * time`, `10.0 - time`, and parameterized `k_scale * time - t_shift` including runtime `parameters=` override).
     - DDE with `pulse() = tfun(..., time - 0.5, method=>"step")`, `0 -> A() pulse()`, `A() -> B() 0.5 delay=1.0`.
     - State-indexed `tfun([0, 5.0, 5.1, 20], [0, 100, 0, 0], Atot, method=>"step")` alone and combined with `B() -> C() Hill(Vmax, Kh, nh)`.
   - **Independent oracle comparison (exact closed-form integrals + native CVODE)**: Exact solutions are `5.0`, `2.5`, `5.0`, `2.5` (`1.25` with `k_scale=4`), DDE `B(10) = 4.880929`, and `100 * ln(5.1 / 5.0) = 1.980263`; before fix, exported Python scripts returned `0.0` (`100%` error).
   - **Root cause**: `PythonExportWriter` checked only `counterExpr.name() == "time" || "t"`, baked static `_TFUN_STEP_KNOTS` literals without affine runtime parameter mapping or right-limit `nextafter(seg_a, seg_b)`, and registered no `solve_ivp` root events for non-affine/state-indexed step-TFUN counters.
   - **Fix commit**: `a975e052` (`fix(export): handle affine time and state step-TFUN knots in Python export`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_24.py::test_python_export_affine_time_step_tfun_matches_analytical` (8 cases + runtime param override)
     - `tests/python/test_redteam_2026_12_24.py::test_python_export_dde_affine_time_step_tfun`
     - `tests/python/test_redteam_2026_12_24.py::test_python_export_observable_indexed_step_tfun_matches_analytical` (`stiff=1, 0`)
     - `tests/python/test_redteam_2026_12_24.py::test_python_export_observable_step_tfun_with_hill`

4. **RT-2026-12-24-04 (High — `python/bionetgen/jax_ode.py`)**: `simulate_jax_ode()` only extracted step-TFUN breakpoints for bare `time` counters and did not apply right-limit `seg_t_k1` nudging for decreasing affine counters (`10 - time`), causing `+567%` to `+2567%` integration errors on affine time-indexed step-TFUN pulses.
   - **Minimal reproducer**: `pulse() = tfun([0, 1, 1.05, 10], [0, 100, 0, 0], <counter>, method=>"step")`, `0 -> A() pulse()`, `t_end=10, n_steps=10` for `<counter>` in `{time - 0.5, 2.0 * time, 10.0 - time, k_scale * time - t_shift}` (including `parameters={"k_scale": 4.0, "t_shift": 1.0}`).
   - **Independent oracle comparison (exact closed-form integrals)**: Exact values are `5.0`, `2.5`, `5.0`, `2.5` (`1.25` overridden); before fix, `simulate_jax_ode` returned `66.666672` (`+1233%` / `+2567%` error) and `33.333336` (`+567%` / `+1233%` error).
   - **Root cause**: `_collect_time_tfun_step_knots()` checked only `_is_time_counter(args)` instead of decomposing affine-in-time expressions `(slope, offset)` (with concrete `custom_parameters` resolution) and mapping knots to `(x_k - offset) / slope`, and `rk4_knot_step` only nudged `seg_t_k4` (left-limit) without nudging `seg_t_k1` (right-limit) at step-knot boundaries.
   - **Fix commit**: `d8734cd0` (`fix(jax): transform affine time-indexed step-TFUN knots into simulation time`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_24.py::test_jax_ode_affine_time_step_tfun_matches_analytical` (4 counters + `parameters=` override)

5. **RT-2026-12-24-05 (High — `cpp/engine/OdeIntegrator.hpp`, `cpp/engine/OdeIntegrator.cpp`)**: Native CVODE DDE simulation (`delay=tau` and `delay(expr, tau)`) produced severe negative concentrations (`B(2) = -1.797` / `-3.594`) and `21.3%`–`73.7%` mass loss whenever a delayed species was driven by a `step`-TFUN pulse.
   - **Minimal reproducers**:
     - `pulse() = tfun([0, 1, 1.05, 10], [0, 100, 0, 0], <counter>, method=>"step")`, `0 -> A() pulse()`, `A() -> B() 0.5 delay=1.0`, `t_end=10, n_steps=10` for `<counter>` in `{time, time - 0.5, 4.0 - time}`.
     - `pulse() = tfun([0, 1, 1.05, 5], [0, 100, 0, 0], time, method=>"step")`, `0 -> A() pulse()`, `0 -> B() delay(Atot, 1.0)`, `t_end=3, n_steps=3`.
   - **Independent oracle comparison (exact closed-form DDE solutions + exported Python DDE)**:
     - Bare `time` reaction delay: exact `B(10) = 4.907267` (`B(t) >= 0` everywhere); before fix, native CVODE gave `B(2) = -1.797113` and `B(10) = 3.110154` (`-36.6%` error).
     - `time - 0.5` reaction delay: exact `B(10) = 4.880929`; before fix, native CVODE gave `3.839262` (`-21.3%` error).
     - `delay(Atot, 1.0)` expression delay: exact `B(3) = 4.875` (`B(t) >= 0` everywhere); before fix, native CVODE gave `B(2) = -3.594226` and `B(3) = 1.280774` (`-73.7%` error).
   - **Root cause**: When CVODE landed on a scheduled step-TFUN knot `t_k`, `recordHistoryPoint(t_k, dueState)` evaluated `derivs(t_k)` (returning the post-jump right-hand derivative `+100.0`) and stored it as the right endpoint derivative of the closing pre-knot interval `[t_prev, t_k]`, creating a massive negative cubic-Hermite lobe in `historyStateAt()`. Added `recordHistoryPointAtDerivTime()` to record the left-limit derivative (`std::nextafter(t, prevHistTime)`) for closing `[t_prev, t_k]` and append the right-limit derivative (`std::nextafter(t, opts.tEnd)`) for opening `[t_k, t_next]` at scheduled step knots and state-TFUN roots.
   - **Fix commit**: `2f1ff439` (`fix(ode): split left and right DDE history derivatives at step-TFUN knots`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_24.py::test_native_ode_dde_step_tfun_preserves_mass_and_nonnegativity` (`time`, `time - 0.5`, `4.0 - time`)
     - `tests/python/test_redteam_2026_12_24.py::test_native_ode_expression_delay_with_step_tfun_pulse`

### Deferred / Reproduced Only

- None. (Confirmed explicit fail-closed refusals — not silent bugs — for `SbmlWriter` on event-dependent derived parameters and `OdeIntegrator` on DAE + `delay(x, tau)`.)

### Probed / Clean Surfaces

- **Lane 4 — ODE, DAE/IDA, Analytical Jacobians, Native Events, Delays & TFUN**:
  - Affine & nonlinear time-indexed `step`-TFUNs (`time - 0.5`, `2*time`, `10 - time`, `time^2`), nested observable-indexed `step`-TFUN (`dense` & `sparse`), `if(time>=1 && time<1.05)` and `if(Atot>=5 && Atot<5.1)` narrow pulses in CVODE.
  - `bng3_events` modifying compartment volumes (bimolecular + zero-order + `Sat` in compartment, dense & sparse ODE + SSA), `bng3_events` + `substanceUnits("Concentration")`, `bng3_events` + `delay=1.0` (ODE & SSA including species reset with in-flight delays), `bng3_events` + `sample_times` / `t_start > 0`, `delay(k * A, 1.0)` and `delay(k_derived * A, 1.0)` with event parameter updates, nested `delay(delay(A, 0.5), 0.5)`, state-dependent `tau` (`dense` & `sparse`), `delay(A, 0.0)`, `delay(time, 1.0)` (SBML L3V2 §3.4.6 semantics), `steady_state=>1` with in-flight delayed reactions.
  - Index-1 DAE/IDA (`dense` & `sparse`): narrow `step`-TFUN inside algebraic residual, `bng3_events` triggering on algebraic variable and mutating constraint parameter, `set_parameter` + `continue_simulation=True`.
  - Analytical Jacobian (`sparse=>1` vs `sparse=>0`) on compartmental homodimer `Sat`, `Hill`, `TotalRate` functional rates, and piecewise `if(Atot > 10, ...)`.
- **Lane 7 — Exporters & Cross-Backend Serialization**:
  - `SbmlWriter` vs `libRoadRunner` 2.10.0 (`0` `libsbml` errors, `<= 4.5e-8`): `bng3_events` changing compartment volume, species assignment in non-unit compartment, `Sat` in event-updated compartment, `initial_value=false` at `t=0`, `use_values_from_trigger_time=false` + delay, priority ordering, `persistent=false` cancellation, `substanceUnits("Concentration")` in compartments, homodimer `Sat` in compartment, affine `step`-TFUN.
  - `PythonExportWriter` (`writeCPYfile`): DDE `NonConsuming` & `step`-TFUN, `substanceUnits("Concentration")`, homodimer `Sat` in compartment, fail-closed on `delay(x, tau)` & `bng3_events`.
  - `CppExportWriter` (`writeCPPfile` compiled against SUNDIALS): `Hill(n=2, -1)` from `0` initial substrate, `substanceUnits("Concentration")`, compartmental local functions, fail-closed on `delay=`, `delay(x, tau)`, & `bng3_events`.
  - `BnglWriter` (`write_bngl_string`): `0.0` round-trip diff on `bng3_events`, `delay=` + `NonConsuming`, `Species` count-relation observables (`A()==2`), inline `step`-TFUN, and `Arrhenius` energy rules.
  - `NetWriter` -> `NetReader` (`readFile(.net)`): `0.0` round-trip diff on `Species` count-relation observables, `delay(A, 1)`, `substanceUnits("Concentration")`, and `Arrhenius` energy rules.
  - `MatlabWriter`, `MexWriter`, `XppOdeWriter`: verified fail-closed refusals on `bng3_events`, `delay(x, tau)`, and `delay=` (where unsupported).
  - `jax_ode`: verified `Hill(n=2)` zero-init, `substanceUnits("Concentration")`, and fail-closed refusals on `bng3_events`, `delay=`, and `delay(x, tau)`.


---

## 2026-12-25

- **Base**: `origin/main` (`1e777d78`) in `akutuva21/BNG3` — fresh stack (`PREV_PR=none`, no open `fix/daily-redteam-*` PRs)
- **Branch**: `fix/daily-redteam-2026-12-25`
- **Hunted lanes**:
  - **Lane 2**: Network Generation, Symmetry & Pattern Matching (`cpp/engine/CompiledSpeciesIndex.hpp`, `cpp/engine/CompiledComplexRule.hpp`, `cpp/engine/ObservableProjection.cpp`, `cpp/engine/NetworkRulePlan.cpp` vs `BNG2.pl` 2.9.5, `libRoadRunner` 2.10.0, exact closed-form kinetics, and Boltzmann detailed balance)
  - **Lane 8**: Python API, CLI & Bindings (`python/bionetgen/model.py`, `bngir.py`, `crnt.py`, `identifiability.py`, `sensitivity.py`, `scan.py`, `gsa.py`, `petab.py`, `builder.py`, `network/`, `modelapi/bngmodel`)
  - **Lane 9**: ASan / UBSan Native C++ Fuzzing (`build-asan` with `-fsanitize=address,undefined -fno-omit-frame-pointer`: full CTest, structured & mutational fuzzing of `bng_cpp` across the new `SsaSimulator`/`SsaFunctionalVm`, `NFnext`, `.net` reader, and malformed BNGL)
- **Open PRs deduplicated against**: `#30` (`fix/cov-blindspots-2026-12-25`: `jax_ssa.py`, units, volume gradients, contact maps), `#29` (`perf/evolve-2026-12-24`: `PlaSimulator`), `#28` (`perf/daily-wasm-2026-12-24`: `cpp/atomizer/comp_flattener.cpp`, `writer_math.cpp`).

### Fixed Bugs

1. **RT-2026-12-25-01 (Critical — `cpp/engine/CompiledSpeciesIndex.hpp`)**: `detail::computeExactCanonKey()`'s single-molecule (`M == 1`) fast path hardcoded `nBonds = 0` and completely omitted intramolecular bonds from the canonical key, silently collapsing distinct single-molecule intramolecular bond isomers into a single species during network generation, emptying observables for swallowed isomers, redirecting reactions to the wrong product, and breaking detailed balance / reversibility.
   - **Minimal reproducers**:
     - `A(a,b,c,d)` with `A(a,b) -> A(a!1,b!1) k1`, `A(c,d) -> A(c!1,d!1) k1`, `A(a,c) -> A(a!1,c!1) k2`, `A(b,d) -> A(b!1,d!1) k2` forming isomers `A(a!1,b!1,c!2,d!2)` and `A(a!1,c!1,b!2,d!2)`.
     - Reversible `A(b,b,c,c)` with `A(b,b) <-> A(b!1,b!1)`, `A(c,c) <-> A(c!1,c!1)`, `A(b,c) <-> A(b!1,c!1)` forming `A(b!1,b!1,c!2,c!2)` and `A(b!1,b!2,c!1,c!2)`.
     - State-distinguished duplicate sites `A(x~u,x~p,y,z)` forming `A(x~u!1,x~p!2,y!1,z!2)` vs `A(x~u!1,x~p!2,y!2,z!1)`.
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 + exact closed-form integrals + Boltzmann detailed balance)**:
     - On `A(a,b,c,d)`: `BNG2.pl` generates `7` species / `8` reactions (`IsoAB_CD(2)` and `IsoAC_BD(2)` matching closed-form integrals); before fix, BNG3 collapsed `A(a!1,c!1,b!2,d!2)` into `A(a!1,b!1,c!2,d!2)` (`6` species, `IsoAC_BD = 0`).
     - On reversible `A(b,b,c,c)`: `BNG2.pl` generates `6` species / `12` reactions satisfying exact Boltzmann equilibrium (`BC_BC / BB_CC` species ratio `= 2`); before fix, BNG3 generated `5` species / `11` reactions with an irreversible sink and `BC_BC = 0`.
   - **Root cause**: `computeExactCanonKey()` returned early for `M == 1` with `dst[2] = 0U` without checking `!sp.bonds.empty()`. Delegating `M == 1 && !sp.bonds.empty()` to `emitDiscreteCanonKey(sp, &rank0, sc, out.words)` canonically encodes all intramolecular bonds with zero overhead on the zero-bond monomer fast path.
   - **Fix commit**: `b8ee0543` (`fix(netgen): encode intramolecular bonds in single-molecule canonical keys`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_25.py::test_monomer_intramolecular_bond_isomers_distinct`
     - `tests/python/test_redteam_2026_12_25.py::test_monomer_intramolecular_duplicate_sites_detailed_balance`
     - `tests/python/test_redteam_2026_12_25.py::test_monomer_intramolecular_state_distinguished_isomers`

2. **RT-2026-12-25-02 (Critical — `cpp/engine/CompiledComplexRule.hpp`)**: `CompiledComplexRule::enumeratePatternIsos()` and `computeExactRuleSymmetryFactor()`'s `sameOrder` check ignored pattern-level prefix compartments (`outerCompId` and `outerCompIsPrefix`), causing 2-reactant rules whose reactant patterns differ only by prefix compartment to be misclassified as symmetric homodimers (`reactantsSymmetric_ = true`, `nMatchPats = 1`) and completely skip matching the second reactant compartment.
   - **Minimal reproducers**:
     - `@EC:A(s~u) + @PM:A(s~u) -> @EC:A(s~p) + @PM:A(s~p) k` with `EC 3 1`, `PM 2 1 EC`, `@EC:A(s~u) 10`, `@PM:A(s~u) 20`.
     - `@EC:A(s~u) + A(s~u) -> @EC:A(s~p) + A(s~p) k` (one prefix-qualified reactant, one unqualified reactant).
   - **Independent oracle comparison (suffix-compartment `BNG2.pl` equivalent + legacy kernel + exact closed-form bimolecular kinetics)**:
     - On `@EC:A(s~u) + @PM:A(s~u)`: exact `4` species, `1` reaction (`@EC:A + @PM:A -> @EC:Ap + @PM:Ap` at rate `k`); before fix, BNG3 emitted `3` species and the bogus homodimer reaction `@EC:A + @EC:A -> @EC:Ap + @EC:Ap` (`Ap_PM = 0.0`, `100%` error).
     - On `@EC:A(s~u) + A(s~u)`: exact `4` species, `2` reactions (`@EC:A + @EC:A` and `@EC:A + @PM:A`); before fix, BNG3 generated `3` species / `1` reaction and dropped `@PM:A` completely.
   - **Root cause**: `compilePattern()` leaves `dm.compId = -1` for molecules in prefix-compartment patterns and stores the compartment on `CompiledPat::outerCompId` / `outerCompIsPrefix`, which `enumeratePatternIsos()` never compared. Checking `a.outerCompId != b.outerCompId || a.outerCompIsPrefix != b.outerCompIsPrefix` in `enumeratePatternIsos()` (and in `sameOrder`) preserves exact symmetry for identical prefix compartments (`@EC:A + @EC:A`) while keeping distinct prefix compartments distinct.
   - **Fix commit**: `f2b0dd13` (`fix(netgen): include prefix compartment in compiled rule pattern symmetry`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_25.py::test_prefix_compartment_distinct_reactants_not_collapsed_to_homodimer`
     - `tests/python/test_redteam_2026_12_25.py::test_prefix_compartment_qualified_and_unqualified_reactants`
     - `tests/python/test_redteam_2026_12_25.py::test_prefix_compartment_same_compartment_homodimer_preserves_symmetry`

3. **RT-2026-12-25-03 (High — `cpp/engine/CompiledComplexRule.hpp`)**: `CompiledComplexRule` only cleared `plan.reactantsSymmetric_` for reactant filters (`!f.products`), leaving the unordered bimolecular half-loop (`i0 <= i1`, `pairScale = 2.0`) enabled when product filters (`include_products` / `exclude_products`) were present on symmetric-reactant 2-product rules, causing valid reactions to be silently dropped or emitted at `2x` their true rate.
   - **Minimal reproducers**: `A(s~u) + A(s~u) -> A(s~p) + A(s~p) k <modifier>` on `A(s~u,t~0) 10`, `A(s~u,t~1) 20` for `<modifier>` in `{include_products(1,A(t~1)), exclude_products(1,A(t~1)), include_products(2,A(t~1)), include_products(1,A(t~0)) include_products(2,A(t~1))}`.
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 + legacy kernel + exact closed-form kinetics)**:
     - `include_products(1,A(t~1))`: `BNG2.pl` generates `4` species / `2` reactions (`1,2 -> 3,4` and `2,2 -> 3,3`, both `0.5*k`); before fix, BNG3 generated `3` species / `1` reaction (`Ap0 = 0`, `100%` error).
     - `exclude_products(1,A(t~1))`, `include_products(2,A(t~1))`, and `include_products(1,A(t~0)) include_products(2,A(t~1))`: `BNG2.pl` emits `1,2 -> 3,4` at rate `0.5*k`; before fix, BNG3 emitted it at `1.0*k` (`2x` error).
   - **Root cause**: Swapping `(i0, i1)` in a 2-product rule swaps product slot `0` and product slot `1`, so asymmetric product filters break unordered-pair symmetry just like reactant filters. Clearing `plan.reactantsSymmetric_ = false` whenever `!plan.filters_.empty()` evaluates both ordered pairs while retaining the exact `ruleSymmetryFactor_`.
   - **Fix commit**: `cba77315` (`fix(netgen): disable symmetric reactant half-loop when product filters are present`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_25.py::test_symmetric_reactants_with_asymmetric_product_filters` (4 parametrized modifier cases)

4. **RT-2026-12-25-04 (High — `cpp/engine/CompiledComplexRule.hpp`)**: `applyMutationsAndEmit()` evaluated `passesProductFilters(scratchComps_, nProds)` before validating bond topology and inferring each product's `outerCompId`, causing prefix-compartment product filters (`include_products(1,@EC:...)`, `exclude_products(1,@PM:...)`) on compartmental binding and unbinding rules to match against stale/unset `outerCompId` (`-1` or reactant `sp0`'s compartment), dropping valid reactions and emitting excluded reactions.
   - **Minimal reproducers**:
     - Unbinding: `@PM:L(r!1)@EC.R(l!1)@PM 10`, `L(r!1).R(l!1) -> L(r) + R(l) k include_products(1,@EC:L())` (and `exclude_products(1,@EC:L())`).
     - Binding: `@EC:L(r) 10`, `@PM:R(l) 10`, `L(r) + R(l) -> L(r!1).R(l!1) k include_products(1,@PM:L())` (and `exclude_products(1,@PM:L())`).
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 + exact closed-form kinetics)**:
     - `BNG2.pl` emits `1` reaction for both `include_products` cases and `0` reactions for both `exclude_products` cases; before fix, BNG3 inverted all four (`0` reactions for both `include_products`, `1` reaction for both `exclude_products`).
   - **Root cause**: `passesProductFilters()` ran at line 2180 before `schema.inferAndValidateCompartment(...)` populated `scratchComps_[k].outerCompId` at line 2192. Moving `passesProductFilters()` directly after compartment inference fixes both binding and unbinding.
   - **Fix commit**: `efa0fb12` (`fix(netgen): infer product outer compartment before running product filters`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_25.py::test_prefix_compartment_product_filter_on_unbinding` (`include_products`, `exclude_products`)
     - `tests/python/test_redteam_2026_12_25.py::test_prefix_compartment_product_filter_on_binding` (`include_products`, `exclude_products`)

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 2 — Network Generation, Symmetry & Pattern Matching (vs `BNG2.pl` 2.9.5 & exact laws)**:
  - Asymmetric `include_reactants` / `exclude_reactants` on symmetric reactant patterns, asymmetric `include_products` on symmetric 1->2 cleavage, `{MatchOnce}` on single/two-site one-sided symmetric patterns, asymmetric 1-tag and 2-tag local functions on symmetric reactants, trimolecular 3-reactant rules (`3A` symmetric, `3A` asymmetric chain, `3A` ring, `2A+B`, `include_reactants(3, ...)`), energy BNGL `Arrhenius` (homodimer two-site, multi-pattern overlap, compartments), `DeleteMolecules` with wildcard bond `!+`, 1-reactant and 2-reactant bond swaps, double-bonded heterodimer, `Species` count-relation observables (`==`, `>=`, `>`) in global functions, `Molecules` & `Species` prefix/suffix compartment observables, `MoleculesObservables => CountUnique` and `SpeciesObservables => CountUnique`, context-multiplicity reaction-center deduplication, duplicate components (`A(b,b)` partial/omitted/state-change), and `check_iso=>0`.
- **Lane 8 — Python API, CLI & Bindings**:
  - `BioNetGenModel` (`set_parameter` on seed/volume/derived parameters after `generate_network`, live `add_reaction_rule`/`remove_reaction_rule`/`move_species_to_compartment`, `to_bngl()` round-trip, `substanceUnits("Concentration")`, `write_sbml()` fail-closed on energy patterns), `bngir` (`to_bngir`/`from_bngir` round-trip across Arrhenius, count-relation observables, `MatchOnce` + filters, prefix compartments, local functions, `TotalRate` + `Sat`, `MoveConnected`), `identifiability.extract_symbolic_ode_system` (homodimer, `TotalRate`, compartments, derived volume param, `Sat`, `Hill(n=2)`, zero-order compartment synthesis), `crnt.compute_crnt_eligibility` & `export_crnt_lean_network_data`, `sensitivity_analysis` (seed/rate/compartment volume/Arrhenius/local function/`substanceUnits`), `parameter_scan` (`Arrhenius`, local function, compartment volume), `petab.evaluate_nll` (condition overrides for compartment volume & seed species, preequilibration at `t=0` and `t=1`, `observableParameters`/`noiseParameters`, fail-closed on `time=inf`), `gsa.global_sensitivity` (Morris exact additive check), `ModelBuilder`, `bionetgen.bngmodel` round-trip, `bionetgen.network.Network` round-trip, and new `SsaSimulator` mean parity vs ODE across compartments, `TotalRate` homodimer, `SsaFunctionalVm`, `Sat`, and derived parameter updates.
- **Lane 9 — ASan / UBSan Native C++ Fuzzing (`build-asan`, `-fsanitize=address,undefined -fno-omit-frame-pointer`)**:
  - `1053/1053` CTest passed both pre-fix and post-fix (`0` sanitizer hits), plus 11 structured adversarial inputs (including new `SsaSimulator`/`SsaFunctionalVm` div-by-zero, negative propensity, huge `5e9` population homodimer, empty network, `NFnext` cyclic ring + local function + `MoveConnected` + `DeleteMolecules` + `setParameter`/`setVolume`/`setConcentration` + `continue=>1`, 80-level deep expressions), 6 malformed `.net` inputs, 80 random mutational BNGL fuzz runs, and all 4 post-fix reproducers — `0` ASan/UBSan hits or crashes.


---

## 2026-12-26

- **Base**: `origin/fix/daily-redteam-2026-12-25` (`0c343995`) in `akutuva21/BNG3` — stacked on `#31` (`fix/daily-redteam-2026-12-25`)
- **Branch**: `fix/daily-redteam-2026-12-26`
- **Hunted lanes**:
  - **Lane 3**: Compartments & cBNGL (3D/2D volume scaling, surface/volume transport, `@COMP:` prefix vs suffix transport, `MoveConnected`, `DeleteMolecules`, `setVolume` + `continue=>1`, compartment `Species` count-relation observables, `Sat`/`MM`/`Hill`/`Arrhenius`/`substanceUnits("Concentration")` across ODE, SSA, PLA, PSA, NFnext, and NFcore vs `BNG2.pl` 2.9.5 and native `NFsim`)
  - **Lane 6**: SBML Atomizer Import/Export & Round-Tripping (`cpp/atomizer/`, `cpp/io/SbmlWriter.cpp`, `cpp/io/NetWriter.cpp` vs `libRoadRunner` 2.10.0, `libsbml` 5.21.1 `CompFlatteningConverter`, and exact closed-form laws)
- **Open PRs deduplicated against**: `#36` (`perf/evolve-2026-12-25`: `NfnextMetalBackend`), `#35` (`perf/daily-netgen-nfnext-2026-12-25`: netgen perf), `#34` (`docs/weekly-sync-2026-12-25`), `#32` (`chore/daily-code-health-2026-12-25`), `#31` (`fix/daily-redteam-2026-12-25`, stack base), `#30` (`fix/cov-blindspots-2026-12-25`: `jax_ssa.py`, units, volume gradients, contact maps), `#29` (`perf/evolve-2026-12-24`: `PlaSimulator`), `#28` (`perf/daily-wasm-2026-12-24`: `comp_flattener.cpp`, `writer_math.cpp`). Open issues deduplicated against: `#33`, `#26`.

### Fixed Bugs

1. **RT-2026-12-26-01 (Critical — `cpp/nfsim/NFcore/observable.cpp`)**: `SpeciesObservable::isObservableMembers()` skipped any complex whose species compartment did not match `termSpeciesCompartments[t]` *before* evaluating stoichiometric count relations, causing zero-matching relations on prefix-compartment `Species` observables (`@EC:A()==0`, `<=0`, `<1`, `!=1`, including inside local functions) to miscount every complex in other compartments (`-74.2%` error at `t=0`, `-90.4%` error at `t=2`).
   - **Minimal reproducer**: `EC 3 3.0`, `PM 2 2.0 EC`, `@EC:A(b) 150`, `@EC:B(a,c) 80`, `@PM:A(b) 150`, `@PM:B(a,c) 80`, `Species A0_ec @EC:A()==0` (plus `<=0`, `<1`, `!=1`, and local function `f_rate(x) = k0 * (1 + 3 * NoEC_A(x))`).
   - **Independent oracle comparison (`BNG2.pl` 2.9.5, native `NFsim`, BNG3 ODE/SSA/NFnext)**: At `t=0`, `BNG2.pl`, native `NFsim`, ODE, SSA, and NFnext all yield `A0_ec = 310` (`80 + 150 + 80`); at `t=2` on identical seed 1, native `NFsim` gives `A0_ec = 151` (ODE mean `142.96`). Before fix, NFcore returned `80` at `t=0` and `18` at `t=2` on seed 1 (`13.75±0.80` mean).
   - **Root cause**: Lines 953–958 skipped the entire term group (`t = end; continue;`) whenever `spComp != termSpeciesCompartments[t]`, bypassing the `relation[t] != NO_RELATION` evaluation with `localMatches = 0`. Restricting the early `continue` to `relation[t] == NO_RELATION` and leaving `localMatches = 0` on compartment mismatch matches `ObservableProjection.cpp`, `BNG2.pl`, and native `NFsim`.
   - **Fix commit**: `317a4de6` (`fix(nfcore): evaluate zero-match count relations on compartment-mismatched Species observables`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_26.py::test_nfcore_species_obs_prefix_compartment_zero_count_relations` (`nfcore`, `nfnext`)
     - `tests/python/test_redteam_2026_12_26.py::test_nfcore_species_obs_prefix_compartment_zero_relation_in_local_function` (`nfcore`, `nfnext`)

2. **RT-2026-12-26-02 (High — `cpp/ast/ReactionRule.cpp`)**: Network generation forced `singleEmbeddingPerSpecies = true` on *all* species-level prefix compartment transport rules regardless of whether the rule also performed molecule-level transformations (`!rxnCenterEmpty`), emitting `1*k` instead of `2*k` on symmetric dimers (`-50%` rate error) and silently dropping entire distinct product species and reactions on asymmetric dimers.
   - **Minimal reproducers**:
     - Symmetric dimers: `@EC:A(s~0) -> @CP:A(s~1) 0.6` on `@EC:A(b!1,s~0).A(b!1,s~0) 100`, and 2D surface `@PM:R(s~0) -> @ENM:R(s~1) 0.6` on `@PM:R(a!1,s~0).R(a!1,s~0) 100`.
     - Asymmetric dimer: `@EC:A(s~0) -> @CP:A(s~1) 0.6` on `@EC:A(b!1,s~0,t~0).A(b!1,s~0,t~1) 100`.
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 + exact closed-form kinetics + NFnext/NFcore)**: `BNG2.pl` emits `2*_rateLaw1` (`A_cp(2) = 200*(1 - exp(-2.4)) = 181.856`) on both symmetric dimers and `3` species / `2` reactions (`P_t0(2) = P_t1(2) = 45.464`) on the asymmetric dimer. Before fix, BNG3 NetGen emitted `1*rateLaw1` (`139.761`) on the symmetric dimers and only `2` species / `1` reaction (`P_t1 = 0.0`, `100%` error) on the asymmetric dimer.
   - **Root cause**: Line 3437 computed `singleEmbeddingPerSpecies = speciesLevelTransport || speciesLevelDeletion;` without checking `rxnCenterEmpty`. Restricting species-transport single-embedding collapse to `speciesLevelTransport && rxnCenterEmpty` preserves `1*k` for pure species transport while preserving full reaction-center multiplicity and all distinct product isomers when molecule-level edits are present.
   - **Fix commit**: `575d4384` (`fix(netgen): preserve reaction-center multiplicity on species-transport rules with molecule edits`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_26.py::test_netgen_species_transport_with_state_change_preserves_multiplicity` (3D volume & 2D surface)
     - `tests/python/test_redteam_2026_12_26.py::test_netgen_species_transport_with_state_change_generates_all_asymmetric_products`

3. **RT-2026-12-26-03 (High — `cpp/nfnext/src/from_bng.cpp`, `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`)**: Pure species-level prefix transport rules with no molecule-level edits (`@EC:A() -> @CP:A()` in both NFnext and NFcore, and 2D `@PM:R() -> @ENM:R() MoveConnected` in NFcore) fired at `N*k` scaled by the number of matching molecules in a complex (`2*k` on dimers, `3*k` on trimers) instead of `1*k` per complex as in canonical `BNG2.pl` and BNG3 NetGen/ODE/SSA.
   - **Minimal reproducers**: `@EC:A() -> @CP:A() 0.6` on asymmetric dimer `@EC:A(b!1,c,s~0).A(b!1,c,s~1) 100` and trimer `@EC:A(b!1,c,s~0).A(b!1,c!2,s~1).A(b,c!2,s~0) 100`; `@PM:R() -> @ENM:R() 0.6 MoveConnected` on `@PM:R(a!1,s~0).R(a!1,s~1) 100`; symmetric dimer pattern `@EC:A(b!1).A(b!1) -> @CP:A(b!1).A(b!1) 0.6`.
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 + exact closed-form kinetics + BNG3 ODE/SSA)**: Exact `1*k` yields `139.76` (dimers) and `209.64` (trimer). Before fix, NFnext gave `182.50` (3D dimer, `2*k`) and `291.75` (3D trimer, `3*k`), and NFcore gave `182.80` (3D & 2D dimers, `2*k`) and `292.75` (3D trimer, `3*k`).
   - **Root cause**: In NFnext, 3D species-prefix transport emitted `ActionKind::SetCompartment` on reactant nodes, preventing `anyPureContextMatchOnce` from marking pure species-level transport patterns as `reactantMatchOnce[pi] = true` (whereas 2D surface transport skipped `SetCompartment` via `surface_transports`). In NFcore, pure species-level prefix transport patterns were never marked `setMatchOnce` (nor skipped in `withinPatternSymmetryFactor` to avoid double symmetry division).
   - **Fix commit**: `ab193b6e` (`fix(nfnext,nfcore): fire pure species-level prefix transport once per complex`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_26.py::test_nfnext_and_nfcore_pure_species_transport_fires_once_per_complex` (4 geometries x `nfnext`, `nfcore`)
     - `tests/python/test_redteam_2026_12_26.py::test_nfnext_and_nfcore_species_transport_with_state_change_keeps_2x_rate` (`nfnext`, `nfcore`)

4. **RT-2026-12-26-04 (High — `cpp/io/NetWriter.hpp`, `cpp/io/NetWriter.cpp`, `cpp/io/SbmlWriter.hpp`, `cpp/io/SbmlWriter.cpp`)**: `write_sbml()` silently dropped `setVolume(...)` actions in multi-phase protocols and baked static initial compartment sizes into reaction `<kineticLaw>` MathML for both `setVolume(...)` and `setParameter("<vol_param>", ...)` protocols, producing `-51.8%` trajectory errors when simulated in `libRoadRunner`.
   - **Minimal reproducer**: `EC 3 V_ec` (and `EC 3 2.0`), `PM 2 V_pm EC`, `A(b)@EC + B(a)@PM -> A(b!1)@EC.B(a!1)@PM kf`, `0 -> @EC:A(b) ks`, `simulate(t_end=>2)`, `setVolume("EC", 8.0)` (or `setParameter("V_ec", 8.0)`), `simulate(t_end=>4, continue=>1)`.
   - **Independent oracle comparison (`libRoadRunner` 2.10.0 + `libsbml` 5.21.1 + exact mass balance `A_free + AB = 220`)**: BNG3 ODE yields `A_free = 141.535, AB = 78.465` (`sum = 220.0`); before fix, exported SBML simulated in `libRoadRunner` yielded `A_free = 68.281, AB = 79.719` (`sum = 148.0`, `-51.8%` error on `A_free`).
   - **Root cause**: `NetWriter::isDynamicCompartment()` and `dynamicUnitConversionExpression()` only inspected `model.getEvents()` and ignored multi-phase `setvolume`/`setparameter` actions, and `SbmlWriter::collectActionPhaseEvents()` omitted `setvolume`. Added optional `includeActionPhaseMutations` to `NetWriter` (kept `false` for `.net` export, enabled in `SbmlWriter` when emitting action-phase events), referenced compartment IDs directly for `setvolume`-targeted compartments, omitted conflicting `<assignmentRule>`s on `setvolume`-targeted compartments (preserving SBML L3V2 rule 21202), and emitted `<eventAssignment>`s for `setvolume`.
   - **Fix commit**: `71435edd` (`fix(sbml): preserve multi-phase setVolume and volume-parameter updates in SBML export`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_26.py::test_sbml_writer_multiphase_compartment_volume_update_matches_roadrunner` (`setVolume_param_vol`, `setVolume_literal_vol`, `setParameter_vol_param`)

5. **RT-2026-12-26-05 (High — `cpp/io/SbmlWriter.cpp`)**: `write_sbml()` multi-phase action event synthesis failed in three ways: (a) arithmetic expression values (`setConcentration("A()", "2*c0 + 5")`, `addConcentration("A()", "1.5*c0")`, `setParameter("k", "0.15*c0")`) were mangled through `makeValidSBMLId()` into undeclared `<ci> _2_c0___5 </ci>` identifiers failing `libsbml` L3V2 validation and crashing `libRoadRunner`; (b) multiple mutations to the same target within one phase (`setConcentration` + `addConcentration`, repeated `addConcentration`, chained `setParameter`) overwrote earlier mutations instead of composing them (`-26%` to `-28%` error); and (c) parameter-valued `t_end` arguments (e.g. `t_end=>t_mid`) failed `std::stod` and collapsed event trigger time to `0.0`.
   - **Minimal reproducer**: 7 multi-phase protocols with `t_end=>t_mid` (`t_mid = 1.0`) exercising `setConcentration`/`addConcentration`/`setParameter` expressions, `setConcentration` + `addConcentration`, repeated `addConcentration`, and chained parameter/species assignments in one phase.
   - **Independent oracle comparison (`libRoadRunner` 2.10.0 + `libsbml` 5.21.1 `checkConsistency()`)**: Before fix, all 7 cases failed (`libsbml` invalid `<ci>` errors on expression cases and `-26.2%` / `-27.7%` trajectory errors on composed `setConcentration`/`addConcentration` cases). After fix, all 7 pass `libsbml` validation with `0` errors and match `libRoadRunner` within `1e-3`.
   - **Root cause**: `collectActionPhaseEvents()` only parsed `t_end` with `std::stod`, and `writeEvents()` overwrote `dedupedAssignments[slot]` and rendered non-numeric `valStr` as a single `<ci>` identifier instead of parsing with `parser::parseExpression()`, substituting earlier same-phase parameter/volume assignments, composing additive deltas (`+`), and lowering via `exprToMathML()`.
   - **Fix commit**: `61f8f6ac` (`fix(sbml): parse multi-phase action expressions and compose same-phase mutations`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_26.py::test_sbml_writer_multiphase_expressions_and_composed_mutations_match_roadrunner` (7 parametrized cases)

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 3 — Compartments & cBNGL (vs `BNG2.pl` 2.9.5, native `NFsim`, exact laws)**:
  - Surface-volume binding/unbinding (`EC 3 -> PM 2 -> CP 3`), trimolecular 3D and mixed 3D+3D+2D compartments (ODE, SSA, NFnext; NFcore fail-closed), zero-order synthesis into 3D/2D compartments and spanning complexes (ODE, SSA, NFnext, NFcore), `MoveConnected` endocytosis (`EC -> PM -> CP -> ENM -> EN`), `DeleteMolecules` on membrane-spanning 3-compartment complexes (prefix & suffix), unqualified cross-compartment binding and homodimers (adjacent vs non-adjacent rejection), 2D homodimers + surface binding, molecule-level transport in bound complexes, prefix-compartment product filters (`include_products`/`exclude_products`) in ODE/SSA/NFnext/NFcore, compartmental `Sat`/`MM`/`Hill`/`Arrhenius`, compartmental `substanceUnits("Concentration")`, compartmental local functions with prefix & suffix observables, and `setVolume` + `continue=>1` across ODE, SSA, PLA, PSA, and NFnext (NFcore fail-closed).
- **Lane 6 — SBML Atomizer Import/Export & Round-Tripping (vs `libRoadRunner` 2.10.0, `libsbml` 5.21.1, exact analytical laws)**:
  - Core SBML L3V2 events (`delay`, `useValuesFromTriggerTime=false`, `initialValue=false` + `delay`, `persistent=false` cancellation, constant & dynamic `priority`, simultaneous compartment + concentration species assignment in both XML orders, re-firing sawtooth oscillator, cascading `time>=1` + `S1>15` in both `from_sbml` and `sbml_to_bngl` -> `run`, and simulating past default `t_end=10`).
  - Dynamic compartment `rateRule` & `assignmentRule` with `hasOnlySubstanceUnits="false"`, species `rateRule` in dynamic `rateRule` compartment (and fail-closed on `assignmentRule`-driven compartment), `rateOf` csymbol on concentration species in non-unit and dynamic compartments, dynamic stoichiometry (`assignmentRule` & `eventAssignment` on `speciesReference`), non-integer static stoichiometry, duplicate `speciesReference`, local parameter & `functionDefinition` parameter shadowing, nested `piecewise`, `initialAssignment` chains + stoichiometry, MathML `rem`/`quotient`/`ceiling`/`factorial`, model + species `conversionFactor`, nonlinear `algebraicRule` (IDA), L3V1 `fast="true"` linear & nonlinear `2:1` QSSA reactions (and fail-closed when combined with events), `delay(S1, tau)` in non-unit compartment.
  - SBML `comp` package (vs `libsbml` `CompFlatteningConverter` + `libRoadRunner`): `timeConversionFactor` + `extentConversionFactor` + `replacedElement` `conversionFactor`, `replacedBy` + `deletion` + submodel `event` with `timeConversionFactor`, 2-level nested submodels with composed `timeConversionFactor`, submodel `rateRule` + `timeConversionFactor` + `replacedElement` `conversionFactor`, replaced compartment size with concentration species, and `portRef` replacement.
  - `SbmlWriter` (`write_sbml()` vs `libRoadRunner`): compartmental surface-volume + zero-order synthesis, compartmental `Sat`/`MM`/`Hill`, compartmental `TotalRate` homodimers, `tfun` (linear time-indexed & observable-indexed), and multi-phase `setConcentration`/`addConcentration`.


---

## 2026-12-27

- **Base**: `origin/fix/daily-redteam-2026-12-26` (`37216206`) in `akutuva21/BNG3` — stacked on `#37` (`fix/daily-redteam-2026-12-26`)
- **Branch**: `fix/daily-redteam-2026-12-27`
- **Hunted lanes**:
  - **Lane 1**: Parser, Lexer, Expressions & Actions (`cpp/parser/`, `cpp/ast/`, `cpp/actions/`, `cpp/compile/`: expression precedence, math builtins, `if()` short-circuiting, `saveParameters`/`resetParameters`, `saveConcentrations`/`resetConcentrations`, `setConcentration`/`addConcentration` expressions and non-canonical complexes, `setVolume`, `t_start`, `sample_times`, `stop_if`, `parameter_scan`, `bifurcate`, `readFile(.net)`, `writeModel`, `InMemoryActionExecutor` vs `ActionDispatch`, bidirectional rule modifiers, and multi-clause filter lowering vs `BNG2.pl` 2.9.5)
  - **Lane 5**: Stochastic & Network-Free Solvers (SSA, PLA, PSA, HPP, NFnext, NFcore, RuleMonkey: symmetry factors with filters/MatchOnce/local functions, multi-clause `include_reactants`/`include_products`, `Sat`/`MM`/`Hill` with within-pattern and cross-reactant symmetry, `Arrhenius` energy rules + `setParameter`, `TotalRate` vs native `NFsim`, `DeleteMolecules`, polyvalent bonds, bond rewiring, trimolecular rules, `equil`, `bng3_events`, and HPP population maps vs `BNG2.pl` 2.9.5, native `NFsim`, and ODE/exact kinetics)
- **Open PRs deduplicated against**: `#41` (`fix/oracle-fuzz-2026-12-27`: CVODE delay discontinuities), `#40`/`#28` (`perf/daily-wasm-2026-12-26`: WASM Host ABI & writers), `#39`/`#32` (`chore/daily-code-health-2026-12-26`), `#38`/`#35` (`perf/daily-netgen-nfnext-2026-12-26`), `#37`/`#31` (`fix/daily-redteam-2026-12-26`, stack base), `#36`/`#29` (`perf/evolve-*`: Metal/PLA), `#34` (`docs/weekly-sync-2026-12-25`), `#30` (`fix/cov-blindspots-2026-12-25`: JAX SSA, units, volume gradients, contact maps). Open issues deduplicated against: `#33`, `#26`.

### Fixed Bugs

1. **RT-2026-12-27-01 (Critical — `cpp/compile/CompiledRule.hpp`, `cpp/compile/CompiledRule.cpp`, `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`)**: `CompiledRuleDirection::wholeReactantPermutationFactor()` dropped the canonical BioNetGen reaction-center permutation symmetry factor (`0.5` -> `1.0`) whenever symmetric multi-reactant rules carried asymmetric reactant/product filters (`include_reactants`, `include_products`, `exclude_products`), one-sided `{MatchOnce}`, or `%tag` local function scopes, causing `NFcore` and `RuleMonkey` (`method=>"rm"`) to run at `2x` their true rate (`+16.6σ` to `+38.9σ` error).
   - **Minimal reproducers**:
     - `A(s~0) + A(s~0) -> A(s~1) + A(s~1) k <mod>` for `<mod>` in `{include_reactants(1,A(t~1)), include_products(1,A(t~1)), exclude_products(1,A(t~1))}` on `A(s~0,t~0) 100`, `A(s~0,t~1) 200`.
     - `{MatchOnce}A(s~0) + A(s~0) -> A(s~1) + A(s~1) k` on `A(b!1,s~0).A(b!1,s~0) 150`.
     - `%x:A(s~0) + A(s~0) -> %x:A(s~1) + A(s~1) f1(x)` with `f1(x) = k * (1 + 4 * T1(x))` on `A(s~0,t~0) 100`, `A(s~0,t~1) 200`.
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 `.net` + `.xml` + ODE, BNG3 ODE/SSA/NFnext)**:
     - `BNG2.pl` emits `symmetry_factor="0.5"` in XML and `0.5*k` in `.net` on all 5 cases; `BNG2.pl` ODE, BNG3 ODE/SSA, and `NFnext` agree (`A1t0=44.80, A1t1=163.79` for `include_reactants`/`include_products`; `A1t0=84.18, A1t1=52.38` for `exclude_products`; `A1=179.37` for one-sided `{MatchOnce}`; `A1t0=73.53, A1t1=185.83` for 1-arg local function).
     - Before fix, `NFcore` and `RuleMonkey` yielded `A1t0=52.76±0.88` / `A1t1=183.80±0.66` (`+30.5σ` / `+36.7σ`), `A1t0=94.92±0.46` (`+28.1σ`), `A1=228.64±1.15` (`+38.9σ`), and `A1t0=81.80±0.67` / `A1t1=194.00±0.47` (`+16.6σ` / `+17.5σ`).
   - **Root cause**: `wholeReactantPermutationFactor()` pinned local-scope reactants, required equal per-pattern `isMatchOnce()`, and rejected permutations whenever `!filtersInvariant(perm, permProd)`. Added `bool reactionCenterOnly = false` to `wholeReactantPermutationFactor()` and passed `reactionCenterOnly=true` from `NFinput_reactions_fromCompiled.cpp` so `NFcore` and `RuleMonkey` compute canonical BioNetGen reaction-center symmetry (matching `BNG2.pl`, `NetworkGenerator`, and `NFnext`) while preserving legacy `XmlWriter` contract compatibility.
   - **Fix commit**: `7a063b98` (`fix(nfcore,rm): preserve reaction-center symmetry on symmetric rules with filters, MatchOnce, or local scopes`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_27.py::test_nfcore_and_rm_preserve_homodimer_symmetry_with_asymmetric_filters` (3 modifiers x `nfcore`, `rm`)
     - `tests/python/test_redteam_2026_12_27.py::test_nfcore_and_rm_preserve_homodimer_symmetry_with_onesided_matchonce` (`nfcore`, `rm`)
     - `tests/python/test_redteam_2026_12_27.py::test_nfcore_and_rm_preserve_homodimer_symmetry_with_scoped_local_function` (`nfcore`, `rm`)

2. **RT-2026-12-27-02 (High — `cpp/compile/CompiledRule.cpp`)**: Separate `include_reactants` or `include_products` modifier clauses targeting the same pattern slot (e.g., `include_reactants(1,B()) include_reactants(1,C())` or `include_products(1,B()) include_products(1,C())`) were stored as separate `CompiledFilter` entries and evaluated conjunctively (`AND`) across all three network-free engines (`NFnext`, `NFcore`, `RuleMonkey`) instead of disjunctively (`OR`), causing `100%` error (zero reactions fired).
   - **Minimal reproducer**: `A(b!1,s~0).B(a!1) 100`, `A(b!1,s~0).C(a!1) 100`, `A(b!1,s~0).D(a!1) 100` with `A(s~0) -> A(s~1) 0.5 include_reactants(1,B()) include_reactants(1,C())` (and `include_products(1,B()) include_products(1,C())`).
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 ODE + XML, BNG3 ODE/SSA/PLA/PSA)**: `BNG2.pl` lowers separate clauses identically to comma-separated `include_reactants(1,B(),C())` (a single `<ListOfIncludeReactants>` with both patterns) and yields `A1(1.5) = 105.53` (matched by BNG3 ODE, SSA, PLA, and PSA). Before fix, `NFnext`, `NFcore`, and `RuleMonkey` all yielded `A1(1.5) = 0.00 ± 0.00` (`-100%` error).
   - **Root cause**: `parseFilter()` in `cpp/compile/CompiledRule.cpp` appended each modifier string as a distinct `CompiledFilter` rather than coalescing repeated clauses sharing `(include, products, patternIndex)`. Coalescing them in `parseFilter()` gives every compiled consumer (`NFnext`, `NFcore`, `RuleMonkey`) canonical per-slot `Rinclude`/`Pinclude`/`Rexclude`/`Pexclude` semantics.
   - **Fix commit**: `9e91bd0d` (`fix(compile): coalesce repeated per-slot include/exclude filter clauses disjunctively`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_27.py::test_nf_engines_coalesce_repeated_slot_filter_clauses_disjunctively` (4 filter combinations x `nfnext`, `nfcore`, `rm`)

3. **RT-2026-12-27-03 (High — `cpp/nfsim/NFreactions/transformations/transformationSet.hh`, `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`, `cpp/nfsim/NFreactions/reactions/reaction.cpp`)**: `SatRxnClass::update_a()` and `HillRxnClass::update_a()` applied within-pattern reactant symmetry (`baseRate`) to the *finished* saturated propensity instead of scaling each reactant's over-counted match count inside the nonlinear saturation/Hill denominator, causing `-21%` to `-56%` (`-18σ` to `-37σ`) rate errors in `NFcore` and `RuleMonkey` whenever a `Sat` or `Hill` rule had a symmetric reactant pattern (`A(b!1,s~0).A(b!1,s~0)`).
   - **Minimal reproducers**:
     - Unimolecular symmetric dimer `Sat` & `Hill`: `A(b!1,s~0).A(b!1,s~0) -> A(b!1,s~1).A(b!1,s~1) Sat(100, 50)` and `Hill(100, 50, 2)` on `200` dimers.
     - 2-reactant `Sat` with symmetric 1st reactant: `A(b!1,s~0).A(b!1,s~0) + E() -> A(b!1,s~1).A(b!1,s~1) + E() Sat(5, 50)`.
     - 2-reactant `Sat` (1-denom & 2-denom) and `Hill` combining *both* within-pattern and cross-reactant symmetry: `A(b!1,s~0).A(b!1,s~0) + A(b!1,s~0).A(b!1,s~0) -> ...`.
   - **Independent oracle comparison (`BNG2.pl` 2.9.5 `.net` + ODE, BNG3 ODE/SSA/PSA)**:
     - `BNG2.pl` and BNG3 ODE/SSA/PSA yield `Adim1(2.0) = 279.78` (`sat_unimol_sym_dimer`, `sat_2react_sym_sub`), `311.72` (`hill_unimol_sym_dimer`), `292.82` (`sat_2react_both_sym_dimers_1denom`), `330.60` (`sat_2react_both_sym_dimers_2denom`), and `306.75` (`hill_2react_both_sym_dimers`).
     - Before fix, `NFcore` and `RuleMonkey` yielded `173.84±2.98` (`-37.9%, -35.5σ`), `197.68±3.06` (`-36.6%, -37.3σ`), `171.04±4.45` (`-38.9%, -24.4σ`), `223.52±3.70` (`-23.7%, -18.7σ`), `144.64±5.74` (`-56.2%, -32.4σ`), and `242.08±3.56` (`-21.1%, -18.2σ`).
   - **Root cause**: `withinPatternSymmetryFactor()` returned only a scalar product folded into `TransformationSet::symmetryFactor` (`baseRate`), so `SatRxnClass` and `HillRxnClass` evaluated `baseRate * Sat(raw_0, raw_1)` instead of `c_cross * Sat(raw_0 * w_0, raw_1 * w_1)`. Exposed per-reactant within-pattern symmetry factors on `TransformationSet`, populated them from `withinPatternSymmetryFactor()`, scaled each reactant count (and 2-reactant `validPairs / raw_0`) by `withinSym(i)` inside `SatRxnClass::update_a()` and `HillRxnClass::update_a()`, and applied only `outerSym = baseRate / prod_i withinSym(i)` to the finished propensity.
   - **Fix commit**: `c62c31b8` (`fix(nfcore,rm): apply within-pattern symmetry inside Sat and Hill rate laws`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_27.py::test_nfcore_and_rm_sat_and_hill_scale_within_pattern_symmetry_inside_rate_law` (6 cases x `nfcore`, `rm`)
     - `tests/python/test_redteam_2026_12_27.py::test_nfcore_and_rm_sat_homodimer_keeps_cross_reactant_symmetry_outer` (`nfcore`, `rm`)

### Deferred / Reproduced Only

- **`XmlWriter` (`writeXML()`) omitting `symmetry_factor="0.5"` on symmetric multi-reactant rules with asymmetric filters / one-sided `{MatchOnce}` / `%tag` local scopes (`cpp/io/XmlWriter.cpp`, `cpp/compile/CompiledRule.cpp`)**: `BNG2.pl` 2.9.5 emits `symmetry_factor="0.5"` in BNG-XML for `A(s~u) + A(s~u) -> A(s~p) + A(s~p) k exclude_products(1, B())` (as well as `include_reactants`, `include_products`, one-sided `{MatchOnce}`, and `%x:` local scopes), whereas `BNG3`'s `XmlWriter` omits `symmetry_factor`. Deferred on the `XmlWriter` path only because an existing frozen test (`tests/python/test_audit_2026_12_01_comp.py::test_comp1_single_product_filter_and_asymmetric_controls`, case `asym_prod_filter`) explicitly asserts `"symmetry_factor=" not in xml`, requiring a maintainer contract decision before changing `XmlWriter`'s emission. Direct `NFcore` and `RuleMonkey` execution are fully fixed in `7a063b98`.

### Probed / Clean Surfaces

- **Lane 1 — Parser, Lexer, Expressions & Actions (vs `BNG2.pl` 2.9.5 & exact laws)**:
  - Math builtins & edge cases across `ODE`, `SSA`, `PLA`, `PSA`, `NFnext`, `NFcore`, `RM`: `rem(-7,3)`, `quotient(-7,3)`, `rint(2.5)`/`rint(3.5)` (matching `BNG2.pl` round-half-away-from-zero), `ln`/`log10`/`log2`, `min`/`max`/`sum`/`avg` (3-arg), `mratio`, `factorial`, `if()` short-circuiting untaken `1/0` division, `^^` XOR, observable-indexed `step`-TFUN, zero-arg functions without parens.
  - Action chains across solvers & `InMemoryActionExecutor` vs `bng_cpp` CLI: `saveParameters`/`resetParameters` (with derived params, compartment volumes, overwritten derived formulas), `setParameter` with expressions, `setConcentration`/`addConcentration` with expressions and non-canonical site/complex ordering (including generated species in `NFnext`), `saveConcentrations`/`resetConcentrations`, `setVolume` + `continue=>1`, `t_start` + `sample_times` + `continue=>1`, `stop_if` + `continue=>1`, `print_functions=>1`, `parameter_scan` (`reset_conc=0/1`, reverse `par_min > par_max`, `ode`/`ssa`/`pla`/`psa`/`nfnext`/`nfcore`), `bifurcate` vs `BNG2.pl`, `readFile(.net)` action chains, `writeModel({evaluate_expressions=>1})`, `substanceUnits("Concentration")`, and bidirectional rules with `include_reactants`/`exclude_products`/`{MatchOnce}`.
- **Lane 5 — Stochastic & Network-Free Solvers (vs `BNG2.pl` 2.9.5, native `NFsim`, ODE, exact laws)**:
  - `SSA`, `PLA`, `PSA`, `NFnext`, `NFcore`, and `RuleMonkey`: `Arrhenius` energy patterns (homodimer with `phi != 0.5`, overlapping patterns, `setParameter` on `G`, `Ea0`, `phi` + `continue=>1`), `MM` with symmetric dimer substrate, `Sat`/`Hill` with pure homodimer reactants, `{MatchOnce}` on bimolecular & both-sided homodimer rules, polyvalent double-bond unbinding (`+` and `.`), multi-site `A(b,b) + A(b,b)` homodimer, intermolecular and intramolecular bond rewiring, `DeleteMolecules` (partial & homodimer), `Species` count-relation observables (single & multi-pattern) in functional rates, symmetric dimer synthesis (`0 -> A(b!1).A(b!1)`), catalyst/deletion/head-to-tail asymmetric identical reactants, trimolecular `3A` and `2A+B`, `time`-dependent step pulses starting from `0` (`NFcore`/`RM`), `equil` equilibrium (`NFcore`/`RM`), `bng3_events` (`SSA` exact, `PLA`/`PSA`/`NFnext`/`NFcore`/`RM` fail-closed), `TotalRate` functional rate vs native `NFsim`, and HPP (`generate_hybrid_model`: homodimer, binding, `Species A()==0` across `NFnext`/`NFcore`/`RM`).


---

## 2026-12-28

- **Base**: `origin/fix/daily-redteam-2026-12-27` (`b681412b`, stacked on PR `#42`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2026-12-28`
- **Hunted lanes**:
  - **Lane 4**: ODE, DAE/IDA, Analytical Jacobians, Native Events (`bng3_events`), Delays (`delay=`, `delay()`), and TFUN (`cpp/engine/OdeIntegrator.cpp` vs closed-form analytical solutions, `libRoadRunner` 2.10.0, and cross-solver parity)
  - **Lane 7**: Exporters & Cross-Backend Serialization (`cpp/io/NetWriter.cpp`, `SbmlWriter.cpp`, `PythonExportWriter.cpp`, `CppExportWriter.cpp`, `MatlabWriter.cpp`, `MexWriter.cpp`, `XppOdeWriter.cpp`, `BnglWriter.cpp`, `NetReader.cpp`, `python/bionetgen/jax_ode.py`, and `python/bionetgen/modelapi/sympy_odes.py`)
- **Open PRs deduplicated against**: `#47` (`fix/cov-blindspots-2026-12-28`: MCP perturbation/edits), `#46` (`fix/oracle-fuzz-2026-12-28`: clock-function `time()` event roots & cyclic algebraic rule elimination), `#45` (`perf/daily-wasm-2026-12-27`: WASM/writer perf including `XppOdeWriter`/`SbmlMultiWriter`), `#44` (`perf/evolve-2026-12-27`: `Ullmann`/`PatternMatching`), `#43` (`chore/daily-code-health-2026-12-27`), `#42` (`fix/daily-redteam-2026-12-27`), `#41` (`fix/oracle-fuzz-2026-12-27`: CVODE reinit on propagated delay discontinuities), `#37`, `#31`, `#30` (`jax_ssa.py`).

### Fixed Bugs

1. **RT-2026-12-28-01 (Critical — `cpp/io/NetWriter.cpp`, affecting all 7 exporters: `SbmlWriter`, `SbmlMultiWriter`, `PythonExportWriter`, `CppExportWriter`, `MatlabWriter`, `MexWriter`, `XppOdeWriter`, plus `sympy_odes`)**:
   - **(a)** `detail::expandTopLevelRateExpression()` inlined user functions (`inlineModelFunctions`) *before* calling `expandSingleSaturatingMacro(..., /*allowExplicitSubstrateTopLevel=*/true, consumedReactants)`. Any user function returning an explicit-substrate saturating builtin (`f() = Sat(Vmax, Km, Ctot)`, `f() = MM(Vmax, Km, Ctot)`, `f() = MM(Vmax, Km, Ctot, E)`, or `f() = Hill(Vmax, Km, n, Ctot)`) was misclassified as a top-level implicit saturating rate macro, dropping the reactant concentration factor `* [A]` (and for `Sat(Vmax, Km, Ctot)`, even discarding `Ctot` and substituting `[A]`), producing `+387%` to `+531%` errors across every ODE/SBML/code exporter.
   - **(b)** Inside `expandSingleSaturatingMacro()`, direct top-level explicit-substrate 3/4-arg `MM(kcat, Km, S[, E])` and 4-arg `Hill(Vmax, Kh, n, S)` on 2+ reactant rules (`A() + B() -> C() MM(Vmax, Km, Dtot, E)` / `Hill(Vmax, Km, n, Dtot)`) erroneously multiplied the complete explicit flux by extra reactants `R_1 * R_2 * ...` (`* [B]`), disagreeing with `OdeIntegrator.cpp` lines 3464/3474/3480 by `-36%` to `-38%`.
   - **Minimal reproducers**:
     - `A(0)=5, C(0)=4`, `f_rate() = Sat(2, 3, Ctot) | MM(2, 3, Ctot) | MM(2, 3, Ctot, 1) | Hill(2, 3, 2, Ctot)`, `A() -> B() f_rate()`, `t_end=2.0`.
     - `A(0)=5, B(0)=4, D(0)=3`, `A() + B() -> C() MM(2, 3, Dtot, 1) | MM(2, 3, Dtot) | Hill(2, 3, 2, Dtot)`, `t_end=1.0`.
   - **Independent oracle comparison (closed-form analytical solutions + native `OdeIntegrator` + `libRoadRunner` 2.10.0 + executed `writeCPYfile` + compiled SUNDIALS `writeCPPfile`)**:
     - Exact `A(2)` for `sat3`/`mm3`/`mm4`/`hill4` function rates: `0.508507`, `0.508507`, `0.586164`, `0.386524`. Before fix, `PythonExportWriter`, `CppExportWriter`, and `SbmlWriter`/`libRoadRunner` produced `2.770851` (`+445%`), `2.714286` (`+434%`), `2.856406` (`+387%`), and `2.440000` (`+531%`).
     - Exact `A(1)` for direct 2-reactant `mm4`/`mm3`/`hill4`: `4.082763`, `4.000000`, `4.000000`. Before fix, exporters produced `2.600...` and `2.471518` (`-36%` to `-38%`).
   - **Root cause**: `expandTopLevelRateExpression()` checked top-level saturating macros on the post-inlined AST instead of the original `rawExpr`, and `expandSingleSaturatingMacro()` unconditionally appended `* reactants[1..]` for explicit-substrate `MM` (3/4-arg) and `Hill` (4-arg). Restricted `allowExplicitSubstrateTopLevel=true` to direct top-level `Sat`/`MM`/`Hill` calls on `rawExpr`, and omitted extra-reactant multiplication for explicit-substrate `MM` (3/4-arg) and `Hill` (4-arg).
   - **Fix commit**: `cfb2d954` (`fix(io): preserve explicit-substrate Sat/MM/Hill function rates and direct multi-reactant fluxes in exporters`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_28.py::test_exporters_preserve_explicit_sat_mm_hill_function_rates` (`sat3`, `mm3`, `mm4`, `hill4` across ODE, Python export, compiled C++ export, SBML/`libRoadRunner`)
     - `tests/python/test_redteam_2026_12_28.py::test_exporters_preserve_direct_explicit_mm_and_hill_multi_reactant_flux` (`mm4`, `mm3`, `hill4` across ODE, Python export, compiled C++ export, SBML/`libRoadRunner`)

2. **RT-2026-12-28-02 (Critical — `cpp/engine/OdeIntegrator.cpp`, `cpp/io/NetWriter.cpp`, `python/bionetgen/jax_ode.py`, affecting `ODE`, `SSA`, `PLA`, `PSA`, `JAX ODE`, and all 7 exporters)**:
   - `isImplicitSaturatingMacro()` and `containsImplicitSaturatingMacroForArity()` matched `nargs >= 2 && nargs <= reactants.size() + 1` for `Sat`, misclassifying the explicit 3-arg expression builtin `Sat(Vmax, Km, S)` (`Expression.cpp:1042`, also emitted by BNG3's SBML Atomizer into `begin functions`) as a 2-reactant implicit saturation macro `Sat(k, K1, K2)` whenever used inside a user function or compound expression on a 2+ reactant rule.
   - **Minimal reproducer**: `A(0)=10, D(0)=10, C(0)=4`, `f_sat() = Sat(2, 3, Ctot)` (and `1.0 + Sat(2, 3, Ctot)`), `A() + D() -> B() f_sat()`, `t_end=0.5`.
   - **Independent oracle comparison (closed-form `10/(1 + 10*k_eff*t)` + `NFcore` stochastic ensemble)**:
     - Exact `A(0.5) = 1.489362` (bare) and `0.853659` (compound); `NFcore` matched exact (`1.5250 ± 0.1117`).
     - Before fix, BNG3 `ODE`, `SSA`, `JAX ODE`, and all exporters evaluated `2*A/(3+A) * D/(Ctot+D)`, yielding `9.458446` (`+535%` error) and `1.601952` (`+88%` error).
   - **Root cause**: `isImplicitSaturatingMacro` treated `nargs == 3` for `Sat` as implicit when `reactants.size() >= 2`. Excluded `nargs == 3` from embedded/function-inlined implicit `Sat` classification across `OdeIntegrator.cpp`, `NetWriter.cpp`, and `jax_ode.py` while keeping canonical direct top-level `A() + B() -> C() Sat(k, K1, K2)` intact via the dedicated top-level special-rate path.
   - **Fix commit**: `9b54cf2b` (`fix(ode,io,jax): treat 3-arg Sat(Vmax,Km,S) inside functions and compound rates as explicit builtin`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_28.py::test_sat3_builtin_in_function_on_two_reactant_rule_matches_exact` (`bare_sat3`, `compound_sat3` across ODE, SSA, Python export, compiled C++ export, SBML/`libRoadRunner`, `.net` round-trip, and JAX ODE)
     - `tests/python/test_redteam_2026_12_28.py::test_direct_top_level_sat3_two_reactant_macro_preserved`

3. **RT-2026-12-28-03 (High — `cpp/engine/OdeIntegrator.cpp`)**:
   - `OdeIntegrator::scanExpressionDelaysAndTfun()` recursed into `delay(expr, tau)` without propagating the enclosing constant lag `tau` onto inner `step`-TFUN knots, affine-time `tfun` counters, time-dependent parameters, or clock/state piecewise comparison surfaces (`if(time >= ..., ...)` / `if(Atot >= ..., ...)`). In addition, the fallback scan over all 0-arg model functions registered unshifted comparison roots for helper functions that were only invoked inside `delay(fn(), tau)`.
   - **Minimal reproducers**:
     - `pulse() = tfun([0, 0.5, 0.55, 2.0], [0, 100, 0, 0], time, method=>"step")`, `f() = delay(pulse(), 0.5)`, `0 -> B() f()`, `t_end=2, n_steps=4` (plus affine `2*time`, parameter-backed `p_pulse`, nested `delay(delay(pulse(), 0.2), 0.3)`, and clock `if(time >= 0.5 && time < 0.55, 100, 0)`).
     - `A(0)=10, A() -> 0 1`, `spulse() = if(Atot >= 5.0 && Atot < 5.05, 100, 0)`, `f() = delay(spulse(), 0.5)`, `0 -> B() f()`, `t_end=2, n_steps=4`.
   - **Independent oracle comparison (closed-form pulse integrals + fine-grid CVODE)**:
     - Exact delayed clock pulse integral is `B(2) = 5.000000` (fine-grid `n_steps=400` yields `5.000000`); before fix, `n_steps=4` stepped completely over the delayed pulse (`B(2) = 0.0`, `100%` error) across all 5 variants.
     - Exact delayed state `if()` pulse integral is `B(2) = 100 * ln(5.05 / 5.0) = 0.995033`; before fix, CVODE aborted with `RuntimeError: CVODE failed with flag -3` at `t = 1.18319685`.
   - **Root cause**: `scanExpressionDelaysAndTfun()` lacked a cumulative `clockDelayOffset` parameter and scanned auxiliary 0-arg helper functions with `scanClockComparisons = true`. Propagated `clockDelayOffset + delay` into `delay(expr, tau)`'s inner expression (shifting inline/file-backed time knots, clock comparison surfaces, time-dependent parameter bodies, and wrapping state-dependent TFUN/comparison surfaces in `delay(..., offset)`), and set `scanClockComparisons = false` on the fallback helper-function loop since active reactions, parameters, compartment volumes, and algebraic residuals already scan expanded expressions at their actual call-site offsets.
   - **Fix commit**: `9e25ebd5` (`fix(ode): shift inner step-TFUN knots and clock/state discontinuity surfaces by enclosing delay(expr, tau)`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_28.py::test_delay_preserves_inner_clock_step_tfun_and_piecewise_pulses` (`step_tfun`, `affine_step_tfun`, `param_step_tfun`, `nested_delay_step_tfun`, `clock_if_pulse`)
     - `tests/python/test_redteam_2026_12_28.py::test_delay_preserves_inner_state_if_pulse_without_cvode_failure`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 4 — ODE, DAE/IDA, Analytical Jacobians, Native Events, Delays & TFUN (vs exact laws & cross-solver parity)**:
  - Dense BDF (`sparse=>0`) vs sparse GMRES (`sparse=>1`) vs Adams (`stiff=>0`) analytical Jacobian parity on stiff `TotalRate` functional rates, `substanceUnits("Concentration")` + compartments, 4-arg `MM`, `Species` count-relation observables (`A()==2`), and state-dependent `pow(Atot, Btot)`.
  - Index-1 DAE/IDA (`dense` & `sparse`): nonlinear `Y^3 + Y - X = 0`, `t_start > 0`, `stop_if` on algebraic variable, `steady_state=>1`, `sample_times`, fixed `$species` in constraint, non-unit compartments, `bng3_events` with `delay > 0`, `persistent: false` cancellation, `initial_value: false` at `t=0`, event modifying differential species, and compound `&&` triggers.
  - Native events (`bng3_events`) across `continue=>1` (pending delayed events across phase boundaries, `setParameter` triggering at phase boundary, `t_start > 0` + `initial_value: false`), simultaneous delayed events with priority + `use_values_from_trigger_time: false`, re-triggering queued delayed events via oscillating flip-flop + `persistent: false` cancel-then-retrigger, state-dependent `delay` expressions, `delay(Atot, tau)` triggers, `bng3_events` + `NonConsuming` delayed reactions, `bng3_events` + `step`-TFUN, `bng3_events` + `substanceUnits("Concentration")` + compartment volume parameter updates, and `SSA` delayed parameter-mutating events.
  - Delays & TFUN across `continue=>1` and `t_start > 0`: `delay=tau` (Consuming/NonConsuming), `delay(expr, tau)` with `setParameter` and `setConcentration` between phases, state-dependent `delay(Atot, tau(Atot))` across `continue=>1`, and `step`-TFUN across `continue=>1`.
- **Lane 7 — Exporters & Cross-Backend Serialization (vs exact laws, native ODE, & `libRoadRunner` 2.10.0)**:
  - DAE fail-closed guards verified across `write_matlab`, `write_net`, `write_bngl`, `write_xml`, `write_latex`, `sympy_odes`, and `jax_ode` (with `write_sbml` / `sbml_multi` preserving `<algebraicRule>`).
  - `PythonExportWriter` (`writeCPYfile`), `CppExportWriter` (`writeCPPfile`, compiled vs SUNDIALS), `SbmlWriter` (`libRoadRunner`, 0 `libsbml` errors), `NetWriter -> NetReader`, `BnglWriter`, and `jax_ode`: `rint(-2.5)`/`rint(-3.5)`, `rem(-7,3)`, `quotient(-7,3)`, `^^` XOR, `mratio`, `if()` short-circuiting (`1/0` guard in functions and parameters), duplicate-knot `tfun`, `step`-TFUN, `TotalRate` in compartments, `fixed $species` in compartments, zero-order compartmental synthesis, time-dependent parameters, multi-arg functions, local functions with global observables + `setParameter`, compound `Sat + k`, homodimer `Sat`/`Hill`, `delay=` + `NonConsuming` + `t_start > 0`, and `bng3_events` BNGL round-trip.


---

## 2026-12-29

- **Base**: `origin/fix/daily-redteam-2026-12-28` (`f500756c`, stacked on PR `#48`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2026-12-29`
- **Hunted lanes**:
  - **Lane 6**: SBML Atomizer Import/Export & Round-Tripping (`cpp/atomizer/` Core/Multi/comp/arrays/fast_reactions/events, `cpp/io/SbmlWriter.cpp`, `cpp/io/SbmlMultiWriter.cpp`, `cpp/io/NetWriter.cpp`, `cpp/actions/ActionDispatch.cpp` vs `libRoadRunner` 2.10.0, `libsbml` 5.21.1, and exact closed-form / `scipy.integrate.solve_ivp` analytical laws)
  - **Lane 8**: Python API, CLI & Bindings (`python/bionetgen/model.py`, `bngir.py`, `crnt.py`, `identifiability.py`, `sensitivity.py`, `scan.py`, `gsa.py`, `petab.py`, `builder.py`, `modelapi/sympy_odes.py`, `modelapi/model.py` (`bngmodel`), `network/`, `simulator/librrsimulator.py` vs exact analytical laws, `BNG2.pl` 2.9.5, and native ODE)
- **Open PRs deduplicated against**: `#53` (`fix/oracle-fuzz-2026-12-29`: `delay(rateOf(...))` prehistory & algebraic-rule delays), `#52`/`#45`/`#40`/`#28` (`perf/daily-wasm-*`), `#51` (`chore/upstream-sync-2026-12-28`), `#50`/`#44`/`#36`/`#29` (`perf/evolve-*`), `#49`/`#43`/`#39`/`#32` (`chore/daily-code-health-*`), `#48`/`#42`/`#37`/`#31` (`fix/daily-redteam-*`, stack base), `#47`/`#30` (`fix/cov-blindspots-*`: MCP, JAX SSA, units, volume gradients, contact maps), `#46` (`fix/oracle-fuzz-2026-12-28`: clock-function event roots & cyclic algebraic rules), `#41` (`fix/oracle-fuzz-2026-12-27`: CVODE delay discontinuity reinit), `#38`/`#35` (`perf/daily-netgen-nfnext-*`), `#34` (`docs/weekly-sync-2026-12-25`). Open issues deduplicated against: `#33`, `#26`.

### Fixed Bugs

1. **RT-2026-12-29-01 (Critical — `cpp/actions/ActionDispatch.cpp`, `cpp/io/SbmlWriter.hpp`, `cpp/io/SbmlWriter.cpp`)**: Executing `writeSBML({})` or `writeFile({format=>"sbml"})` inside `begin actions` after `simulate(...)` and multi-phase mutations (`setConcentration`, `addConcentration`, `setParameter`, `setVolume`) exported a corrupted hybrid SBML file whose `t = 0` initial species amounts, parameter values, and compartment volumes came from the mutated post-simulation state while still emitting `<event id="__bng_phase_*">` from `t = 0`, producing `+109.2%`, `+79.0%`, `-59.5%`, `-28.6%`, and `-83.5%` trajectory errors in `libRoadRunner`.
   - **Minimal reproducers**:
     - `generate_network(); simulate({method=>"ode",t_end=>1.5,n_steps=>15}); setConcentration("A()", 20) | addConcentration("A()", 5) | setParameter("k", 1.2); simulate({method=>"ode",t_end=>3.0,n_steps=>15,continue=>1}); writeSBML({})` (and `writeFile({format=>"sbml",overwrite=>1})`).
     - Pre-simulate `setParameter("k", 0.4)` followed by post-simulate `setVolume("C", 6.0)` and `writeSBML({})`.
     - Mid-protocol `writeSBML({})` between Phase 1 (`t_end=>1.5`, `setParameter("k", 1.2)`) and Phase 2 (`t_end=>3.0, continue=>1`).
   - **Independent oracle comparison (`libRoadRunner` 2.10.0, `libsbml` 5.21.1, closed-form analytical integrals, native BNG3 `.gdat`)**:
     - `setConcentration("A()", 20)`: BNG3 & exact `Btot(3.0) = 10.871156`; before fix, exported SBML yielded `22.739763` (`+109.2%` error).
     - `addConcentration("A()", 5)`: BNG3 & exact `Btot(3.0) = 7.746156`; before fix, exported SBML yielded `13.862666` (`+79.0%` error).
     - `setParameter("k", 1.2)`: BNG3 & exact `Atot(3.0) = 1.053992`; before fix, mid-protocol `writeSBML` yielded `0.174224` (`-83.5%` error) and post-protocol `writeSBML` yielded `0.330579` on the compartmental dimer (`-59.5%` error).
     - Pre-sim `setParameter("k", 0.4)` + post-sim `setVolume("C", 6.0)`: exact `Atot(3.0) = 2.000000`; before fix, exported SBML yielded `1.428571` (`-28.6%` error).
   - **Root cause**: `ActionDispatch.cpp` mutated `model` parameters/compartments and `network->species` amounts in place during `simulate` and phase actions and passed the mutated live state directly to `SbmlWriter::write()` even when `SbmlWriter` emitted `__bng_phase_*` events starting from `t = 0`. Added `SbmlWriter::hasActionPhaseEvents()`, captured a lightweight `PreFirstSimulateSnapshot` (`parameters`, `compartments`, `speciesAmounts`) right before the first `simulate`/`runNfSimulation`, and wrapped both `writeSBML` and `writeFile({format=>"sbml"})` in an exception-safe RAII scope guard that temporarily swaps to the `t = 0` pre-first-simulate snapshot whenever multi-phase events are emitted (while preserving single-phase equilibration-then-export snapshots and restoring live post-phase state immediately afterward).
   - **Fix commit**: `3cfbfc48` (`fix(sbml): preserve pre-simulate t=0 initial state when action writeSBML exports multi-phase events`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_29.py::test_action_write_sbml_after_multiphase_simulate_preserves_t0_initial_state` (4 parametrized cases)
     - `tests/python/test_redteam_2026_12_29.py::test_action_write_sbml_after_multiphase_set_volume_and_presim_set_param`
     - `tests/python/test_redteam_2026_12_29.py::test_action_write_sbml_mid_protocol_preserves_subsequent_phase_state`

2. **RT-2026-12-29-02 (High — `cpp/io/SbmlWriter.hpp`, `cpp/io/SbmlWriter.cpp`, `cpp/io/NetWriter.cpp`, `cpp/actions/ActionDispatch.cpp`)**: `SbmlWriter::collectActionPhaseEvents()` and `NetWriter::collectActionPhaseMutationTargets()` completely ignored `saveParameters()` and `resetParameters()`, silently dropping parameter resets in multi-phase SBML exports (`-79.8%` / `5x` trajectory error) and failing to mark compartment volume parameters restored by `resetParameters()` as dynamic.
   - **Minimal reproducers**:
     - `saveParameters("p0"); simulate(t_end=>1); setParameter("k", 2.0); simulate(t_end=>2, continue=>1); resetParameters("p0"); simulate(t_end=>3, continue=>1); writeSBML({})` (plus default-label `saveParameters()`/`resetParameters()`, mid-phase `saveParameters("mid")`, pre-simulate mutation saved and restored, and `saveParameters(); setParameter("Vc", 4.0); simulate(1); resetParameters(); simulate(2, continue=>1)`).
   - **Independent oracle comparison (closed-form analytical exponentials/hyperbolas, `libRoadRunner` 2.10.0, `libsbml` 5.21.1, native BNG3)**:
     - Named & default `resetParameters`: exact `A(3.0) = 10 * exp(-2.8) = 0.608101`; before fix, exported SBML kept `k = 2.0` and gave `0.122773` (`-79.8%` error).
     - Mid-phase `saveParameters("mid")` (`k = 1.5 -> 0.1 -> 1.5`): exact `A(4.0) = 0.301974`; before fix, exported SBML gave `0.606531` (`+100.9%` error).
     - Pre-sim `setParameter("Vc", 4.0)` + post-sim `resetParameters()` (`Vc -> 2.0`): exact `A(2.0) = 2.500000`; before fix, compartment `C` remained static at `Vc = 4.0`.
   - **Root cause**: `collectActionPhaseEvents()` ignored `saveparameters` and `resetparameters` actions, and `ActionDispatch` had no way to pass pre-action baseline parameters when a pre-simulate `setParameter` preceded `simulate`. Added `Options::initialParameters` (populated with `preActionParameters` in `ActionDispatch`), tracked active and labeled parameter snapshots through pre- and post-simulate actions in `collectActionPhaseEvents()` (emitting `setparameter` phase assignments on `resetparameters` for changed parameters), and updated `NetWriter::collectActionPhaseMutationTargets()` to include previously mutated parameters when `resetparameters` runs post-simulate.
   - **Fix commit**: `e3f4680c` (`fix(sbml): track saveParameters and resetParameters snapshots in multi-phase SBML export`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_preserves_save_and_reset_parameters` (4 parametrized cases)
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_preserves_reset_parameters_on_compartment_volume_param`

3. **RT-2026-12-29-03 (High — `cpp/io/SbmlWriter.cpp`, `cpp/io/NetWriter.cpp`)**: `SbmlWriter::collectActionPhaseEvents()` (a) flushed trailing mutations appearing *after* the final `simulate()` into a bogus `<event>` firing at `t = t_end` (`+1377%` error at `t_end`), and (b) treated non-continuing subsequent `simulate(..., continue=>0)` (or omitted `continue`) protocols as continuing from `prev_t_end`, silently emitting a wrong event timeline (`+348%` error).
   - **Minimal reproducers**:
     - Trailing mutation: `simulate({method=>"ode",t_end=>1.0,n_steps=>10}); setConcentration("A()", 99);` (also `setParameter("k", 5.0)`, `addConcentration("B()", 50)`).
     - Non-continuing multi-phase: `simulate({method=>"ode",t_end=>1.0,n_steps=>10}); setParameter("k", 1.5); simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>0});` (and with `continue` omitted).
   - **Independent oracle comparison (closed-form analytical solutions, `libRoadRunner` 2.10.0, native BNG3)**:
     - Trailing `setConcentration("A()", 99)`: exact & BNG3 `A(1.0) = 6.703200`; before fix, exported SBML fired `__bng_phase_1` at `t = 1.0` and gave `99.000000` (`+1377%` error).
     - Non-continuing `continue=>0`: BNG3 executes Phase 2 over `[0, 2.0]` from Phase 1's end state (`A(2.0) = 0.333733`); before fix, exported SBML silently emitted an event at `t = 1.0` giving `1.495668` (`+348%` error).
   - **Root cause**: `collectActionPhaseEvents()` called `flushPending()` unconditionally after the action loop and never inspected the `continue` flag on subsequent `simulate*` actions. Removed the post-loop flush (matching `NetWriter::collectActionPhaseMutationTargets()` by only committing pending mutations when a subsequent continuing `simulate` consumes them), and made `collectActionPhaseEvents()` fail closed with an explicit error when intermediate mutations precede a non-continuing `simulate` (`continue=>0` / omitted), while still permitting consecutive `simulate` actions with no intermediate mutations (e.g. ODE followed by SSA).
   - **Fix commit**: `6af500ab` (`fix(sbml): ignore trailing post-simulate mutations and fail closed on non-continuing multi-phase protocols`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_does_not_emit_event_for_trailing_mutation_after_last_simulate` (3 parametrized mutations)
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_rejects_non_continuing_multiphase_protocol` (`explicit_continue_0`, `omitted_continue`)
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_allows_multiple_simulates_without_intermediate_mutations`

4. **RT-2026-12-29-04 (High — `cpp/io/SbmlWriter.cpp`)**: `SbmlWriter::writeEvents()` (`resolveSpeciesSbmlRef`) resolved `setConcentration()` and `addConcentration()` species targets only by raw string equality, aborting SBML export with `RuntimeError: SBML export cannot preserve an event assignment to the unknown observable '...'` whenever a target used non-canonical molecule ordering, non-canonical component ordering, renumbered bond indices, or compartmental complex spelling that `ActionDispatch` executes cleanly.
   - **Minimal reproducers**:
     - `setConcentration("B(a!1).A(s~0,b!1)", 15)`, `addConcentration("B(a!7).A(s~0,b!7)", 6)`, `setConcentration("A(s~0,b)", 25)` on `A(b,s~0) + B(a) <-> A(b!1,s~0).B(a!1)`.
     - `setConcentration("@PM:R(s~0,l!3)@PM.L(r!3)@EC", 8)` on compartmental `L(r)@EC + R(l)@PM <-> L(r!1)@EC.R(l!1)@PM`.
   - **Independent oracle comparison (`libRoadRunner` 2.10.0, `libsbml` 5.21.1, native BNG3)**:
     - `ActionDispatch` executed all 4 cases cleanly; before fix, `writeSBML({})` threw `RuntimeError` on all 4. After fix, all 4 export with 0 `libsbml` errors and match native BNG3 trajectories in `libRoadRunner` (`rel < 1e-4`).
   - **Root cause**: `resolveSpeciesSbmlRef()` compared only literal strings against `sp.getSpeciesGraph().toString()` and `sp.canonicalName()` without parsing the target pattern. Added a canonical `SpeciesGraph` fallback using `parser::parseSpeciesPattern()` against a scratch model seeded with `model`'s molecule types and compartments, matching against `sp.getSpeciesGraph().toStringForDedup()` / `toString()` with exact compartment and `$` constant handling mirroring `ActionDispatch::findSpeciesIndex`.
   - **Fix commit**: `3d1ceabc` (`fix(sbml): resolve multi-phase setConcentration/addConcentration targets via canonical SpeciesGraph matching`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_resolves_non_canonical_species_targets_in_phase_actions` (3 parametrized cases)
     - `tests/python/test_redteam_2026_12_29.py::test_sbml_writer_resolves_non_canonical_compartmental_complex_target`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 6 — SBML Atomizer Import/Export & Round-Tripping (vs `libRoadRunner` 2.10.0, `libsbml` 5.21.1, & exact analytical / `solve_ivp` laws)**:
  - **SBML Core Atomizer**: `initialAssignment` on compartment sizes with `initialConcentration` species, on species with `hasOnlySubstanceUnits="false"` in `V != 1` (and chained `initialAssignment`s referencing it), and on `speciesReference` IDs referenced in `kineticLaw`; dynamic `speciesReference` stoichiometry via `assignmentRule`, `rateRule`, and `eventAssignment`, plus SBML L2V4 `stoichiometryMath`, duplicate `speciesReference`s, and fractional stoichiometries; `rateOf(S)` for concentration species in static and dynamic `V(t)` compartments, with `conversionFactor`, and inside event triggers and assignments; dynamic `conversionFactor` via `assignmentRule` and `eventAssignment`; simultaneous compartment + concentration-species `eventAssignment` (with and without `delay` and `useValuesFromTriggerTime="true"/"false"`), compartment-only `eventAssignment`, delayed events during dynamic `rateRule` compartment `V(t)`, parameter-driven compartment `assignmentRule` updated by event, dynamic concentration-dependent `delay` and `priority` expressions, cascading events, `initialValue="false"` with `delay=0` and `delay>0`, `persistent="false"` cancellation on sinusoidal oscillator and higher-priority preemption (`S1 < 5.0`), and `boundaryCondition="true"` event assignments; `localParameter` shadowing global parameter & species IDs; `functionDefinition` parameter shadowing; `assignmentRule` and `rateRule` on concentration species in dynamic `V(t)`; nonlinear `algebraicRule` with concentration species in `V != 1` + parameter-mutating event; `fast="true"` reactions (`2A <-> B` QSSA, non-unit compartment `V=3`, `fast` + parameter-mutating event, and fail-closed on event-mutated fast species and conversion-factored fast species).
  - **SBML `comp` Flattener**: `timeConversionFactor` + `extentConversionFactor` + `replacedElement` `conversionFactor` (including events, delays, `rateRule`, `delay()`, and `rateOf()`, where BNG3 properly preserved conservation under `tcf` while `libsbml` 5.21.1 `CompFlatteningConverter` missed scaling `rateOf`), `replacedBy` with top-level reactions, nested 2-level submodels with `portRef` + `timeConversionFactor`, and `deletion` via `metaIdRef` (`initialAssignment`) and `idRef` (`speciesReference`, reaction, event).
  - **SBML `multi` & `arrays`**: hand-crafted SBML Multi with `hasOnlySubstanceUnits="false"` in `V != 1`, `subListOfSpeciesFeatures` (`relation="or"`), `inSpeciesTypeBond` + `outwardBindingSite` homodimer stoichiometry-2 binding; `SbmlMultiWriter` -> `from_sbml` round-trips (binding/phosphorylation, homodimers, duplicate sites & state changes, wildcards, `Sat`/`MM`/`Hill` 1- and 2-reactant & homodimer, `tfun`, non-unit compartments, fixed `$species`, `Species` observables, `substanceUnits("Concentration")`, zero-order compartmental synthesis) and fail-closed guards (`DeleteMolecules`, `MoveConnected`, `TotalRate`, `Arrhenius`, `bng3_events`, `delay=`, local functions, `include_reactants`, `MatchOnce`, count-relation `Species` observables); SBML `arrays` (`dimension`, `index`, `selector`, and `vector` `initialAssignment`).
  - **SBML Core Writer (`write_sbml`)**: `bng3_events`, `substanceUnits("Concentration")`, fixed `$species` in compartments, local functions, `tfun`, `Species` count-relation observables, and fail-closed on `Arrhenius` energy patterns.
- **Lane 8 — Python API, CLI & Bindings (vs exact analytical laws, `BNG2.pl` 2.9.5, & native ODE)**:
  - `sympy_odes.export_sympy_odes` numerical integration parity across 12 models (fixed `$species`, `Sat`/`Hill`, compartments, `substanceUnits("Concentration")`, `TotalRate` homodimer, functional observable rates, derived compartment params, zero-order compartmental synthesis, `if()`, `Species` count-relation observables, local functions, time-dependent rates, plus fail-closed on `Arrhenius`).
  - `identifiability.extract_symbolic_ode_system` numerical parity across 9 models (fixed `$species`, `Sat`/`Hill`, compartments, `substanceUnits("Concentration")`, `TotalRate`, functional rates, derived params, zero-order compartmental synthesis, `Species` count-relation observables, plus fail-closed on `if()`, `Arrhenius`, local functions).
  - `sensitivity.sensitivity_analysis` exact analytical parity (compartmental homodimer w.r.t. `k`, `Vc`, `A0`; derived `base` driving both rate and seed; `substanceUnits("Concentration")`; fixed `$E()` parameter); `scan.parameter_scan` on derived compartment+seed+rate parameter; `gsa.global_sensitivity` Sobol exact analytical `S1`/`ST` indices; `petab.evaluate_nll` exact NLL across all 6 `(lin, log, log10) x (normal, laplace)` combinations, derived-parameter condition overrides, and fail-closed on unsupported non-uniform priors; `crnt.compute_crnt_eligibility` & `export_crnt_lean_network_data` (fixed-species projection excluding constant species, `TotalRate` non-mass-action detection); `bngir` round-trips (`delay=`, `NonConsuming`, `substanceUnits("Concentration")`, `population maps`, `Arrhenius`, `tfun`, fixed compartmental species, fail-closed on `bng3_events`); `bionetgen.bngmodel` (PyBioNetGen compat) round-trips & live parameter mutations + `setup_simulator()` (`libRRSimulator`); `bionetgen.network.Network` `.net` parse/write round-trip; `ModelBuilder`; and `BioNetGenModel` live mutations (`set_seed_species_amount` with formulas + `set_parameter`, `add_observable`, `add_reaction_rule`, `remove_reaction_rule`, `move_species_to_compartment`).

## 2026-12-30

- **Base**: `origin/fix/daily-redteam-2026-12-29` (`fbd48a84`, stacked on PR `#54`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2026-12-30`
- **Hunted lanes** (rotation: lanes 6/8 and 4/7 hunted on 12-29 / 12-28):
  - **Lane 2**: Network Generation, Symmetry & Pattern Matching (`cpp/engine/`, `cpp/ast/ReactionRule.cpp`) vs `BNG2.pl` 2.9.5 networks integrated by an independent `scipy` `.net` integrator (mass action, functions, `Sat`/`MM`).
  - **Lane 3**: Compartments & cBNGL (species-prefix vs molecule-suffix transport, `MoveConnected`, endocytosis, nested 5-compartment topologies, prefix observables) vs `BNG2.pl` 2.9.5.
  - **Lane 9**: ASan/UBSan native fuzzing (`build-asan`, `bng_cpp` target) over byte-mutated BNGL, structurally mutated BNGL (non-finite/negative parameters and seeds, degenerate `simulate`/`generate_network` arguments, `setConcentration` + `continue`), mutated `.net` files via `readFile` + `writeXML`/`writeSBML`/`writeMfile`, and every probe model under `ode`/`ssa`/`nf`/`nfnext`/`pla`.
  - **Lane 1 (spot check)**: expression precedence/builtins (`-a^2`, `2^3^2`, `-2^-2`, `2*-3^2`, `!a+1`, `rint` half-up, `log2`/`log10`/`ln`, `asinh`/`acosh`/`atanh`, `~=`/`!=`, logical ops) vs `BNG2.pl` `writeXML` parameter values.
- **Open PRs deduplicated against**: `#64`–`#60` (`review/*` opt-in solver/analysis features), `#59` (`fix/oracle-fuzz-2026-12-30-2`: SBML delay lowering + cross-compartment flat import), `#58` (`fix/oracle-fuzz-2026-12-30`: IDA projection + MathML root), `#57`/`#52` (WASM perf), `#55`/`#49` (code health), `#54`/`#48`/`#42`/`#37`/`#31` (red-team stack), `#53`/`#46` (oracle fuzz), `#51` (upstream pins), `#50` (canonical labeling perf), `#47` (MCP). Open issues `#56`, `#33`, `#26` are SBML/compat items outside today's lanes.

### Fixed Bugs

1. **RT-2026-12-30-01 (Medium — `cpp/compile/CompiledRule.cpp`; affects ODE/SSA/PLA/PSA network generation)**: species-prefix transport between compartments of unequal spatial dimension (`@PM:R(l) -> @CP:R(l)`, `@PM:L(r!1).R(l!1) -> @CP:L(r!1).R(l!1) MoveConnected`, `@EC:L(r) <-> @PM:L(r)`) was accepted and **silently dropped**: network generation produced zero reactions for the rule with no diagnostic, so a user's transport rule had no effect.
   - **Minimal reproducer**: `EC 3 10 / PM 2 2 EC / CP 3 3 PM`, seeds `L(r)@EC 20`, `R(l)@PM 5`, rules `L(r) + R(l) -> L(r!1).R(l!1) kon` and `@PM:R(l) -> @CP:R(l) kd`; `generate_network` emitted one reaction and no error.
   - **Independent oracle**: `BNG2.pl` aborts with `Reaction Rule attempts to transfer a species between compartments of non-equal SpatialDimensions.` (`RxnRule.pm`); BNG3's own NFnext lowering already rejects the same rule. Molecule-suffix transport across dimensions (`R(l)@PM -> R(l)@CP`, `L(r)@EC -> L(r)@PM`) remains accepted and matches `BNG2.pl` (2 and 3 reactions).
   - **Root cause**: `ReactionRule::buildReaction` skipped species-transport targets whose compartments had different dimensions (`continue; // must be same dimension`) instead of rejecting the rule; no compile-time check existed.
   - **Fix**: `hasUnequalDimensionSpeciesTransport()` in `CompiledRule` mirrors the 1-to-1 reactant→product pattern mapping used for species transport and emits the canonical rule diagnostic, so every backend fails closed.
   - **Existing tests corrected (not weakened)**: `test_audit_wave3_bngir_api.py::test_b21_v01_preserves_prefix_compartment_transport_semantics` used the invalid surface→volume rule (both sides vacuously 0); it now uses a valid volume→volume `MoveConnected` (`BNG2.pl`: 1 reaction) and additionally asserts the exact first-order law `A_cp(2) = 10(1-e^{-1})`. The C++ `SymbolLiveness` test's intentionally dead rule `@EC:A(s~p) -> @PM:A(s~p)` became the `BNG2.pl`-valid molecule transport `A(s~p)@EC -> A(s~p)@PM`, preserving its dead-rule and live-compartment intent.
   - **Fix commit**: `fcc09200` (`fix(compile): reject species-prefix transport between compartments of unequal dimension`).
   - **Regression tests**: `tests/python/test_redteam_2026_12_30.py::test_species_transport_between_unequal_dimensions_is_rejected` (3 rules) and `::test_molecule_transport_across_dimensions_still_generates` (2 rules).

### Deferred / Reproduced Only

1. **RT-2026-12-30-D1 (cross-backend inconsistency, needs maintainer decision)**: merge into a product with an explicit species prefix that conflicts with the inferred species compartment, e.g. `@PM:R(s) + S(r)@CP -> @EM:R(s!1).S(r!1)@CP` (`EC 3 / PM 2 EC / CP 3 PM / EM 2 CP`). `BNG2.pl` aborts (`Explicit Species Compartment (EM) is not compatible with inferred Species Compartment (PM)`) and NFnext rejects, but ODE network generation emits `@EM::R(s!1).S(r!1)@CP`, moving `R` from `PM` to `EM`. That transport comes from BNG3's deliberate "mapped molecules inherit the product species prefix when 1-to-1 species transport does not apply" rule (commit `c4286a53`, locked by `test_h_r3_parser_core.py::test_cross_volume_totalrate_and_species_prefix_replacement_rules`), so whether to reject (BNG2/NFnext) or transport (network generation) is a semantics decision not recorded in `docs/DECISIONS.md`.
2. **Low (diagnostic only, not fixed)**: contradictory patterns `@EC:S(r)@NU -> 0` and `@PM:S(r)@NU -> S(r)@CP` (molecule compartment not adjacent to the species prefix) abort in `BNG2.pl` (`Reaction Rule molecule and pattern compartments are not compatible.`) but generate zero reactions in BNG3. The network is the same as BNG2's would be with the rule removed, so no numbers change.
3. **Low (leniency)**: `T(n)@NU + G(t)@NU -> T(n!1).G(t!1)` and `S(r)@CP -> S(r)` (molecule compartment on only one side) abort in `BNG2.pl` (`... specifies compartment for either the reactant or product molecule, but not both.`). BNG3 accepts them and keeps the reactant compartment, which matches the explicit-compartment form.

### Probed / Clean

- **Lane 2**: bound-complex synthesis (`0 -> A(b!1,s~p).B(a!1,a)`), adding a molecule to an existing complex, molecule-type replacement (`A(s~u) -> C()`), symmetric observable embeddings (`Molecules A(b!1).A(b!1)` = 2× species), dot-without-bond patterns (`A(c~0).A(c~1)`), whole-species degradation vs `DeleteMolecules` (bridging-molecule deletion, `B(c!+) -> 0`, catalytic synthesis `A.B -> A.B + D`), symmetric host `S(x,x)` addition/removal, ring closure/opening with `max_agg`, intramolecular self-bonds on identical components (`A(x,x) -> A(x!1,x!1)`) and distinct components (`P(p,q) -> P(p!1,q!1)`), duplicate stateful components `B(a~x~y,a~x~y)`, functional forward/reverse rates on symmetric binding, multi-pattern `Species`/`Molecules` observables, `MM`/`Sat` with fixed `$C` species: all matched `BNG2.pl` species/reaction counts and trajectories (relative error ≤ 1e-8).
- **Lane 3**: 5-level nested compartments (`EC/PM/CP/NM/NU`), surface–volume binding across membranes, molecule transport to non-adjacent volumes, endocytosis `@PM:R(l!+) -> @EM:R(l!+)` with cargo, `@EM:R() -> @PM:R()`, prefix vs suffix observables (`Molecules @EC:L()` vs `L()@EC`, `Species @PM:L().A()`, `Molecules @PM:L()@EC`), zero-order prefix and suffix synthesis on surfaces: all matched `BNG2.pl`.
- **Lane 9**: ASan/UBSan reported no memory errors and no undefined behaviour across 400 byte-mutated models, 300 structurally mutated models, 300 mutated `.net` files, and 170 probe-model × method runs. Every malformed input failed with a diagnostic (non-finite rates and seeds, `n_steps`/`max_iter` bounds, unsorted `sample_times`, missing `setConcentration` targets).
- **Lane 1**: all 23 expression-precedence and builtin probes matched `BNG2.pl` values. Literal overflow (`1e400`) is rejected with a diagnostic, which is intentional.

---

## 2026-12-31

- **Base**: `origin/fix/daily-redteam-2026-12-30` (`cc2ce5c8`, stacked on PR `#65`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2026-12-31`
- **Hunted lanes** (rotation: lanes 2/3/9 and 6/8 hunted on 12-30 / 12-29):
  - **Lane 5**: Stochastic & Network-Free Solvers (`SSA`, `PLA`, `PSA`, `HPP`, `NFnext`, `NFcore`, `RuleMonkey`: compartments, `substanceUnits("Concentration")`, fixed `$` species, `HPP`, `bng3_events`, `PSA`, `MoveConnected`, `DeleteMolecules`, `Arrhenius`, local functions, `delay=tau`, `NonConsuming`, symmetric-site expansion vs `BNG2.pl` 2.9.5, native `NFsim`, ODE, and exact closed-form laws)
  - **Lane 7**: Exporters & Cross-Backend Serialization (`.net` `NetWriter`/`NetReader`, `BnglWriter`, `PythonExportWriter` (`writeCPYfile`), compiled SUNDIALS `CppExportWriter` (`writeCPPfile`), `XmlWriter` -> native `NFsim`, `XppOdeWriter`, and cross-backend `OdeIntegrator` dense vs sparse parity, which also surfaced a Critical Lane 4/7 `OdeIntegrator` defect)
- **Open PRs deduplicated against**: `#68` (`fix/oracle-fuzz-2026-12-31`: SBML user-defined functions vs MathML built-ins), `#67`/`#57`/`#52`/`#45`/`#40`/`#28` (`perf/daily-wasm-*`), `#66`/`#55`/`#49`/`#43`/`#39`/`#32` (`chore/daily-code-health-*`), `#65`/`#54`/`#48`/`#42`/`#37`/`#31` (red-team stack, `#65` stack base), `#64`–`#60` (`review/*`), `#59`/`#58`/`#53`/`#46`/`#41` (`fix/oracle-fuzz-*`; notably `#41` covers CVODE flag `-3` on propagated delay discontinuities), `#50`/`#44`/`#36`/`#29` (`perf/evolve-*`), `#47`/`#30` (`fix/cov-blindspots-*`), `#38`/`#35` (`perf/daily-netgen-nfnext-*`). Open issues deduplicated against: `#56`, `#33`, `#26`.

### Fixed Bugs

1. **RT-2026-12-31-01 (Critical — `cpp/io/TfunReader.hpp`, `cpp/engine/OdeIntegrator.hpp`, `cpp/engine/OdeIntegrator.cpp`)**: Default dense CVODE (`sparse=>0`) silently corrupted observable/state-indexed `step`-TFUN trajectories by `-9.3%` to `-15.0%` (extrapolating linearly after crossing a falling step knot), even on gentle step tables (`-1.0%` to `-2.0%`), while compiled `CppExportWriter`, `PythonExportWriter`, and `OdeIntegrator(sparse=>1)` matched exact analytical solutions to `< 1e-6`.
   - **Minimal reproducer**: `A() -> B() tfun([0, 50, 100], [0.05, 0.5, 1.0], Atot, method=>"step")` on `A(0) = 100` (and `105`), `t_end = 1.0, n_steps = 10`, plus gentle `[0, 50, 100] -> [0.1, 0.5, 2.0]` and file-backed state-indexed `step`-TFUN.
   - **Independent oracle comparison (exact piecewise-exponential analytical law + compiled `CppExportWriter` + `PythonExportWriter` + sparse CVODE)**: On `a0 = 100`, exact `A(1.0) = 50 * exp(-0.05 * (1 - 2*ln(2)))` = `72.4678` (`a0 = 105`: `72.4855`); compiled C++, Python export, and sparse CVODE all yielded `72.4678` / `72.4855` (`< 1e-6` error). Before fix, default dense CVODE returned `64.4007` (`-11.1%`) on `a0 = 100` and `61.5838` (`-15.0%`) on `a0 = 105`.
   - **Root cause**: `OdeIntegrator::compileDiffExpression()` returned `std::nullopt` for `ast::ExpressionKind::TableFunction`, leaving `diffCache_.odeHasConditional = false` so dense CVODE fell back to forward finite-difference Jacobians (`cvDlsDQJac`). On a falling crossing across a right-continuous step knot `k`, forward perturbation `y + inc_y` stepped back across `k` onto the pre-crossing branch, injecting a ~`1e9` spurious Jacobian spike that made BDF-1 Newton accept `y_1 ≈ y_pred` and linearly extrapolate across the horizon. Added `TfunTable::interpolateWithSlope()` and `TfunRegistry::find()`, added `DiffNode::Op::TableFunction` with analytical derivatives (`0` for `step`, piecewise slope for `linear`, setting `hasConditional = true` when state-dependent) in `OdeIntegrator`, and invalidated the diff cache on `loadTfun()`.
   - **Fix commit**: `1c78f6f5` (`fix(ode): add analytical TableFunction derivatives to avoid dense FD Jacobian spikes at state-indexed step-TFUN knots`).
   - **Regression tests**:
     - `tests/python/test_redteam_2026_12_31.py::test_ode_dense_observable_indexed_step_tfun_falling_crossing_exact` (4 parametrized cases)
     - `tests/python/test_redteam_2026_12_31.py::test_ode_dense_file_backed_state_step_tfun_and_linear_tfun_exact`

2. **RT-2026-12-31-02 (High — `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`)**: `NFcore` and `RuleMonkey` (`method=>"rm"`) silently dropped `delay=tau` on Arrhenius rules (state-change, binding, unbinding, and overlapping-pattern compact `EnergyRxnClass` binding), firing immediately with zero delay (`+31.4%` / `+30.6σ` to `+40.9%` / `+26.3σ` error).
   - **Minimal reproducer**: `A(s~0) -> A(s~1) Arrhenius(phi, Ea0) delay=0.4` (`phi=0.5, Ea0=0.8, G_A1=-0.5`, `A(s~0) 200`, `t_end=1.0`), `A(b) + B(a) -> A(b!1).B(a!1) Arrhenius(phi, Ea0) delay=0.5`, and overlapping-pattern Arrhenius binding with `delay=0.5`.
   - **Independent oracle comparison (exact analytical DDE law + BNG3 ODE/SSA/NFnext)**: State-change exact `A1(1.0) = 96.11` (`ODE`/`SSA`/`NFnext` agree); before fix, `NFcore` and `RuleMonkey` yielded `126.30 ± 0.99` (`+31.4%, +30.6σ`). Binding exact `AB(1.0) = 63.01`; before fix, `NFcore` and `RuleMonkey` yielded `88.80 ± 0.98` (`+40.9%, +26.3σ`).
   - **Root cause**: `tryAddCompiledArrheniusRule()` wired `TotalRate`/`MatchOnce` in its post-loop over newly created reactions but never evaluated or attached `rule.resolvedDelayExpression()` (nor rejected unsupported delayed population / mutating `NonConsuming` rules). Validated `rule.resolvedDelayExpression()` via `NFinput::evaluateConstantNonNegativeDelay()` before expansion and attached `ConsumingTransform` delay (`setDelay`, `setUsingComplex(true)`, `setHasDelayedRules(true)`) to every newly created Arrhenius reaction.
   - **Fix commit**: `2e948ef1` (`fix(nfcore,rm): apply delay=tau on Arrhenius binding, unbinding, and state-change rules`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_31.py::test_nfcore_and_rm_preserve_delay_on_arrhenius_rules` (3 cases x `nfcore`, `rm`)

3. **RT-2026-12-31-03 (High — `cpp/nfsim/NFinput/NFinput_reactions_fromCompiled.cpp`)**: `NFcore` and `RuleMonkey` (`method=>"rm"`) silently dropped `delay=tau` (and delay validation) on symmetric-site-expanded rules (e.g., `A(s~0,s~0) -> A(s~1,s~0) k delay=0.5`), firing immediately with zero delay (`+39.0%` / `+36.0σ` error).
   - **Minimal reproducer**: `A(s~0,s~0) -> A(s~1,s~0) 0.7 delay=0.5` on `A(s~0,s~0) 200`, `t_end = 1.0`, and bimolecular symmetric-site binding `A(b,b) + B(a) -> A(b!1,b).B(a!1) 0.005 delay=0.5`.
   - **Independent oracle comparison (exact analytical DDE law + BNG3 ODE/SSA/NFnext)**: Exact `A1(1.0) = 100.68` (`SSA` and `NFnext` match); before fix, `NFcore` and `RuleMonkey` yielded `139.97 ± 1.09` (`+39.0%, +36.0σ`).
   - **Root cause**: `addSymmetricCompiledDirection()` created and added symmetric-site-expanded reactions directly without calling the delay setup performed in `addSingleDirectionCompiledReaction()`. Extracted shared `configureCompiledReactionDelay(...)` and invoked it from both paths.
   - **Fix commit**: `41d9f54b` (`fix(nfcore,rm): apply delay=tau on symmetric-site-expanded rules`).
   - **Regression test**:
     - `tests/python/test_redteam_2026_12_31.py::test_nfcore_and_rm_preserve_delay_on_symmetric_site_rules` (2 cases x `nfcore`, `rm`)

4. **RT-2026-12-31-04 (High — `cpp/io/XppOdeWriter.cpp`)**: `XppOdeWriter::write()` emitted invalid, unparseable XPPAUT `.ode` files for every `Sat(...)`, `MM(...)`, and `Hill(...)` rate law (both top-level implicit-reactant rules and explicit 3/4-arg calls inside functions), as well as for `quotient()`, `rem()`, inverse hyperbolics (`asinh`, `acosh`, `atanh`), `delay()` expressions, and unsupported builtins (`mratio`, `factorial`); additionally, binary `%` emitted `mod(a, b)` (floored modulo in XPPAUT rather than BNGL truncating remainder).
   - **Minimal reproducers**:
     - Top-level `Sat(Vsat, Ksat)`, 1- and 2-reactant `MM(kcat, Km)`, `Hill(Vhill, Khill, nhill)`, and explicit `Sat`/`MM`/`Hill` inside user functions.
     - State-dependent `quotient(-7*Atot, 3)`, `rem(-7*Atot, 3)`, `(-7*Atot) % 3`, `asinh(-2.5*Atot)`, `acosh(2.0 + Atot)`, `atanh(0.4 / (1.0 + Atot))`.
     - Unsupported state-dependent `delay(Atot, 0.5)`, `mratio(1, 2, Atot)`, and `factorial(floor(Atot))`.
   - **Independent oracle comparison (`XppProgram` strict XPPAUT parser/evaluator + RK4 integration vs BNG3 CVODE `OdeIntegrator` and exact math identities)**: Before fix, `XppOdeWriter` leaked literal `Sat(`, `MM(`, `Hill(`, `quotient(`, `rem(`, `asinh(`, `acosh(`, `atanh(`, `delay(`, `mratio(`, and `factorial(` calls straight into `.ode` output, failing `XppProgram::parse` / `evalRhs`. After fix, all `Sat`/`MM`/`Hill`, `quotient`/`rem`/`%`, and `asinh`/`acosh`/`atanh` cases lower to pure XPPAUT expressions matching `OdeIntegrator` to `< 1e-5` (and exact RHS to `< 1e-12`), and unsupported constructs (`delay()`, `rateOf()`, `mratio()`, `factorial()`, unknown functions) fail closed with `std::runtime_error`.
   - **Root cause**: `detail::expandTopLevelRateExpression()` canonicalizes top-level `Sat`/`MM`/`Hill` macros into explicit 3/4-arg `Kind::Function` nodes, and `renderExprToXpp()` lacked handlers for those builtins, `quotient`/`rem`, inverse hyperbolics, and unsupported-function rejection, falling through to `return fname + "(" + joinArgs() + ")";`.
   - **Fix commit**: `a6606838` (`fix(xpp): lower Sat/MM/Hill, inverse hyperbolics, quotient/rem/% and fail closed on unsupported builtins`).
   - **Regression test**:
     - `tests/cpp/test_analysis_interchange.cpp` — `XppOdeWriter lowers Sat/MM/Hill, inverse hyperbolics, quotient/rem/% and rejects unsupported builtins`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 5 — Stochastic & Network-Free Solvers (vs `BNG2.pl` 2.9.5, native `NFsim`, ODE, exact laws)**:
  - Compartmental bimolecular, homodimer, surface-volume, surface-surface, and zero-order synthesis across `SSA`, `PLA`, `PSA`, `NFnext`, `NFcore`, and `RuleMonkey`; `setVolume` and `setParameter(Vc)` + `continue=>1` across `SSA`, `PLA`, `PSA`, and `NFnext`; `substanceUnits("Concentration")` across all 6 stochastic solvers + `BNG2.pl` + `PythonExportWriter` + `SbmlWriter`/`libRoadRunner`; fixed `$` species binding/consumption/production across all 6.
  - `HPP` (`generate_hybrid_model` -> `_hpp.bngl` executed in `NFnext`/`NFcore`/`RM`): homodimer, reversible homodimer, `Sat`, `MM`, functional observable rates, fixed `$` population, bivalent `A(b,b)` symmetry, synthesis/degradation, dimer map, `Species` count-relation observables (`A()==1`, `A()==2`), compartments (`@CP:A(b) -> P_A()` volume/surface-volume/transport/homodimer), `include_reactants`, `exclude_products`, `MoveConnected`, `Arrhenius`, and local functions on particles and populations.
  - `SSA` with `bng3_events` (delayed volume change, `use_values_from_trigger_time` true/false, `persistent: false`, `initial_value: false`, priority tie-breaking, `continue=>1`, state triggers, derived parameters, combined `bng3_events` + `delay=tau`); `PSA` (`poplevel=>20`) on homodimer, `Sat`, `MM`, `Hill`, trimolecular `3A`, compartments + fixed `$`, `Arrhenius`, `Species` count-relation observables, and `delay=tau`.
  - `MoveConnected` 3-compartment cargo, ring closure/opening, `DeleteMolecules` on rings and delayed `DeleteMolecules`, `Arrhenius` surface-volume and symmetric dimer energy patterns + `setVolume` + `continue=>1`, local functions (1-arg, 2-arg in `NFnext`/`SSA`/`PLA`/`PSA`, compartments, nested helpers, `Species` obs + `if()`, `delay=tau`), `NonConsuming` delayed reactions + `continue=>1` + compartments, zero-order delayed synthesis, and `Sat`/`MM`/`Hill` + `delay=tau` in `NFcore`/`RM`/`SSA`/`PSA`.
- **Lane 7 — Exporters & Cross-Backend Serialization (vs exact laws, native ODE, native `NFsim`, & `libRoadRunner` 2.10.0)**:
  - `.net` (`NetWriter` -> `NetReader`) round-trips on `Arrhenius`, `substanceUnits("Concentration")`, `delay=`/`delay()`, `time`-dependent params, `Species` count-relation observables, `tfun`, and local functions in compartments; `BnglWriter` round-trips.
  - `PythonExportWriter` (`writeCPYfile`) executed across 17 models including DDE (`delay=`, `NonConsuming`, 2 lags, `time`-dependent rate, zero-order, fixed `$`, compartments, `Sat`, `t_start > 0`, `step`-TFUN) and math builtins; compiled SUNDIALS `CppExportWriter` (`writeCPPfile`) across math builtins, `substanceUnits("Concentration")`, fixed `$` + compartments, `time`-dependent params, `Species` count-relation observables, and `step`-TFUN.
  - `XmlWriter` -> native `NFsim` across 1-arg local functions, `Species` count-relation observables, `DeleteMolecules`, `if()`, `Arrhenius`, fixed `$`, and `{MatchOnce}` homodimer; fail-closed `bng3_events` guards verified on `writeCPYfile`, `writeCPPfile`, `writeMfile`, `writeMexfile`, `writeXML`, `writeLatex`, `writeNET`, `sympy_odes`, `identifiability`, and `XppOdeWriter`.

---

## 2027-01-01

- **Base**: `origin/fix/daily-redteam-2026-12-31` (`addb5199`, stacked on PR `#69`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2027-01-01`
- **Hunted lanes** (rotation: lanes 5/7 and 2/3/9 hunted on 12-31 / 12-30):
  - **Lane 1**: Parser, Lexer, Expressions & Actions (`cpp/actions/ActionDispatch.cpp`, `cpp/actions/InMemoryActionExecutor.cpp`, `cpp/parser/`, `cpp/ast/`: multi-phase `setParameter`/`setConcentration`/`addConcentration`/`saveConcentrations`/`resetConcentrations`/`saveParameters`/`resetParameters`/`setVolume`, `parameter_scan`/`bifurcate`, `substanceUnits("Concentration")`, `sample_times`, `t_start`, `print_functions`, `steady_state`, `stop_if`, `readFile`, function argument shadowing, nested multi-arg functions, line continuations, variadic builtins vs `BNG2.pl` 2.9.5 + `run_network` and exact analytical solutions)
  - **Lane 8**: Python API, CLI, Bindings & Analysis Engines (`python/bionetgen/`, `cpp/analysis/`: `BifurcationAnalyzer`, `FimAnalyzer`, `LnaAnalyzer`, `FluxAnalyzer`, `QssaReducer`, `ParameterEstimation`, `FirstPassageTime`, `bionetgen.scan`, `sensitivity`, `gsa`, `petab`, `bngir`, `semantic_equal`, `cli` vs exact analytical laws and `OdeIntegrator`)
- **Open PRs deduplicated against**: `#76`/`#47`/`#30` (`fix/cov-blindspots-*`: JAX step-table/trig/SSA, MCP perturbation scores), `#75`/`#74`/`#68`/`#59`/`#58`/`#53`/`#46`/`#41` (`fix/oracle-fuzz-*`: SBML atomizer & CVODE delay reinit), `#73`/`#67`/`#57`/`#52`/`#45`/`#40`/`#28` (`perf/daily-wasm-*`), `#72`/`#50`/`#44`/`#36`/`#29` (`perf/evolve-*`), `#70`/`#66`/`#55`/`#49`/`#43`/`#39`/`#32` (`chore/daily-code-health-*`), `#69`/`#65`/`#54`/`#48`/`#42`/`#37`/`#31` (red-team stack, `#69` stack base), `#64`–`#60` (`review/*` opt-in features: catalytic families, IDA constraint preconditioner, pseudo-arclength continuation, block-forward FIM, selected-endpoint LNA), `#51` (`chore/upstream-sync-2026-12-28`), `#38`/`#35` (`perf/daily-netgen-nfnext-*`), `#34` (`docs/weekly-sync-2026-12-25`). Open issues deduplicated against: `#71`, `#56`, `#33`, `#26`.

### Fixed Bugs

1. **RT-2027-01-01-01 (High — `cpp/analysis/BifurcationAnalyzer.cpp`)**: `BifurcationAnalyzer::analyze()` ignored parameter-dependent seed species and fixed `$species` amounts across parameter sweeps, producing completely flat, erroneous steady-state branches whenever the swept parameter controlled a fixed bath/input species (`$Input() inp`) or conserved total pool (`A() Atot0`); additionally lacked a fail-closed guard for delayed reactions, crashing inside CVODE with flag `-3`.
   - **Minimal reproducers**:
     - `$Input() inp`, `A() 10`, `B() 0`, `Input() + A() -> Input() + B() 1`, `B() -> A() 1`, sweeping `inp` over `[0.5, 4.0]`.
     - `A() Atot0`, `B() 0`, `A() <-> B() 2, 1`, sweeping `Atot0` over `[5.0, 25.0]`.
     - `A() -> B() k delay=0.5`, sweeping `k` over `[0.5, 2.0]`.
   - **Independent oracle comparison (exact closed-form steady-state laws)**: Exact `B* = 10*inp/(inp+1)` spans `3.3333..8.0`, and `B* = (2/3)*Atot0` spans `3.3333..16.6667`. Before fix, `BifurcationAnalyzer::analyze` returned flat `B* = 5.0` (up to `37.5%` / `3.0` error) and flat `B* = 6.6667` (up to `60%` / `10.0` error) at every sweep point, and crashed with `CVODE failed with flag -3` on delayed rules. After fix, both forward and backward branches match exact steady states to `< 1e-5` and delayed rules fail closed with `std::runtime_error`.
   - **Root cause**: `yRef`/`yIRef` were captured once from the initial network before the sweep, and `runSweep` / `solveAtParam` copied `network` verbatim without calling `setTrialParameter` + `cloneNetworkWithRefreshedSeeds(model, network)` or updating the conservation-manifold reference state for each `pVal`.
   - **Fix commit**: `42669d07` (`fix(analysis): refresh parameter-dependent seed and fixed species in BifurcationAnalyzer`).
   - **Regression test**:
     - `tests/cpp/test_analysis_interchange.cpp` — `BifurcationAnalyzer refreshes parameter-dependent fixed and seed species across sweeps`

2. **RT-2027-01-01-02 (Critical — `cpp/analysis/BifurcationAnalyzer.cpp`)**: `BifurcationAnalyzer::attributeBifurcation()` evaluated eigenvalues on the full `nS x nS` Jacobian instead of the reduced dynamic subspace, double-multiplied `isAbsoluteFlux` (`Sat`/`MM`/`Hill`/`TotalRate`) fluxes by reactant concentrations, mutated fixed `$species` derivatives when scaling reactions, and failed to reject delayed semantics.
   - **Minimal reproducers**:
     - Conserved reversible cycle `R1: A() -> B() 2`, `R2: B() -> A() 1` at equilibrium `(10/3, 20/3)`.
     - Michaelis-Menten saturation `R_in: 0 -> A() 5`, `R_sat: A() -> 0 Sat(10, 5)` at `A = 5`.
     - Fixed enzyme/substrate consumption `$E() 2`, `S() 5`, `R_in: 0 -> S() 5`, `R_deg: E() + S() -> 0 0.5`.
   - **Independent oracle comparison (exact analytical dynamic eigenvalues and sensitivities)**:
     - Conserved `A <-> B`: exact dynamic `lambda = -3.0`, `d(lambda)/ds(R1) = -2.0` (`66.7%`), `d(lambda)/ds(R2) = -1.0` (`33.3%`). Before fix: `baselineMaxRealEigenvalue = -3.38e-18` (trivial zero conservation eigenvalue) and sensitivities `~1e-14` noise (`94.5%` / `5.5%`).
     - `Sat(10, 5)`: exact `d(lambda)/ds(R_sat) = -0.5`. Before fix: `-7.5` (**15x wrong** due to multiplying `isAbsoluteFlux` rate by `A = 5` a second time).
     - Fixed `$E()`: exact dynamic `lambda = -1.0`, `d(lambda)/ds(R_deg) = -1.0`. Before fix: `baseline = -1.26e-16`, `sens = +4.84e-14`.
     - After fix, all three match analytical values to `< 1e-3` (and delayed models fail closed).
   - **Root cause**: `attributeBifurcation` did not project `Jfull` onto `sub = DenseLinAlg::conservedSubspace(N, fixedSpecies)` via `J_I = P_I * Jfull * L`, omitted `if (!cr.isAbsoluteFlux)` before multiplying by `y[ri]`, and omitted `if (!fixedSpecies[idx])` when applying reaction stoichiometry.
   - **Fix commit**: `eca17399` (`fix(analysis): use reduced dynamic Jacobian and respect isAbsoluteFlux/fixed species in attributeBifurcation`).
   - **Regression test**:
     - `tests/cpp/test_analysis_interchange.cpp` — `BifurcationAnalyzer::attributeBifurcation uses reduced dynamic Jacobian, respects isAbsoluteFlux, and preserves fixed species`

3. **RT-2027-01-01-03 (High — `cpp/analysis/QssaReducer.cpp`)**: `QssaReducer::reduce()` hardcoded `t = 0.0` in all 5 `integ.derivs(...)` calls (`computeFdJacobian`, `solveFastQssa`, and `slowDerivs`), freezing time-dependent drives/rates at `t = 0` (`78.6%` error and false rejection on valid fast-slow systems), and silently ran without rejecting delayed semantics or native events.
   - **Minimal reproducer**: Slow->fast->slow cascade `0 -> A() 1 + 5*time()`, `A() -> B() 0.5`, `B() -> C() 100.0`, `C() -> 0 0.2` (`t_end = 2.0`, spectral gap `200`), plus delayed reaction and `bng3_events` models.
   - **Independent oracle comparison (CVODE full reference trajectory & exact QSSA)**: Before fix, `QssaReducer::reduce` returned `accepted = false`, `maxRelativeError = 0.7863` (`78.6%` error) on the time-dependent cascade and did not throw on delayed or event-bearing models. After fix, `accepted = true`, `maxRelativeError < 0.01`, `fastSpeciesNames == ["B()"]`, and delayed/event models throw `std::runtime_error`.
   - **Root cause**: `computeFdJacobian`, `solveFastQssa`, and `slowDerivs` passed literal `0.0` to `integ.derivs()` instead of the midpoint Jacobian time `fullRes.timePoints[evalIdx]` and RK4 stage times `tStage`, `tStage + 0.5*dt`, `tStage + dt`, and `QssaReducer::reduce` lacked `requireNoDelayedSemantics` and `!model.getEvents().empty()` guards.
   - **Fix commit**: `43ea692d` (`fix(analysis): evaluate time-dependent RHS/Jacobian at stage times in QssaReducer and fail closed on delays/events`).
   - **Regression test**:
     - `tests/cpp/test_analysis_interchange.cpp` — `QssaReducer evaluates time-dependent rates at stage times and rejects delayed/event models`

4. **RT-2027-01-01-04 (Critical — `cpp/analysis/ParameterEstimation.cpp`)**: `ParameterEstimation::makeBnglSseObjective()` set `opts.tStart = timePoints.front()` instead of `0.0` and passed raw `timePoints` directly to `OdeOptions::sampleTimes`, time-shifting every simulated trajectory when observations start at `t > 0` and silently returning `1e30` penalty on replicate or unsorted timestamps.
   - **Minimal reproducer**: `A() -> B() k` (`A(0) = 100`, true `k = 1.0`) with exact observations `100*exp(-t)` at `t = [1.0, 2.0, 3.0]` and unsorted/replicate `t = [2.0, 1.0, 1.0, 3.0]`.
   - **Independent oracle comparison (exact exponential decay `100*exp(-k*t)`)**: Before fix, evaluating SSE at the exact true parameter `k = 1.0` on `t = [1, 2, 3]` returned `4609.72` (instead of `0.0`), Nelder-Mead converged to `k = 1.94` (**+94% error**, `bestCost = 4004.95`), and replicate/unsorted timestamps returned `1e30`. After fix, `sseFn({1.0}) < 1e-7` for positive-only, replicate/unsorted, and `t = [0.0]` datasets, Nelder-Mead recovers `k = 1.0` to `< 1e-4`, and negative/NaN timestamps fail closed up front.
   - **Root cause**: `opts.tStart = timePoints.front()` placed the model's `t = 0` initial condition at `timePoints.front()`, and passing duplicate/unsorted timestamps directly to `OdeIntegrator::integrate` triggered `sample_times must be strictly increasing`, which `catch (...)` converted into `sse = 1e30`.
   - **Fix commit**: `2cb9df0f` (`fix(analysis): integrate makeBnglSseObjective from t=0 and support replicate/unsorted timestamps`).
   - **Regression test**:
     - `tests/cpp/test_analysis_interchange.cpp` — `ParameterEstimation::makeBnglSseObjective integrates from t=0 for positive, unsorted, and replicate timestamps`

5. **RT-2027-01-01-05 (High — `cpp/analysis/ParameterEstimation.cpp`)**: `ParameterEstimation::posteriorPredictive()` (also exposed via Python `bionetgen._bionetgen_cpp.analysis.posterior_predictive` and MCP `posterior_predictive`) manually overwrote each seed species' amount per entry instead of using `setTrialParameter` + `cloneNetworkWithRefreshedSeeds()`, silently overwriting isomorphic duplicate seed species and bypassing seed-amount normalization.
   - **Minimal reproducer**: Isomorphic duplicate seed species `A(b!1).B(a!1) X0` + `B(a!1).A(b!1) Y0` with `A(b!1).B(a!1) -> A(b) + B(a) k`, particle `[X0=15, Y0=25, k=1.0]`.
   - **Independent oracle comparison (exact decay `40*exp(-t)` and `NetworkGenerator` seed accumulation)**: Exact `AB(0) = 40.0`, `AB(1) = 14.7152`. Before fix, `posteriorPredictive` returned `AB(0) = 25.0` and `AB(1) = 9.1970` (**-37.5% error**). After fix, both C++ and Python APIs return `AB(0) = 40.0`, `AB(1) = 14.7152` to `< 1e-5`.
   - **Root cause**: Duplicated manual loop calling `netCopy.species.get(spIdx).setAmount(amt)` per seed entry instead of reusing `setTrialParameter` and `cloneNetworkWithRefreshedSeeds(model, network)`.
   - **Fix commit**: `40351c65` (`fix(analysis): reuse setTrialParameter and cloneNetworkWithRefreshedSeeds in posteriorPredictive`).
   - **Regression tests**:
     - `tests/cpp/test_analysis_interchange.cpp` — `ParameterEstimation::posteriorPredictive accumulates isomorphic duplicate seed species and preserves seed normalization`
     - `tests/python/test_redteam_2027_01_01.py::test_posterior_predictive_accumulates_isomorphic_duplicate_seed_species`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 1 — Parser, Lexer, Expressions & Actions (vs `BNG2.pl` 2.9.5 + `run_network` & exact analytical laws)**:
  - `ActionDispatch` (`bng_cpp`) vs `BNG2.pl`: `parameter_scan` (derived seed/rate/compartment volume, `par_scan_vals`, `log_scale=>1`, `reset_conc=>0/1`, `t_start > 0`, descending `par_min > par_max`, `setConcentration` before scan), `bifurcate` (linear & bistable Schlögl forward/backward `.scan`), `setParameter` formula retention (`k = "2*k0"` then mutating `k0`), `saveParameters`/`resetParameters` with derived parameters, `setConcentration`/`addConcentration` (with `substanceUnits("Concentration")`, negative deltas, expressions, pre-`generate_network`, fixed `$` species), `saveConcentrations`/`resetConcentrations` (multiple named labels, after `setParameter`), `setVolume` (expression & followed by unrelated `setParameter`), `print_functions=>1`, `sample_times` (positive start & `continue=>1`), `t_start > 0`, `simulate_ode` legacy alias, `steady_state=>1` + `continue=>1`, `readFile` on `.net` in model directory, line continuations with trailing spaces, user parameters shadowing `pi`/`e`, function-argument shadowing and nested multi-arg functions, and `InMemoryActionExecutor` multi-phase protocols.
- **Lane 8 — Python API, CLI, Bindings & Analysis Engines (vs exact analytical laws & native ODE)**:
  - `FimAnalyzer::analyze` (exact forward variational sensitivities on fixed `$E`, homodimer + compartment `Vc`, zero-order compartmental synthesis, `Arrhenius` energy patterns, `tStart > 0`, and FD fallback on `delay=`), `LnaAnalyzer::analyzeSteadyState` (birth-death, compartment `Vc=4`, homodimer conservation subspace, fail-closed on `delay=`), `FluxAnalyzer::analyzeTrajectory` (`Sat` + homodimer + compartment, residual `1.8e-15`), `FirstPassageTime::analyze` (homodimer exact hitting time), `ParameterEstimation::sobolAnalyzeBngl` (seed parameter Sobol indices), `bionetgen.petab.evaluate_nll` (positive-only measurement times `t = [1, 2, 3]`), `bionetgen.parameter_scan` (serial vs `parallel=2` on derived compartment+seed), `bionetgen.sensitivity_analysis` (`steady_state=True`), `bionetgen.semantic_equal` (delay, compartment volume, Arrhenius energy differences), `BioNetGenModel.set_parameter` on derived compartment+seed, and `python3 -m bionetgen run` CLI.

## 2027-01-02

- **Base**: `origin/fix/daily-redteam-2027-01-01` (`b0dbfddf`, stacked on PR `#77`) in `akutuva21/BNG3`
- **Branch**: `fix/daily-redteam-2027-01-02`
- **Hunted lanes** (rotation: lanes 1/8 hunted on 2027-01-01 and lanes 5/7 hunted on 2026-12-31):
  - **Lane 4**: ODE, DAE/IDA, Jacobians, Events, Delays & TFUN (`cpp/engine/OdeIntegrator.cpp`, `cpp/engine/SimulationSession.hpp`, `cpp/io/NetWriter.cpp`: `delay()` expressions, `delay=tau` consuming/non-consuming reactions, `bng3_events`, algebraic DAE/IDA systems, `steady_state`, `tfun` step/linear tables, clock discontinuities, dense/sparse Jacobians, and `Arrhenius` energy-rule lowering vs `libRoadRunner` 2.10.0 and closed-form analytical solutions)
  - **Lane 3** (plus Lane 2 / Apple Metal GPU intersections): Compartments & cBNGL (`ode`, `ssa`, `pla`, `psa`, `nf`, `nfnext`, `batch_ssa[cpu,metal]` vs `BNG2.pl` 2.9.5 + `run_network` and exact analytical laws across 2D/3D volume scaling, surface/volume transport, `MoveConnected`, `MatchOnce`, `@COMP:`/`@COMP::`, dynamic compartment volumes, `setVolume`, `substanceUnits("Concentration")`, and `BatchSsa` CPU/Metal parity)
- **Open PRs deduplicated against**: `#81`, `#80`, `#79`, `#78`, `#77` (stack base), `#76`, `#75`, `#74`, `#73`, `#72`, `#70`, `#69`, `#68`, `#67`, `#66`, `#65`, `#64`, `#63`, `#62`, `#61`, `#60`, `#59`, `#58`, `#57`, `#55`, `#54`, `#53` (algebraic-rule delay folding — skipped overlapping algebraic-delay finding already addressed by `#53`), `#52`, `#51`, `#50`, `#49`, `#48`, `#47`, `#46`, `#45`, `#44`, `#43`, `#42`, `#41`, `#37`, `#31`, `#30`.

### Fixed Bugs

1. **RT-2027-01-02-01 (High — `cpp/engine/SimulationSession.hpp`, `cpp/engine/OdeIntegrator.cpp`)**: `OdeIntegrator::historyParametersAt()` linearly interpolated recorded parameter snapshots between history points, introducing large quadrature/interpolation errors for nonlinear time-dependent parameters and dynamic compartment volumes inside `delay()` expressions and delayed (`delay=tau`) reactions, including mass-conservation violations in delayed compartmental reactions.
   - **Minimal reproducers**:
     - `p = sin(pi*time)`, `0 -> D() delay(p, 0.5)` and `0 -> D() p delay=0.5`, plus `delay(exp(3*time), 0.5)` and `delay(a*sin(pi*time), 0.5)` with `bng3_events` mutating `a: 1 -> 5` at `t = 0.5` (`n_steps=3`, `atol=1e-10, rtol=1e-10`).
     - Delayed bimolecular reaction `A@C + B@C -> AB@C k delay=0.5` inside dynamic compartment `Vc = 1 + 9*sin(pi*time)^2` (`n_steps=3`, `atol=1e-10, rtol=1e-10`).
   - **Independent oracle comparison (exact analytical integrals and exact delayed mass conservation `AB(1.5) == 10 - A(1.0)`)**: Before fix, `delay(sin(pi*time), 0.5)` produced `0.610115` vs exact `2/pi = 0.636620` (**-4.16% error**), `delay(exp(3*time), 0.5)` produced `7.073167` vs exact `0.5 + (e^3 - 1)/3 = 6.861846` (**+3.08% error**), event-mutated `delay(a*sin(pi*time), 0.5)` produced `1.880396` vs exact `6/pi = 1.909859` (**-1.54% error**), and delayed compartmental `AB(1.5) - (10 - A(1.0))` drifted by `7.77e-5`. After fix, all cases match exact analytical integrals and exact mass conservation to `< 1e-7`.
   - **Root cause**: `historyParametersAt()` linearly blended `left->parameters` and `right->parameters` instead of holding non-time-dependent parameters piecewise-constant and re-evaluating time-dependent parameters and compartment `volumeExpression`s analytically at `expressionClock(time)` using the event-parameter snapshot active on `[left->time, right->time)`. Added `eventParameters` to `SimulationSession::HistoryPoint`, populated it in `recordHistoryPointAtDerivTime` and `recordHistoryJump`, and updated `historyParametersAt()` to evaluate time-dependent parameters and compartment volumes analytically.
   - **Fix commit**: `ca2fdf2f` (`fix(ode): evaluate time-dependent parameters and compartment volumes analytically in historyParametersAt`).
   - **Regression tests**:
     - `tests/python/test_redteam_2027_01_02.py::test_delay_evaluates_nonlinear_time_dependent_parameters_exactly`
     - `tests/python/test_redteam_2027_01_02.py::test_delayed_reaction_preserves_mass_in_nonlinear_time_varying_compartment`

2. **RT-2027-01-02-02 (High — `cpp/engine/OdeIntegrator.cpp`)**: `isProvablyStrictlyPositiveInvariant()` falsely certified non-invariant rational event-trigger denominators as strictly positive when they depended on DAE algebraic species, fixed `$species`, or species participating in consuming delayed reactions (`delay=tau`), bypassing `validateEventRootSurface()` and allowing pole-bearing triggers to cross zero and silently miss events.
   - **Minimal reproducers**:
     - DAE `X' = -X`, `Y - X = 0` (`X(0)=10, Y(0)=10`) with event trigger `Xobs / (Yobs - 5.0) >= 100.0` setting `Z = 1`.
     - Consuming delayed reaction `A() -> B() 10.0 delay=1.0` (`A(0)=10, B(0)=0`) with event trigger `Btot / (Atot + Btot - 5.0) >= 1.0`.
   - **Independent oracle comparison (exact root/pole behavior and fail-closed event root-surface contract)**: Both denominators (`Y - 5` and `Atot + Btot - 5`) start at `+5` and cross `0` during simulation (`Y(ln 2) = 5` in the DAE; `Atot + Btot` drops to `~0` while molecules are in flight in the delayed reaction). Before fix, both models ran without failing closed and the DAE silently missed the event (`Z = 0`). After fix, both fail closed with a clear pole/non-invariant diagnostic while genuinely conserved instantaneous triggers (`A -> B` with `Btot / (Atot + Btot) >= 0.5`) continue to succeed and fire at the exact analytical time `t = ln(2)`.
   - **Root cause**: `isProvablyStrictlyPositiveInvariant()` inspected only net stoichiometry of raw `network_.reactions.all()`, ignoring `algebraicSpeciesIndices_`, `fixedSpecies_`, and the reactant-consumption vs. product-release time separation of consuming delayed reactions. Updated it to reject any non-zero weight on algebraic species, iterate `compiledRxns_` skipping `fixedSpecies_`, and require `reactChange == 0` and `prodChange == 0` independently for consuming delayed reactions.
   - **Fix commit**: `af83e91d` (`fix(ode): exclude algebraic, delayed, and fixed species from false event-trigger invariance proofs`).
   - **Regression tests**:
     - `tests/python/test_redteam_2027_01_02.py::test_event_trigger_rejects_non_invariant_dae_algebraic_denominator`
     - `tests/python/test_redteam_2027_01_02.py::test_event_trigger_rejects_non_invariant_delayed_reaction_denominator`

3. **RT-2027-01-02-03 (High — `cpp/engine/OdeIntegrator.cpp`)**: `steady_state=>1` terminated delayed ODE simulations prematurely when the current state happened to match the single endpoint `state(t - delay)` while substantial mass was still in transit inside the delay pipeline, causing up to `-100%` silent mass loss.
   - **Minimal reproducer**: Two-stage delayed cascade `A() -> B() 50.0 delay=1.0`, `B() -> C() 50.0 delay=1.0` with `A(0) = 10`, `t_end = 10.0, n_steps = 20, steady_state => 1`.
   - **Independent oracle comparison (exact mass conservation `C(4.0) = 10.0` and `steady_state => 0`)**: At `t = 1.5`, all 10 molecules have left `A` (`t ~ 0.02`), arrived at `B` (`t ~ 1.02`), been consumed by `B -> C` (`t ~ 1.04`), and are still in flight toward `C` (arriving at `t ~ 2.04`). Because both `state(1.5)` and `state(0.5)` were `~(0, 0, 0)`, `steady_state => 1` halted at `t = 1.5` with `C = 0.0` (**-100% mass loss**). After fix, `steady_state => 1` waits until the full delay window `[t - maxDelay, t]` is stationary and discontinuity-free, reaching `C = 10.0` matching `steady_state => 0` to `< 1e-6`.
   - **Root cause**: `steadyStateReached()` checked only `historyStateAt(t - delay)` at discrete delay offsets rather than verifying stationarity across the full `[t - maxDelay, t]` history window and rejecting windows containing recorded discontinuities.
   - **Fix commit**: `2f027ffb` (`fix(ode): check full delay history window and discontinuities before declaring steady_state`).
   - **Regression test**:
     - `tests/python/test_redteam_2027_01_02.py::test_steady_state_waits_for_full_delay_history_window`

4. **RT-2027-01-02-04 (High — `cpp/io/NetWriter.cpp`, `cpp/engine/OdeIntegrator.cpp`)**: `Arrhenius(phi, Ea)` sub-expressions inside compound rate laws (sums, function-wrapped compound expressions, conditional `if(...)` branches, or event-mutated energy patterns) silently fell back to bare `exp(-Ea)`, dropping `phi`, `energy patterns`, `barrier patterns`, and `driving work`.
   - **Minimal reproducers**: Reversible dimerization `A(b) + B(a) -> A(b!1).B(a!1)` (`G_AB = -2.0`, `phi = 0.5`, `Ea0 = 1.0`, `Ea1 = 2.0`, `k0 = 0.5`, reverse rate `0.5`) with forward rates `k0 + Arrhenius(phi, Ea0)`, `Arrhenius(phi, Ea0) + Arrhenius(phi, Ea1)`, `f_rate() = k0 + Arrhenius(phi, Ea0)`, `if(Atot > 0, Arrhenius(phi, Ea0), 0.0)`, and `k0 + Arrhenius(phi, Ea0)` with `bng3_events` changing `G_AB: 0 -> -4` at `t = 1.0`.
   - **Independent oracle comparison (closed-form Riccati ODE solution, both dense and `sparse=>1`)**:
     - `k0 + Arrhenius(phi, Ea0)`: exact `A(2) = 1.666709`; before fix `2.130087` (**+27.8% error**).
     - `Arrhenius(phi, Ea0) + Arrhenius(phi, Ea1)`: exact `A(2) = 1.744006`; before fix `2.699787` (**+54.8% error**).
     - Event-mutated `G_AB` (`0 -> -4` at `t = 1`): exact `A(2) = 1.171219`; before fix `2.129431` (**+81.8% error**).
     - After fix, all compound, function-wrapped, conditional, sparse/dense, and event-mutated cases match the exact analytical Riccati solution to `< 1e-5`.
   - **Root cause**: `extractExpandedArrhenius` (`NetWriter.cpp`) and `extractArrheniusFromExpr` (`OdeIntegrator.cpp`) only matched top-level lone or multiplicatively scaled `Arrhenius` calls, leaving any nested `Arrhenius(phi, Ea)` inside `+`, `if(...)`, or user functions to hit the generic expression evaluator `exp(-Ea)`. Added recursive AST expansion and rewriting (`expandForArrhenius`, `containsExpandedArrhenius`, `rewriteArrheniusCalls` in `NetWriter.cpp`, and `rewriteArrheniusCallsForOde` in `OdeIntegrator.cpp`) and wired it through static, dynamic, `driven_by()`, delayed, and event-mutated Arrhenius rate paths.
   - **Fix commit**: `03d081e4` (`fix(energy,ode): lower Arrhenius sub-expressions inside compound rate laws with full deltaG and barriers`).
   - **Regression tests**:
     - `tests/python/test_redteam_2027_01_02.py::test_compound_arrhenius_expressions_preserve_energy_patterns` (3 compound rate forms x `sparse=0/1`)
     - `tests/python/test_redteam_2027_01_02.py::test_compound_arrhenius_with_dynamic_observable_and_event_mutated_energy`

### Deferred / Reproduced Only

- None.

### Probed / Clean Surfaces

- **Lane 4 — ODE, DAE/IDA, Jacobians, Events, Delays & TFUN (vs `libRoadRunner` 2.10.0 & exact analytical laws)**:
  - `bng3_events` with `use_values_from_trigger_time=true/false` using `time` and derived parameters/functions, events firing at `t = t_end` (immediate & delayed), `print_functions=>1` with event-mutated parameters (ODE & nonlinear IDA DAE, including `initial_value=false` and strict `time > 0` at `t=0`), negative event delay fail-closed, DAE cascading events triggered by algebraic jump, DAE delayed events on algebraic variables, DAE + piecewise/step-TFUN (dense & sparse), DAE + `continue_simulation=True` + `set_parameter`, DAE + state-indexed `step`-TFUN (`n_steps=2/4/200`), DAE + `delay(X, 0.5)` (`n_steps=2..200`), `EventClock` periodic triggers with `continue=>1` + `setParameter("period", ...)`, `steady_state=>1` with function-wrapped `time` events / fast single-stage delayed reaction / `NonConsuming` delayed reaction / delayed linear `tfun`, `delay=tau` with `t_start > 0`, `delay=tau` + `continue=>1` + `setParameter`, `delay=tau` + `bng3_events` on `k` and compartment `Vc` (Consuming & NonConsuming), `delay=tau` with fixed `$A`, `delay(A, 0.5)` with `t_start > 0`, negative `delay(A, -0.5)` fail-closed, `rk4`/`euler` fail-closed on `bng3_events` / `delay=` / `delay()`, `tfun` (linear narrow triangular pulse at `n_steps=2`, reversed/nonlinear/param-scaled/event-mutated step-TFUN clocks, state-indexed step-TFUN sparse/dense), clock discontinuities (`floor`, `ceil`, `rint`, `if(floor(time)==1, ...)`, `time % 1`, `rem(time, 1)`, `if(sin(2*pi*time)>0, ...)`, `if(time^2 in [0.25,0.3025), ...)`), and bare/multiplicatively-scaled `Arrhenius` with state-dependent `Ea`/`phi`, event-mutated `G_AB`, and time-dependent `G_AB`/`Vc` (dense vs sparse vs RK4).
- **Lane 3 & Lane 2/Metal Intersections — Compartments & cBNGL (vs `BNG2.pl` 2.9.5 + `run_network`, exact laws, and Apple Metal GPU parity)**:
  - Trimolecular 3D, homotrimolecular 3D, surface+vol+vol, surface+surf+vol, zero-order 2D/3D synthesis across `ode`/`ssa`/`pla`/`psa`/`nf`/`nfnext`; surface+volume & surface+surface bimolecular binding across `ode`/`ssa`/`pla`/`psa`/`nf`/`nfnext`/`batch_ssa[cpu,metal]`; `MoveConnected` (reversible, branched/cyclic, with `DeleteMolecules`, in `nf`/`nfnext`); species-level endocytosis `@PM:R() -> @EM:R()` of EC-PM-CP complexes (`ode`/`nf`/`nfnext` vs `BNG2.pl`); `@COMP:` prefix observables (`ode`/`nf`/`nfnext`); `@COMP::` double-colon syntax; `MatchOnce` + compartments (unary & homodimer with `max_agg`); duplicate-component symmetry + compartments; polyvalent double-bond + compartments; wildcard bonds + compartments; `include_products`/`exclude_reactants` (including reversible) + compartments; cross-compartment synthesis/degradation/`DeleteMolecules`; volume-to-surface recruitment; intramolecular ring closure + compartments; `setVolume` & `setParameter("Vc", ...)` after `generate_network` across `ode`/`ssa`/`pla`/`psa`/`nf`/`nfnext`/`batch_ssa[cpu,metal]`; `substanceUnits("Concentration")` + compartments across all 6 solvers + `batch_ssa[cpu,metal]`; compartmental `Sat`/`MM`/`Hill` vs `BNG2.pl`; dynamic `Vc(t)` + `Sat`/`Arrhenius` + `bng3_events` on `Vc` (direct & derived) in ODE/SSA; HPP compartmental execution (`ode`/`nf`/`nfnext`); `NFnext` Metal GPU fail-closed on compartments; and `BatchSsa` CPU vs Apple Metal GPU parity across 14 adversarial cases (`pow(0,0)`, negative rates, `if()`/`&&` short-circuit div0, `Hill(Kh=0)`, `MM4(Km=0)`, `Sat` homodimer + compartment, `t_start > 0`, `weight > 1` observables, empty observables, homotrimer low-copy, fail-closed on time-dep/delayed/events/div0).
