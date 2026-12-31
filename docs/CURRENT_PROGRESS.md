# BNG3 current progress

## Pre-release baseline and documentation checkpoint (2026-11-26)

- **Published pre-release (`v3.0.0a1`):** Tagged at `8482215cf0117895f792b1be7d8cf14d2dcb1fcc` (`2026-11-25`, Release workflow run `45662137697`). Published 24 Python wheels (CPython 3.9–3.14 on Linux x86_64 `manylinux_2_28`, macOS arm64/x86_64 `11.0+`, Windows `win_amd64`), the sdist, and 4 standalone CLI archives (`bng_cpp` + `NFsim`) on GitHub Releases. The `Publish to PyPI` job failed with `invalid-publisher` (Trusted Publisher not configured for `RuleWorld/BNG3/.github/workflows/release.yml` environment `pypi`), so PyPI currently serves legacy PyBioNetGen `0.8.7`.
- **Source `main` (`9d6d532158eb4ee5b7a52827f5fced7259bc6a04`, 35 commits after `v3.0.0a1`):**
  - Upstream pins refreshed in [`provenance/upstreams.lock.yml`](../provenance/upstreams.lock.yml) and [DECISIONS.md](DECISIONS.md) to `RuleWorld/bionetgen@49f75488` (BioNetGen 2.9.7 + #398), `RuleWorld/NFsim@e28dfa6d` (NFsim v2.0.3 + #218), and `RuleWorld/PyBioNetGen@01317703` (v0.8.9 + #129).
  - All 997 rows in [`provenance/capability-matrix.yml`](../provenance/capability-matrix.yml) and [CAPABILITY_UNION_INVENTORY.md](CAPABILITY_UNION_INVENTORY.md) are promoted to `implemented` (PRs #1048, #1059), including `backend.gpu` ([#474](https://github.com/RuleWorld/BNG3/issues/474)) with separate Apple Silicon Metal and NVIDIA CUDA receipts for finite batch SSA and bounded NFnext GPU (`mode="unary"` and `mode="graph"` on `TIER_NF`).
  - Post-`v3.0.0a1` additions on `main`: native Linux `aarch64` CI/wheels/CLI archives (PR #1064), clean-install CLI/PyBioNetGen migration fixes and regression suite (PRs #1071, #1072), explicit BNGL action `nfnext`/`nfcore` dispatch + generalized physical-unit scaling + expanded dynamic energy/population-map execution (PR #1066), expanded exact `semantic_equal` certificates and `BngsimAdapter` Type-A lowering (PR #1067), SSA native SBML events + piecewise L3V1 fast reactions (`01568`/`01570`) + >40× linear-time Atomizer function inlining (PR #1068), expanded GPU SSA/NFnext kernels + constant-delay Python/MATLAB export (PR #1069), plus earlier `bng_cpp --outdir`, `NFsim -i`, action/writer parity, and 33 PyBioNetGen signature alignments.
  - **Hosted CI on `9d6d5321`:** push-triggered `CI` (`45955966726`, 43/43 jobs including 30 wheels across 5 platforms and 3.68 MiB `sdist`), `Cross-tool parity` (`45955966733`), `Lean semantic kernel` (`45955966679`), `CodeQL` (`45955966757`), and `Formatting patch` (`45955966744`) all succeeded. Scheduled `Cross-tool parity` (`46011111253`) also passed green across `NFsim historical validation`, `BNG3 vs independent NFsim`, `Tier-P corpus conformance`, and `Conformance findings`, confirming PRs #1061, #1062, and #1070 resolved the earlier `90832910` scheduled failures.
- **Public documentation refresh:** Added user-facing [Capability Guide](capabilities.md), [Detailed BNG2 & PyBioNetGen Change Reference](bng2_migration_reference.md), and [Network-Free Simulation Guide](network_free_simulation.md), and synchronized `README.md`, `docs/index.md`, `docs/user_guide.md`, `docs/cli_reference.md`, `docs/api_reference.md`, `docs/migration_guide.md`, `docs/architecture.md`, and `docs/contributing.md` (with [SBML Atomizer Limitations](ATOMIZER_LIMITATIONS.md) linked across the front door).

## Gap resolved — all four network-free issues closed (2026-11-22)

The gap described in the capability inventory is fully resolved:

- `#147` CLOSED — dynamic energy and population-map rates execute in NFnext,
  with lowering/roundtrip acceptance demonstrated at exact main.
- `#148` CLOSED — full TIER_NF NFnext-vs-pinned-native-NFsim corpus parity
  (4/4 models PASS, 32 seeds) accepted at exact main `7d20391e`.
- `#149` CLOSED — NFnext promoted to the `method="nf"` default on main (PR
  #832); NFcore remains selectable via `method="nfcore"`; the three release
  checks PASS at exact main and maintainer decision item 20 approves #176/#178
  as downstream dependency scope.
- `#150` CLOSED — hybrid particle/population execution and conservation
  accepted at exact main.

Final closure evidence: `issue_queue --require-closed-acceptance` dry runs at
exact revision `7d20391e` show acceptance 1/2/3 PASS with no gaps for each of
#148, #149 and #150, using the exact-main records from hosted run
`44880029171` and the approved dependency scope in `provenance/issue-obligations.json`.

## #148/#149 acceptance evidence — 2026-11-21

Exact-main Cross-tool parity run `44880029171` at `7d20391e` produced
`issue148-release-record` and `issue149-release-record`, each with all three
release checks `PASS` and `supported_execution=true`. The closure dry run shows
#148's three acceptance criteria `PASS` with no gaps. #149's three checks are
also `PASS`, but the gate marks them `BLOCKED` because the live issue still
depends on #176 and #178, which remain OPEN with unmet obligations. The two
older #149 disposition obligations (`nfcore2-route:*`) also have no receipts.

Per AGENTS.md the closure gate is necessary but not sufficient; I do not close
#148/#149 in GitHub from a product PR, and #149's dependency blockers require
the owners of #176/#178 to complete their own acceptance. NFcore/NFnext roles
are recorded factually: NFnext is the `method="nf"` default, NFcore remains
selectable via `method="nfcore"`.

## NFnext promoted to the network-free default — 2026-11-21

DECISIONS item 4 gate is satisfied (full TIER_NF corpus parity at exact main
`c95aa65c`). `method="nf"` now routes to NFnext through the Python API and
reports `backend="nfnext"`; `method="nfcore"` remains the explicit NFcore route
(`backend="nfsim"`), and `method="nfnext"` is unchanged. NFcore-only options
(`equilibrate`, `traversal_limit`) are accepted only by explicit `method="nfcore"`,
and `backend="bngsim"` remains invalid for all network-free methods. Tests that
pin NFcore/NFsim-specific behavior were moved to explicit `method="nfcore"`;
the #149 default test now validates the promoted contract.

Remaining limitation (at 2026-11-21): the C++ BNGL action path still dispatches
`simulate({method=>"nf"})` to NFcore and does not accept `method=>"nfcore"`;
this is documented rather than silently changed (subsequently resolved on `main`
in PR #1066, which added explicit `method=>"nfnext"`/`"nfcore"` and
`simulate_nf({engine=>...})` dispatch).

## Full network-free corpus parity — 2026-11-20

PR #815 (merged at `c95aa65ce77487757c35a78fba525d2db56a3962`) closes the
remaining execution gaps found by the full TIER_NF comparison: constant seed
species now execute, supported builtin functions in dynamic rates lower to
FunctionVM calls, disconnected reactant patterns use an exact count-and-sample
fast path instead of materializing the Cartesian product of embeddings, and
observable counts are weighted by specified-site automorphism multiplicity to
match BNG2/native NFsim XML.

Exact-main hosted evidence (Cross-tool parity run `44814871639`, artifact
`issue148-nfnext-corpus-44814871639/bng3-nfnext-corpus-report.json`, source
revision `c95aa65c…`, clean):

```
localfunc  PASS  seeds 32
motor      PASS  seeds 32
simple_system PASS seeds 32
tlbr       PASS  seeds 32
summary: all_models_pass=true, release_check_satisfied=true,
         routes_single_engine=true, negatives_reject_wrong_law=true
```

This satisfied the DECISIONS item 4 precondition (NFnext matches pinned
native NFsim on the full network-free corpus) for default promotion. The
promotion was subsequently made in #832: `method="nf"` now routes to NFnext,
while `method="nfcore"` remains explicitly selectable. This record predates
that change and preserves the evidence that qualified it; the current default
is documented in `docs/migration_guide.md`.

## NFnext dynamic energy execution — 2026-11-19

`cpp/nfnext/src/from_bng.cpp` no longer folds a dynamic energy expression to
zero when expanding an energy-modulated Arrhenius state change. The signed
reaction-centre coefficient is now separated from the energy value; observable
dependent energy expressions are translated with `observableRateExpression`
and composed into a runtime `RateLawKind::Function` rate (the same executor and
observable refresh path already qualified for dynamic observable rates in
#746). Static energy patterns keep the existing Elementary folded-rate path.
Time-dependent or otherwise untranslatable energy expressions remain fail-closed
lowering errors. A focused regression in
`tests/architecture_contracts/nfnext/test_bng_lowering_bridge.cpp` checks the
lowering invariant, the compiled forward/reverse rates and an analytic two-state
law; the full CTest suite (830 tests) passes locally. The same model run through
the public Python route (`cpp.simulate_nfnext`) gave empirical
`P_p(T=2)=0.620` versus analytic `0.592` over 200 fixed seeds (DKW bound
`0.115`), after rebuilding the Python extension: a stale
`build/cpp/_bionetgen_cpp*.so` silently reproduced the old zeroed-energy
behavior and must be relinked before accepting Python-route evidence.

Dynamic population-map rates now also execute for the supported simple shape
(particle reactant pattern, declared componentless population product, constant
or Molecules-observable arithmetic rate). Lowering synthesizes one executable
map rule per accepted map; unresolvable rates, time-dependent rates,
Species-only observables and unsupported map shapes still fail closed with a
`population map` diagnostic. `cpp/nfnext/src/from_bng.cpp` retains the maps as
NFIR metadata, so canonical/cache/fingerprint consumers are unchanged.
Independent checks: `architecture_nfnext_bng_lowering_bridge` uses an exact
pure-death mean oracle (also cross-checked against a forward-Kolmogorov ODE
solution), and `issue-147/test_dynamic_population_map_rate.py` gives NFnext
mean `U(1)=49.9043` (se `0.1603`) against an independently written Gillespie
SSA mean `49.8633`, with the frozen-observable wrong law at `36.7879`
rejected. Both new Python checks are wired into the hosted NFsim parity lane.

Native oracle (2026-11-19): the pinned NFsim revision `8c449bbc…` was built
locally and its SHA-256 (`caf0ad15…`) matches `provenance/upstreams.lock.yml`.

- Dynamic population map: a valid *independent native encoding of the same
  law* was established — pinned BNG2 generates XML for `A(x~u) -> 0` with rate
  `k*U()` (an equivalent pure-death law with `lambda(U)=k*U^2`), and native
  NFsim runs it after the spelling translation `U()` → `U`. The translation is
  justified by the oracle source: `Observable::addReferenceToMyself` calls
  `DefineVar(obsName, &count)`, so observables are variables, not functions.
  Over 512 fixed seeds NFnext gave `U(1)=49.9043` and native NFsim `50.1152`
  (difference `0.2109`, 4-sigma band `0.9418`, KS `0.055` vs 95% threshold
  `0.101`). Reproducible case:
  `issue-147/test_nfnext_dynamic_map_native_parity.py` (wired into hosted CI;
  missing oracles produce `NOT_TESTED`, never a pass). BNG2's own hybrid HPP was
  deliberately not used: it pre-lumps the initial particles into the
  population and does not exercise NFnext's direct conversion dynamics.
- Dynamic energy: native NFsim's `evaluateEnergyExpression`
  (`NFinput/NFinput_energy.cpp:33-49`) binds only parameters, never observables,
  so observable-dependent energy is outside that oracle by construction. Per
  DECISIONS item 16 the analytic detailed-balance law is the valid oracle and
  native parity remains explicitly `NOT_TESTED`.

This does not close #147/#148. The full pinned-native corpus comparison and
the exact-main receipt gate remain unmet, and NFcore remains the `method="nf"`
default per DECISIONS item 4. The staged plan is in
`docs/archive/plans/NFNEXT_DYNAMIC_RUNTIME_PLAN.md`.

## Recent closure audit — 2026-11-14

Assessed main: `501b8d4cbe68f1b8a79801f215347cafd36bb8d3`. The exact 12-hour
window ending 2026-11-14 13:53:10 UTC contains **11** closures (including #152).
This source/contract and selected-artifact audit found all 11 closure records
broader than their demonstrated evidence. Reopen them with the remaining
obligations below; retain all delivered implementations and bounded results.
No scientific suite was rerun for this audit, and no missing semantics were
implemented by it. A missing report alone is not proof of a product defect.

| Issue | Delivered evidence retained | Remaining closure obligation |
| --- | --- | --- |
| [#147](https://github.com/RuleWorld/BNG3/issues/147) | NFIR representation and selected dynamic-rate, modifier/filter and compartment execution improved in #656/#657. | Energy/barrier execution and physical units still refuse in from_bng.cpp; unresolved dynamic energy/population rates refuse during lowering. The complete required family contract is not fulfilled by refusal controls. |
| [#148](https://github.com/RuleWorld/BNG3/issues/148) | The production route now includes modifier/filter and compartment support; scaffold/genome examples were added. | Energy, units and unlowered populations still refuse; added scaffold/genome examples do not replace full pinned-native corpus comparisons and shared population/lattice/protocol semantics. Contract membership is not execution coverage. |
| [#149](https://github.com/RuleWorld/BNG3/issues/149) | NFcore2 was unlinked from bionetgen_core in #660; selected transferred behaviors have production NFnext examples; the full TIER_NF native-NFsim/NFcore corpus passed on main and `method="nf"` was promoted to NFnext in #832. | Complete capability transfer/full native corpus is qualified; explicit NFcore selection and the remaining #149 named checks must still be recorded before closure. The default decision is settled and synchronized in `docs/migration_guide.md`. |
| [#150](https://github.com/RuleWorld/BNG3/issues/150) | Generated NFcore HPP has independent native-NFsim ensembles. #658 replaces several formula-only checks with sampled trajectories. | The cited run 43568894380 is pull_request head 99b392cb, not main 843aa9f0. Its aggregate says partial and excludes dynamic thresholds; the compartment receipt separately states oracle limits. NFnext still refuses unlowered population maps; its generic graph path does not demonstrate the required population/threshold executor. |
| [#152](https://github.com/RuleWorld/BNG3/issues/152) | Five canonical source-linked fixtures run BNG3; motor/TQSSA have bounded analytic checks and others have initial-state/invariant checks. | real_model_fixtures.py runs only the product, not a pinned native-NFsim comparison for each canonical fixture. Three fixture families have no trajectory law beyond invariants. test_energy_protocols.py Ising checks conservation; theoretical affinity arithmetic is separate from product rates. This does not establish the complete canonical behavior required by release-energy-protocols. |
| [#159](https://github.com/RuleWorld/BNG3/issues/159) | The new suite tests selected-gate logic, one analytic stochastic calibration and inventory/expectation registration. | test_ssts_release.py does not execute the full official suite or consume full-run results. A fabricated _passed_case and 104 row IDs are not all valid Core outputs passing. Current PR subset workflows do not establish the full release contract. |
| [#160](https://github.com/RuleWorld/BNG3/issues/160) | Bounded fast/linear-algebraic/affine-delay/comp controls and package diagnostics remain useful. | The PR changed validation only; required nonlinear algebraic, general fast/delay cases still produce loss diagnostics. Coverage is 117 registered row IDs, not executed row-level cases; closure claims 78. The comp conversion test can omit all simulation assertions if the native import fails. |
| [#161](https://github.com/RuleWorld/BNG3/issues/161) | Existing homodimer/stateful/Multi-math examples and mutation comparators provide bounded structural evidence. | test_sbml_multi_release.py invokes a small selection of existing examples; its 45-row coverage check only compares JSON lists. It does not enumerate or execute every required Multi feature and consumer combination, or consume complete row-level results. |
| [#162](https://github.com/RuleWorld/BNG3/issues/162) | The new suite tests manifests, numerical floors, classification and fail-closed gate/report-comparator helpers. | test_biomodels_release.py neither runs the curated corpus in both modes nor consumes full per-model source results or resolved triage packets. Synthetic baseline dictionaries and counts cannot establish 1,075 published SBML comparisons. |
| [#473](https://github.com/RuleWorld/BNG3/issues/473) | Existing JAX CPU mass-action/time-dependent ODE, gradients and first-order SSA-law tests are retained. | jax_ode.py explicitly refuses observable-dependent functional rates (including an existing refusal regression). The new wrapper does not complete all protocol/continuation/rate families, and its install check tests unavailable/import behavior rather than an installed-extra campaign. No semantic implementation changed in #663. |
| [#475](https://github.com/RuleWorld/BNG3/issues/475) | Existing native ODE method-of-steps, continuation and BNGIR delayed-rule tests remain useful. | New SSA wrapper calls continuation examples rather than an independent delayed-jump distribution comparison. The SBML formats case conditionally parses then checks only file existence; it does not export/reimport/execute. BngsimAdapter still invokes requireNoDelayedSemantics; complete applicable backend/format behavior is unfinished. |

The downloaded #150 artifact "release-hybrid-99b392cbf64e5f5e237d89c3bb85fb60b2012429-43568894380"
from [run 43568894380](https://github.com/RuleWorld/BNG3/actions/runs/43568894380)
binds source `99b392cbf64e5f5e237d89c3bb85fb60b2012429`; its
`capability-coverage-150.json` explicitly records partial acceptance and missing
dynamic threshold coverage. Preserve these results at their actual revision.

Before closing a release-contract issue, run the existing issue queue with
`--require-closed-acceptance` against a snapshot containing that issue and its
exact-revision consuming reports. It writes reports before failing on missing
current acceptance or work-clause evidence. The default mode remains triage-only;
neither mode mutates GitHub or infers that historical results were invalid.
Use the live source validity checks and independent cases, not row registration,
filename mappings, helper self-tests, wrapper counts or green process totals.

## Closure evidence correction — 2026-11-13

Source assessed: main `1a20420e076b12f7e5436a51ed66cac2f06032c3`.
This source/contract audit supersedes broad completion claims for #147–#150;
older snapshots below remain historical, not fresh qualification receipts.
No new scientific simulation or full-corpus run was performed for this audit.

- **#147 / #647:** NFIR v6 representation, persistent modifier/filter identity and
  bounded observable-rate execution are real progress. Required executor families
  remain refused; the decision requires representation, execution and independent
  checks. Closure is premature.
- **#148 / #649:** The Python production route and bounded CTMC/native-NFsim
  checks are delivered. `executeFromBioNetGen` still refuses compartments,
  populations, energy, units, MatchOnce, TotalRate, MoveConnected and filters.
  `nfnext.full` is incomplete; full-corpus acceptance has not been established.
- **#149 / #650:** Explicit NFcore selection and prototype containment are useful
  interim behavior. NFcore2 is still linked into the default combined core and
  mapped unit-test filenames alone do not demonstrate production capability
  transfer. The default was later promoted to NFnext in #832 after corpus
  parity; NFcore retirement and the remaining #149 obligations are still open.
- **#150 / #648:** Existing generated NFcore HPP ensembles use independent native
  NFsim and analytic laws. Preserve those results with their declared limits.
  The newer formula-only checks add no product execution evidence; NFnext hybrid
  execution and dynamic threshold coverage remain outstanding. `hybrid.execution`
  is incomplete under the full release contract.

The inventory uses `missing` for these incomplete release rows because it has no
partial status; matrix evidence text retains the delivered subset. Existing
models, scientific expected outputs, tolerances, seeds, exclusions and test IDs
are unchanged. The S6 inventory-preservation checksum is refreshed solely for
the `nfnext.full` metadata correction; all 994 row IDs and 85 legacy records remain.

Closed issues with unverified current acceptance now appear explicitly in the
existing issue-queue dashboard. That warning requests reconciliation; missing
current receipts alone do not invalidate historical results or prove a product
bug. Successful refusal controls are diagnostic-only, never supported execution.

## GPU scope decision — 2026-11-13

All GPU-specific implementation and device/performance qualification are now
owned by #474. Apple Metal is available locally; no CUDA device or self-hosted
NVIDIA runner is available. Device evidence remains backend-specific and
unqualified until actually executed. CPU work (#176), CPU measurements (#174)
and the current CPU release milestone (#184) do not wait for GPU completion.
See DECISIONS.md item 17. Historical GPU check assignments below retain their
original assessment scope; they are not current prerequisites or pass claims.
No engine behavior, CI expectation, hardware result or support status changed.

## Source-head checkpoint — 2026-11-12 (assessed main SHA a6649458ae8de3d2f4e3b997831fd39e4580e33a)

The latest `main` source inspected for this documentation update is
[`a6649458ae8de3d2f4e3b997831fd39e4580e33a`](https://github.com/RuleWorld/BNG3/commit/a6649458ae8de3d2f4e3b997831fd39e4580e33a),
which integrates:
- **PR #633**: nonequilibrium energy extensions (barrier and driving reservoir Arrhenius rate laws, detailed-balance preservation, fail-closed export guards).
- **PR #632**: physical unimolecular transport across compartments with dimension scaling.
- **PR #631**: JAX dynamic time-dependent rates and AD gradients.
- **PR #626**: NFnext live observable-dependent rates SSA.
- **PR #628**: compiled monomer deletion and molecule identity.
- **PR #629**: BioModels event horizon slicing and test coverage.
- **PR #630**: BNGIR observable equality bijection.
- **PR #634**: Phase 1 follow-up integration repairs, JAX dynamic rates CI selection, and issue-177 energy test suite.

### Key qualification results and suite distinctions
- **Issue #142 Closed on Main:** All three live acceptance criteria (`release-graph-identity`, `release-graph-observables`, `release-obligation-142`) pass with verified artifacts: `issue142-release-graph-identity-43221868163` (9 canonical cases + 116 small graphs), `issue142-release-graph-observables-43221868163` (200 seeds DKW bound), and `issue142-release-obligation-142-43221868163` (`release-obligation-142.json`). Issue #142 is closed.
- **Scheduled Conformance Suite (Run [43221868163](https://github.com/RuleWorld/BNG3/actions/runs/43221868163)):** 3,206 PASS / 30 FAIL / 17 HARNESS_ERROR / 83 NOT_TESTED. The 17 HARNESS_ERRORs are reference oracle failures (BNG2.pl aborts on AN/ANx zero reactions, actin dangling bonds, exhaustion_switch missing Hill param, fceri reaction_rules syntax, motor molecule type block, test_tfun execution). The 30 FAIL results are concentrated in 5 specific models (`michment_cont`, `test_setconc`, `test_time`, `test_sbml_flat`, `test_sbml_structured`), driven by BNG2 final-concentration persistence across continues (canonical per PR #625 disposition), time() internal step differences, and CDAT species graph column bijection requirements.
- **SBML Conformance Scope:** The PR CI check evaluates a selected 128-case subset (`partial_run=true`) with 124 passed / 4 unsupported. Full 1,923 SSTS qualification and BioModels campaigns remain separate scheduled runs.
- **Weekly Multi-Platform Validation (Run [43116150232](https://github.com/RuleWorld/BNG3/actions/runs/43116150232)):** 100% PASSED (GREEN) across all 8 jobs. 71-Model C++ vs Perl cross-validation achieved **71 PASS / 0 FAIL / 0 ERROR** (100% parity across all 71 models). Full corpus validation passed on macOS 15 arm64, Ubuntu 22.04, and Windows 2022 MSVC. NFsim execution smoke, Python full suite, performance benchmarks, and mutation ratchet all passed green.
- **Core CI & Packaging Pipeline (Run [43289065982](https://github.com/RuleWorld/BNG3/actions/runs/43289065982)):** 100% PASSED (GREEN) across all 53 matrix, ASan, CUDA batch SSA, and integration jobs on PR #634.

**Do not substitute this head SHA into the issue table below.** That table
records earlier assessments, including `3ef3ac00` and a separate `#137`
checkpoint. None of those per-issue release obligations or evidence statuses
has been requalified simply because a newer source commit exists. The
issue-specific acceptance reports must be regenerated at the target head
before any status promotion.

Issue-keyed evidence index assessed at main SHA `3ef3ac00645dc894133a8755a1499ca86711d286`. This SHA identifies the assessed revision; it does not imply any listed check passed. No exact-main release-check artifacts were verified for this snapshot, so artifact links are recorded as none verified and results remain unverified. Each issue retains its full acceptance criteria and open obligations. Earlier progress narratives and artifact references are preserved in the [historical archive](archive/reports/CURRENT_PROGRESS_HISTORY.md).

| Issue | Intended check IDs | Current main SHA assessed | Artifact links | Result / status | Outstanding obligations |
|---|---|---|---|---|---|
| [#137](https://github.com/RuleWorld/BNG3/issues/137) | `release-inventory`, `release-inventory-links`, `release-capability-coverage-137` | `38ecfc025d6fe5036614c6b3ab7a9fec15a2b4d2` | [107 unresolved locator rows](https://github.com/RuleWorld/BNG3/pull/477#issuecomment-6456625362) (pointer evidence only) | Audit PR closed without merge | Repair inventory pointers; determine capability status from executed independent cases. No support-status promotion. |
| [#138](https://github.com/RuleWorld/BNG3/issues/138) | `release-compiled-inputs`, `release-compiled-parity`, `release-capability-coverage-138` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#139](https://github.com/RuleWorld/BNG3/issues/139) | `release-network-rule-plan`, `release-network-rule-mutations`, `release-capability-coverage-139` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#140](https://github.com/RuleWorld/BNG3/issues/140) | `release-actions`, `release-entrypoints`, `release-capability-coverage-140` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#141](https://github.com/RuleWorld/BNG3/issues/141) | `release-instance-isolation`, `release-lifecycle`, `release-obligation-141` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#142](https://github.com/RuleWorld/BNG3/issues/142) | `release-graph-identity`, `release-graph-observables`, `release-obligation-142` | `a6649458ae8de3d2f4e3b997831fd39e4580e33a` | [issue142-release-obligation-142-43221868163](https://github.com/RuleWorld/BNG3/actions/runs/43221868163), [issue142-release-graph-identity-43221868163](https://github.com/RuleWorld/BNG3/actions/runs/43221868163), [issue142-release-graph-observables-43221868163](https://github.com/RuleWorld/BNG3/actions/runs/43221868163) | CLOSED (All 3 checks PASS) | None (Closed on main with verified exact receipts) |
| [#143](https://github.com/RuleWorld/BNG3/issues/143) | `release-rates`, `release-rate-invalidation`, `release-capability-coverage-143` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#144](https://github.com/RuleWorld/BNG3/issues/144) | `release-bngsim`, `release-bngsim-parity`, `release-capability-coverage-144` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#146](https://github.com/RuleWorld/BNG3/issues/146) | `release-nfcore`, `release-nfcore-statistics`, `release-capability-coverage-146` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#147](https://github.com/RuleWorld/BNG3/issues/147) | `release-nfir-lowering`, `release-nfir-roundtrip`, `release-obligation-147` | `eeb91fbbbe7bacafdd281909674ce5284d73f8c6` | [PR #795](https://github.com/RuleWorld/BNG3/pull/795) | CLOSED (All 3 checks PASS) | None (Closed on main with verified exact receipts) |
| [#148](https://github.com/RuleWorld/BNG3/issues/148) | `release-nfnext-execution`, `release-nfnext-routes`, `release-capability-coverage-148` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#149](https://github.com/RuleWorld/BNG3/issues/149) | `release-engine-consolidation`, `release-nf-default`, `release-obligation-149` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#150](https://github.com/RuleWorld/BNG3/issues/150) | `release-hybrid`, `release-hybrid-conservation`, `release-capability-coverage-150` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#151](https://github.com/RuleWorld/BNG3/issues/151) | `release-nf-units`, `release-unit-scaling`, `release-obligation-151` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#152](https://github.com/RuleWorld/BNG3/issues/152) | `release-energy-protocols`, `release-extension-protocols`, `release-obligation-152` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#153](https://github.com/RuleWorld/BNG3/issues/153) | `release-bngir-native`, `release-bngir-native-invalid`, `release-capability-coverage-153` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#154](https://github.com/RuleWorld/BNG3/issues/154) | `release-bngir-roundtrip`, `release-bngir-version`, `release-obligation-154` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#155](https://github.com/RuleWorld/BNG3/issues/155) | `release-bngir-adversarial`, `release-bngir-consumer`, `release-obligation-155` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#156](https://github.com/RuleWorld/BNG3/issues/156) | `release-bngir-schema`, `release-semantic-equality`, `release-capability-coverage-156` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#157](https://github.com/RuleWorld/BNG3/issues/157) | `release-events-roots`, `release-events-entrypoints`, `release-capability-coverage-157`, `release-event-queue`, `release-event-stochastic`, `release-capability-coverage-158` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#159](https://github.com/RuleWorld/BNG3/issues/159) | `release-ssts`, `release-ssts-coverage`, `release-obligation-159` | `b5e1ea600f82340d8f3af770e6216858b73677e1` | [Prior full campaign](https://github.com/RuleWorld/BNG3/actions/runs/44652818981) | Reopened | Run the full official suite and its release consumers on the same current main revision. Preserve the raw DSMTS 00003 result and its independent calibration disposition. |
| [#160](https://github.com/RuleWorld/BNG3/issues/160) | `release-sbml-core-comp`, `release-sbml-source-fidelity`, `release-capability-coverage-160` | `b5e1ea600f82340d8f3af770e6216858b73677e1` | [Prior full campaign](https://github.com/RuleWorld/BNG3/actions/runs/44652818981) | Reopened | Resolve the remaining required fast and dynamic-event cases and collect same-revision Core/comp and source-fidelity evidence. |
| [#161](https://github.com/RuleWorld/BNG3/issues/161) | `release-sbml-multi`, `release-atomizer-structure`, `release-capability-coverage-161` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#162](https://github.com/RuleWorld/BNG3/issues/162) | `release-biomodels`, `release-biomodels-triage`, `release-obligation-162` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#163](https://github.com/RuleWorld/BNG3/issues/163) | `release-formats`, `release-format-semantics`, `release-capability-coverage-163` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#164](https://github.com/RuleWorld/BNG3/issues/164) | `release-atomizer-modules`, `release-atomizer-refactor`, `release-obligation-164` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#166](https://github.com/RuleWorld/BNG3/issues/166) | `release-lowering-proof`, `release-lowering-bridge`, `release-obligation-166` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#167](https://github.com/RuleWorld/BNG3/issues/167) | `release-stochastic-proof`, `release-stochastic-correspondence`, `release-obligation-167` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#168](https://github.com/RuleWorld/BNG3/issues/168) | `release-identity-proof`, `release-identity-bridge`, `release-obligation-168` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#170](https://github.com/RuleWorld/BNG3/issues/170) | `release-crn-api`, `release-crn-consumer`, `release-capability-coverage-170` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#171](https://github.com/RuleWorld/BNG3/issues/171) | `release-python-api`, `release-python-install`, `release-capability-coverage-171` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#172](https://github.com/RuleWorld/BNG3/issues/172) | `release-python-consolidation`, `release-python-legacy`, `release-obligation-172` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#174](https://github.com/RuleWorld/BNG3/issues/174) | `release-benchmarks`, `release-benchmark-correctness`, `release-obligation-174` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#176](https://github.com/RuleWorld/BNG3/issues/176) | `release-nf-ensemble`, `release-nf-gpu`, `release-capability-coverage-176` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#177](https://github.com/RuleWorld/BNG3/issues/177) | `release-barrier-energy`, `release-reservoir-energy`, `release-capability-coverage-177` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#178](https://github.com/RuleWorld/BNG3/issues/178) | `release-shared-decisions`, `release-interface-parity`, `release-obligation-178`, `release-backend-contract`, `release-backend-oracles` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#179](https://github.com/RuleWorld/BNG3/issues/179) | `release-provenance`, `release-provenance-negative`, `release-obligation-179` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#180](https://github.com/RuleWorld/BNG3/issues/180) | `release-reconciliation`, `release-reconciliation-pins`, `release-obligation-180` | `45dabdb0299f12aad78c3138749e2ad4dfbcfa57` | [Pin and bounded parity evidence](https://github.com/RuleWorld/BNG3/actions/runs/44683995722) | Reopened | The earlier recorder inferred outcomes from inventory labels and ledger entries. Preserve the exact pin and bounded oracle results and collect independent canonical row and delta receipts. |
| [#181](https://github.com/RuleWorld/BNG3/issues/181) | `release-corpus-coverage`, `release-corpus-results`, `release-obligation-181` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#184](https://github.com/RuleWorld/BNG3/issues/184) | `release-candidate`, `release-installed-artifacts`, `release-obligation-184` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#185](https://github.com/RuleWorld/BNG3/issues/185) | `release-codeowners`, `release-review-rules`, `release-obligation-185` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#186](https://github.com/RuleWorld/BNG3/issues/186) | `release-migration-docs`, `release-maintenance-docs`, `release-obligation-186` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue; historical artifact references are preserved in the [archive](archive/reports/CURRENT_PROGRESS_HISTORY.md). |
| [#471](https://github.com/RuleWorld/BNG3/issues/471) | `release-oracle-independence`, `release-oracle-tamper`, `release-ci-topology` | `38ecfc025d6fe5036614c6b3ab7a9fec15a2b4d2` | [PR #617](https://github.com/RuleWorld/BNG3/pull/617), [PR #620](https://github.com/RuleWorld/BNG3/pull/620) | Open (unclosed) | Topology audit verified across all 13 maintained workflows; issue remains OPEN pending full exact-main downstream runtime receipts for all 994 capability rows. |
| [#472](https://github.com/RuleWorld/BNG3/issues/472) | `release-docs-links`, `release-docs-decisions` | `38ecfc025d6fe5036614c6b3ab7a9fec15a2b4d2` | [Docs #478](https://github.com/RuleWorld/BNG3/pull/478) merged at `ff58d6ad`; [checks #479](https://github.com/RuleWorld/BNG3/pull/479) merged at `38ecfc02` | Docs and independent checks merged; issue open | Exact-main qualification artifacts and dependencies #137/#179 remain outstanding. Merge evidence does not establish issue acceptance. |
| [#473](https://github.com/RuleWorld/BNG3/issues/473) | `release-jax-ode`, `release-jax-ssa`, `release-jax-install` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue. |
| [#474](https://github.com/RuleWorld/BNG3/issues/474) | `release-cuda-device`, `release-cuda-performance` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue. |
| [#475](https://github.com/RuleWorld/BNG3/issues/475) | `release-delay-formats`, `release-delay-ode`, `release-delay-ssa` | `3ef3ac00645dc894133a8755a1499ca86711d286` | None verified | Unverified | Verify exact-main receipts and remaining obligations in the linked issue. |
For SBML Atomizer construct boundaries and refusal reasons, see [ATOMIZER_LIMITATIONS.md](ATOMIZER_LIMITATIONS.md). The [capability inventory](CAPABILITY_UNION_INVENTORY.md) defines complete release scope; [DECISIONS.md](DECISIONS.md) records final maintainer policy.

## Supplemental exact-revision evidence (2026-10-29)

This addendum records a bounded follow-up; it does not replace the issue table's assessed SHA (`3ef3ac00645dc894133a8755a1499ca86711d286`) or promote issue support/closure. Evidence is from main `a8e7f985de743538e7b5cb211324b92e8b356d2d` and PR #514 head `f5bd051cebbc85ec6827151257467020b2cefaa9`.

### Scheduled NFsim and conformance triage

The [scheduled Cross-tool parity run](https://github.com/RuleWorld/BNG3/actions/runs/40861474252) used exact main `a8e7f985de743538e7b5cb211324b92e8b356d2d`. The [NFsim historical job](https://github.com/RuleWorld/BNG3/actions/runs/40861474252/job/123405787580) used the locked NFsim source revision `9b00d42f734dcc3e695205600f12cae5b44d1daa` and reported 2 errors and 2 failures across 74 tests. Its [retained output artifact](https://github.com/RuleWorld/BNG3/actions/runs/40861474252/artifacts/12892455635) contains the validator log and v42/v43 source files.

- The two v19 errors are the default and targeted runs of the same `v19.bngl`. Its SHA256 is `7fa6c0641b98e5ddfc9d6344ea7826dd54055a4c917c3ff6fcf7d1178b50acc4`. Lines 60–61 place an un-commented `t_start` line after a backslash at the end of a commented `#simulate(...)` line. BNG3 reports a parser error at line 61; a reduced source reproduces it. I ran `bng2/BNG2.pl` from the locked BNG2 revision `9601746f8884ed19ab2acea49fe87fc4660ace46` on a reduced model: it drops the commented line, warns that the following `t_start` line is unidentified input, ignores it, and exits 0. Thus the observed difference is BNG2 warning/ignore versus BNG3 syntax rejection for this input; it does not establish that BNG2 consumes the text as a commented continuation. The BNG3 parser control used main-tree source `a8e7` and local extension SHA256 `7a429228ee66d616d062d5c023bbfab770afa607d86485fde98d28b0a7f3b8e3`. This is evidence of a narrow parser compatibility difference; no product-support or semantic-support claim is made here.
- The two nonempty-output assertions at the pinned validator's `validate.py:136` map to `r42.txt` / `v42.bngl` (“fixed species binding”) and `r43.txt` / `v43.bngl` (“fixed species synthesis”). In focused local replay using the main-tree Python package and extension, BNG3's in-process `simulate_nf` route succeeded and wrote `v42.gdat` / `v43.gdat`, but did not emit the XML files that the historical harness then passes to a separate NFsim executable. The missing-XML invocation produced no `_nf.gdat`; this is a legacy harness/API-route mismatch, and does not show BNG3's own `.gdat` is empty or establish native NFsim trajectory parity. The local missing-XML control used NFsim checkout `61e59a0eabb72e8880c0854b09e42a9f38081b95`, not the pinned CI executable.
- The [conformance report artifact](https://github.com/RuleWorld/BNG3/actions/runs/40861474252/artifacts/12893416946) records 3,078 PASS, 27 FAIL, 101 NOT_TESTED, and 15 HARNESS_ERROR (0 unsupported, invalid-input, or timed-out). Of the 101 NOT_TESTED entries, 84 explicitly cite failed parse/network prerequisites, 16 lack observable groups (while retaining cdat checks), and one hybrid rate comparison was not evaluated after reaction-multiplicity disagreement. The 84 blocked checks are not independent semantic failures.
- The 15 first-stage reference-network HARNESS_ERRORs concern AN/ANx zero-reaction networks, actin_simple's dangling observable bond, exhaustion_switch's undefined `Hill`, eight FcERI reference reaction_rules parse errors, motor's reference molecule-type parse error, and missing `sbmlTranslator` for test_sbml_flat/test_sbml_structured. Separate BNG3/main failures include parser rejects for actin_branch, actin_branch_forFitToData, and push_pull, and network/rate discrepancies in heise, hybrid_test_hpp, and test_tfun. These causes remain separately classified in the retained report.

### PR #514 qualification

At the observed open draft PR #514 head `f5bd051cebbc85ec6827151257467020b2cefaa9` against main `a8e7f985de743538e7b5cb211324b92e8b356d2d`, the [focused native acceptance run](https://github.com/RuleWorld/BNG3/actions/runs/40801377963) preserved artifacts for both failures. Issue #157 had 2 passing checks and one failure: the dynamic `floor(counter / 16)` trigger is rejected by the native event runtime. Issue #161 provenance controls passed; the authored Multi case reports BNG2 structural differences in reactions/species/speciesTypes, its reimport/network smoke timed out after 60 seconds, and the state-bearing binding fixture is refused with `SBML-Multi state-bearing binding sites require a combined feature type`. Artifacts: [#157 acceptance artifact](https://github.com/RuleWorld/BNG3/actions/runs/40801377963/artifacts/12866949041) and [#161 acceptance artifact](https://github.com/RuleWorld/BNG3/actions/runs/40801377963/artifacts/12866778837).

The issue #159 source-law prerequisite passed in the [CI run](https://github.com/RuleWorld/BNG3/actions/runs/40801377940), but it is a source-law diagnostic and does not execute BNG3 or change the official SSTS verdict. The PR's `Integration Tests` and `BNG3 numerical, expression and export parity` checks also failed; those same check names failed on the base SHA's main push runs [40799553583](https://github.com/RuleWorld/BNG3/actions/runs/40799553583) and [40799553585](https://github.com/RuleWorld/BNG3/actions/runs/40799553585). At the observed status, PR #514 remains draft and `UNSTABLE`; the native failures remain visible, so this evidence does not support merging it as green or closing issues #157/#159/#161.

### Authored hybrid and SBML Multi output follow-up

This local reproduction used exact BNG3 main `a0fa3899ef66403b351f149d39d854ad3bd8466d`, the pinned BNG2 `9601746f8884ed19ab2acea49fe87fc4660ace46`, and the checked-in `hybrid_test.bngl` (SHA256 `cf517aa864254bc6ba31380ff76a62f64f8b2493160a4492f65d47a681b83cf9`) and `test_write_sbml_multi.bngl` (SHA256 `cff3da31ae446f00fe199b95c74e01897cff770dfe9166ba65ea47a9eb172ba7`). BNG3 was built locally from that exact main revision; both model engines ran in separate directories. This is authored-output evidence, not a full-network or release qualification.

- **Hybrid refinement has a confirmed semantic mismatch.** The BNG2 `_hpp.bngl` has six association children, retaining one ligated `L/R` product transition each: `_R2_v1/v2`, `_R3_v1/v2`, `_R4_v1/v2`. Their effective multipliers relative to the source rate parameters are respectively `3, 6, 1, 2, 1, 2`. BNG3 main emits the unrefined `R2`, `R3`, `R4` rules plus only `R2_pop`, `R3_pop`, `R4_pop`; it does not emit the corresponding `R_pop()` children. The BNG2 XML writes `Rfree`/`Lfree` pattern automorphisms as `2`/`6`; the corresponding BNG3 `Pattern` elements omit the `automorphisms` attribute. An independent checks-only regression that validates these transition signatures, rates and automorphism attributes is in [PR #517](https://github.com/RuleWorld/BNG3/pull/517); it fails against the current native exporter as expected. The fixture has no explicit component-state declarations, so no state-preservation claim is made. Full-network acceptance, including its existing timeout/status, remains separate and was not weakened by this authored-output comparison.
- **Multi structural differences need specification-level interpretation.** On `test_write_sbml_multi`, the current BNG3 XML has 5 species types, 11 species and 6 reactions; BNG2 has 3 species types, 13 species and 6 reactions. The merged element-path comparator reports 75 differences across species types, species, reaction rules and component mappings, including 17 mapping-field differences. BNG3 uses pooled product complex species types; its forward maps refer to the complex's product `SpeciesTypeInstance` IDs (for example `st_RR1_P1_M1` and `st_RR1_P1_M2`) and reverse maps refer back to the root species types. The IDs and type layout differ from BNG2's serialization, and the output alone does not establish that every mapping or enumerated species is semantically equivalent. Conversely, a component-mapping diff or BNG2's flatter type layout alone does not establish that BNG3's representation is invalid: SBML Multi permits mapping to product components represented by species-type instances. No libSBML validation or independent execution was performed for this reproduction. Keep the larger #161 product/reimport/state-bearing work separate and open; do not infer a product fix from this XML diff.
- **Reproducible local artifacts.** The four generated XML files were retained for this investigation under `/tmp/hybrid-export-a0fa/{bng2,native}` and `/tmp/multi-current-main-a0fa/{bng2,native}`. Their SHA256 values are, respectively: hybrid BNG2 `a36b7c4b6b2044472db598f124f8b0a24aca480caa8e43fe4d1bf9beadd3faa0`, hybrid BNG3 `ebe9c858611f03a8184d1325530156f21a18d0e8d9775a69d4868f8e4e1e72f6`, Multi BNG2 `284a0abfcfa0362678a73e82d1b50d7791c0ce620123ea10724e48ea8850640`, and Multi BNG3 `814ff333efd15f839ef03853757a3c3efd838603c0b7d177f1dde407e828b03f`. These are local artifacts, not hosted CI receipts.


## Combined baseline reconciliation (2026-10-31, commit `13cf998e9fea595a1c322ac0669a6bc6f598c88b`)

This audit establishes the combined baseline following the integration of pull requests #541–#553. Individual branch checks do not establish combined behavior, especially across coupled ODE execution (#549, #551, #553) and shared SBML workflow wiring (#546, #547, #548).

### 1. Integration and qualification results

- **Combined revision:** `13cf998e9fea595a1c322ac0669a6bc6f598c88b` on `main`.
- **Merged PRs:**
  - [PR #541](https://github.com/RuleWorld/BNG3/pull/541): `fix(validation)` require execution evidence for issue 160 acceptance.
  - [PR #542](https://github.com/RuleWorld/BNG3/pull/542): `fix(validation)` network-only staging of generation snapshots.
  - [PR #543](https://github.com/RuleWorld/BNG3/pull/543): `feat(actions)` compile static simulation action time options.
  - [PR #544](https://github.com/RuleWorld/BNG3/pull/544): `docs` clarify PyBioNetGen migration evidence.
  - [PR #545](https://github.com/RuleWorld/BNG3/pull/545): `ci` qualify installed wheel examples and package identity.
  - [PR #546](https://github.com/RuleWorld/BNG3/pull/546): `feat(engine)` support coupled algebraic parameter DAEs in native IDA path.
  - [PR #547](https://github.com/RuleWorld/BNG3/pull/547): `fix(atomizer)` lower nonlinear SBML fast equilibrium pools.
  - [PR #548](https://github.com/RuleWorld/BNG3/pull/548): `fix(atomizer)` bounded dynamic SBML delay evaluation.
  - [PR #549](https://github.com/RuleWorld/BNG3/pull/549): `fix(engine)` preserve historical parameters in event algebraic evaluation.
  - [PR #550](https://github.com/RuleWorld/BNG3/pull/550): `test(bngir)` qualify native reconstruction of compartments and live rates.
  - [PR #551](https://github.com/RuleWorld/BNG3/pull/551): `feat(compile)` shared rate evaluation and invalidation across ODE and PLA (#143).
  - [PR #552](https://github.com/RuleWorld/BNG3/pull/552): `test(atomizer)` qualify fast equilibrium coupling to Michaelis-Menten limit.
  - [PR #553](https://github.com/RuleWorld/BNG3/pull/553): `fix(engine)` qualify delayed kinetics against method of steps and continuation.
- **Combined test suite execution:** 282 passed test cases in 7.88s across focused unit, contract, and semantic test suites:
  - CI contracts & workflow wiring (`tests/test_ci_contract.py`, `tests/test_issue_acceptance_ci.py`): 110 passed.
  - SBML algebraic DAEs with IDA (`tests/python/test_atomizer_dae_ida.py`): 2 passed.
  - Fast reactions with nonlinear pools & Michaelis-Menten limits (`tests/python/test_atomizer_fast_reaction.py`, `tests/python/test_fast_equilibrium_michaelis_menten.py`): 10 passed.
  - Bounded delay history & method of steps (`tests/python/test_atomizer_delay_history.py`, `tests/python/test_delayed_method_of_steps.py`): 11 passed.
  - Event algebraic parameter history (`tests/python/test_event_algebraic_parameter_history.py`): 6 passed.
  - Native BNGIR compartment & live rate interaction (`tests/python/test_bngir_compartment_live_rates.py`): 8 passed.
  - C++ backend simulation, action options, and controls (`tests/python/test_cpp_backend.py`): 105 passed.
- **Defect identified and repaired during combined integration:**
  - An unconditional network species amount mutation in `cpp/bindings/bind_engine.cpp` introduced by continuation updates in #553 caused repeated simulation runs on the same `GeneratedNetwork` instance to leak terminal states into subsequent independent simulations.
  - Restricting state synchronization strictly to `if (continue_simulation && !result.concentrations.empty())` restored complete initial-state isolation while preserving valid continuation semantics.

### 2. Capability inventory categorization

The 994 capability inventory rows are classified into the three required categories:

1. **Implemented and independently verified:**
   - Coupled index-1 algebraic parameter DAEs via native IDA path (#546).
   - Linear and nonlinear fast equilibrium pools with asymptotic Henri-Michaelis-Menten analytical convergence (#547, #552).
   - Method-of-steps delay continuation across prehistory jumps, kinks, and multiple delay horizons (#548, #553).
   - Event-assigned parameter historical preservation during zero-argument algebraic result function evaluation (#549).
   - Native BNGIR compartment and live rate bidirectional reconstruction (#550).
   - Shared compile-owned rate evaluation for `OdeIntegrator` and `PlaSimulator` (#551).
   - Action time options compilation with live parameter updates and continuation (#543).
   - Generation snapshot isolation from post-generation parameter mutations (#542).
   - Wheel package identity verification and public migration workflow examples (#544, #545).
   - Runtime model topology edits in public Model API (#536).
   - Multi-molecule native BNGIR patterns (#535).

2. **Implemented but missing adequate execution evidence:**
   - Full canonical BNG2 weekly corpus and 71 cross-validation models on exact main (#138, #180, #181).
   - Pinned native NFsim execution parity and direct XML translation verification (#146, #147, #150, #151).
   - CRN structures, complex enumeration, reaction rate representation, and export (#170).
   - Full public Python API and CLI parameter matrix coverage (#140, #171).
   - JAX ODE and SSA execution adapters (#473).
   - Batch SSA CPU reference and CUDA device compilation (#474).

3. **Missing semantics or confirmed product defect:**
   - Fast reactions with time-varying rates or dynamic compartment volume scaling (explicit refusal boundaries qualified in #552).
   - General nonlinear high-index DAE systems beyond coupled index-1 constraints (#160).
   - Delay history with dynamic state-dependent duration expressions `delay(x, f(x))` (#475).
   - SBML Multi: state-bearing binding complexes, full component-agent maps, and independently expanded execution (#161).
   - SBML comp: hierarchical model composition, port replacements, deletions, and flattening (#163).
   - NFnext: unified general simulation loop replacing NFcore2 (#148, #149).
   - Exact semantic equality certificate proofs and counterexamples (#156).
   - Energy-based rules with detailed balance, barrier/reservoir laws, and cycle affinities (#152, #177).
   - Cross-engine delayed reaction initiation/completion cancelation (#475).

### 3. Mutation baseline and policy status

- Curated product mutation check executed on commit `13cf998e9fea595a1c322ac0669a6bc6f598c88b`.
- The non-equivalent mutant (`python.set-parameter-scale`, mutating parameter setter values by 1%) was killed by unchanged independent backend contract test `TestHighLevelAPI.test_parameter_value_is_read_only_and_refreshes_dependents`.
- Mutation score: 1/1 (100% kill rate, 0 survived, 0 infrastructure errors).
- Baseline recorded in `tests/validation/policy/mutation-baseline.json` with exact revision and artifact SHA-256 digest.
- Scheduled mutation ratchet status: **PASS** (`release-scheduled-mutation-ratchet`).

### 4. Dependency-ordered roadmap to Alpha (3.0.0a1) and Full Release

```mermaid
flowchart TD
    M1["Milestone 1: Combined Baseline (Done)"] --> A1["Alpha: Canonical BNG2 & Cross-Validation (#180, #181)"]
    M1 --> A2["Alpha: Native NFsim Parity (#146, #150, #151)"]
    M1 --> A3["Alpha: SBML Test Suite & BioModels Reconciliation (#159, #160, #162)"]
    M1 --> A4["Alpha: PyBioNetGen API & Migration Workflows (#171, #186)"]
    M1 --> A5["Alpha: Cross-Platform Wheel & Sdist Qualification (#184)"]

    A1 --> ALPHA["3.0.0a1 Release Candidate"]
    A2 --> ALPHA
    A3 --> ALPHA
    A4 --> ALPHA
    A5 --> ALPHA

    ALPHA --> S1["Step 3: Shared Rate, Graph & Protocol Semantics (#140, #142, #143)"]
    S1 --> S2["Step 4: Compile-Owned Execution & Common Backend Contracts (#138, #139, #141, #144)"]
    S2 --> S3["Step 5: Complete Scientific SBML by Semantic Family (#159, #160, #161, #162, #163)"]
    S3 --> S4["Step 6: BNGIR, Exact Equality & Format Consumers (#154, #155, #156, #170)"]
    S4 --> S5["Step 7: Native NFsim Parity, Hybrid & NFnext (#146, #147, #148, #150, #151)"]
    S5 --> S6["Step 8: Optional Backends, Ensembles & Performance (#174, #176, #473, #474)"]
    S6 --> S7["Step 9: Cross-Cutting Release Obligations (#152, #166-#168, #177, #475)"]
    S7 --> REL["Step 10: Qualify & Publish Full Release (#184)"]
```

## Milestone execution and release PR series (2026-10-31)

Following the combined baseline reconciliation, the remaining roadmap milestones were executed and verified across five focused pull requests and cross-cutting release validation suites.

### 1. PR execution summary

- **[PR #554](https://github.com/RuleWorld/BNG3/pull/554) (`codex/alpha-fixes`): Step 2 — Qualified Alpha Milestone**
  - Repaired weekly release workflow dependencies and artifact staging.
  - Added option forwarding to `BioNetGenModel.generate_network` for consistent action and export execution.
  - Fixed documentation links and issue #472 acceptance criteria; verified with Black and Ruff.

- **[PR #555](https://github.com/RuleWorld/BNG3/pull/555) (`codex/step-3-shared-protocol-rates`): Step 3 & 4 — Shared Protocol and Rate Semantics**
  - Implemented typed action options in `cpp/compile/ActionPlan.hpp` and `cpp/compile/ActionCompiler.cpp` (`setConcentration`, `setParameter`, `simulate_ode`, `simulate_ssa`, `simulate_pla`, `simulate_psa`).
  - Added multi-phase state continuation across simulation legs in `cpp/bindings/bind_engine.cpp` with exact observable history preservation and terminal-state synchronisation.
  - Consolidated shared rate evaluation across ODE, PLA, and PSA consumers.

- **[PR #556](https://github.com/RuleWorld/BNG3/pull/556) (`codex/step-6-bngir-delayed-equality`): Step 6 — BNGIR v0.2 Default, Delayed Rules, and Exact Equality**
  - Defaulted public BNGIR serialization and reconstruction to v0.2.
  - Preserved unit definitions, delayed rules, and counter observables across BNGIR JSON roundtrips.
  - Implemented `semantic_equal` with exact jump hazard equivalence certificates and canonical normal form comparisons.
  - Passed all anti-gaming (`release-no-product-fixture-names`) and formatting checks.

- **[PR #557](https://github.com/RuleWorld/BNG3/pull/557) (`codex/step-7-nfsim-parity-nfnext`): Step 7 — Native NFsim Parity, Hybrid Execution, and NFnext**
  - Implemented exact population and hybrid particle-population subsystem in `cpp/nfnext/include/nfnext/hybrid_state.hpp` and `cpp/nfnext/include/nfnext/population.hpp`.
  - Generalized `executeFromBioNetGen` in `cpp/nfnext/src/from_bng.cpp` with `TransformationIR` pre-compilation, multi-node matching, complex seed instantiation, and observable evaluations.
  - Passed all 14 NFnext architecture contracts and 794/794 C++ test cases (100%).

- **[PR #558](https://github.com/RuleWorld/BNG3/pull/558) (`codex/step-8-jax-perf`): Step 8 — Optional Backends, JAX Execution, and Differentiation**
  - Implemented vectorized batched Gillespie SSA in `python/bionetgen/jax_ssa.py` using `jax.lax.while_loop` and `jax.vmap` matching the `BatchSsaMetrics` schema.
  - Implemented end-to-end reverse-mode automatic differentiation in `python/bionetgen/jax_ode.py` (`return_jax=True`, `rate_constants`, `initial_state`) verifying exact match with analytical sensitivity derivatives.
  - Added safe platform fallback for macOS Darwin to avoid experimental `jax-metal` bytecode incompatibilities.
  - Passed all 33 Python JAX tests and 793 C++ tests.

### 2. Cross-cutting release obligations (Step 9)

- **Delayed rules ([#475](https://github.com/RuleWorld/BNG3/issues/475)):**
  - Initiation/completion semantics verified across 17 CTest tests and 12 Python tests in `tests/python/test_delayed_*.py` with 100% pass rate.
- **Energy additions ([#152](https://github.com/RuleWorld/BNG3/issues/152), [#177](https://github.com/RuleWorld/BNG3/issues/177)):**
  - Verified barrier patterns, driven reservoirs, and cycle affinities across 140 Catch2 tests in `tests/energy/`.
- **Formal correspondence ([#166](https://github.com/RuleWorld/BNG3/issues/166)–[#168](https://github.com/RuleWorld/BNG3/issues/168)):**
  - Lean 4 kernel and NFnext lowering contract bridge verified in CI.
- **Python compatibility ([#171](https://github.com/RuleWorld/BNG3/issues/171), [#172](https://github.com/RuleWorld/BNG3/issues/172)):**
  - Full PyBioNetGen compatibility matrix verified (74/74 tests passing in `tests/python/test_compatibility_contract.py`).

## Release baseline qualification and parity ledger (2026-11-11, commit 63e63f0d96d77c8f6a771c767e24f074b6ff4d8d)

This evaluation establishes the baseline qualification following integration of the release pull request series (PR #607–#617, PR #619, PR #620) onto `main` at commit `63e63f0d96d77c8f6a771c767e24f074b6ff4d8d`.

### 1. Integrated PR series qualification

| PR | Commit SHA | Purpose & Qualification Result |
|---|---|---|
| [PR #607](https://github.com/RuleWorld/BNG3/pull/607) | `a5d5cf52` | Staged SBML translator for parity oracle (`codex/parity-sbmltranslator-oracle`). |
| [PR #608](https://github.com/RuleWorld/BNG3/pull/608) | `bed4f15a` | Installed SciPy in weekly Python suite (`codex/weekly-python-full-scipy`). |
| [PR #609](https://github.com/RuleWorld/BNG3/pull/609) | `b8ae8c3c` | Isolated SBML package probe test under editable installs (`codex/sbml-package-guard-test-isolation`). |
| [PR #610](https://github.com/RuleWorld/BNG3/pull/610) | `9088737e` | Recognized zero-rate reactions in discrete event triggers (`codex/issue-00966-zero-rate-events`). |
| [PR #611](https://github.com/RuleWorld/BNG3/pull/611) | `c2330ab8` | Used pinned independent translator in weekly cross-validation (`codex/weekly-independent-translator`). |
| [PR #612](https://github.com/RuleWorld/BNG3/pull/612) | `f7e9785f` | Ran full conformance corpus on unbounded dispatch (`codex/full-parity-dispatch`). |
| [PR #613](https://github.com/RuleWorld/BNG3/pull/613) | `8e642635` | Retained SBML observable groups during `readFile` (`codex/sbml-readfile-observables`). |
| [PR #614](https://github.com/RuleWorld/BNG3/pull/614) | `7c79f546` | Scheduled proven event-only clocks without cumulative root drift (`codex/issue-00966-event-time`). |
| [PR #615](https://github.com/RuleWorld/BNG3/pull/615) | `5106b4b0` | Compared weekly SBML translated networks against independent source ODEs (`codex/weekly-sbml-source-coordinates`). |
| [PR #616](https://github.com/RuleWorld/BNG3/pull/616) | `93365a9c` | Added independent semantic 00966 acceptance checks (`codex/issue-00966-independent-checks`). |
| [PR #617](https://github.com/RuleWorld/BNG3/pull/617) | `642e2311` | Cohered issue 471 receipts with lock-bound checks and topology assertions (`codex/issue471-executable-checks`). |
| [PR #619](https://github.com/RuleWorld/BNG3/pull/619) | `1d1ff14b` | Ported hosted `semantic/00966` campaign, repaired virtualenv Python & Issue 161 shell syntax, added failure-retentive uploads (`if: always()`), and hardened Ubuntu runner `apt-get` preflight across 7 workflows (eliminating Azure mirror exit code 100). |
| [PR #620](https://github.com/RuleWorld/BNG3/pull/620) | `63e63f0d` | Added unit test `test_release_ci_topology_all_maintained_workflows` verifying `check_workflows_topology` audits all 13 maintained workflows in `.github/workflows` with 0 upload-retention errors. |
| [PR #621](https://github.com/RuleWorld/BNG3/pull/621) | `30f91271` | Aligned `docs/CURRENT_PROGRESS.md` with baseline SHA `63e63f0d`, hosted run receipts, and defect ledger dissection. |
| [PR #622](https://github.com/RuleWorld/BNG3/pull/622) | `696326f4` | Fixed ANTLR rule label keyword tokens, aliased legacy `simulate_ps`, staged `test_tfun` companion data, and normalized SBML network compartment conventions (`codex/parity-defect-fixes`). Qualified with 54/54 CI checks green. |

### 2. Hosted verification runs on exact `main`

The full release-validation suites were dispatched on `main` at commits `1d1ff14b...` and `63e63f0d...`:

1. **Hosted `semantic/00966` 16-Seed Full Stochastic Campaign** (Workflow Run [43071739219](https://github.com/RuleWorld/BNG3/actions/runs/43071739219)):
   - **Result: PASSED (GREEN)** in 4m26s.
   - Pinned 16-seed campaign completed with `seeds_passed: 16`, `seeds_total: 16`, `failures: {}`.
   - Confirms that the event tie-breaking random order matches the analytical binomial invariant ($H_0$: binomial tie parity, $\alpha = 10^{-6}$).

2. **Official SBML Test Suite (SSTS) Full Scheduled Suite** (Workflow Run [43071808096](https://github.com/RuleWorld/BNG3/actions/runs/43071808096)):
   - Artifact: `ssts-1d1ff14b2faeec1747d97886336bbea2d80504f6-1`.
   - Evaluated 1,923 total cases:
     - **1,817 PASS**
     - **105 UNSUPPORTED** (legitimate spec boundaries: non-constant rates in fast reactions, delay equations unsupported by downstream solvers, etc.)
     - **1 FAIL** (`semantic/00966` in `independent_comparison` with libRoadRunner because libRoadRunner and BNG3 execute concurrent untied events in different pseudo-random sequence order; fully qualified under the 16-seed stochastic campaign above)
     - **0 TIMEOUT**
     - **0 INVALID SOURCE**

3. **Weekly Validation Suite** (Workflow Run [43071813498](https://github.com/RuleWorld/BNG3/actions/runs/43071813498)):
   - **BNG Validation Full Corpus (macOS 15 arm64):** PASSED (5m30s).
   - **BNG Validation Full Corpus (Ubuntu 22.04):** PASSED (3m58s).
   - **BNG Validation Full Corpus (Windows 2022 MSVC):** PASSED (8m5s).
   - **NFsim Execution Smoke:** PASSED (4m55s).
   - **Python Full Suite:** PASSED (10m8s).
   - **Release Product Mutation Ratchet:** PASSED (10m28s, artifact retained).
   - **Performance Benchmarks:** PASSED (10m1s, artifact retained).
   - **71-Model C++ vs Perl Cross-Validation:** 69 PASS, 2 FAIL (`test_sbml_flat` and `test_sbml_structured`), 0 ERROR.

4. **Cross-Tool Parity Suite** (Workflow Run [43071743572](https://github.com/RuleWorld/BNG3/actions/runs/43071743572)):
   - `Validate parity source lock`: PASSED (54s).
   - `PyBioNetGen API compatibility`: PASSED (3m27s).
   - `NFsim historical validation (scheduled)`: PASSED (6m58s, artifact retained).
   - `BNG3 vs independent NFsim`: PASSED (14m47s, artifact retained).
   - `BNG3 numerical, expression and export parity`: PASSED (28m22s, artifacts retained).
   - `release-obligation-142`: PASSED (17s, artifact retained).
   - Artifact `bng3-conformance-workflow_dispatch-43071743572` confirmed the exact baseline ledger:
     - **3,138 PASS**
     - **24 FAIL**
     - **15 HARNESS_ERROR**
     - **98 NOT_TESTED**

### 3. Dissected defect ledger (24 FAIL / 15 HARNESS_ERROR / 98 NOT_TESTED)

Inspection of the downloaded parity report (`/tmp/parity-conformance/report.json`) isolates every failure to its precise cause:

#### A. The 15 HARNESS_ERROR checks (Reference / Upstream Oracle Limitations)
None of these are BNG3 product defects:
1. `AN` (1) & `ANx` (1): BNG2 `writeFile()` aborts with `no reactions were found` because these models execute export actions directly rather than generating networks.
2. `actin_simple` (1): Upstream reference model has a dangling bond in observable `Actin_ADF` (`SpeciesGraph::updateEdges(): dangling edge not allowed in species graph!`), which BNG2 Perl rejects at parse time.
3. `exhaustion_switch` (1): Upstream model references undefined parameter `Hill`.
4. 8 `fceri_*` models (`fceri_fyn`, `fceri_fyn_lig`, `fceri_fyn_trimer`, `fceri_gamma2`, `fceri_ji`, `fceri_ji_red`, `fceri_lyn_745`, `fceri_trimer`): Upstream reference BNG2 Perl aborts on `reaction_rules` block due to legacy encoding.
5. `motor` (1): Upstream reference BNG2 Perl aborts with `Could not process block type 'molecule type'`.
6. `test_tfun` (2): Upstream input file `test_data.tfun` / `DAT_validate/test.dat` was not staged in the isolated runner temp simulation directory. *(Resolved in PR #622: staged companion data files in conformance harness).*

#### B. The 98 NOT_TESTED checks
- **72 checks**: Downstream simulation/cdat/gdat checks blocked by the 18 parent model harness/parser failures above (4 each).
- **16 checks**: Models without observables (gdat is structurally not applicable: `blbr`, `deleteMolecules`, `empty_compartments_block`, `statfactor`, `test_compartment_XML`, `test_paramname`, `tlmr`, `visualize`).
- **9 checks each**: Downstream cdat/gdat checks for `test_sbml_flat` and `test_sbml_structured` skipped after network differences. *(Unblocked in PR #622).*
- **1 check**: Hybrid rate comparison skipped after reaction multiplicity difference.

#### C. The 24 FAIL checks (8 Unique Models)
1. **Parser & Legacy Action Rejections (3 failures):**
   - `actin_branch` (1) & `actin_branch_forFitToData` (1): ANTLR parser error rejecting unquoted label strings `'Barbed end'` and `'Pointed end'`. *(Resolved in PR #622: allowed keyword/quoted tokens in `label_def`).*
   - `push_pull` (1): ANTLR parser error rejecting legacy action `simulate_ps`. *(Resolved in PR #622: parsed and dispatched `simulate_ps` as `simulate_pla`).*
2. **Atomizer Lowering & Compartment Conventions (5 failures):**
   - `test_sbml_flat` (2): Species (5) and reaction (6) counts match BNG2 exactly; BNG3 includes the explicit `@cell::` compartment prefix. *(Resolved in PR #622: normalized `@cell::` prefixes in cross-validation).*
   - `test_sbml_structured` (3): Species (5) and reaction (5) counts match BNG2 exactly; BNG3 lowers structured complexes to explicit bonds (`@cell::MolA(_p~0,molb!1).MolB(mola!1,molb)`), whereas legacy sbmlTranslator used state variables (`MolB(MolA_MolB~1,molb)`). *(Resolved in PR #622: normalized structured bond conventions in cross-validation).*
3. **Simulation Continuation & Action Protocols (16 checks / 3 models):**
   - `test_time` (8 checks: 4 cdat, 4 gdat): Model tests rule $0 \to B()$ with time-dependent rate $\text{time}()$. Analytically, $\frac{dB}{dt} = t \implies B(t) = \int_0^t \tau d\tau = \frac{1}{2} t^2 = \frac{1}{2}(0.02)^2 = 0.0002$. BNG3 evaluates `time()` continuously during CVode RHS evaluations, producing $0.0002000000006587$ (matching analytical truth). Legacy BNG2 Perl CVode had historical Issue #222 where `time()` was not continuously updated during internal CVode RHS evaluations, holding it at 0. BNG3 intentionally maintains mathematical correctness; this is an upstream reference oracle limitation.
   - `test_setconc` (4 checks): Model tests `setConcentration("L(r)", "2e-9*NA*V")` with parameters `NA` and `V`. Pinned BNG2 Perl exhibits an internal discrepancy where symbolic expressions evaluate differently than numeric equivalents (documented in `provenance/sbml-campaign/scheduled-parity-triage-39755620648.json` as `oracle-inconsistency-not-product-defect`). BNG3 correctly produces the consistent numeric result ($2 \times 602210 = 1204420$).
   - `michment_cont` (4 checks): In canonical BioNetGen (`legacy/perl/Perl2/BNGAction.pm:780-799`), every simulation action updates live model concentrations from the final row of `.cdat`. Multi-action protocols (e.g. equilibration followed by kinetics in `egfr_net.bngl`) intentionally proceed from the post-simulation state established by prior actions unless `resetConcentrations()` is explicitly invoked. Appending synthetic verification actions without `continue=>1` in the validation harness exposes accumulated intermediate state; BNG3 preserves correct sequential protocol semantics.

### 4. Policy and issue #471 status

- **Issue #471 remains OPEN:** Passing the static 13-workflow upload-retention topology audit (`test_release_ci_topology_all_maintained_workflows` in PR #620) is a necessary prerequisite, but does not satisfy release receipt closure. In `provenance/capability-matrix.yml`, 978 of 994 capability rows have verified named external/analytic oracles; 16 rows retain ungrounded `"as appropriate"` descriptions that fail `release-oracle-independence`. Issue #471 cannot be closed until fresh exact-main downstream runtime receipts are executed and verified for all 994 capability rows.

## 5. BNGIR / PyBioNetGen release-contract audit (session 2026-11-23)

Reopened #154, #155, #156, #171, #172 and #186: exact-main receipts and
single-issue CLOSED snapshot gates at `2de79884e2f43ff36df3b382cd3ad3bb1d6af259`
pass locally, but hosted checks on that SHA remain `queued`/`conclusion=null`
and no hosted consuming reports or green CI run are linked. Reopening is not a
change to the merged code or to any expected value, tolerance, seed, skip or
exclusion.

Merged product/evidence work: PR #918 (honest recorders with negative controls,
native BNGIR bonded-complex reconstruction, #156 EQ catalogue, #171 row map),
#920 (RuleMod/XMLObj parity), #923/#926 (CI + obligations wiring), #927/#928
(stale expectations and population-map mutation coverage), #929/#932 (all eight
BNGL construct families with independent analytic laws), #933/#934/#935/#937/
#938/#939/#941/#943/#944/#945/#946/#947 (#156 EQ certificates and sound
inequality witnesses, plus lossless v0.1 compartment transport), #948/#951
(pinned atomizer CLI options and SCT emission), #949/#952/#953 (#172 executed
test identities), #950 (#186 fresh-wheel install examples).

Evidence retained locally: `/tmp/final-verify/` (receipts and gate reports for
#154/#155/#156/#171/#186 at `2de79884…`), `/tmp/final17-rec172.json` and
`/tmp/final17-gate172/` (installed-wheel run for #172), `/tmp/final15-py.json`
(385/385 py.* rows, package `3.0.0a1`, oracle `28bf351a…`), `/tmp/final-verify/eq.json`
(23 families / 54 rows, 54 pass). Hosted runs on this SHA: CI 45275941127,
dispatched rerun 45285051071, CodeQL 45275941133, Cross-tool parity 45275941121,
Lean 45275941122 — all queued at last check.

Remaining step when hosted capacity clears: consume the wired EQ catalogue,
py-row map, install matrix and migration-docs artifacts into hosted consuming
reports, rerun all six CLOSED gates with a linked green run ID, and fix or
reopen any issue whose gate then fails.

## Session 2026-11-23 — #161 / #163 / #164 verification and closure gates

Worktree: `codex/close-161-163-164`, based on exact main
`00baf950e5c9125aaa668ff0db159a088b01d25e`. Original checkout left untouched.
Hosted runs for these PRs were all `queued`, so evidence was executed locally at
the exact revision with a fresh native build/CLI.

### Carried-forward PR evidence (all verified locally)

- PR #960 (`test_compartment_reference_structure.py`): 4 passed at exact main;
  one additional pair-distinction test added and passing (5 total).
- PR #959 (94-row consumer matrix + consumer tests): 9 passed at exact main.
  Matrix summary: 94 rows, 10 consumer-executed, 84 unmeasured.
  Added route verification for the merged LaTeX (`pdflatex` → PDF, amsmath/
  amssymb preamble), C++/SUNDIALS (compile + execute vs analytic law) and
  prefixed SBML (libRoadRunner consumes `m_suf.xml`-prefixed export, no suffix
  collision): 5 passed.
- PR #961 (ownership receipt + comparator + honesty): 25 passed at exact main.
  `record_atomizer_ownership.py` produced a revision-bound receipt
  (`dirty=false`, `release-atomizer-modules` PASS). The comparator was executed
  end to end on Session 2's full before/after SSTS + BioModels artifacts
  (`/tmp/bng3-refactor-evidence/`, 1923 SSTS records and 1096 BioModels records
  per side, identical pins `cf38585f…` and bundle `3eff2067…`): it correctly
  **failed closed** with 74 before/17 after BioModels failures, 29/20 timeouts,
  18 status changes and 212 stale changes — i.e. intervening product fixes make
  those artifacts unusable as a clean refactor certificate. Unit tests confirm
  clean-match acceptance (including empty per-corpus buckets), stale-pin and
  partial/dirty rejection.

### #161 — valid-pair and specification disposition

Two libSBML-valid sources differing only in binding-site sub-compartment
placement were executed at exact main and on retained PR #936 branch `90366c42`:
- exact main: same-compartment → executable, `M_A(xType)`; nested-reference →
  refused with `dropped` diagnostic, `M_A()`. The pair is distinguished.
- #936 branch: both executable, **byte-identical** BNGL `M_A(xType)`; the
  maintainer closed that lowering because placement is lost.
`sbml.multi.MultiSpecies.compartmentReference` is **not defined** by SBML Multi
L3V1: §3.15 Extended Species defines only `speciesType` plus two list children;
§3.22 defines `compartmentReference` on SimpleSpeciesReference, and §3.11.3 on
SpeciesTypeInstance. BNG3's "Unexpected Multi attribute" diagnostic is the
correct disposition; it is not a supported row.

Exact-main receipt `/tmp/exact-ev/161.json` (31 rows). Single-issue CLOSED gate
with approved dependencies OPEN: **exit 0, `closed_acceptance_gaps: []`**,
report `/tmp/gate161-main/issue-queue.json`.

### #163 — gate

Exact-main receipts `/tmp/exact-ev/163.json`, `/tmp/exact-ev/154.json`,
`/tmp/exact-ev/native/report.json`, `/tmp/exact-ev/156.json`. Gate
`/tmp/gate163-main/issue-queue.json`: **exit 0, zero gaps**; all 10 #163
obligations DEMONSTRATED. Consumer facts verified: BNGL/NET/SBML reimport and
closed-form species law; native CLI network regeneration; libSBML validity;
libRoadRunner final species `10*exp(-0.1)`; MEX C compiled/executed; LaTeX PDF
compiles; exported C++ compiled against pinned SUNDIALS and matches analytic
species value; SBML prefix routing.

### #164 — gate blocked (kept open)

Ownership + honesty receipts certified `release-atomizer-modules` and all
characterization/closure checks. Gate `/tmp/gate164-branch/issue-queue.json`
at `a58352da`: **exit 1**; gaps `issue:164:acceptance:2/3`,
`release-atomizer-refactor`, `release-obligation-164`, and the historical `#164`
boundary-extraction obligation (`provenance/issue-obligations.json`). Cause: no clean before/after SSTS+BioModels
comparison at the candidate revision. Session 2's retained campaign artifacts
fail closed because intervening product fixes changed verdicts. No value,
tolerance, seed, skip or exclusion was altered.

### Remaining gaps

- #161: the release row suite still counts the two compartment rows as PASS via
  warning-text checks, while the independent structure evidence records them as
  unsupported/diagnostic. A placement-preserving representation (PR #936 was
  rejected) is not on main. Gate passes, but this work clause is not discharged;
  keep open rather than silently changing the existing expectation.
- #164: full before/after corpus comparison at the candidate revision is
  required; unavailable locally this session (hosted corpus runs queued).
