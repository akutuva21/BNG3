"""Regression tests for Loop 3 audit fixes in NFnext CPU and GPU graph backends.

Covers:
- GPU Graph Kernel: L3-06-01, L3-06-02, L3-06-03, L3-06-04, L3-06-05
- NFnext CPU Graph/Symmetry/Compartments/Populations/Observables:
  L3-06-06, L3-06-07, L3-06-08, L3-06-09, L3-06-11, L3-06-12,
  L3-01-03, L3-01-04, L3-01-07
- NFnext Energy & Thermodynamics: L3-06-10, L3-08-02, L3-08-03, L3-08-06, L3-08-07
- NFnext Duplicate-Site Performance: L3-10-07
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import bionetgen
import bionetgen._bionetgen_cpp as cpp


def _usable_gpu_backend() -> str | None:
    for entry in bionetgen.gpu_backend_capabilities():
        if entry.get("available") and "nfnext_graph_corpus" in entry.get(
            "implemented_routes", []
        ):
            return str(entry["name"])
    return None


def _run_ode_final(source: str, obs_names: list[str], t_end: float) -> dict[str, float]:
    model = bionetgen.BioNetGenModel(cpp.parse_string(source))
    res = model.simulate(
        method="ode", t_start=0.0, t_end=t_end, n_steps=40, rtol=1e-9, atol=1e-12
    )
    return {name: float(res.observables[name][-1]) for name in obs_names}


def _run_cpu_ensemble(
    source: str,
    obs_names: list[str],
    t_end: float,
    n_runs: int = 32,
    seed_base: int = 7000,
    max_events: int = 500000,
) -> dict[str, tuple[float, float]]:
    model = cpp.parse_string(source)
    samples: dict[str, list[float]] = {name: [] for name in obs_names}
    for i in range(n_runs):
        res = cpp.simulate_nfnext(
            model, [0.0, t_end], seed=seed_base + i, max_events=max_events
        )
        for name in obs_names:
            samples[name].append(float(res["observables"][name][-1]))
    out: dict[str, tuple[float, float]] = {}
    for name, vals in samples.items():
        arr = np.asarray(vals, dtype=float)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        out[name] = (mean, se)
    return out


def _run_gpu_ensemble(
    source: str,
    obs_names: list[str],
    t_end: float,
    backend: str,
    batch_size: int = 256,
    seed: int = 7001,
) -> dict[str, tuple[float, float]]:
    model = cpp.parse_string(source)
    res = cpp.simulate_nfnext_gpu(
        model,
        sample_times=[0.0, t_end],
        batch_size=batch_size,
        seed=seed,
        mode="graph",
        backend=backend,
    )
    out: dict[str, tuple[float, float]] = {}
    for name in obs_names:
        arr = np.asarray(res["observables"][name], dtype=float)[:, -1]
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        out[name] = (mean, se)
    return out


def _assert_close(
    mean: float, se: float, expected: float, z_max: float = 4.5, min_tol: float = 1.0
) -> None:
    tol = max(z_max * se, min_tol)
    assert (
        abs(mean - expected) <= tol
    ), f"mean={mean:.4f} (se={se:.4f}) disagrees with expected={expected:.4f} (tol={tol:.4f})"


def test_l3_06_01_gpu_multibond_star_observable():
    """L3-06-01: 3-node multi-bond star observable must not OOB or undercount on GPU."""
    src = """begin model
begin molecule types
  A(a,b,c,d)
  B(x,y)
end molecule types
begin seed species
  A(a!1,b!2,c!3,d!4).B(x!1,y!2).B(x!3,y!4) 10
end seed species
begin observables
  Molecules Tri A(a!1,b!2,c!3,d!4).B(x!1,y!2).B(x!3,y!4)
  Species TriSp A(a!1,b!2,c!3,d!4).B(x!1,y!2).B(x!3,y!4)
end observables
begin reaction rules
  A(a,b,c,d) -> A(a,b,c,d) 0
end reaction rules
end model"""
    model = cpp.parse_string(src)
    cpu = cpp.simulate_nfnext(model, [0.0, 1.0], seed=11)["observables"]
    assert float(cpu["Tri"][-1]) == 10.0
    assert float(cpu["TriSp"][-1]) == 10.0

    backend = _usable_gpu_backend()
    if backend is not None:
        gpu = _run_gpu_ensemble(src, ["Tri", "TriSp"], 1.0, backend, batch_size=16)
        assert gpu["Tri"][0] == 10.0
        assert gpu["TriSp"][0] == 10.0


def test_l3_06_02_gpu_symmetric_duplicate_site_no_double_division():
    """L3-06-02: Deduplicated symmetric duplicate-site rules must not be divided twice on GPU."""
    src = """begin model
begin molecule types
  A(b~0~1,b~0~1)
  C(b,b)
  D(b~0~1,b~0~1)
  E(x)
end molecule types
begin seed species
  A(b~0,b~0) 100
  C(b,b) 100
  D(b~0,b~0) 100
  E(x) 10
end seed species
begin observables
  Species A00 A(b~0,b~0)
  Species Cfree C(b,b)
  Species D00 D(b~0,b~0)
end observables
begin reaction rules
  A(b~0,b~0) -> A(b~1,b~1) 1.0
  C(b,b) -> C(b!1,b!1) 1.0
  D(b~0,b~0) + E(x) -> D(b~1,b~1) + E(x) 0.05
end reaction rules
end model"""
    ode = _run_ode_final(src, ["A00", "Cfree", "D00"], 1.0)
    cpu = _run_cpu_ensemble(
        src, ["A00", "Cfree", "D00"], 1.0, n_runs=40, seed_base=7100
    )
    for k in ("A00", "Cfree", "D00"):
        _assert_close(cpu[k][0], cpu[k][1], ode[k], min_tol=2.0)

    backend = _usable_gpu_backend()
    if backend is not None:
        gpu = _run_gpu_ensemble(
            src, ["A00", "Cfree", "D00"], 1.0, backend, batch_size=300, seed=7101
        )
        for k in ("A00", "Cfree", "D00"):
            _assert_close(gpu[k][0], gpu[k][1], ode[k], min_tol=1.5)


def test_l3_06_03_gpu_destroy_complex_deduplication():
    """L3-06-03: Whole-complex destruction on GPU must fire once per complex, not N times."""
    src = """begin model
begin molecule types
  A(b)
  X(b,b)
  Y(a)
end molecule types
begin seed species
  A(b!1).A(b!1) 100
  X(b!1,b!2).Y(a!1).Y(a!2) 100
end seed species
begin observables
  Species Dimer A(b!1).A(b!1)
  Species Trimer X(b!1,b!2).Y(a!1).Y(a!2)
end observables
begin reaction rules
  A() -> 0 1.0
  X(b!1).Y(a!1) -> 0 1.0
end reaction rules
end model"""
    expected = 100.0 * math.exp(-1.0)
    cpu = _run_cpu_ensemble(src, ["Dimer", "Trimer"], 1.0, n_runs=40, seed_base=7200)
    for k in ("Dimer", "Trimer"):
        _assert_close(cpu[k][0], cpu[k][1], expected, min_tol=2.0)

    backend = _usable_gpu_backend()
    if backend is not None:
        gpu = _run_gpu_ensemble(
            src, ["Dimer", "Trimer"], 1.0, backend, batch_size=300, seed=7201
        )
        for k in ("Dimer", "Trimer"):
            _assert_close(gpu[k][0], gpu[k][1], expected, min_tol=1.5)


def test_l3_06_04_gpu_constant_seed_protection():
    """L3-06-04: GPU must fail closed when state-change or unbinding produces a constant ($) seed."""
    src_state = """begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  $A(s~0) 10
  A(s~1) 50
end seed species
begin observables
  Molecules A0 A(s~0)
end observables
begin reaction rules
  A(s~1) -> A(s~0) 1.0
end reaction rules
end model"""
    src_unbind = """begin model
begin molecule types
  X(b)
  Y(a)
end molecule types
begin seed species
  $X(b) 10
  X(b!1).Y(a!1) 50
end seed species
begin observables
  Molecules FreeX X(b)
end observables
begin reaction rules
  X(b!1).Y(a!1) -> X(b) + Y(a) 1.0
end reaction rules
end model"""
    # CPU must preserve exact invariance.
    assert (
        float(
            cpp.simulate_nfnext(cpp.parse_string(src_state), [0.0, 2.0], seed=1)[
                "observables"
            ]["A0"][-1]
        )
        == 10.0
    )
    assert (
        float(
            cpp.simulate_nfnext(cpp.parse_string(src_unbind), [0.0, 2.0], seed=2)[
                "observables"
            ]["FreeX"][-1]
        )
        == 10.0
    )

    backend = _usable_gpu_backend()
    if backend is not None:
        for src in (src_state, src_unbind):
            with pytest.raises(RuntimeError):
                cpp.simulate_nfnext_gpu(
                    cpp.parse_string(src),
                    sample_times=[0.0, 2.0],
                    batch_size=8,
                    seed=3,
                    mode="graph",
                    backend=backend,
                )


def test_l3_06_05_and_l3_01_07_wildcard_any_bond_duplicate_sites():
    """L3-06-05 & L3-01-07: Wildcard !? on stateless and stateful duplicate sites preserves multiplicity."""
    src_stateless = """begin model
begin parameters
  k 0.002
end parameters
begin molecule types
  A(b,b,b)
  X()
  Y()
end molecule types
begin seed species
  A(b,b,b) 100
  X() 200
  Y() 0
end seed species
begin observables
  Molecules M1 A(b!?)
  Molecules M2 A(b!?,b!?)
  Molecules Y_tot Y()
end observables
begin functions
  f_rate() = k * M2
end functions
begin reaction rules
  X() -> Y() f_rate()
end reaction rules
end model"""
    exact_y = 200.0 * (1.0 - math.exp(-0.002 * 600.0 * 1.0))
    cpu = _run_cpu_ensemble(
        src_stateless, ["M1", "M2", "Y_tot"], 1.0, n_runs=30, seed_base=7300
    )
    assert cpu["M1"][0] == 300.0
    assert cpu["M2"][0] == 600.0
    _assert_close(cpu["Y_tot"][0], cpu["Y_tot"][1], exact_y, min_tol=2.5)

    backend = _usable_gpu_backend()
    if backend is not None:
        gpu = _run_gpu_ensemble(
            src_stateless,
            ["M1", "M2", "Y_tot"],
            1.0,
            backend,
            batch_size=200,
            seed=7301,
        )
        assert gpu["M1"][0] == 300.0
        assert gpu["M2"][0] == 600.0
        _assert_close(gpu["Y_tot"][0], gpu["Y_tot"][1], exact_y, min_tol=2.0)

    # Stateful duplicate sites with !? must also preserve multiplicity on CPU & GPU.
    src_stateful = """begin model
begin molecule types
  S(p~0~1,p~0~1)
end molecule types
begin seed species
  S(p~0,p~1) 15
end seed species
begin observables
  Molecules S1 S(p~?!?)
  Molecules S2 S(p~?!?,p~?!?)
end observables
begin reaction rules
  S(p~0,p~1) -> S(p~0,p~1) 0
end reaction rules
end model"""
    res_sf = cpp.simulate_nfnext(cpp.parse_string(src_stateful), [0.0, 1.0], seed=5)[
        "observables"
    ]
    assert float(res_sf["S1"][-1]) == 30.0
    assert float(res_sf["S2"][-1]) == 30.0
    if backend is not None:
        gpu_sf = _run_gpu_ensemble(
            src_stateful, ["S1", "S2"], 1.0, backend, batch_size=8, seed=6
        )
        assert gpu_sf["S1"][0] == 30.0
        assert gpu_sf["S2"][0] == 30.0


def test_l3_06_06_transport_with_unbinding_post_reaction_check():
    """L3-06-06: Transport combined with unbinding must check post-reaction connectivity."""
    src = """begin model
begin compartments
  EC 3 10
  PM 2 1 EC
  CP 3 10 PM
end compartments
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b!1)@EC.B(a!1)@EC 50
end seed species
begin observables
  Molecules AB_EC A(b!1)@EC.B(a!1)@EC
  Molecules A_CP A(b)@CP
  Molecules B_EC B(a)@EC
end observables
begin reaction rules
  A(b!1)@EC.B(a!1)@EC -> A(b)@CP + B(a)@EC 1.0
end reaction rules
end model"""
    ode = _run_ode_final(src, ["AB_EC", "A_CP", "B_EC"], 2.0)
    cpu = _run_cpu_ensemble(
        src, ["AB_EC", "A_CP", "B_EC"], 2.0, n_runs=40, seed_base=7400
    )
    for k in ("AB_EC", "A_CP", "B_EC"):
        _assert_close(cpu[k][0], cpu[k][1], ode[k], min_tol=2.0)


def test_l3_06_07_surface_endocytosis_and_exocytosis():
    """L3-06-07: Prefix and MoveConnected surface-to-surface endocytosis remaps EC->EN, CP->CP."""
    template = """begin model
begin compartments
  EC 3 100
  PM 2 10 EC
  CP 3 100 PM
  EM 2 5 CP
  EN 3 10 EM
end compartments
begin molecule types
  L(r)
  R(l,a)
  A(r)
end molecule types
begin seed species
  @PM:L(r!1)@EC.R(l!1,a!2)@PM.A(r!2)@CP 50
end seed species
begin observables
  Molecules R_EM R()@EM
  Molecules L_EN L()@EN
  Molecules A_CP A()@CP
  Molecules Illegal L(r!1)@EC.R(l!1)@EM
end observables
begin reaction rules
  {rule}
end reaction rules
end model"""
    ode = _run_ode_final(
        template.format(rule="@PM:R() -> @EM:R() 1.0 MoveConnected"),
        ["R_EM", "L_EN", "A_CP", "Illegal"],
        2.0,
    )
    assert ode["Illegal"] == 0.0
    for rule_text in (
        "@PM:R() -> @EM:R() 1.0 MoveConnected",
        "@PM:R() -> @EM:R() 1.0",
    ):
        cpu = _run_cpu_ensemble(
            template.format(rule=rule_text),
            ["R_EM", "L_EN", "A_CP", "Illegal"],
            2.0,
            n_runs=30,
            seed_base=7500,
        )
        _assert_close(cpu["R_EM"][0], cpu["R_EM"][1], ode["R_EM"], min_tol=2.0)
        _assert_close(cpu["L_EN"][0], cpu["L_EN"][1], ode["L_EN"], min_tol=2.0)
        assert cpu["A_CP"][0] == 50.0
        assert cpu["Illegal"][0] == 0.0

    # Molecule-level 2D->2D transport (with or without MoveConnected) only moves
    # PM cargo and must not perform species-level EC->EN endocytosis or strand L@EC onto R@EM
    # (matching canonical BNG2 RxnRule.pm, ODE, SSA, and NFcore).
    for mol_rule_text in (
        "R()@PM -> R()@EM 1.0 MoveConnected",
        "R()@PM -> R()@EM 1.0",
    ):
        ode_mol = _run_ode_final(
            template.format(rule=mol_rule_text),
            ["R_EM", "L_EN", "Illegal"],
            2.0,
        )
        assert ode_mol["R_EM"] == 0.0
        assert ode_mol["L_EN"] == 0.0
        assert ode_mol["Illegal"] == 0.0
        cpu_mol = _run_cpu_ensemble(
            template.format(rule=mol_rule_text),
            ["R_EM", "L_EN", "Illegal"],
            2.0,
            n_runs=10,
            seed_base=7550,
        )
        assert cpu_mol["R_EM"][0] == 0.0
        assert cpu_mol["L_EN"][0] == 0.0
        assert cpu_mol["Illegal"][0] == 0.0


def test_l3_06_08_population_action_with_species_level_transport():
    """L3-06-08: Species-level prefix transport with population product moves connected cargo."""
    src = """begin model
begin compartments
  EC 3 10
  PM 2 1 EC
  CP 3 10 PM
end compartments
begin molecule types
  A(b)
  B(a)
  P()
end molecule types
begin population types
  Pop()
end population types
begin population maps
  P() -> Pop() 1000
end population maps
begin seed species
  @EC:A(b!1).B(a!1) 50
end seed species
begin observables
  Molecules B_CP B()@CP
  Molecules Pop_CP Pop()@CP
  Molecules Illegal A(b!1)@CP.B(a!1)@EC
end observables
begin reaction rules
  @EC:A() -> @CP:A() + Pop()@CP 1.0
end reaction rules
end model"""
    ode = _run_ode_final(src, ["B_CP", "Pop_CP", "Illegal"], 2.0)
    cpu = _run_cpu_ensemble(
        src, ["B_CP", "Pop_CP", "Illegal"], 2.0, n_runs=30, seed_base=7600
    )
    _assert_close(cpu["B_CP"][0], cpu["B_CP"][1], ode["B_CP"], min_tol=2.0)
    _assert_close(cpu["Pop_CP"][0], cpu["Pop_CP"][1], ode["Pop_CP"], min_tol=2.0)
    assert cpu["Illegal"][0] == 0.0


def test_l3_06_09_mixed_lumped_population_reactant_filters():
    """L3-06-09: mixedLumped must honor exclude_reactants and include_reactants on population reactants."""
    src_excl = """begin model
begin molecule types
  A(s~0~1)
  P()
end molecule types
begin population types
  Pop()
end population types
begin population maps
  P() -> Pop() 1000
end population maps
begin seed species
  Pop() 20
  A(s~0) 50
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  Pop() + A(s~0) -> Pop() + A(s~1) 0.1 exclude_reactants(1, Pop())
end reaction rules
end model"""
    cpu_excl = _run_cpu_ensemble(src_excl, ["A1"], 2.0, n_runs=16, seed_base=7700)
    assert cpu_excl["A1"][0] == 0.0

    src_incl = src_excl.replace(
        "exclude_reactants(1, Pop())", "include_reactants(1, Pop())"
    )
    ode_incl = _run_ode_final(src_incl, ["A1"], 2.0)
    cpu_incl = _run_cpu_ensemble(src_incl, ["A1"], 2.0, n_runs=30, seed_base=7720)
    _assert_close(cpu_incl["A1"][0], cpu_incl["A1"][1], ode_incl["A1"], min_tol=2.0)


def test_l3_06_11_3d_species_prefix_compartment():
    """L3-06-11: 3D species-level prefix @EC:L() must not match @PM spanning complexes."""
    src = """begin model
begin compartments
  EC 3 10
  PM 2 1 EC
  CP 3 10 PM
end compartments
begin molecule types
  L(r,s~0~1)
  R(l)
end molecule types
begin seed species
  @EC:L(r,s~0) 12
  @PM:L(r!1,s~0)@EC.R(l!1)@PM 8
end seed species
begin observables
  Species SpPrefixEC @EC:L()
  Molecules MolPrefixEC @EC:L()
  Molecules FreeL1 @EC:L(s~1)
  Molecules BoundL1 L(r!1,s~1)@EC.R(l!1)@PM
end observables
begin reaction rules
  @EC:L(s~0) -> @EC:L(s~1) 1.0
end reaction rules
end model"""
    ode = _run_ode_final(src, ["SpPrefixEC", "MolPrefixEC", "FreeL1", "BoundL1"], 2.0)
    cpu = _run_cpu_ensemble(
        src,
        ["SpPrefixEC", "MolPrefixEC", "FreeL1", "BoundL1"],
        2.0,
        n_runs=30,
        seed_base=7800,
    )
    assert cpu["SpPrefixEC"][0] == 12.0
    assert cpu["MolPrefixEC"][0] == 12.0
    assert cpu["BoundL1"][0] == 0.0
    _assert_close(cpu["FreeL1"][0], cpu["FreeL1"][1], ode["FreeL1"], min_tol=1.5)


def test_l3_06_12_match_once_symmetry_divisor():
    """L3-06-12: MatchOnce on symmetric duplicate-site rule must not divide symmetry twice."""
    src = """begin model
begin molecule types
  A(b~0~1,b~0~1)
  B(x)
end molecule types
begin seed species
  A(b~0,b~0) 100
  B(x) 10
end seed species
begin observables
  Species A00 A(b~0,b~0)
end observables
begin reaction rules
  A(b~0,b~0) + B(x) -> A(b~1,b~1) + B(x) 0.05 MatchOnce
end reaction rules
end model"""
    ode = _run_ode_final(src, ["A00"], 1.0)
    cpu = _run_cpu_ensemble(src, ["A00"], 1.0, n_runs=40, seed_base=7850)
    _assert_close(cpu["A00"][0], cpu["A00"][1], ode["A00"], min_tol=2.0)


def test_l3_01_03_nfnext_symmetry_with_local_functions_and_product_filters():
    """L3-01-03: NFnext must apply cross-pattern and within-pattern symmetry on local-fn and product-filter rules."""
    cases = [
        (
            """begin model
begin parameters
  k0 0.2
  k1 0.4
end parameters
begin molecule types
  A(b,c)
  C(a)
end molecule types
begin seed species
  A(b!1,c).A(b!1,c) 200
  A(b!1,c!2).C(a!2).A(b!1,c!3).C(a!3) 200
end seed species
begin observables
  Molecules C_obs C()
  Molecules Free_A A(b,c)
  Molecules Bound_A A(b,c!+)
end observables
begin functions
  f(x) = k0 + k1 * C_obs(x)
end functions
begin reaction rules
  %x::A(b!1).A(b!1) -> %x::A(b) + A(b) f(x)
end reaction rules
end model""",
            ["Free_A", "Bound_A"],
            1.0,
        ),
        (
            """begin model
begin parameters
  k0 0.01
  k1 0.03
end parameters
begin molecule types
  A(b,c)
  C(a)
end molecule types
begin seed species
  A(b,c) 100
  A(b,c!1).C(a!1) 100
end seed species
begin observables
  Molecules C_obs C()
  Molecules D_mixed A(b!1,c).A(b!1,c!2).C(a!2)
  Molecules D_both A(b!1,c!2).C(a!2).A(b!1,c!3).C(a!3)
end observables
begin functions
  f(x) = k0 + k1 * C_obs(x)
end functions
begin reaction rules
  %x::A(b) + %y::A(b) -> %x::A(b!1).%y::A(b!1) f(x)*f(y)
end reaction rules
end model""",
            ["D_mixed", "D_both"],
            1.5,
        ),
        (
            """begin model
begin parameters
  kon 0.005
end parameters
begin molecule types
  A(b,c)
  C(a)
end molecule types
begin seed species
  A(b,c) 50
  A(b,c!1).C(a!1) 50
end seed species
begin observables
  Molecules AA_free A(b!1,c).A(b!1,c)
end observables
begin reaction rules
  A(b) + A(b) -> A(b!1).A(b!1) kon exclude_products(1, C())
end reaction rules
end model""",
            ["AA_free"],
            1.5,
        ),
        (
            """begin model
begin parameters
  kon 0.005
end parameters
begin molecule types
  A(b,c)
  C(a)
end molecule types
begin seed species
  A(b,c) 40
  A(b,c!1).C(a!1) 40
end seed species
begin observables
  Molecules Bonds A(b!1).A(b!1)
end observables
begin reaction rules
  A(b) + A(b) -> A(b!1).A(b!1) kon include_products(1, C())
end reaction rules
end model""",
            ["Bonds"],
            1.5,
        ),
    ]
    for idx, (src, obs, t_end) in enumerate(cases):
        ode = _run_ode_final(src, obs, t_end)
        cpu = _run_cpu_ensemble(src, obs, t_end, n_runs=32, seed_base=7900 + idx * 50)
        for k in obs:
            _assert_close(cpu[k][0], cpu[k][1], ode[k], min_tol=3.0)


def test_l3_01_04_nfnext_count_unique_observables():
    """L3-01-04: NFnext must honor MoleculesObservables and SpeciesObservables CountUnique."""
    src = """setOption("MoleculesObservables","CountUnique")
setOption("SpeciesObservables","CountUnique")
begin model
begin parameters
  k 0.005
end parameters
begin molecule types
  A(b)
  B(a)
  X()
  Y()
end molecule types
begin seed species
  A(b!1).A(b!1) 100
  A(b!1).B(a!1) 50
  X() 200
  Y() 0
end seed species
begin observables
  Molecules Mol_AA A(b!1).A(b!1)
  Species Sp_AB A(), B()
  Molecules Y_tot Y()
end observables
begin functions
  f_rate() = k * (Mol_AA + Sp_AB)
end functions
begin reaction rules
  X() -> Y() f_rate()
end reaction rules
end model"""
    exact_y = 200.0 * (1.0 - math.exp(-0.005 * (100.0 + 150.0) * 1.0))
    cpu = _run_cpu_ensemble(
        src, ["Mol_AA", "Sp_AB", "Y_tot"], 1.0, n_runs=32, seed_base=8100
    )
    assert cpu["Mol_AA"][0] == 100.0
    assert cpu["Sp_AB"][0] == 150.0
    _assert_close(cpu["Y_tot"][0], cpu["Y_tot"][1], exact_y, min_tol=2.5)

    backend = _usable_gpu_backend()
    if backend is not None:
        with pytest.raises(RuntimeError, match="CountUnique"):
            cpp.simulate_nfnext_gpu(
                cpp.parse_string(src),
                sample_times=[0.0, 1.0],
                batch_size=8,
                seed=8101,
                mode="graph",
                backend=backend,
            )


def test_l3_06_10_and_l3_08_02_arrhenius_center_site_state_detailed_balance():
    """L3-06-10 & L3-08-02: Binding energy patterns with center-site state constraints preserve detailed balance."""
    src_bind = """begin model
begin parameters
  phi 0.5
  Ea 1.0
  G_b1 -4.0
end parameters
begin molecule types
  A(b~0~1)
  B(a)
end molecule types
begin seed species
  A(b~0) 30
  A(b~1) 30
  B(a) 60
end seed species
begin observables
  Molecules AB0 A(b~0!1).B(a!1)
  Molecules AB1 A(b~1!1).B(a!1)
end observables
begin energy patterns
  A(b~1!1).B(a!1) G_b1
end energy patterns
begin reaction rules
  A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi, Ea)
end reaction rules
end model"""
    ode = _run_ode_final(src_bind, ["AB0", "AB1"], 0.2)
    cpu = _run_cpu_ensemble(src_bind, ["AB0", "AB1"], 0.2, n_runs=60, seed_base=8200)
    _assert_close(cpu["AB0"][0], cpu["AB0"][1], ode["AB0"], min_tol=1.5)
    _assert_close(cpu["AB1"][0], cpu["AB1"][1], ode["AB1"], min_tol=1.5)

    # Full 4-state thermodynamic cycle must satisfy Kolmogorov detailed balance (A1/A0 == 1.0).
    src_cycle = """begin model
begin parameters
  phi 0.5
  Ea_s 0.0
  Ea_b 2.0
  G_bind 4.5
  G_pb -3.0
end parameters
begin molecule types
  A(b~0~1)
  B(a)
end molecule types
begin seed species
  A(b~0) 200
  B(a) 200
end seed species
begin observables
  Molecules A0 A(b~0)
  Molecules A1 A(b~1)
  Molecules AB0 A(b~0!1).B(a!1)
  Molecules AB1 A(b~1!1).B(a!1)
end observables
begin energy patterns
  A(b!1).B(a!1) G_bind
  A(b~1!1).B(a!1) G_pb
end energy patterns
begin reaction rules
  Rflip: A(b~0!?) <-> A(b~1!?) Arrhenius(phi, Ea_s)
  Rbind: A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi, Ea_b)
end reaction rules
end model"""
    K0, K1 = math.exp(-4.5), math.exp(-1.5)
    b_eq = (-1.0 + math.sqrt(1.0 + 4.0 * 0.5 * (K0 + K1) * 200.0)) / (K0 + K1)
    a0_eq = 0.5 * b_eq
    ab0_eq = a0_eq * b_eq * K0
    ab1_eq = a0_eq * b_eq * K1
    model = cpp.parse_string(src_cycle)
    times = np.linspace(0.0, 15.0, 21).tolist()
    acc = {k: [] for k in ("A0", "A1", "AB0", "AB1")}
    for sd in range(8250, 8260):
        r = cpp.simulate_nfnext(model, times, seed=sd, max_events=500000)["observables"]
        for k in acc:
            acc[k].append(float(np.mean(r[k][10:])))
    for k, exp_v in (("A0", a0_eq), ("A1", a0_eq), ("AB0", ab0_eq), ("AB1", ab1_eq)):
        arr = np.asarray(acc[k], dtype=float)
        _assert_close(
            float(arr.mean()),
            float(arr.std(ddof=1) / math.sqrt(len(arr))),
            exp_v,
            min_tol=2.0,
        )


def test_l3_08_03_and_l3_08_06_driven_by_and_general_energy_gate(
    monkeypatch: pytest.MonkeyPatch,
):
    """L3-08-03 & L3-08-06: Arrhenius driven_by(W) works without energy blocks under gate; ungated fails closed."""
    src_driven = """begin model
begin parameters
  phi 0.5
  Ea 0.0
  W 2.0
end parameters
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 1000
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  R1: A(s~0) <-> A(s~1) Arrhenius(phi, Ea) driven_by(W)
end reaction rules
end model"""
    src_barrier = """begin model
begin parameters
  phi 0.5
  Ea 0.0
  Gx 0.5
  Gbar 2.0
end parameters
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 200
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin energy patterns
  A(s~1) Gx
end energy patterns
begin barrier patterns
  A(s~0) -> A(s~1) Gbar
end barrier patterns
begin reaction rules
  R1: A(s~0) <-> A(s~1) Arrhenius(phi, Ea)
end reaction rules
end model"""
    monkeypatch.delenv("BNG_NFSIM_GENERAL_ENERGY", raising=False)
    for src in (src_driven, src_barrier):
        with pytest.raises(RuntimeError, match="BNG_NFSIM_GENERAL_ENERGY"):
            cpp.simulate_nfnext(cpp.parse_string(src), [0.0, 1.0], seed=1)

    # Non-Arrhenius mass-action rule carrying driven_by(w) still executes per issue-154 contract.
    src_ma_driven = """begin model
begin parameters
  k 0.5
  w 2.0
end parameters
begin molecule types
  A(x~u~p)
  B()
end molecule types
begin seed species
  A(x~p) 200
  B() 0
end seed species
begin observables
  Molecules Ap A(x~p)
end observables
begin reaction rules
  A(x~p) -> B() k driven_by(w)
end reaction rules
end model"""
    cpu_ma = _run_cpu_ensemble(src_ma_driven, ["Ap"], 2.0, n_runs=24, seed_base=8300)
    _assert_close(cpu_ma["Ap"][0], cpu_ma["Ap"][1], 200.0 * math.exp(-1.0), min_tol=3.0)

    # Under BNG_NFSIM_GENERAL_ENERGY=1, Arrhenius driven_by(W) without energy/barrier blocks yields exact NESS.
    monkeypatch.setenv("BNG_NFSIM_GENERAL_ENERGY", "1")
    exp_a1 = 1000.0 * math.exp(2.0) / (1.0 + math.exp(2.0))
    cpu_drv = _run_cpu_ensemble(src_driven, ["A1"], 10.0, n_runs=16, seed_base=8350)
    _assert_close(cpu_drv["A1"][0], cpu_drv["A1"][1], exp_a1, min_tol=8.0)


def test_l3_08_07_nfnext_arrhenius_static_functions():
    """L3-08-07: Static parameter-free model functions in Arrhenius(f_phi(), f_Ea()) execute in NFnext."""
    src = """begin model
begin parameters
  p0 0.5
  e0 1.5
  Gx 1.0
end parameters
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 500
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin functions
  f_phi() = p0
  f_Ea()  = e0
end functions
begin energy patterns
  A(s~1) Gx
end energy patterns
begin reaction rules
  R1: A(s~0) <-> A(s~1) Arrhenius(f_phi(), f_Ea())
end reaction rules
end model"""
    kf, kr = math.exp(-2.0), math.exp(-1.0)
    expected = 500.0 * (kf / (kf + kr)) * (1.0 - math.exp(-(kf + kr) * 2.0))
    cpu = _run_cpu_ensemble(src, ["A1"], 2.0, n_runs=24, seed_base=8400)
    _assert_close(cpu["A1"][0], cpu["A1"][1], expected, min_tol=4.0)


def test_l3_10_07_nfnext_duplicate_site_tlbr_performance_and_accuracy():
    """L3-10-07: Duplicate-site TLBR polymerization runs fast and accurately in NFnext."""
    src = """begin model
begin parameters
  kp1 0.003
  km1 0.01
end parameters
begin molecule types
  L(r,r,r)
  R(l,l)
end molecule types
begin seed species
  L(r,r,r) 4200
  R(l,l) 300
end seed species
begin observables
  Molecules FreeL L(r,r,r)
  Molecules Bonds L(r!1).R(l!1)
end observables
begin reaction rules
  L(r) + R(l) -> L(r!1).R(l!1) kp1
  L(r!1).R(l!1) -> L(r) + R(l) km1
end reaction rules
end model"""
    model = cpp.parse_string(src)
    times = np.linspace(0.0, 200.0, 51).tolist()
    t0 = time.monotonic()
    res = cpp.simulate_nfnext(model, times, seed=1, max_events=500000)["observables"]
    dt = time.monotonic() - t0
    assert dt < 5.0, f"TLBR NFnext took {dt:.3f}s (expected < 5.0s)"
    # Verify exact initial conditions and physical bounds on bonds/free ligands.
    # FreeL L(r,r,r) counts 3! = 6 permutations per completely unbound L molecule.
    assert float(res["FreeL"][0]) == 4200.0 * 6.0
    assert float(res["Bonds"][0]) == 0.0
    bonds_end = float(res["Bonds"][-1])
    assert 500.0 < bonds_end <= 600.0


def test_gpu_bidirectional_bfs_and_single_pass_species_observables():
    """Verify GPU bidirectional BFS (ring vs chain DifferentComplex) and O(N) Species observables."""
    backend = _usable_gpu_backend()
    if backend is None:
        pytest.skip("No Metal/CUDA GPU backend available")

    # Ring of 4 A molecules (cannot split on a single A-A unbind with '+' product molecularity)
    # plus 4-node linear chains (CAN split on single A-A unbind) + Species observables.
    src = """begin model
begin molecule types
  A(l,r)
end molecule types
begin seed species
  A(l!1,r!2).A(l!2,r!3).A(l!3,r!4).A(l!4,r!1) 15
  A(l,r!1).A(l!1,r!2).A(l!2,r!3).A(l!3,r) 15
end seed species
begin observables
  Species AnyA A()
  Molecules Bonds A(r!1).A(l!1)
end observables
begin reaction rules
  unbind_split: A(r!1).A(l!1) -> A(r) + A(l) 2.0
end reaction rules
end model"""
    # Exact expectation: the 15 rings have 4 bonds each = 60 bonds that NEVER break (product '+'
    # forbids ring opening); the 15 chains have 3 bonds each = 45 bonds that decay at rate 2.0.
    # At t=3.0: each chain bond survives with p = exp(-6), so E[AnyA] = 15 + 15*(1 + 3*(1-p))
    # and E[Bonds] = 60 + 45*p.
    t_end = 3.0
    p_surv = math.exp(-2.0 * t_end)
    exp_bonds = 60.0 + 45.0 * p_surv
    exp_species = 15.0 + 15.0 * (1.0 + 3.0 * (1.0 - p_surv))

    gpu = _run_gpu_ensemble(
        src, ["AnyA", "Bonds"], t_end, backend, batch_size=256, seed=8501
    )
    assert gpu["AnyA"][0] >= 15.0 + 15.0  # t=0 had 30 complexes, can only increase
    _assert_close(gpu["Bonds"][0], gpu["Bonds"][1], exp_bonds, min_tol=1.5)
    _assert_close(gpu["AnyA"][0], gpu["AnyA"][1], exp_species, min_tol=1.5)

    # Also verify exact t=0 Species observable count (30 complexes, not 120 molecules).
    res0 = cpp.simulate_nfnext_gpu(
        cpp.parse_string(src),
        sample_times=[0.0],
        batch_size=8,
        seed=8502,
        mode="graph",
        backend=backend,
    )
    assert np.all(res0["observables"]["AnyA"][:, 0] == 30.0)
    assert np.all(res0["observables"]["Bonds"][:, 0] == 105.0)
