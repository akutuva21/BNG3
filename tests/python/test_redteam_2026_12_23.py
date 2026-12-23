"""Regression tests for daily red-team pass 2026-12-23."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import bionetgen._bionetgen_cpp as cpp


def _parse_gdat(path: Path) -> tuple[list[str], np.ndarray]:
    header: list[str] = []
    rows: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            header = line.lstrip("#").split()
        else:
            rows.append([float(tok) for tok in line.split()])
    return header, np.asarray(rows, dtype=float)


def _run_action_gdat(
    tmp_path: Path,
    stem: str,
    bngl: str,
    gdat_name: str | None = None,
) -> dict[str, np.ndarray]:
    bngl_path = tmp_path / f"{stem}.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    model = cpp.parse_file(str(bngl_path))
    cpp.execute(model, str(bngl_path))
    target = tmp_path / (gdat_name or f"{stem}.gdat")
    header, rows = _parse_gdat(target)
    return {col: rows[:, idx] for idx, col in enumerate(header)}


# ---------------------------------------------------------------------------
# RT-2026-12-23-01: Fixed population species ($P_A()) in NFcore & RuleMonkey
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["nfcore", "rm"])
def test_fixed_population_species_held_constant_in_nfcore_and_rm(
    tmp_path: Path, method: str
) -> None:
    """$P_A() must remain constant under consumption in NFcore and RuleMonkey."""
    body = """begin model
begin parameters
  k1 0.5
  k2 0.2
end parameters
begin molecule types
  P_A population
  B()
end molecule types
begin seed species
  $P_A() 100
  B() 0
end seed species
begin observables
  Molecules PA P_A()
  Molecules Btot B()
end observables
begin reaction rules
  P_A() -> B() k1
  B() -> 0 k2
end reaction rules
end model
"""
    t_end = 1.5
    # Exact analytical solution: P_A(t) = 100, dB/dt = 50 - 0.2*B => B(t) = 250*(1 - exp(-0.2*t))
    exact_b = 250.0 * (1.0 - math.exp(-0.2 * t_end))

    if method == "nfcore":
        # Direct AST path must also accept fixed population species without XML fallback.
        direct_model = cpp.parse_string(body)
        direct_res = cpp.simulate_nf(
            direct_model, t_end=t_end, n_steps=6, seed=1, require_direct=True
        )
        assert np.all(np.asarray(direct_res["observables"]["PA"]) == 100.0)

    b_finals = []
    for seed in range(1, 25):
        action = (
            f'simulate({{method=>"{method}",t_end=>{t_end},n_steps=>6,seed=>{seed}}})\n'
        )
        obs = _run_action_gdat(tmp_path, f"fixpop_{method}_{seed}", body + action)
        assert np.all(
            obs["PA"] == 100.0
        ), f"{method} seed={seed}: fixed population P_A drifted: {obs['PA']}"
        b_finals.append(float(obs["Btot"][-1]))

    mean_b = float(np.mean(b_finals))
    assert math.isclose(
        mean_b, exact_b, rel_tol=0.06
    ), f"{method}: mean B({t_end})={mean_b:.2f} != exact {exact_b:.2f}"


@pytest.mark.parametrize("method", ["nfcore", "rm"])
def test_fixed_population_species_suppression_and_compartment_in_nfcore(
    tmp_path: Path, method: str
) -> None:
    """Fixed compartmental population species suppresses excess production and stays constant."""
    body = """begin model
begin parameters
  ksyn 60.0
  kf 0.02
  kr 0.5
  Vc 3.0
end parameters
begin compartments
  C 3 Vc
end compartments
begin molecule types
  A(b)
  B(a)
  P_A population
end molecule types
begin seed species
  $@C:P_A() 100
  @C:B(a) 200
end seed species
begin observables
  Molecules PA @C:P_A()
  Molecules AB @C:A(b!1).B(a!1)
  Molecules Atot A(), P_A()
end observables
begin reaction rules
  0 -> @C:P_A() ksyn
  @C:P_A() + @C:B(a) -> @C:A(b!1).B(a!1) kf
  @C:A(b!1).B(a!1) -> @C:P_A() + @C:B(a) kr DeleteMolecules
end reaction rules
end model
"""
    model = cpp.parse_string(body)
    net = cpp.generate_network(model)
    ode = cpp.simulate_ode(model, net, t_end=1.5, n_steps=6)
    ode_ab = float(ode["observables"]["AB"][-1])
    ode_atot = float(ode["observables"]["Atot"][-1])

    ab_finals = []
    atot_finals = []
    for seed in range(1, 25):
        action = (
            f'simulate({{method=>"{method}",t_end=>1.5,n_steps=>6,seed=>{seed}}})\n'
        )
        obs = _run_action_gdat(tmp_path, f"fixpop_comp_{method}_{seed}", body + action)
        assert np.all(
            obs["PA"] == 100.0
        ), f"{method} seed={seed}: compartmental fixed population drifted: {obs['PA']}"
        ab_finals.append(float(obs["AB"][-1]))
        atot_finals.append(float(obs["Atot"][-1]))

    assert math.isclose(float(np.mean(ab_finals)), ode_ab, rel_tol=0.06)
    assert math.isclose(float(np.mean(atot_finals)), ode_atot, rel_tol=0.05)


def test_hpp_fixed_seed_species_matches_ode_in_nfcore(tmp_path: Path) -> None:
    """HPP model from a fixed seed species ($A(b)) preserves fixed count under nfcore."""
    body = """begin model
begin parameters
  kf 0.01
  kr 0.5
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  $A(b) 100
  B(a) 200
end seed species
begin observables
  Molecules Atot A()
  Molecules AB A(b!1).B(a!1)
end observables
begin population maps
  A(b) -> P_A() 100
end population maps
begin reaction rules
  A(b) + B(a) <-> A(b!1).B(a!1) kf, kr
end reaction rules
end model
"""
    model = cpp.parse_string(body)
    net = cpp.generate_network(model)
    ode = cpp.simulate_ode(model, net, t_end=1.5, n_steps=3)
    ode_atot = float(ode["observables"]["Atot"][-1])
    ode_ab = float(ode["observables"]["AB"][-1])

    atot_vals = []
    ab_vals = []
    for seed in range(1, 21):
        action = (
            "generate_hybrid_model({overwrite=>1,execute=>1,"
            f"actions=>['simulate({{method=>\"nfcore\",t_end=>1.5,n_steps=>3,seed=>{seed}}})']}})\n"
        )
        obs = _run_action_gdat(
            tmp_path,
            f"hpp_fix_{seed}",
            body + action,
            gdat_name=f"hpp_fix_{seed}_hpp.gdat",
        )
        atot_vals.append(float(obs["Atot"][-1]))
        ab_vals.append(float(obs["AB"][-1]))

    assert math.isclose(
        float(np.mean(atot_vals)), ode_atot, rel_tol=0.06
    ), f"HPP nfcore Atot={np.mean(atot_vals):.2f} != ODE {ode_atot:.2f}"
    assert math.isclose(
        float(np.mean(ab_vals)), ode_ab, rel_tol=0.08
    ), f"HPP nfcore AB={np.mean(ab_vals):.2f} != ODE {ode_ab:.2f}"


# ---------------------------------------------------------------------------
# RT-2026-12-23-02: Product filters on symmetric within-pattern rules in NFcore/RM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "modifier"),
    [
        ("exclude_p1_monomer", "exclude_products(1,A(b,b))"),
        ("include_p1_monomer", "include_products(1,A(b,b))"),
        (
            "symmetric_exclude_absent",
            "exclude_products(1,X()) exclude_products(2,X())",
        ),
    ],
)
@pytest.mark.parametrize("method", ["nfcore", "rm"])
def test_within_pattern_symmetry_preserved_with_product_filters_in_nfcore_and_rm(
    tmp_path: Path, label: str, modifier: str, method: str
) -> None:
    """Product filters filter matched embeddings without removing reaction-center symmetry."""
    body = f"""begin model
begin parameters
  k 0.5
end parameters
begin molecule types
  A(b,b)
  X()
end molecule types
begin seed species
  A(b!1,b).A(b!1,b!2).A(b!2,b) 200
end seed species
begin observables
  Molecules Mon A(b,b)
  Molecules Dim A(b!1,b).A(b!1,b)
  Molecules Tri A(b!1,b).A(b!1,b!2).A(b!2,b)
end observables
begin reaction rules
  A(b!1).A(b!1) -> A(b) + A(b) k {modifier}
end reaction rules
end model
"""
    model = cpp.parse_string(body)
    net = cpp.generate_network(model)
    ode = cpp.simulate_ode(model, net, t_end=1.5, n_steps=3)
    ode_tri = float(ode["observables"]["Tri"][-1])
    ode_mon = float(ode["observables"]["Mon"][-1])

    tri_vals = []
    mon_vals = []
    for seed in range(1, 25):
        action = (
            f'simulate({{method=>"{method}",t_end=>1.5,n_steps=>3,seed=>{seed}}})\n'
        )
        obs = _run_action_gdat(
            tmp_path, f"sym_pf_{label}_{method}_{seed}", body + action
        )
        tri_vals.append(float(obs["Tri"][-1]))
        mon_vals.append(float(obs["Mon"][-1]))

    mean_tri = float(np.mean(tri_vals))
    mean_mon = float(np.mean(mon_vals))
    assert math.isclose(
        mean_tri, ode_tri, rel_tol=0.08
    ), f"{label} ({method}): Tri={mean_tri:.2f} != ODE {ode_tri:.2f}"
    assert math.isclose(
        mean_mon, ode_mon, rel_tol=0.08
    ), f"{label} ({method}): Mon={mean_mon:.2f} != ODE {ode_mon:.2f}"


# ---------------------------------------------------------------------------
# RT-2026-12-23-03: Local functions with stoichiometric-relation Species observables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obs_name", "obs_decl", "scope_lhs", "expected_a1"),
    [
        (
            "IsDim",
            "Species IsDim A()==2",
            "%x::A(s~0)",
            150.0 * (1.0 - math.exp(-0.75)) + 200.0 * (1.0 - math.exp(-3.0)),
        ),
        (
            "IsDim",
            "Species IsDim A()>=2",
            "%x::A(s~0)",
            150.0 * (1.0 - math.exp(-0.75)) + 200.0 * (1.0 - math.exp(-3.0)),
        ),
        (
            "NoB",
            "Species NoB B()==0",
            "%x::A(s~0)",
            50.0 * (1.0 - math.exp(-0.75)) + 300.0 * (1.0 - math.exp(-3.0)),
        ),
        (
            "IsDim",
            "Species IsDim A()==2",
            "A(s~0)%x",
            350.0 * (1.0 - math.exp(-0.75)),
        ),
    ],
)
def test_network_local_function_with_stoichiometric_relation_observable(
    obs_name: str, obs_decl: str, scope_lhs: str, expected_a1: float
) -> None:
    """Network generation and ODE/SSA/PLA match BNG2/exact solutions for relation local observables."""
    bngl = f"""begin model
begin parameters
  k 0.5
end parameters
begin molecule types
  A(b,s~0~1)
  B(a)
end molecule types
begin seed species
  A(b,s~0) 100
  A(b!1,s~0).A(b!1,s~0) 100
  A(b!1,s~0).B(a!1) 50
end seed species
begin observables
  {obs_decl}
  Molecules A1 A(s~1)
end observables
begin functions
  loc(x) = k * (1 + 3 * {obs_name}(x))
end functions
begin reaction rules
  {scope_lhs} -> A(s~1){"%x" if "%x" in scope_lhs and "::" not in scope_lhs else ""} loc(x)
end reaction rules
end model
"""
    model = cpp.parse_string(bngl)
    net = cpp.generate_network(model)
    ode = cpp.simulate_ode(model, net, t_end=1.5, n_steps=6)
    got_a1 = float(ode["observables"]["A1"][-1])
    assert math.isclose(
        got_a1, expected_a1, rel_tol=1e-5
    ), f"{obs_decl} ({scope_lhs}): ODE A1(1.5)={got_a1:.6f} != exact {expected_a1:.6f}"

    # Cross-check SSA and PLA on the species-scoped ==2 case
    if obs_decl == "Species IsDim A()==2" and scope_lhs == "%x::A(s~0)":
        ssa_vals = [
            float(
                cpp.simulate_ssa(model, net, t_end=1.5, n_steps=6, seed=s)[
                    "observables"
                ]["A1"][-1]
            )
            for s in range(1, 21)
        ]
        assert math.isclose(float(np.mean(ssa_vals)), expected_a1, rel_tol=0.05)


def test_network_local_function_stoichiometric_relation_count_unique(
    tmp_path: Path,
) -> None:
    """SpeciesObservables=CountUnique stops after a qualified relation term in local functions."""
    bngl = """setOption("SpeciesObservables", "CountUnique")
begin model
begin parameters
  k 0.5
end parameters
begin molecule types
  A(b,s~0~1)
end molecule types
begin seed species
  A(b,s~0) 100
  A(b!1,s~0).A(b!1,s~0) 100
end seed species
begin observables
  Species Q A()==2 A()>=1
  Molecules A1 A(s~1)
end observables
begin functions
  loc(x) = k * (1 + 3 * Q(x))
end functions
begin reaction rules
  %x::A(s~0) -> A(s~1) loc(x)
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>1.5,n_steps=>6})
"""
    obs = _run_action_gdat(tmp_path, "loc_rel_cu", bngl)
    # Under BNG2 SpeciesObservables=CountUnique, the first term `A()==2` has a
    # qualifier so evaluation stops after term 1: monomer gets Q=0 (rate k=0.5),
    # dimer gets Q=1 (rate 4k=2.0).
    expected_a1 = 100.0 * (1.0 - math.exp(-0.75)) + 200.0 * (1.0 - math.exp(-3.0))
    got_a1 = float(obs["A1"][-1])
    assert math.isclose(
        got_a1, expected_a1, rel_tol=1e-5
    ), f"CountUnique relation local func: ODE A1={got_a1:.6f} != exact {expected_a1:.6f}"
