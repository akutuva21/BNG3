"""Regression tests for daily red-team pass (2026-12-31).

Every test compares BNG3 against an independent oracle (closed-form analytical
kinetics, exact ODE solutions, or independent XPP/ODE evaluations).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402


def _run_bngl(tmp_path: Path, bngl: str, actions: str, name: str = "model"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / f"{name}.bngl"
    src.write_text(
        bngl + "\nbegin actions\n" + actions + "\nend actions\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / f"out_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return bionetgen.run(str(src), out=str(out_dir), suppress=True)[0]


@pytest.mark.parametrize("a0", [98.0, 99.0, 100.0, 105.0])
def test_ode_dense_observable_indexed_step_tfun_falling_crossing_exact(
    tmp_path: Path, a0: float
):
    """Dense CVODE must use analytical piecewise Jacobian for state-indexed TFUN.

    Without TableFunction support in compileDiffExpression(), dense CVODE fell
    back to forward finite-difference Jacobians whose +delta perturbation across
    a right-continuous falling step knot injected a ~1e9 Jacobian spike,
    corrupting A(1.0) by -9.3% to -15.0% with a bogus linear extrapolation.
    """
    bngl = f"""begin model
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() {a0}
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  f() = tfun([0, 40, 80, 100], [0.1, 0.1, 20.0, 20.0], Atot, method=>"step")
end functions
begin reaction rules
  A() -> B() f()
end reaction rules
end model
"""
    t_cross = math.log(a0 / 80.0) / 20.0
    a_exact = 80.0 * math.exp(-0.1 * (1.0 - t_cross))

    gdat = _run_bngl(
        tmp_path,
        bngl,
        'generate_network({overwrite=>1})\nsimulate({method=>"ode",t_end=>1.0,n_steps=>10})',
        name=f"sharp_{a0}",
    )
    assert float(gdat["Atot"][-1]) == pytest.approx(a_exact, rel=1e-5, abs=1e-4)
    assert float(gdat["Btot"][-1]) == pytest.approx(
        a0 - a_exact, rel=1e-5, abs=1e-4
    )


def test_ode_dense_file_backed_state_step_tfun_and_linear_tfun_exact(
    tmp_path: Path,
):
    """File-backed state-indexed step-TFUN and state-indexed linear-TFUN match exact ODE."""
    tfun_file = tmp_path / "rates.tfun"
    tfun_file.write_text(
        "# Atot rate\n0 0.1\n40 0.1\n80 20.0\n100 20.0\n",
        encoding="utf-8",
    )
    bngl_file = f"""begin model
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 99.0
  B() 0
end seed species
begin observables
  Molecules Atot A()
end observables
begin functions
  f() = tfun("{tfun_file}", Atot, method=>"step")
end functions
begin reaction rules
  A() -> B() f()
end reaction rules
end model
"""
    t_cross = math.log(99.0 / 80.0) / 20.0
    a_exact = 80.0 * math.exp(-0.1 * (1.0 - t_cross))
    gdat = _run_bngl(
        tmp_path,
        bngl_file,
        'generate_network({overwrite=>1})\nsimulate({method=>"ode",t_end=>1.0,n_steps=>10})',
        name="file_step",
    )
    assert float(gdat["Atot"][-1]) == pytest.approx(a_exact, rel=1e-5, abs=1e-4)

    # State-indexed linear TFUN: f(A) = 0.01 * A on [0, 100] -> dA/dt = -0.01 * A^2
    # Exact: A(t) = 100 / (1 + 0.01 * 100 * t) = 100 / (1 + t) -> A(1.0) = 50.0.
    bngl_linear = """begin model
begin molecule types
  A()
end molecule types
begin seed species
  A() 100.0
end seed species
begin observables
  Molecules Atot A()
end observables
begin functions
  f() = tfun([0.0, 100.0], [0.0, 1.0], Atot, method=>"linear")
end functions
begin reaction rules
  A() -> 0 f()
end reaction rules
end model
"""
    gdat_lin = _run_bngl(
        tmp_path,
        bngl_linear,
        'generate_network({overwrite=>1})\nsimulate({method=>"ode",t_end=>1.0,n_steps=>10})',
        name="linear_state",
    )
    assert float(gdat_lin["Atot"][-1]) == pytest.approx(50.0, rel=1e-6, abs=1e-5)


def _run_nf_ensemble(
    tmp_path: Path,
    bngl: str,
    method: str,
    t_end: float,
    obs_names: list[str],
    n_runs: int = 30,
) -> dict[str, tuple[float, float]]:
    samples: dict[str, list[float]] = {k: [] for k in obs_names}
    for seed in range(1, n_runs + 1):
        gdat = _run_bngl(
            tmp_path,
            bngl,
            f'simulate({{method=>"{method}",t_end=>{t_end},n_steps=>10,seed=>{seed}}})',
            name=f"{method}_{seed}",
        )
        for k in obs_names:
            samples[k].append(float(gdat[k][-1]))
    return {
        k: (
            float(np.mean(v)),
            float(np.std(v, ddof=1) / math.sqrt(len(v))),
        )
        for k, v in samples.items()
    }


@pytest.mark.parametrize("method", ["nfcore", "rm"])
@pytest.mark.parametrize(
    "case_id,bngl,t_end,obs_names,expected",
    [
        (
            "arrhenius_state_change_delay",
            """begin model
begin parameters
  Ea0 0.5
  phi 0.3
  G_1 -1.0
  tau 0.4
end parameters
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 200
end seed species
begin observables
  Molecules A0 A(s~0)
  Molecules A1 A(s~1)
end observables
begin energy patterns
  A(s~1) G_1
end energy patterns
begin reaction rules
  A(s~0) -> A(s~1) Arrhenius(phi, Ea0) delay=tau
end reaction rules
end model
""",
            1.2,
            ["A0", "A1"],
            {
                # k = exp(-(0.5 + 0.3*(-1.0))) = exp(-0.2)
                "A0": 200.0 * math.exp(-math.exp(-0.2) * 1.2),
                "A1": 200.0 * (1.0 - math.exp(-math.exp(-0.2) * (1.2 - 0.4))),
            },
        ),
        (
            "arrhenius_binding_delay",
            """begin model
begin parameters
  Ea0 5.0
  phi 0.3
  G_AB -1.2
  tau 0.5
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 150
  B(a) 150
end seed species
begin observables
  Molecules Afree A(b)
  Molecules AB A(b!1).B(a!1)
end observables
begin energy patterns
  A(b!1).B(a!1) G_AB
end energy patterns
begin reaction rules
  A(b) + B(a) -> A(b!1).B(a!1) Arrhenius(phi, Ea0) delay=tau
end reaction rules
end model
""",
            1.0,
            ["Afree", "AB"],
            {
                # k = exp(-(5.0 + 0.3*(-1.2))) = exp(-4.64)
                "Afree": 150.0 / (1.0 + math.exp(-4.64) * 150.0 * 1.0),
                "AB": 150.0 - 150.0 / (1.0 + math.exp(-4.64) * 150.0 * (1.0 - 0.5)),
            },
        ),
        (
            "arrhenius_unbinding_delay",
            """begin model
begin parameters
  Ea0 0.5
  phi 0.3
  G_AB -1.0
  tau 0.4
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b!1).B(a!1) 200
end seed species
begin observables
  Molecules AB A(b!1).B(a!1)
  Molecules Afree A(b)
end observables
begin energy patterns
  A(b!1).B(a!1) G_AB
end energy patterns
begin reaction rules
  A(b!1).B(a!1) -> A(b) + B(a) Arrhenius(phi, Ea0) delay=tau
end reaction rules
end model
""",
            1.2,
            ["AB", "Afree"],
            {
                # dG = +1.0 for unbinding, k_rev = exp(-(0.5 + 0.3*(+1.0))) = exp(-0.8)
                "AB": 200.0 * math.exp(-math.exp(-0.8) * 1.2),
                "Afree": 200.0 * (1.0 - math.exp(-math.exp(-0.8) * (1.2 - 0.4))),
            },
        ),
    ],
    ids=[
        "arrhenius_state_change_delay",
        "arrhenius_binding_delay",
        "arrhenius_unbinding_delay",
    ],
)
def test_nfcore_and_rm_preserve_delay_on_arrhenius_rules(
    tmp_path: Path,
    method: str,
    case_id: str,
    bngl: str,
    t_end: float,
    obs_names: list[str],
    expected: dict[str, float],
):
    """NFcore and RuleMonkey must honor delay=tau on Arrhenius rules."""
    stats = _run_nf_ensemble(
        tmp_path / case_id, bngl, method, t_end, obs_names, n_runs=30
    )
    for k, exact in expected.items():
        mean, se = stats[k]
        assert abs(mean - exact) <= max(4.5 * se, 3.0), (
            f"{case_id} ({method}) {k}: {mean:.2f} +/- {se:.2f} vs exact {exact:.2f}"
        )


@pytest.mark.parametrize("method", ["nfcore", "rm"])
@pytest.mark.parametrize(
    "case_id,bngl,t_end,obs_names",
    [
        (
            "sym_state_change_delay",
            """begin model
begin parameters
  k 0.5
  tau 0.5
end parameters
begin molecule types
  A(s~0~1,s~0~1)
end molecule types
begin seed species
  A(s~0,s~0) 200
end seed species
begin observables
  Molecules A00 A(s~0,s~0)
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0,s~0) -> A(s~1,s~0) k delay=tau
end reaction rules
end model
""",
            1.2,
            ["A00", "A1"],
        ),
        (
            "sym_bimol_binding_delay",
            """begin model
begin parameters
  k 0.005
  tau 0.5
end parameters
begin molecule types
  A(b,b)
  B(a)
end molecule types
begin seed species
  A(b,b) 150
  B(a) 150
end seed species
begin observables
  Molecules Afree A(b,b)
  Molecules AB A(b!1).B(a!1)
end observables
begin reaction rules
  A(b,b) + B(a) -> A(b!1,b).B(a!1) k delay=tau
end reaction rules
end model
""",
            1.0,
            ["Afree", "AB"],
        ),
    ],
    ids=["sym_state_change_delay", "sym_bimol_binding_delay"],
)
def test_nfcore_and_rm_preserve_delay_on_symmetric_site_rules(
    tmp_path: Path,
    method: str,
    case_id: str,
    bngl: str,
    t_end: float,
    obs_names: list[str],
):
    """NFcore and RuleMonkey must honor delay=tau on symmetric-site-expanded rules."""
    ode = _run_bngl(
        tmp_path / f"{case_id}_ode",
        bngl,
        f'generate_network({{overwrite=>1}})\nsimulate({{method=>"ode",t_end=>{t_end},n_steps=>120}})',
        name="ode",
    )
    stats = _run_nf_ensemble(
        tmp_path / case_id, bngl, method, t_end, obs_names, n_runs=30
    )
    for k in obs_names:
        exact = float(ode[k][-1])
        mean, se = stats[k]
        assert abs(mean - exact) <= max(4.5 * se, 3.0), (
            f"{case_id} ({method}) {k}: {mean:.2f} +/- {se:.2f} vs ODE {exact:.2f}"
        )
