"""Regression tests for daily red-team pass (2026-12-31).

Every test compares BNG3 against an independent oracle (closed-form analytical
kinetics, exact ODE solutions, or independent XPP/ODE evaluations).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402


def _run_bngl(tmp_path: Path, bngl: str, actions: str, name: str = "model"):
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
