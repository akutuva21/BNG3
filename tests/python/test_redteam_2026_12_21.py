"""Regression tests for daily red-team pass (2026-12-21)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import bionetgen


def _parse_gdat(path: Path) -> tuple[list[str], np.ndarray]:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    header = lines[0].lstrip("#").split()
    data = np.array(
        [[float(tok) for tok in line.split()] for line in lines[1:]], dtype=float
    )
    return header, data


def _exec_pyode(py_path: Path, timepoints: np.ndarray) -> np.ndarray:
    ns: dict[str, object] = {}
    exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
    _, _, obs_out = ns["simulate"](timepoints=timepoints)
    return np.asarray(obs_out, dtype=float)


@pytest.mark.parametrize("nh", [2, -1])
def test_python_export_hill_zero_initial_substrate_not_frozen(tmp_path: Path, nh: int):
    """Hill substrate starting at 0.0 and produced by another reaction must not stay frozen."""
    bngl = f"""
begin model
begin parameters
  kcat 2.0
  Km 10.0
  Vmax 5.0
  Kh 15.0
  nh {nh}
  V_cp 4.0
end parameters
begin molecule types
  E()
  S()
  P()
  X()
end molecule types
begin compartments
  EC 3 10.0
  PM 2 0.5 EC
  CP 3 V_cp PM
end compartments
begin seed species
  @CP:E() 10
  @CP:S() 50
  @CP:P() 0
  @CP:X() 30
end seed species
begin observables
  Molecules S_cp @CP:S()
  Molecules P_cp @CP:P()
  Molecules X_cp @CP:X()
end observables
begin reaction rules
  @CP:S() -> @CP:P() Sat(kcat, Km)
  @CP:E() + @CP:X() -> @CP:E() + @CP:P() MM(kcat, Km)
  @CP:P() -> @CP:S() Hill(Vmax, Kh, nh)
end reaction rules
end model
begin actions
  generate_network({{overwrite=>1}})
  writeCPYfile({{t_end=>2,n_steps=>4,atol=>1e-10,rtol=>1e-10}})
  simulate({{method=>"ode",t_end=>2,n_steps=>4,atol=>1e-10,rtol=>1e-10}})
end actions
"""
    bngl_path = tmp_path / f"hill_zero_n{nh}.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    bionetgen.run(str(bngl_path), out=str(tmp_path))

    _, ode_data = _parse_gdat(tmp_path / f"hill_zero_n{nh}.gdat")
    obs_py = _exec_pyode(tmp_path / f"hill_zero_n{nh}_pyode.py", ode_data[:, 0])
    np.testing.assert_allclose(obs_py, ode_data[:, 1:], rtol=1e-4, atol=1e-4)


def test_python_export_hill_cascade_delayed_activation(tmp_path: Path):
    """Hill substrate with y(0)=0 and dy/dt(0)=0 must reactivate once cascade produces it."""
    bngl = """
begin model
begin parameters
  k1 2.0
  k2 2.0
  Vmax 10.0
  Kh 5.0
  nh 2
end parameters
begin molecule types
  A()
  B()
  P()
  Q()
end molecule types
begin seed species
  A() 30
  B() 0
  P() 0
  Q() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ptot P()
  Molecules Qtot Q()
end observables
begin reaction rules
  A() -> B() k1
  B() -> P() k2
  P() -> Q() Hill(Vmax, Kh, nh)
end reaction rules
end model
begin actions
  generate_network({overwrite=>1})
  writeCPYfile({t_end=>3,n_steps=>6,atol=>1e-10,rtol=>1e-10})
  simulate({method=>"ode",t_end=>3,n_steps=>6,atol=>1e-10,rtol=>1e-10})
end actions
"""
    bngl_path = tmp_path / "hill_cascade.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    bionetgen.run(str(bngl_path), out=str(tmp_path))

    _, ode_data = _parse_gdat(tmp_path / "hill_cascade.gdat")
    obs_py = _exec_pyode(tmp_path / "hill_cascade_pyode.py", ode_data[:, 0])
    assert float(obs_py[-1, 3]) > 5.0
    np.testing.assert_allclose(obs_py, ode_data[:, 1:], rtol=1e-4, atol=1e-4)


def test_python_export_hill_depletion_then_step_tfun_replenishment(tmp_path: Path):
    """Hill(n=-1) substrate depleting to 0 must honor a later narrow step-TFUN pulse and reactivate."""
    bngl = """
begin model
begin parameters
  Vmax 10.0
  Kh 5.0
  nh -1
end parameters
begin molecule types
  P()
  Q()
end molecule types
begin seed species
  P() 3.0
  Q() 0.0
end seed species
begin observables
  Molecules Ptot P()
  Molecules Qtot Q()
end observables
begin functions
  pulse() = tfun([0.0, 1.0, 1.01, 3.0], [0.0, 1000.0, 0.0, 0.0], time, method=>"step")
end functions
begin reaction rules
  0 -> P() pulse()
  P() -> Q() Hill(Vmax, Kh, nh)
end reaction rules
end model
begin actions
  generate_network({overwrite=>1})
  writeCPYfile({t_end=>3,n_steps=>6,atol=>1e-10,rtol=>1e-10})
  simulate({method=>"ode",t_end=>3,n_steps=>6,atol=>1e-10,rtol=>1e-10})
end actions
"""
    bngl_path = tmp_path / "hill_tfun_replenish.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    bionetgen.run(str(bngl_path), out=str(tmp_path))

    _, ode_data = _parse_gdat(tmp_path / "hill_tfun_replenish.gdat")
    obs_py = _exec_pyode(tmp_path / "hill_tfun_replenish_pyode.py", ode_data[:, 0])

    # Initial P=3 plus narrow pulse (1000 * 0.01 = 10) gives total mass 13.0,
    # and all of P is converted to Q by t=3.0 once Hill reactivates after the pulse.
    assert float(obs_py[-1, 0]) + float(obs_py[-1, 1]) == pytest.approx(13.0, abs=1e-3)
    assert float(obs_py[-1, 1]) == pytest.approx(13.0, abs=1e-3)
    np.testing.assert_allclose(obs_py, ode_data[:, 1:], rtol=2e-3, atol=2e-3)
