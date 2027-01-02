"""Regression tests for daily red-team pass 2027-01-02 (Lanes 3 & 4)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import bionetgen

REPO_ROOT = Path(__file__).resolve().parents[2]
BNG_CPP = REPO_ROOT / "build" / "cpp" / "bng_cpp"


def _run_bng_cpp(tmp_path: Path, name: str, bngl: str) -> tuple[int, str, np.ndarray | None]:
    bngl_path = tmp_path / f"{name}.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    proc = subprocess.run(
        [str(BNG_CPP), str(bngl_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    gdat_path = tmp_path / f"{name}.gdat"
    data = None
    if gdat_path.exists():
        lines = [line.strip() for line in gdat_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) >= 2:
            data = np.array([[float(tok) for tok in line.split()] for line in lines[1:]])
    return proc.returncode, (proc.stderr.strip() or proc.stdout.strip()), data


def test_delay_evaluates_nonlinear_time_dependent_parameters_exactly(tmp_path: Path) -> None:
    """Bug RT-2027-01-02-01: historyParametersAt must not linearly interpolate
    nonlinear time-dependent parameters in delay(p, tau) or delayed reactions."""
    # 1. delay(sin(pi * time), 0.5) on [0, 1.5] with coarse n_steps=3:
    #    Exact: int_0^1 sin(pi*u) du = 2 / pi.
    bngl_sin = """
begin model
begin parameters
  p sin(3.141592653589793 * time)
end parameters
begin molecule types
  D()
end molecule types
begin seed species
  D() 0
end seed species
begin observables
  Molecules Dtot D()
end observables
begin functions
  del_p() = delay(p, 0.5)
end functions
begin reaction rules
  0 -> D() del_p()
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>1.5,n_steps=>3,atol=>1e-10,rtol=>1e-10})
"""
    rc, msg, data = _run_bng_cpp(tmp_path, "delay_sin", bngl_sin)
    assert rc == 0, msg
    assert data is not None
    assert data[-1, 1] == pytest.approx(2.0 / math.pi, rel=1e-6, abs=1e-6)

    # 2. Delayed reaction 0 -> D() p delay=0.5 with p = sin(pi * time):
    bngl_sin_rxn = """
begin model
begin parameters
  p sin(3.141592653589793 * time)
  tau 0.5
end parameters
begin molecule types
  D()
end molecule types
begin seed species
  D() 0
end seed species
begin observables
  Molecules Dtot D()
end observables
begin reaction rules
  0 -> D() p delay=tau
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>1.5,n_steps=>3,atol=>1e-10,rtol=>1e-10})
"""
    rc, msg, data = _run_bng_cpp(tmp_path, "delay_sin_rxn", bngl_sin_rxn)
    assert rc == 0, msg
    assert data is not None
    assert data[-1, 1] == pytest.approx(2.0 / math.pi, rel=1e-6, abs=1e-6)

    # 3. delay(exp(3 * time), 0.5) on [0, 1.5] with coarse n_steps=3:
    #    Exact: 0.5 * exp(0) + (exp(3) - 1) / 3.
    bngl_exp = bngl_sin.replace("sin(3.141592653589793 * time)", "exp(3.0 * time)")
    rc, msg, data = _run_bng_cpp(tmp_path, "delay_exp", bngl_exp)
    assert rc == 0, msg
    assert data is not None
    exact_exp = 0.5 + (math.exp(3.0) - 1.0) / 3.0
    assert data[-1, 1] == pytest.approx(exact_exp, rel=1e-6, abs=1e-6)

    # 4. Event-mutated coefficient in time-dependent parameter inside delay():
    #    a=1 on [0, 0.5), event sets a=5 at t=0.5, p = a * sin(pi*time).
    #    Exact: int_0^0.5 sin(pi*u) du + int_0.5^1 5*sin(pi*u) du = 6 / pi.
    bngl_ev_sin = """
begin model
begin parameters
  a 1.0
  p a * sin(3.141592653589793 * time)
end parameters
begin molecule types
  D()
end molecule types
begin seed species
  D() 0
end seed species
begin observables
  Molecules Dtot D()
end observables
begin functions
  del_p() = delay(p, 0.5)
end functions
begin reaction rules
  0 -> D() del_p()
end reaction rules
begin bng3_events version 1
  event "boost_a"
  trigger: time >= 0.5
  initial_value: true
  persistent: true
  use_values_from_trigger_time: true
  assignment: a = 5.0
  end event
end bng3_events
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>1.5,n_steps=>3,atol=>1e-10,rtol=>1e-10})
"""
    rc, msg, data = _run_bng_cpp(tmp_path, "delay_ev_sin", bngl_ev_sin)
    assert rc == 0, msg
    assert data is not None
    assert data[-1, 1] == pytest.approx(6.0 / math.pi, rel=1e-6, abs=1e-6)


def test_delayed_reaction_preserves_mass_in_nonlinear_time_varying_compartment(
    tmp_path: Path,
) -> None:
    """Bug RT-2027-01-02-01 (compartment volume): delayed bimolecular reaction in a
    nonlinearly varying compartment must evaluate Vc(t - tau) exactly so completion
    flux matches initiation flux and exact mass conservation AB(1.5) == 10 - A(1.0) holds."""
    bngl = """
begin model
begin parameters
  Vc 1.0 + 9.0 * sin(3.141592653589793 * time)^2
  k 1.0
  tau 0.5
end parameters
begin compartments
  C 3 Vc
end compartments
begin molecule types
  A()
  B()
  AB()
end molecule types
begin seed species
  A()@C 10
  B()@C 10
end seed species
begin observables
  Molecules Atot A()@C
  Molecules ABtot AB()@C
end observables
begin reaction rules
  A()@C + B()@C -> AB()@C k delay=tau
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>1.5,n_steps=>3,atol=>1e-10,rtol=>1e-10})
"""
    rc, msg, data = _run_bng_cpp(tmp_path, "delay_comp_mass", bngl)
    assert rc == 0, msg
    assert data is not None
    idx_t1 = int(np.argmin(np.abs(data[:, 0] - 1.0)))
    a_at_1 = float(data[idx_t1, 1])
    ab_at_15 = float(data[-1, 2])
    assert ab_at_15 == pytest.approx(10.0 - a_at_1, rel=1e-6, abs=1e-6)
