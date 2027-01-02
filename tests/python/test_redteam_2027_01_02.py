"""Regression tests for daily red-team pass 2027-01-02 (Lanes 3 & 4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402


def _run_bng_cpp(
    tmp_path: Path, name: str, bngl: str
) -> tuple[int, str, np.ndarray | None]:
    bngl_path = tmp_path / f"{name}.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    out_dir = tmp_path / f"out_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        bionetgen.run(str(bngl_path), out=str(out_dir), suppress=True)
    except Exception as exc:
        return 1, str(exc), None
    gdat_path = out_dir / f"{name}.gdat"
    data = None
    if gdat_path.exists():
        lines = [
            line.strip()
            for line in gdat_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(lines) >= 2:
            data = np.array(
                [[float(tok) for tok in line.split()] for line in lines[1:]]
            )
    return 0, "", data


def test_delay_evaluates_nonlinear_time_dependent_parameters_exactly(
    tmp_path: Path,
) -> None:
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
    flux matches initiation flux and exact mass conservation AB(1.5) == 10 - A(1.0) holds.
    """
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


def test_event_trigger_rejects_non_invariant_dae_algebraic_denominator(
    tmp_path: Path,
) -> None:
    """Bug RT-2027-01-02-02 (DAE algebraic species): isProvablyStrictlyPositiveInvariant
    must not treat an algebraic species as conserved merely because no reaction modifies it.
    """
    bngl = """
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  X()
  Y()
  Z()
end molecule types
begin seed species
  X() 10
  Y() 10
  Z() 0
end seed species
begin observables
  Molecules Xobs X()
  Molecules Yobs Y()
  Molecules Zobs Z()
end observables
begin reaction rules
  X() -> 0 k
end reaction rules
begin bng3_events version 1
  event "e_pole"
  trigger: Xobs / (Yobs - 5.0) >= 100.0
  initial_value: true
  persistent: true
  use_values_from_trigger_time: true
  assignment: Zobs = 1
  end event
end bng3_events
end model
"""
    p = tmp_path / "dae_pole.bngl"
    p.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(p)
    model._algebraic_rules = [("Yobs", "Yobs - Xobs")]
    with pytest.raises(RuntimeError, match="bng3_events trigger"):
        model.simulate(t_end=2.0, n_steps=4)


def test_event_trigger_rejects_non_invariant_delayed_reaction_denominator(
    tmp_path: Path,
) -> None:
    """Bug RT-2027-01-02-02 (delayed reaction): reactant consumption at t and product
    arrival at t + tau break instantaneous conservation of A + B, so A + B - 5 crosses 0.
    """
    bngl = """
begin model
begin parameters
  k 10.0
  tau 1.0
end parameters
begin molecule types
  A()
  B()
  Z()
end molecule types
begin seed species
  A() 10
  B() 0
  Z() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ztot Z()
end observables
begin reaction rules
  A() -> B() k delay=tau
end reaction rules
begin bng3_events version 1
  event "e_del_pole"
  trigger: Btot / (Atot + Btot - 5.0) >= 1.0
  initial_value: true
  persistent: true
  use_values_from_trigger_time: true
  assignment: Ztot = 1
  end event
end bng3_events
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>2,n_steps=>4})
"""
    rc, msg, _ = _run_bng_cpp(tmp_path, "delayed_pole", bngl)
    assert rc != 0
    assert "bng3_events trigger" in msg

    # Positive control: instantaneous A -> B genuinely conserves A + B == 10 > 0.
    bngl_ok = (
        bngl.replace("delay=tau", "")
        .replace("Atot + Btot - 5.0", "Atot + Btot")
        .replace(">= 1.0", ">= 0.5")
    )
    rc_ok, msg_ok, data_ok = _run_bng_cpp(tmp_path, "conserved_ok", bngl_ok)
    assert rc_ok == 0, msg_ok
    assert data_ok is not None
    assert data_ok[-1, 3] == pytest.approx(1.0)


def test_steady_state_waits_for_full_delay_history_window(tmp_path: Path) -> None:
    """Bug RT-2027-01-02-03: steadyStateReached must verify constancy across the full
    delay window [t - maxDelay, t], not only the single endpoint t - delay."""
    bngl = """
begin model
begin parameters
  k 50.0
  tau 1.0
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 10
  B() 0
  C() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ctot C()
end observables
begin reaction rules
  A() -> B() k delay=tau
  B() -> C() k delay=tau
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>10.0,n_steps=>20,steady_state=>1})
"""
    rc, msg, data = _run_bng_cpp(tmp_path, "ss_delay_cascade", bngl)
    assert rc == 0, msg
    assert data is not None
    # Must NOT prematurely stop at t=1.5 with C=0 while all 10 molecules are in transit.
    assert data[-1, 0] >= 3.0
    assert data[-1, 3] == pytest.approx(10.0, rel=1e-4, abs=1e-4)
    # Once genuinely constant over a full delay window, steady_state still stops early.
    assert data[-1, 0] < 10.0


def _exact_binding_a_at_t(kf: float, kr: float, a0: float, t_end: float) -> float:
    """Exact closed-form solution for dA/dt = -kf*A^2 + kr*(a0 - A), A(0)=a0."""
    # Roots of -kf*A^2 - kr*A + kr*a0 = 0:
    disc = math.sqrt(kr * kr + 4.0 * kf * kr * a0)
    r1 = (-kr + disc) / (2.0 * kf)  # positive equilibrium A_eq
    r2 = (-kr - disc) / (2.0 * kf)  # negative root
    # (A - r1)/(A - r2) = ((a0 - r1)/(a0 - r2)) * exp(-kf * (r1 - r2) * t)
    ratio = ((a0 - r1) / (a0 - r2)) * math.exp(-kf * (r1 - r2) * t_end)
    return (r1 - r2 * ratio) / (1.0 - ratio)


@pytest.mark.parametrize(
    ("label", "fn_block", "rate_expr", "kf_expected"),
    [
        ("sum_k0_arrhenius", "", "k0 + Arrhenius(phi, Ea0)", 0.5 + 1.0),
        (
            "sum_two_arrhenius",
            "",
            "Arrhenius(phi, Ea0) + Arrhenius(phi, Ea1)",
            1.0 + math.exp(-1.0),
        ),
        (
            "user_func_compound_arrhenius",
            "begin functions\n  f_rate() = k0 + Arrhenius(phi, Ea0)\nend functions\n",
            "f_rate()",
            0.5 + 1.0,
        ),
    ],
)
def test_compound_arrhenius_expressions_preserve_energy_patterns(
    tmp_path: Path, label: str, fn_block: str, rate_expr: str, kf_expected: float
) -> None:
    """Bug RT-2027-01-02-04: compound expressions containing Arrhenius(phi, Ea) must
    lower every Arrhenius sub-expression with deltaG/phi/barriers rather than falling
    back to bare exp(-Ea)."""
    exact_a = _exact_binding_a_at_t(kf_expected, 0.5, 10.0, 2.0)
    for sparse in (0, 1):
        bngl = f"""
begin model
begin parameters
  k0 0.5
  phi 0.5
  Ea0 1.0
  Ea1 2.0
  G_AB -2.0
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 10
  B(a) 10
end seed species
begin observables
  Molecules Atot A(b)
  Molecules AB A(b!1).B(a!1)
end observables
begin energy patterns
  A(b!1).B(a!1) G_AB
end energy patterns
{fn_block}begin reaction rules
  A(b) + B(a) -> A(b!1).B(a!1) {rate_expr}
  A(b!1).B(a!1) -> A(b) + B(a) 0.5
end reaction rules
end model
generate_network({{overwrite=>1}})
simulate({{method=>"ode",t_end=>2.0,n_steps=>4,atol=>1e-10,rtol=>1e-10,sparse=>{sparse}}})
"""
        rc, msg, data = _run_bng_cpp(tmp_path, f"carr_{label}_sp{sparse}", bngl)
        assert rc == 0, msg
        assert data is not None
        assert data[-1, 1] == pytest.approx(exact_a, rel=1e-6, abs=1e-6)


def test_compound_arrhenius_with_dynamic_observable_and_event_mutated_energy(
    tmp_path: Path,
) -> None:
    """Bug RT-2027-01-02-04 (dynamic/event): compound Arrhenius expressions referencing
    observables or event-mutated energy parameters must preserve Boltzmann kinetics."""
    # Event mutates G_AB from 0.0 to -4.0 at t = 1.0 in k0 + Arrhenius(phi, Ea0).
    # For t >= 1: kf = 0.5 + exp(-(1.0 + 0.5*(-4.0))) = 0.5 + exp(1.0).
    kf_after = 0.5 + math.exp(1.0)
    kr = 0.5
    disc = math.sqrt(kr * kr + 4.0 * kf_after * kr * 10.0)
    a_eq_exact = (-kr + disc) / (2.0 * kf_after)
    bngl_ev = """
begin model
begin parameters
  k0 0.5
  phi 0.5
  Ea0 1.0
  G_AB 0.0
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 10
  B(a) 10
end seed species
begin observables
  Molecules Atot A(b)
  Molecules AB A(b!1).B(a!1)
end observables
begin energy patterns
  A(b!1).B(a!1) G_AB
end energy patterns
begin reaction rules
  A(b) + B(a) -> A(b!1).B(a!1) k0 + Arrhenius(phi, Ea0)
  A(b!1).B(a!1) -> A(b) + B(a) 0.5
end reaction rules
begin bng3_events version 1
  event "change_G"
  trigger: time >= 1.0
  initial_value: true
  persistent: true
  use_values_from_trigger_time: true
  assignment: G_AB = -4.0
  end event
end bng3_events
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>20.0,n_steps=>20,atol=>1e-10,rtol=>1e-10})
"""
    rc, msg, data = _run_bng_cpp(tmp_path, "carr_ev", bngl_ev)
    assert rc == 0, msg
    assert data is not None
    assert data[-1, 1] == pytest.approx(a_eq_exact, rel=1e-5, abs=1e-5)

    # Observable-dependent conditional containing Arrhenius(phi, Ea0) with G_AB = -2.0:
    # Since Atot > 0 always, `if(Atot > 0, Arrhenius(phi, Ea0), 0.0)` equals Arrhenius(phi, Ea0)
    # with kf = exp(-(1.0 + 0.5*(-2.0))) = 1.0.
    exact_a_if = _exact_binding_a_at_t(1.0, 0.5, 10.0, 2.0)
    bngl_if = """
begin model
begin parameters
  phi 0.5
  Ea0 1.0
  G_AB -2.0
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 10
  B(a) 10
end seed species
begin observables
  Molecules Atot A(b)
  Molecules AB A(b!1).B(a!1)
end observables
begin energy patterns
  A(b!1).B(a!1) G_AB
end energy patterns
begin reaction rules
  A(b) + B(a) -> A(b!1).B(a!1) if(Atot > 0, Arrhenius(phi, Ea0), 0.0)
  A(b!1).B(a!1) -> A(b) + B(a) 0.5
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>2.0,n_steps=>4,atol=>1e-10,rtol=>1e-10})
"""
    rc_if, msg_if, data_if = _run_bng_cpp(tmp_path, "carr_if", bngl_if)
    assert rc_if == 0, msg_if
    assert data_if is not None
    assert data_if[-1, 1] == pytest.approx(exact_a_if, rel=1e-6, abs=1e-6)
