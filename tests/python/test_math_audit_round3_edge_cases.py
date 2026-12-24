"""Regression tests for Round-3 math audit edge cases (strictly disjoint from PRs #1095/#1096)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import bionetgen
from bionetgen.atomizer.modern.events import (
    _quadratic_crossing_time,
    _quadratic_state_at_time,
)
from bionetgen.atomizer.modern.writer import _safe_numeric_expression
from bionetgen.scan import _scan_values


def _load_bngl(tmp_path: Path, bngl: str, name: str = "model.bngl"):
    model_path = tmp_path / name
    model_path.write_text(bngl, encoding="utf-8")
    return bionetgen.load(model_path)


# ---------------------------------------------------------------------------
# 1. TfunTable::interpolate overflow & exact-knot NaN regression
# ---------------------------------------------------------------------------


def test_tfun_interpolate_wide_time_and_value_spans(tmp_path: Path) -> None:
    """Linear TFUN interpolation must not overflow v1-v0 or yield NaN at exact knots."""
    tfun_wide_v = tmp_path / "wide_v.tfun"
    tfun_wide_v.write_text("-1.0 -1e308\n1.0 1e308\n", encoding="utf-8")

    # Exact knot at t=-1.0 previously computed -1e308 + 0.0 * (+inf) = NaN.
    # Midpoint t=0.0 previously computed -1e308 + 0.5 * (+inf) = +inf.
    # Multiplying by 0.0 turns NaN or +-inf into NaN, while any finite value gives 0.0.
    bngl_mid = f"""
    begin model
    begin parameters
        k 1.0
    end parameters
    begin molecule types
        A()
    end molecule types
    begin seed species
        A() 0
    end seed species
    begin observables
        Molecules A_obs A()
    end observables
    begin functions
        f_mid() = 1.0 + 0.0 * TFUN('{tfun_wide_v.name}', time)
    end functions
    begin reaction rules
        0 -> A() f_mid()
    end reaction rules
    end model
    """
    model = _load_bngl(tmp_path, bngl_mid, "wide_v.bngl")
    res = model.simulate(method="ode", t_start=-1.0, t_end=0.0, n_steps=4)
    vals = res.observables["A_obs"]
    assert np.all(np.isfinite(vals))
    assert vals[-1] == pytest.approx(1.0, rel=1e-6)


def test_tfun_interpolate_wide_time_span(tmp_path: Path) -> None:
    """Linear TFUN interpolation across [-1e308, 1e308] time span must not overflow t1-t0."""
    tfun_wide_t = tmp_path / "wide_t.tfun"
    tfun_wide_t.write_text("-1e308 10.0\n1e308 30.0\n", encoding="utf-8")

    bngl = f"""
    begin model
    begin parameters
        k 1.0
    end parameters
    begin molecule types
        A()
    end molecule types
    begin seed species
        A() 0
    end seed species
    begin observables
        Molecules A_obs A()
    end observables
    begin functions
        f_t() = TFUN('{tfun_wide_t.name}', time)
    end functions
    begin reaction rules
        0 -> A() f_t()
    end reaction rules
    end model
    """
    model = _load_bngl(tmp_path, bngl, "wide_t.bngl")
    res = model.simulate(method="ode", t_start=0.0, t_end=1.0, n_steps=2)
    vals = res.observables["A_obs"]
    assert np.all(np.isfinite(vals))
    # Midpoint of [-1e308, 1e308] is 0.0 -> value 20.0 (before fix: t1-t0=inf -> alpha=0 -> 10.0).
    assert vals[-1] == pytest.approx(20.0, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. NFnext constantExpression short-circuiting & NaN propagation
# ---------------------------------------------------------------------------


def test_nfnext_constant_expression_short_circuit_and_if(tmp_path: Path) -> None:
    """NFnext lowering must short-circuit dead branches and support rint in inline rule rates."""
    bngl = """
    begin model
    begin parameters
        x 2.5
    end parameters
    begin molecule types
        A()
    end molecule types
    begin seed species
        A() 20
    end seed species
    begin observables
        Molecules A_obs A()
    end observables
    begin reaction rules
        A() -> 0 if(1, 2.0, 1/0) + (0 && (1/0)) + (1 || (1/0)) + rint(x)
    end reaction rules
    end model
    """
    model = _load_bngl(tmp_path, bngl, "nfnext_sc.bngl")
    res = model.simulate(method="nf", t_end=0.5, n_steps=5, seed=7)
    assert np.all(np.isfinite(res.observables["A_obs"]))
    assert res.observables["A_obs"][0] == pytest.approx(20.0)


def test_nfcore_rint_round_half_up_and_short_circuit(tmp_path: Path) -> None:
    """NFcore compiled-model rate evaluation must use round-half-up rint and short-circuit if."""
    bngl = """
    begin model
    begin parameters
        x 2.5
    end parameters
    begin molecule types
        A()
    end molecule types
    begin seed species
        A() 0
    end seed species
    begin observables
        Molecules A_obs A()
    end observables
    begin reaction rules
        0 -> A() if(1, rint(x), 1/0)
    end reaction rules
    end model
    """
    model = _load_bngl(tmp_path, bngl, "nfcore_rint.bngl")
    res = model.simulate(method="nfcore", t_end=100.0, n_steps=1, seed=42)
    # rint(2.5) == floor(2.5 + 0.5) == 3.0 -> Poisson(300) (~260..340), NOT 2.0 -> Poisson(200).
    assert res.observables["A_obs"][-1] > 260.0


# ---------------------------------------------------------------------------
# 3. bionetgen.scan._scan_values overflow & exact endpoints
# ---------------------------------------------------------------------------


def test_scan_values_wide_linear_and_log_bounds() -> None:
    """_scan_values must not overflow upper-lower or drift endpoints on extreme ranges."""
    lin = _scan_values(min=-1e308, max=1e308, n_points=3, log_scale=False)
    assert np.all(np.isfinite(lin))
    assert lin[0] == -1e308
    assert lin[1] == pytest.approx(0.0, abs=1e295)
    assert lin[2] == 1e308

    lin1 = _scan_values(min=3.5, max=9.5, n_points=1, log_scale=False)
    assert lin1.tolist() == [3.5]

    log_vals = _scan_values(min=1e-308, max=1e308, n_points=3, log_scale=True)
    assert np.all(np.isfinite(log_vals))
    assert log_vals[0] == 1e-308
    assert log_vals[1] == pytest.approx(1.0, rel=1e-12)
    assert log_vals[2] == 1e308

    log1 = _scan_values(min=1e-12, max=1e12, n_points=1, log_scale=True)
    assert log1.tolist() == [1e-12]


# ---------------------------------------------------------------------------
# 5. Modern Atomizer writer._safe_numeric_expression rint round-half-up parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("rint(0.5)", 1.0),
        ("rint(2.5)", 3.0),
        ("rint(3.5)", 4.0),
        ("rint(-0.5)", 0.0),
        ("rint(-1.5)", -1.0),
        ("rint(-2.5)", -2.0),
    ],
)
def test_writer_safe_numeric_expression_rint_round_half_up(
    expr: str, expected: float
) -> None:
    """_safe_numeric_expression must use BNGL round-half-up floor(x + 0.5), not banker's round."""
    assert _safe_numeric_expression(expr, {}) == expected


# ---------------------------------------------------------------------------
# 6. Modern Atomizer events._quadratic_state_at_time & _quadratic_crossing_time
# ---------------------------------------------------------------------------


def test_quadratic_crossing_time_equilibrium_initial_no_zerodiv() -> None:
    """Starting at either equilibrium root must return None, not raise ZeroDivisionError."""
    # dx/dt = x^2 - 3x + 2 = (x - 1)(x - 2); roots are first=2.0, second=1.0.
    assert _quadratic_crossing_time(1.0, 1.5, 1.0, -3.0, 2.0) is None
    assert _quadratic_crossing_time(2.0, 1.5, 1.0, -3.0, 2.0) is None


def test_quadratic_discriminant_overflow_returns_none() -> None:
    """Overflowing linear^2 must return None rather than falling into the repeated-root branch."""
    assert _quadratic_state_at_time(1.0, 1e190, 1e200, 1e190, 1.0) is None
    assert _quadratic_crossing_time(1.0, 2.0, 1e190, 1e200, 1e190) is None


def test_quadratic_citardauq_avoids_catastrophic_cancellation() -> None:
    """Small root of dx/dt = -x^2 - 1e8*x + 1 must remain accurate without cancellation."""
    a, b, c = -1.0, -1e8, 1.0
    # Analytic equilibrium is (-b - sqrt(b^2 - 4ac))/(2a) ≈ 1e-8.
    # At t = 1e-6 (>> 1/1e8), state must be within 1e-6 relative error of equilibrium ~1e-8.
    state = _quadratic_state_at_time(0.0, a, b, c, 1e-6)
    assert state is not None
    assert math.isclose(state, 1e-8, rel_tol=1e-6)

    # Crossing half-way to equilibrium (0.5e-8) takes ~ln(2) / 1e8 seconds.
    t_half = _quadratic_crossing_time(0.0, 0.5e-8, a, b, c)
    assert t_half is not None
    assert math.isclose(t_half, math.log(2.0) / 1e8, rel_tol=1e-5)

    # Large root*time where exp(root*time) overflows on a converging trajectory
    # must return the stable equilibrium rather than None.
    state_asymp = _quadratic_state_at_time(0.0, a, b, c, 1e-4)
    assert state_asymp is not None
    assert math.isclose(state_asymp, 1e-8, rel_tol=1e-6)


def test_quadratic_post_blowup_and_pole_crossing_return_none() -> None:
    """Riccati helpers must return None after finite-time blow-up or across a blow-up pole."""
    # Distinct roots: dx/dt = x^2 - 1, x(0) = 2 blows up at t = ln(3)/2 ~ 0.5493.
    assert _quadratic_state_at_time(2.0, 1.0, 0.0, -1.0, 1.0) is None
    assert _quadratic_crossing_time(2.0, -2.0, 1.0, 0.0, -1.0) is None

    # Repeated root: dx/dt = (x - 1)^2, x(0) = 2 blows up at t = 1.0.
    assert _quadratic_state_at_time(2.0, 1.0, -2.0, 1.0, 2.0) is None
    assert _quadratic_crossing_time(2.0, 0.0, 1.0, -2.0, 1.0) is None


# ---------------------------------------------------------------------------
# 7. SbmlUnitWriter rejects non-finite relativeFactor on extreme base exponents
# ---------------------------------------------------------------------------


def test_sbml_unit_writer_rejects_underflowing_base_exponent(tmp_path: Path) -> None:
    """Exporting a unit whose baseFactor^exponent underflows to 0 must fail closed, not emit inf."""
    bngl = """
    setOption("units", "permissive")
    begin model
    begin parameters
        k 1.0 [(1e308*L^105)*(1e308*L^105)]
        k_deg 1.0 [s^-1]
    end parameters
    begin molecule types
        A()
    end molecule types
    begin seed species
        A() 10 [item]
    end seed species
    begin observables
        Molecules A_obs A()
    end observables
    begin reaction rules
        A() -> 0 k_deg
    end reaction rules
    end model
    """
    model = _load_bngl(tmp_path, bngl, "sbml_unit.bngl")
    model.generate_network()
    with pytest.raises((RuntimeError, ValueError)):
        model.write_sbml(str(tmp_path / "out.xml"))
