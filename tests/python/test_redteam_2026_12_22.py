"""Regression tests for daily red-team pass 2026-12-22."""

from __future__ import annotations

import math

import pytest
import sympy as sp

import bionetgen
from bionetgen import _bionetgen_cpp as cpp
from bionetgen.modelapi.sympy_odes import export_sympy_odes, extract_odes_from_mexfile


def _load_bngl(source: str) -> bionetgen.BioNetGenModel:
    return bionetgen.BioNetGenModel(cpp.parse_string(source))


def test_sympy_odes_state_dependent_sign_matches_native_ode():
    """RT-2026-12-22-01: export_sympy_odes must support state-dependent sign()."""
    bngl = """
begin model
begin parameters
  k0 0.1
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 50
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  f() = k0 * (2 + sign(Atot - 30))
end functions
begin reaction rules
  A() -> B() f()
end reaction rules
end model
"""
    model = _load_bngl(bngl)
    so = export_sympy_odes(model)
    assert len(so.odes) == 2

    # Check exact sign() behavior at x > 0, x == 0, x < 0
    for a_val, expected_sign in [(50.0, 1.0), (30.0, 0.0), (10.0, -1.0)]:
        subs = {
            so.t: sp.Float(0.0),
            so.params[0]: sp.Float(0.1),
            so.species[0]: sp.Float(a_val),
            so.species[1]: sp.Float(0.0),
        }
        dB_sym = float(so.odes[1].subs(subs).evalf())
        expected = 0.1 * (2.0 + expected_sign) * a_val
        assert dB_sym == pytest.approx(expected, rel=1e-12, abs=1e-12)

    # Compare against native CVODE initial slope
    res = model.simulate(method="ode", t_end=1e-5, n_steps=1, rtol=1e-10, atol=1e-12)
    dB_nat = res.observables["Btot"][-1] / 1e-5
    dB_sym_init = float(
        so.odes[1]
        .subs(
            {
                so.t: sp.Float(0.0),
                so.params[0]: sp.Float(0.1),
                so.species[0]: sp.Float(50.0),
                so.species[1]: sp.Float(0.0),
            }
        )
        .evalf()
    )
    assert dB_sym_init == pytest.approx(dB_nat, rel=1e-3)


def test_sympy_odes_legacy_isnan_ternary_in_mex(tmp_path):
    """RT-2026-12-22-01: extract_odes_from_mexfile handles legacy inline isnan() sign ternaries."""
    mex_c = """
#define N_SPECIES 2
#define N_PARAMETERS 1
#define N_EXPRESSIONS 1
#define N_OBSERVABLES 1
#define N_RATELAWS 1
static void calc_expressions(const double *parameters, double *expressions) {
    expressions[0] = parameters[0];
}
static void calc_observables(const double *species, double *observables) {
    observables[0] = species[0];
}
static void calc_ratelaws(double t, const double *species, const double *expressions,
                          const double *observables, double *ratelaws) {
    ratelaws[0] = (expressions[0] * (2.0 + (isnan(observables[0] - 30.0) ? (observables[0] - 30.0) : ((observables[0] - 30.0) > 0.0 ? 1.0 : ((observables[0] - 30.0) < 0.0 ? -1.0 : 0.0))))) * species[0];
}
static void calc_species_deriv(double t, const double *species, double *dydt,
                               const double *expressions) {
    dydt[0] = -ratelaws[0];
    dydt[1] = ratelaws[0];
}
"""
    mex_path = tmp_path / "legacy_sign_mex.c"
    mex_path.write_text(mex_c, encoding="utf-8")
    so = extract_odes_from_mexfile(str(mex_path))
    for a_val, expected_sign in [(50.0, 1.0), (30.0, 0.0), (10.0, -1.0)]:
        subs = {
            so.t: sp.Float(0.0),
            so.params[0]: sp.Float(0.1),
            so.species[0]: sp.Float(a_val),
            so.species[1]: sp.Float(0.0),
        }
        dB_sym = float(so.odes[1].subs(subs).evalf())
        assert dB_sym == pytest.approx(0.1 * (2.0 + expected_sign) * a_val, rel=1e-12)
