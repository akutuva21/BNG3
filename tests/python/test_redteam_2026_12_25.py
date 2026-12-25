"""Regression tests for daily red-team pass (2026-12-25)."""

from __future__ import annotations

import math

import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402
from bionetgen import _bionetgen_cpp as _cpp  # noqa: E402


def _load_bngl(source: str) -> bionetgen.BioNetGenModel:
    return bionetgen.BioNetGenModel(_cpp.parse_string(source))


def test_monomer_intramolecular_bond_isomers_distinct():
    """RT-2026-12-25-01: M==1 CanonKey must encode intramolecular bonds."""
    k1 = 0.5
    k2 = 0.3
    a0 = 10.0
    bngl = f"""
begin model
begin parameters
  k1 {k1}
  k2 {k2}
end parameters
begin molecule types
  A(a,b,c,d)
end molecule types
begin seed species
  A(a,b,c,d) {a0}
end seed species
begin observables
  Molecules IsoAB_CD A(a!1,b!1,c!2,d!2)
  Molecules IsoAC_BD A(a!1,c!1,b!2,d!2)
end observables
begin reaction rules
  R1: A(a,b) -> A(a!1,b!1) k1
  R2: A(c,d) -> A(c!1,d!1) k1
  R3: A(a,c) -> A(a!1,c!1) k2
  R4: A(b,d) -> A(b!1,d!1) k2
end reaction rules
end model
"""
    model = _load_bngl(bngl)
    model.generate_network()
    assert len(model.species) == 7
    assert len(model.reactions) == 8

    t_end = 2.0
    res = model.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-12)
    r_tot = 2.0 * (k1 + k2)
    exact_ab_cd = (
        2.0
        * a0
        * k1
        * k1
        / (r_tot - k1)
        * ((1.0 - math.exp(-k1 * t_end)) / k1 - (1.0 - math.exp(-r_tot * t_end)) / r_tot)
    )
    exact_ac_bd = (
        2.0
        * a0
        * k2
        * k2
        / (r_tot - k2)
        * ((1.0 - math.exp(-k2 * t_end)) / k2 - (1.0 - math.exp(-r_tot * t_end)) / r_tot)
    )
    assert float(res.observables["IsoAB_CD"][-1]) == pytest.approx(exact_ab_cd, rel=1e-6)
    assert float(res.observables["IsoAC_BD"][-1]) == pytest.approx(exact_ac_bd, rel=1e-6)


def test_monomer_intramolecular_duplicate_sites_detailed_balance():
    """RT-2026-12-25-01: reversible A(b,b,c,c) isomers preserve detailed balance."""
    kf = 0.5
    kr = 0.2
    a0 = 10.0
    bngl = f"""
begin model
begin parameters
  kf {kf}
  kr {kr}
end parameters
begin molecule types
  A(b,b,c,c)
end molecule types
begin seed species
  A(b,b,c,c) {a0}
end seed species
begin observables
  Molecules BB_CC A(b!1,b!1,c!2,c!2)
  Molecules BC_BC A(b!1,b!2,c!1,c!2)
end observables
begin reaction rules
  A(b,b) <-> A(b!1,b!1) kf, kr
  A(c,c) <-> A(c!1,c!1) kf, kr
  A(b,c) <-> A(b!1,c!1) kf, kr
end reaction rules
end model
"""
    model = _load_bngl(bngl)
    model.generate_network()
    assert len(model.species) == 6
    assert len(model.reactions) == 12

    res = model.simulate(method="ode", t_end=50.0, n_steps=50, rtol=1e-10, atol=1e-12)
    # Exact Boltzmann equilibrium weights relative to unbound A(b,b,c,c) (weight 1):
    # BB: K, CC: K, BC: 4*K, BB_CC: K^2, BC_BC: 2*K^2 where K = kf/kr.
    # Observable multiplicities: BB_CC has 4 embeddings, BC_BC has 2 embeddings.
    k_eq = kf / kr
    z = 1.0 + 6.0 * k_eq + 3.0 * k_eq * k_eq
    exact_bb_cc_obs = 4.0 * a0 * (k_eq * k_eq) / z
    exact_bc_bc_obs = 2.0 * a0 * (2.0 * k_eq * k_eq) / z
    assert float(res.observables["BB_CC"][-1]) == pytest.approx(exact_bb_cc_obs, rel=1e-5)
    assert float(res.observables["BC_BC"][-1]) == pytest.approx(exact_bc_bc_obs, rel=1e-5)


def test_monomer_intramolecular_state_distinguished_isomers():
    """RT-2026-12-25-01: state-distinguished duplicate sites with self-bonds do not collide."""
    bngl = """
begin model
begin parameters
  k 0.5
end parameters
begin molecule types
  A(x~u~p,x~u~p,y,z)
end molecule types
begin seed species
  A(x~u,x~p,y,z) 10
end seed species
begin observables
  Molecules Iso1 A(x~u!1,x~p!2,y!1,z!2)
  Molecules Iso2 A(x~u!1,x~p!2,y!2,z!1)
end observables
begin reaction rules
  R1: A(x~u,y) -> A(x~u!1,y!1) k
  R2: A(x~p,z) -> A(x~p!1,z!1) k
  R3: A(x~u,z) -> A(x~u!1,z!1) k
  R4: A(x~p,y) -> A(x~p!1,y!1) k
end reaction rules
end model
"""
    model = _load_bngl(bngl)
    model.generate_network()
    assert len(model.species) == 7
    assert len(model.reactions) == 8

    res = model.simulate(method="ode", t_end=3.0, n_steps=30, rtol=1e-10, atol=1e-12)
    iso1 = float(res.observables["Iso1"][-1])
    iso2 = float(res.observables["Iso2"][-1])
    assert iso1 > 2.0
    assert iso1 == pytest.approx(iso2, rel=1e-6)


def test_prefix_compartment_distinct_reactants_not_collapsed_to_homodimer():
    """RT-2026-12-25-02: distinct prefix compartments must not trigger symmetric half-loop."""
    k = 0.5
    a_ec0 = 10.0
    a_pm0 = 20.0
    bngl_prefix = f"""
begin model
begin parameters
  k {k}
end parameters
begin compartments
  EC 3 1
  PM 2 1 EC
end compartments
begin molecule types
  A(s~u~p)
end molecule types
begin seed species
  @EC:A(s~u) {a_ec0}
  @PM:A(s~u) {a_pm0}
end seed species
begin observables
  Molecules Ap_EC @EC:A(s~p)
  Molecules Ap_PM @PM:A(s~p)
end observables
begin reaction rules
  @EC:A(s~u) + @PM:A(s~u) -> @EC:A(s~p) + @PM:A(s~p) k
end reaction rules
end model
"""
    bngl_suffix = bngl_prefix.replace(
        "@EC:A(s~u) + @PM:A(s~u) -> @EC:A(s~p) + @PM:A(s~p) k",
        "A(s~u)@EC + A(s~u)@PM -> A(s~p)@EC + A(s~p)@PM k",
    )
    m_pref = _load_bngl(bngl_prefix)
    m_pref.generate_network()
    assert len(m_pref.species) == 4
    assert len(m_pref.reactions) == 1

    t_end = 0.2
    r_pref = m_pref.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-12)
    r_suff = _load_bngl(bngl_suffix).simulate(
        method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-12
    )
    # Exact closed form for dX/dt = k*(a0 - X)*(b0 - X), b0 > a0:
    e_term = math.exp((a_pm0 - a_ec0) * k * t_end)
    exact_x = a_ec0 * a_pm0 * (e_term - 1.0) / (a_pm0 * e_term - a_ec0)
    assert float(r_pref.observables["Ap_EC"][-1]) == pytest.approx(exact_x, rel=1e-6)
    assert float(r_pref.observables["Ap_PM"][-1]) == pytest.approx(exact_x, rel=1e-6)
    assert float(r_pref.observables["Ap_PM"][-1]) == pytest.approx(
        float(r_suff.observables["Ap_PM"][-1]), rel=1e-6
    )


def test_prefix_compartment_qualified_and_unqualified_reactants():
    """RT-2026-12-25-02: prefix-qualified + unqualified reactants match both compartments."""
    bngl_compiled = """
begin model
begin parameters
  k 0.5
end parameters
begin compartments
  EC 3 1
  PM 2 1 EC
end compartments
begin molecule types
  A(s~u~p)
end molecule types
begin seed species
  @EC:A(s~u) 10
  @PM:A(s~u) 20
end seed species
begin observables
  Molecules Ap_EC @EC:A(s~p)
  Molecules Ap_PM @PM:A(s~p)
end observables
begin reaction rules
  @EC:A(s~u) + A(s~u) -> @EC:A(s~p) + A(s~p) k
end reaction rules
end model
"""
    bngl_legacy = bngl_compiled.replace(
        "@EC:A(s~u) + A(s~u) -> @EC:A(s~p) + A(s~p) k",
        "@EC:A(s~u) + A(s~u) -> @EC:A(s~p) + A(s~p) k DeleteMolecules",
    )
    m_comp = _load_bngl(bngl_compiled)
    m_comp.generate_network()
    assert len(m_comp.species) == 4
    assert len(m_comp.reactions) == 2

    r_comp = m_comp.simulate(method="ode", t_end=0.2, n_steps=20, rtol=1e-10, atol=1e-12)
    r_leg = _load_bngl(bngl_legacy).simulate(
        method="ode", t_end=0.2, n_steps=20, rtol=1e-10, atol=1e-12
    )
    assert float(r_comp.observables["Ap_PM"][-1]) > 5.0
    assert float(r_comp.observables["Ap_EC"][-1]) == pytest.approx(
        float(r_leg.observables["Ap_EC"][-1]), rel=1e-6
    )
    assert float(r_comp.observables["Ap_PM"][-1]) == pytest.approx(
        float(r_leg.observables["Ap_PM"][-1]), rel=1e-6
    )


def test_prefix_compartment_same_compartment_homodimer_preserves_symmetry():
    """RT-2026-12-25-02: identical prefix compartments preserve homodimer 0.5 symmetry factor."""
    k = 0.5
    a0 = 10.0
    t_end = 1.0
    bngl = f"""
begin model
begin parameters
  k {k}
end parameters
begin compartments
  EC 3 1
end compartments
begin molecule types
  A(s~u~p)
end molecule types
begin seed species
  @EC:A(s~u) {a0}
end seed species
begin observables
  Molecules Ap @EC:A(s~p)
end observables
begin reaction rules
  @EC:A(s~u) + @EC:A(s~u) -> @EC:A(s~p) + @EC:A(s~p) k
end reaction rules
end model
"""
    model = _load_bngl(bngl)
    res = model.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-12)
    # With symmetry factor 0.5: d[Au]/dt = -2 * (0.5 * k) * Au^2 = -k * Au^2
    exact_ap = a0 - a0 / (1.0 + a0 * k * t_end)
    assert float(res.observables["Ap"][-1]) == pytest.approx(exact_ap, rel=1e-6)
