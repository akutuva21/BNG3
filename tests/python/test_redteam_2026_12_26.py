"""Regression tests for daily red-team pass 2026-12-26."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import bionetgen


def _load_bngl(tmp_path: Path, text: str, name: str = "model.bngl"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return bionetgen.load(str(p))


def _run_actions(tmp_path: Path, text: str, name: str = "model.bngl"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    bionetgen.run(str(p), out=str(tmp_path), suppress=True)
    gdat = tmp_path / f"{p.stem}.gdat"
    lines = [
        line.strip()
        for line in gdat.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    header = lines[0].lstrip("#").split()
    data = np.array(
        [[float(x) for x in line.split()] for line in lines[1:]], dtype=float
    )
    return header, data


# ---------------------------------------------------------------------------
# RT-2026-12-26-01: NFcore SpeciesObservable prefix-compartment count relations
#                   matching zero occurrences + CountUnique unsatisfied term break
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["nfcore", "nfnext"])
def test_nfcore_species_obs_prefix_compartment_zero_count_relations(
    tmp_path: Path, method: str
):
    """Species observables with prefix compartment and zero-matching count relations
    (==0, <=0, <1, !=1) must count complexes in other compartments as having 0 matches,
    matching BNG2.pl, native NFsim, ODE, SSA, and NFnext."""
    bngl = """
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  kf 0.02
  kr 0.2
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
end compartments
begin molecule types
  A(b)
  B(a,c)
end molecule types
begin seed species
  @EC:A(b) 150
  @EC:B(a,c) 80
  @PM:A(b) 150
  @PM:B(a,c) 80
end seed species
begin observables
  Species A0_eq @EC:A()==0
  Species A0_le @EC:A()<=0
  Species A0_lt @EC:A()<1
  Species A_ne1 @EC:A()!=1
  Species A2_ec @EC:A()==2
end observables
begin reaction rules
  @EC:A(b) + @EC:B(a) <-> @EC:A(b!1).B(a!1) kf, kr
  @EC:A(b) + @EC:B(c) <-> @EC:A(b!1).B(c!1) kf, kr
  @PM:A(b) + @PM:B(a) <-> @PM:A(b!1).B(a!1) kf, kr
  @PM:A(b) + @PM:B(c) <-> @PM:A(b!1).B(c!1) kf, kr
end reaction rules
end model
"""
    m_ode = _load_bngl(tmp_path, bngl, "ode.bngl")
    m_ode.generate_network()
    df_ode = m_ode.simulate(method="ode", t_end=2.0, n_steps=4).to_dataframe()

    # Exact t=0 counts: @EC:B(80) + @PM:A(150) + @PM:B(80) = 310 for ==0, <=0, <1, !=1
    for col in ("A0_eq", "A0_le", "A0_lt", "A_ne1"):
        assert df_ode[col].iloc[0] == pytest.approx(310.0)

    vals_t0 = []
    vals_end = []
    cols = ["A0_eq", "A0_le", "A0_lt", "A_ne1", "A2_ec"]
    for seed in range(1, 13):
        m = _load_bngl(tmp_path, bngl, f"{method}_{seed}.bngl")
        df = m.simulate(method=method, t_end=2.0, n_steps=4, seed=seed).to_dataframe()
        vals_t0.append(df[cols].iloc[0].to_numpy())
        vals_end.append(df[cols].iloc[-1].to_numpy())

    # t=0 is exact (deterministic initial state)
    assert np.allclose(vals_t0[0], [310.0, 310.0, 310.0, 310.0, 0.0], atol=0.0)
    mean_end = np.mean(vals_end, axis=0)
    se_end = np.std(vals_end, axis=0) / np.sqrt(len(vals_end))
    ode_end = df_ode[cols].iloc[-1].to_numpy()
    for i, col in enumerate(cols):
        tol = max(5.0 * se_end[i] + 3.0, 0.08 * max(ode_end[i], 10.0))
        assert (
            abs(mean_end[i] - ode_end[i]) <= tol
        ), f"{method} {col}: mean={mean_end[i]:.2f}±{se_end[i]:.2f} vs ode={ode_end[i]:.2f}"


@pytest.mark.parametrize("method", ["nfcore", "nfnext"])
def test_nfcore_species_obs_prefix_compartment_zero_relation_in_local_function(
    tmp_path: Path, method: str
):
    """A Species observable with prefix compartment and ==0 relation evaluated in a
    local function must also evaluate to 1 on complexes in other compartments."""
    bngl = """
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  k0 0.3
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
end compartments
begin molecule types
  A(s~u~p)
end molecule types
begin seed species
  @EC:A(s~u) 100
  @PM:A(s~u) 100
end seed species
begin observables
  Species NoEC_A @EC:A()==0
  Molecules Ap_ec @EC:A(s~p)
  Molecules Ap_pm @PM:A(s~p)
end observables
begin functions
  f_rate(x) = k0 * (1 + 3 * NoEC_A(x))
end functions
begin reaction rules
  %x::A(s~u) -> A(s~p) f_rate(x)
end reaction rules
end model
"""
    # Exact analytical:
    # - @EC:A(s~u) has NoEC_A(x)=0 => k_ec = 0.3 => Ap_ec(1.5) = 100*(1 - exp(-0.45)) = 36.237
    # - @PM:A(s~u) has NoEC_A(x)=1 => k_pm = 1.2 => Ap_pm(1.5) = 100*(1 - exp(-1.8)) = 83.470
    m_ode = _load_bngl(tmp_path, bngl, "lf_ode.bngl")
    m_ode.generate_network()
    df_ode = m_ode.simulate(method="ode", t_end=1.5, n_steps=3).to_dataframe()
    assert df_ode["Ap_ec"].iloc[-1] == pytest.approx(
        100.0 * (1.0 - np.exp(-0.45)), rel=1e-3
    )
    assert df_ode["Ap_pm"].iloc[-1] == pytest.approx(
        100.0 * (1.0 - np.exp(-1.8)), rel=1e-3
    )

    vals = []
    for seed in range(1, 17):
        m = _load_bngl(tmp_path, bngl, f"lf_{method}_{seed}.bngl")
        df = m.simulate(method=method, t_end=1.5, n_steps=3, seed=seed).to_dataframe()
        vals.append([df["Ap_ec"].iloc[-1], df["Ap_pm"].iloc[-1]])
    mean = np.mean(vals, axis=0)
    se = np.std(vals, axis=0) / np.sqrt(len(vals))
    expected = np.array([df_ode["Ap_ec"].iloc[-1], df_ode["Ap_pm"].iloc[-1]])
    for i, label in enumerate(("Ap_ec", "Ap_pm")):
        assert abs(mean[i] - expected[i]) <= max(
            5.0 * se[i] + 3.0, 0.08 * expected[i]
        ), f"{method} {label}: mean={mean[i]:.2f}±{se[i]:.2f} vs exact={expected[i]:.2f}"


# ---------------------------------------------------------------------------
# RT-2026-12-26-02: NetGen species-level prefix transport combined with
#                   molecule-level edits must not collapse to 1 embedding/species
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,rule,seed,obs",
    [
        (
            "3d_vol_transport_state_change_sym_dimer",
            "@EC:A(s~0) -> @CP:A(s~1) k",
            "@EC:A(b!1,s~0).A(b!1,s~0) 100",
            "A_cp",
        ),
        (
            "2d_surf_transport_state_change_sym_dimer",
            "@PM:R(s~0) -> @ENM:R(s~1) k",
            "@PM:R(a!1,s~0).R(a!1,s~0) 100",
            "R_enm",
        ),
    ],
)
def test_netgen_species_transport_with_state_change_preserves_multiplicity(
    tmp_path: Path, case_name: str, rule: str, seed: str, obs: str
):
    """Species-level prefix transport combined with a molecule-level state change
    (@EC:A(s~0) -> @CP:A(s~1) or @PM:R(s~0) -> @ENM:R(s~1)) has a non-empty
    reaction center and must fire at 2*k on a symmetric dimer (matching BNG2.pl,
    NFnext, and NFcore), not 1*k."""
    bngl = f"""
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  V_cp 5.0
  V_enm 1.0
  V_en 0.5
  k 0.6
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
  CP 3 V_cp PM
  ENM 2 V_enm CP
  EN 3 V_en ENM
end compartments
begin molecule types
  A(b,s~0~1)
  R(a,s~0~1)
end molecule types
begin seed species
  {seed}
end seed species
begin observables
  Molecules A_cp @CP:A()
  Molecules R_enm @ENM:R()
end observables
begin reaction rules
  {rule}
end reaction rules
end model
"""
    m = _load_bngl(tmp_path, bngl, f"{case_name}.bngl")
    m.generate_network()
    df = m.simulate(method="ode", t_end=2.0, n_steps=4).to_dataframe()
    # Exact analytical (and BNG2.pl): 200 * (1 - exp(-2 * 0.6 * 2.0)) = 181.856408
    exact = 200.0 * (1.0 - np.exp(-2.0 * 0.6 * 2.0))
    assert df[obs].iloc[-1] == pytest.approx(exact, rel=1e-4)


def test_netgen_species_transport_with_state_change_generates_all_asymmetric_products(
    tmp_path: Path,
):
    """On an asymmetric dimer @EC:A(b!1,s~0,t~0).A(b!1,s~0,t~1), @EC:A(s~0) -> @CP:A(s~1)
    must generate BOTH distinct phosphorylated transported isomers (not drop the second).
    """
    bngl = """
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  V_cp 5.0
  k 0.6
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
  CP 3 V_cp PM
end compartments
begin molecule types
  A(b,s~0~1,t~0~1)
end molecule types
begin seed species
  @EC:A(b!1,s~0,t~0).A(b!1,s~0,t~1) 100
end seed species
begin observables
  Molecules P_t0 @CP:A(s~1,t~0)
  Molecules P_t1 @CP:A(s~1,t~1)
end observables
begin reaction rules
  @EC:A(s~0) -> @CP:A(s~1) k
end reaction rules
end model
"""
    m = _load_bngl(tmp_path, bngl, "asym_iso.bngl")
    m.generate_network()
    assert len(m.species) == 3
    assert len(m.reactions) == 2
    df = m.simulate(method="ode", t_end=2.0, n_steps=4).to_dataframe()
    # Each branch takes half of the total flux (total rate = 2*k => each product = 50*(1 - exp(-2.4)))
    exact_each = 50.0 * (1.0 - np.exp(-2.0 * 0.6 * 2.0))
    assert df["P_t0"].iloc[-1] == pytest.approx(exact_each, rel=1e-4)
    assert df["P_t1"].iloc[-1] == pytest.approx(exact_each, rel=1e-4)


# ---------------------------------------------------------------------------
# RT-2026-12-26-03: NFnext and NFcore pure species-level prefix transport
#                   must fire once per complex (1*k), not N*k per molecule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["nfnext", "nfcore"])
@pytest.mark.parametrize(
    "case_name,rule,seed,obs,n_mols_per_complex",
    [
        (
            "3d_pure_transport_asym_dimer",
            "@EC:A() -> @CP:A() k",
            "@EC:A(b!1,c,s~0).A(b!1,c,s~1) 100",
            "A_cp",
            2,
        ),
        (
            "3d_pure_transport_trimer",
            "@EC:A() -> @CP:A() k",
            "@EC:A(b!1,c,s~0).A(b!1,c!2,s~1).A(b,c!2,s~0) 100",
            "A_cp",
            3,
        ),
        (
            "3d_pure_transport_sym_dimer_pattern",
            "@EC:A(b!1).A(b!1) -> @CP:A(b!1).A(b!1) k",
            "@EC:A(b!1,c,s~0).A(b!1,c,s~0) 100",
            "A_cp",
            2,
        ),
        (
            "2d_pure_surf_transport_asym_dimer",
            "@PM:R() -> @ENM:R() k MoveConnected",
            "@PM:R(a!1,s~0).R(a!1,s~1) 100",
            "R_enm",
            2,
        ),
    ],
)
def test_nfnext_and_nfcore_pure_species_transport_fires_once_per_complex(
    tmp_path: Path,
    method: str,
    case_name: str,
    rule: str,
    seed: str,
    obs: str,
    n_mols_per_complex: int,
):
    """Pure species-level prefix transport (@EC:A() -> @CP:A(), @PM:R() -> @ENM:R())
    with no molecule-level edits must fire at 1*k per complex (matching BNG2.pl and
    BNG3 NetGen/ODE/SSA), NOT N*k scaled by molecule copy count in the complex."""
    bngl = f"""
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  V_cp 5.0
  V_enm 1.0
  V_en 0.5
  k 0.6
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
  CP 3 V_cp PM
  ENM 2 V_enm CP
  EN 3 V_en ENM
end compartments
begin molecule types
  A(b,c,s~0~1)
  R(a,s~0~1)
end molecule types
begin seed species
  {seed}
end seed species
begin observables
  Molecules A_cp @CP:A()
  Molecules R_enm @ENM:R()
end observables
begin reaction rules
  {rule}
end reaction rules
end model
"""
    exact = 100.0 * n_mols_per_complex * (1.0 - np.exp(-0.6 * 2.0))
    m_ode = _load_bngl(tmp_path, bngl, f"{case_name}_ode.bngl")
    m_ode.generate_network()
    ode_val = (
        m_ode.simulate(method="ode", t_end=2.0, n_steps=4).to_dataframe()[obs].iloc[-1]
    )
    assert ode_val == pytest.approx(exact, rel=1e-4)

    vals = []
    for s in range(1, 21):
        m = _load_bngl(tmp_path, bngl, f"{case_name}_{method}_{s}.bngl")
        vals.append(
            m.simulate(method=method, t_end=2.0, n_steps=4, seed=s)
            .to_dataframe()[obs]
            .iloc[-1]
        )
    mean = float(np.mean(vals))
    se = float(np.std(vals) / np.sqrt(len(vals)))
    tol = max(5.0 * se + 4.0, 0.08 * exact)
    assert (
        abs(mean - exact) <= tol
    ), f"{method} {case_name}: mean={mean:.2f}±{se:.2f} vs exact(1*k)={exact:.2f}"


@pytest.mark.parametrize("method", ["nfnext", "nfcore"])
def test_nfnext_and_nfcore_species_transport_with_state_change_keeps_2x_rate(
    tmp_path: Path, method: str
):
    """Control: when species-level prefix transport IS combined with a molecule-level
    state change (@EC:A(s~0) -> @CP:A(s~1)), both NFnext and NFcore must keep 2*k rate.
    """
    bngl = """
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  V_cp 5.0
  k 0.6
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
  CP 3 V_cp PM
end compartments
begin molecule types
  A(b,s~0~1)
end molecule types
begin seed species
  @EC:A(b!1,s~0).A(b!1,s~0) 100
end seed species
begin observables
  Molecules A_cp @CP:A()
end observables
begin reaction rules
  @EC:A(s~0) -> @CP:A(s~1) k
end reaction rules
end model
"""
    exact = 200.0 * (1.0 - np.exp(-2.0 * 0.6 * 2.0))
    vals = []
    for s in range(1, 21):
        m = _load_bngl(tmp_path, bngl, f"state_ctrl_{method}_{s}.bngl")
        vals.append(
            m.simulate(method=method, t_end=2.0, n_steps=4, seed=s)
            .to_dataframe()["A_cp"]
            .iloc[-1]
        )
    mean = float(np.mean(vals))
    se = float(np.std(vals) / np.sqrt(len(vals)))
    assert abs(mean - exact) <= max(5.0 * se + 4.0, 0.08 * exact)


# ---------------------------------------------------------------------------
# RT-2026-12-26-04: SbmlWriter multi-phase compartment volume updates
#                   (setVolume and setParameter on volume parameter)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,vol_decl,phase_action",
    [
        ("setVolume_param_vol", "V_ec", 'setVolume("EC", 8.0)'),
        ("setVolume_literal_vol", "2.0", 'setVolume("EC", 8.0)'),
        ("setParameter_vol_param", "V_ec", 'setParameter("V_ec", 8.0)'),
    ],
)
def test_sbml_writer_multiphase_compartment_volume_update_matches_roadrunner(
    tmp_path: Path, case_name: str, vol_decl: str, phase_action: str
):
    """write_sbml() must preserve multi-phase compartment volume changes (both
    setVolume() and setParameter() on a compartment's volume parameter) by marking
    the compartment non-constant, emitting dynamic volume scaling in kinetic laws,
    and emitting valid SBML events matching libRoadRunner."""
    libsbml = pytest.importorskip("libsbml")
    roadrunner = pytest.importorskip("roadrunner")

    bngl = f"""
begin model
begin parameters
  V_ec 2.0
  V_pm 1.5
  kf 0.05
  ks 6.0
end parameters
begin compartments
  EC 3 {vol_decl}
  PM 2 V_pm EC
end compartments
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  @EC:A(b) 100
  @PM:B(a) 80
end seed species
begin observables
  Molecules A_free @EC:A(b)
  Molecules AB A(b!1)@EC.B(a!1)@PM
end observables
begin reaction rules
  A(b)@EC + B(a)@PM -> A(b!1)@EC.B(a!1)@PM kf
  0 -> @EC:A(b) ks
end reaction rules
end model
generate_network({{overwrite=>1}})
simulate({{method=>"ode",t_end=>2.0,n_steps=>10}})
{phase_action}
simulate({{method=>"ode",t_end=>4.0,n_steps=>10,continue=>1}})
"""
    hdr, data = _run_actions(tmp_path, bngl, f"{case_name}.bngl")
    b3_end = data[-1, 1:]
    # Exact mass balance: A(0)=100 + 2s*(6*2) + 2s*(6*8) = 220 total A
    assert float(b3_end[0] + b3_end[1]) == pytest.approx(220.0, rel=1e-4)

    m = _load_bngl(tmp_path, bngl, f"{case_name}_export.bngl")
    m.generate_network()
    sbml_path = tmp_path / f"{case_name}.xml"
    m.write_sbml(str(sbml_path))
    xml_text = sbml_path.read_text(encoding="utf-8")

    doc = libsbml.readSBMLFromString(xml_text)
    doc.checkConsistency()
    errs = [
        doc.getError(i).getMessage()
        for i in range(doc.getNumErrors())
        if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
    ]
    assert errs == [], f"Invalid SBML for {case_name}: {errs}"

    rr = roadrunner.RoadRunner(xml_text)
    rr_res = rr.simulate(0.0, 4.0, 21, ["time", "A_free", "AB"])
    rr_end = rr_res[-1, 1:]
    assert np.allclose(
        b3_end, rr_end, rtol=1e-3, atol=1e-3
    ), f"{case_name}: bng3={b3_end} vs roadrunner={rr_end}"


# ---------------------------------------------------------------------------
# RT-2026-12-26-05: SbmlWriter multi-phase action expression values &
#                   sequential mutation composition within a phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,actions_block",
    [
        (
            "setConc_arithmetic_expr",
            'setConcentration("A()", "2*c0 + 5")',
        ),
        (
            "addConc_arithmetic_expr",
            'addConcentration("A()", "1.5*c0")',
        ),
        (
            "setParam_arithmetic_expr",
            'setParameter("k", "0.15*c0")',
        ),
        (
            "setConc_then_addConc_same_phase",
            'setConcentration("A()", 10)\naddConcentration("A()", 5)',
        ),
        (
            "addConc_twice_same_phase",
            'addConcentration("A()", 5)\naddConcentration("A()", 7)',
        ),
        (
            "chained_setParam_same_phase",
            'setParameter("c0", 15)\nsetParameter("k", "0.1*c0 + 0.25")',
        ),
        (
            "cross_param_dependency_same_phase",
            'setParameter("c0", 12)\nsetConcentration("A()", "2*c0")',
        ),
    ],
)
def test_sbml_writer_multiphase_expressions_and_composed_mutations_match_roadrunner(
    tmp_path: Path, case_name: str, actions_block: str
):
    """write_sbml() must lower arithmetic expressions in multi-phase actions
    (setConcentration/addConcentration/setParameter) into valid MathML and compose
    sequential mutations within one phase instead of overwriting earlier ones."""
    libsbml = pytest.importorskip("libsbml")
    roadrunner = pytest.importorskip("roadrunner")

    bngl = f"""
begin model
begin parameters
  k 0.5
  c0 10.0
  t_mid 1.0
  t_final 3.0
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 10
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin reaction rules
  A() -> B() k
end reaction rules
end model
generate_network({{overwrite=>1}})
simulate({{method=>"ode",t_end=>t_mid,n_steps=>5}})
{actions_block}
simulate({{method=>"ode",t_end=>t_final,n_steps=>10,continue=>1}})
"""
    _, data = _run_actions(tmp_path, bngl, f"{case_name}.bngl")
    b3_end = data[-1, 1:]

    m = _load_bngl(tmp_path, bngl, f"{case_name}_export.bngl")
    m.generate_network()
    sbml_path = tmp_path / f"{case_name}.xml"
    m.write_sbml(str(sbml_path))
    xml_text = sbml_path.read_text(encoding="utf-8")

    doc = libsbml.readSBMLFromString(xml_text)
    doc.checkConsistency()
    errs = [
        doc.getError(i).getMessage()
        for i in range(doc.getNumErrors())
        if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
    ]
    assert errs == [], f"Invalid SBML for {case_name}: {errs}"

    rr = roadrunner.RoadRunner(xml_text)
    rr_res = rr.simulate(0.0, 3.0, 21, ["time", "Atot", "Btot"])
    rr_end = rr_res[-1, 1:]
    assert np.allclose(
        b3_end, rr_end, rtol=1e-3, atol=1e-3
    ), f"{case_name}: bng3={b3_end} vs roadrunner={rr_end}"
