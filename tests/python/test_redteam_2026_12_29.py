"""Regression tests for daily red-team pass (2026-12-29)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402


def _read_gdat(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().lstrip("#").split()
    data = np.loadtxt(path, comments="#")
    if data.ndim == 1:
        data = data[None, :]
    return header, data


def _simulate_sbml_roadrunner(
    xml_path: Path, t_end: float, obs_names: list[str], n_points: int = 31
) -> np.ndarray:
    libsbml = pytest.importorskip("libsbml")
    roadrunner = pytest.importorskip("roadrunner")

    doc = libsbml.readSBMLFromFile(str(xml_path))
    doc.checkInternalConsistency()
    severe = [
        doc.getError(i).getMessage()
        for i in range(doc.getNumErrors())
        if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
    ]
    assert not severe, f"libSBML reported errors on {xml_path.name}: {severe}"

    rr = roadrunner.RoadRunner(str(xml_path))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.timeCourseSelections = ["time"] + list(obs_names)
    return np.asarray(rr.simulate(0.0, t_end, n_points), dtype=float)


# ---------------------------------------------------------------------------
# RT-2026-12-29-01: writeSBML() / writeFile({format=>"sbml"}) after simulate()
#                   in multi-phase protocols must export t=0 initial state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,phase_mutation,export_action",
    [
        ("setConcentration_writeSBML", 'setConcentration("A()", 20)', "writeSBML({})"),
        (
            "addConcentration_writeSBML",
            'addConcentration("A()", 5)',
            "writeSBML({})",
        ),
        (
            "setParameter_writeSBML",
            'setParameter("k", 1.2)',
            "writeSBML({})",
        ),
        (
            "setConcentration_writeFile_sbml",
            'setConcentration("A()", 20)',
            'writeFile({format=>"sbml",overwrite=>1})',
        ),
    ],
)
def test_action_write_sbml_after_multiphase_simulate_preserves_t0_initial_state(
    tmp_path: Path, case_name: str, phase_mutation: str, export_action: str
):
    """Executing writeSBML() / writeFile({format=>'sbml'}) after a multi-phase
    simulate protocol must emit the pre-first-simulate (t=0) parameters,
    volumes, and species amounts alongside __bng_phase_* events rather than the
    post-simulation mutated state."""
    bngl = f"""
begin model
begin parameters
  k 0.3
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
begin actions
  generate_network({{overwrite=>1}})
  simulate({{method=>"ode",t_end=>1.5,n_steps=>15}})
  {phase_mutation}
  simulate({{method=>"ode",t_end=>3.0,n_steps=>15,continue=>1}})
  {export_action}
end actions
"""
    src = tmp_path / f"{case_name}.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    hdr, gdat = _read_gdat(tmp_path / f"{case_name}.gdat")
    obs_names = hdr[1:]
    xml_files = sorted(tmp_path.glob("*.xml"))
    assert len(xml_files) == 1, f"Expected 1 SBML file, found {xml_files}"
    rr_res = _simulate_sbml_roadrunner(xml_files[0], float(gdat[-1, 0]), obs_names)

    for idx, obs in enumerate(obs_names):
        bng_end = float(gdat[-1, 1 + idx])
        rr_end = float(rr_res[-1, 1 + idx])
        assert rr_end == pytest.approx(
            bng_end, rel=1e-4, abs=1e-5
        ), f"{case_name} {obs}(3.0): RR={rr_end:.6f} vs BNG3={bng_end:.6f}"


def test_action_write_sbml_after_multiphase_set_volume_and_presim_set_param(
    tmp_path: Path,
):
    """Pre-simulate setParameter('k', 0.4) must be baked into t=0 initial state,
    while post-simulate setVolume('C', 6.0) is emitted at t=1.5 with t=0 size=2."""
    bngl = """
begin model
begin parameters
  k 0.1
  Vc 2.0
end parameters
begin compartments
  C 3 Vc
end compartments
begin molecule types
  A()
  B()
end molecule types
begin seed species
  @C:A() 10
  @C:B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin reaction rules
  @C:A() + @C:A() -> @C:B() k
end reaction rules
end model
begin actions
  generate_network({overwrite=>1})
  setParameter("k", 0.4)
  simulate({method=>"ode",t_end=>1.5,n_steps=>15})
  setVolume("C", 6.0)
  simulate({method=>"ode",t_end=>3.0,n_steps=>15,continue=>1})
  writeSBML({})
end actions
"""
    src = tmp_path / "presim_vol.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    # Exact closed-form:
    # Phase 1 (t in [0, 1.5], k=0.4, V=2): dA/dt = -(k/V)*A^2 = -0.2*A^2
    #   A(1.5) = 10 / (1 + 0.2*10*1.5) = 10 / 4 = 2.5
    # Phase 2 (t in [1.5, 3.0], k=0.4, V=6): dA/dt = -(0.4/6)*A^2 = -(1/15)*A^2
    #   A(3.0) = 2.5 / (1 + (1/15)*2.5*1.5) = 2.5 / 1.25 = 2.0, B(3.0) = 4.0
    hdr, gdat = _read_gdat(tmp_path / "presim_vol.gdat")
    assert float(gdat[-1, 1]) == pytest.approx(2.0, rel=1e-4)
    assert float(gdat[-1, 2]) == pytest.approx(4.0, rel=1e-4)

    xml_path = tmp_path / "presim_vol_sbml.xml"
    rr_res = _simulate_sbml_roadrunner(xml_path, 3.0, hdr[1:])
    assert float(rr_res[-1, 1]) == pytest.approx(2.0, rel=1e-4)
    assert float(rr_res[-1, 2]) == pytest.approx(4.0, rel=1e-4)


def test_action_write_sbml_mid_protocol_preserves_subsequent_phase_state(
    tmp_path: Path,
):
    """Calling writeSBML() between Phase 1 and Phase 2 must restore the live
    post-Phase-1 state immediately so Phase 2 continues cleanly, while exporting
    the complete t=0..3.0 multi-phase SBML protocol."""
    bngl = """
begin model
begin parameters
  k 0.3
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
begin actions
  generate_network({overwrite=>1})
  simulate({method=>"ode",t_end=>1.5,n_steps=>15})
  setParameter("k", 1.2)
  writeSBML({})
  simulate({method=>"ode",t_end=>3.0,n_steps=>15,continue=>1})
end actions
"""
    src = tmp_path / "mid_write.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    exact_a = 10.0 * math.exp(-0.3 * 1.5 - 1.2 * 1.5)
    exact_b = 10.0 - exact_a
    hdr, gdat = _read_gdat(tmp_path / "mid_write.gdat")
    assert float(gdat[-1, 1]) == pytest.approx(exact_a, rel=1e-4)
    assert float(gdat[-1, 2]) == pytest.approx(exact_b, rel=1e-4)

    rr_res = _simulate_sbml_roadrunner(tmp_path / "mid_write_sbml.xml", 3.0, hdr[1:])
    assert float(rr_res[-1, 1]) == pytest.approx(exact_a, rel=1e-4)
    assert float(rr_res[-1, 2]) == pytest.approx(exact_b, rel=1e-4)


# ---------------------------------------------------------------------------
# RT-2026-12-29-02: SbmlWriter must preserve saveParameters / resetParameters
#                   in multi-phase protocols (default, named, mid-phase, vol)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,actions_block,exact_a",
    [
        (
            "named_save_reset_param",
            """
  saveParameters("p0")
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  setParameter("k", 2.0)
  simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>1})
  resetParameters("p0")
  simulate({method=>"ode",t_end=>3.0,n_steps=>10,continue=>1})
""",
            10.0 * math.exp(-0.4 * 1.0 - 2.0 * 1.0 - 0.4 * 1.0),
        ),
        (
            "default_label_save_and_reset",
            """
  saveParameters()
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  setParameter("k", 2.0)
  simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>1})
  resetParameters()
  simulate({method=>"ode",t_end=>3.0,n_steps=>10,continue=>1})
""",
            10.0 * math.exp(-0.4 * 1.0 - 2.0 * 1.0 - 0.4 * 1.0),
        ),
        (
            "mid_phase_save_and_reset",
            """
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  setParameter("k", 1.5)
  saveParameters("mid")
  simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>1})
  setParameter("k", 0.1)
  simulate({method=>"ode",t_end=>3.0,n_steps=>10,continue=>1})
  resetParameters("mid")
  simulate({method=>"ode",t_end=>4.0,n_steps=>10,continue=>1})
""",
            10.0 * math.exp(-0.4 * 1.0 - 1.5 * 1.0 - 0.1 * 1.0 - 1.5 * 1.0),
        ),
        (
            "presim_mutation_saved_and_restored",
            """
  setParameter("k", 0.8)
  saveParameters("p_init")
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  setParameter("k", 2.5)
  simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>1})
  resetParameters("p_init")
  simulate({method=>"ode",t_end=>3.0,n_steps=>10,continue=>1})
""",
            10.0 * math.exp(-0.8 * 1.0 - 2.5 * 1.0 - 0.8 * 1.0),
        ),
    ],
)
def test_sbml_writer_preserves_save_and_reset_parameters(
    tmp_path: Path, case_name: str, actions_block: str, exact_a: float
):
    """SbmlWriter must track saveParameters()/resetParameters() snapshots across
    phases so parameter resets emit SBML phase events matching BNG3 & exact ODEs."""
    bngl = f"""
begin model
begin parameters
  k 0.4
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
begin actions
  generate_network({{overwrite=>1}})
{actions_block}
  writeSBML({{}})
end actions
"""
    src = tmp_path / f"{case_name}.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    hdr, gdat = _read_gdat(tmp_path / f"{case_name}.gdat")
    t_end = float(gdat[-1, 0])
    assert float(gdat[-1, 1]) == pytest.approx(exact_a, rel=1e-4)

    rr_res = _simulate_sbml_roadrunner(
        tmp_path / f"{case_name}_sbml.xml", t_end, hdr[1:]
    )
    assert float(rr_res[-1, 1]) == pytest.approx(exact_a, rel=1e-4)
    assert float(rr_res[-1, 2]) == pytest.approx(10.0 - exact_a, rel=1e-4)


def test_sbml_writer_preserves_reset_parameters_on_compartment_volume_param(
    tmp_path: Path,
):
    """resetParameters() restoring a compartment volume parameter (V_ec) after
    a pre-simulate setParameter('V_ec', 4.0) must mark the compartment dynamic
    and restore V_ec in the exported SBML event."""
    bngl = """
begin model
begin parameters
  k 0.4
  Vc 2.0
end parameters
begin compartments
  C 3 Vc
end compartments
begin molecule types
  A()
  B()
end molecule types
begin seed species
  @C:A() 10
  @C:B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin reaction rules
  @C:A() + @C:A() -> @C:B() k
end reaction rules
end model
begin actions
  generate_network({overwrite=>1})
  saveParameters()
  setParameter("Vc", 4.0)
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  resetParameters()
  simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>1})
  writeSBML({})
end actions
"""
    src = tmp_path / "reset_vol_param.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    # Phase 1 (t in [0, 1], Vc=4): dA/dt = -(0.4/4)*A^2 = -0.1*A^2 -> A(1) = 10/(1+1) = 5.0
    # Phase 2 (t in [1, 2], Vc=2): dA/dt = -(0.4/2)*A^2 = -0.2*A^2 -> A(2) = 5/(1+1) = 2.5
    hdr, gdat = _read_gdat(tmp_path / "reset_vol_param.gdat")
    assert float(gdat[-1, 1]) == pytest.approx(2.5, rel=1e-4)

    rr_res = _simulate_sbml_roadrunner(
        tmp_path / "reset_vol_param_sbml.xml", 2.0, hdr[1:]
    )
    assert float(rr_res[-1, 1]) == pytest.approx(2.5, rel=1e-4)
    assert float(rr_res[-1, 2]) == pytest.approx(3.75, rel=1e-4)


# ---------------------------------------------------------------------------
# RT-2026-12-29-03: SbmlWriter must ignore trailing mutations after final
#                   simulate() and fail closed on non-continuing multi-phase
#                   protocols (continue=>0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,trailing_mutation",
    [
        ("trailing_setConcentration", 'setConcentration("A()", 99)'),
        ("trailing_setParameter", 'setParameter("k", 5.0)'),
        ("trailing_addConcentration", 'addConcentration("B()", 50)'),
    ],
)
def test_sbml_writer_does_not_emit_event_for_trailing_mutation_after_last_simulate(
    tmp_path: Path, case_name: str, trailing_mutation: str
):
    """Mutations appearing after the final simulate() action never execute
    during the simulated trajectory; SbmlWriter must not emit a __bng_phase_*
    event at t = t_end that corrupts the final state in SBML consumers."""
    bngl = f"""
begin model
begin parameters
  k 0.4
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
begin actions
  generate_network({{overwrite=>1}})
  simulate({{method=>"ode",t_end=>1.0,n_steps=>10}})
  {trailing_mutation}
end actions
"""
    src = tmp_path / f"{case_name}.bngl"
    src.write_text(bngl, encoding="utf-8")
    xml_path = tmp_path / f"{case_name}.xml"
    bionetgen.load(str(src)).write_sbml(str(xml_path))

    assert "__bng_phase_" not in xml_path.read_text(encoding="utf-8")
    exact_a = 10.0 * math.exp(-0.4)
    rr_res = _simulate_sbml_roadrunner(xml_path, 1.0, ["Atot", "Btot"], n_points=11)
    assert float(rr_res[-1, 1]) == pytest.approx(exact_a, rel=1e-4)
    assert float(rr_res[-1, 2]) == pytest.approx(10.0 - exact_a, rel=1e-4)


@pytest.mark.parametrize(
    "case_name,second_sim",
    [
        (
            "explicit_continue_0",
            'simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>0})',
        ),
        ("omitted_continue", 'simulate({method=>"ode",t_end=>2.0,n_steps=>10})'),
    ],
)
def test_sbml_writer_rejects_non_continuing_multiphase_protocol(
    tmp_path: Path, case_name: str, second_sim: str
):
    """A second simulate() with continue=>0 (or omitted continue) resets the
    simulation clock while retaining species concentrations, which cannot be
    represented as a single monotone SBML timeline; SbmlWriter must fail closed
    instead of silently emitting a wrong event time."""
    bngl = f"""
begin model
begin parameters
  k 0.4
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
begin actions
  generate_network({{overwrite=>1}})
  simulate({{method=>"ode",t_end=>1.0,n_steps=>10}})
  setParameter("k", 1.5)
  {second_sim}
end actions
"""
    src = tmp_path / f"{case_name}.bngl"
    src.write_text(bngl, encoding="utf-8")
    with pytest.raises(RuntimeError, match="continue"):
        bionetgen.load(str(src)).write_sbml(str(tmp_path / f"{case_name}.xml"))


def test_sbml_writer_allows_multiple_simulates_without_intermediate_mutations(
    tmp_path: Path,
):
    """Control: two simulate() calls without intermediate phase mutations (e.g.
    ODE then SSA on the same model) must still export cleanly."""
    bngl = """
begin model
begin parameters
  k 0.4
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
begin actions
  generate_network({overwrite=>1})
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  simulate({method=>"ssa",t_end=>1.0,n_steps=>10})
end actions
"""
    src = tmp_path / "ode_then_ssa.bngl"
    src.write_text(bngl, encoding="utf-8")
    xml_path = tmp_path / "ode_then_ssa.xml"
    bionetgen.load(str(src)).write_sbml(str(xml_path))
    assert "__bng_phase_" not in xml_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# RT-2026-12-29-04: SbmlWriter must resolve setConcentration / addConcentration
#                   targets by canonical SpeciesGraph isomorphism (reordered
#                   molecules/components, renumbered bonds, compartments)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,phase_mutation",
    [
        ("reordered_complex_and_sites", 'setConcentration("B(a!1).A(s~0,b!1)", 15)'),
        ("renumbered_bond_addConc", 'addConcentration("B(a!7).A(s~0,b!7)", 6)'),
        ("reordered_monomer_sites", 'setConcentration("A(s~0,b)", 25)'),
    ],
)
def test_sbml_writer_resolves_non_canonical_species_targets_in_phase_actions(
    tmp_path: Path, case_name: str, phase_mutation: str
):
    """SbmlWriter must match setConcentration()/addConcentration() targets via
    canonical SpeciesGraph isomorphism, matching ActionDispatch semantics for
    reordered molecules, reordered components, and renumbered bond indices."""
    bngl = f"""
begin model
begin parameters
  kf 0.05
  kr 0.2
end parameters
begin molecule types
  A(b,s~0~1)
  B(a)
end molecule types
begin seed species
  A(b,s~0) 10
  B(a) 10
end seed species
begin observables
  Molecules AB A(b!1).B(a!1)
  Molecules A0 A(b,s~0)
end observables
begin reaction rules
  A(b) + B(a) <-> A(b!1).B(a!1) kf, kr
end reaction rules
end model
begin actions
  generate_network({{overwrite=>1}})
  simulate({{method=>"ode",t_end=>1.0,n_steps=>10}})
  {phase_mutation}
  simulate({{method=>"ode",t_end=>2.0,n_steps=>10,continue=>1}})
  writeSBML({{}})
end actions
"""
    src = tmp_path / f"{case_name}.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    hdr, gdat = _read_gdat(tmp_path / f"{case_name}.gdat")
    obs_names = hdr[1:]
    rr_res = _simulate_sbml_roadrunner(
        tmp_path / f"{case_name}_sbml.xml", 2.0, obs_names, n_points=21
    )
    for idx, obs in enumerate(obs_names):
        assert float(rr_res[-1, 1 + idx]) == pytest.approx(
            float(gdat[-1, 1 + idx]), rel=1e-4, abs=1e-5
        )


def test_sbml_writer_resolves_non_canonical_compartmental_complex_target(
    tmp_path: Path,
):
    """Canonical SpeciesGraph resolution must also preserve prefix/suffix
    compartments on multi-compartment complexes (e.g., R(l!2)@PM.L(r!2)@EC)."""
    bngl = """
begin model
begin parameters
  kf 0.05
  kr 0.2
  V_ec 2.0
  V_pm 1.5
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
end compartments
begin molecule types
  L(r)
  R(l,s~0~1)
end molecule types
begin seed species
  @EC:L(r) 10
  @PM:R(l,s~0) 12
end seed species
begin observables
  Molecules LR L(r!1).R(l!1)
  Molecules Lfree @EC:L(r)
end observables
begin reaction rules
  L(r)@EC + R(l)@PM <-> L(r!1)@EC.R(l!1)@PM kf, kr
end reaction rules
end model
begin actions
  generate_network({overwrite=>1})
  simulate({method=>"ode",t_end=>1.0,n_steps=>10})
  setConcentration("@PM:R(s~0,l!3)@PM.L(r!3)@EC", 8)
  simulate({method=>"ode",t_end=>2.0,n_steps=>10,continue=>1})
  writeSBML({})
end actions
"""
    src = tmp_path / "comp_noncanon.bngl"
    src.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(src)).execute()

    hdr, gdat = _read_gdat(tmp_path / "comp_noncanon.gdat")
    obs_names = hdr[1:]
    rr_res = _simulate_sbml_roadrunner(
        tmp_path / "comp_noncanon_sbml.xml", 2.0, obs_names, n_points=21
    )
    for idx, obs in enumerate(obs_names):
        assert float(rr_res[-1, 1 + idx]) == pytest.approx(
            float(gdat[-1, 1 + idx]), rel=1e-4, abs=1e-5
        )
