"""Regression tests for SBML delay lowering with InitialAssignments and
cross-compartment structured-name species under flat (atomize=False) import.

Verified against closed-form analytical solutions, native BNGL simulation,
and independent libRoadRunner simulation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import bionetgen

M_NS = 'xmlns="http://www.w3.org/1998/Math/MathML"'
CS_DELAY = (
    '<csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/delay"> delay </csymbol>'
)


def _write_xml(tmp_path: Path, name: str, xml: str) -> Path:
    path = tmp_path / f"{name}.xml"
    path.write_text(xml, encoding="utf-8")
    return path


def test_delay_conc_species_with_initial_assignment_compartment_matches_exact(
    tmp_path: Path,
):
    """delay(A, 0.5) where c gets size=3.0 via InitialAssignment (omitted or overridden).

    Exact dynamics:
      d(A_amt)/dt = -0.6 * [A] = -0.6 * (A_amt / 3.0) = -0.2 * A_amt
      [A](t) = 2.0 * exp(-0.2 * t) for t >= 0, and 2.0 for t <= 0
      Y(t) = integral_0^t [A](s - 0.5) ds
      Y(3.0) = 2.0 * 0.5 + (2.0 / 0.2) * (1 - exp(-0.2 * 2.5))
    """
    exact_y3 = 1.0 + 10.0 * (1.0 - math.exp(-0.5))
    for label, comp_attr in (
        ("omitted_size", ""),
        ("overridden_size", 'size="1.0" '),
    ):
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="delay_ia_comp_{label}">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" {comp_attr}constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialConcentration="2.0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfInitialAssignments>
      <initialAssignment symbol="c">
        <math {M_NS}><cn>3.0</cn></math>
      </initialAssignment>
    </listOfInitialAssignments>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math {M_NS}><apply><times/><cn>0.6</cn><ci>A</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="R2" reversible="false">
        <listOfProducts><speciesReference species="Y" stoichiometry="1" constant="true"/></listOfProducts>
        <listOfModifiers><modifierSpeciesReference species="A"/></listOfModifiers>
        <kineticLaw><math {M_NS}><apply>{CS_DELAY}<ci>A</ci><cn>0.5</cn></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
        model = bionetgen.from_sbml(str(_write_xml(tmp_path, label, xml)))
        res = model.simulate(
            method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13
        )
        assert res.observables["Y"][-1] == pytest.approx(exact_y3, rel=1e-6, abs=1e-8)


def test_delay_with_initial_assignment_conversion_factor_matches_exact(tmp_path: Path):
    """delay(A, 0.5) when model conversionFactor is overridden by InitialAssignment.

    Exact dynamics:
      cf = 3.0, c = 2.0, A(0) = 4.0 (conc)
      d(A_amt)/dt = -cf * 0.4 * [A] = -1.2 * [A] => d[A]/dt = -0.6 * [A]
      [A](t) = 4.0 * exp(-0.6 * t)
      dY/dt = cf * delay([A], 0.5)
      Y(3.0) = 3.0 * (4.0 * 0.5 + (4.0 / 0.6) * (1 - exp(-0.6 * 2.5)))
    """
    exact_y3 = 3.0 * (2.0 + (4.0 / 0.6) * (1.0 - math.exp(-1.5)))
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="delay_ia_cf" conversionFactor="cf">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="2.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialConcentration="4.0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="cf" value="1.0" constant="true"/>
    </listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="cf">
        <math {M_NS}><cn>3.0</cn></math>
      </initialAssignment>
    </listOfInitialAssignments>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math {M_NS}><apply><times/><cn>0.4</cn><ci>A</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="R2" reversible="false">
        <listOfProducts><speciesReference species="Y" stoichiometry="1" constant="true"/></listOfProducts>
        <listOfModifiers><modifierSpeciesReference species="A"/></listOfModifiers>
        <kineticLaw><math {M_NS}><apply>{CS_DELAY}<ci>A</ci><cn>0.5</cn></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    model = bionetgen.from_sbml(str(_write_xml(tmp_path, "delay_ia_cf", xml)))
    res = model.simulate(method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13)
    assert res.observables["Y"][-1] == pytest.approx(exact_y3, rel=1e-6, abs=1e-8)


def test_delay_with_initial_assignment_rate_parameter_matches_exact(tmp_path: Path):
    """delay(A, 0.5) when reaction rate constant k is overridden by InitialAssignment.

    Exact dynamics:
      k = 0.8 (overrides attribute value=0.2)
      A(t) = 4.0 * exp(-0.8 * t)
      Y(3.0) = 4.0 * 0.5 + (4.0 / 0.8) * (1 - exp(-0.8 * 2.5))
    """
    exact_y3 = 2.0 + 5.0 * (1.0 - math.exp(-2.0))
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="delay_ia_param">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="4.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.2" constant="true"/>
    </listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="k">
        <math {M_NS}><cn>0.8</cn></math>
      </initialAssignment>
    </listOfInitialAssignments>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math {M_NS}><apply><times/><ci>k</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="R2" reversible="false">
        <listOfProducts><speciesReference species="Y" stoichiometry="1" constant="true"/></listOfProducts>
        <listOfModifiers><modifierSpeciesReference species="A"/></listOfModifiers>
        <kineticLaw><math {M_NS}><apply>{CS_DELAY}<ci>A</ci><cn>0.5</cn></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    model = bionetgen.from_sbml(str(_write_xml(tmp_path, "delay_ia_param", xml)))
    res = model.simulate(method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13)
    assert res.observables["Y"][-1] == pytest.approx(exact_y3, rel=1e-6, abs=1e-8)


def test_cross_compartment_structured_name_species_preserved_under_flat_import(
    tmp_path: Path,
):
    """from_sbml(atomize=False) must not silently drop cross-compartment reactions
    whose SBML species names happen to be BNGL complex patterns.

    Exact Riccati solution for S1(0)=4, S2(0)=3, S3(0)=0, dS3/dt = 0.5*(4-S3)*(3-S3):
      S3(t) = 12 * (exp(0.5*t) - 1) / (4*exp(0.5*t) - 3)
    """
    t_end = 1.0
    e = math.exp(0.5 * t_end)
    exact_s3 = 12.0 * (e - 1.0) / (4.0 * e - 3.0)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="cross_comp_bind_flat">
    <listOfCompartments>
      <compartment id="EC" spatialDimensions="3" size="3.0" constant="true"/>
      <compartment id="PM" spatialDimensions="2" size="0.2" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S1" name="A(b)" compartment="EC" initialAmount="4.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="S2" name="R(a)" compartment="PM" initialAmount="3.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="S3" name="A(b!1).R(a!1)" compartment="PM" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants>
          <speciesReference species="S1" stoichiometry="1" constant="true"/>
          <speciesReference species="S2" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="S3" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math {M_NS}>
            <apply><times/><cn>0.5</cn><ci>S1</ci><ci>S2</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    model = bionetgen.from_sbml(
        str(_write_xml(tmp_path, "cross_comp_bind_flat", xml)), atomize=False
    )
    net = model.generate_network()
    assert net.num_reactions == 1
    res = model.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-13)
    assert res.observables["S3"][-1] == pytest.approx(exact_s3, rel=1e-6, abs=1e-8)


def test_cross_compartment_structured_name_reactant_preserved_under_flat_import(
    tmp_path: Path,
):
    """from_sbml(atomize=False) must also preserve cross-compartment reactions
    where a reactant has a multi-molecule BNGL-like species name across two 3D compartments.

    Exact solution for X(0)=2, C(0)=3, Y(0)=0, dY/dt = 0.5*(2-Y)*(3-Y):
      Y(t) = 6 * (exp(0.5*t) - 1) / (3*exp(0.5*t) - 2)
    """
    t_end = 1.0
    e = math.exp(0.5 * t_end)
    exact_y = 6.0 * (e - 1.0) / (3.0 * e - 2.0)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="cross_comp_reactant_flat">
    <listOfCompartments>
      <compartment id="pm" spatialDimensions="3" size="1.0" constant="true"/>
      <compartment id="cyt" spatialDimensions="3" size="1.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" name="A(b!1).B(b!1)" compartment="pm" initialAmount="2.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="C" name="C" compartment="cyt" initialAmount="3.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="Y" name="Y" compartment="pm" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="capture" reversible="false">
        <listOfReactants>
          <speciesReference species="X" stoichiometry="1" constant="true"/>
          <speciesReference species="C" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="Y" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math {M_NS}>
            <apply><times/><cn>0.5</cn><ci>X</ci><ci>C</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    model = bionetgen.from_sbml(
        str(_write_xml(tmp_path, "cross_comp_reactant_flat", xml)), atomize=False
    )
    net = model.generate_network()
    assert net.num_reactions == 1
    res = model.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-13)
    assert res.observables["Y"][-1] == pytest.approx(exact_y, rel=1e-6, abs=1e-8)


def test_write_sbml_compartment_binding_roundtrip_matches_native_and_roadrunner(
    tmp_path: Path,
):
    """write_sbml() -> from_sbml() round-trip on 3D/2D/3D compartmental binding
    must preserve all cross-compartment reactions and match native BNGL and libRoadRunner.
    """
    bngl = """begin model
begin parameters
  V1 3.0
  V2 0.5
  ksyn 1.5
  kdim 0.8
  kundim 0.2
  ktrans 0.4
end parameters
begin compartments
  EC 3 V1
  PM 2 0.2 EC
  CP 3 V2 PM
end compartments
begin molecule types
  A(b)
  R(a)
end molecule types
begin seed species
  A(b)@EC 4.0
  R(a)@PM 3.0
  A(b)@CP 1.0
end seed species
begin observables
  Molecules A_ec A()@EC
  Molecules AA_ec A(b!1).A(b!1)@EC
  Molecules AR_pm A(b!1)@EC.R(a!1)@PM
  Molecules A_cp A()@CP
end observables
begin reaction rules
  0 -> A(b)@EC ksyn
  A(b)@EC + A(b)@EC <-> A(b!1).A(b!1)@EC kdim, kundim
  A(b)@EC + R(a)@PM <-> A(b!1)@EC.R(a!1)@PM 0.5, 0.1
  A(b)@EC -> A(b)@CP ktrans
end reaction rules
end model
"""
    bngl_path = tmp_path / "comp_bind.bngl"
    sbml_path = tmp_path / "comp_bind.xml"
    bngl_path.write_text(bngl, encoding="utf-8")

    native = bionetgen.load(str(bngl_path))
    native_res = native.simulate(
        method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13
    )
    native.write_sbml(str(sbml_path))

    reimported = bionetgen.from_sbml(str(sbml_path))
    re_res = reimported.simulate(
        method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13
    )

    np.testing.assert_allclose(
        re_res.observables["AR_pm"],
        native_res.observables["AR_pm"],
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        re_res.observables["AA_ec"],
        native_res.observables["AA_ec"],
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        re_res.observables["A_cp"],
        native_res.observables["A_cp"],
        rtol=1e-6,
        atol=1e-8,
    )

    roadrunner = pytest.importorskip("roadrunner")
    rr = roadrunner.RoadRunner(str(sbml_path))
    rr.integrator.relative_tolerance = 1e-12
    rr.integrator.absolute_tolerance = 1e-15
    rr_res = rr.simulate(
        0.0, 3.0, 61, selections=["time", "S1", "S2", "S3", "S4", "S5"]
    )
    for col, sid in enumerate(("S1", "S2", "S3", "S4", "S5"), start=1):
        np.testing.assert_allclose(
            re_res.observables[sid], rr_res[:, col], rtol=1e-6, atol=1e-8
        )
