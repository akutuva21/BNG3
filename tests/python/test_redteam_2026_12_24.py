"""Regression tests for daily red-team pass (2026-12-24)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from _extdep import require_extension

require_extension()
import bionetgen
import _bionetgen_cpp as _cpp


@pytest.mark.parametrize(
    "label,rhs_xml,factor",
    [
        ("bare", "<ci>S2</ci>", 1.0),
        ("scaled", "<apply><times/><cn>2</cn><ci>S2</ci></apply>", 2.0),
        ("sum", "<apply><plus/><ci>S1</ci><ci>S2</ci></apply>", 1.5),
    ],
)
def test_sbml_assignment_rule_referencing_assigned_species(
    tmp_path: Path, label: str, rhs_xml: str, factor: float
):
    """Parameter assignmentRule referencing an eliminated assignment-ruled species must not lower to a zero observable."""
    sbml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="assign_chain_{label}">
    <listOfCompartments><compartment id="c" spatialDimensions="3" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="S1" compartment="c" initialAmount="10" hasOnlySubstanceUnits="true" constant="false" boundaryCondition="false"/>
      <species id="S2" compartment="c" initialAmount="20" hasOnlySubstanceUnits="true" constant="false" boundaryCondition="true"/>
      <species id="S3" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true" constant="false" boundaryCondition="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="2" constant="true"/>
      <parameter id="P" value="0" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="S2">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k</ci><ci>S1</ci></apply>
        </math>
      </assignmentRule>
      <assignmentRule variable="P">
        <math xmlns="http://www.w3.org/1998/Math/MathML">{rhs_xml}</math>
      </assignmentRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants><speciesReference species="S1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>0.5</cn><ci>S1</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="R2" reversible="false">
        <listOfProducts><speciesReference species="S3" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>P</ci></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
    sbml_path = tmp_path / f"assign_{label}.xml"
    sbml_path.write_text(sbml, encoding="utf-8")

    # Exact closed-form: S1(t) = 10*exp(-0.5*t), S2(t) = 2*S1(t),
    # S3(2) = factor * int_0^2 20*exp(-0.5*t) dt = factor * 40 * (1 - exp(-1)).
    expected_s3 = factor * 40.0 * (1.0 - math.exp(-1.0))

    model = bionetgen.from_sbml(str(sbml_path))
    res = model.simulate(method="ode", t_end=2.0, n_steps=20, atol=1e-10, rtol=1e-10)
    assert float(res.observables["S3"][-1]) == pytest.approx(expected_s3, rel=1e-5)

    try:
        import roadrunner
    except ImportError:
        return
    rr = roadrunner.RoadRunner(str(sbml_path))
    rr.integrator.absolute_tolerance = 1e-10
    rr.integrator.relative_tolerance = 1e-10
    rr.timeCourseSelections = ["time", "S3"]
    rr_res = rr.simulate(0, 2.0, 21)
    assert float(res.observables["S3"][-1]) == pytest.approx(
        float(rr_res["S3"][-1]), rel=1e-5
    )


def test_sbml_assignment_rule_referencing_algebraic_species_and_dae_roundtrip(
    tmp_path: Path,
):
    """DAE exported by write_sbml and re-imported via from_sbml must preserve algebraic species assignmentRules."""
    bngl = """
begin model
begin parameters
  c 2.0
end parameters
begin molecule types
  X()
  Z()
  W()
end molecule types
begin seed species
  X() 10
  Z() 20
  W() 0
end seed species
begin observables
  Molecules Xtot X()
  Molecules Ztot Z()
  Molecules Wtot W()
end observables
begin functions
  alg_res() = Ztot - c * Xtot
end functions
begin reaction rules
  X() -> 0 0.5
  0 -> W() Ztot
end reaction rules
end model
"""
    bngl_path = tmp_path / "dae.bngl"
    bngl_path.write_text(bngl, encoding="utf-8")
    cpp_model = _cpp.parse_file(str(bngl_path))
    orig = bionetgen.BioNetGenModel(cpp_model, algebraic_rules=[("Ztot", "alg_res()")])
    orig.generate_network()
    res_orig = orig.simulate(
        method="ode", t_end=2.0, n_steps=20, atol=1e-10, rtol=1e-10
    )

    sbml_path = tmp_path / "dae.xml"
    orig.write_sbml(str(sbml_path))

    reimported = bionetgen.from_sbml(str(sbml_path))
    res_rt = reimported.simulate(
        method="ode", t_end=2.0, n_steps=20, atol=1e-10, rtol=1e-10
    )

    exact_w = 40.0 * (1.0 - math.exp(-1.0))
    assert float(res_orig.observables["Wtot"][-1]) == pytest.approx(exact_w, rel=1e-5)
    assert float(res_rt.observables["Wtot"][-1]) == pytest.approx(exact_w, rel=1e-5)
    assert float(res_rt.observables["Wtot"][-1]) == pytest.approx(
        float(res_orig.observables["Wtot"][-1]), rel=1e-5
    )
