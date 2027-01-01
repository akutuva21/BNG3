"""Regression tests for SBML reaction-referenced InitialAssignments and
event-mutated boundary concentration species in varying compartments.

Verified against SBML Level 3 Version 2 Core semantics (§4.8 InitialAssignment,
§4.6.5/§4.6.8 Species concentration/amount conservation, §4.12 Event),
exact closed-form analytical solutions, and libRoadRunner.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import bionetgen

M_NS = 'xmlns="http://www.w3.org/1998/Math/MathML"'
SBML_HDR = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">\n'
)
TIME_CSYM = (
    '<csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>'
)


def _sim_sbml(tmp_path: Path, name: str, xml_text: str, *, atomize: bool = False):
    path = tmp_path / f"{name}.xml"
    path.write_text(xml_text, encoding="utf-8")
    model = bionetgen.from_sbml(str(path), atomize=atomize)
    return model.simulate(
        method="ode",
        t_start=0.0,
        t_end=3.0,
        n_steps=60,
        rtol=1e-10,
        atol=1e-13,
    )


@pytest.mark.parametrize("atomize", [False, True])
def test_parameter_initial_assignment_from_reaction_id_is_evaluated_at_t0(
    tmp_path: Path, atomize: bool
) -> None:
    """SBML L3V2 §4.8: InitialAssignment p0 = R1 evaluates R1(0), not R1(t)."""
    xml = f"""{SBML_HDR}
<model id="ia_param_rxn">
  <listOfCompartments>
    <compartment id="c" spatialDimensions="3" size="2.0" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="A" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    <species id="B" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
    <parameter id="p0" constant="true"/>
  </listOfParameters>
  <listOfInitialAssignments>
    <initialAssignment symbol="p0"><math {M_NS}><ci>R1</ci></math></initialAssignment>
    <initialAssignment symbol="A"><math {M_NS}><cn>3.0</cn></math></initialAssignment>
  </listOfInitialAssignments>
  <listOfRules>
    <rateRule variable="Y"><math {M_NS}><ci>p0</ci></math></rateRule>
  </listOfRules>
  <listOfReactions>
    <reaction id="R1" reversible="false">
      <listOfReactants><speciesReference species="A" stoichiometry="1.0" constant="true"/></listOfReactants>
      <listOfProducts><speciesReference species="B" stoichiometry="1.0" constant="true"/></listOfProducts>
      <kineticLaw><math {M_NS}><apply><times/><cn>0.5</cn><ci>A</ci><ci>c</ci></apply></math></kineticLaw>
    </reaction>
  </listOfReactions>
</model>
</sbml>
"""
    res = _sim_sbml(tmp_path, f"ia_param_rxn_{atomize}", xml, atomize=atomize)
    # R1(0) = 0.5 * 3.0 * 2.0 = 3.0 (constant for all t) => Y(3) = 9.0
    assert float(res.observables["Y"][-1]) == pytest.approx(9.0, rel=1e-7, abs=1e-8)
    assert float(res.observables["A"][-1]) == pytest.approx(
        6.0 * math.exp(-1.5), rel=1e-7, abs=1e-8
    )


@pytest.mark.parametrize("atomize", [False, True])
def test_compartment_initial_assignment_from_reaction_id_stays_constant(
    tmp_path: Path, atomize: bool
) -> None:
    """SBML L3V2 §4.8: InitialAssignment V = 1 + R1 evaluates at t=0 and stays constant."""
    xml = f"""{SBML_HDR}
<model id="ia_comp_rxn">
  <listOfCompartments>
    <compartment id="c1" spatialDimensions="3" size="1.0" constant="true"/>
    <compartment id="V" spatialDimensions="3" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="A" compartment="c1" initialAmount="4.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="S" compartment="V" initialConcentration="2.0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c1" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfInitialAssignments>
    <initialAssignment symbol="V"><math {M_NS}><apply><plus/><cn>1.0</cn><ci>R1</ci></apply></math></initialAssignment>
  </listOfInitialAssignments>
  <listOfReactions>
    <reaction id="R1" reversible="false">
      <listOfReactants><speciesReference species="A" stoichiometry="1.0" constant="true"/></listOfReactants>
      <kineticLaw><math {M_NS}><apply><times/><cn>0.5</cn><ci>A</ci></apply></math></kineticLaw>
    </reaction>
  </listOfReactions>
  <listOfRules>
    <rateRule variable="Y"><math {M_NS}><ci>V</ci></math></rateRule>
  </listOfRules>
</model>
</sbml>
"""
    res = _sim_sbml(tmp_path, f"ia_comp_rxn_{atomize}", xml, atomize=atomize)
    # R1(0) = 0.5 * 4.0 = 2.0 => V = 3.0 constant => S_amt = 6.0, Y(3) = 9.0
    assert float(res.observables["S"][-1]) == pytest.approx(6.0, rel=1e-7, abs=1e-8)
    assert float(res.observables["Y"][-1]) == pytest.approx(9.0, rel=1e-7, abs=1e-8)


def test_event_parameter_initial_assignment_from_reaction_id_with_local_param(
    tmp_path: Path,
) -> None:
    """Event-mutated parameter initialized from a reaction with a shadowing localParameter."""
    xml = f"""{SBML_HDR}
<model id="ia_ev_param_rxn">
  <listOfCompartments>
    <compartment id="c" spatialDimensions="3" size="1.0" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="A" compartment="c" initialAmount="4.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
    <parameter id="k" value="10.0" constant="true"/>
    <parameter id="p0" constant="false"/>
  </listOfParameters>
  <listOfInitialAssignments>
    <initialAssignment symbol="p0"><math {M_NS}><ci>R1</ci></math></initialAssignment>
  </listOfInitialAssignments>
  <listOfReactions>
    <reaction id="R1" reversible="false">
      <listOfReactants><speciesReference species="A" stoichiometry="1.0" constant="true"/></listOfReactants>
      <kineticLaw>
        <math {M_NS}><apply><times/><ci>k</ci><ci>A</ci></apply></math>
        <listOfLocalParameters>
          <localParameter id="k" value="0.5"/>
        </listOfLocalParameters>
      </kineticLaw>
    </reaction>
  </listOfReactions>
  <listOfRules>
    <rateRule variable="Y"><math {M_NS}><ci>p0</ci></math></rateRule>
  </listOfRules>
  <listOfEvents>
    <event id="E1" useValuesFromTriggerTime="true">
      <trigger initialValue="true" persistent="true">
        <math {M_NS}><apply><gt/>{TIME_CSYM}<cn>1.5</cn></apply></math>
      </trigger>
      <listOfEventAssignments>
        <eventAssignment variable="p0"><math {M_NS}><cn>5.0</cn></math></eventAssignment>
      </listOfEventAssignments>
    </event>
  </listOfEvents>
</model>
</sbml>
"""
    res = _sim_sbml(tmp_path, "ia_ev_param_rxn", xml, atomize=False)
    # R1(0) = 0.5 * 4.0 = 2.0 on [0, 1.5], then p0 = 5.0 on (1.5, 3.0] => Y(3) = 3.0 + 7.5 = 10.5
    assert float(res.observables["Y"][-1]) == pytest.approx(10.5, rel=1e-7, abs=1e-8)


@pytest.mark.parametrize("atomize", [False, True])
def test_boundary_conc_species_event_in_rate_rule_compartment_conserves_amount(
    tmp_path: Path, atomize: bool
) -> None:
    """SBML L3V2 §4.6.5/§4.6.8: boundaryCondition=true concentration species
    without a RateRule keeps constant amount between events in a growing compartment.
    """
    xml = f"""{SBML_HDR}
<model id="bc_ev_rr_comp">
  <listOfCompartments>
    <compartment id="V" spatialDimensions="3" size="2.0" constant="false"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="S" compartment="V" initialConcentration="3.0" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>
    <species id="Y" compartment="V" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <rateRule variable="V"><math {M_NS}><cn>0.5</cn></math></rateRule>
    <rateRule variable="Y"><math {M_NS}><ci>S</ci></math></rateRule>
  </listOfRules>
  <listOfEvents>
    <event id="E1" useValuesFromTriggerTime="true">
      <trigger initialValue="true" persistent="true">
        <math {M_NS}><apply><gt/>{TIME_CSYM}<cn>1.0</cn></apply></math>
      </trigger>
      <listOfEventAssignments>
        <eventAssignment variable="S"><math {M_NS}><cn>5.0</cn></math></eventAssignment>
      </listOfEventAssignments>
    </event>
  </listOfEvents>
</model>
</sbml>
"""
    res = _sim_sbml(tmp_path, f"bc_ev_rr_comp_{atomize}", xml, atomize=atomize)
    # V(t) = 2 + 0.5t. On [0,1], S_amt = 6 => [S] = 6 / (2 + 0.5t).
    # At t=1 (V=2.5), event sets [S] = 5 => S_amt = 12.5 => [S] = 12.5 / (2 + 0.5t).
    # Y(3) = 12*ln(2.5/2) + 25*ln(3.5/2.5).
    expected_y = 12.0 * math.log(2.5 / 2.0) + 25.0 * math.log(3.5 / 2.5)
    assert float(res.observables["S"][-1]) == pytest.approx(12.5, rel=1e-7, abs=1e-8)
    assert float(res.observables["Y"][-1]) == pytest.approx(
        expected_y, rel=1e-7, abs=1e-8
    )


def test_boundary_conc_species_event_in_assignment_rule_compartment(
    tmp_path: Path,
) -> None:
    """Boundary concentration species modified only by an Event must not trigger
    the concentration-RateRule-in-AssignmentRule-compartment rejection.
    """
    xml = f"""{SBML_HDR}
<model id="bc_ev_ar_comp">
  <listOfCompartments>
    <compartment id="V" spatialDimensions="3" size="2.0" constant="false"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="S" compartment="V" initialConcentration="3.0" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>
    <species id="Y" compartment="V" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <assignmentRule variable="V">
      <math {M_NS}><apply><plus/><cn>2.0</cn><apply><times/><cn>0.5</cn>{TIME_CSYM}</apply></apply></math>
    </assignmentRule>
    <rateRule variable="Y"><math {M_NS}><ci>S</ci></math></rateRule>
  </listOfRules>
  <listOfEvents>
    <event id="E1" useValuesFromTriggerTime="true">
      <trigger initialValue="true" persistent="true">
        <math {M_NS}><apply><gt/>{TIME_CSYM}<cn>1.0</cn></apply></math>
      </trigger>
      <listOfEventAssignments>
        <eventAssignment variable="S"><math {M_NS}><cn>5.0</cn></math></eventAssignment>
      </listOfEventAssignments>
    </event>
  </listOfEvents>
</model>
</sbml>
"""
    res = _sim_sbml(tmp_path, "bc_ev_ar_comp", xml, atomize=False)
    expected_y = 12.0 * math.log(2.5 / 2.0) + 25.0 * math.log(3.5 / 2.5)
    assert float(res.observables["S"][-1]) == pytest.approx(12.5, rel=1e-7, abs=1e-8)
    assert float(res.observables["Y"][-1]) == pytest.approx(
        expected_y, rel=1e-7, abs=1e-8
    )


def test_explicit_zero_concentration_rate_rule_still_preserves_concentration(
    tmp_path: Path,
) -> None:
    """Control: an explicit SBML <rateRule variable="S">0</rateRule> holds [S] constant
    (so S_amt = [S] * V(t) grows with V(t)).
    """
    xml = f"""{SBML_HDR}
<model id="explicit_zero_conc_rr">
  <listOfCompartments>
    <compartment id="V" spatialDimensions="3" size="2.0" constant="false"/>
  </listOfCompartments>
  <listOfSpecies>
    <species id="S" compartment="V" initialConcentration="3.0" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>
    <species id="Y" compartment="V" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <rateRule variable="V"><math {M_NS}><cn>0.5</cn></math></rateRule>
    <rateRule variable="S"><math {M_NS}><cn>0.0</cn></math></rateRule>
    <rateRule variable="Y"><math {M_NS}><ci>S</ci></math></rateRule>
  </listOfRules>
</model>
</sbml>
"""
    res = _sim_sbml(tmp_path, "explicit_zero_conc_rr", xml, atomize=False)
    # Explicit d[S]/dt = 0 => [S] = 3.0 => S_amt(3) = 3.0 * 3.5 = 10.5, Y(3) = 9.0
    assert float(res.observables["S"][-1]) == pytest.approx(10.5, rel=1e-7, abs=1e-8)
    assert float(res.observables["Y"][-1]) == pytest.approx(9.0, rel=1e-7, abs=1e-8)
