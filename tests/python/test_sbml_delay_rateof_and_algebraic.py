"""Regression tests for SBML delay(rateOf(...)) prehistory and algebraic-variable delays.

Grounded in SBML Level 3 Version 2 Core Section 3.4.6 (pre-simulation history of
``rateOf`` is zero for ``t < 0``) and exact closed-form integrals.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import bionetgen

_L3V2 = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">\n'
)
_MML = 'xmlns="http://www.w3.org/1998/Math/MathML"'
_TIME = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>'
_DELAY = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/delay">delay</csymbol>'
_RATEOF = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol>'


def _sim_sbml(
    tmp_path: Path, name: str, xml: str, t_end: float = 3.0, n_steps: int = 60
):
    sbml_path = tmp_path / f"{name}.xml"
    sbml_path.write_text(xml, encoding="utf-8")
    model = bionetgen.from_sbml(str(sbml_path))
    return model.simulate("ode", t_end=t_end, n_steps=n_steps, rtol=1e-10, atol=1e-13)


def test_delay_rateof_dynamic_event_parameter_prehistory_is_zero(tmp_path: Path):
    """delay(rateOf(X), 0.5) with event-mutated rate parameter must be 0 for t < 0.5."""
    xml = _L3V2 + f"""
<model id="delay_rateof_event">
  <listOfCompartments><compartment id="c" size="1.0" spatialDimensions="3" constant="true"/></listOfCompartments>
  <listOfSpecies>
    <species id="X" compartment="c" initialAmount="1.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="1.0" constant="false"/></listOfParameters>
  <listOfRules>
    <rateRule variable="X"><math {_MML}><apply><times/><ci>k</ci><ci>X</ci></apply></math></rateRule>
    <rateRule variable="Y"><math {_MML}><apply>{_DELAY}<apply>{_RATEOF}<ci>X</ci></apply><cn>0.5</cn></apply></math></rateRule>
  </listOfRules>
  <listOfEvents>
    <event id="e1" useValuesFromTriggerTime="true">
      <trigger initialValue="true" persistent="true"><math {_MML}><apply><geq/>{_TIME}<cn>1.0</cn></apply></math></trigger>
      <listOfEventAssignments><eventAssignment variable="k"><math {_MML}><cn>0.2</cn></math></eventAssignment></listOfEventAssignments>
    </event>
  </listOfEvents>
</model></sbml>"""
    res = _sim_sbml(tmp_path, "delay_rateof_event", xml, t_end=3.0, n_steps=60)
    for idx, t in [(10, 0.5), (20, 1.0), (30, 1.5), (40, 2.0), (60, 3.0)]:
        if t <= 0.5:
            expected = 0.0
        else:
            u = t - 0.5
            x_u = math.exp(u) if u <= 1.0 else math.exp(1.0) * math.exp(0.2 * (u - 1.0))
            expected = x_u - 1.0
        assert res.observables["Y"][idx] == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_delay_rateof_nonlinear_ode_prehistory_is_zero(tmp_path: Path):
    """delay(rateOf(X), 0.5) for nonlinear X' = 0.2*X^2 must be 0 for t < 0.5."""
    xml = _L3V2 + f"""
<model id="delay_rateof_nonlinear">
  <listOfCompartments><compartment id="c" size="1.0" spatialDimensions="3" constant="true"/></listOfCompartments>
  <listOfSpecies>
    <species id="X" compartment="c" initialAmount="1.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <rateRule variable="X"><math {_MML}><apply><times/><cn>0.2</cn><apply><power/><ci>X</ci><cn>2</cn></apply></apply></math></rateRule>
    <rateRule variable="Y"><math {_MML}><apply>{_DELAY}<apply>{_RATEOF}<ci>X</ci></apply><cn>0.5</cn></apply></math></rateRule>
  </listOfRules>
</model></sbml>"""
    res = _sim_sbml(tmp_path, "delay_rateof_nonlinear", xml, t_end=2.5, n_steps=50)
    for idx, t in [(10, 0.5), (20, 1.0), (40, 2.0), (50, 2.5)]:
        expected = 0.0 if t <= 0.5 else (1.0 / (1.0 - 0.2 * (t - 0.5)) - 1.0)
        assert res.observables["Y"][idx] == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_delay_rateof_constant_rate_rule_prehistory_is_zero(tmp_path: Path):
    """delay(rateOf(X), 0.5) for constant X' = 2.0 must be 0 for t < 0.5."""
    xml = _L3V2 + f"""
<model id="delay_rateof_const">
  <listOfCompartments><compartment id="c" size="1.0" spatialDimensions="3" constant="true"/></listOfCompartments>
  <listOfSpecies>
    <species id="X" compartment="c" initialAmount="1.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <rateRule variable="X"><math {_MML}><cn>2.0</cn></math></rateRule>
    <rateRule variable="Y"><math {_MML}><apply>{_DELAY}<apply>{_RATEOF}<ci>X</ci></apply><cn>0.5</cn></apply></math></rateRule>
  </listOfRules>
</model></sbml>"""
    res = _sim_sbml(tmp_path, "delay_rateof_const", xml, t_end=2.0, n_steps=40)
    for idx, t in [(10, 0.5), (20, 1.0), (40, 2.0)]:
        expected = 0.0 if t <= 0.5 else 2.0 * (t - 0.5)
        assert res.observables["Y"][idx] == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_delay_compound_expression_with_rateof_prehistory(tmp_path: Path):
    """delay(3 + 2*rateOf(X), 0.5) zeros only rateOf(X) for t < 0.5."""
    xml = _L3V2 + f"""
<model id="delay_compound_rateof">
  <listOfCompartments><compartment id="c" size="1.0" spatialDimensions="3" constant="true"/></listOfCompartments>
  <listOfSpecies>
    <species id="X" compartment="c" initialAmount="1.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <rateRule variable="X"><math {_MML}><apply><times/><cn>0.2</cn><apply><power/><ci>X</ci><cn>2</cn></apply></apply></math></rateRule>
    <rateRule variable="Y"><math {_MML}>
      <apply>{_DELAY}
        <apply><plus/><cn>3.0</cn><apply><times/><cn>2.0</cn><apply>{_RATEOF}<ci>X</ci></apply></apply></apply>
        <cn>0.5</cn>
      </apply>
    </math></rateRule>
  </listOfRules>
</model></sbml>"""
    res = _sim_sbml(tmp_path, "delay_compound_rateof", xml, t_end=2.5, n_steps=50)
    for idx, t in [(10, 0.5), (20, 1.0), (50, 2.5)]:
        rate_part = 0.0 if t <= 0.5 else 2.0 * (1.0 / (1.0 - 0.2 * (t - 0.5)) - 1.0)
        expected = 3.0 * t + rate_part
        assert res.observables["Y"][idx] == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_delay_of_algebraic_species_does_not_silently_constant_fold(tmp_path: Path):
    """delay(X, 0.5) where X is determined by an algebraicRule must not fold to X(0)."""
    xml = _L3V2 + f"""
<model id="alg_species_delay">
  <listOfCompartments><compartment id="c" size="1.0" spatialDimensions="3" constant="true"/></listOfCompartments>
  <listOfSpecies>
    <species id="A" compartment="c" initialAmount="2.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="X" compartment="c" initialAmount="1.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfRules>
    <rateRule variable="A"><math {_MML}><cn>1.0</cn></math></rateRule>
    <algebraicRule><math {_MML}><apply><minus/><apply><plus/><apply><power/><ci>X</ci><cn>2</cn></apply><ci>X</ci></apply><ci>A</ci></apply></math></algebraicRule>
    <rateRule variable="Y"><math {_MML}><apply>{_DELAY}<ci>X</ci><cn>0.5</cn></apply></math></rateRule>
  </listOfRules>
</model></sbml>"""
    with pytest.raises(
        (RuntimeError, bionetgen.BioNetGenError),
        match="DAE integration with delayed expressions|delay",
    ):
        _sim_sbml(tmp_path, "alg_species_delay", xml, t_end=3.0, n_steps=60)


def test_delay_of_algebraic_parameter_does_not_silently_constant_fold(tmp_path: Path):
    """delay(q, 0.5) where parameter q is determined by an algebraicRule must not fold to q(0)."""
    xml = _L3V2 + f"""
<model id="alg_param_delay">
  <listOfCompartments><compartment id="c" size="1.0" spatialDimensions="3" constant="true"/></listOfCompartments>
  <listOfSpecies>
    <species id="A" compartment="c" initialAmount="2.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    <species id="Y" compartment="c" initialAmount="0.0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="q" value="1.0" constant="false"/></listOfParameters>
  <listOfRules>
    <rateRule variable="A"><math {_MML}><cn>1.0</cn></math></rateRule>
    <algebraicRule><math {_MML}><apply><minus/><apply><plus/><apply><power/><ci>q</ci><cn>2</cn></apply><ci>q</ci></apply><ci>A</ci></apply></math></algebraicRule>
    <rateRule variable="Y"><math {_MML}><apply>{_DELAY}<ci>q</ci><cn>0.5</cn></apply></math></rateRule>
  </listOfRules>
</model></sbml>"""
    with pytest.raises(
        (RuntimeError, bionetgen.BioNetGenError),
        match="DAE integration with delayed expressions|delay",
    ):
        _sim_sbml(tmp_path, "alg_param_delay", xml, t_end=3.0, n_steps=60)
