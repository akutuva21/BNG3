"""Regression tests for SBML variable-degree MathML roots and Index-1 DAE projection."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate

import bionetgen


def _write_sbml(tmp_path, name: str, body: str) -> str:
    path = tmp_path / f"{name}.xml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_sbml_variable_degree_root_succeeds_and_matches_quad(tmp_path):
    """Variable-expression <root><degree>...</degree></root> must not trigger
    a false-positive static division-by-zero rejection."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="var_root_model">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfParameters>
      <parameter id="n_odd" value="3" constant="true"/>
    </listOfParameters>
    <listOfSpecies>
      <species id="X" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="Z" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="W" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <rateRule variable="X">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.5</cn></math>
      </rateRule>
      <rateRule variable="Y">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.8</cn></math>
      </rateRule>
      <rateRule variable="Z">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply>
            <root/>
            <degree>
              <apply><plus/><cn>2.0</cn><apply><times/><cn>0.5</cn><ci>X</ci></apply></apply>
            </degree>
            <apply><plus/><cn>4.0</cn><ci>Y</ci></apply>
          </apply>
        </math>
      </rateRule>
      <rateRule variable="W">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply>
            <root/>
            <degree><ci>n_odd</ci></degree>
            <apply><minus/><ci>X</ci></apply>
          </apply>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""
    sbml_path = _write_sbml(tmp_path, "var_root", xml)
    model = bionetgen.from_sbml(sbml_path)
    res = model.simulate(method="ode", t_end=3.0, n_steps=30, rtol=1e-10, atol=1e-13)

    z_exact, _ = integrate.quad(
        lambda t: (4.0 + 1.0 + 0.8 * t) ** (1.0 / (2.0 + 0.5 * (1.0 + 0.5 * t))),
        0.0,
        3.0,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    w_exact, _ = integrate.quad(
        lambda t: -((1.0 + 0.5 * t) ** (1.0 / 3.0)),
        0.0,
        3.0,
        epsabs=1e-14,
        epsrel=1e-13,
    )

    assert abs(float(res.observables["Z"][-1]) - z_exact) < 1e-8
    assert abs(float(res.observables["W"][-1]) - w_exact) < 1e-8


def test_sbml_literal_zero_degree_root_still_rejected(tmp_path):
    """Literal zero-degree <root><degree><cn>0</cn></degree>...</root> must
    remain rejected as a literal division by zero."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="zero_deg_root">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="c" initialAmount="2" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <rateRule variable="X">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><root/><degree><cn>0</cn></degree><ci>X</ci></apply>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""
    sbml_path = _write_sbml(tmp_path, "zero_deg_root", xml)
    with pytest.raises(bionetgen.BioNetGenError, match="literal division by zero"):
        bionetgen.from_sbml(sbml_path)


def test_sbml_dae_plain_output_projects_algebraic_manifold(tmp_path):
    """Index-1 DAE without events must project algebraic states onto the
    manifold at every output point when algebraic variables are suppressed from
    IDA error control."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="plain_dae">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="2" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialAmount="5" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <rateRule variable="A">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.5</cn></math>
      </rateRule>
      <algebraicRule>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><minus/><apply><times/><ci>A</ci><ci>B</ci></apply><cn>10</cn></apply>
        </math>
      </algebraicRule>
    </listOfRules>
  </model>
</sbml>
"""
    sbml_path = _write_sbml(tmp_path, "plain_dae", xml)
    model = bionetgen.from_sbml(sbml_path)
    res = model.simulate(method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13)

    ts = np.asarray(res.time, dtype=float)
    b_exact = 10.0 / (2.0 + 0.5 * ts)
    b_got = np.asarray(res.observables["B"], dtype=float)
    assert float(np.max(np.abs(b_got - b_exact))) < 1e-9


def test_sbml_dae_immediate_and_delayed_events_project_algebraic_state(tmp_path):
    """Both immediate and delayed DAE events (useValuesFromTriggerTime true and
    false) must observe manifold-consistent algebraic values at trigger and
    execution instants."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="dae_events">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfParameters>
      <parameter id="K" value="4" constant="false"/>
    </listOfParameters>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="2" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialAmount="2" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="Y_imm" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="Y_uvt" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="Y_uvf" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <rateRule variable="A">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.5</cn></math>
      </rateRule>
      <algebraicRule>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><minus/><apply><times/><ci>A</ci><ci>B</ci></apply><ci>K</ci></apply>
        </math>
      </algebraicRule>
    </listOfRules>
    <listOfEvents>
      <event id="e_imm" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
              <geq/>
              <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>
              <cn>0.8</cn>
            </apply>
          </math>
        </trigger>
        <listOfEventAssignments>
          <eventAssignment variable="Y_imm">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>B</ci></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
      <event id="e_k" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
              <geq/>
              <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>
              <cn>0.8</cn>
            </apply>
          </math>
        </trigger>
        <delay>
          <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.5</cn></math>
        </delay>
        <listOfEventAssignments>
          <eventAssignment variable="K">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>10</cn></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
      <event id="e_uvt" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
              <geq/>
              <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>
              <cn>0.8</cn>
            </apply>
          </math>
        </trigger>
        <delay>
          <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.7</cn></math>
        </delay>
        <listOfEventAssignments>
          <eventAssignment variable="Y_uvt">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>B</ci></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
      <event id="e_uvf" useValuesFromTriggerTime="false">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
              <geq/>
              <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>
              <cn>0.8</cn>
            </apply>
          </math>
        </trigger>
        <delay>
          <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.7</cn></math>
        </delay>
        <listOfEventAssignments>
          <eventAssignment variable="Y_uvf">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>B</ci></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>
"""
    sbml_path = _write_sbml(tmp_path, "dae_events", xml)
    model = bionetgen.from_sbml(sbml_path)
    res = model.simulate(method="ode", t_end=3.0, n_steps=60, rtol=1e-10, atol=1e-13)

    ts = np.asarray(res.time, dtype=float)
    k_exact = np.where(ts < 1.3 - 1e-12, 4.0, 10.0)
    b_exact = k_exact / (2.0 + 0.5 * ts)
    assert float(np.max(np.abs(np.asarray(res.observables["B"]) - b_exact))) < 1e-9
    assert abs(float(res.observables["Y_imm"][-1]) - (4.0 / 2.4)) < 1e-9
    assert abs(float(res.observables["Y_uvt"][-1]) - (4.0 / 2.4)) < 1e-9
    assert abs(float(res.observables["Y_uvf"][-1]) - (10.0 / 2.75)) < 1e-9
