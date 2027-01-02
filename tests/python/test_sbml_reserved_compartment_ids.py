"""Regression tests for SBML compartments whose IDs collide with BNGL lexer keywords."""

from __future__ import annotations

import math

import pytest

import bionetgen

try:
    import roadrunner

    HAS_ROADRUNNER = True
except Exception:
    HAS_ROADRUNNER = False


def _l3v2(body: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">\n'
        '  <model id="m">\n'
        f"{body}\n"
        "  </model>\n"
        "</sbml>\n"
    )


@pytest.mark.parametrize("comp_id", ["t", "pi", "exp", "min", "time"])
@pytest.mark.parametrize("atomize", [False, True])
def test_static_reserved_keyword_compartment_in_reaction_and_rate_rule(
    tmp_path, comp_id: str, atomize: bool
):
    """A static SBML compartment named after a BNGL keyword resolves in reactions and rules."""
    xml = _l3v2(f"""
    <listOfCompartments>
      <compartment id="{comp_id}" spatialDimensions="3" size="2.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="{comp_id}" initialConcentration="3.0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="{comp_id}" initialAmount="0.0"
               hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <rateRule variable="Y">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><plus/><ci>A</ci><ci>{comp_id}</ci></apply>
        </math>
      </rateRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><cn>0.5</cn><ci>A</ci><ci>{comp_id}</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
    """)
    sbml_path = tmp_path / f"comp_{comp_id}.xml"
    sbml_path.write_text(xml, encoding="utf-8")

    # Closed-form solution:
    # A_amt(0) = 6, dA_amt/dt = -0.5 * A_amt => A_amt(t) = 6*exp(-0.5*t), [A](t) = 3*exp(-0.5*t)
    # dY/dt = [A](t) + 2 => Y(t) = 6*(1 - exp(-0.5*t)) + 2*t
    t_end = 2.0
    expected_a_amt = 6.0 * math.exp(-0.5 * t_end)
    expected_y = 6.0 * (1.0 - math.exp(-0.5 * t_end)) + 2.0 * t_end

    model = bionetgen.from_sbml(str(sbml_path), atomize=atomize)
    res = model.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-13)
    assert float(res.observables["A"][-1]) == pytest.approx(
        expected_a_amt, rel=1e-6, abs=1e-8
    )
    assert float(res.observables["Y"][-1]) == pytest.approx(
        expected_y, rel=1e-6, abs=1e-8
    )

    if HAS_ROADRUNNER and not atomize and comp_id == "t":
        rr = roadrunner.RoadRunner(str(sbml_path))
        rr.integrator.relative_tolerance = 1e-12
        rr.integrator.absolute_tolerance = 1e-15
        rr_res = rr.simulate(0.0, t_end, 21)
        cols = list(rr_res.colnames)
        rr_a_amt = float(rr_res[-1, cols.index("[A]")]) * 2.0
        rr_y_amt = float(rr_res[-1, cols.index("[Y]")]) * 2.0
        assert float(res.observables["A"][-1]) == pytest.approx(
            rr_a_amt, rel=1e-6, abs=1e-8
        )
        assert float(res.observables["Y"][-1]) == pytest.approx(
            rr_y_amt, rel=1e-6, abs=1e-8
        )


def test_reserved_compartment_does_not_clobber_distinct_suffixed_parameter(tmp_path):
    """A compartment named 't' and a distinct parameter named 't_id' remain distinct."""
    xml = _l3v2("""
    <listOfCompartments>
      <compartment id="t" spatialDimensions="3" size="2.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="t" initialConcentration="3.0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="t_id" value="0.25" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>t_id</ci><ci>A</ci><ci>t</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
    """)
    sbml_path = tmp_path / "comp_t_and_param_t_id.xml"
    sbml_path.write_text(xml, encoding="utf-8")

    # dA_amt/dt = -0.25 * [A] * 2.0 = -0.25 * A_amt => A_amt(2) = 6 * exp(-0.5)
    expected_a_amt = 6.0 * math.exp(-0.5)
    model = bionetgen.from_sbml(str(sbml_path), atomize=False)
    res = model.simulate(method="ode", t_end=2.0, n_steps=20, rtol=1e-10, atol=1e-13)
    assert float(res.observables["A"][-1]) == pytest.approx(
        expected_a_amt, rel=1e-6, abs=1e-8
    )


@pytest.mark.parametrize("atomize", [False, True])
def test_rate_rule_on_reserved_keyword_compartment(tmp_path, atomize: bool):
    """A RateRule on a reserved-keyword compartment emits matching molecule compartments."""
    xml = _l3v2("""
    <listOfCompartments>
      <compartment id="t" spatialDimensions="3" size="2.0" constant="false"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="t" initialConcentration="3.0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <rateRule variable="t">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.5</cn></math>
      </rateRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="R1" reversible="false">
        <listOfReactants>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><cn>0.5</cn><ci>A</ci><ci>t</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
    """)
    sbml_path = tmp_path / "rr_comp_t.xml"
    sbml_path.write_text(xml, encoding="utf-8")

    # V(t) = 2 + 0.5*t => V(2) = 3.0; dA_amt/dt = -0.5 * ([A]*V) = -0.5 * A_amt => A_amt(2) = 6*exp(-1)
    t_end = 2.0
    expected_a_amt = 6.0 * math.exp(-0.5 * t_end)
    model = bionetgen.from_sbml(str(sbml_path), atomize=atomize)
    res = model.simulate(method="ode", t_end=t_end, n_steps=20, rtol=1e-10, atol=1e-13)
    assert float(res.observables["A"][-1]) == pytest.approx(
        expected_a_amt, rel=1e-6, abs=1e-8
    )
    assert float(res.observables["t_id_amt"][-1]) == pytest.approx(
        3.0, rel=1e-6, abs=1e-8
    )


def test_parameter_rate_rule_in_reserved_keyword_compartment(tmp_path):
    """A parameter RateRule hosted in a reserved-keyword compartment simulates cleanly."""
    xml = _l3v2("""
    <listOfCompartments>
      <compartment id="pi" spatialDimensions="3" size="2.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="Y" compartment="pi" initialAmount="1.0"
               hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="1.0" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="k">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0.5</cn></math>
      </rateRule>
      <rateRule variable="Y">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k</ci><ci>pi</ci></apply>
        </math>
      </rateRule>
    </listOfRules>
    """)
    sbml_path = tmp_path / "param_rr_in_comp_pi.xml"
    sbml_path.write_text(xml, encoding="utf-8")

    # k(t) = 1 + 0.5*t, dY/dt = 2*(1 + 0.5*t) = 2 + t => Y(2) = 1 + 4 + 2 = 7.0
    model = bionetgen.from_sbml(str(sbml_path), atomize=False)
    res = model.simulate(method="ode", t_end=2.0, n_steps=20, rtol=1e-10, atol=1e-13)
    assert float(res.observables["Y"][-1]) == pytest.approx(7.0, rel=1e-6, abs=1e-8)
