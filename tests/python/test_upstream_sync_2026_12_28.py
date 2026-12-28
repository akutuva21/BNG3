"""Focused regression tests for 2026-12-28 upstream sync (BioNetGen, NFsim, PyBioNetGen)."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import bionetgen
from bionetgen import _bionetgen_cpp as cpp

REPO_ROOT = Path(__file__).resolve().parents[2]
PERL2_DIR = REPO_ROOT / "legacy" / "perl" / "Perl2"


def _run_bngl(tmp_path: Path, name: str, bngl: str):
    path = tmp_path / f"{name}.bngl"
    path.write_text(bngl, encoding="utf-8")
    out_dir = tmp_path / f"{name}_out"
    return bionetgen.run(str(path), out=str(out_dir), suppress=True), out_dir


# ---------------------------------------------------------------------------
# RuleWorld/bionetgen regressions (a2770c3a..49f75488)
# ---------------------------------------------------------------------------


def test_bng_write_xml_emits_compartment_size_parameter_and_expression(tmp_path):
    """RuleWorld/bionetgen #347 / #382: writeXML emits sizeParameter / sizeExpression."""
    bngl = """
begin model
begin parameters
    V_ec 2.5
    V_cp 1.25
end parameters
begin molecule types
    A()
end molecule types
begin compartments
    EC 3 V_ec
    PM 2 1 EC
    CP 3 2*V_cp PM
end compartments
begin seed species
    @EC:A() 10
end seed species
begin observables
    Molecules Atot A()
end observables
begin reaction rules
    @EC:A() -> @CP:A() 0.1
end reaction rules
end model
writeXML()
"""
    _, out_dir = _run_bngl(tmp_path, "xml_comp_size", bngl)
    xml_path = out_dir / "xml_comp_size.xml"
    assert xml_path.is_file()
    root = ET.parse(xml_path).getroot()
    comps = {
        el.attrib["id"]: el.attrib
        for el in root.iter()
        if el.tag.lower().endswith("compartment") and "id" in el.attrib
    }
    assert comps["EC"].get("sizeParameter") == "V_ec"
    assert comps["CP"].get("sizeExpression") == "2*V_cp" or "V_cp" in comps["CP"].get(
        "sizeExpression", ""
    )
    # Retained Perl2 mirror carries the upstream #347 change.
    assert "sizeParameter" in (PERL2_DIR / "Compartment.pm").read_text(encoding="utf-8")
    assert "sizeExpression" in (PERL2_DIR / "Compartment.pm").read_text(
        encoding="utf-8"
    )


def test_bng_write_xml_marks_reverse_rule_direction_minus_one(tmp_path):
    """RuleWorld/bionetgen #349 / #383: writeXML marks reverse half with direction="-1"."""
    bngl = """
begin model
begin parameters
    kf 0.5
    kr 0.2
    k1 0.1
end parameters
begin molecule types
    A(s~0~1)
end molecule types
begin seed species
    A(s~0) 10
end seed species
begin observables
    Molecules A1 A(s~1)
end observables
begin reaction rules
    Rev: A(s~0) <-> A(s~1) kf, kr
    Fwd: A(s~0) -> A(s~1) k1
end reaction rules
end model
writeXML()
"""
    _, out_dir = _run_bngl(tmp_path, "xml_rev_dir", bngl)
    xml_path = out_dir / "xml_rev_dir.xml"
    assert xml_path.is_file()
    root = ET.parse(xml_path).getroot()
    rules = {el.attrib["name"]: el.attrib for el in root.findall(".//{*}ReactionRule")}
    assert "Rev" in rules
    assert rules["Rev"].get("direction") is None
    rev_key = "_reverse__Rev" if "_reverse__Rev" in rules else "_reverse_Rev"
    assert rev_key in rules
    assert rules[rev_key].get("direction") == "-1"
    assert "Fwd" in rules
    assert rules["Fwd"].get("direction") is None
    assert "Direction" in (PERL2_DIR / "RxnRule.pm").read_text(encoding="utf-8")
    assert 'direction=\\"" . $rr->Direction' in (PERL2_DIR / "RxnRule.pm").read_text(
        encoding="utf-8"
    )


def test_bng_write_sbml_preserves_reactant_order_and_mm_hill(tmp_path):
    """RuleWorld/bionetgen #277 / #384: writeSBML preserves reactant order and lowers MM/Hill."""
    bngl = """
begin model
begin parameters
    kcat 2.0
    Km 5.0
    vmax 3.0
    Kh 4.0
    n 2
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 20
    E() 5
end seed species
begin observables
    Molecules Ptot P()
end observables
begin reaction rules
    R_mm: S() + E() -> P() + E() MM(kcat, Km)
    R_hill: S() -> P() Hill(vmax, Kh, n)
end reaction rules
end model
generate_network({overwrite=>1})
writeSBML()
"""
    _, out_dir = _run_bngl(tmp_path, "sbml_mm_hill", bngl)
    sbml_path = out_dir / "sbml_mm_hill_sbml.xml"
    assert sbml_path.is_file()
    root = ET.parse(sbml_path).getroot()
    rxns = root.findall(".//{*}reaction")
    assert len(rxns) == 2
    # Reactant order preserved: S1 (S) precedes S2 (E) in R_mm.
    mm_rxn = next(
        r
        for r in rxns
        if len(r.findall(".//{*}listOfReactants/{*}speciesReference")) == 2
    )
    reactant_ids = [
        ref.attrib["species"]
        for ref in mm_rxn.findall(".//{*}listOfReactants/{*}speciesReference")
    ]
    assert reactant_ids == ["S1", "S2"]
    # Both reactions carry non-empty kineticLaw MathML.
    for rxn in rxns:
        assert rxn.find(".//{*}kineticLaw/{*}math") is not None
    # Retained Perl2 mirrors carry #277 changes.
    assert "toMathMLString" in (PERL2_DIR / "RateLaw.pm").read_text(encoding="utf-8")


@pytest.mark.parametrize("n_products", [1, 2, 3])
def test_bng_hill_mm_supports_varied_product_counts(tmp_path, n_products):
    """RuleWorld/bionetgen #386: Hill/MM rate laws work for 1, 2, or 3 products."""
    prods = " + ".join(f"P{i}()" for i in range(1, n_products + 1))
    mtypes = "\n".join(
        ["    S()", "    E()"] + [f"    P{i}()" for i in range(1, n_products + 1)]
    )
    bngl = f"""
begin model
begin parameters
    vmax 2.0
    Kh 5.0
    n 2
    kcat 1.5
    Km 4.0
end parameters
begin molecule types
{mtypes}
end molecule types
begin seed species
    S() 20
    E() 5
end seed species
begin observables
    Molecules Stot S()
    Molecules P1tot P1()
end observables
begin reaction rules
    S() -> {prods} Hill(vmax, Kh, n)
    S() + E() -> {prods} + E() MM(kcat, Km)
end reaction rules
end model
generate_network({{overwrite=>1}})
simulate({{method=>"ode",t_end=>2,n_steps=>4}})
"""
    res, _ = _run_bngl(tmp_path, f"hill_mm_p{n_products}", bngl)
    assert float(res[0]["P1tot"][-1]) > 0.0
    assert float(res[0]["Stot"][-1]) < 20.0


def test_bng_tfun_ast_node_and_right_continuous_knots(tmp_path):
    """RuleWorld/bionetgen #392 / #393: compound tfun() expressions and right-continuous knots."""
    bngl = """
begin model
begin molecule types
    A()
end molecule types
begin seed species
    A() 0
end seed species
begin observables
    Molecules Atot A()
end observables
begin functions
    k_comp() = 1 + tfun([0,1,1,2],[0,1,3,3],time,method=>"step")
end functions
begin reaction rules
    0 -> A() k_comp()
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>2,n_steps=>20})
"""
    res, _ = _run_bngl(tmp_path, "tfun_compound", bngl)
    # Integral of 1 + step([0,1,1,2],[0,1,3,3]) over [0,2]:
    # [0,1]: rate = 1 + 0 = 1 -> delta = 1; [1,2]: rate = 1 + 3 = 4 -> delta = 4; total = 5
    assert float(res[0]["Atot"][-1]) == pytest.approx(5.0, rel=0.05)
    assert "TFUN" in (PERL2_DIR / "Expression.pm").read_text(encoding="utf-8")


def test_bng_psa_default_poplevel_100_and_non_psa_option_guard(tmp_path):
    """RuleWorld/bionetgen #394/#395/#398: PSA defaults to poplevel=100; non-PSA poplevel fails closed."""
    bngl_psa = """
begin model
begin parameters
    k 0.5
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 500
end seed species
begin observables
    Molecules Atot A()
    Molecules Btot B()
end observables
begin reaction rules
    A() -> B() k
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"psa",t_end=>2,n_steps=>4,seed=>7})
"""
    res, _ = _run_bngl(tmp_path, "psa_default_poplevel", bngl_psa)
    assert float(res[0]["Atot"][-1]) + float(res[0]["Btot"][-1]) == pytest.approx(500.0)
    assert float(res[0]["Btot"][-1]) > 100.0

    # BNG3 intentionally fails closed when PSA-only poplevel is passed to non-PSA SSA.
    bngl_bad = bngl_psa.replace(
        'simulate({method=>"psa",t_end=>2,n_steps=>4,seed=>7})',
        'simulate({method=>"ssa",poplevel=>100,t_end=>1,n_steps=>2,seed=>7})',
    )
    bad_path = tmp_path / "ssa_poplevel_err.bngl"
    bad_path.write_text(bngl_bad, encoding="utf-8")
    with pytest.raises(Exception, match="poplevel"):
        bionetgen.run(str(bad_path), out=str(tmp_path / "ssa_err_out"), suppress=True)

    bng_action_pm = (PERL2_DIR / "BNGAction.pm").read_text(encoding="utf-8")
    assert '$params->{poplevel} = "100"' in bng_action_pm
    assert 'only used with method=>\\"psa\\"' in bng_action_pm


# ---------------------------------------------------------------------------
# RuleWorld/NFsim regressions (a0a586be..e28dfa6d)
# ---------------------------------------------------------------------------


def test_nfsim_fixed_species_component_states_and_refusals(tmp_path):
    """RuleWorld/NFsim #186: hold fixed ($) species by component states, not molecule type."""
    bngl = """
begin model
begin parameters
    k 1.0
end parameters
begin molecule types
    A(s~0~1)
end molecule types
begin seed species
    $A(s~0) 20
    A(s~1) 5
end seed species
begin observables
    Molecules A0 A(s~0)
    Molecules A1 A(s~1)
end observables
begin reaction rules
    A(s~0) -> A(s~1) k
end reaction rules
end model
simulate_nf({t_end=>2,n_steps=>4,seed=>7,engine=>"nfcore"})
"""
    res, _ = _run_bngl(tmp_path, "nf_fixed_states", bngl)
    # Fixed A(s~0) stays at 20 while non-fixed A(s~1) accumulates well above 5.
    assert float(res[0]["A0"][-1]) == pytest.approx(20.0)
    assert float(res[0]["A1"][-1]) > 20.0


def test_nfsim_species_compartment_override_and_transport(tmp_path):
    """RuleWorld/NFsim #184 / #214: species-level compartment prefixes and membrane transport."""
    bngl = """
begin model
begin parameters
    ke 0.5
end parameters
begin molecule types
    L(r)
    R(l)
end molecule types
begin compartments
    EC 3 1
    PM 2 1 EC
    CP 3 1 PM
    EM 2 1 CP
    EN 3 1 EM
end compartments
begin seed species
    @PM:L(r!1)@EC.R(l!1)@PM 100
end seed species
begin observables
    Molecules L_EN L()@EN
    Molecules R_EM R()@EM
    Molecules LR_PM @PM:L(r!1)@EC.R(l!1)@PM
end observables
begin reaction rules
    @PM:R() -> @EM:R() ke
end reaction rules
end model
simulate_nf({t_end=>10,n_steps=>5,seed=>11,engine=>"nfcore"})
"""
    res, _ = _run_bngl(tmp_path, "nf_species_transport", bngl)
    l_en = float(res[0]["L_EN"][-1])
    r_em = float(res[0]["R_EM"][-1])
    assert l_en == pytest.approx(r_em)
    assert l_en > 80.0


def test_nfsim_arrhenius_no_energy_patterns_and_filters(tmp_path, monkeypatch):
    """RuleWorld/NFsim #183/#188/#196/#202: Arrhenius without energy patterns, filters, and MatchOnce."""
    bngl_no_ep = """
begin model
begin parameters
    phi 0.5
    Ea0 1.0
end parameters
begin molecule types
    A(s~U~P)
end molecule types
begin seed species
    A(s~U) 200
end seed species
begin observables
    Molecules AP A(s~P)
end observables
begin reaction rules
    A(s~U) <-> A(s~P) Arrhenius(phi, Ea0)
end reaction rules
end model
simulate_nf({t_end=>2,n_steps=>4,seed=>13,engine=>"nfcore"})
"""
    res, _ = _run_bngl(tmp_path, "nf_arrhenius_no_ep", bngl_no_ep)
    assert 50.0 < float(res[0]["AP"][-1]) < 110.0

    # #196: Arrhenius rule carrying exclude_reactants filter
    bngl_filter = """
begin model
begin parameters
    phi 0.5
    Ea0 0.0
    Gf -1.0
end parameters
begin molecule types
    A(b,s~0~1)
    B(a)
end molecule types
begin seed species
    A(b,s~0) 50
    A(b!1,s~0).B(a!1) 50
end seed species
begin energy patterns
    A(s~1) Gf
end energy patterns
begin observables
    Molecules A1_free A(b,s~1)
    Molecules A1_bound A(b!1,s~1).B(a!1)
end observables
begin reaction rules
    A(s~0) -> A(s~1) Arrhenius(phi, Ea0) exclude_reactants(1,B())
end reaction rules
end model
simulate_nf({t_end=>3,n_steps=>3,seed=>5,engine=>"nfcore"})
"""
    monkeypatch.setenv("BNG_NFSIM_ALLOW_XML_FALLBACK", "1")
    res_f, _ = _run_bngl(tmp_path, "nf_arrhenius_exclude", bngl_filter)
    assert float(res_f[0]["A1_free"][-1]) > 30.0
    assert float(res_f[0]["A1_bound"][-1]) == pytest.approx(0.0)


def test_nfsim_population_transport_moves_one_copy(tmp_path, monkeypatch):
    """RuleWorld/NFsim #201: transporting a population molecule moves one copy and conserves total."""
    bngl = """
begin model
begin parameters
    kt 0.5
end parameters
begin molecule types
    X()
end molecule types
begin compartments
    EC 3 1
    PM 2 1 EC
    CP 3 1 PM
end compartments
begin seed species
    @EC:X() 100
end seed species
begin observables
    Molecules X_EC @EC:X()
    Molecules X_CP @CP:X()
end observables
begin reaction rules
    @EC:X() -> @CP:X() kt
end reaction rules
end model
simulate_nf({t_end=>2,n_steps=>4,seed=>19,complex=>1,engine=>"nfcore"})
"""
    # Run via XML fallback with population="1" if NFsim CLI binary is built, and always verify
    # compartment transport conservation via embedded NFcore.
    res, _ = _run_bngl(tmp_path, "nf_pop_transport", bngl)
    for ec, cp in zip(res[0]["X_EC"], res[0]["X_CP"]):
        assert float(ec) + float(cp) == pytest.approx(100.0)
    assert 15.0 < float(res[0]["X_EC"][-1]) < 65.0

    nfsim_bin = REPO_ROOT / "build" / "cpp" / "NFsim"
    if nfsim_bin.is_file():
        import subprocess

        xml_path = tmp_path / "pop_move.xml"
        xml_path.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="pop_move">
    <ListOfParameters><Parameter id="kt" type="Constant" value="0.5" expr="0.5"/></ListOfParameters>
    <ListOfMoleculeTypes><MoleculeType id="X" population="1"/></ListOfMoleculeTypes>
    <ListOfCompartments>
      <compartment id="EC" spatialDimensions="3" size="1"/>
      <compartment id="PM" spatialDimensions="2" size="1" outside="EC"/>
      <compartment id="CP" spatialDimensions="3" size="1" outside="PM"/>
    </ListOfCompartments>
    <ListOfSpecies>
      <Species id="S1" concentration="100" name="@EC::X()" compartment="EC">
        <ListOfMolecules><Molecule id="S1_M1" name="X" compartment="EC"/></ListOfMolecules>
      </Species>
    </ListOfSpecies>
    <ListOfReactionRules>
      <ReactionRule id="RR1" name="_R1" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR1_RP1" compartment="EC">
            <ListOfMolecules><Molecule id="RR1_RP1_M1" name="X"/></ListOfMolecules>
          </ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR1_PP1" compartment="CP">
            <ListOfMolecules><Molecule id="RR1_PP1_M1" name="X"/></ListOfMolecules>
          </ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR1_RateLaw" type="Ele" totalrate="0">
          <ListOfRateConstants><RateConstant value="kt"/></ListOfRateConstants>
        </RateLaw>
        <Map><MapItem sourceID="RR1_RP1_M1" targetID="RR1_PP1_M1"/></Map>
        <ListOfOperations>
          <ChangeCompartment id="RR1_RP1" source="EC" destination="CP" flipOrientation="0" moveConnected="0"/>
        </ListOfOperations>
      </ReactionRule>
    </ListOfReactionRules>
    <ListOfObservables>
      <Observable id="O1" name="X_EC" type="Molecules" output="1">
        <ListOfPatterns><Pattern id="O1_P1" compartment="EC" automorphisms="1"><ListOfMolecules><Molecule id="O1_P1_M1" name="X"/></ListOfMolecules></Pattern></ListOfPatterns>
      </Observable>
      <Observable id="O2" name="X_CP" type="Molecules" output="1">
        <ListOfPatterns><Pattern id="O2_P1" compartment="CP" automorphisms="1"><ListOfMolecules><Molecule id="O2_P1_M1" name="X"/></ListOfMolecules></Pattern></ListOfPatterns>
      </Observable>
    </ListOfObservables>
    <ListOfFunctions/>
  </model>
</sbml>
""",
            encoding="utf-8",
        )
        gdat = tmp_path / "pop_move.gdat"
        proc = subprocess.run(
            [
                str(nfsim_bin),
                "-xml",
                str(xml_path),
                "-cb",
                "-sim",
                "2",
                "-oSteps",
                "4",
                "-seed",
                "19",
                "-o",
                str(gdat),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        rows = [
            [float(x) for x in line.split()]
            for line in gdat.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")
        ]
        assert rows
        assert all(r[1] + r[2] == pytest.approx(100.0) for r in rows)
        assert 15.0 < rows[-1][1] < 65.0


def test_nfsim_local_functions_observables_and_totalrate(tmp_path):
    """RuleWorld/NFsim #194/#195/#197/#198/#199/#200: observables, local funcs, and TotalRate."""
    # #197 disconnected Molecules observables & #198 Species count conditions
    bngl = """
begin model
begin molecule types
    A(b,b)
    B(a)
end molecule types
begin seed species
    A(b!1,b!2).B(a!1).B(a!2) 7
    A(b!1,b).B(a!1) 10
end seed species
begin observables
    Species Q2 A(b!+)==2
    Species Q1 A(b!+)==1
    Molecules A_pair A().A()
end observables
begin reaction rules
end reaction rules
end model
simulate_nf({t_end=>0.1,n_steps=>1,seed=>1,complex=>1,engine=>"nfcore"})
"""
    res, _ = _run_bngl(tmp_path, "nf_obs_counts", bngl)
    assert float(res[0]["Q2"][-1]) == pytest.approx(7.0)
    assert float(res[0]["Q1"][-1]) == pytest.approx(10.0)
    assert float(res[0]["A_pair"][-1]) == pytest.approx(0.0)

    # #199 TotalRate sampling without null-event thinning
    bngl_tr = """
begin model
begin parameters
    k 5.0
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 50
    B(a) 50
end seed species
begin observables
    Molecules AB A(b!1).B(a!1)
end observables
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) k TotalRate
end reaction rules
end model
simulate_nf({t_end=>2,n_steps=>4,seed=>7,engine=>"nfcore"})
"""
    res_tr, _ = _run_bngl(tmp_path, "nf_totalrate", bngl_tr)
    assert 3.0 <= float(res_tr[0]["AB"][-1]) <= 25.0


def test_nfsim_conformance_216_and_phase_order_218(tmp_path):
    """RuleWorld/NFsim #216/#218: post-transform exclude_products and unbind-before-bind."""
    # #216 item 9: post-transform exclude_products
    bngl_ep = """
begin model
begin parameters
    k 2.0
end parameters
begin molecule types
    A(b,s~0~1)
    B(a)
end molecule types
begin seed species
    A(b,s~0) 30
    A(b!1,s~0).B(a!1) 30
end seed species
begin observables
    Molecules A1_free A(b,s~1)
    Molecules A1_bound A(b!1,s~1).B(a!1)
end observables
begin reaction rules
    A(s~0) -> A(s~1) k exclude_products(1,A(b!1,s~1).B(a!1))
end reaction rules
end model
simulate_nf({t_end=>5,n_steps=>2,seed=>1,engine=>"nfcore"})
"""
    res_ep, _ = _run_bngl(tmp_path, "nf_exclude_products", bngl_ep)
    assert float(res_ep[0]["A1_free"][-1]) > 25.0
    assert float(res_ep[0]["A1_bound"][-1]) == pytest.approx(0.0)

    # #218: partner swap (DeleteBond before AddBond regardless of reactant order)
    bngl_swap = """
begin model
begin parameters
    k 5.0
end parameters
begin molecule types
    A(b)
    B(a)
    C(a)
end molecule types
begin seed species
    A(b!1).B(a!1) 40
    C(a) 40
end seed species
begin observables
    Molecules AC A(b!1).C(a!1)
    Molecules Bfree B(a)
end observables
begin reaction rules
    C(a) + A(b!1).B(a!1) -> A(b!1).C(a!1) + B(a) k
end reaction rules
end model
simulate_nf({t_end=>5,n_steps=>4,seed=>3,engine=>"nfcore"})
"""
    res_swap, _ = _run_bngl(tmp_path, "nf_phase_order", bngl_swap)
    assert float(res_swap[0]["AC"][-1]) > 35.0
    assert float(res_swap[0]["AC"][-1]) == pytest.approx(
        float(res_swap[0]["Bfree"][-1])
    )


# ---------------------------------------------------------------------------
# RuleWorld/PyBioNetGen regressions (cbfa1458..01317703)
# ---------------------------------------------------------------------------


def test_pybng_safe_sympify_blocks_cwe95_and_validates_sbml_sid():
    """RuleWorld/PyBioNetGen #125: AST-based safe_sympify blocks CWE-95 and validates SBML SIds."""
    from sympy.core.sympify import SympifyError
    from bionetgen.core.utils.safe_expr import (
        fold_numeric,
        is_valid_sbml_sid,
        safe_sympify,
    )

    # Valid mathematical expressions construct SymPy ASTs without eval()
    expr = safe_sympify("2 * k * A^2 + sin(x)")
    assert expr.subs({"k": 3, "A": 2, "x": 0}) == 24
    assert fold_numeric("2^3 + 1") == "9.0"

    # CWE-95 payloads must be rejected
    for payload in (
        "__import__('os').system('echo pwned')",
        "(lambda: 1)()",
        "().__class__.__base__.__subclasses__()",
        "eval('1+1')",
        "open('/etc/passwd')",
        "__builtins__",
    ):
        with pytest.raises(SympifyError):
            safe_sympify(payload)

    assert is_valid_sbml_sid("k_on_1")
    assert not is_valid_sbml_sid("1abc")
    assert not is_valid_sbml_sid("__import__('os')")
    assert not is_valid_sbml_sid("a.b")


def test_pybng_triage_fixes_122(tmp_path):
    """RuleWorld/PyBioNetGen #122: BNGResult primary/ragged, _recompile, extensionless files, NFsim version."""
    from bionetgen.core.defaults import get_nfsim_version
    from bionetgen.core.tools.result import BNGResult
    from bionetgen.modelapi.blocks import ParameterBlock
    from bionetgen.modelapi.bngparser import BNGParser
    from bionetgen.modelapi.xmlparsers import RuleBlockXML

    # 1. BNGResult deterministic ordering + primary prioritization
    (tmp_path / "alpha.gdat").write_text("# time A\n0 1\n1 2\n", encoding="utf-8")
    (tmp_path / "zebra.gdat").write_text("# time A\n0 10\n1 20\n", encoding="utf-8")
    res = BNGResult(str(tmp_path), primary="zebra")
    assert list(res.gdats.keys()) == ["zebra", "alpha"]
    assert float(res[0]["A"][-1]) == pytest.approx(20.0)

    # 2. Ragged .cdat reader pads shorter rows with 0.0
    ragged = tmp_path / "ragged.cdat"
    ragged.write_text("# time S1 S2\n0 10 0\n1 8 2 5\n", encoding="utf-8")
    rec = BNGResult(str(ragged)).cdat
    assert len(rec) == 2
    assert float(rec["S3"][0]) == 0.0
    assert float(rec["S3"][1]) == 5.0

    # 3. ModelBlock._recompile reflects _changes and _set_item_attribute handles updates
    pb = ParameterBlock()
    pb.add_parameter("k1", 1.0)
    pb.reset_compilation_tags()
    assert not pb._recompile
    pb.k1 = 2.5
    assert pb._recompile
    assert pb["k1"]["value"] == pytest.approx(2.5)

    # 4. Extensionless file kind detection
    bngl_noext = tmp_path / "model_file"
    bngl_noext.write_text("begin model\nend model\n", encoding="utf-8")
    xml_noext = tmp_path / "xml_file"
    xml_noext.write_text('<?xml version="1.0"?><sbml/>', encoding="utf-8")
    assert BNGParser._detect_model_file_kind(str(bngl_noext)) == "bngl"
    assert BNGParser._detect_model_file_kind(str(xml_noext)) == "xml"

    # 5. Combined XML rule modifiers (DeleteMolecules + MoveConnected + TotalRate)
    dummy_xml = {
        "@id": "RR1",
        "@name": "R1",
        "ListOfOperations": {
            "Delete": {"@id": "RR1_RP1_M1", "@DeleteMolecules": "1"},
            "ChangeCompartment": {
                "@id": "RR1_RP1",
                "@source": "EC",
                "@destination": "CP",
                "@flipOrientation": "0",
                "@moveConnected": "1",
            },
        },
        "RateLaw": {"@id": "RR1_RateLaw", "@type": "Ele", "@totalrate": "1"},
    }
    parser = RuleBlockXML.__new__(RuleBlockXML)
    mods = parser.get_rule_mod(dummy_xml)
    assert "DeleteMolecules" in mods.modifiers
    assert "MoveConnected" in mods.modifiers
    assert "TotalRate" in mods.modifiers

    # 6. get_nfsim_version helper returns a string
    ver = get_nfsim_version(str(tmp_path))
    assert isinstance(ver, str) and len(ver) > 0
