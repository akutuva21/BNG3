"""Regression tests for daily red-team pass (2026-12-24)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402
from bionetgen import _bionetgen_cpp as _cpp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _compile_and_run_cpp_export(
    tmp_path: Path,
    bngl: str,
    timepoints: list[float],
    species_init: list[float],
    parameters: list[float],
    obs_index: int = 0,
) -> tuple[str, float | None]:
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(source)).execute()

    header = tmp_path / "m_cvode.h"
    assert header.is_file()
    header_text = header.read_text(encoding="utf-8")
    build = ROOT / "build" / "_deps" / "sundials-build"
    include = ROOT / "build" / "_deps" / "sundials-src" / "include"
    gpp = shutil.which("g++") or shutil.which("c++")
    libs = [
        build / "src/cvode/libsundials_cvode.a",
        build / "src/nvector/serial/libsundials_nvecserial.a",
        build / "src/sunnonlinsol/fixedpoint/libsundials_sunnonlinsolfixedpoint.a",
        build / "src/sunlinsol/dense/libsundials_sunlinsoldense.a",
        build / "src/sunlinsol/spgmr/libsundials_sunlinsolspgmr.a",
        build / "src/sunmatrix/dense/libsundials_sunmatrixdense.a",
        build / "src/sundials/libsundials_core.a",
    ]
    if (
        gpp is None
        or not (build / "include").is_dir()
        or not all(lib.is_file() for lib in libs)
    ):
        return header_text, None

    tp_lit = ", ".join(repr(float(x)) for x in timepoints)
    sp_lit = ", ".join(repr(float(x)) for x in species_init)
    pa_lit = ", ".join(repr(float(x)) for x in parameters)
    harness = f"""#include "m_cvode.h"
#include <iomanip>
#include <iostream>
int main() {{
    vector<double> tp = {{{tp_lit}}};
    vector<double> si = {{{sp_lit}}};
    vector<double> pa = {{{pa_lit}}};
    Result r = simulate(tp, si, pa);
    if (r.status != 0 || r.observables.empty()) {{
        std::cerr << "status=" << r.status << "\\n";
        return 2;
    }}
    std::cout << std::setprecision(15) << r.observables[{obs_index}].back() << "\\n";
    return 0;
}}
"""
    (tmp_path / "harness.cpp").write_text(harness, encoding="utf-8")
    binary = tmp_path / "harness"
    cc = subprocess.run(
        [
            gpp,
            "-std=c++17",
            "-pthread",
            "-I.",
            f"-I{include}",
            f"-I{build / 'include'}",
            "harness.cpp",
            *[str(lib) for lib in libs],
            "-lm",
            "-o",
            str(binary),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert cc.returncode == 0, cc.stderr
    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return header_text, float(run.stdout.strip())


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


@pytest.mark.parametrize(
    "counter_expr,expected",
    [
        ("time", 5.0),
        ("time - 0.5", 5.0),
        ("2.0 * time", 2.5),
        ("10.0 - time", 5.0),
        ("k_scale * time - t_shift", 2.5),
    ],
)
@pytest.mark.parametrize("stiff", [1, 0])
def test_cpp_export_respects_time_and_affine_step_tfun_knots(
    tmp_path: Path, counter_expr: str, expected: float, stiff: int
):
    """Compiled writeCPPfile CVODE headers must split integration at time-indexed and affine step-TFUN knots."""
    bngl = f"""
begin model
begin parameters
  k_scale 2.0
  t_shift 1.0
end parameters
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
  pulse() = tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], {counter_expr}, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse()
end reaction rules
end model
generate_network({{overwrite=>1}})
writeCPPfile({{t_end=>10,n_steps=>10,stiff=>{stiff},atol=>1e-10,rtol=>1e-10,overwrite=>1}})
"""
    tp = [float(i) for i in range(11)]
    header_text, val = _compile_and_run_cpp_export(
        tmp_path, bngl, timepoints=tp, species_init=[0.0], parameters=[2.0, 1.0]
    )
    assert "calc_step_tfun_knots" in header_text
    if val is not None:
        assert val == pytest.approx(expected, rel=1e-4, abs=1e-4)


def test_cpp_export_respects_observable_indexed_step_tfun_roots(tmp_path: Path):
    """Compiled writeCPPfile CVODE headers must localize state-indexed step-TFUN threshold crossings."""
    bngl = """
begin model
begin parameters
  k 1.0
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
  Molecules Btot B()
  Molecules Atot A()
end observables
begin functions
  pulse() = tfun([0.0, 5.0, 5.005, 20.0], [0.0, 1000.0, 0.0, 0.0], Atot, method=>"step")
end functions
begin reaction rules
  A() -> 0 k
  0 -> B() pulse()
end reaction rules
end model
generate_network({overwrite=>1})
writeCPPfile({t_end=>3,n_steps=>3,stiff=>1,overwrite=>1})
"""
    exact_b = 1000.0 * (math.log(10.0 / 5.0) - math.log(10.0 / 5.005))
    header_text, val = _compile_and_run_cpp_export(
        tmp_path,
        bngl,
        timepoints=[0.0, 1.0, 2.0, 3.0],
        species_init=[10.0, 0.0],
        parameters=[1.0],
        obs_index=0,
    )
    assert "calc_step_tfun_roots" in header_text
    if val is not None:
        assert val == pytest.approx(exact_b, rel=1e-3, abs=1e-3)


def _exec_pyode(
    py_path: Path,
    timepoints: np.ndarray,
    parameters: np.ndarray | None = None,
) -> np.ndarray:
    ns: dict[str, object] = {}
    exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
    _, _, obs_out = ns["simulate"](timepoints=timepoints, parameters=parameters)
    return np.asarray(obs_out, dtype=float)


@pytest.mark.parametrize(
    "counter_expr,expected",
    [
        ("time - 0.5", 5.0),
        ("2.0 * time", 2.5),
        ("10.0 - time", 5.0),
        ("k_scale * time - t_shift", 2.5),
    ],
)
@pytest.mark.parametrize("stiff", [1, 0])
def test_python_export_affine_time_step_tfun_matches_analytical(
    tmp_path: Path, counter_expr: str, expected: float, stiff: int
):
    """Exported Python ODE scripts must split integration at affine time-indexed step-TFUN knots."""
    bngl = f"""
begin model
begin parameters
  k_scale 2.0
  t_shift 1.0
end parameters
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
  pulse() = tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], {counter_expr}, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse()
end reaction rules
end model
generate_network({{overwrite=>1}})
writeCPYfile({{t_end=>10,n_steps=>10,stiff=>{stiff},atol=>1e-10,rtol=>1e-10,overwrite=>1}})
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(source)).execute()
    py_path = tmp_path / "m_pyode.py"
    assert py_path.is_file()

    tp = np.linspace(0.0, 10.0, 11)
    obs = _exec_pyode(py_path, tp)
    assert float(obs[-1, 0]) == pytest.approx(expected, rel=1e-4, abs=1e-4)

    if counter_expr == "k_scale * time - t_shift":
        obs_override = _exec_pyode(py_path, tp, parameters=np.array([4.0, 1.0]))
        assert float(obs_override[-1, 0]) == pytest.approx(1.25, rel=1e-4, abs=1e-4)


def test_python_export_dde_affine_time_step_tfun(tmp_path: Path):
    """Exported Python DDE scripts must include affine time-indexed step-TFUN knots in breakpoints."""
    bngl = """
begin model
begin parameters
  k_deg 0.5
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 0
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  pulse() = tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], time - 0.5, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse()
  A() -> B() k_deg delay=1.0
end reaction rules
end model
generate_network({overwrite=>1})
writeCPYfile({t_end=>10,n_steps=>10,stiff=>1,atol=>1e-10,rtol=>1e-10,overwrite=>1})
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(source)).execute()

    # Exact closed-form DDE solution for pulse on [1.5, 1.55] of height 100, k_deg=0.5, tau=1.0:
    # A(1.55) = 200*(1 - exp(-0.025)), A(t) = A(1.55)*exp(-0.5*(t - 1.55)) for t >= 1.55,
    # B(10) = 5.0 - A(9.0) (all mass leaving A up to t - tau = 9.0 has arrived in B).
    a_155 = 200.0 * (1.0 - math.exp(-0.025))
    exact_a10 = a_155 * math.exp(-0.5 * (10.0 - 1.55))
    exact_b10 = 5.0 - a_155 * math.exp(-0.5 * (9.0 - 1.55))

    py_path = tmp_path / "m_pyode.py"
    obs = _exec_pyode(py_path, np.linspace(0.0, 10.0, 11))
    assert float(obs[-1, 0]) == pytest.approx(exact_a10, rel=1e-4, abs=1e-4)
    assert float(obs[-1, 1]) == pytest.approx(exact_b10, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("stiff", [1, 0])
def test_python_export_observable_indexed_step_tfun_matches_analytical(
    tmp_path: Path, stiff: int
):
    """Exported Python ODE scripts must localize state-indexed step-TFUN crossings via root events."""
    bngl = f"""
begin model
begin parameters
  k 1.0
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
begin functions
  pulse() = tfun([0.0, 5.0, 5.1, 20.0], [0.0, 100.0, 0.0, 0.0], Atot, method=>"step")
end functions
begin reaction rules
  A() -> 0 k
  0 -> B() pulse()
end reaction rules
end model
generate_network({{overwrite=>1}})
writeCPYfile({{t_end=>3,n_steps=>3,stiff=>{stiff},atol=>1e-10,rtol=>1e-10,overwrite=>1}})
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    bionetgen.load(str(source)).execute()
    py_path = tmp_path / "m_pyode.py"

    exact_b = 100.0 * (math.log(10.0 / 5.0) - math.log(10.0 / 5.1))
    obs = _exec_pyode(py_path, np.linspace(0.0, 3.0, 4))
    assert float(obs[-1, 1]) == pytest.approx(exact_b, rel=1e-3, abs=1e-3)


def test_python_export_observable_step_tfun_with_hill(tmp_path: Path):
    """Exported Python ODE scripts combining Hill() and state-indexed step-TFUN must match native ODE."""
    bngl = """
begin model
begin parameters
  k 1.0
  Vmax 4.0
  Kh 5.0
  nh 2.0
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 10
  B() 0
  C() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ctot C()
end observables
begin functions
  pulse() = tfun([0.0, 5.0, 5.1, 20.0], [0.0, 100.0, 0.0, 0.0], Atot, method=>"step")
end functions
begin reaction rules
  A() -> 0 k
  0 -> B() pulse()
  B() -> C() Hill(Vmax, Kh, nh)
end reaction rules
end model
generate_network({overwrite=>1})
writeCPYfile({t_end=>3,n_steps=>3,stiff=>1,atol=>1e-10,rtol=>1e-10,overwrite=>1})
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(source))
    model.execute()
    ref = model.simulate(method="ode", t_end=3.0, n_steps=3, atol=1e-10, rtol=1e-10)

    py_path = tmp_path / "m_pyode.py"
    obs = _exec_pyode(py_path, np.linspace(0.0, 3.0, 4))
    assert float(obs[-1, 1]) == pytest.approx(
        float(ref.observables["Btot"][-1]), rel=1e-3, abs=1e-3
    )
    assert float(obs[-1, 2]) == pytest.approx(
        float(ref.observables["Ctot"][-1]), rel=1e-3, abs=1e-3
    )


@pytest.mark.parametrize(
    "counter_expr,expected",
    [
        ("time - 0.5", 5.0),
        ("2.0 * time", 2.5),
        ("10.0 - time", 5.0),
        ("k_scale * time - t_shift", 2.5),
    ],
)
def test_jax_ode_affine_time_step_tfun_matches_analytical(
    tmp_path: Path, counter_expr: str, expected: float
):
    """simulate_jax_ode must transform affine time-indexed step-TFUN knots into simulation time."""
    pytest.importorskip("jax")
    pytest.importorskip("jaxlib")
    jax_ode = pytest.importorskip("bionetgen.jax_ode")
    bngl = f"""
begin model
begin parameters
  k_scale 2.0
  t_shift 1.0
end parameters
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
  pulse() = tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], {counter_expr}, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse()
end reaction rules
end model
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(source))
    model.generate_network()

    res = jax_ode.simulate_jax_ode(model, t_end=10.0, n_steps=10)
    assert float(res["concentrations"][-1, 0]) == pytest.approx(
        expected, rel=1e-4, abs=1e-4
    )

    if counter_expr == "k_scale * time - t_shift":
        res_override = jax_ode.simulate_jax_ode(
            model,
            t_end=10.0,
            n_steps=10,
            parameters={"k_scale": 4.0, "t_shift": 1.0},
        )
        assert float(res_override["concentrations"][-1, 0]) == pytest.approx(
            1.25, rel=1e-4, abs=1e-4
        )


@pytest.mark.parametrize(
    "counter_expr,t_on,t_off",
    [
        ("time", 1.0, 1.05),
        ("time - 0.5", 1.5, 1.55),
        ("4.0 - time", 2.95, 3.0),
    ],
)
def test_native_ode_dde_step_tfun_preserves_mass_and_nonnegativity(
    tmp_path: Path, counter_expr: str, t_on: float, t_off: float
):
    """Native CVODE DDE history interpolation must split left/right derivatives at step-TFUN knots."""
    bngl = f"""
begin model
begin parameters
  k_deg 0.5
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 0
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  pulse() = tfun([0.0, 1.0, 1.05, 10.0], [0.0, 100.0, 0.0, 0.0], {counter_expr}, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse()
  A() -> B() k_deg delay=1.0
end reaction rules
end model
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(source))
    model.generate_network()
    res = model.simulate(method="ode", t_end=10.0, n_steps=10, atol=1e-10, rtol=1e-10)

    a_off = 200.0 * (1.0 - math.exp(-0.5 * (t_off - t_on)))
    exact_a10 = a_off * math.exp(-0.5 * (10.0 - t_off))
    exact_b10 = 5.0 - a_off * math.exp(-0.5 * (9.0 - t_off))

    assert float(np.min(res.observables["Btot"])) >= -1e-9
    assert float(res.observables["Atot"][-1]) == pytest.approx(
        exact_a10, rel=1e-4, abs=1e-4
    )
    assert float(res.observables["Btot"][-1]) == pytest.approx(
        exact_b10, rel=1e-4, abs=1e-4
    )


def test_native_ode_expression_delay_with_step_tfun_pulse(tmp_path: Path):
    """Native CVODE delay(expr, tau) history lookup must not overshoot across step-TFUN knots."""
    bngl = """
begin model
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 0
  B() 0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  pulse() = tfun([0.0, 1.0, 1.05, 5.0], [0.0, 100.0, 0.0, 0.0], time, method=>"step")
  del_a() = delay(Atot, 1.0)
end functions
begin reaction rules
  0 -> A() pulse()
  0 -> B() del_a()
end reaction rules
end model
"""
    source = tmp_path / "m.bngl"
    source.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(source))
    model.generate_network()
    res = model.simulate(method="ode", t_end=3.0, n_steps=3, atol=1e-10, rtol=1e-10)

    # A(t)=0 on [0,1], 100*(t-1) on [1,1.05], 5.0 on [1.05,3].
    # B(3) = int_0^2 A(s) ds = 0.5*5*0.05 + 5*(2 - 1.05) = 4.875.
    assert float(np.min(res.observables["Btot"])) >= -1e-9
    assert float(res.observables["Atot"][-1]) == pytest.approx(5.0, rel=1e-4, abs=1e-4)
    assert float(res.observables["Btot"][-1]) == pytest.approx(
        4.875, rel=1e-4, abs=1e-4
    )
