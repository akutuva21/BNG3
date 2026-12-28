"""Regression tests for daily red-team pass (2026-12-28)."""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _extdep import require_extension

require_extension()
import bionetgen  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _run_python_export(
    tmp_path: Path,
    bngl: str,
    t_end: float,
    n_steps: int = 20,
) -> np.ndarray:
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "m_py.bngl"
    src.write_text(
        bngl
        + "\nbegin actions\n"
        + "  generate_network({overwrite=>1})\n"
        + f"  writeCPYfile({{t_end=>{t_end},n_steps=>{n_steps},rtol=>1e-10,atol=>1e-12}})\n"
        + "end actions\n",
        encoding="utf-8",
    )
    bionetgen.load(str(src)).execute()
    py_path = tmp_path / "m_py_pyode.py"
    assert py_path.is_file()
    spec = importlib.util.spec_from_file_location(
        f"m_py_{abs(hash(str(py_path)))}", py_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, _, obs = mod.simulate(np.linspace(0.0, t_end, n_steps + 1))
    return np.asarray(obs, dtype=float)


def _compile_and_run_cpp_export(
    tmp_path: Path,
    bngl: str,
    timepoints: list[float],
    species_init: list[float],
    parameters: list[float],
    obs_index: int = 0,
) -> float | None:
    src = tmp_path / "m_cpp.bngl"
    src.write_text(
        bngl
        + "\nbegin actions\n"
        + "  generate_network({overwrite=>1})\n"
        + f"  writeCPPfile({{t_end=>{timepoints[-1]},n_steps=>{len(timepoints) - 1}}})\n"
        + "end actions\n",
        encoding="utf-8",
    )
    bionetgen.load(str(src)).execute()
    header = tmp_path / "m_cpp_cvode.h"
    assert header.is_file()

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
        return None

    tp_lit = ", ".join(repr(float(x)) for x in timepoints)
    sp_lit = ", ".join(repr(float(x)) for x in species_init)
    pa_lit = ", ".join(repr(float(x)) for x in parameters)
    harness = f"""#include "m_cpp_cvode.h"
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
    return float(run.stdout.strip())


def _mm4_exact(kcat: float, km: float, st: float, et: float) -> float:
    b = st - km - et
    s_free = 0.5 * (b + math.sqrt(b * b + 4.0 * st * km))
    return kcat * et * s_free / (km + s_free)


@pytest.mark.parametrize(
    "label,fn_expr,k_eff",
    [
        ("sat3", "Sat(Vmax, Km, Ctot)", 2.0 * 4.0 / (3.0 + 4.0)),
        ("mm3", "MM(Vmax, Km, Ctot)", 2.0 * 4.0 / (3.0 + 4.0)),
        ("mm4", "MM(Vmax, Km, Ctot, E)", _mm4_exact(2.0, 3.0, 4.0, 1.0)),
        ("hill4", "Hill(Vmax, Km, n, Ctot)", 2.0 * (4.0**2) / (3.0**2 + 4.0**2)),
    ],
)
def test_exporters_preserve_explicit_sat_mm_hill_function_rates(
    tmp_path: Path, label: str, fn_expr: str, k_eff: float
) -> None:
    """RT-2026-12-28-01a: user functions returning explicit Sat/MM/Hill must keep reactant scaling across exporters."""
    bngl = f"""
begin model
begin parameters
  Vmax 2.0
  Km 3.0
  n 2.0
  E 1.0
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 5.0
  B() 0.0
  C() 4.0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ctot C()
end observables
begin functions
  f_rate() = {fn_expr}
end functions
begin reaction rules
  A() -> B() f_rate()
end reaction rules
end model
"""
    exact_a = 5.0 * math.exp(-2.0 * k_eff)
    src = tmp_path / f"{label}.bngl"
    src.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(src))

    ode_res = model.simulate(
        method="ode", t_end=2.0, n_steps=20, rtol=1e-10, atol=1e-12
    )
    assert float(ode_res.observables["Atot"][-1]) == pytest.approx(
        exact_a, rel=1e-6, abs=1e-7
    )

    py_obs = _run_python_export(tmp_path / f"py_{label}", bngl, t_end=2.0, n_steps=20)
    assert float(py_obs[-1, 0]) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    cpp_dir = tmp_path / f"cpp_{label}"
    cpp_dir.mkdir()
    cpp_val = _compile_and_run_cpp_export(
        cpp_dir,
        bngl,
        np.linspace(0.0, 2.0, 21).tolist(),
        [5.0, 0.0, 4.0],
        [2.0, 3.0, 2.0, 1.0],
        obs_index=0,
    )
    if cpp_val is not None:
        assert cpp_val == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    roadrunner = pytest.importorskip("roadrunner")
    sbml_path = tmp_path / f"{label}.sbml"
    model.write_sbml(str(sbml_path))
    rr = roadrunner.RoadRunner(str(sbml_path))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.simulate(0.0, 2.0, 21)
    assert float(rr.getValue("Atot")) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize(
    "label,rate_expr,flux_d",
    [
        ("mm4", "MM(Vmax, Km, Dtot, E)", _mm4_exact(2.0, 3.0, 3.0, 1.0)),
        ("mm3", "MM(Vmax, Km, Dtot)", 2.0 * 3.0 / (3.0 + 3.0)),
        ("hill4", "Hill(Vmax, Km, n, Dtot)", 2.0 * (3.0**2) / (3.0**2 + 3.0**2)),
    ],
)
def test_exporters_preserve_direct_explicit_mm_and_hill_multi_reactant_flux(
    tmp_path: Path, label: str, rate_expr: str, flux_d: float
) -> None:
    """RT-2026-12-28-01b: direct top-level explicit MM/Hill on 2-reactant rules must not multiply by extra reactants."""
    bngl = f"""
begin model
begin parameters
  Vmax 2.0
  Km 3.0
  n 2.0
  E 1.0
end parameters
begin molecule types
  A()
  B()
  C()
  D()
end molecule types
begin seed species
  A() 5.0
  B() 4.0
  C() 0.0
  D() 3.0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ctot C()
  Molecules Dtot D()
end observables
begin reaction rules
  A() + B() -> C() {rate_expr}
end reaction rules
end model
"""
    exact_a = 5.0 - flux_d * 1.0
    src = tmp_path / f"direct_{label}.bngl"
    src.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(src))

    ode_res = model.simulate(
        method="ode", t_end=1.0, n_steps=10, rtol=1e-10, atol=1e-12
    )
    assert float(ode_res.observables["Atot"][-1]) == pytest.approx(
        exact_a, rel=1e-6, abs=1e-7
    )

    py_dir = tmp_path / f"py_direct_{label}"
    py_dir.mkdir()
    py_obs = _run_python_export(py_dir, bngl, t_end=1.0, n_steps=10)
    assert float(py_obs[-1, 0]) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    cpp_dir = tmp_path / f"cpp_direct_{label}"
    cpp_dir.mkdir()
    cpp_val = _compile_and_run_cpp_export(
        cpp_dir,
        bngl,
        np.linspace(0.0, 1.0, 11).tolist(),
        [5.0, 4.0, 0.0, 3.0],
        [2.0, 3.0, 2.0, 1.0],
        obs_index=0,
    )
    if cpp_val is not None:
        assert cpp_val == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    roadrunner = pytest.importorskip("roadrunner")
    sbml_path = tmp_path / f"direct_{label}.sbml"
    model.write_sbml(str(sbml_path))
    rr = roadrunner.RoadRunner(str(sbml_path))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.simulate(0.0, 1.0, 11)
    assert float(rr.getValue("Atot")) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize(
    "label,fn_body,k_eff",
    [
        ("bare_sat3", "Sat(Vmax, Km, Ctot)", 2.0 * 4.0 / (3.0 + 4.0)),
        ("compound_sat3", "1.0 + Sat(Vmax, Km, Ctot)", 1.0 + 2.0 * 4.0 / (3.0 + 4.0)),
    ],
)
def test_sat3_builtin_in_function_on_two_reactant_rule_matches_exact(
    tmp_path: Path, label: str, fn_body: str, k_eff: float
) -> None:
    """RT-2026-12-28-02: 3-arg Sat(Vmax,Km,S) inside functions on 2-reactant rules is an explicit builtin."""
    bngl = f"""
begin model
begin parameters
  Vmax 2.0
  Km 3.0
end parameters
begin molecule types
  A()
  D()
  B()
  C()
end molecule types
begin seed species
  A() 10.0
  D() 10.0
  B() 0.0
  C() 4.0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
  Molecules Ctot C()
end observables
begin functions
  f_sat() = {fn_body}
end functions
begin reaction rules
  A() + D() -> B() f_sat()
end reaction rules
end model
"""
    t_end = 0.5
    exact_a = 10.0 / (1.0 + 10.0 * k_eff * t_end)
    src = tmp_path / f"{label}.bngl"
    src.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(src))

    ode_res = model.simulate(
        method="ode", t_end=t_end, n_steps=10, rtol=1e-10, atol=1e-12
    )
    assert float(ode_res.observables["Atot"][-1]) == pytest.approx(
        exact_a, rel=1e-6, abs=1e-7
    )

    # SSA ensemble check (fixed seeds, well separated from buggy ~9.46)
    ssa_vals = [
        float(
            model.simulate(
                method="ssa", t_end=t_end, n_steps=10, seed=100 + i
            ).observables["Atot"][-1]
        )
        for i in range(40)
    ]
    ssa_mean = float(np.mean(ssa_vals))
    ssa_se = float(np.std(ssa_vals, ddof=1) / math.sqrt(len(ssa_vals)))
    assert abs(ssa_mean - exact_a) < max(0.5, 5.0 * ssa_se)

    py_obs = _run_python_export(tmp_path / f"py_{label}", bngl, t_end=t_end, n_steps=10)
    assert float(py_obs[-1, 0]) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    cpp_dir = tmp_path / f"cpp_{label}"
    cpp_dir.mkdir()
    cpp_val = _compile_and_run_cpp_export(
        cpp_dir,
        bngl,
        np.linspace(0.0, t_end, 11).tolist(),
        [10.0, 10.0, 0.0, 4.0],
        [2.0, 3.0],
        obs_index=0,
    )
    if cpp_val is not None:
        assert cpp_val == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    roadrunner = pytest.importorskip("roadrunner")
    sbml_path = tmp_path / f"{label}.sbml"
    model.write_sbml(str(sbml_path))
    rr = roadrunner.RoadRunner(str(sbml_path))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.simulate(0.0, t_end, 11)
    assert float(rr.getValue("Atot")) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    # NetWriter -> NetReader round-trip
    net_path = tmp_path / f"{label}.net"
    model.write_net(str(net_path))
    rt_bngl = tmp_path / f"{label}_rt.bngl"
    rt_bngl.write_text(
        f'begin actions\nreadFile({{file=>"{net_path}"}})\n'
        f'simulate({{method=>"ode",t_end=>{t_end},n_steps=>10,rtol=>1e-10,atol=>1e-12}})\nend actions\n',
        encoding="utf-8",
    )
    bionetgen.load(str(rt_bngl)).execute()
    gdat_lines = [
        line.strip()
        for line in (tmp_path / f"{label}_rt.gdat").read_text().splitlines()
        if line.strip()
    ]
    assert float(gdat_lines[-1].split()[1]) == pytest.approx(
        exact_a, rel=1e-5, abs=1e-6
    )

    # JAX ODE parity (if jax/jaxlib installed)
    try:
        import jax
        from bionetgen.jax_ode import simulate_jax_ode
    except ImportError:
        jax = None
    if jax is not None:
        with jax.enable_x64(True):
            r_jax = simulate_jax_ode(model, t_end=t_end, n_steps=200)
        assert float(r_jax["concentrations"][-1, 0]) == pytest.approx(
            exact_a, rel=1e-5, abs=1e-6
        )


def test_direct_top_level_sat3_two_reactant_macro_preserved(tmp_path: Path) -> None:
    """Control: direct top-level A() + B() -> C() Sat(k, K1, K2) keeps 2-denominator saturation."""
    bngl = """
begin model
begin parameters
  k 2.0
  K1 3.0
  K2 4.0
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 5.0
  B() 5.0
  C() 0.0
end seed species
begin observables
  Molecules Atot A()
  Molecules Ctot C()
end observables
begin reaction rules
  A() + B() -> C() Sat(k, K1, K2)
end reaction rules
end model
"""
    # Exact check via fine RK4 integration of dA/dt = -2 * A/(3+A) * A/(4+A), A(0)=5
    a = 5.0
    dt = 1e-4
    for _ in range(10000):

        def rhs(x: float) -> float:
            return -2.0 * (x / (3.0 + x)) * (x / (4.0 + x))

        k1 = rhs(a)
        k2 = rhs(a + 0.5 * dt * k1)
        k3 = rhs(a + 0.5 * dt * k2)
        k4 = rhs(a + dt * k3)
        a += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    exact_a = a

    src = tmp_path / "direct_sat3.bngl"
    src.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(src))
    ode_res = model.simulate(
        method="ode", t_end=1.0, n_steps=10, rtol=1e-10, atol=1e-12
    )
    assert float(ode_res.observables["Atot"][-1]) == pytest.approx(
        exact_a, rel=1e-6, abs=1e-7
    )

    py_obs = _run_python_export(
        tmp_path / "py_direct_sat3", bngl, t_end=1.0, n_steps=10
    )
    assert float(py_obs[-1, 0]) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    roadrunner = pytest.importorskip("roadrunner")
    sbml_path = tmp_path / "direct_sat3.sbml"
    model.write_sbml(str(sbml_path))
    rr = roadrunner.RoadRunner(str(sbml_path))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.simulate(0.0, 1.0, 11)
    assert float(rr.getValue("Atot")) == pytest.approx(exact_a, rel=1e-5, abs=1e-6)

    try:
        import jax
        from bionetgen.jax_ode import simulate_jax_ode
    except ImportError:
        jax = None
    if jax is not None:
        with jax.enable_x64(True):
            r_jax = simulate_jax_ode(model, t_end=1.0, n_steps=10)
        assert float(r_jax["concentrations"][-1, 0]) == pytest.approx(
            exact_a, rel=1e-4, abs=1e-5
        )


@pytest.mark.parametrize(
    "label,params_blk,funcs_blk",
    [
        (
            "step_tfun",
            "",
            '  pulse() = tfun([0, 0.5, 0.55, 2.0], [0, 100, 0, 0], time, method=>"step")\n'
            "  f() = delay(pulse(), 0.5)\n",
        ),
        (
            "affine_step_tfun",
            "",
            '  pulse() = tfun([0, 1.0, 1.1, 4.0], [0, 100, 0, 0], 2.0 * time, method=>"step")\n'
            "  f() = delay(pulse(), 0.5)\n",
        ),
        (
            "param_step_tfun",
            '  p_pulse tfun([0, 0.5, 0.55, 2.0], [0, 100, 0, 0], time, method=>"step")\n',
            "  f() = delay(p_pulse, 0.5)\n",
        ),
        (
            "nested_delay_step_tfun",
            "",
            '  pulse() = tfun([0, 0.5, 0.55, 2.0], [0, 100, 0, 0], time, method=>"step")\n'
            "  f() = delay(delay(pulse(), 0.2), 0.3)\n",
        ),
        (
            "clock_if_pulse",
            "",
            "  pulse() = if(time >= 0.5 && time < 0.55, 100.0, 0.0)\n"
            "  f() = delay(pulse(), 0.5)\n",
        ),
    ],
)
def test_delay_preserves_inner_clock_step_tfun_and_piecewise_pulses(
    tmp_path: Path, label: str, params_blk: str, funcs_blk: str
) -> None:
    """RT-2026-12-28-03a: delay(expr, tau) must shift inner clock step-TFUN knots and comparisons by +tau."""
    bngl = f"""
begin model
begin parameters
{params_blk}end parameters
begin molecule types
  B()
end molecule types
begin seed species
  B() 0.0
end seed species
begin observables
  Molecules Btot B()
end observables
begin functions
{funcs_blk}end functions
begin reaction rules
  0 -> B() f()
end reaction rules
end model
"""
    src = tmp_path / f"delay_{label}.bngl"
    src.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(src))
    res = model.simulate(method="ode", t_end=2.0, n_steps=4, rtol=1e-10, atol=1e-12)
    assert float(res.observables["Btot"][-1]) == pytest.approx(5.0, rel=1e-5, abs=1e-6)


def test_delay_preserves_inner_state_if_pulse_without_cvode_failure(
    tmp_path: Path,
) -> None:
    """RT-2026-12-28-03b: delay(if(Atot >= 5.0 && Atot < 5.05, ...), 0.5) must localize delayed state roots."""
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
  A() 10.0
  B() 0.0
end seed species
begin observables
  Molecules Atot A()
  Molecules Btot B()
end observables
begin functions
  spulse() = if(Atot >= 5.0 && Atot < 5.05, 100.0, 0.0)
  f() = delay(spulse(), 0.5)
end functions
begin reaction rules
  A() -> 0 k
  0 -> B() f()
end reaction rules
end model
"""
    exact_b = 100.0 * math.log(5.05 / 5.0)
    src = tmp_path / "delay_state_if.bngl"
    src.write_text(bngl, encoding="utf-8")
    model = bionetgen.load(str(src))
    res = model.simulate(method="ode", t_end=2.0, n_steps=4, rtol=1e-10, atol=1e-12)
    assert float(res.observables["Btot"][-1]) == pytest.approx(
        exact_b, rel=1e-4, abs=1e-5
    )
