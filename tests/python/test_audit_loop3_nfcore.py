"""Regression tests for Loop 3 audit fixes in embedded NFcore, NFinput & RNF runner.

Covers all verified Loop 3 NFcore defects:
1.  L3-11-04 & L3-07-02: In-process exception safety (no exit(1) killing Python host)
2.  L3-07-01 & L3-01-05: Non-tfun time()-dependent rates (inhomogeneous hazard) & NaN/Inf safety
3.  L3-01-01: User-declared parameter/observable `t` not shadowed by simulation time
4.  L3-07-03: Multi-pattern `include_reactants` / `include_products` OR semantics
5.  L3-07-04: `Sat`/`MM`/`Hill`/`TotalRate` with reactant and product filters
6.  L3-07-05 & L3-01-06: Symmetric `MatchOnce` rules (`setPermutationSiblings`)
7.  L3-07-06: >2-molecule symmetric complex unbinding symmetry factor
8.  L3-01-04: `MoleculesObservables` & `SpeciesObservables` `CountUnique`
9.  L3-10-04: Inline local observable calls (`Crosslink(x)`) in NFcore
10. L3-10-09: Symmetric reaction-center mixed state-change + bond rules
11. L3-07-08: XML path reversible bivalent homodimer unbinding symmetry factor
12. L3-07-09: XML path quantified `SpeciesObservable` on symmetric components (`termGroupIds`)
13. L3-07-10 & L3-07-11: XML path Arrhenius `reactantFilters`, symmetric components & context
14. L3-08-02: Center-site state/bond constraints on energy patterns (detailed balance)
15. L3-08-05: Species-prefix compartment (`@PM:L(r!1).R(l!1)`) on cross-compartment energy patterns
16. L3-07-12 & L3-07-13: RNF `addConcentration` states/bonds/compartments & error propagation
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import bionetgen
import bionetgen._bionetgen_cpp as cpp


def _run_nfcore_ensemble(
    source: str,
    obs_names: list[str],
    t_end: float,
    n_steps: int = 4,
    n_runs: int = 16,
    seed_base: int = 100,
    require_direct: bool = True,
    tail_slice: slice | None = None,
) -> dict[str, tuple[float, float]]:
    model = cpp.parse_string(source)
    samples: dict[str, list[float]] = {name: [] for name in obs_names}
    for i in range(n_runs):
        res = cpp.simulate_nf(
            model,
            t_end=t_end,
            n_steps=n_steps,
            seed=seed_base + i,
            require_direct=require_direct,
        )
        for name in obs_names:
            series = np.asarray(res["observables"][name], dtype=float)
            val = (
                float(np.mean(series[tail_slice]))
                if tail_slice is not None
                else float(series[-1])
            )
            samples[name].append(val)
    out: dict[str, tuple[float, float]] = {}
    for name, vals in samples.items():
        arr = np.asarray(vals, dtype=float)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        out[name] = (mean, se)
    return out


def _run_ode_final(source: str, obs_names: list[str], t_end: float) -> dict[str, float]:
    model = bionetgen.BioNetGenModel(cpp.parse_string(source))
    res = model.simulate(
        method="ode", t_start=0.0, t_end=t_end, n_steps=20, rtol=1e-9, atol=1e-12
    )
    return {name: float(res.observables[name][-1]) for name in obs_names}


def _assert_close_to_oracle(
    mean: float, se: float, expected: float, rel_tol: float = 0.04, z_max: float = 4.5
) -> None:
    tol = max(z_max * se, abs(expected) * rel_tol, 1.0)
    assert abs(mean - expected) <= tol, (
        f"NFcore mean={mean:.3f} (se={se:.3f}) diverged from oracle={expected:.3f} "
        f"(diff={mean - expected:+.3f}, tol={tol:.3f})"
    )


def _parse_gdat(path: Path) -> dict[str, np.ndarray]:
    lines = [
        ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    header = lines[0].lstrip("#").split()
    rows = np.asarray(
        [[float(x) for x in ln.split()] for ln in lines[1:] if not ln.startswith("#")],
        dtype=float,
    )
    return {col: rows[:, idx] for idx, col in enumerate(header)}


def test_l3_11_04_and_l3_07_02_nfcore_errors_raise_without_killing_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L3-11-04 & L3-07-02: Singular tfun and bad output dir throw RuntimeError in-process."""
    tf = tmp_path / "singular.tfun"
    tf.write_text("# t y\n0.0 1.0\n0.1 0.0\n0.2 1.0\n", encoding="utf-8")
    src_singular = f"""
begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 10
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin functions
  g() = tfun("{tf.as_posix()}", time)
  f() = 0.001 / g()
end functions
begin reaction rules
  A(s~0) -> A(s~1) f()
end reaction rules
end model
"""
    model = cpp.parse_string(src_singular)
    with pytest.raises(RuntimeError):
        cpp.simulate_nf(model, t_end=0.2, n_steps=4, seed=1, require_direct=True)

    monkeypatch.chdir(tmp_path)
    bad_dir_bngl = tmp_path / "bad_out.bngl"
    bad_dir_bngl.write_text(
        """
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin observables
  Molecules Aobs A()
end observables
begin reaction rules
  A() -> 0 k
end reaction rules
end model
simulate({method=>"nfcore", prefix=>"no_such_subdir/out", t_end=>0.5, n_steps=>2, seed=>1})
""",
        encoding="utf-8",
    )
    bad_model = cpp.parse_file(str(bad_dir_bngl))
    with pytest.raises(RuntimeError):
        cpp.execute(bad_model, str(bad_dir_bngl), False)


def test_l3_07_01_and_l3_01_05_nfcore_time_dependent_rates_and_nan_safety() -> None:
    """L3-07-01 & L3-01-05: Non-tfun time() rates integrate hazard accurately and reject NaN/Inf."""
    src_ramp = """
begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 200
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin functions
  f() = 5.0 * time()
end functions
begin reaction rules
  A(s~0) -> A(s~1) f()
end reaction rules
end model
"""
    analytic_ramp = 200.0 * (1.0 - math.exp(-2.5))
    ens_ramp = _run_nfcore_ensemble(src_ramp, ["A1"], t_end=1.0, n_steps=5, n_runs=16)
    _assert_close_to_oracle(*ens_ramp["A1"], analytic_ramp)

    src_step = """
begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 200
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin functions
  f() = if(time() >= 0.3, 5.0, 0.0)
end functions
begin reaction rules
  A(s~0) -> A(s~1) f()
end reaction rules
end model
"""
    analytic_step = 200.0 * (1.0 - math.exp(-5.0 * 0.7))
    ens_step = _run_nfcore_ensemble(src_step, ["A1"], t_end=1.0, n_steps=5, n_runs=16)
    _assert_close_to_oracle(*ens_step["A1"], analytic_step)

    src_dor_time = """
begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 200
end seed species
begin observables
  Molecules A0 A(s~0)
  Molecules A1 A(s~1)
end observables
begin functions
  f(x) = 4.0 * time() * A0(x)
end functions
begin reaction rules
  %x:A(s~0) -> %x:A(s~1) f(x)
end reaction rules
end model
"""
    analytic_dor = 200.0 * (1.0 - math.exp(-2.0))
    ens_dor = _run_nfcore_ensemble(
        src_dor_time, ["A1"], t_end=1.0, n_steps=4, n_runs=16
    )
    _assert_close_to_oracle(*ens_dor["A1"], analytic_dor)

    src_nan = """
begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 50
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin functions
  f() = if(time() > 0.05, 1.0 / (time() - time()), 0.1)
end functions
begin reaction rules
  A(s~0) -> A(s~1) f()
end reaction rules
end model
"""
    with pytest.raises(RuntimeError):
        cpp.simulate_nf(
            cpp.parse_string(src_nan), t_end=0.2, n_steps=4, seed=1, require_direct=True
        )


def test_l3_01_01_user_declared_t_not_shadowed_by_time() -> None:
    """L3-01-01: User parameter or observable named `t` is never hijacked as simulation time."""
    src_param_only = """
begin model
begin parameters
  t 0.5
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 200
  B() 0
end seed species
begin observables
  Molecules B_tot B()
end observables
begin reaction rules
  A() -> B() t
end reaction rules
end model
"""
    exact_a = 200.0 * (1.0 - math.exp(-1.0))
    ens_a = _run_nfcore_ensemble(
        src_param_only, ["B_tot"], t_end=2.0, n_steps=4, n_runs=16
    )
    _assert_close_to_oracle(*ens_a["B_tot"], exact_a)

    src_param_and_time = """
begin model
begin parameters
  t 2.5
  k 0.1
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 200
  B() 0
end seed species
begin observables
  Molecules B_tot B()
end observables
begin functions
  f_both() = k * t + 0.05 * time()
end functions
begin reaction rules
  A() -> B() f_both()
end reaction rules
end model
"""
    exact_b = 200.0 * (1.0 - math.exp(-0.6))
    ens_b = _run_nfcore_ensemble(
        src_param_and_time, ["B_tot"], t_end=2.0, n_steps=4, n_runs=16
    )
    _assert_close_to_oracle(*ens_b["B_tot"], exact_b)

    src_obs_t = """
begin model
begin parameters
  k 0.002
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 200
  B() 0
end seed species
begin observables
  Molecules t A()
  Molecules B_tot B()
end observables
begin functions
  f_obs() = k * t
end functions
begin reaction rules
  A() -> B() f_obs()
end reaction rules
end model
"""
    exact_c = 200.0 - 200.0 / (1.0 + 200.0 * 0.002 * 2.0)
    ens_c = _run_nfcore_ensemble(src_obs_t, ["B_tot"], t_end=2.0, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens_c["B_tot"], exact_c)


def test_l3_07_03_multi_pattern_include_filters_use_or_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3-07-03: Multi-pattern include_reactants and include_products evaluate as OR."""
    base = """
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  A(b,s~0~1)
  B(a)
  C(a)
end molecule types
begin seed species
  A(b!1,s~0).B(a!1) 200
  A(b!1,s~0).C(a!1) 200
  A(b,s~0) 200
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) k {filter_clause}
end reaction rules
end model
"""
    for clause in (
        "include_reactants(1, B(), C())",
        "include_products(1, B(), C())",
        "include_products(1, A(), B())",
    ):
        src = base.format(filter_clause=clause)
        ode = _run_ode_final(src, ["A1"], t_end=1.0)
        ens = _run_nfcore_ensemble(src, ["A1"], t_end=1.0, n_steps=4, n_runs=12)
        _assert_close_to_oracle(*ens["A1"], ode["A1"])

    monkeypatch.setenv("BNG_NFSIM_FORCE_XML", "1")
    monkeypatch.setenv("BNG_NFSIM_ALLOW_XML_FALLBACK", "1")
    src_xml = base.format(filter_clause="include_reactants(1, B(), C())")
    ode_xml = _run_ode_final(src_xml, ["A1"], t_end=1.0)
    ens_xml = _run_nfcore_ensemble(
        src_xml, ["A1"], t_end=1.0, n_steps=4, n_runs=12, require_direct=False
    )
    _assert_close_to_oracle(*ens_xml["A1"], ode_xml["A1"])


def test_l3_07_04_nonlinear_and_totalrate_with_filters() -> None:
    """L3-07-04: Sat, MM, Hill, and TotalRate account for reactant/product filters accurately."""
    src_sat = """
begin model
begin parameters
  kcat 50.0
  Km 100.0
end parameters
begin molecule types
  A(b,s~0~1)
  C(a)
end molecule types
begin seed species
  A(b,s~0) 100
  A(b!1,s~0).C(a!1) 300
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) Sat(kcat, Km) exclude_reactants(1, C())
end reaction rules
end model
"""
    ode_sat = _run_ode_final(src_sat, ["A1"], t_end=1.0)
    ens_sat = _run_nfcore_ensemble(src_sat, ["A1"], t_end=1.0, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens_sat["A1"], ode_sat["A1"])

    src_sat_prod = src_sat.replace(
        "exclude_reactants(1, C())", "exclude_products(1, C())"
    )
    ode_sat_p = _run_ode_final(src_sat_prod, ["A1"], t_end=1.0)
    ens_sat_p = _run_nfcore_ensemble(
        src_sat_prod, ["A1"], t_end=1.0, n_steps=4, n_runs=16
    )
    _assert_close_to_oracle(*ens_sat_p["A1"], ode_sat_p["A1"])

    src_hill = """
begin model
begin parameters
  vmax 60.0
  Kh 80.0
end parameters
begin molecule types
  A(b,s~0~1)
  C(a)
end molecule types
begin seed species
  A(b,s~0) 100
  A(b!1,s~0).C(a!1) 300
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) Hill(vmax, Kh, 2) exclude_reactants(1, C())
end reaction rules
end model
"""
    ode_hill = _run_ode_final(src_hill, ["A1"], t_end=1.0)
    ens_hill = _run_nfcore_ensemble(src_hill, ["A1"], t_end=1.0, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens_hill["A1"], ode_hill["A1"])

    src_totalrate = """
begin model
begin parameters
  k 100.0
end parameters
begin molecule types
  A(b,s~0~1)
  C(a)
end molecule types
begin seed species
  A(b,s~0) 200
  A(b!1,s~0).C(a!1) 200
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) k TotalRate exclude_reactants(1, C())
end reaction rules
end model
"""
    ens_tr = _run_nfcore_ensemble(
        src_totalrate, ["A1"], t_end=0.5, n_steps=4, n_runs=16
    )
    _assert_close_to_oracle(*ens_tr["A1"], 50.0)


def test_l3_07_05_and_l3_01_06_symmetric_matchonce_rules() -> None:
    """L3-07-05 & L3-01-06: Symmetric duplicate-site MatchOnce rules wire permutation siblings."""
    src_uni = """
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  A(s~u~p,s~u~p)
end molecule types
begin seed species
  A(s~u,s~u) 300
end seed species
begin observables
  Species Auu A(s~u,s~u)
end observables
begin reaction rules
  A(s~u) -> A(s~p) k MatchOnce
end reaction rules
end model
"""
    ode_uni = _run_ode_final(src_uni, ["Auu"], t_end=0.5)
    ens_uni = _run_nfcore_ensemble(src_uni, ["Auu"], t_end=0.5, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens_uni["Auu"], ode_uni["Auu"])

    src_bimol = """
begin model
begin parameters
  k 0.005
end parameters
begin molecule types
  A(b,b)
  B(a)
end molecule types
begin seed species
  A(b,b) 150
  B(a) 150
end seed species
begin observables
  Molecules Bonds A(b!+)
end observables
begin reaction rules
  A(b) + B(a) -> A(b!1).B(a!1) k MatchOnce
end reaction rules
end model
"""
    ode_bi = _run_ode_final(src_bimol, ["Bonds"], t_end=0.5)
    ens_bi = _run_nfcore_ensemble(src_bimol, ["Bonds"], t_end=0.5, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens_bi["Bonds"], ode_bi["Bonds"])


def test_l3_07_06_four_molecule_symmetric_complex_unbinding() -> None:
    """L3-07-06: Symmetric complex unbinding with >2 molecules applies 0.5 symmetry factor."""
    src = """
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  A(b,b,c)
  C(a)
end molecule types
begin seed species
  C(a!2).A(b!1,b,c!2).A(b!1,b,c!3).C(a!3) 300
end seed species
begin observables
  Species Dim C(a!2).A(b!1,b,c!2).A(b!1,b,c!3).C(a!3)
end observables
begin reaction rules
  C(a!2).A(b!1,c!2).A(b!1,c!3).C(a!3) -> C(a!2).A(b,c!2) + A(b,c!3).C(a!3) k
end reaction rules
end model
"""
    ode = _run_ode_final(src, ["Dim"], t_end=0.5)
    ens = _run_nfcore_ensemble(src, ["Dim"], t_end=0.5, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens["Dim"], ode["Dim"])


def test_l3_01_04_countunique_molecules_and_species_observables() -> None:
    """L3-01-04: MoleculesObservables and SpeciesObservables CountUnique match ODE counts & dynamics."""
    src = """setOption("MoleculesObservables","CountUnique")
setOption("SpeciesObservables","CountUnique")
begin model
begin parameters
  k 0.005
end parameters
begin molecule types
  A(b)
  B(a)
  X()
  Y()
end molecule types
begin seed species
  A(b!1).A(b!1) 100
  A(b!1).B(a!1) 50
  X() 200
  Y() 0
end seed species
begin observables
  Molecules Mol_AA A(b!1).A(b!1)
  Species Sp_AB A(), B()
  Molecules Y_tot Y()
end observables
begin functions
  f_rate() = k * (Mol_AA + Sp_AB)
end functions
begin reaction rules
  X() -> Y() f_rate()
end reaction rules
end model
"""
    exact_y = 200.0 * (1.0 - math.exp(-0.005 * (100.0 + 150.0) * 1.0))
    ens = _run_nfcore_ensemble(
        src, ["Mol_AA", "Sp_AB", "Y_tot"], t_end=1.0, n_steps=4, n_runs=16
    )
    assert ens["Mol_AA"][0] == pytest.approx(100.0, abs=1e-9)
    assert ens["Sp_AB"][0] == pytest.approx(150.0, abs=1e-9)
    _assert_close_to_oracle(*ens["Y_tot"], exact_y)


def test_l3_10_04_inline_local_observable_call_in_nfcore() -> None:
    """L3-10-04: Inline scoped observable calls like Crosslink(x) execute directly in NFcore."""
    src = """
begin model
begin parameters
  lp2 5.0
  lm2 1.0
end parameters
begin molecule types
  R(P~1~x,P~1~x)
end molecule types
begin seed species
  R(P~1,P~1) 150
end seed species
begin observables
  Molecules Crosslink R(P~x)
end observables
begin reaction rules
  %x:R(P~1) <-> R(P~x) if(Crosslink(x)>0,0,lp2), lm2
end reaction rules
end model
"""
    ode = _run_ode_final(src, ["Crosslink"], t_end=2.0)
    ens = _run_nfcore_ensemble(src, ["Crosslink"], t_end=2.0, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens["Crosslink"], ode["Crosslink"])


def test_l3_10_09_symmetric_reaction_center_mixed_state_and_bond() -> None:
    """L3-10-09: Symmetric component with simultaneous state change and bond formation runs in NFcore."""
    src = """
begin model
begin molecule types
  L(r~u~c,r~u~c)
  R(l~u~c)
end molecule types
begin seed species
  L(r~u,r~u) 100
  R(l~u) 100
end seed species
begin observables
  Molecules Bound L(r~c!1).R(l~c!1)
end observables
begin reaction rules
  L(r~u,r~u) + R(l~u) -> L(r~u,r~c!1).R(l~c!1) 0.01
end reaction rules
end model
"""
    ode = _run_ode_final(src, ["Bound"], t_end=1.0)
    ens = _run_nfcore_ensemble(src, ["Bound"], t_end=1.0, n_steps=4, n_runs=16)
    _assert_close_to_oracle(*ens["Bound"], ode["Bound"])


def test_l3_07_08_xml_reversible_bivalent_homodimer_symmetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3-07-08: XML reader honors 0.5 unbinding symmetry on reversible bivalent homodimers."""
    monkeypatch.setenv("BNG_NFSIM_FORCE_XML", "1")
    monkeypatch.setenv("BNG_NFSIM_ALLOW_XML_FALLBACK", "1")
    src = """
begin model
begin parameters
  kf 0.005
  kr 1.0
end parameters
begin molecule types
  A(b,b)
end molecule types
begin seed species
  A(b,b) 150
end seed species
begin observables
  Molecules Bonds A(b!+)
end observables
begin reaction rules
  A(b,b) + A(b,b) <-> A(b!1,b).A(b!1,b) kf, kr
end reaction rules
end model
"""
    ode = _run_ode_final(src, ["Bonds"], t_end=5.0)
    ens = _run_nfcore_ensemble(
        src,
        ["Bonds"],
        t_end=5.0,
        n_steps=10,
        n_runs=24,
        require_direct=False,
        tail_slice=slice(5, None),
    )
    _assert_close_to_oracle(*ens["Bonds"], ode["Bonds"])


def test_l3_07_09_xml_quantified_species_observable_term_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3-07-09: XML reader populates termGroupIds for quantified symmetric Species observables."""
    monkeypatch.setenv("BNG_NFSIM_FORCE_XML", "1")
    monkeypatch.setenv("BNG_NFSIM_ALLOW_XML_FALLBACK", "1")
    src = """
begin model
begin parameters
  k 0.0
end parameters
begin molecule types
  A(b,b)
  B(a)
end molecule types
begin seed species
  A(b!1,b!2).B(a!1).B(a!2) 30
  A(b!1,b).A(b!1,b) 25
end seed species
begin observables
  Species S_bgt1 A(b!+)>1
end observables
begin reaction rules
  B(a) -> B(a) k
end reaction rules
end model
"""
    res = cpp.simulate_nf(
        cpp.parse_string(src), t_end=0.1, n_steps=1, seed=1, require_direct=False
    )
    assert float(res["observables"]["S_bgt1"][0]) == pytest.approx(55.0, abs=1e-9)


def test_l3_07_10_and_l3_07_11_xml_arrhenius_filters_and_symmetric_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3-07-10 & L3-07-11: XML Arrhenius preserves reactantFilters, symmetric dG, and context."""
    monkeypatch.setenv("BNG_NFSIM_FORCE_XML", "1")
    monkeypatch.setenv("BNG_NFSIM_ALLOW_XML_FALLBACK", "1")

    src_filter = """
begin model
begin parameters
  phi 0.5
  Ea0 0.0
  dG -2.0
end parameters
begin molecule types
  A(b,s~0~1)
  C(a)
end molecule types
begin seed species
  A(b!1,s~0).C(a!1) 200
end seed species
begin observables
  Molecules A1_bound A(b!1,s~1).C(a!1)
end observables
begin energy patterns
  A(s~1) dG
end energy patterns
begin reaction rules
  A(s~0) <-> A(s~1) Arrhenius(phi, Ea0) exclude_reactants(1, C())
end reaction rules
end model
"""
    ens_f = _run_nfcore_ensemble(
        src_filter, ["A1_bound"], t_end=1.0, n_steps=4, n_runs=6, require_direct=False
    )
    assert ens_f["A1_bound"][0] == 0.0

    src_sym_state = """
begin model
begin parameters
  phi 0.5
  Ea0 0.0
  dG -1.5
end parameters
begin molecule types
  A(s~0~1,s~0~1)
end molecule types
begin seed species
  A(s~0,s~0) 200
end seed species
begin observables
  Species A11 A(s~1,s~1)
end observables
begin energy patterns
  A(s~1) dG
end energy patterns
begin reaction rules
  A(s~0) <-> A(s~1) Arrhenius(phi, Ea0)
end reaction rules
end model
"""
    ode_ss = _run_ode_final(src_sym_state, ["A11"], t_end=0.5)
    ens_ss = _run_nfcore_ensemble(
        src_sym_state, ["A11"], t_end=0.5, n_steps=4, n_runs=16, require_direct=False
    )
    _assert_close_to_oracle(*ens_ss["A11"], ode_ss["A11"])

    src_biv = """
begin model
begin parameters
  phi 0.5
  Ea0 3.0
  dG -2.0
end parameters
begin molecule types
  A(b,b)
end molecule types
begin seed species
  A(b,b) 100
end seed species
begin observables
  Molecules Bonds A(b!+)
end observables
begin energy patterns
  A(b!1,b).A(b!1,b) dG
end energy patterns
begin reaction rules
  A(b,b) + A(b,b) <-> A(b!1,b).A(b!1,b) Arrhenius(phi, Ea0)
end reaction rules
end model
"""
    # Upstream NFsim explicitly rejects homotypic Arrhenius binding on a
    # repeated component because the energy expansion miscounts symmetric pairs.
    with pytest.raises(
        RuntimeError, match="Failed to initialize NFSim system from model XML"
    ):
        _run_nfcore_ensemble(
            src_biv, ["Bonds"], t_end=0.5, n_steps=4, n_runs=1, require_direct=False
        )

    src_het_biv = """
begin model
begin parameters
  phi 0.5
  Ea0 3.0
  dG -2.0
end parameters
begin molecule types
  A(b,b)
  B(a)
end molecule types
begin seed species
  A(b,b) 100
  B(a) 100
end seed species
begin observables
  Molecules Bonds A(b!+)
end observables
begin energy patterns
  A(b!1,b).B(a!1) dG
end energy patterns
begin reaction rules
  A(b,b) + B(a) <-> A(b!1,b).B(a!1) Arrhenius(phi, Ea0)
end reaction rules
end model
"""
    ode_het_biv = _run_ode_final(src_het_biv, ["Bonds"], t_end=0.5)
    ens_het_biv = _run_nfcore_ensemble(
        src_het_biv, ["Bonds"], t_end=0.5, n_steps=4, n_runs=16, require_direct=False
    )
    assert ens_het_biv["Bonds"][0] <= 100.0
    _assert_close_to_oracle(*ens_het_biv["Bonds"], ode_het_biv["Bonds"])


def test_l3_08_02_energy_pattern_center_site_constraints_and_detailed_balance() -> None:
    """L3-08-02: Center-site state/bond constraints on energy patterns preserve detailed balance."""
    src_unbound = """
begin model
begin parameters
  phi 0.5
  Ea  0.0
  G_pb -3.0
end parameters
begin molecule types
  A(b~0~1)
  B(a)
end molecule types
begin seed species
  A(b~0) 400
end seed species
begin observables
  Molecules A0 A(b~0)
  Molecules A1 A(b~1)
end observables
begin energy patterns
  A(b~1!1).B(a!1) G_pb
end energy patterns
begin reaction rules
  Rflip: A(b~0) <-> A(b~1) Arrhenius(phi, Ea)
end reaction rules
end model
"""
    ens_u = _run_nfcore_ensemble(
        src_unbound,
        ["A0", "A1"],
        t_end=8.0,
        n_steps=10,
        n_runs=12,
        tail_slice=slice(5, None),
    )
    _assert_close_to_oracle(*ens_u["A0"], 200.0)
    _assert_close_to_oracle(*ens_u["A1"], 200.0)

    src_cycle = """
begin model
begin parameters
  phi 0.5
  Ea_s 0.0
  Ea_b 2.0
  G_bind 4.5
  G_pb -3.0
end parameters
begin molecule types
  A(b~0~1)
  B(a)
end molecule types
begin seed species
  A(b~0) 200
  B(a) 200
end seed species
begin observables
  Molecules A0 A(b~0)
  Molecules A1 A(b~1)
  Molecules AB0 A(b~0!1).B(a!1)
  Molecules AB1 A(b~1!1).B(a!1)
end observables
begin energy patterns
  A(b!1).B(a!1) G_bind
  A(b~1!1).B(a!1) G_pb
end energy patterns
begin reaction rules
  Rflip: A(b~0!?) <-> A(b~1!?) Arrhenius(phi, Ea_s)
  Rbind: A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi, Ea_b)
end reaction rules
end model
"""
    K0, K1 = math.exp(-4.5), math.exp(-1.5)
    b_eq = (-1.0 + math.sqrt(1.0 + 4.0 * 0.5 * (K0 + K1) * 200.0)) / (K0 + K1)
    a0_eq = 0.5 * b_eq
    ab0_eq = a0_eq * b_eq * K0
    ab1_eq = a0_eq * b_eq * K1

    ens_c = _run_nfcore_ensemble(
        src_cycle,
        ["A0", "A1", "AB0", "AB1"],
        t_end=15.0,
        n_steps=20,
        n_runs=12,
        tail_slice=slice(10, None),
    )
    _assert_close_to_oracle(*ens_c["A0"], a0_eq, rel_tol=0.06)
    _assert_close_to_oracle(*ens_c["A1"], a0_eq, rel_tol=0.06)
    _assert_close_to_oracle(*ens_c["AB0"], ab0_eq, rel_tol=0.08)
    _assert_close_to_oracle(*ens_c["AB1"], ab1_eq, rel_tol=0.06)


def test_l3_08_05_species_prefix_compartment_on_cross_compartment_energy_pattern() -> (
    None
):
    """L3-08-05: Species-prefix @PM:L(r!1).R(l!1) matches cross-compartment L@EC.R@PM."""
    src = """
begin model
begin parameters
  V_EC 50.0
  V_PM 2.0
  phi  0.5
  Ea   0.0
  G_bind -3.0
end parameters
begin molecule types
  L(r)
  R(l)
end molecule types
begin compartments
  EC 3 V_EC
  PM 2 V_PM EC
end compartments
begin seed species
  @EC:L(r) 40
  @PM:R(l) 40
end seed species
begin observables
  Molecules LR L(r!1)@EC.R(l!1)@PM
end observables
begin energy patterns
  @PM:L(r!1).R(l!1) G_bind
end energy patterns
begin reaction rules
  Rbind: L(r)@EC + R(l)@PM <-> L(r!1)@EC.R(l!1)@PM Arrhenius(phi, Ea)
end reaction rules
end model
"""
    K = math.exp(3.0) / 50.0
    N = 40.0
    exact_lr = (
        (2.0 * K * N + 1.0) - math.sqrt((2.0 * K * N + 1.0) ** 2 - 4.0 * K * K * N * N)
    ) / (2.0 * K)
    ens = _run_nfcore_ensemble(
        src, ["LR"], t_end=10.0, n_steps=20, n_runs=16, tail_slice=slice(10, None)
    )
    _assert_close_to_oracle(*ens["LR"], exact_lr, rel_tol=0.05)


def test_l3_07_12_and_l3_07_13_rnf_addconcentration_and_error_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L3-07-12 & L3-07-13: RNF addConcentration preserves states/bonds/compartments; bad cmds fail."""
    monkeypatch.chdir(tmp_path)

    rnf_add = tmp_path / "add.rnf"
    rnf_add.write_text(
        "begin\n"
        "  addConcentration A(b,s~1)@EC 50\n"
        "  addConcentration A(b!1,s~1)@EC.B(a!1)@PM 30\n"
        "  sim 0.01 1\n"
        "end\n",
        encoding="utf-8",
    )
    bngl_add = tmp_path / "rnf_add.bngl"
    bngl_add.write_text(
        f"""
begin model
begin parameters
  k 0.0
end parameters
begin compartments
  EC 3 1.0
  PM 2 1.0 EC
end compartments
begin molecule types
  A(b,s~0~1)
  B(a)
end molecule types
begin seed species
  @EC:A(b,s~0) 10
end seed species
begin observables
  Molecules A0 A(s~0)@EC
  Molecules A1 A(s~1)@EC
  Molecules AB A(b!1,s~1)@EC.B(a!1)@PM
end observables
begin reaction rules
  A(s~0) -> A(s~1) k
end reaction rules
end model
simulate({{method=>"nfcore",t_end=>0.01,n_steps=>1,seed=>1,param=>"-rnf {rnf_add.as_posix()}"}})
""",
        encoding="utf-8",
    )
    cpp.execute(cpp.parse_file(str(bngl_add)), str(bngl_add), False)
    gdat = _parse_gdat(tmp_path / "rnf_add.gdat")
    assert gdat["A0"][-1] == pytest.approx(10.0, abs=1e-9)
    assert gdat["A1"][-1] == pytest.approx(80.0, abs=1e-9)
    assert gdat["AB"][-1] == pytest.approx(30.0, abs=1e-9)

    base_err_bngl = """
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 20
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) k
end reaction rules
end model
simulate({{method=>"nfcore",t_end=>0.1,n_steps=>1,seed=>1,param=>"-rnf {rnf_path}"}})
"""
    bad_cases = [
        ("nan_param.rnf", "begin\n  set k NaN\n  update\n  sim 0.1 1\nend\n"),
        ("unknown_param.rnf", "begin\n  set nonexistent_param 2.0\n  sim 0.1 1\nend\n"),
        ("neg_add.rnf", "begin\n  addConcentration A(s~0) -5\n  sim 0.1 1\nend\n"),
        ("missing_sim_arg.rnf", "begin\n  sim\nend\n"),
        ("bogus_cmd.rnf", "begin\n  bogus_cmd 1 2 3\n  sim 0.1 1\nend\n"),
    ]
    for name, content in bad_cases:
        rnf_p = tmp_path / name
        rnf_p.write_text(content, encoding="utf-8")
        bngl_p = tmp_path / f"{rnf_p.stem}.bngl"
        bngl_p.write_text(
            base_err_bngl.format(rnf_path=rnf_p.as_posix()), encoding="utf-8"
        )
        with pytest.raises(Exception):
            cpp.execute(cpp.parse_file(str(bngl_p)), str(bngl_p), False)
