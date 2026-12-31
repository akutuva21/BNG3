"""Daily red-team regression tests (2026-12-27).

Every test compares BNG3 against independent oracles (exact closed-form kinetics,
canonical BNG2.pl / BNG3 ODE, and cross-solver parity across NFnext/NFcore/RM).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import bionetgen
import bionetgen._bionetgen_cpp as cpp


def _run_nf_mean(
    bngl: str,
    obs: str,
    *,
    t_end: float,
    n_steps: int,
    n_runs: int,
    engine: str,
    tmp_path: Path,
) -> tuple[float, float]:
    vals: list[float] = []
    if engine == "nfcore":
        model = cpp.parse_string(bngl)
        for seed in range(1, n_runs + 1):
            res = cpp.simulate_nf(model, t_end=t_end, n_steps=n_steps, seed=seed)
            vals.append(float(res["observables"][obs][-1]))
    elif engine in ("nfnext", "rm"):
        for seed in range(1, n_runs + 1):
            p = tmp_path / f"{engine}_{seed}.bngl"
            p.write_text(
                bngl
                + f'\nsimulate({{method=>"{engine}",t_end=>{t_end},n_steps=>{n_steps},seed=>{seed}}})\n',
                encoding="utf-8",
            )
            bionetgen.run(str(p), out=str(tmp_path), suppress=True)
            gdat = tmp_path / f"{engine}_{seed}.gdat"
            lines = [
                line.strip()
                for line in gdat.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            header = lines[0].lstrip("#").split()
            idx = header.index(obs)
            vals.append(float(lines[-1].split()[idx]))
    else:
        raise ValueError(f"Unknown engine: {engine}")
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(len(arr)))


def _run_ode_final(bngl: str, obs: str, *, t_end: float, n_steps: int) -> float:
    model = cpp.parse_string(bngl)
    net = cpp.generate_network(model)
    res = cpp.simulate_ode(model, net, t_end=t_end, n_steps=n_steps)
    return float(res["observables"][obs][-1])


@pytest.mark.parametrize("engine", ["nfcore", "rm"])
@pytest.mark.parametrize(
    "modifier",
    [
        "include_reactants(1,A(t~1))",
        "include_products(1,A(t~1))",
        "exclude_products(1,A(t~1))",
    ],
)
def test_nfcore_and_rm_preserve_homodimer_symmetry_with_asymmetric_filters(
    tmp_path: Path, engine: str, modifier: str
) -> None:
    """RT-2026-12-27-01: NFcore and RuleMonkey must retain 0.5 reaction-center symmetry
    on symmetric multi-reactant rules with asymmetric reactant/product filters."""
    bngl = f"""begin model
begin parameters
  k 0.01
end parameters
begin molecule types
  A(s~0~1,t~0~1)
end molecule types
begin seed species
  A(s~0,t~0) 100
  A(s~0,t~1) 200
end seed species
begin observables
  Molecules A1t0 A(s~1,t~0)
  Molecules A1t1 A(s~1,t~1)
end observables
begin reaction rules
  A(s~0) + A(s~0) -> A(s~1) + A(s~1) k {modifier}
end reaction rules
end model
"""
    ode_t0 = _run_ode_final(bngl, "A1t0", t_end=1.5, n_steps=5)
    ode_t1 = _run_ode_final(bngl, "A1t1", t_end=1.5, n_steps=5)
    mean_t0, se_t0 = _run_nf_mean(
        bngl, "A1t0", t_end=1.5, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    mean_t1, se_t1 = _run_nf_mean(
        bngl, "A1t1", t_end=1.5, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    assert abs(mean_t0 - ode_t0) <= max(
        4.0 * se_t0, 4.0
    ), f"{engine} {modifier} A1t0={mean_t0:.2f}±{se_t0:.2f} != ODE {ode_t0:.2f}"
    assert abs(mean_t1 - ode_t1) <= max(
        4.0 * se_t1, 4.0
    ), f"{engine} {modifier} A1t1={mean_t1:.2f}±{se_t1:.2f} != ODE {ode_t1:.2f}"


@pytest.mark.parametrize("engine", ["nfcore", "rm"])
def test_nfcore_and_rm_preserve_homodimer_symmetry_with_onesided_matchonce(
    tmp_path: Path, engine: str
) -> None:
    """RT-2026-12-27-01: One-sided {MatchOnce} on identical reactants retains 0.5 symmetry."""
    bngl = """begin model
begin parameters
  k 0.005
end parameters
begin molecule types
  A(b,s~0~1)
end molecule types
begin seed species
  A(b!1,s~0).A(b!1,s~0) 150
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  {MatchOnce}A(s~0) + A(s~0) -> A(s~1) + A(s~1) k
end reaction rules
end model
"""
    ode_a1 = _run_ode_final(bngl, "A1", t_end=1.5, n_steps=5)
    mean_a1, se_a1 = _run_nf_mean(
        bngl, "A1", t_end=1.5, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    assert abs(mean_a1 - ode_a1) <= max(
        4.0 * se_a1, 5.0
    ), f"{engine} onesided MatchOnce A1={mean_a1:.2f}±{se_a1:.2f} != ODE {ode_a1:.2f}"


@pytest.mark.parametrize("engine", ["nfcore", "rm"])
def test_nfcore_and_rm_preserve_homodimer_symmetry_with_scoped_local_function(
    tmp_path: Path, engine: str
) -> None:
    """RT-2026-12-27-01: 1-arg local function on identical reactants retains 0.5 symmetry."""
    bngl = """begin model
begin parameters
  k 0.005
end parameters
begin molecule types
  A(s~0~1,t~0~1)
end molecule types
begin seed species
  A(s~0,t~0) 100
  A(s~0,t~1) 200
end seed species
begin observables
  Molecules A1t0 A(s~1,t~0)
  Molecules A1t1 A(s~1,t~1)
  Molecules T1 A(t~1)
end observables
begin functions
  f1(x) = k * (1 + 4 * T1(x))
end functions
begin reaction rules
  %x:A(s~0) + A(s~0) -> %x:A(s~1) + A(s~1) f1(x)
end reaction rules
end model
"""
    ode_t0 = _run_ode_final(bngl, "A1t0", t_end=1.5, n_steps=5)
    ode_t1 = _run_ode_final(bngl, "A1t1", t_end=1.5, n_steps=5)
    mean_t0, se_t0 = _run_nf_mean(
        bngl, "A1t0", t_end=1.5, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    mean_t1, se_t1 = _run_nf_mean(
        bngl, "A1t1", t_end=1.5, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    assert abs(mean_t0 - ode_t0) <= max(
        4.0 * se_t0, 4.0
    ), f"{engine} local func A1t0={mean_t0:.2f}±{se_t0:.2f} != ODE {ode_t0:.2f}"
    assert abs(mean_t1 - ode_t1) <= max(
        4.0 * se_t1, 4.0
    ), f"{engine} local func A1t1={mean_t1:.2f}±{se_t1:.2f} != ODE {ode_t1:.2f}"


@pytest.mark.parametrize("engine", ["nfnext", "nfcore", "rm"])
@pytest.mark.parametrize(
    "modifier",
    [
        "include_reactants(1,B()) include_reactants(1,C())",
        "include_products(1,B()) include_products(1,C())",
        "exclude_reactants(1,B()) exclude_reactants(1,C())",
        "exclude_products(1,B()) exclude_products(1,C())",
    ],
)
def test_nf_engines_coalesce_repeated_slot_filter_clauses_disjunctively(
    tmp_path: Path, engine: str, modifier: str
) -> None:
    """RT-2026-12-27-02: Separate include_reactants/include_products clauses on the
    same pattern slot must be evaluated disjunctively (OR), matching BNG2.pl and ODE."""
    bngl = f"""begin model
begin parameters
  k 0.5
end parameters
begin molecule types
  A(b,s~0~1)
  B(a)
  C(a)
  D(a)
end molecule types
begin seed species
  A(b!1,s~0).B(a!1) 100
  A(b!1,s~0).C(a!1) 100
  A(b!1,s~0).D(a!1) 100
end seed species
begin observables
  Molecules A1 A(s~1)
end observables
begin reaction rules
  A(s~0) -> A(s~1) k {modifier}
end reaction rules
end model
"""
    ode_a1 = _run_ode_final(bngl, "A1", t_end=1.5, n_steps=5)
    mean_a1, se_a1 = _run_nf_mean(
        bngl, "A1", t_end=1.5, n_steps=5, n_runs=20, engine=engine, tmp_path=tmp_path
    )
    assert abs(mean_a1 - ode_a1) <= max(
        4.0 * se_a1, 5.0
    ), f"{engine} {modifier} A1={mean_a1:.2f}±{se_a1:.2f} != ODE {ode_a1:.2f}"


@pytest.mark.parametrize("engine", ["nfcore", "rm"])
@pytest.mark.parametrize(
    "case_name,rule_line,extra_mol,extra_seed,params",
    [
        (
            "sat_unimol_sym_dimer",
            "A(b!1,s~0).A(b!1,s~0) -> A(b!1,s~1).A(b!1,s~1) Sat(Vmax, Km)",
            "",
            "",
            "Vmax 100.0\n  Km 50.0",
        ),
        (
            "hill_unimol_sym_dimer",
            "A(b!1,s~0).A(b!1,s~0) -> A(b!1,s~1).A(b!1,s~1) Hill(Vmax, Km, 2)",
            "",
            "",
            "Vmax 100.0\n  Km 50.0",
        ),
        (
            "sat_2react_sym_sub",
            "A(b!1,s~0).A(b!1,s~0) + E() -> A(b!1,s~1).A(b!1,s~1) + E() Sat(Vmax, Km)",
            "E()",
            "E() 20",
            "Vmax 5.0\n  Km 50.0",
        ),
        (
            "sat_2react_both_sym_dimers_1denom",
            "A(b!1,s~0).A(b!1,s~0) + A(b!1,s~0).A(b!1,s~0) -> A(b!1,s~1).A(b!1,s~1) + A(b!1,s~1).A(b!1,s~1) Sat(Vmax, Km)",
            "",
            "",
            "Vmax 1.0\n  Km 50.0",
        ),
        (
            "sat_2react_both_sym_dimers_2denom",
            "A(b!1,s~0).A(b!1,s~0) + A(b!1,s~0).A(b!1,s~0) -> A(b!1,s~1).A(b!1,s~1) + A(b!1,s~1).A(b!1,s~1) Sat(Vmax, Km, Km)",
            "",
            "",
            "Vmax 200.0\n  Km 50.0",
        ),
        (
            "hill_2react_both_sym_dimers",
            "A(b!1,s~0).A(b!1,s~0) + A(b!1,s~0).A(b!1,s~0) -> A(b!1,s~1).A(b!1,s~1) + A(b!1,s~1).A(b!1,s~1) Hill(Vmax, Km, 2)",
            "",
            "",
            "Vmax 1.0\n  Km 50.0",
        ),
    ],
)
def test_nfcore_and_rm_sat_and_hill_scale_within_pattern_symmetry_inside_rate_law(
    tmp_path: Path,
    engine: str,
    case_name: str,
    rule_line: str,
    extra_mol: str,
    extra_seed: str,
    params: str,
) -> None:
    """RT-2026-12-27-03: Sat and Hill must apply per-reactant within-pattern symmetry
    to reactant match counts inside the nonlinear saturation/Hill denominator while
    keeping only cross-reactant permutation symmetry on the outer propensity."""
    bngl = f"""begin model
begin parameters
  {params}
end parameters
begin molecule types
  A(b,s~0~1)
  {extra_mol}
end molecule types
begin seed species
  A(b!1,s~0).A(b!1,s~0) 200
  {extra_seed}
end seed species
begin observables
  Molecules Adim1 A(b!1,s~1).A(b!1,s~1)
end observables
begin reaction rules
  {rule_line}
end reaction rules
end model
"""
    ode_v = _run_ode_final(bngl, "Adim1", t_end=2.0, n_steps=5)
    mean_v, se_v = _run_nf_mean(
        bngl, "Adim1", t_end=2.0, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    assert abs(mean_v - ode_v) <= max(
        4.0 * se_v, 10.0
    ), f"{engine} {case_name} Adim1={mean_v:.2f}±{se_v:.2f} != ODE {ode_v:.2f}"


@pytest.mark.parametrize("engine", ["nfcore", "rm"])
def test_nfcore_and_rm_sat_homodimer_keeps_cross_reactant_symmetry_outer(
    tmp_path: Path, engine: str
) -> None:
    """RT-2026-12-27-03 control: pure cross-reactant symmetry (A + A -> A.A Sat)
    must remain on the outer propensity without scaling substrate count S."""
    bngl = """begin model
begin parameters
  Vmax 2.0
  Km 50.0
end parameters
begin molecule types
  A(b,s~0~1)
end molecule types
begin seed species
  A(b,s~0) 200
end seed species
begin observables
  Molecules Adim A(b!1).A(b!1)
end observables
begin reaction rules
  A(b,s~0) + A(b,s~0) -> A(b!1,s~1).A(b!1,s~1) Sat(Vmax, Km)
end reaction rules
end model
"""
    ode_v = _run_ode_final(bngl, "Adim", t_end=1.0, n_steps=5)
    mean_v, se_v = _run_nf_mean(
        bngl, "Adim", t_end=1.0, n_steps=5, n_runs=25, engine=engine, tmp_path=tmp_path
    )
    assert abs(mean_v - ode_v) <= max(
        4.0 * se_v, 8.0
    ), f"{engine} sat homodimer Adim={mean_v:.2f}±{se_v:.2f} != ODE {ode_v:.2f}"
