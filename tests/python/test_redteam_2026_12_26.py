"""Regression tests for daily red-team pass 2026-12-26."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import bionetgen


def _load_bngl(tmp_path: Path, text: str, name: str = "model.bngl"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return bionetgen.load(str(p))


def _run_actions(tmp_path: Path, text: str, name: str = "model.bngl"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    bionetgen.run(str(p), out=str(tmp_path), suppress=True)
    gdat = tmp_path / f"{p.stem}.gdat"
    lines = [l.strip() for l in gdat.read_text(encoding="utf-8").splitlines() if l.strip()]
    header = lines[0].lstrip("#").split()
    data = np.array([[float(x) for x in l.split()] for l in lines[1:]], dtype=float)
    return header, data


# ---------------------------------------------------------------------------
# RT-2026-12-26-01: NFcore SpeciesObservable prefix-compartment count relations
#                   matching zero occurrences + CountUnique unsatisfied term break
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["nfcore", "nfnext"])
def test_nfcore_species_obs_prefix_compartment_zero_count_relations(tmp_path: Path, method: str):
    """Species observables with prefix compartment and zero-matching count relations
    (==0, <=0, <1, !=1) must count complexes in other compartments as having 0 matches,
    matching BNG2.pl, native NFsim, ODE, SSA, and NFnext."""
    bngl = """
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  kf 0.02
  kr 0.2
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
end compartments
begin molecule types
  A(b)
  B(a,c)
end molecule types
begin seed species
  @EC:A(b) 150
  @EC:B(a,c) 80
  @PM:A(b) 150
  @PM:B(a,c) 80
end seed species
begin observables
  Species A0_eq @EC:A()==0
  Species A0_le @EC:A()<=0
  Species A0_lt @EC:A()<1
  Species A_ne1 @EC:A()!=1
  Species A2_ec @EC:A()==2
end observables
begin reaction rules
  @EC:A(b) + @EC:B(a) <-> @EC:A(b!1).B(a!1) kf, kr
  @EC:A(b) + @EC:B(c) <-> @EC:A(b!1).B(c!1) kf, kr
  @PM:A(b) + @PM:B(a) <-> @PM:A(b!1).B(a!1) kf, kr
  @PM:A(b) + @PM:B(c) <-> @PM:A(b!1).B(c!1) kf, kr
end reaction rules
end model
"""
    m_ode = _load_bngl(tmp_path, bngl, "ode.bngl")
    m_ode.generate_network()
    df_ode = m_ode.simulate(method="ode", t_end=2.0, n_steps=4).to_dataframe()

    # Exact t=0 counts: @EC:B(80) + @PM:A(150) + @PM:B(80) = 310 for ==0, <=0, <1, !=1
    for col in ("A0_eq", "A0_le", "A0_lt", "A_ne1"):
        assert df_ode[col].iloc[0] == pytest.approx(310.0)

    vals_t0 = []
    vals_end = []
    cols = ["A0_eq", "A0_le", "A0_lt", "A_ne1", "A2_ec"]
    for seed in range(1, 13):
        m = _load_bngl(tmp_path, bngl, f"{method}_{seed}.bngl")
        df = m.simulate(method=method, t_end=2.0, n_steps=4, seed=seed).to_dataframe()
        vals_t0.append(df[cols].iloc[0].to_numpy())
        vals_end.append(df[cols].iloc[-1].to_numpy())

    # t=0 is exact (deterministic initial state)
    assert np.allclose(vals_t0[0], [310.0, 310.0, 310.0, 310.0, 0.0], atol=0.0)
    mean_end = np.mean(vals_end, axis=0)
    se_end = np.std(vals_end, axis=0) / np.sqrt(len(vals_end))
    ode_end = df_ode[cols].iloc[-1].to_numpy()
    for i, col in enumerate(cols):
        tol = max(5.0 * se_end[i] + 3.0, 0.08 * max(ode_end[i], 10.0))
        assert abs(mean_end[i] - ode_end[i]) <= tol, (
            f"{method} {col}: mean={mean_end[i]:.2f}±{se_end[i]:.2f} vs ode={ode_end[i]:.2f}"
        )


@pytest.mark.parametrize("method", ["nfcore", "nfnext"])
def test_nfcore_species_obs_prefix_compartment_zero_relation_in_local_function(
    tmp_path: Path, method: str
):
    """A Species observable with prefix compartment and ==0 relation evaluated in a
    local function must also evaluate to 1 on complexes in other compartments."""
    bngl = """
begin model
begin parameters
  V_ec 3.0
  V_pm 2.0
  k0 0.3
end parameters
begin compartments
  EC 3 V_ec
  PM 2 V_pm EC
end compartments
begin molecule types
  A(s~u~p)
end molecule types
begin seed species
  @EC:A(s~u) 100
  @PM:A(s~u) 100
end seed species
begin observables
  Species NoEC_A @EC:A()==0
  Molecules Ap_ec @EC:A(s~p)
  Molecules Ap_pm @PM:A(s~p)
end observables
begin functions
  f_rate(x) = k0 * (1 + 3 * NoEC_A(x))
end functions
begin reaction rules
  %x::A(s~u) -> A(s~p) f_rate(x)
end reaction rules
end model
"""
    # Exact analytical:
    # - @EC:A(s~u) has NoEC_A(x)=0 => k_ec = 0.3 => Ap_ec(1.5) = 100*(1 - exp(-0.45)) = 36.237
    # - @PM:A(s~u) has NoEC_A(x)=1 => k_pm = 1.2 => Ap_pm(1.5) = 100*(1 - exp(-1.8)) = 83.470
    m_ode = _load_bngl(tmp_path, bngl, "lf_ode.bngl")
    m_ode.generate_network()
    df_ode = m_ode.simulate(method="ode", t_end=1.5, n_steps=3).to_dataframe()
    assert df_ode["Ap_ec"].iloc[-1] == pytest.approx(100.0 * (1.0 - np.exp(-0.45)), rel=1e-3)
    assert df_ode["Ap_pm"].iloc[-1] == pytest.approx(100.0 * (1.0 - np.exp(-1.8)), rel=1e-3)

    vals = []
    for seed in range(1, 17):
        m = _load_bngl(tmp_path, bngl, f"lf_{method}_{seed}.bngl")
        df = m.simulate(method=method, t_end=1.5, n_steps=3, seed=seed).to_dataframe()
        vals.append([df["Ap_ec"].iloc[-1], df["Ap_pm"].iloc[-1]])
    mean = np.mean(vals, axis=0)
    se = np.std(vals, axis=0) / np.sqrt(len(vals))
    expected = np.array([df_ode["Ap_ec"].iloc[-1], df_ode["Ap_pm"].iloc[-1]])
    for i, label in enumerate(("Ap_ec", "Ap_pm")):
        assert abs(mean[i] - expected[i]) <= max(5.0 * se[i] + 3.0, 0.08 * expected[i]), (
            f"{method} {label}: mean={mean[i]:.2f}±{se[i]:.2f} vs exact={expected[i]:.2f}"
        )
