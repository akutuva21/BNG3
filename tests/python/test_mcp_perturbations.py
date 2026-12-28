"""Analytic checks for the MCP perturbation screen."""

import math

import pytest

from bionetgen.mcp import dispatch_tool

MODEL = """begin model
begin parameters
  k 1
  n 8
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() n + 2
  B() 4
end seed species
begin observables
  Molecules Aobs A()
  Molecules Bobs B()
end observables
begin reaction rules
  decay: A() -> C() k
  B() -> C() k
end reaction rules
end model
"""


def scores(code, perturbation, metric, fraction, steps=4):
    result = dispatch_tool(
        "perturbation_screen",
        {
            "code": code,
            "observables": ["Aobs", "Bobs"],
            "perturbations": [perturbation],
            "metric": metric,
            "knockdown_fraction": fraction,
            "t_end": 2,
            "n_steps": steps,
        },
    )
    rows = result["perturbations"]
    assert len(rows) == 2
    return {row["target"]: row["score"] for row in rows}


@pytest.mark.parametrize("fraction", [0, 0.25, 0.5, 1])
def test_knockdown_scales_the_complete_seed_expression(fraction):
    # Each solution decays monotonically, so the maximum difference is at t=0.
    actual = scores(MODEL, "species_knockdown", "max_absolute", fraction)
    assert actual == pytest.approx(
        {"A()": 10 * (1 - fraction), "B()": 4 * (1 - fraction)}
    )


@pytest.mark.parametrize("steps", [1, 4, 17])
def test_integral_counts_intervals_once_per_observable(steps):
    # With both rates zero, each area is the initial deficit times the duration.
    code = MODEL.replace("k 1", "k 0")
    actual = scores(code, "species_knockdown", "integral_absolute", 0, steps)
    assert actual == pytest.approx({"A()": 20, "B()": 8})


@pytest.mark.parametrize("rate", ["k", "1", "(k + 1) / 2"])
@pytest.mark.parametrize("fraction", [0, 0.5])
def test_rule_perturbation_changes_only_the_selected_flux(rate, fraction):
    code = MODEL.replace("B() -> C() k", f"B() -> C() {rate}")
    actual = scores(code, "rule_knockout", "endpoint", fraction)
    delta = math.exp(-2 * fraction) - math.exp(-2)
    assert actual == pytest.approx(
        {"decay:": 10 * delta, "Rule_2": 4 * delta}, rel=2e-6
    )


def test_reversible_rule_scales_both_directions_once():
    code = MODEL.replace("  C()\n", "  C()\n  D()\n").replace(
        "A() -> C() k", "A() <-> D() k, k"
    )
    actual = scores(code, "rule_knockout", "endpoint", 0.5)
    # A(t) = 5 + 5 exp(-2kt) and B(t) = 4 exp(-kt).
    assert actual == pytest.approx(
        {
            "decay:": 5 * (math.exp(-2) - math.exp(-4)),
            "Rule_2": 4 * (math.exp(-1) - math.exp(-2)),
        },
        rel=2e-6,
    )


def test_rmsd_includes_both_channels_and_every_time_sample():
    # For a full seed knockout only one of the two observables changes.
    actual = scores(MODEL, "species_knockdown", "rmsd", 0, steps=2)
    factor = math.sqrt((1 + math.exp(-2) + math.exp(-4)) / 6)
    assert actual == pytest.approx({"A()": 10 * factor, "B()": 4 * factor})
