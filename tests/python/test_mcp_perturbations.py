"""Analytic checks for the MCP perturbation screen."""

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
