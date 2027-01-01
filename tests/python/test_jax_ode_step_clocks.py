"""Exact pulse areas for step tables on affine simulation clocks."""

from pathlib import Path

import numpy as np
import pytest

import bionetgen
from bionetgen import jax_ode

pytest.importorskip("jax")


def _pulse_model(tmp_path: Path, counter: str, extra_rate: str = "time^2"):
    source = tmp_path / "step.bngl"
    source.write_text(
        f"""begin model
begin parameters
  scale 2
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 0
end seed species
begin observables
  Molecules Count A()
end observables
begin functions
  clock(x, speed) = x * speed
  pulse() = tfun([0, 1, 1.125, 10], [0, 8, 0, 0], {counter}, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse() + {extra_rate}
end reaction rules
end model
""",
        encoding="utf-8",
    )
    return bionetgen.load(str(source))


@pytest.mark.parametrize(
    "counter,area",
    [
        ("clock(time, scale)", 0.5),
        ("clock(time + 0.25, sqrt(4))", 0.5),
        ("1 - time", 0.0),
        ("1.125 - time", 1.0),
        ("1 + time", 1.0),
        ("2 - time", 1.0),
        ("1 + time / 2", 2.0),
        ("1.25 - time", 1.0),
        ("clock(1 - time, 4)", 0.25),
    ],
)
def test_affine_table_pulse_area_and_smooth_stage_times(tmp_path, counter, area):
    # The pulse contributes 1/|slope| in [0, 1], except when it ends at t=0.
    # The smooth term needs the actual RK stages to integrate t^2 exactly.
    model = _pulse_model(tmp_path, counter)
    result = jax_ode.simulate_jax_ode(model, t_end=2, n_steps=2)
    t = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        result["concentrations"][:, 0], t**3 / 3 + [0, area, area], rtol=2e-6
    )


def test_shifted_pulses_on_restarted_output_grids(tmp_path):
    rng = np.random.default_rng(7351)
    for slope in rng.permutation([-8, -4, -2, -1, 1, 2, 4, 8]):
        crossing = rng.integers(5, 12) / 8
        model = _pulse_model(tmp_path, f"1 + ({slope}) * (time - {crossing})")
        result = jax_ode.simulate_jax_ode(model, t_start=0.5, t_end=2, n_steps=6)

        # Intersect each elapsed interval with the pulse's support.
        start, end = sorted([crossing, crossing + 0.125 / slope])
        t = np.linspace(0.5, 2.0, 7)
        overlap = np.maximum(0, np.minimum(t, end) - max(start, 0.5))
        expected = (t**3 - 0.5**3) / 3 + 8 * overlap
        np.testing.assert_allclose(result["concentrations"][:, 0], expected, rtol=2e-6)


def test_coincident_conditional_keeps_one_sided_stage_times(tmp_path):
    # The conditional contributes one unit before t=1, the table one after.
    model = _pulse_model(tmp_path, "time", "if(time < 1, 1, 0)")
    result = jax_ode.simulate_jax_ode(model, t_end=2, n_steps=2)
    np.testing.assert_allclose(result["concentrations"][:, 0], [0, 1, 2], rtol=2e-6)
