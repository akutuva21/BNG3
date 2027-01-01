"""Exact pulse areas for step tables on affine simulation clocks."""

from pathlib import Path

import numpy as np
import pytest

import bionetgen
from bionetgen import jax_ode

pytest.importorskip("jax")


def _pulse_model(tmp_path: Path, counter: str):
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
  0 -> A() pulse() + time^2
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
        ("clock(1 - time, 4)", 0.25),
    ],
)
def test_function_counter_splits_steps_at_both_jumps(tmp_path, counter, area):
    # Rate 8 over a counter interval of width 1/8 gives area 1/|slope|.
    model = _pulse_model(tmp_path, counter)
    result = jax_ode.simulate_jax_ode(model, t_end=2, n_steps=2)
    t = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        result["concentrations"][:, 0], t**3 / 3 + [0, area, area], rtol=2e-6
    )
