"""Trajectory, constraint, restart and actual solver-route checks for sparse IDA."""

import numpy as np
import pytest

import bionetgen
from bionetgen import _bionetgen_cpp as cpp


def model(rules, event="", reaction="X() -> 0 k"):
    text = f"""
begin model
begin parameters
  k 0.4
end parameters
begin molecule types
  X()
  U()
  Z()
  W()
end molecule types
begin seed species
  X() 2
  U() 2
  Z() 4
  W() 8
end seed species
begin observables
  Molecules x X()
  Molecules u U()
  Molecules z Z()
  Molecules w W()
end observables
begin reaction rules
  {reaction}
end reaction rules
{event}
end model
"""
    return bionetgen.BioNetGenModel(cpp.parse_string(text), algebraic_rules=rules)


def run(m, **options):
    return m.simulate(t_end=1.0, n_steps=20, rtol=1e-9, atol=1e-12, **options)


def test_block_tracks_constraint_feedback_and_event_restart():
    # x'=-0.1*z, z=x^2. Reset x to 3 at .45. Algebraic feedback is live.
    event = """
begin bng3_events version 1
  event "reset"
    trigger: time >= 0.45
    initial_value: true
    persistent: true
    use_values_from_trigger_time: true
    assignment: x = 3
  end event
end bng3_events
"""

    def simulate(**options):
        return run(
            model([("z", "0.125*(z-x^2)")], event, "X() -> 0 0.1*z/x"), **options
        )

    dense = simulate()
    sparse = simulate(sparse=True)
    block = simulate(sparse=True, ida_constraint_preconditioner=True)
    assert dense.ida_constraint_stats["mode"] == "dense"
    assert sparse.ida_constraint_stats["mode"] in {"unpreconditioned", "dense_retry"}
    stats = block.ida_constraint_stats
    assert stats["mode"] == "constraint_block"
    assert stats["setups"] > 0 and stats["solves"] > 0
    assert stats["identity_setups"] == 0 and stats["analytic_jv_calls"] > 0
    expected = np.where(
        block.time < 0.45 - 1e-12,
        2 / (1 + 0.2 * block.time),
        3 / (1 + 0.3 * (block.time - 0.45)),
    )
    for result in (dense, sparse, block):
        np.testing.assert_allclose(result.observables["x"], expected, rtol=1e-7)
        np.testing.assert_allclose(result.observables["z"], expected**2, rtol=2e-7)
        np.testing.assert_allclose(
            result.observables["z"], result.observables["x"] ** 2, atol=1e-8
        )


def test_cross_coupled_targets_keep_original_solver():
    # Invertible but non-diagonal g_z; the cross derivative is initially zero.
    m = model([("z", "z-2*x+(w-8)^2/1000"), ("w", "w-4*x")])
    result = run(m, sparse=True, ida_constraint_preconditioner=True)
    stats = result.ida_constraint_stats
    assert stats["mode"] == "unpreconditioned" and stats["solves"] == 0
    x = 2 * np.exp(-0.4 * result.time)
    np.testing.assert_allclose(result.observables["w"], 4 * x, rtol=1e-6)
    np.testing.assert_allclose(
        result.observables["z"], 2 * x - (4 * x - 8) ** 2 / 1000, rtol=1e-6
    )


def test_tiny_relative_pivot_uses_identity_not_clipped_inverse():
    # Identical x,u dynamics keep z=4 consistent; g_z is numerically unusable.
    m = model([("z", "1e-17*(z-4)+(x-u)")], reaction="X() -> 0 k\n  U() -> 0 k")
    result = run(m, sparse=True, ida_constraint_preconditioner=True)
    stats = result.ida_constraint_stats
    assert stats["mode"] == "constraint_block"
    assert stats["identity_setups"] == stats["setups"] > 0
    np.testing.assert_allclose(
        result.observables["x"], 2 * np.exp(-0.4 * result.time), rtol=1e-7
    )
    np.testing.assert_allclose(result.observables["x"], result.observables["u"])
    np.testing.assert_allclose(result.observables["z"], 4, rtol=1e-7)


def test_invalid_option_and_inconsistent_constraint_fail_closed():
    m = model([("z", "z^2+1")])
    with pytest.raises(ValueError, match="sparse native IDA"):
        run(m, ida_constraint_preconditioner=True)
    with pytest.raises(RuntimeError, match="algebraic constraint"):
        run(m, sparse=True, ida_constraint_preconditioner=True)
