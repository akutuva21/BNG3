"""Check summaries of a recorded SSA path, not the SSA sampling distribution."""

import math
from collections import Counter

import numpy as np
import pytest

from bionetgen.mcp import dispatch_tool
from bionetgen.mcp.validation import parse_bngl_model

MODEL = """begin model
begin parameters
  k 1
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 10
  B() 4
end seed species
begin observables
  Molecules X A()
  Molecules Y B()
end observables
begin reaction rules
  A() -> C() k
  B() -> C() k
end reaction rules
end model
"""


def entropy(*columns):
    counts = Counter(map(tuple, np.column_stack(columns)))
    n = len(columns[0])
    return math.log2(n) - sum(v * math.log2(v) for v in counts.values()) / n


@pytest.mark.parametrize(("steps", "lag"), [(15, 1), (16, 2), (15, 16)])
def test_information_flow_matches_joint_entropy_identities(steps, lag):
    args = {"t_end": 2, "n_steps": steps, "seed": 42}
    out = dispatch_tool(
        "reaction_information_flow", {"code": MODEL, **args, "history_length": lag}
    )
    model, _ = parse_bngl_model(code=MODEL)
    path = model.simulate(method="ssa", **args).observables
    assert out["channels"] == ["X", "Y"]
    assert out["num_bins"] == steps + 1

    # Use integer thresholds for the three equal-width count bins.
    def bins(values):
        low, high = min(values), max(values)
        if low == high:
            return np.zeros_like(values)
        return np.minimum(2, (3 * (values - low)) // (high - low))

    channels = [bins(path["X"]), bins(path["Y"])]
    for i, x in enumerate(channels):
        for j, y in enumerate(channels):
            mi = entropy(x) + entropy(y) - entropy(x, y)
            assert out["mutual_information_bits"][i][j] == pytest.approx(mi)
            # TE = I(future Y; present X | present Y).
            te = 0.0
            if lag < len(y):
                a, b, c = y[lag:], x[:-lag], y[:-lag]
                te = entropy(a, c) + entropy(b, c) - entropy(c) - entropy(a, b, c)
            assert out["transfer_entropy_bits"][i][j] == pytest.approx(te)


@pytest.mark.parametrize("steps", [15, 16])
def test_even_and_odd_phase_locking_match_hilbert(steps):
    signal = pytest.importorskip("scipy.signal")
    args = {"t_end": 2, "n_steps": steps, "seed": 42}
    out = dispatch_tool("temporal_analysis", {"code": MODEL, **args})
    model, _ = parse_bngl_model(code=MODEL)
    path = model.simulate(method="ssa", **args).observables
    values = np.stack([path["X"], path["Y"]])
    analytic = signal.hilbert(values - values.mean(axis=1, keepdims=True))
    phases = np.exp(1j * np.angle(analytic))
    expected = np.abs(phases @ phases.conj().T) / (steps + 1)
    np.testing.assert_allclose(out["phase_locking_value"], expected, atol=1e-12)


def test_no_channels_have_empty_information_matrices():
    code = (
        MODEL[: MODEL.index("begin observables")]
        + MODEL[MODEL.index("begin reaction rules") :]
    )
    out = dispatch_tool("temporal_analysis", {"code": code, "n_steps": 3})
    assert out["channels"] == []
    assert out["mutual_information_bits"] == []
    assert out["transfer_entropy_bits"] == []
    assert out["phase_locking_value"] == []
