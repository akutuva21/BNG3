"""Check host-side clock evaluation and traced rate evaluation against NumPy."""

import numpy as np
import pytest

from bionetgen import jax_ode

jax = pytest.importorskip("jax")


@pytest.mark.parametrize(
    "name,oracle",
    [
        ("sin", np.sin),
        ("cos", np.cos),
        ("tan", np.tan),
        ("asin", np.arcsin),
        ("acos", np.arccos),
        ("atan", np.arctan),
        ("asinh", np.arcsinh),
        ("acosh", np.arccosh),
        ("atanh", np.arctanh),
        ("sinh", np.sinh),
        ("cosh", np.cosh),
        ("tanh", np.tanh),
        ("sqrt", np.sqrt),
        ("log2", np.log2),
        ("log10", np.log10),
        ("ln", np.log),
        ("abs", np.abs),
        ("floor", np.floor),
        ("ceil", np.ceil),
    ],
)
def test_unary_domains_in_snapshot_and_traced_rates(name, oracle):
    values = np.array([-np.inf, -2, -1, -0.5, 0, 0.5, 1, 2, np.inf, np.nan])
    expr = {
        "kind": "builtin_call",
        "builtin": name,
        "arguments": [{"kind": "parameter_ref", "symbol": {"index": 0}}],
    }

    def rate(x):
        return jax_ode._eval_expr(expr, 0.0, [x], [], {}, {}, {}, x.dtype)

    with np.errstate(invalid="ignore", divide="ignore"):
        expected = oracle(values)
    traced = jax.jit(jax.vmap(rate))(jax.numpy.asarray(values))
    np.testing.assert_allclose(traced, expected, rtol=2e-6, equal_nan=True)
    snapshot = [
        jax_ode._eval_snapshot_expr_f64(expr, {0: float(x)}, {}) for x in values
    ]
    np.testing.assert_allclose(snapshot, expected, rtol=1e-14, equal_nan=True)
