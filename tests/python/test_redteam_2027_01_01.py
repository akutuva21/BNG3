"""Regression tests for daily red-team pass 2027-01-01."""

from __future__ import annotations

import json
import math

import pytest

import bionetgen._bionetgen_cpp as cpp


def test_posterior_predictive_accumulates_isomorphic_duplicate_seed_species() -> None:
    """posterior_predictive must sum isomorphic duplicate seed species rather than overwriting."""
    bngl = """begin model
begin parameters
  X0 10.0
  Y0 20.0
  k 1.0
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b!1).B(a!1) X0
  B(a!1).A(b!1) Y0
end seed species
begin observables
  Molecules AB A(b!1).B(a!1)
end observables
begin reaction rules
  A(b!1).B(a!1) -> A(b) + B(a) k
end reaction rules
end model
"""
    model = cpp.parse_string(bngl)
    net = cpp.generate_network(model)
    raw = cpp.analysis.posterior_predictive(
        model,
        net,
        ["X0", "Y0", "k"],
        [[15.0, 25.0, 1.0]],
        [1.0],
        n_samples=4,
        t_end=1.0,
        n_steps=2,
        method="ode",
        observables=["AB"],
    )
    payload = json.loads(raw)
    assert payload["n_successful"] == 4
    assert payload["n_failed"] == 0
    mean = payload["observables"]["AB"]["mean"]
    assert mean[0] == pytest.approx(40.0, abs=1e-8)
    assert mean[-1] == pytest.approx(40.0 * math.exp(-1.0), rel=1e-5)
