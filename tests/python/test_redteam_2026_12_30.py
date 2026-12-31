"""Daily red-team regression tests (2026-12-30).

Every test compares BNG3 against an independent oracle (canonical BNG2.pl
rule validation and network generation, or exact closed-form kinetics).
"""

from __future__ import annotations

import pytest

import bionetgen._bionetgen_cpp as cpp

_CROSS_DIMENSION_TRANSPORT = """begin model
begin parameters
  kon 1
  kd 0.3
end parameters
begin compartments
  EC 3 10
  PM 2 2 EC
  CP 3 3 PM
end compartments
begin molecule types
  L(r)
  R(l)
end molecule types
begin seed species
  L(r)@EC 20
  R(l)@PM 5
end seed species
begin reaction rules
  L(r) + R(l) -> L(r!1).R(l!1) kon
  {rule}
end reaction rules
end model
"""


@pytest.mark.parametrize(
    "rule",
    [
        "@PM:R(l) -> @CP:R(l) kd",
        "@PM:L(r!1).R(l!1) -> @CP:L(r!1).R(l!1) kd MoveConnected",
        "@EC:L(r) <-> @PM:L(r) kd, kd",
    ],
)
def test_species_transport_between_unequal_dimensions_is_rejected(rule: str):
    # BNG2.pl (RxnRule.pm) aborts with "Reaction Rule attempts to transfer a
    # species between compartments of non-equal SpatialDimensions." and BNG3's
    # NFnext lowering rejects the same rule; network generation must not
    # silently drop the rule and produce a network without its reactions.
    model = cpp.parse_string(_CROSS_DIMENSION_TRANSPORT.replace("{rule}", rule))
    with pytest.raises(RuntimeError, match="non-equal SpatialDimensions"):
        cpp.generate_network(model)


@pytest.mark.parametrize(
    "rule",
    [
        # Molecule-level (suffix) transport is permitted by BNG2.pl.
        "R(l)@PM -> R(l)@CP kd",
        "L(r)@EC -> L(r)@PM kd",
    ],
)
def test_molecule_transport_across_dimensions_still_generates(rule: str):
    model = cpp.parse_string(_CROSS_DIMENSION_TRANSPORT.replace("{rule}", rule))
    net = cpp.generate_network(model)
    # BNG2.pl generates exactly these reaction counts for both rules.
    expected = {"R(l)@PM -> R(l)@CP kd": 2, "L(r)@EC -> L(r)@PM kd": 3}[rule]
    assert net.num_reactions == expected
