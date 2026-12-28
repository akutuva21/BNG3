"""Exercise model edits through the MCP dispatcher and reparse the result."""

import math

import pytest

from bionetgen.mcp import dispatch_tool
from bionetgen.mcp.validation import parse_bngl_model

CODE = """begin model
begin parameters
  decay: k 1
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 10
  B() 4
end seed species
begin observables
  Molecules Aobs A()
  Species\tBobs B()
end observables
begin reaction rules # edits
  decay: A() -> 0 k
  decayB: B() -> 0 k
end reaction rules
end model
"""


def edit(code, operations):
    result = dispatch_tool("edit_model", {"code": code, "operations": operations})
    model, _ = parse_bngl_model(code=result["code"])
    return result["applied_operations"], model


@pytest.mark.parametrize("action", ["remove_rule", "knockout_rule"])
@pytest.mark.parametrize("label", ["decay", "decay:"])
def test_rule_removal_is_scoped_to_rules_and_accepts_native_labels(action, label):
    count, model = edit(CODE, [{"action": action, "name": label}])
    assert count == 1
    assert [p.name for p in model.parameters] == ["k"]
    assert [r.label for r in model.reaction_rules] == ["decayB:"]
    obs = model.simulate(method="ode", t_end=1, n_steps=1).observables
    assert obs["Aobs"][-1] == pytest.approx(10)
    assert obs["Bobs"][-1] == pytest.approx(4 / math.e)


def test_remove_whole_continued_rule():
    code = CODE.replace("A() -> 0 k", "A() -> \\\n    0 k")
    count, model = edit(code, [{"action": "remove_rule", "name": "decay"}])
    assert count == 1
    assert [r.label for r in model.reaction_rules] == ["decayB:"]


def test_only_effective_removals_count():
    remove = {"action": "remove_observable", "name": "Bobs"}
    count, model = edit(
        CODE, [remove, remove, {"action": "remove_rule", "name": "absent"}]
    )
    assert [o.name for o in model.observables] == ["Aobs"]
    assert count == 1


def test_ordered_additions_and_updates_drive_the_edited_trajectory():
    operations = [
        {"action": "add_parameter", "name": "loss", "value": 1},
        {"action": "set_parameter", "name": "loss", "value": 0.5},
        {"action": "add_molecule_type", "definition": "C()"},
        {"action": "add_species", "species": "C()", "concentration": 1},
        {"action": "set_concentration", "species": "C()", "value": 12},
        {
            "action": "add_observable",
            "type": "Molecules",
            "name": "Cobs",
            "pattern": "C()",
        },
        {"action": "add_rule", "rule": "C() -> 0 loss"},
    ]
    count, model = edit(CODE, operations)
    assert count == len(operations)
    obs = model.simulate(method="ode", t_end=2, n_steps=1).observables
    assert obs["Cobs"] == pytest.approx([12, 12 / math.e])


def test_backslash_in_a_comment_does_not_consume_the_next_rule():
    code = CODE.replace("A() -> 0 k", "A() -> 0 k # comment \\")
    count, model = edit(code, [{"action": "remove_rule", "name": "decay"}])
    assert count == 1
    assert [r.label for r in model.reaction_rules] == ["decayB:"]
