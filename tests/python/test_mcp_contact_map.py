"""Contact map semantics for binding and state changes in the same complex."""

import bionetgen
from bionetgen.mcp.apps import build_contact_map_graph
from bionetgen.model import _cpp


def test_contact_map_merges_bond_context_and_keeps_state_direction():
    model = bionetgen.BioNetGenModel(_cpp.parse_string("""begin model
begin molecule types
  A(x,s~u~p)
  B(y)
end molecule types
begin seed species
  A(x,s~u) 10
  B(y) 5
end seed species
begin reaction rules
  bind: A(x) + B(y) -> A(x!1).B(y!1) 1
  modify: A(x!2,s~u).B(y!2) -> A(x!2,s~p).B(y!2) 2
end reaction rules
end model"""))
    graph = build_contact_map_graph(model)
    nodes = {node["id"]: node for node in graph["nodes"]}

    def path(node_id):
        node = nodes[node_id]
        if "parent" in node:
            return path(node["parent"]) + "." + node["label"]
        return node["label"]

    # The same bond occurs on both sides of modify. Its local number changes
    # between rules, but it has only one edge and one reference per rule.
    assert sorted(
        (edge["interactionType"], path(edge["from"]), path(edge["to"]), edge["ruleIds"])
        for edge in graph["edges"]
    ) == [
        ("binding", "A.x", "B.y", ["rule_0", "rule_1"]),
        ("state_change", "A.s.u", "A.s.p", ["rule_1"]),
    ]
