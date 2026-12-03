"""Loop inspection and execution exports retain the same isolated program."""

import json
from copy import deepcopy

import pytest

from groggy.builder.ir.graph import IRGraph
from groggy.builder.ir.nodes import LoopIRNode


@pytest.mark.parametrize("export", ["to_dict", "to_step", "graph_json"])
def test_loop_metadata_captures_inputs_and_isolates_each_export(export):
    body = [{"type": "alias", "source": "source", "target": "target"}]
    loop_vars = [["initial", "target"]]
    plan = {
        "instructions": [{"type": "load_value", "dst": 0, "var_name": "source"}],
        "slot_count": 1,
        "carried_slots": [[0, 0]],
    }
    expected_body = deepcopy(body)
    expected_vars = deepcopy(loop_vars)
    expected_plan = deepcopy(plan)
    node = LoopIRNode("loop", 2, body, loop_vars, plan)
    body[0]["source"] = "changed"
    loop_vars[0][0] = "changed"
    plan["instructions"][0]["var_name"] = "changed"
    plan["carried_slots"][0][0] = 99
    graph = IRGraph("metadata")
    graph.add_node(node)

    def read():
        if export == "graph_json":
            return graph.to_json()["nodes"][0]
        return getattr(node, export)()

    result = read()
    assert result["body"] == expected_body
    assert result["loop_vars"] == expected_vars
    assert result["batch_plan"] == expected_plan
    assert json.loads(json.dumps(result)) == result
    result["body"][0]["source"] = "export mutation"
    result["loop_vars"][0][0] = "export mutation"
    result["batch_plan"]["instructions"][0]["dst"] = 99
    result["batch_plan"]["carried_slots"][0][0] = 99
    assert read()["body"] == expected_body
    assert read()["loop_vars"] == expected_vars
    assert read()["batch_plan"] == expected_plan


@pytest.mark.parametrize(
    "plan", [None, {}, {"instructions": [{"type": "unsupported"}]}]
)
def test_loop_exports_preserve_absent_empty_and_invalid_plan_distinctions(plan):
    node = LoopIRNode("loop", 0, [], batch_plan=plan)
    for result in (node.to_dict(), node.to_step()):
        assert ("batch_plan" in result) == (plan is not None)
        if plan is not None:
            assert result["batch_plan"] == plan
        assert result["iterations"] == 0
