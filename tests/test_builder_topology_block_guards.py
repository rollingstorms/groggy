"""Standalone facades cannot silently escape message-pass execution blocks."""

import pytest

from groggy import Graph
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("operation", ["union", "neighbors", "components", "paths"])
def test_standalone_facades_reject_before_recording_inside_message_blocks(operation):
    builder = AlgorithmBuilder("block guard")
    values = builder.init_nodes(1)
    mask = values == 1
    with builder.message_pass(target=values) as messages:
        before_steps = list(builder.steps)
        before_ir = builder.ir_graph.to_json()
        before_counter = builder._var_counter
        with pytest.raises(RuntimeError, match="not supported inside message-pass"):
            if operation == "union":
                mask | mask
            elif operation == "neighbors":
                builder.graph_ops.neighbors(values)
            elif operation == "components":
                builder.graph_ops.connected_components()
            else:
                builder.graph_ops.shortest_paths(mask)
        assert builder.steps == before_steps
        assert builder.ir_graph.to_json() == before_ir
        assert builder._var_counter == before_counter
        messages.apply(values)
    builder.attr.save("answer", values)
    graph = Graph()
    graph.add_nodes(2)
    with pytest.warns(UserWarning, match="redefines variable"):
        graph.view().apply(builder.build(atomic=True), persist=True)
    assert [graph.get_node_attr(i, "answer") for i in range(2)] == [1, 1]
