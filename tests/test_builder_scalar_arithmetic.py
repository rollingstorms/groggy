"""Builder optimization preserves native scalar domains, values and failures."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize(
    "durable,atomic", [(False, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize(
    "operation,left,right,expected",
    [
        ("add", 9007199254740993, 2, 9007199254740995),
        ("sub", 7, 2, 5),
        ("mul", 7, 2, 14),
        ("div", 7, 2, 3.5),
        ("add", (1 << 63) - 1, 1, float(1 << 63)),
        ("add", "first", "second", "firstsecond"),
    ],
)
def test_scalar_arithmetic_keeps_values_and_types_across_builder_modes(
    tmp_path, durable, atomic, optimize, use_ir, operation, left, right, expected
):
    graph = Graph()
    nodes = graph.add_nodes(2)
    builder = AlgorithmBuilder("scalar parity", use_ir=use_ir)
    scalar = getattr(builder.core, operation)(
        builder.constant(left), builder.constant(right)
    )
    column = builder.core.broadcast_scalar(scalar, builder.init_nodes(0))
    builder.attach_as("answer", column)
    algorithm = builder.build(optimize=optimize, atomic=atomic)
    if durable:
        path = tmp_path / "scalar.journal"
        store = DurableGraph.create_from_graph(path, graph)
        head = store.current_state_id
        before = store.read_view()
        result = Pipeline([algorithm]).run_durable(store)
        assert store.current_state_id == head + 1
        assert all(before.node_attr(node, "answer") is None for node in nodes)
        assert all(result.node_attr(node, "answer") == expected for node in nodes)
        store.close()
        reopened = DurableGraph.open(path)
        actual = reopened.get_node_attr(nodes[0], "answer")
        reopened.close()
    else:
        head = graph.current_state_id
        before = graph.read_view()
        graph.view().apply(algorithm, persist=True)
        assert graph.current_state_id == head + 1
        assert all(before.node_attr(node, "answer") is None for node in nodes)
        actual = graph.get_node_attr(nodes[0], "answer")
    assert actual == expected
    assert type(actual) is type(expected)


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "operation,left,right",
    [("add", True, True), ("mul", "text", 2), ("add", None, 1), ("div", 7, 0)],
)
def test_scalar_failures_are_not_replaced_with_python_constant_results(
    tmp_path, durable, optimize, operation, left, right
):
    graph = Graph()
    graph.add_node()
    builder = AlgorithmBuilder("invalid scalar")
    value = getattr(builder.core, operation)(
        builder.constant(left), builder.constant(right)
    )
    builder.attach_as(
        "answer", builder.core.broadcast_scalar(value, builder.init_nodes(0))
    )
    # Ordinary memory compilation exercises the optimizer; the outer pipeline
    # supplies atomic acceptance. Durable execution requires an atomic builder.
    # Both must reject in native arithmetic and preserve values/history.
    algorithm = builder.build(optimize=optimize, atomic=durable)
    if durable:
        path = tmp_path / "invalid.journal"
        store = DurableGraph.create_from_graph(path, graph)
        head = store.current_state_id
        before = path.read_bytes()
        with pytest.raises(RuntimeError, match="numeric|division by zero"):
            Pipeline([algorithm]).run_durable(store)
        assert store.current_state_id == head
        assert path.read_bytes() == before
        assert store.get_node_attr(0, "answer") is None
        store.close()
    else:
        head = graph.current_state_id
        with pytest.raises(RuntimeError, match="numeric|division by zero"):
            Pipeline([algorithm])(graph.view(), atomic=True)
        assert graph.current_state_id == head
        assert graph.get_node_attr(0, "answer") is None
