"""Public edge builder methods use canonical typed native values and publication."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("persist", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize(
    "value", [9007199254740993, 1.0000000000000002, True, None, "edge", [1, 2]]
)
def test_edge_facade_preserves_selected_ids_types_and_old_views(
    use_ir, optimize, persist, atomic, value
):
    graph = Graph(directed=True)
    graph.add_nodes(3)
    graph.add_edges([(0, 1), (0, 1), (1, 1), (1, 2)])
    selected = graph.subgraph_from_edges([1, 2])
    before = graph.read_view()
    head = graph.current_state_id
    builder = AlgorithmBuilder("edge facade", use_ir=use_ir)
    values = builder.graph().edges(value)
    builder.attr.save_edge("answer", values)
    _, profile = selected.apply(
        builder.build(atomic=atomic, optimize=optimize),
        persist=persist,
        return_profile=True,
    )
    if not persist:
        assert profile["outputs"]["edge_attributes.answer"] == [(1, value), (2, value)]
    assert graph.current_state_id == head + int(persist)
    for edge in range(4):
        assert before.edge_attr(edge, "answer") is None
        actual = graph.get_edge_attr(edge, "answer")
        expected = value if persist and edge in [1, 2] else None
        assert actual == expected
        if persist and edge in [1, 2] and value is not None:
            assert type(actual) is type(value)


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_edge_facade_nested_loops_share_native_execution_and_durable_recovery(
    tmp_path, use_ir, optimize
):
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edges([(0, 1), (0, 0)])
    builder = AlgorithmBuilder("edge loops", use_ir=use_ir)
    with builder.iterate(2):
        with builder.iterate(2):
            values = builder.init_edges(9007199254740993)
            builder.attr.save_edge("answer", values + 2)
    path = tmp_path / "edge.journal"
    store = DurableGraph.create_from_graph(path, graph)
    head = store.current_state_id
    old = store.read_view()
    result = Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(
        store
    )
    assert store.current_state_id == head + 1
    assert old.edge_attr(0, "answer") is None
    assert result.edge_attr(0, "answer") == 9007199254740995
    store.close()
    reopened = DurableGraph.open(path)
    assert reopened.get_edge_attr(1, "answer") == 9007199254740995
    reopened.close()


def test_edge_save_rejects_foreign_handles_before_recording_steps():
    builder = AlgorithmBuilder("owner")
    other = AlgorithmBuilder("other")
    value = other.init_edges(1)
    with pytest.raises(ValueError, match="owned"):
        builder.attr.save_edge("answer", value)
    assert builder.steps == []


def test_edge_facade_wrong_value_kind_rolls_back_prior_atomic_node_write():
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    head = graph.current_state_id
    builder = AlgorithmBuilder("wrong kind")
    nodes = builder.init_nodes(9)
    builder.attr.save("prefix", nodes)
    builder.attr.save_edge("wrong", nodes)
    with pytest.raises((ValueError, RuntimeError)):
        graph.view().apply(builder.build(atomic=True), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "prefix") is None
    assert graph.get_edge_attr(0, "wrong") is None


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
def test_interleaved_edge_save_and_load_keep_statement_order(use_ir, optimize, atomic):
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1, weight=3)
    builder = AlgorithmBuilder("edge order", use_ir=use_ir)
    builder.attr.save_edge("weight", builder.graph().edges(7))
    loaded = builder.attr.load_edge("weight")
    builder.attr.save_edge("copy", loaded * 2)
    graph.view().apply(builder.build(atomic=atomic, optimize=optimize), persist=True)
    assert graph.get_edge_attr(0, "weight") == 7
    assert graph.get_edge_attr(0, "copy") == 14
