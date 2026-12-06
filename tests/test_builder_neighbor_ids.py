"""Neighbor-ID builder columns use canonical selected topology in native code."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("direction", ["out", "in", "undirected"])
def test_neighbors_preserve_ids_directions_parallel_edges_and_frozen_scope(
    use_ir, optimize, atomic, directed, direction
):
    graph = Graph(directed=directed)
    graph.add_nodes(7)
    graph.add_edges([(0, 2), (0, 2), (2, 2), (4, 0), (2, 6)])
    graph.remove_nodes([1, 3, 5])
    selected = graph.subgraph_from_edges([0, 1, 2, 3])
    before = graph.read_view()
    builder = AlgorithmBuilder("neighbor IDs", use_ir=use_ir)
    nodes = builder.init_nodes(None)
    builder.attr.save(
        "neighbors", builder.graph_ops.neighbors(nodes, direction=direction)
    )
    builder.attr.save(
        "unique", builder.graph_ops.neighbors(nodes, direction=direction, unique=True)
    )
    selected.apply(builder.build(atomic=atomic, optimize=optimize), persist=True)
    if not directed or direction == "undirected":
        expected = {0: [2, 2, 4], 2: [0, 0, 2], 4: [0]}
    elif direction == "out":
        expected = {0: [2, 2], 2: [2], 4: [0]}
    else:
        expected = {0: [4], 2: [0, 0, 2], 4: []}
    for node, neighbors in expected.items():
        assert graph.get_node_attr(node, "neighbors") == neighbors
        assert graph.get_node_attr(node, "unique") == sorted(set(neighbors))
        assert before.node_attr(node, "neighbors") is None
    assert graph.get_node_attr(6, "neighbors") is None


@pytest.mark.parametrize("use_ir", [False, True])
def test_neighbors_reject_bad_controls_and_foreign_handles_before_plan_changes(use_ir):
    builder = AlgorithmBuilder("validation", use_ir=use_ir)
    nodes = builder.init_nodes(0)
    other = AlgorithmBuilder("foreign").init_nodes(0)
    before = list(builder.steps)
    for source in [other, 1, None]:
        with pytest.raises(ValueError, match="owned"):
            builder.graph_ops.neighbors(source)
    with pytest.raises(ValueError, match="direction"):
        builder.graph_ops.neighbors(nodes, direction="sideways")
    with pytest.raises(TypeError, match="boolean"):
        builder.graph_ops.neighbors(nodes, unique=1)
    assert builder.steps == before


@pytest.mark.parametrize("optimize", [False, True])
def test_neighbors_wrong_kind_fails_atomically_and_empty_selection_is_valid(optimize):
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    head = graph.current_state_id
    builder = AlgorithmBuilder("wrong kind")
    builder.attr.save("prefix", builder.init_nodes(9))
    builder.attr.save("bad", builder.graph_ops.neighbors(builder.init_edges(0)))
    with pytest.raises((ValueError, RuntimeError), match="node map or column"):
        graph.view().apply(builder.build(atomic=True, optimize=optimize), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "prefix") is None
    empty = AlgorithmBuilder("empty")
    empty.attr.save("neighbors", empty.graph_ops.neighbors(empty.init_nodes(0)))
    graph.induced_subgraph([]).apply(empty.build(optimize=optimize), persist=True)
    assert graph.current_state_id == head


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_neighbors_loop_aliases_and_durable_recovery(tmp_path, use_ir, optimize):
    graph = Graph()
    graph.add_nodes(3)
    graph.add_edges([(0, 2), (0, 2), (2, 2)])
    builder = AlgorithmBuilder("durable neighbors", use_ir=use_ir)
    with builder.iterate(2):
        nodes = builder.var("rows", builder.init_nodes(0))
        builder.attr.save("neighbors", builder.graph_ops.neighbors(nodes))
    store = DurableGraph.create_from_graph(tmp_path / "neighbors.journal", graph)
    head = store.current_state_id
    Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(tmp_path / "neighbors.journal")
    assert reopened.get_node_attr(0, "neighbors") == [2, 2]
    assert reopened.get_node_attr(1, "neighbors") == []
    assert reopened.get_node_attr(2, "neighbors") == [0, 0, 2]
    reopened.close()


def test_transient_neighbor_lists_are_owned_outputs_without_publication():
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edges([(0, 1), (0, 1)])
    builder = AlgorithmBuilder("transient neighbors")
    builder.attr.save("neighbors", builder.graph_ops.neighbors(builder.init_nodes(0)))
    head = graph.current_state_id
    _, profile = graph.view().apply(builder.build(), persist=False, return_profile=True)
    assert profile["outputs"]["node_attributes.neighbors"] == [(0, [1, 1]), (1, [0, 0])]
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "neighbors") is None
