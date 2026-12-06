"""Source-mask path builders share native checked BFS/Dijkstra and publication."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("directed", [False, True])
def test_nearest_source_paths_preserve_selected_ids_weights_and_unreachable_absence(
    use_ir, optimize, atomic, weighted, directed
):
    graph = Graph(directed=directed)
    graph.add_nodes(9)
    for node in range(9):
        graph.set_node_attr(node, "source", int(node in [0, 6]))
    graph.add_edges([(0, 2), (0, 2), (2, 4), (6, 4), (4, 4), (2, 7)])
    for edge, weight in enumerate([8.0, 0.5, 2.0, 9.0, 0.0, 1.0]):
        graph.set_edge_attr(edge, "weight", weight)
    selected = graph.induced_subgraph([0, 2, 4, 6, 8])
    before = graph.read_view()
    builder = AlgorithmBuilder("multi-source paths", use_ir=use_ir)
    mask = builder.attr.load("source") == 1
    weights = builder.attr.load_edge("weight") if weighted else None
    result = builder.graph_ops.shortest_paths(mask, weights)
    builder.attr.save("distance", result)
    selected.apply(builder.build(atomic=atomic, optimize=optimize), persist=True)
    expected = [0.0, 0.5, 2.5, 0.0] if weighted else [0, 1, 1, 0]
    actual = [graph.get_node_attr(n, "distance") for n in [0, 2, 4, 6]]
    assert actual == expected
    assert all(type(value) is (float if weighted else int) for value in actual)
    assert graph.get_node_attr(7, "distance") is None
    assert graph.get_node_attr(8, "distance") is None
    assert all(before.node_attr(n, "distance") is None for n in [0, 2, 4, 6])


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("invalid", ["mask", "weight", "weight_kind", "mask_kind"])
def test_invalid_source_or_weight_rejects_and_rolls_back_prefix(optimize, invalid):
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    builder = AlgorithmBuilder("invalid paths")
    builder.attr.save("prefix", builder.init_nodes(7))
    mask = (
        builder.constant(1)
        if invalid == "mask_kind"
        else builder.init_nodes(2 if invalid == "mask" else 1)
    )
    weights = None
    if invalid == "weight":
        weights = builder.init_edges(-1)
    elif invalid == "weight_kind":
        weights = builder.init_nodes(1)
    builder.attr.save("distance", builder.graph_ops.shortest_paths(mask, weights))
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError)):
        graph.view().apply(builder.build(atomic=True, optimize=optimize), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "prefix") is None


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_multi_source_paths_nested_loops_durable_recovery(tmp_path, use_ir, optimize):
    graph = Graph(directed=True)
    graph.add_nodes(3)
    graph.add_edges([(0, 1), (1, 2)])
    builder = AlgorithmBuilder("durable paths", use_ir=use_ir)
    with builder.iterate(2):
        ids = builder.init_nodes(unique=True)
        sources = builder.var("sources", (ids == 0) | (ids == 2))
        weights = builder.var("weights", builder.init_edges(0.5))
        builder.attr.save(
            "distance", builder.graph_ops.shortest_paths(sources, weights)
        )
    store = DurableGraph.create_from_graph(tmp_path / "paths.journal", graph)
    head = store.current_state_id
    Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(tmp_path / "paths.journal")
    assert [reopened.get_node_attr(n, "distance") for n in range(3)] == [0.0, 0.5, 0.0]
    reopened.close()


def test_path_input_ownership_rejects_before_recording_stage():
    builder = AlgorithmBuilder("owner")
    mask = builder.init_nodes(1)
    other = AlgorithmBuilder("foreign").init_nodes(1)
    before = list(builder.steps)
    for source, weights in [
        (None, None),
        (1, None),
        (other, None),
        (mask, other),
        (mask, 1),
    ]:
        with pytest.raises(ValueError, match="owned"):
            builder.graph_ops.shortest_paths(source, weights)
    assert builder.steps == before


def test_empty_source_mask_produces_no_distances_or_mutation():
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    builder = AlgorithmBuilder("empty sources")
    builder.attr.save(
        "distance", builder.graph_ops.shortest_paths(builder.init_nodes(0))
    )
    head = graph.current_state_id
    graph.view().apply(builder.build(atomic=True), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "distance") is None


def test_transient_weighted_distances_are_owned_outputs_without_publication():
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    builder = AlgorithmBuilder("transient paths")
    mask = builder.init_nodes(unique=True) == 0
    builder.attr.save(
        "distance", builder.graph_ops.shortest_paths(mask, builder.init_edges(0.25))
    )
    head = graph.current_state_id
    _, profile = graph.view().apply(builder.build(), persist=False, return_profile=True)
    assert profile["outputs"]["node_attributes.distance"] == [(0, 0.0), (1, 0.25)]
    assert graph.current_state_id == head
    assert graph.get_node_attr(1, "distance") is None
