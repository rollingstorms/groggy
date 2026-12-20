"""Component labels share canonical kernels and ordering across builder backends."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("mode", ["undirected", "weak", "strong"])
def test_component_labels_respect_selected_instances_isolates_and_canonical_order(
    use_ir, optimize, atomic, directed, mode
):
    graph = Graph(directed=directed)
    graph.add_nodes(9)
    graph.add_edges([(0, 2), (2, 0), (2, 4), (4, 4), (0, 2), (4, 6), (6, 8)])
    graph.remove_nodes([1, 3, 5, 7])
    # Internal edges only; the remaining selected isolate is not dropped.
    selected = graph.induced_subgraph([0, 2, 4, 8])
    before = graph.read_view()
    builder = AlgorithmBuilder("component labels", use_ir=use_ir)
    labels = builder.graph_ops.connected_components(mode=mode)
    builder.attr.save("component", labels)
    selected.apply(builder.build(atomic=atomic, optimize=optimize), persist=True)
    expected = [0, 0, 1, 2] if directed and mode == "strong" else [0, 0, 0, 1]
    assert [graph.get_node_attr(i, "component") for i in [0, 2, 4, 8]] == expected
    assert graph.get_node_attr(6, "component") is None
    assert all(before.node_attr(i, "component") is None for i in [0, 2, 4, 8])


@pytest.mark.parametrize("mode", ["undirected", "weak", "strong"])
def test_component_labels_empty_and_transient_runs_publish_nothing(mode):
    graph = Graph()
    builder = AlgorithmBuilder("empty components")
    builder.attr.save("component", builder.graph_ops.connected_components(mode=mode))
    head = graph.current_state_id
    graph.view().apply(builder.build(atomic=True), persist=True)
    assert graph.current_state_id == head
    graph.add_nodes(2)
    head = graph.current_state_id
    _, profile = graph.view().apply(builder.build(), persist=False, return_profile=True)
    assert profile["outputs"]["node_attributes.component"] == [(0, 0), (1, 1)]
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "component") is None


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_component_labels_nested_loops_durable_recovery(tmp_path, use_ir, optimize):
    graph = Graph(directed=True)
    graph.add_nodes(4)
    graph.add_edges([(0, 1), (1, 0), (1, 2)])
    builder = AlgorithmBuilder("durable components", use_ir=use_ir)
    with builder.iterate(2):
        with builder.iterate(2):
            builder.attr.save(
                "component", builder.graph_ops.connected_components(mode="strong")
            )
    store = DurableGraph.create_from_graph(tmp_path / "components.journal", graph)
    head = store.current_state_id
    Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(tmp_path / "components.journal")
    assert [reopened.get_node_attr(i, "component") for i in range(4)] == [0, 0, 1, 2]
    reopened.close()


def test_component_labels_invalid_mode_fails_before_recording_stage():
    builder = AlgorithmBuilder("bad mode")
    for mode in [None, "sideways", 1]:
        with pytest.raises(ValueError, match="mode"):
            builder.graph_ops.connected_components(mode=mode)
    assert builder.steps == []
