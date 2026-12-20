"""Numeric mask union delegates to checked native maximum in every builder mode."""

import pytest

from groggy import DurableGraph, Graph, Pipeline
from groggy.builder import AlgorithmBuilder


@pytest.mark.parametrize("use_ir", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("edges", [False, True])
def test_union_truth_table_composes_with_intersection_and_selected_scope(
    use_ir, optimize, atomic, edges
):
    graph = Graph(directed=True)
    graph.add_nodes(5)
    graph.add_edges([(0, 0), (0, 1), (0, 1), (1, 2), (2, 3)])
    for entity in range(5):
        setter = graph.set_edge_attr if edges else graph.set_node_attr
        setter(entity, "left", [0, 0, 1, 1, 1][entity])
        setter(entity, "right", [0, 1, 0, 1, 1][entity])
    before = graph.read_view()
    selected = (
        graph.subgraph_from_edges([0, 1, 2, 3])
        if edges
        else graph.induced_subgraph([0, 1, 2, 3])
    )
    builder = AlgorithmBuilder("mask union", use_ir=use_ir)
    load = builder.attr.load_edge if edges else builder.attr.load
    save = builder.attr.save_edge if edges else builder.attr.save
    left, right = load("left") > 0, load("right") > 0
    save("union", left | right)
    save("both", (left | right) & ~(left != right))
    selected.apply(builder.build(optimize=optimize, atomic=atomic), persist=True)
    getter = graph.get_edge_attr if edges else graph.get_node_attr
    frozen = before.edge_attr if edges else before.node_attr
    assert [getter(i, "union") for i in range(5)] == [0, 1, 1, 1, None]
    assert [getter(i, "both") for i in range(5)] == [0, 0, 0, 1, None]
    assert all(frozen(i, "union") is None for i in range(5))


@pytest.mark.parametrize("use_ir", [False, True])
def test_union_rejects_foreign_handles_and_scalars_without_recording_a_stage(use_ir):
    builder = AlgorithmBuilder("owner", use_ir=use_ir)
    left = builder.init_nodes(0)
    other = AlgorithmBuilder("other", use_ir=use_ir).init_nodes(1)
    before = list(builder.steps)
    with pytest.raises(ValueError, match="owned"):
        left | other
    with pytest.raises(TypeError):
        left | 1
    assert builder.steps == before


@pytest.mark.parametrize("optimize", [False, True])
def test_union_wrong_map_kind_rolls_back_atomic_prefix(optimize):
    graph = Graph()
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    head = graph.current_state_id
    builder = AlgorithmBuilder("wrong union domain")
    builder.attr.save("prefix", builder.init_nodes(7))
    builder.attr.save("invalid", builder.init_nodes(1) | builder.init_edges(0))
    with pytest.raises((ValueError, RuntimeError)):
        graph.view().apply(builder.build(atomic=True, optimize=optimize), persist=True)
    assert graph.current_state_id == head
    assert graph.get_node_attr(0, "prefix") is None


@pytest.mark.parametrize("optimize", [False, True])
def test_union_nested_loop_durable_recovery_uses_one_acceptance(tmp_path, optimize):
    graph = Graph()
    graph.add_nodes(2)
    builder = AlgorithmBuilder("durable union")
    with builder.iterate(2):
        values = builder.init_nodes(unique=True)
        builder.attr.save("mask", (values == 0) | (values == 1))
    store = DurableGraph.create_from_graph(tmp_path / "union.journal", graph)
    head = store.current_state_id
    Pipeline([builder.build(atomic=True, optimize=optimize)]).run_durable(store)
    assert store.current_state_id == head + 1
    store.close()
    recovered = DurableGraph.open(tmp_path / "union.journal")
    assert [recovered.get_node_attr(i, "mask") for i in range(2)] == [1, 1]
    recovered.close()
