"""Shared creation staging preserves working state, frozen views and recovery."""

import pytest

from groggy import Graph


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("directed", [False, True])
def test_row_creation_keeps_publication_mode_order_and_typed_archive_values(
    tmp_path, manual, directed
):
    graph = Graph(manual=manual, directed=directed)
    original = graph.add_node(score=1)
    if manual:
        graph.commit("base", "test")
    before = graph.read_view()
    head = graph.current_state_id
    graph.set_node_attr(original, "score", 99)
    nodes = graph.add_nodes(
        [{"labels": ["Z", "A"], "value": None}, {"value": 1.0000000000000002}]
    )
    assert nodes == [1, 2]
    edges = graph.add_edges(
        [
            (original, nodes[0], {"weight": 7}),
            (original, nodes[0], {"weight": 8}),
            (nodes[1], nodes[1], {"relationship_type": "SELF"}),
        ]
    )
    assert edges == [0, 1, 2]
    assert before.node_count() == 1
    assert before.node_attr(original, "score") == 1
    assert graph.current_state_id == head + (0 if manual else 3)
    assert graph.has_uncommitted_changes() is manual
    assert graph.get_node_attr(nodes[0], "labels") == ["A", "Z"]
    if manual:
        graph.commit("all pending work", "test")
    path = tmp_path / "rows.gga"
    graph.save_archive(path)
    restored = Graph.load_archive(path)
    assert restored.current_state_id == graph.current_state_id
    assert restored.get_node_attr(original, "score") == 99
    assert restored.get_node_attr(nodes[1], "value") == 1.0000000000000002
    assert restored.get_edge_attr(edges[1], "weight") == 8
    assert restored.get_edge_attr(edges[2], "relationship_type") == "SELF"


@pytest.mark.parametrize("manual", [False, True])
def test_rejected_rows_consume_no_ids_and_preserve_prior_work(manual):
    graph = Graph(manual=manual)
    a, b = graph.add_nodes(2)
    graph.set_node_attr(a, "pending", 42)
    head = graph.current_state_id
    for rows in [
        [{"valid": 7}, {"labels": ["same", "same"]}],
        [{"valid": 7}, {"entity_type": "meta"}],
        [{"valid": 7}, {"external_id": "reserved"}],
    ]:
        with pytest.raises((ValueError, RuntimeError)):
            graph.add_nodes(rows)
    for rows in [
        [(a, b, {"valid": 7}), (b, 999, {})],
        [(a, b, {"valid": 7}), (b, a, {"relationship_type": 7})],
    ]:
        with pytest.raises((ValueError, RuntimeError)):
            graph.add_edges(rows)
    assert graph.current_state_id == head
    assert graph.node_count() == 2
    assert graph.edge_count() == 0
    assert graph.get_node_attr(a, "pending") == 42
    assert graph.has_uncommitted_changes() is manual
    assert graph.add_nodes([{}]) == [2]
    assert graph.add_edges([(a, 2, {})]) == [0]
