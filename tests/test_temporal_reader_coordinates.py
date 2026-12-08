"""Retained index coordinates and explicit graph state reads share lineage rules."""

import pytest

from groggy import Graph


def branched_history():
    graph = Graph()
    graph.add_nodes(4)
    edge = graph.add_edge(0, 1)
    graph.set_node_attr(0, "value", "base")
    graph.set_edge_attr(edge, "weight", 1)
    base = graph.current_state_id
    graph.create_branch("side")
    graph.set_node_attr(0, "value", "main")
    main = graph.current_state_id
    graph.checkout_branch("side")
    graph.add_edge(0, 2)
    graph.set_node_attr(0, "value", "side")
    graph.set_edge_attr(edge, "weight", 9)
    side = graph.current_state_id
    graph.checkout_branch("main")
    return graph, graph.build_temporal_index(), base, main, side, edge


def test_explicit_graph_neighbor_state_uses_the_requested_branch():
    graph, index, base, main, side, edge = branched_history()
    assert sorted(graph.neighbors_at_commit([0], side)[0]) == [1, 2]
    assert sorted(graph.neighbors_at_commit([0], main)[0]) == [1]
    assert sorted(graph.neighbors_in_window(0, base, side)) == [1, 2]
    values = [
        value.value if value is not None else None
        for _, value in graph.node_attr_history(0, "value", base, side)
    ]
    assert "side" in values and "main" not in values
    assert graph.current_state_id == main


STATE_READS = [
    lambda i, state: i.node_exists_at(0, state),
    lambda i, state: i.edge_exists_at(0, state),
    lambda i, state: i.nodes_at_commit(state),
    lambda i, state: i.edges_at_commit(state),
    lambda i, state: i.neighbors_at_commit(0, state),
    lambda i, state: i.neighbors_bulk_at_commit([0, 999], state),
    lambda i, state: i.node_attr_at_commit(0, "value", state),
    lambda i, state: i.edge_attr_at_commit(0, "weight", state),
    lambda i, state: i.nodes_changed_in_commit(state),
    lambda i, state: i.edges_changed_in_commit(state),
]


@pytest.mark.parametrize("read", STATE_READS)
@pytest.mark.parametrize("coordinate", ["sibling", "missing", "later"])
def test_captured_index_rejects_states_outside_its_lineage(read, coordinate):
    graph, index, base, main, side, edge = branched_history()
    graph.set_node_attr(0, "value", "later")
    state = {"sibling": side, "missing": 999999, "later": graph.current_state_id}[
        coordinate
    ]
    with pytest.raises(ValueError, match="lineage"):
        read(index, state)
    assert index.node_attr_at_commit(0, "value", main).value == "main"


RANGE_READS = [
    lambda i, start, end: i.neighbors_in_window(0, start, end),
    lambda i, start, end: i.node_attr_history(0, "value", start, end),
    lambda i, start, end: i.edge_attr_history(0, "weight", start, end),
]


@pytest.mark.parametrize("read", RANGE_READS)
@pytest.mark.parametrize(
    "coordinate", ["sibling_start", "sibling_end", "missing", "reversed"]
)
def test_captured_index_rejects_invalid_inclusive_ranges(read, coordinate):
    graph, index, base, main, side, edge = branched_history()
    start, end = {
        "sibling_start": (side, side),
        "sibling_end": (base, side),
        "missing": (base, 999999),
        "reversed": (main, base),
    }[coordinate]
    with pytest.raises(ValueError):
        read(index, start, end)


@pytest.mark.parametrize(
    "read",
    [
        lambda g, start, end: g.neighbors_in_window(0, start, end),
        lambda g, start, end: g.node_attr_history(0, "value", start, end),
    ],
)
def test_graph_ranges_reject_cross_branch_endpoints_and_reversed_bounds(read):
    graph, index, base, main, side, edge = branched_history()
    for start, end in [(main, side), (side, main), (base, 999999)]:
        with pytest.raises(ValueError):
            read(graph, start, end)


def test_empty_root_and_absent_entities_remain_valid_queries():
    graph, index, base, main, side, edge = branched_history()
    assert index.nodes_at_commit(0) == []
    assert index.edges_at_commit(0) == []
    assert index.node_exists_at(999, main) is False
    assert index.edge_exists_at(999, main) is False
    assert index.neighbors_at_commit(999, main) == []
    assert index.neighbors_bulk_at_commit([999], main) == {999: []}
    assert index.node_attr_at_commit(999, "value", main) is None
    assert index.edge_attr_at_commit(999, "weight", main) is None
    assert index.node_attr_history(999, "value", 0, main) == []
    assert index.edge_attr_history(999, "weight", 0, main) == []
    assert index.neighbors_in_window(999, 0, main) == []
    assert sorted(graph.neighbors_at_commit([0], 0)[0]) == []


def test_recorded_timestamp_window_rejects_reversed_bounds():
    graph, index, base, main, side, edge = branched_history()
    with pytest.raises(ValueError, match="start.*end"):
        index.commits_in_time_range(10, 1)


def test_captured_index_retains_valid_reads_after_owner_drop():
    from concurrent.futures import ThreadPoolExecutor

    graph, index, base, main, side, edge = branched_history()
    del graph
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(index.neighbors_at_commit, 0, main).result() == [1]
        assert executor.submit(index.node_exists_at, 0, base).result() is True
    assert index.node_attr_at_commit(0, "value", main).value == "main"
