"""The full algorithm-input factory shares snapshot ownership and refreshes on edits."""

import pytest

from groggy import Graph


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("directed", [False, True])
def test_full_scope_keeps_sparse_topology_values_and_old_reads(manual, directed):
    graph = Graph(manual=manual, directed=directed)
    graph.add_nodes([{"value": 7}, {}, {}, {}])
    graph.remove_node(2)
    graph.add_edges([(0, 1), (0, 1), (3, 3)])
    if manual:
        graph.commit("fixture", "test")
    head = graph.current_state_id
    scope = graph.to_subgraph()
    assert scope.pin_view().node_ids == [0, 1, 3]
    assert scope.pin_view().edge_ids == [0, 1, 2]
    assert scope.pin_view().edge_endpoints(2) == (3, 3)
    assert scope.nodes[0]["value"] == 7
    assert graph.current_state_id == head
    graph.set_node_attr(0, "value", 9)
    graph.set_edge_endpoints(0, 3, 1)
    fresh = graph.to_subgraph()
    assert fresh.nodes[0]["value"] == 9
    assert fresh.pin_view().edge_endpoints(0) == (3, 1)
    assert scope.nodes[0]["value"] == 7
    assert scope.pin_view().edge_endpoints(0) == (0, 1)


def test_full_scope_is_stale_for_writes_after_owner_mutation():
    graph = Graph()
    graph.add_nodes(2)
    scope = graph.to_subgraph()
    graph.set_node_attr(1, "other", 8)
    with pytest.raises(ValueError):
        scope.set_node_attrs({"value": {0: 9}})
    assert graph.get_node_attr(0, "value") is None
