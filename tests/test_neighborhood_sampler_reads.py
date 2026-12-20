"""Graph neighborhood adapters retain native captured values and write authority."""

import pytest

from groggy import Graph


@pytest.mark.parametrize(
    "centers,radius", [([0], 0), ([0], 1), ([0], 2), ([0, 1], 1), ([0, 1], 2)]
)
def test_graph_neighborhood_routes_retain_values_after_owner_mutation(centers, radius):
    graph = Graph(directed=True)
    graph.add_nodes([{"score": 7}, {"score": 8}, {"score": 9}])
    graph.add_edges([(0, 1), (1, 2), (0, 1), (0, 0)])
    head = graph.current_state_id
    results = graph.neighborhood(centers, radius=radius)
    saved = [
        (item.node_ids.to_list(), item.edge_ids.to_list(), item["score"].to_list())
        for item in results
    ]
    assert graph.current_state_id == head
    graph.set_node_attr(0, "score", 99)
    graph.remove_node(1)
    assert [
        (item.node_ids.to_list(), item.edge_ids.to_list(), item["score"].to_list())
        for item in results
    ] == saved
    assert saved[0][2][0] == 7


def test_graph_neighborhood_keeps_explicit_scoped_writeback_and_old_reads():
    graph = Graph()
    graph.add_nodes([{"score": 7}, {"score": 8}])
    graph.add_edge(0, 1)
    result = graph.neighborhood([0], radius=1)[0]
    result.set_node_attrs({"score": {0: 11, 1: 12}})
    assert result["score"].to_list() == [7, 8]
    assert graph.get_node_attr(0, "score") == 11
    with pytest.raises((ValueError, RuntimeError)):
        result.set_node_attrs({"score": {0: 13}})


def test_graph_neighborhood_rejects_all_explicit_seeds_without_publication():
    graph = Graph()
    graph.add_nodes(2)
    graph.remove_node(1)
    head = graph.current_state_id
    for radius in [0, 1, 2]:
        for centers in [[1], [99], [0, 1], [0, 99]]:
            with pytest.raises((ValueError, RuntimeError)):
                graph.neighborhood(centers, radius=radius)
    assert graph.current_state_id == head
