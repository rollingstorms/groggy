import pytest

from groggy import Graph


@pytest.mark.parametrize("directed", [False, True])
def test_direct_path_hop_bound_is_keyword_only_and_preserves_captured_values(directed):
    graph = Graph(directed=directed)
    nodes = graph.add_nodes(5)
    edges = [
        graph.add_edge(nodes[u], nodes[v]) for u, v in [(0, 1), (1, 2), (0, 2), (2, 3)]
    ]
    for edge, cost in zip(edges, [0.0, 0.0, 5.0, 1.0]):
        graph.set_edge_attr(edge, "w", cost)
    head = graph.current_state_id
    assert graph.shortest_path(nodes[0], nodes[3], "w", max_path_length=1) is None
    path = graph.shortest_path(nodes[0], nodes[3], "w", max_path_length=2)
    assert set(path.node_ids) == {nodes[0], nodes[2], nodes[3]}
    assert set(path.edge_ids) == {edges[2], edges[3]}
    assert graph.current_state_id == head
    graph.set_edge_attr(edges[2], "w", 99.0)
    assert path.get_edge_attribute(edges[2], "w") == 5.0
    with pytest.raises((ValueError, OverflowError, TypeError)):
        graph.shortest_path(nodes[0], nodes[3], "w", max_path_length=-1)


def test_direct_path_zero_bound_and_validation_remain_read_only():
    graph = Graph()
    a, b, c = graph.add_nodes(3)
    edge = graph.add_edge(b, c, w=-1.0)
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError)):
        graph.shortest_path(a, a, "w", max_path_length=0)
    assert graph.current_state_id == head
    graph.remove_edge(edge)
    head = graph.current_state_id
    assert graph.shortest_path(a, b, "w", max_path_length=0) is None
    assert list(graph.shortest_path(a, a, "w", max_path_length=0).node_ids) == [a]
    assert graph.current_state_id == head


def test_direct_path_overflow_raises_without_publishing_a_change():
    graph = Graph(directed=True)
    a, b, c = graph.add_nodes(3)
    for source, target in [(a, b), (b, c)]:
        graph.add_edge(source, target, w=float.fromhex("0x1.fffffffffffffp+1023"))
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        graph.shortest_path(a, c, "w")
    assert graph.current_state_id == head
