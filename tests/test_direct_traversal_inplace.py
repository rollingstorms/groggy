import pytest

from groggy import Graph


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", ["bfs", "dfs"])
def test_direct_inplace_values_match_captured_reference_and_keep_old_view(
    directed, name
):
    graph = Graph(directed=directed)
    nodes = graph.add_nodes(5)
    for u, v in [(0, 2), (0, 1), (1, 3), (2, 3), (0, 1), (1, 1)]:
        graph.add_edge(nodes[u], nodes[v])
    before = graph.read_view()
    rows = getattr(before, "bfs_distances" if name == "bfs" else "dfs_order")(nodes[0])
    state = graph.current_state_id
    getattr(graph, name)(nodes[0], inplace=True, attr_name="out")
    assert graph.current_state_id == state + 1
    assert [(node, graph.get_node_attr(node, "out")) for node, _ in rows] == rows
    assert all(before.node_attr(node, "out") is None for node in nodes)
    assert graph.get_node_attr(nodes[4], "out") is None


@pytest.mark.parametrize("name", ["bfs", "dfs"])
def test_direct_read_is_nonmutating_and_invalid_source_preserves_properties(name):
    graph = Graph()
    nodes = graph.add_nodes(3)
    graph.add_edge(nodes[0], nodes[1])
    state = graph.current_state_id
    getattr(graph, name)(nodes[0], max_depth=0)
    assert graph.current_state_id == state
    assert all(graph.get_node_attr(node, "out") is None for node in nodes)
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        getattr(graph, name)(999, inplace=True, attr_name="out")
    assert graph.current_state_id == state
    assert all(graph.get_node_attr(node, "out") is None for node in nodes)
