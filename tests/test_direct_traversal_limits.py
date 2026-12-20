import pytest

from groggy import Graph


@pytest.mark.parametrize("name", ["bfs", "dfs"])
@pytest.mark.parametrize("directed", [False, True])
def test_direct_traversal_budgets_targets_and_inplace_values_share_native_rules(
    name, directed
):
    graph = Graph(directed=directed)
    nodes = graph.add_nodes(5)
    for target in nodes[1:]:
        graph.add_edge(nodes[0], target)
    head = graph.current_state_id
    for budget in [0, 1, 3, 99]:
        selected = getattr(graph, name)(nodes[0], max_nodes=budget)
        assert len(selected.node_ids) == min(budget, len(nodes))
        assert len(selected.edge_ids) == max(0, min(budget, len(nodes)) - 1)
    assert graph.current_state_id == head
    before = graph.read_view()
    selected = getattr(graph, name)(
        nodes[0], target=nodes[2], inplace=True, attr_name="out"
    )
    assert set(selected.node_ids) == set(nodes[:3])
    assert graph.current_state_id == head + 1
    for index, node in enumerate(nodes):
        expected = (min(index, 1) if name == "bfs" else index) if index < 3 else None
        assert graph.get_node_attr(node, "out") == expected
        assert before.node_attr(node, "out") is None


@pytest.mark.parametrize("name", ["bfs", "dfs"])
def test_empty_inplace_traversal_and_bad_options_do_not_publish(name):
    graph = Graph()
    nodes = graph.add_nodes(2)
    graph.add_edge(*nodes)
    head = graph.current_state_id
    selected = getattr(graph, name)(
        nodes[0], max_nodes=0, inplace=True, attr_name="out"
    )
    assert list(selected.node_ids) == []
    assert graph.current_state_id == head
    with pytest.raises((ValueError, RuntimeError)):
        getattr(graph, name)(nodes[0], target=999, inplace=True, attr_name="out")
    with pytest.raises((ValueError, OverflowError, TypeError)):
        getattr(graph, name)(nodes[0], max_nodes=-1)
    assert graph.current_state_id == head
    assert all(graph.get_node_attr(node, "out") is None for node in nodes)


def test_explicit_neighborhood_cap_rejects_instead_of_silently_ignoring_it():
    graph = Graph()
    nodes = graph.add_nodes(3)
    graph.add_edge(nodes[0], nodes[1])
    head = graph.current_state_id
    with pytest.raises(NotImplementedError, match="max_nodes"):
        graph.neighborhood(nodes[0], max_nodes=1)
    assert len(graph.neighborhood(nodes[0])) == 1
    assert graph.current_state_id == head
