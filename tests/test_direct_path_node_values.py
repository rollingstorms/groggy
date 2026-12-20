"""Explicit path columns come from one selected path and one atomic publication."""

import pytest

from groggy import Graph


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("output", ["order", "cumulative_weight"])
def test_path_columns_follow_selected_route_and_preserve_immutable_views(
    directed, output
):
    graph = Graph(directed=directed)
    nodes = graph.add_nodes(5)
    selected = [graph.add_edge(nodes[u], nodes[v]) for u, v in [(0, 3), (3, 1), (1, 2)]]
    graph.set_edge_attr(selected[0], "w", 2.0)
    graph.set_edge_attr(selected[1], "w", 5.0)
    graph.add_edge(nodes[0], nodes[3], w=9.0)
    graph.add_edge(nodes[0], nodes[2], w=20.0)
    graph.set_node_attr(nodes[4], "out", 99)
    before = graph.read_view()
    head = graph.current_state_id
    path = graph.shortest_path(
        nodes[0], nodes[2], "w", True, "out", inplace_output=output
    )
    expected = [0, 1, 2, 3] if output == "order" else [0.0, 2.0, 7.0, 8.0]
    route = [nodes[i] for i in (0, 3, 1, 2)]
    assert set(path.edge_ids) == set(selected)
    assert graph.current_state_id == head + 1
    assert [graph.get_node_attr(node, "out") for node in route] == expected
    assert [path.get_node_attribute(node, "out") for node in route] == expected
    assert all(before.node_attr(node, "out") is None for node in route)
    assert graph.get_node_attr(nodes[4], "out") == 99
    graph.set_edge_attr(selected[0], "w", 100.0)
    graph.set_node_attr(nodes[3], "out", -1)
    assert path.get_node_attribute(nodes[3], "out") == expected[1]
    assert path.get_edge_attribute(selected[0], "w") == 2.0


@pytest.mark.parametrize("output", ["order", "cumulative_weight"])
def test_path_columns_respect_hop_bound_defaults_and_zero_path(output):
    graph = Graph(directed=True)
    a, b, c = graph.add_nodes(3)
    graph.add_edge(a, b, w=1.0)
    graph.add_edge(b, c, w=1.0)
    direct = graph.add_edge(a, c, w=9.0)
    key = "path_order" if output == "order" else "path_cumulative_weight"
    path = graph.shortest_path(
        a, c, "w", inplace=True, inplace_output=output, max_path_length=1
    )
    assert list(path.edge_ids) == [direct]
    assert graph.get_node_attr(a, key) == 0
    assert graph.get_node_attr(c, key) == (1 if output == "order" else 9.0)
    assert graph.get_node_attr(b, key) is None
    head = graph.current_state_id
    graph.shortest_path(b, b, inplace=True, inplace_output=output, max_path_length=0)
    assert graph.current_state_id == head + 1
    assert graph.get_node_attr(b, key) == 0


@pytest.mark.parametrize("output", ["order", "cumulative_weight"])
def test_unreachable_read_and_rejected_path_columns_do_not_publish(output):
    graph = Graph()
    a, b, c = graph.add_nodes(3)
    edge = graph.add_edge(a, b, w=2.0)
    head = graph.current_state_id
    assert graph.shortest_path(a, c, inplace=True, inplace_output=output) is None
    graph.shortest_path(a, b, inplace_output=output)
    assert graph.current_state_id == head
    assert graph.get_node_attr(a, "path_order") is None
    assert graph.get_node_attr(a, "path_cumulative_weight") is None
    with pytest.raises(ValueError, match="inplace_output"):
        graph.shortest_path(a, b, inplace=True, inplace_output="distance")
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        graph.shortest_path(a, 999999, inplace=True, inplace_output=output)
    assert graph.current_state_id == head
    graph.set_edge_attr(edge, "w", -1.0)
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError), match="nonnegative"):
        graph.shortest_path(a, a, "w", inplace=True, inplace_output=output)
    assert graph.current_state_id == head


def test_cumulative_unit_weights_ignore_unselected_weight_properties():
    graph = Graph(directed=True)
    a, b, c = graph.add_nodes(3)
    graph.add_edge(a, b, w=100.0)
    graph.add_edge(b, c, w=200.0)
    graph.shortest_path(a, c, inplace=True, inplace_output="cumulative_weight")
    assert [
        graph.get_node_attr(node, "path_cumulative_weight") for node in (a, b, c)
    ] == [
        0.0,
        1.0,
        2.0,
    ]


@pytest.mark.parametrize("output", ["order", "cumulative_weight"])
def test_overflowing_search_cannot_overwrite_existing_path_values(output):
    graph = Graph(directed=True)
    a, b, c = graph.add_nodes(3)
    for source, target in [(a, b), (b, c)]:
        graph.add_edge(source, target, w=float.fromhex("0x1.fffffffffffffp+1023"))
    graph.set_node_attrs({"out": {a: 10, b: 20, c: 30}})
    head = graph.current_state_id
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        graph.shortest_path(
            a, c, "w", inplace=True, attr_name="out", inplace_output=output
        )
    assert graph.current_state_id == head
    assert [graph.get_node_attr(node, "out") for node in (a, b, c)] == [10, 20, 30]


def test_inplace_path_preserves_explicit_manual_publication_mode():
    graph = Graph(manual=True)
    a, b = graph.add_nodes(2)
    graph.add_edge(a, b)
    head = graph.current_state_id
    graph.shortest_path(a, b, inplace=True)
    assert graph.current_state_id == head
    assert [graph.get_node_attr(node, "path_order") for node in (a, b)] == [0, 1]
