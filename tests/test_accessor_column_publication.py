"""Column assignments share native bulk acceptance at every input size."""

import pytest

from groggy import Graph


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("domain", ["nodes", "edges"])
@pytest.mark.parametrize("count", [0, 1, 2, 10, 11])
def test_column_assignment_is_one_operation_and_keeps_prior_reads(
    manual, domain, count
):
    graph = Graph(manual=manual)
    graph.add_nodes(max(count, 1))
    if domain == "edges":
        graph.add_edges([(0, 0)] * count)
    if manual:
        graph.commit("initial", "test")
    prior = graph.read_view()
    head = graph.current_state_id
    values = [i + 0.125 for i in range(count)]
    if domain == "nodes" and count == 0:
        graph = Graph(manual=manual)
        prior = graph.read_view()
        head = graph.current_state_id
    accessor = getattr(graph, domain)
    ids = accessor.ids().to_list()
    accessor["value"] = values
    assert graph.current_state_id == head + int(not manual and count > 0)
    if manual:
        assert graph.has_uncommitted_changes() is (count > 0)
        if count:
            graph.commit("column", "test")
    current = graph.read_view()
    for i, value in zip(ids, values):
        reader = "node_attr" if domain == "nodes" else "edge_attr"
        assert getattr(current, reader)(i, "value") == value
        assert getattr(prior, reader)(i, "value") is None


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("domain", ["nodes", "edges"])
@pytest.mark.parametrize("count", [2, 11])
def test_bad_later_column_value_never_changes_an_earlier_row(manual, domain, count):
    graph = Graph(manual=manual)
    graph.add_nodes(count)
    if domain == "edges":
        graph.add_edges([(0, 0)] * count)
    if manual:
        graph.commit("initial", "test")
        graph.set_node_attr(0, "keep", 7)
    head = graph.current_state_id
    if domain == "nodes":
        name, values = "labels", [["Good"] for _ in range(count)]
        values[-1] = ["Duplicate", "Duplicate"]
    else:
        name, values = "relationship_type", ["Good"] * count
        values[-1] = 7
    with pytest.raises((ValueError, RuntimeError)):
        getattr(graph, domain)[name] = values
    assert graph.current_state_id == head
    reader = graph.get_node_attr if domain == "nodes" else graph.get_edge_attr
    for i in range(count):
        assert reader(i, name) is None
    assert graph.has_uncommitted_changes() is manual
    if manual:
        assert graph.get_node_attr(0, "keep") == 7
