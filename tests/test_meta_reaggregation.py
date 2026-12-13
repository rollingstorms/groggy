"""Public meta-node re-aggregation uses its retained source and one bulk write."""

import pytest

from groggy import Graph


def fixture(manual):
    graph = Graph(manual=manual)
    graph.add_nodes([{"x": 2, "y": 4}, {"x": 3, "y": 6}])
    graph.commit("source", "test")
    meta = graph.induced_subgraph([0, 1]).collapse(edge_strategy="drop_all")
    graph.commit("meta", "test")
    return graph, meta


@pytest.mark.parametrize("manual", [False, True])
def test_reaggregation_is_one_update_using_retained_values(manual):
    graph, meta = fixture(manual)
    graph.set_node_attr(0, "x", 100)
    graph.commit("changed source", "test")
    prior = graph.read_view()
    before = graph.current_state_id
    meta.re_aggregate({"x": "sum", "y": "count"})
    assert graph.current_state_id == before + int(not manual)
    assert graph.has_uncommitted_changes() is manual
    assert graph.get_node_attr(meta.id, "x") == 5
    assert graph.get_node_attr(meta.id, "y") == 2
    assert prior.node_attr(meta.id, "x") is None
    assert prior.node_attr(meta.id, "y") is None
    assert meta.expand().get_node_attribute(0, "x") == 2
    if manual:
        graph.commit("aggregate", "test")
    assert graph.current_state_id == before + 1


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("failure", ["reserved", "function"])
def test_bad_reaggregation_preserves_all_outputs_and_pending_work(manual, failure):
    graph, meta = fixture(manual)
    if manual:
        graph.set_node_attr(0, "keep", 8)
    before = graph.current_state_id
    functions = (
        {"x": "sum", "entity_type": "count"}
        if failure == "reserved"
        else {"x": "sum", "y": "unknown"}
    )
    with pytest.raises((ValueError, RuntimeError)):
        meta.re_aggregate(functions)
    assert graph.current_state_id == before
    assert graph.has_uncommitted_changes() is manual
    assert graph.get_node_attr(meta.id, "x") is None
    assert graph.get_node_attr(meta.id, "entity_type") == "meta"
    if manual:
        assert graph.get_node_attr(0, "keep") == 8


@pytest.mark.parametrize("manual", [False, True])
def test_empty_and_absent_reaggregation_outputs_are_nonmutating(manual):
    graph, meta = fixture(manual)
    before = graph.current_state_id
    meta.re_aggregate({})
    meta.re_aggregate({"absent": "count"})
    assert graph.current_state_id == before
    assert not graph.has_uncommitted_changes()
