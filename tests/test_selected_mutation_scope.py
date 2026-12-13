"""Scoped setters normalize supported inputs before native domain validation."""

import pytest

from groggy import Graph


def fixture(manual):
    graph = Graph(manual=manual)
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    live = graph.connected_view()
    graph.add_nodes(2)
    graph.add_edges([(0, 1), (2, 3)])
    graph.commit("fixture", "test")
    return graph, live


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("domain", ["nodes", "edges"])
@pytest.mark.parametrize("form", ["mapping", "column"])
@pytest.mark.parametrize("route", ["selection", "accessor"])
def test_selected_setter_accepts_supported_forms_once(manual, domain, form, route):
    graph, live = fixture(manual)
    selected = graph.induced_subgraph([0, 1])
    prior = graph.read_view()
    ids = [0, 1] if domain == "nodes" else [0]
    # Select just one parallel edge, rather than assuming node closure selects it.
    if domain == "edges":
        selected = graph.view().subgraph_from_edges([0])
    values = [id + 7 for id in ids]
    data = (
        dict(zip(ids, values))
        if form == "mapping"
        else {"nodes": ids, "values": values}
    )
    before = graph.current_state_id
    if route == "selection":
        getattr(selected, "set_node_attrs" if domain == "nodes" else "set_edge_attrs")(
            {"x": data}
        )
    else:
        getattr(live, domain).set_attrs({"x": data})
    assert graph.current_state_id == before + int(not manual)
    assert graph.has_uncommitted_changes() is manual
    read = graph.get_node_attr if domain == "nodes" else graph.get_edge_attr
    old_read = prior.node_attr if domain == "nodes" else prior.edge_attr
    for id, value in zip(ids, values):
        assert read(id, "x") == value
        assert old_read(id, "x") is None
    assert read(2 if domain == "nodes" else 1, "x") is None
    if manual:
        graph.commit("selected write", "test")
        assert graph.current_state_id == before + 1


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("domain", ["nodes", "edges"])
@pytest.mark.parametrize("form", ["mapping", "column"])
@pytest.mark.parametrize("route", ["selection", "accessor"])
def test_outside_assignment_never_accepts_a_selected_prefix(
    manual, domain, form, route
):
    graph, live = fixture(manual)
    selected = (
        graph.induced_subgraph([0, 1])
        if domain == "nodes"
        else graph.view().subgraph_from_edges([0])
    )
    ids = [0, 2] if domain == "nodes" else [0, 1]
    data = (
        dict(zip(ids, [7, 9]))
        if form == "mapping"
        else {"nodes": ids, "values": [7, 9]}
    )
    before = graph.current_state_id
    with pytest.raises(ValueError, match="outside.*selection"):
        if route == "selection":
            getattr(
                selected, "set_node_attrs" if domain == "nodes" else "set_edge_attrs"
            )({"x": data})
        else:
            getattr(live, domain).set_attrs({"x": data})
    assert graph.current_state_id == before
    assert not graph.has_uncommitted_changes()
    read = graph.get_node_attr if domain == "nodes" else graph.get_edge_attr
    assert all(read(id, "x") is None for id in ids)


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("domain", ["nodes", "edges"])
@pytest.mark.parametrize("form", ["mapping", "column"])
def test_source_is_rechecked_after_python_id_conversion(manual, domain, form):
    graph, _ = fixture(manual)
    selected = graph.induced_subgraph([0, 1])
    before = graph.current_state_id

    class ChangingId:
        def __index__(self):
            graph.set_node_attr(2, "callback", 1)
            return 0

    id = ChangingId()
    data = {id: 7} if form == "mapping" else {"nodes": [id], "values": [7]}
    with pytest.raises(ValueError):
        getattr(selected, "set_node_attrs" if domain == "nodes" else "set_edge_attrs")(
            {"x": data}
        )
    # The caller's conversion is a separate explicit write, not something the
    # rejected selection update can roll back. Only that write may remain.
    assert graph.current_state_id == before + int(not manual)
    assert graph.get_node_attr(2, "callback") == 1
    read = graph.get_node_attr if domain == "nodes" else graph.get_edge_attr
    assert read(0, "x") is None
    assert graph.has_uncommitted_changes() is manual
