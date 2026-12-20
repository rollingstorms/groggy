"""Interop marshalling uses a recording sink; graph analysis uses Groggy only."""

import sys
import types

import pytest

from groggy import Graph, networkx_compat


class EdgeRows(dict):
    def __init__(self, directed):
        super().__init__()
        self.directed = directed

    def __getitem__(self, key):
        if not self.directed and key[0] > key[1]:
            key = (key[1], key[0]) + key[2:]
        return super().__getitem__(key)


class RecordingGraph:
    def __init__(self, directed, multi):
        self.directed = directed
        self.multi = multi
        self.nodes = {}
        self.edges = EdgeRows(directed)
        self.graph = {}

    def add_node(self, node):
        self.nodes.setdefault(node, {})

    def add_edge(self, source, target):
        if not self.directed and source > target:
            source, target = target, source
        pair = (source, target)
        if self.multi:
            key = sum(row[:2] == pair for row in self.edges)
            self.edges[pair + (key,)] = {}
            return key
        self.edges[pair] = {}
        return None


@pytest.fixture
def sink(monkeypatch):
    module = types.ModuleType("networkx")
    created = []
    for name, directed, multi in [
        ("Graph", False, False),
        ("DiGraph", True, False),
        ("MultiGraph", False, True),
        ("MultiDiGraph", True, True),
    ]:

        def factory(directed=directed, multi=multi):
            graph = RecordingGraph(directed, multi)
            created.append(graph)
            return graph

        setattr(module, name, factory)
    monkeypatch.setitem(sys.modules, "networkx", module)
    return created


def fixture(directed):
    graph = Graph(directed=directed)
    graph.add_nodes(3)
    graph.add_edge(0, 1)
    graph.set_node_attr(0, "custom_number", 9007199254740993)
    graph.set_node_attr(0, "node_for_adding", "reserved")
    graph.set_node_attr(0, "nullable", None)
    graph.set_edge_attr(0, "custom_weight", 1.0000000000000002)
    for name in ["key", "u_of_edge", "v_of_edge"]:
        graph.set_edge_attr(0, name, "reserved")
    return graph


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("route", ["native", "function", "selection"])
def test_exports_preserve_direction_arbitrary_scalar_attributes_and_isolates(
    sink, directed, route
):
    graph = fixture(directed)
    source = graph.induced_subgraph(graph.node_ids) if route == "selection" else graph
    before = graph.current_state_id
    output = (
        networkx_compat.to_networkx(source)
        if route == "function"
        else source.to_networkx()
    )
    assert output.directed is directed
    assert output.multi is False
    assert sorted(output.nodes) == [0, 1, 2]
    assert output.nodes[0]["custom_number"] == 9007199254740993
    assert output.nodes[0]["node_for_adding"] == "reserved"
    assert output.nodes[0]["nullable"] is None
    assert output.edges[(0, 1)]["custom_weight"] == 1.0000000000000002
    assert all(
        output.edges[(0, 1)][name] == "reserved"
        for name in ["key", "u_of_edge", "v_of_edge"]
    )
    assert graph.current_state_id == before


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("override", [None, False, True])
def test_parallel_edge_instances_choose_multigraph_without_collapsing_facts(
    sink, directed, override
):
    graph = fixture(directed)
    edge = graph.add_edge(0, 1)
    graph.set_edge_attr(edge, "which", "second")
    graph.set_edge_attr(0, "which", "first")
    output = networkx_compat.to_networkx(graph, directed=override)
    assert output.directed is (directed if override is None else override)
    assert output.multi is True
    assert len(output.edges) == 2
    assert [attrs["which"] for attrs in output.edges.values()] == ["first", "second"]
    assert output.edges[(0, 1, 0)]["key"] == "reserved"


def test_explicit_direction_override_detects_reciprocal_edges_that_would_collapse(sink):
    graph = Graph(directed=True)
    graph.add_nodes(2)
    graph.add_edge(0, 1)
    graph.add_edge(1, 0)
    assert graph.to_networkx().multi is False
    output = graph.to_networkx(directed=False)
    assert output.multi is True
    assert len(output.edges) == 2


@pytest.mark.parametrize("route", ["native", "function", "selection"])
def test_include_attributes_and_prefixes_use_the_same_native_options(sink, route):
    graph = fixture(True)
    source = graph.induced_subgraph(graph.node_ids) if route == "selection" else graph
    export = (
        networkx_compat.to_networkx
        if route == "function"
        else lambda source, **kwargs: source.to_networkx(**kwargs)
    )
    output = export(source, node_attr_prefix="n_", edge_attr_prefix="e_")
    assert output.nodes[0]["n_custom_number"] == 9007199254740993
    assert output.edges[(0, 1)]["e_custom_weight"] == 1.0000000000000002
    assert "custom_number" not in output.nodes[0]
    output = export(source, directed=False, include_attributes=False)
    assert output.directed is False
    assert all(not row for row in output.nodes.values())
    assert all(not row for row in output.edges.values())
    assert output.graph["directed"] is False


def test_frozen_selected_export_keeps_its_source_after_owner_changes(sink):
    graph = fixture(True)
    selected = graph.induced_subgraph([0, 1])
    graph.set_node_attr(0, "custom_number", 5)
    graph.remove_edge(0)
    output = selected.to_networkx()
    assert sorted(output.nodes) == [0, 1]
    assert list(output.edges) == [(0, 1)]
    assert output.nodes[0]["custom_number"] == 9007199254740993
    assert output.graph["subgraph_edge_count"] == 1


def test_destination_failures_propagate_instead_of_returning_partial_graph(
    sink, monkeypatch
):
    def broken(*args):
        raise RuntimeError("destination rejected edge")

    monkeypatch.setattr(RecordingGraph, "add_edge", broken)
    with pytest.raises(RuntimeError, match="destination rejected edge"):
        networkx_compat.to_networkx(fixture(True))


def test_optional_destination_dependency_error_remains_visible(monkeypatch):
    monkeypatch.setitem(sys.modules, "networkx", None)
    monkeypatch.setitem(sys.modules, "nx", None)
    with pytest.raises(ImportError, match="NetworkX is not installed"):
        fixture(True).to_networkx()
