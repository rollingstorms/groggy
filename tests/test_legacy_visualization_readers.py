"""Accessor visualization preserves original IDs and captures checked current rows."""

import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("kind", ["nodes", "edges"])
@pytest.mark.parametrize("constrained", [False, True])
def test_accessor_visualization_preserves_identity_properties_and_capture(
    kind, constrained
):
    code = (
        textwrap.dedent(
            r"""
        import json, re, sys, types, urllib.request
        from groggy import Graph
        html = []
        display = types.ModuleType("IPython.display")
        display.HTML = lambda value: value
        display.display = html.append
        sys.modules["IPython.display"] = display
        graph = Graph(directed=True)
        graph.add_nodes(5)
        graph.add_edge(0, 1)
        graph.add_edge(1, 3)
        graph.add_edge(1, 3)
        graph.add_edge(3, 3)
        graph.set_node_attr(1, "name", "original-node")
        graph.set_edge_attr(2, "weight", 7.25)
        graph.set_edge_attr(2, "custom", "original-edge")
        graph.remove_node(0)
        graph.remove_node(2)
        rows = getattr(graph, KIND)
        if CONSTRAINED:
            rows = rows.base
        accessor = rows.viz
        graph.remove_node(1)
        accessor.show(layout="grid")
        port = int(re.search(r"127\.0\.0\.1:(\d+)", html[-1]).group(1))
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with client.open(f"http://127.0.0.1:{port}/debug/snapshot", timeout=3) as response:
            snapshot = json.load(response)
        nodes = {str(n["id"]): n for n in snapshot["nodes"]}
        expected = {"1", "3", "4"} if KIND == "nodes" else {"1", "3"}
        assert set(nodes) == expected, snapshot
        assert "original-node" in str(nodes["1"]), snapshot
        if KIND == "nodes":
            assert snapshot["edges"] == [], snapshot
        else:
            edges = {str(e["id"]): e for e in snapshot["edges"]}
            assert set(edges) == {"1", "2", "3"}, snapshot
            assert str(edges["2"]["source"]) == "1", snapshot
            assert str(edges["2"]["target"]) == "3", snapshot
            assert "original-edge" in str(edges["2"]), snapshot
        """
        )
        .replace("KIND", repr(kind))
        .replace("CONSTRAINED", repr(constrained))
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=25
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_stale_constrained_accessor_visualization_rejects_at_capture(kind):
    from groggy import Graph

    graph = Graph()
    graph.add_nodes(3)
    graph.add_edge(0, 2)
    rows = getattr(graph, kind).base
    graph.remove_node(0)
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        rows.viz
