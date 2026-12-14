"""First traversal of a retained capture must not consult the changed owner."""

import gc

import pytest

from groggy import Graph


@pytest.mark.parametrize("directed", [False, True])
def test_first_retained_traversal_after_owner_removal_and_drop(directed):
    graph = Graph(directed=directed)
    graph.add_nodes(3)
    graph.add_edges([(0, 1), (0, 1), (1, 1)])
    view = graph.read_view()
    graph.remove_node(1)
    assert graph.read_view().neighbors(0) == []
    del graph
    gc.collect()
    assert view.neighbors(0) == [1, 1]
    assert view.neighbors(1) == ([1] if directed else [0, 0, 1])
    assert view.neighbors(2) == []
