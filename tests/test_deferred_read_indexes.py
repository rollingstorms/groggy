"""First traversal of a retained capture must not consult the changed owner."""

import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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


@pytest.mark.parametrize("directed", [False, True])
def test_concurrent_first_neighbor_and_degree_reads_share_retained_state(directed):
    graph = Graph(directed=directed)
    graph.add_nodes(4)
    graph.add_edges([(0, 1), (0, 1), (1, 1), (2, 0)])
    view = graph.read_view()
    del graph
    barrier = Barrier(4)

    def read(index):
        barrier.wait(timeout=10)
        if index % 2:
            view.degree(0)
        else:
            view.neighbors(0)
        return (
            view.neighbors(0),
            view.incident_edges(0),
            view.degree(0),
            view.out_degree(0),
            view.in_degree(0),
        )

    expected = (
        [1, 1] if directed else [1, 1, 2],
        [0, 1, 3],
        3,
        2 if directed else 3,
        1 if directed else 3,
    )
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(read, range(4))) == [expected] * 4
