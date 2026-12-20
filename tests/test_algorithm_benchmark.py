"""Checks for the standalone algorithm comparison harness."""

import json

import pytest

from benches import algorithm_comparison as benchmark


def test_fixture_is_reproducible_and_has_two_connected_components():
    nx = pytest.importorskip("networkx")
    first = benchmark.make_edges(20, 35, seed=7)
    assert first == benchmark.make_edges(20, 35, seed=7)
    assert len(first) == len(set(first)) == 35
    assert all(u < v for u, v in first)
    graph = nx.Graph()
    graph.add_nodes_from(range(20))
    graph.add_edges_from(first)
    assert sorted(map(len, nx.connected_components(graph))) == [10, 10]


def test_validation_rejects_missing_nodes_and_wrong_scores():
    with pytest.raises(ValueError, match="exactly once"):
        benchmark.partition([[0, 1], [1, 2]], 3)
    with pytest.raises(ValueError, match="empty group"):
        benchmark.partition([[0], []], 1)
    with pytest.raises(ValueError, match="differ"):
        benchmark.validate("pagerank", [0.9, 0.1], [0.5, 0.5], 2)
    with pytest.raises(ValueError, match="wrong length"):
        benchmark.validate("pagerank", [0.5], [0.5, 0.5], 2)
    with pytest.raises(ValueError, match="partition differs"):
        benchmark.validate("connected_components", [[0, 1]], [[0], [1]], 2)


def test_small_run_checks_all_algorithm_outputs_and_preserves_saved_file(tmp_path):
    pytest.importorskip("groggy")
    pytest.importorskip("networkx")
    output = tmp_path / "results.json"
    args = [
        "--sizes",
        "8:10",
        "--algorithms",
        "pagerank",
        "connected_components",
        "label_propagation",
        "betweenness",
        "--libraries",
        "groggy",
        "networkx",
        "--repeats",
        "1",
        "--warmups",
        "0",
        "--output",
        str(output),
    ]
    assert benchmark.main(args) == 0
    report = json.loads(output.read_text())
    assert len(report["results"]) == 8
    assert all(
        row["validation"]["status"] in ("matches_reference", "partition_valid")
        for row in report["results"]
    )
    with pytest.raises(SystemExit):
        benchmark.main(args)
    assert json.loads(output.read_text()) == report
