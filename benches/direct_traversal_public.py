"""Matched public traversal cost for a qualified unpacked wheel on PYTHONPATH."""

import argparse
import json
import statistics
import time
from pathlib import Path

import groggy
from groggy import Graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    cases = []
    for count in (1000, 10000):
        for shape in ("chain", "star"):
            for method in ("bfs", "dfs"):
                samples = []
                for iteration in range(7):
                    graph = Graph(manual=True, directed=True)
                    graph.add_nodes(count)
                    graph.add_edges(
                        [
                            (node - 1 if shape == "chain" else 0, node)
                            for node in range(1, count)
                        ]
                    )
                    head = graph.current_state_id
                    started = time.perf_counter_ns()
                    result = getattr(graph, method)(0)
                    elapsed = time.perf_counter_ns() - started
                    assert len(result.nodes) == count
                    assert len(result.edges) == count - 1
                    assert set(result.node_ids.to_list()) == set(range(count))
                    assert graph.current_state_id == head
                    if iteration >= 2:
                        samples.append(elapsed)
                cases.append(
                    {
                        "nodes": count,
                        "shape": shape,
                        "method": method,
                        "samples_ns": samples,
                        "median_ns": statistics.median(samples),
                    }
                )
    args.output.write_text(
        json.dumps(
            {
                "package": str(Path(groggy.__file__).resolve()),
                "scope": "Directed chains/stars; fresh manual owner per call; unfiltered nonpersistent public BFS/DFS. Two warmups/five samples. Timer includes Python/native dispatch and immutable result construction, excludes graph setup and assertions. Both source versions return valid equal membership. No inplace/filter correctness inference; no allocator/RSS or production-scale claim.",
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
