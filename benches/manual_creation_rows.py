"""Matched public manual bulk-row creation using isolated unpacked wheels."""

import hashlib
import json
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

wheel = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="groggy-row-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph

    assert Path(work) in Path(groggy.__file__).parents
    cases = []
    for count in (1000, 10000):
        for kind in ("nodes", "edges"):
            samples, warmups = [], []
            for repeat in range(7):
                graph = Graph(directed=True, manual=True)
                if kind == "nodes":
                    rows = [{"score": i, "tag": "sample"} for i in range(count)]
                    operation = graph.add_nodes
                else:
                    graph.add_nodes(count)
                    rows = [
                        (i, (i + 1) % count, {"weight": i * 0.5, "tag": "sample"})
                        for i in range(count)
                    ]
                    operation = graph.add_edges
                start = time.perf_counter_ns()
                ids = operation(rows)
                elapsed = time.perf_counter_ns() - start
                assert ids == list(range(count))
                assert graph.current_state_id == 0
                assert graph.has_uncommitted_changes()
                if kind == "nodes":
                    assert graph.get_node_attr(ids[-1], "score") == count - 1
                    assert graph.get_node_attr(ids[0], "tag") == "sample"
                else:
                    assert graph.get_edge_attr(ids[-1], "weight") == (count - 1) * 0.5
                    assert graph.get_edge_attr(ids[0], "tag") == "sample"
                (warmups if repeat < 2 else samples).append(elapsed)
            cases.append(
                {
                    "rows": count,
                    "kind": kind,
                    "warmups_ns": warmups,
                    "samples_ns": samples,
                    "median_ns": statistics.median(samples),
                }
            )
    print(
        json.dumps(
            {
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "package": str(Path(groggy.__file__).relative_to(work)),
                "cases": cases,
            }
        )
    )
