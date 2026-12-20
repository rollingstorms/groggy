"""Matched valid optimized scalar-chain workload; no external graph libraries."""

import hashlib
import json
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

wheel = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="groggy-scalar-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph
    from groggy.builder import AlgorithmBuilder

    assert Path(work) in Path(groggy.__file__).parents
    cases = []
    for count in (1000, 10000):
        for operations in (1, 100):
            samples = []
            warmups = []
            for repeat in range(7):
                graph = Graph()
                nodes = graph.add_nodes(count)
                head = graph.current_state_id
                start = time.perf_counter_ns()
                builder = AlgorithmBuilder("matched scalar control")
                scalar = builder.constant(1)
                for _ in range(operations):
                    scalar = builder.core.add(scalar, builder.constant(1))
                column = builder.core.broadcast_scalar(scalar, builder.init_nodes(0))
                builder.attach_as("answer", column)
                algorithm = builder.build(optimize=True)
                built = time.perf_counter_ns()
                graph.view().apply(algorithm, persist=True)
                finished = time.perf_counter_ns()
                assert graph.current_state_id == head + 1
                assert graph.get_node_attr(nodes[0], "answer") == 1 + operations
                assert graph.get_node_attr(nodes[-1], "answer") == 1 + operations
                row = {
                    "build_ns": built - start,
                    "run_ns": finished - built,
                    "total_ns": finished - start,
                }
                (warmups if repeat < 2 else samples).append(row)
            cases.append(
                {
                    "nodes": count,
                    "scalar_additions": operations,
                    "warmups": warmups,
                    "samples": samples,
                    "median_ns": {
                        key: statistics.median(row[key] for row in samples)
                        for key in samples[0]
                    },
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
