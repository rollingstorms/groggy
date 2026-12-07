"""Isolated pinned-wheel public-call baseline for native grouped transforms."""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wheel", type=Path)
parser.add_argument("--reverse", action="store_true")
args = parser.parse_args()
wheel = args.wheel.resolve()
with tempfile.TemporaryDirectory(prefix="groggy-group-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph
    from groggy.builder import AlgorithmBuilder

    assert Path(work) in Path(groggy.__file__).parents
    sizes = [1000, 10000, 100000]
    if args.reverse:
        sizes.reverse()
    cases = []
    for count in sizes:
        cardinalities = [1, 100, count]
        if args.reverse:
            cardinalities.reverse()
        for groups in cardinalities:
            graph = Graph()
            graph.add_nodes([{"key": i % groups, "value": i % 7} for i in range(count)])
            selected = graph.view()
            head = graph.current_state_id
            builder = AlgorithmBuilder("group baseline")
            grouped = builder.attr.groupby(builder.attr.load("key"))
            values = builder.attr.load("value")
            for operation in ("sum", "mean", "min", "max", "count"):
                builder.attr.save(operation, getattr(grouped, operation)(values))
            handle = builder.build(atomic=True, optimize=False)
            # Independent small arithmetic reference outside the timed region.
            reference = {}
            for i in range(count):
                reference.setdefault(i % groups, []).append(i % 7)
            expected = {
                key: {
                    "sum": sum(values),
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "count": len(values),
                }
                for key, values in reference.items()
            }
            warmups, samples = [], []
            for repeat in range(9):
                start = time.perf_counter_ns()
                _, profile = selected.apply(handle, persist=False, return_profile=True)
                elapsed = time.perf_counter_ns() - start
                for operation in ("sum", "mean", "min", "max", "count"):
                    assert profile["outputs"]["node_attributes." + operation] == [
                        (i, expected[i % groups][operation]) for i in range(count)
                    ]
                assert graph.current_state_id == head
                (warmups if repeat < 2 else samples).append(elapsed)
            cases.append(
                {
                    "nodes": count,
                    "edges": 0,
                    "groups": groups,
                    "aggregates": 5,
                    "calls_per_sample": 1,
                    "warmups_ns_per_call": warmups,
                    "samples_ns_per_call": samples,
                    "median_ns_per_call": statistics.median(samples),
                }
            )
    print(
        json.dumps(
            {
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "package": str(Path(groggy.__file__).relative_to(work)),
                "order": "reverse" if args.reverse else "forward",
                "cases": cases,
                "boundary": "Five native group transforms per public call, transient attachments and Python profile conversion included. Fixture, plan and independent arithmetic references/assertions excluded. Two warmups and seven measured samples per case; one call/sample. Partitions recomputed for each aggregate. No prior working facade baseline, relative speedup, allocation/RSS, production latency budget or universal scaling claim. Unisolated local host; builds/tests stopped before measurement.",
            }
        )
    )
