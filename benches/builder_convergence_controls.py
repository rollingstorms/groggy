"""Pinned-wheel loop controls: fixed body parity, convergence cost and avoided work."""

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
parser.add_argument("--include-convergence", action="store_true")
args = parser.parse_args()
wheel = args.wheel.resolve()
with tempfile.TemporaryDirectory(prefix="groggy-convergence-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph
    from groggy.builder import AlgorithmBuilder

    assert Path(work) in Path(groggy.__file__).parents
    cases = []
    modes = ["fixed4"]
    if args.include_convergence:
        modes += ["converged4", "fixed20"]
    for count in (100, 1000, 10000):
        graph = Graph()
        graph.add_nodes(count)
        selected = graph.view()
        head = graph.current_state_id
        for mode in modes:
            builder = AlgorithmBuilder(mode)
            values = builder.var("values", builder.init_nodes(8.0))
            counter = builder.var("counter", builder.init_nodes(0))
            if mode == "converged4":
                context = builder.iter.until_converged(values, tol=0.5, max_iter=20)
            else:
                context = builder.iterate(4 if mode == "fixed4" else 20)
            with context:
                values = builder.var("values", values * 0.5)
                counter = builder.var("counter", counter + 1)
            builder.attr.save("value", values)
            builder.attr.save("counter", counter)
            # Compare ordinary native bodies, not fixed register optimization
            # against an ordinary convergence loop.
            for row in builder.steps:
                if row.get("type") == "iter.loop":
                    row.pop("batch_plan", None)
                    row.pop("_batch_optimized", None)
            handle = builder.build(atomic=True, optimize=False)
            warmups, samples = [], []
            calls = 3
            iterations = 20 if mode == "fixed20" else 4
            for repeat in range(9):
                start = time.perf_counter_ns()
                for _ in range(calls):
                    _, profile = selected.apply(
                        handle, persist=False, return_profile=True
                    )
                elapsed = (time.perf_counter_ns() - start) / calls
                outputs = profile["outputs"]
                assert outputs["node_attributes.counter"] == [
                    (i, iterations) for i in range(count)
                ]
                assert outputs["node_attributes.value"] == [
                    (i, 8.0 * 0.5**iterations) for i in range(count)
                ]
                assert graph.current_state_id == head
                (warmups if repeat < 2 else samples).append(elapsed)
            cases.append(
                {
                    "nodes": count,
                    "edges": 0,
                    "mode": mode,
                    "iterations": iterations,
                    "calls_per_sample": calls,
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
                "cases": cases,
                "boundary": "Ordinary native body; optional fixed register compilation removed explicitly. Two warmups/seven measured samples per case, three calls/sample. Includes initialization, loop, explicit transient attachments and Python profile conversion; fixture/plan setup excluded. No allocation/RSS or production-budget claim.",
            }
        )
    )
