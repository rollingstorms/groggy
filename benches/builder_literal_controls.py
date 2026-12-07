"""Pinned-wheel automatic-loop controls, including the explicitly lossy old route."""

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
parser.add_argument("--allow-known-loss", action="store_true")
parser.add_argument("--reverse", action="store_true")
args = parser.parse_args()
wheel = args.wheel.resolve()
with tempfile.TemporaryDirectory(prefix="groggy-literal-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph
    from groggy.builder import AlgorithmBuilder

    assert Path(work) in Path(groggy.__file__).parents
    cases = []
    sizes = [1000, 10000, 100000]
    if args.reverse:
        sizes.reverse()
    for count in sizes:
        graph = Graph()
        graph.add_nodes(count)
        selected, head = graph.view(), graph.current_state_id
        modes = ["f64", "i64"]
        if args.reverse:
            modes.reverse()
        for mode in modes:
            initial, increment = (8.0, 1.0) if mode == "f64" else (9007199254740993, 1)
            expected = initial + 4 * increment
            builder = AlgorithmBuilder("literal controls", use_ir=False)
            values = builder.var("values", builder.init_nodes(initial))
            with builder.iterate(4):
                values = builder.var("values", values + increment)
            builder.attr.save("value", values)
            row = next(s for s in builder.steps if s["type"] == "iter.loop")
            plan = row.get("batch_plan")
            plan_hash = (
                hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
                if plan is not None
                else None
            )
            handle = builder.build(atomic=True, optimize=False)
            warmups, samples = [], []
            calls = 2
            observed = None
            correct = None
            for repeat in range(9):
                start = time.perf_counter_ns()
                for _ in range(calls):
                    _, profile = selected.apply(
                        handle, persist=False, return_profile=True
                    )
                elapsed = (time.perf_counter_ns() - start) / calls
                rows = profile["outputs"]["node_attributes.value"]
                assert len(rows) == count and [i for i, _ in rows] == list(range(count))
                actual = rows[0][1]
                assert all(
                    value == actual and type(value) is type(actual) for _, value in rows
                )
                correct = actual == expected and type(actual) is type(expected)
                if args.allow_known_loss and mode == "i64":
                    assert not correct and isinstance(actual, float)
                else:
                    assert correct
                assert graph.current_state_id == head
                observed = {"repr": repr(actual), "type": type(actual).__name__}
                (warmups if repeat < 2 else samples).append(elapsed)
            cases.append(
                {
                    "nodes": count,
                    "edges": 0,
                    "mode": mode,
                    "iterations": 4,
                    "compiled": plan is not None,
                    "plan_sha256": plan_hash,
                    "correct_value_and_type": correct,
                    "observed": observed,
                    "expected": {
                        "repr": repr(expected),
                        "type": type(expected).__name__,
                    },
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
                "order": "reverse" if args.reverse else "forward",
                "cases": cases,
                "boundary": "Automatic native loop compilation retained. Four iterations; initialization, transient attachment and Python profile conversion included. Fixture/plan setup and correctness/head assertions excluded. Two warmups/seven samples per case, two calls/sample. The old i64 route is explicitly incorrect and is not a valid performance baseline for equivalent computation. No allocations/RSS, production budgets or universal regression bound. Local builds/tests stopped; unisolated host.",
            }
        )
    )
