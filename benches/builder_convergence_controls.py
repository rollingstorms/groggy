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
parser.add_argument(
    "--register-plan",
    action="store_true",
    help="Use an explicit supplied register program",
)
args = parser.parse_args()
wheel = args.wheel.resolve()
with tempfile.TemporaryDirectory(prefix="groggy-convergence-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph
    from groggy.builder import AlgorithmBuilder, step_pipeline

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
            if args.register_plan:

                def stage(kind, **params):
                    return {"id": kind, "params": params}

                controls = {"iterations": 20 if mode != "fixed4" else 4}
                if mode == "converged4":
                    controls.update(watched="values", tolerance=0.5)
                handle = step_pipeline(
                    mode,
                    [
                        stage("core.init_nodes", target="values", value=8.0),
                        stage("core.init_nodes", target="counter", value=0),
                        stage(
                            "iter.loop",
                            body=[],
                            batch_plan={
                                "slot_count": 4,
                                "carried_slots": [],
                                "instructions": [
                                    {
                                        "type": "load_value",
                                        "dst": 0,
                                        "var_name": "values",
                                    },
                                    {"type": "load_scalar", "dst": 1, "value": 0.5},
                                    {"type": "mul", "dst": 0, "lhs": 0, "rhs": 1},
                                    {
                                        "type": "store_value",
                                        "src": 0,
                                        "var_name": "values",
                                    },
                                    {
                                        "type": "load_value",
                                        "dst": 2,
                                        "var_name": "counter",
                                    },
                                    {"type": "load_scalar", "dst": 3, "value": 1.0},
                                    {"type": "add", "dst": 2, "lhs": 2, "rhs": 3},
                                    {
                                        "type": "store_value",
                                        "src": 2,
                                        "var_name": "counter",
                                    },
                                ],
                            },
                            **controls,
                        ),
                        stage("core.attach_node_attr", source="values", attr="value"),
                        stage(
                            "core.attach_node_attr", source="counter", attr="counter"
                        ),
                    ],
                    atomic=True,
                )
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
                "program": (
                    "supplied register plan"
                    if args.register_plan
                    else "ordinary native body"
                ),
                "boundary": "Same selected fixture and explicit transient outputs; fixed4 is comparable across versions. Optional supplied register plan or ordinary body; no machine-code JIT. Two warmups/seven measured samples per case, three calls/sample. Includes initialization, loop, explicit transient attachments and Python profile conversion; fixture/plan setup excluded. No allocation/RSS or production-budget claim.",
            }
        )
    )
