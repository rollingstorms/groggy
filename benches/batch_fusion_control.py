"""Bounded public-call cost of compiling typed property arithmetic faithfully."""

import argparse
import json
import statistics
import time
from pathlib import Path

from groggy import Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline
from groggy.builder.ir.batch import compile_loop_to_batch_plan


def step(kind, **params):
    return {"id": kind, "params": params}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[1000, 10000])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if any(count < 1 for count in args.counts):
        parser.error("Node counts must be positive")
    cases = []
    for count in args.counts:
        samples = []
        for sample in range(7):
            graph = Graph()
            batch = GraphBatch(effective_at=0)
            for _ in range(count):
                batch.add_node(x=2.0, y=3.0, z=4.0)
            graph.writer().apply_batch(batch)
            source = graph.view()
            plan = compile_loop_to_batch_plan(
                [
                    {"type": "core.mul", "a": "x", "b": "y", "output": "product"},
                    {"type": "core.add", "a": "product", "b": "z", "output": "sum"},
                    {"type": "alias", "source": "sum", "target": "answer"},
                ]
            )
            assert plan is not None
            pipeline = Pipeline(
                [
                    step_pipeline(
                        "fusion control",
                        [
                            step("core.load_node_attr", attr=k, target=k)
                            for k in ("x", "y", "z")
                        ]
                        + [
                            step("iter.loop", body=[], batch_plan=plan, iterations=1),
                            step(
                                "core.attach_node_attr",
                                source="answer",
                                attr="answer",
                                effective_at=20,
                            ),
                        ],
                        atomic=True,
                    )
                ]
            )
            head = graph.current_state_id
            started = time.perf_counter_ns()
            pipeline.run(source, atomic=True)
            elapsed = time.perf_counter_ns() - started
            assert graph.current_state_id == head + 1
            assert all(graph.get_node_attr(i, "answer") == 10.0 for i in range(count))
            if sample >= 2:
                samples.append(elapsed)
        cases.append(
            {
                "nodes": count,
                "edges": 0,
                "instruction_types": [i["type"] for i in plan["instructions"]],
                "samples_ns": samples,
                "median_ns": statistics.median(samples),
            }
        )
    args.output.write_text(
        json.dumps(
            {
                "scope": "One public connected atomic Pipeline.run call over fresh isolated-node f64 properties. Five samples after two warmups. Compiles x*y+z with external runtime-typed property imports. Includes handle construction, native reads/arithmetic/attachment, marshalling and memory acceptance; excludes graph construction, source/IR preparation and post-call validation of every result and one acceptance. No allocator/RSS or general performance guarantee.",
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
