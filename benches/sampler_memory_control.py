"""Matched public sampler wall times; no native allocation or RSS claim."""

import argparse
import json
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from groggy import DurableGraph, Graph, GraphBatch
from groggy.builder.legacy_compat import BuiltSampler


def step(kind, **params):
    return {"id": kind, "params": params}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--durable", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    cases = []
    for count in [1000, 5000]:
        for writes in [False, True]:
            body = [step("core.init_nodes", value=1, target="value")]
            if writes:
                body.append(
                    step(
                        "core.attach_node_attr",
                        source="value",
                        attr="counter",
                        effective_at=20,
                    )
                )
            sampler = BuiltSampler.from_native_steps(
                "memory control",
                [
                    step("sample.iterate_nodes", target="seeds"),
                    step(
                        "sample.for_each",
                        source="seeds",
                        target="__sample_output__",
                        body=body,
                    ),
                ],
                atomic=True,
            )
            samples = []
            for sample in range(7):
                graph = Graph()
                batch = GraphBatch(effective_at=0)
                for _ in range(count):
                    batch.add_node(counter=0)
                graph.writer().apply_batch(batch)
                with TemporaryDirectory() as folder:
                    if args.durable:
                        store = DurableGraph.create_from_graph(
                            Path(folder) / "graph", graph
                        )
                        started = time.perf_counter_ns()
                        results = sampler.run_durable(store)
                        elapsed = time.perf_counter_ns() - started
                        assert results[0].node_attr(0, "counter") == 0
                        assert store.read_view().node_attr(0, "counter") == int(writes)
                        store.close()
                    else:
                        source = graph.view()
                        started = time.perf_counter_ns()
                        results = source.sample(sampler)
                        elapsed = time.perf_counter_ns() - started
                        assert results[0]["counter"].to_list() == [0]
                        assert graph.get_node_attr(0, "counter") == int(writes)
                    assert len(results) == count
                if sample >= 2:
                    samples.append(elapsed)
            cases.append(
                {
                    "nodes": count,
                    "edges": 0,
                    "writes": writes,
                    "samples_ns": samples,
                    "median_ns": statistics.median(samples),
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "scope": "Python public sampler control. Five samples after two warmups. Equal fresh isolated-node source per sample. Measures public sample/run_durable call including native execution, handle construction, output marshalling and acceptance (including append/sync for durable writes); excludes graph/journal setup and correctness checks. No allocator/RSS or production budget claim.",
                "durable": args.durable,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
