"""Bounded public-builder cost of real immutable aliases versus name substitution."""

import argparse
import json
import statistics
import time
from pathlib import Path

import groggy
from groggy import Graph, Pipeline
from groggy.builder import AlgorithmBuilder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    cases = []
    for count in (1000, 10000):
        for aliases in (1, 100):
            samples = []
            for sample in range(7):
                graph = Graph()
                graph.add_nodes(count)
                builder = AlgorithmBuilder("alias cost")
                value = builder.init_nodes(7)
                for index in range(aliases):
                    value = builder.var("saved_" + str(index), value)
                builder.attach_as("answer", value)
                pipeline = Pipeline([builder.build(atomic=True)])
                selected = graph.view()
                head = graph.current_state_id
                started = time.perf_counter_ns()
                pipeline.run(selected, persist=True, atomic=True)
                elapsed = time.perf_counter_ns() - started
                assert graph.current_state_id == head + 1
                assert all(graph.get_node_attr(i, "answer") == 7 for i in range(count))
                if sample >= 2:
                    samples.append(elapsed)
            cases.append(
                {
                    "nodes": count,
                    "aliases": aliases,
                    "samples_ns": samples,
                    "median_ns": statistics.median(samples),
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "package": str(Path(groggy.__file__).resolve()),
                "scope": "One connected atomic public Pipeline.run over fresh isolated nodes. Pure readonly aliases have valid equal results before/after; source-mutation corruption is tested separately. Two warmups and five timed samples per case. Includes handle construction/marshalling/native work/one memory acceptance; excludes owner, builder and source preparation, every-result and one-acceptance checks. No allocator/RSS or production performance claim.",
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
