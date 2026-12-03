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
    parser.add_argument("--child-create", action="store_true")
    parser.add_argument(
        "--shape", choices=["isolated", "path", "clique"], default="isolated"
    )
    parser.add_argument("--counts", nargs="+", type=int, default=[1000, 5000])
    parser.add_argument("--directed", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if any(count < 1 for count in args.counts):
        parser.error("Node counts must be positive")
    if args.shape == "clique" and max(args.counts) > 512:
        parser.error("This bounded clique control supports at most 512 nodes")
    cases = []
    for count in args.counts:
        for writes in [False, True]:
            body = [step("core.init_nodes", value=1, target="value")]
            if args.child_create:
                body.insert(
                    0,
                    step(
                        "graph.add_nodes",
                        count=1,
                        output="created",
                        attributes={"counter": 0},
                        effective_at=10,
                    ),
                )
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
                "sampler control",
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
                graph = Graph(directed=args.directed)
                batch = GraphBatch(effective_at=0)
                nodes = [batch.add_node(counter=0) for _ in range(count)]
                if args.shape == "path":
                    pairs = ((i, i + 1) for i in range(count - 1))
                elif args.shape == "clique":
                    # One stored edge per unordered pair. In a directed fixture,
                    # lower -> higher is a dense DAG, not a bidirected clique.
                    pairs = ((i, j) for i in range(count) for j in range(i + 1, count))
                else:
                    pairs = iter(())
                edges = 0
                for start, end in pairs:
                    batch.add_edge(nodes[start], nodes[end], weight=7)
                    edges += 1
                graph.writer().apply_batch(batch)
                with TemporaryDirectory() as folder:
                    if args.durable:
                        store = DurableGraph.create_from_graph(
                            Path(folder) / "graph", graph
                        )
                        started = time.perf_counter_ns()
                        results = sampler.run_durable(store)
                        elapsed = time.perf_counter_ns() - started
                        assert all(
                            result.node_count() == 1
                            and result.edge_count() == 0
                            and result.node_attr(i, "counter") == 0
                            for i, result in enumerate(results)
                        )
                        current = store.read_view()
                        assert current.edge_count() == edges
                        assert current.node_count() == count * (
                            2 if args.child_create else 1
                        )
                        assert all(
                            current.node_attr(i, "counter") == int(writes)
                            for i in range(count * (2 if args.child_create else 1))
                        )
                        store.close()
                    else:
                        source = graph.view()
                        started = time.perf_counter_ns()
                        results = source.sample(sampler)
                        elapsed = time.perf_counter_ns() - started
                        assert all(
                            result.node_count() == 1
                            and result.edge_count() == 0
                            and result["counter"].to_list() == [0]
                            for result in results
                        )
                        assert graph.edge_count() == edges
                        assert graph.node_count() == count * (
                            2 if args.child_create else 1
                        )
                        assert all(
                            graph.get_node_attr(i, "counter") == int(writes)
                            for i in range(count * (2 if args.child_create else 1))
                        )
                    assert len(results) == count
                if sample >= 2:
                    samples.append(elapsed)
            cases.append(
                {
                    "nodes": count,
                    "final_nodes": count * (2 if args.child_create else 1),
                    "edges": edges,
                    "writes": writes,
                    "samples_ns": samples,
                    "median_ns": statistics.median(samples),
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "scope": "Python public sampler control. Five samples after two warmups. Equal fresh source per sample. Measures public sample/run_durable call including native execution, handle construction, output marshalling and acceptance (including append/sync for durable mutations); excludes graph/journal setup and correctness checks. Every sample checks all immutable child properties, owner node properties and unchanged edge count. child_create adds one node per child, including when writes=false; writes toggles property attachment. Clique stores lower -> higher once per unordered pair; directed clique is a dense DAG. No allocator/RSS or production budget claim.",
                "durable": args.durable,
                "shape": args.shape,
                "directed": args.directed,
                "child_create": args.child_create,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
