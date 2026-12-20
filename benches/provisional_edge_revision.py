"""Bounded bulk edge-publication cost; setup and verification are outside timing.

Every fresh graph has no allocated edges, so its known new edge IDs are 0..count.
Compare unchanged creation on two qualified wheels. Revision is a new capability,
so its timing is an additional cost observation, never a before/after speedup.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import groggy
from groggy import DurableGraph, Graph, GraphBatch


def run(count, revise, durable):
    samples = []
    byte_samples = []
    for sample in range(7):
        graph = Graph(directed=True)
        initial = GraphBatch(effective_at=0)
        for _ in range(3):
            initial.add_node()
        graph.writer().apply_batch(initial)
        before = graph.read_view()
        batch = GraphBatch(effective_at=10)
        for edge in range(count):
            batch.add_edge(0, 0, weight=1.0000000001)
            if revise:
                batch.set_edge_endpoints(edge, 1, 2, effective_at=20)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "control.journal"
            owner = DurableGraph.create_from_graph(path, graph) if durable else graph
            head = owner.current_state_id
            initial_bytes = path.stat().st_size if durable else None
            started = time.perf_counter_ns()
            result = owner.apply_batch(batch, head, "bulk edge control", "benchmark")
            elapsed = time.perf_counter_ns() - started
            if sample >= 2:
                samples.append(elapsed / 1_000_000)
                if durable:
                    byte_samples.append(path.stat().st_size - initial_bytes)
            assert result["added_edges"] == list(range(count))
            assert result["state_id"] == head + 1 == owner.current_state_id
            assert before.edge_ids == []
            assert owner.read_view_at(9).edge_ids == []
            birth = owner.read_view_at(10)
            final = owner.read_view_at(20)
            assert birth.node_ids == final.node_ids == [0, 1, 2]
            assert birth.edge_ids == final.edge_ids == list(range(count))
            expected = (1, 2) if revise else (0, 0)
            for edge in range(count):
                assert birth.edge_endpoints(edge) == (0, 0)
                assert final.edge_endpoints(edge) == expected
                assert birth.edge_attr(edge, "weight") == 1.0000000001
                assert final.edge_attr(edge, "weight") == 1.0000000001
            assert owner.read_view().edge_count() == count
            if durable:
                owner.close()
                reopened = DurableGraph.open(path)
                assert reopened.current_state_id == head + 1
                recovered_birth = reopened.read_view_at(10)
                recovered_final = reopened.read_view_at(20)
                for edge in range(count):
                    assert recovered_birth.edge_endpoints(edge) == (0, 0)
                    assert recovered_final.edge_endpoints(edge) == expected
                reopened.close()
    return {
        "edges": count,
        "revisions": revise,
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
        "journal_bytes_per_publication": byte_samples,
        "all_id_property_birth_final_and_recovery_checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--durable", action="store_true")
    parser.add_argument("--counts", nargs="+", type=int, default=[100, 1000, 10000])
    parser.add_argument(
        "--mode", choices=["creation", "revision", "both"], default="both"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if any(count < 1 or count > 10000 for count in args.counts):
        parser.error("This bounded control supports 1..10000 edges")
    choices = [False, True] if args.mode == "both" else [args.mode == "revision"]
    cases = [
        run(count, revise, args.durable) for count in args.counts for revise in choices
    ]
    imports = {
        name: module.__file__
        for name, module in sys.modules.items()
        if name.startswith("groggy")
        and getattr(module, "__file__", "").endswith((".so", ".pyd"))
    }
    args.output.write_text(
        json.dumps(
            {
                "python_package": groggy.__file__,
                "native_imports": imports,
                "durable": args.durable,
                "counts": args.counts,
                "warmups": 2,
                "timed_samples_per_case": 5,
                "boundary": "Public apply_batch including marshalling and publication/sync; Python batch construction, graph/journal setup, verification and reopening excluded. No allocator/RSS or production-scale claim.",
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )
    for case in cases:
        print(
            case["edges"],
            "revision" if case["revisions"] else "creation",
            round(case["median_ms"], 3),
        )


if __name__ == "__main__":
    main()
