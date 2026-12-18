"""Measure and verify frozen-source journal events using the current in-tree build.

The library source must already be built. Timers exclude input construction and
post-recovery assertions. No dependency install, universal budget or RSS claim.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import groggy
from groggy import DurableGraph, Graph, GraphBatch, _groggy


def embedding(node):
    # Binary fractions preserve f64 precision and lose information if coerced to f32.
    return [node + (column + 1) * 2.0**-40 for column in range(256)]


def run(nodes, revisions, copies):
    source = Graph(directed=True)
    batch = GraphBatch(effective_at=0)
    added = [
        batch.add_node(generation=0, embedding=embedding(i), content="x" * 1024)
        for i in range(nodes)
    ]
    for i, node in enumerate(added):
        batch.add_edge(node, added[(i + 1) % nodes])
    source.writer().apply_batch(batch)
    del batch, added
    identity = source.source_id
    with TemporaryDirectory(prefix="groggy-source-journal-") as folder:
        path = Path(folder) / "graph.ggj"
        calls = []
        with DurableGraph.create(path) as owner:
            initial_bytes = path.stat().st_size
            for revision in range(revisions + 1):
                if revision:
                    source.writer().set_node_attrs(
                        {"generation": {0: revision}}, effective_at=revision
                    )
                view = source.read_view()
                durations = []
                for copy in range(copies):
                    start = time.perf_counter()
                    meta = owner.create_evidence(
                        view,
                        expected_state=owner.current_state_id,
                        effective_at=10 + revision * 10,
                    )
                    durations.append(time.perf_counter() - start)
                    assert meta == revision * copies + copy
                calls.append({"revision": revision, "call_seconds": durations})
            expected_head = owner.current_state_id
            assert len(owner.read_view().node_ids) == (revisions + 1) * copies
            journal_bytes = path.stat().st_size
            del source, view
        start = time.perf_counter()
        recovered = DurableGraph.open(path)
        reopen_seconds = time.perf_counter() - start
        with recovered:
            start = time.perf_counter()
            assert recovered.current_state_id == expected_head
            assert len(recovered.read_view().node_ids) == (revisions + 1) * copies
            index = recovered.build_group_index()
            assert len(index.group_ids) == revisions + 1
            checked_rows = 0
            for group in index.group_ids:
                refs = index.node_references(group)
                assert len(refs) == copies
                revision = refs[0][0] // copies
                assert refs == [
                    (revision * copies + i, "contains_subgraph") for i in range(copies)
                ]
                frozen = index.group_view(group)
                assert frozen.source_id == identity
                assert frozen.node_ids == list(range(nodes))
                assert frozen.edge_ids == list(range(nodes))
                for node in range(nodes):
                    assert frozen.node_attr(node, "generation") == (
                        revision if node == 0 else 0
                    )
                    assert frozen.node_attr(node, "embedding") == embedding(node)
                    assert frozen.node_attr(node, "content") == "x" * 1024
                    assert frozen.edge_endpoints(node) == (node, (node + 1) % nodes)
                    checked_rows += 1
            validation_seconds = time.perf_counter() - start
        return {
            "nodes_per_source": nodes,
            "edges_per_source": nodes,
            "revisions_after_seed": revisions,
            "frozen_sources": revisions + 1,
            "references_per_source": copies,
            "evidence_nodes": (revisions + 1) * copies,
            "vector_width": 256,
            "text_bytes": 1024,
            "initial_journal_bytes": initial_bytes,
            "journal_bytes": journal_bytes,
            "source_reference_calls": calls,
            "reopen_seconds": reopen_seconds,
            "post_recovery_validation_seconds": validation_seconds,
            "checked_source_rows": checked_rows,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=1000)
    parser.add_argument("--revisions", type=int, default=16)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing report")
    if args.nodes < 1 or not 1 <= args.revisions <= 256 or not 1 <= args.copies <= 16:
        parser.error("fixture needs nodes>=1, revisions1..256 and copies1..16")
    report = {
        "status": "running",
        "checkout": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "extension_sha256": hashlib.sha256(
            Path(_groggy.__file__).read_bytes()
        ).hexdigest(),
        "extension": str(Path(_groggy.__file__).resolve()),
        "package_version": groggy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "load_before": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "scope": "Current-binary local baseline. One sparse source-node generation correction per revision; all other vector/text data unchanged. First reference per revision installs a new frozen source, following references share it. Each call includes ordinary public parsing/source normalization/collision checks, validation, encoding, append/fsync, acceptance and result conversion. Input construction/source updates/capture are outside call timers. Source owner/capture and initial durable owner drop before timed reopen. Every source node/property/endpoint and reference group is verified after recovery. Reopen is warm OS cache; no cold-boot, power-loss, before/after speedup, general workload budget, memory/RSS, service concurrency or full foreign-history claim.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report["result"] = run(args.nodes, args.revisions, args.copies)
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", failure=str(error))
        raise
    finally:
        report["load_after"] = (
            list(os.getloadavg()) if hasattr(os, "getloadavg") else None
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
