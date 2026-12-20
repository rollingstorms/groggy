"""Measure optional receipt storage/call overhead on the active in-tree build.

No dependency installs or memory/RSS claims. GraphBatch construction is excluded;
public parsing, preparation, fsync, acceptance and result conversion are included.
Run after local builds/tests finish; repeat metadata records external machine load.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import groggy
from groggy import DurableGraph, GraphBatch, _groggy

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("output already exists")
rows = []
load_before = os.getloadavg() if hasattr(os, "getloadavg") else None
for count in (1000, 10000):
    for repeat in range(3):
        with tempfile.TemporaryDirectory(prefix="groggy-receipts-") as folder:
            order = (False, True) if repeat % 2 == 0 else (True, False)
            for keyed in order:
                batch = GraphBatch(effective_at=10)
                nodes = [batch.add_node(value=i) for i in range(count)]
                for i, node in enumerate(nodes):
                    batch.add_edge(node, nodes[(i + 1) % count])
                path = Path(folder) / ("keyed.ggj" if keyed else "plain.ggj")
                with DurableGraph.create(path) as graph:
                    initial = path.stat().st_size
                    kwargs = {"request_id": "batch"} if keyed else {}
                    start = time.perf_counter()
                    result = graph.apply_batch(batch, 0, "fixture", "bench", **kwargs)
                    seconds = time.perf_counter() - start
                    first_size = path.stat().st_size
                    assert len(result["added_nodes"]) == count
                    assert len(result["added_edges"]) == count
                    samples = []
                    if keyed:
                        for _ in range(5):
                            start = time.perf_counter()
                            retry = graph.apply_batch(
                                batch, 0, "fixture", "bench", **kwargs
                            )
                            samples.append(time.perf_counter() - start)
                            assert retry == result
                        assert path.stat().st_size == first_size
                        assert graph.current_state_id == result["state_id"]
                    checkpoint_size = None
                    forgotten_size = None
                    if os.name == "posix":
                        graph.checkpoint_storage()
                        checkpoint_size = path.stat().st_size
                        if keyed:
                            graph.forget_request("batch", result["state_id"])
                            graph.checkpoint_storage()
                            forgotten_size = path.stat().st_size
                    rows.append(
                        {
                            "nodes": count,
                            "edges": count,
                            "repeat": repeat,
                            "keyed": keyed,
                            "first_seconds": seconds,
                            "initial_bytes": initial,
                            "batch_frame_bytes": first_size - initial,
                            "checkpoint_bytes": checkpoint_size,
                            "forgotten_checkpoint_bytes": forgotten_size,
                            "retry_samples_seconds": samples,
                        }
                    )
report = {
    "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "extension_sha256": hashlib.sha256(Path(_groggy.__file__).read_bytes()).hexdigest(),
    "extension": str(Path(_groggy.__file__).resolve()),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "package_version": groggy.__version__,
    "load_before": load_before,
    "load_after": os.getloadavg() if hasattr(os, "getloadavg") else None,
    "scope": "Same-binary optional feature controls, 1k/10k-node undirected rings, one integer property/node, three repeats with alternating keyed/plain order. First public call includes parse/preparation/fsync/acceptance/results; excludes fixture and assertions. Retry includes typed identity re-encoding and original result copy, not re-execution. Whole journal/checkpoint sizes include graph/history/schema/receipt data; no RSS or allocation-volume claim. External CPU/system activity continued; no local builds/tests during timing. Not a storage budget or universal latency guarantee.",
    "cases": rows,
}
args.output.write_text(json.dumps(report, indent=2) + "\n")
