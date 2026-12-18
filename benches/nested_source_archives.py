"""Check and measure closed nested frozen-source archives on the in-tree build."""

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
from groggy import Graph, _groggy


def run(depth):
    leaf = Graph(directed=True)
    leaf.add_node(value="leaf\0λ")
    identity = leaf.source_id
    owner = Graph()
    group = owner.retain_group(leaf.read_view(), kind="chain")
    for _ in range(depth):
        meta = owner.create_meta_node(group)
        selection = owner.read_view().select_nodes([meta])
        group = owner.retain_group(selection, kind="chain")
    # The group index intentionally exposes only referenced sources.
    owner.create_meta_node(group)
    del leaf, selection
    with tempfile.TemporaryDirectory(prefix="groggy-nested-source-") as folder:
        path = Path(folder) / "graph.gga"
        start = time.perf_counter()
        owner.save_archive(path)
        save = time.perf_counter() - start
        size = path.stat().st_size
        del owner
        start = time.perf_counter()
        recovered = Graph.load_archive(path)
        reopen = time.perf_counter() - start
        start = time.perf_counter()
        index = recovered.build_group_index()
        assert len(index.group_ids) == depth + 1
        view = index.group_view(group)
        for expected in reversed(range(depth)):
            assert view.node_ids == [expected] and view.edge_ids == []
            view = view.meta_subgraph(expected)
        assert view.node_ids == [0] and view.edge_ids == []
        assert view.source_id == identity
        assert view.node_attr(0, "value") == "leaf\0λ"
        validation = time.perf_counter() - start
    return {
        "depth": depth,
        "owner_nodes": depth + 1,
        "distinct_sources": depth + 1,
        "archive_bytes": size,
        "save_seconds": save,
        "reopen_seconds": reopen,
        "post_recovery_validation_seconds": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.depth <= 1024 or args.output.exists():
        parser.error("depth must be1..1024 and output must not exist")
    report = {
        "status": "running",
        "checkout": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "extension_sha256": hashlib.sha256(
            Path(_groggy.__file__).read_bytes()
        ).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "package_version": groggy.__version__,
        "load_before": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "scope": "Current-candidate synthetic nested-source chain, one selected meta-node/reference per level, deepest source explicitly referenced by a final owner meta-node. Setup/selection/retention excluded from archive timers. Source owners/captures and initial destination owner drop before reopen. Every nested source membership/reference level and original leaf identity/value checked. Warm OS caches, no memory, arbitrary-depth, mixed/fanout, service, power-loss or universal budget claim.",
    }
    try:
        report["result"] = run(args.depth)
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", failure=str(error))
        raise
    finally:
        report["load_after"] = (
            list(os.getloadavg()) if hasattr(os, "getloadavg") else None
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
