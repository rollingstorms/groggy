"""Run the maintained harness against an explicitly unpacked wheel, without installing it.

The caller supplies the runtime source revision; establish its build provenance
separately. Each report preserves the current harness Git revision as well.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--artifact", type=Path, required=True)
p.add_argument("--source", required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--repeats", type=int, default=5)
p.add_argument(
    "--phases",
    action="store_true",
    help="Record separate profiled public-call controls, including a held input capture",
)
p.add_argument("--sizes", type=str, default="1000:2000,10000:20000")
a = p.parse_args()
if a.repeats < 1:
    p.error("repeats must be positive")
if a.output.exists():
    p.error("output already exists")
if not a.artifact.is_dir():
    p.error("artifact must be an unpacked wheel directory")
sys.path.insert(0, str(a.artifact.resolve()))
import groggy
from groggy import _groggy

assert a.artifact.resolve() in Path(groggy.__file__).resolve().parents
assert a.artifact.resolve() in Path(_groggy.__file__).resolve().parents
repo = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "comparison", repo / "benches/algorithm_comparison.py"
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
load_before = os.getloadavg()
report = benchmark.run(
    benchmark.parse_sizes(a.sizes),
    ["pagerank", "connected_components"],
    ["groggy", "networkx"],
    a.repeats,
    1,
    42,
)
report.update(
    {
        "runtime_source_revision": a.source,
        "runtime_package": str(Path(groggy.__file__).resolve()),
        "runtime_extension_sha256": hashlib.sha256(
            Path(_groggy.__file__).read_bytes()
        ).hexdigest(),
        "package_attribute_version": getattr(groggy, "__version__", None),
        "extension_attribute_version": getattr(_groggy, "__version__", None),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "started_utc": started,
        "load_before": load_before,
        "load_after": os.getloadavg(),
        "cpu_model": (
            subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor()
        ),
        "logical_cpus": os.cpu_count(),
        "thread_environment": {
            k: os.environ.get(k)
            for k in [
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "RAYON_NUM_THREADS",
            ]
        },
        "comparison_boundary": "Same-session rebuilt isolated artifacts. git_revision is the harness checkout; runtime_source_revision names the library. Sustained external CPU load; no local builds/tests should run during measurement. No RSS/allocation claim.",
    }
)
if a.phases:
    from groggy.algorithms import centrality, community

    controls = []
    for nodes, count in benchmark.parse_sizes(a.sizes):
        edges = benchmark.make_edges(nodes, count, 42)
        graph = benchmark.prepare("groggy", edges, nodes, {"groggy": groggy})
        for held in (False, True):
            pin = graph.to_subgraph() if held else None
            for name in ("pagerank", "connected_components"):
                for repeat in range(-1, a.repeats):
                    handle = (
                        centrality.pagerank(damping=0.85, max_iter=100, tolerance=1e-8)
                        if name == "pagerank"
                        else community.connected_components(mode="undirected")
                    )
                    start = time.perf_counter()
                    result, profile = graph.apply(
                        handle, persist=False, return_profile=True
                    )
                    seconds = time.perf_counter() - start
                    raw = profile.pop("outputs")[benchmark.OUTPUT_KEYS[name]]
                    if name == "pagerank":
                        assert sorted(int(pair[0]) for pair in raw) == list(
                            range(nodes)
                        )
                        benchmark.scores([pair[1] for pair in raw], nodes)
                    else:
                        benchmark.partition(raw, nodes)
                    if repeat >= 0:
                        controls.append(
                            {
                                "nodes": nodes,
                                "edges": count,
                                "held_capture": held,
                                "algorithm": name,
                                "repeat": repeat,
                                "public_apply_seconds": seconds,
                                "profile": profile,
                            }
                        )
                    del result, profile, raw
            del pin
    report["phase_controls"] = controls
    report["phase_boundary"] = (
        "Separate controls after canonical timing; one warmup. public_apply_seconds includes "
        "scope preparation and profile/output conversion but excludes Python result normalization, "
        "validation and destruction. Kernel/FFI/Python counters overlap; do not sum them. "
        "held_capture pins an unchanged full input outside measurement; it changes cache lifetime."
    )
    report["phase_load_after"] = os.getloadavg()
a.output.write_text(json.dumps(report, indent=2) + "\n")
