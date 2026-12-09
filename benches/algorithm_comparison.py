#!/usr/bin/env python3
"""Validated, reproducible algorithm comparison for undirected simple graphs.

Run from any directory after ``maturin develop --release``::

    python benches/algorithm_comparison.py \
        --sizes 1000:2000,10000:20000 --repeats 5 --output /tmp/algorithms.json

Graphs are built outside the timed region. Each sample includes the public
algorithm call and materialization of its result. Groggy's public ``apply``
path includes creating a full-graph view and pipeline profiling. LPA methods
have different update/stopping rules, so their times are reported separately
from comparable algorithms. The script measures no memory usage: a before/after
RSS delta cannot estimate peak allocation reliably.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALGORITHMS = ("pagerank", "connected_components", "label_propagation", "betweenness")
LIBRARIES = ("groggy", "networkx", "igraph", "networkit")
OUTPUT_KEYS = {
    "pagerank": "centrality.pagerank.scores",
    "connected_components": "community.connected_components.components",
    "label_propagation": "community.lpa.components",
}


def parse_sizes(value: str) -> List[Tuple[int, int]]:
    sizes = []
    for part in value.split(","):
        try:
            nodes, edges = (int(number) for number in part.split(":"))
        except ValueError as exc:
            raise argparse.ArgumentTypeError("sizes must be N:E pairs") from exc
        if nodes < 4 or edges < nodes - 2:
            raise argparse.ArgumentTypeError("each size needs N >= 4 and E >= N - 2")
        left = nodes // 2
        capacity = left * (left - 1) // 2 + (nodes - left) * (nodes - left - 1) // 2
        if edges > capacity:
            raise argparse.ArgumentTypeError("too many edges for two simple components")
        sizes.append((nodes, edges))
    return sizes


def make_edges(nodes: int, count: int, seed: int) -> List[Tuple[int, int]]:
    """Create exactly two connected, simple, undirected components."""
    rng = random.Random(seed)
    split = nodes // 2
    edges = set()
    for start, end in ((0, split), (split, nodes)):
        for target in range(start + 1, end):
            source = rng.randrange(start, target)
            edges.add((source, target))
    while len(edges) < count:
        start, end = (0, split) if rng.randrange(2) == 0 else (split, nodes)
        source, target = rng.sample(range(start, end), 2)
        edges.add((min(source, target), max(source, target)))
    return sorted(edges)


def partition(groups: Sequence[Sequence[int]], nodes: int) -> List[List[int]]:
    """Check coverage and disjointness; ignore arbitrary community labels."""
    normalized = [sorted(int(node) for node in group) for group in groups]
    if not normalized or any(not group for group in normalized):
        raise ValueError("partition contains an empty group")
    normalized.sort()
    members = [node for group in normalized for node in group]
    if sorted(members) != list(range(nodes)):
        raise ValueError("partition does not cover every node exactly once")
    return normalized


def labels_to_partition(labels: Sequence[int], nodes: int) -> List[List[int]]:
    if len(labels) != nodes:
        raise ValueError("incorrect number of labels")
    groups: Dict[int, List[int]] = {}
    for node, label in enumerate(labels):
        groups.setdefault(int(label), []).append(node)
    return partition(list(groups.values()), nodes)


def scores(values: Sequence[float], nodes: int) -> List[float]:
    if len(values) != nodes or not all(math.isfinite(float(v)) for v in values):
        raise ValueError("scores must be finite and include every node")
    return [float(v) for v in values]


def prepare(
    library: str, edges: Sequence[Tuple[int, int]], nodes: int, modules: Dict[str, Any]
) -> Any:
    module = modules[library]
    if library == "groggy":
        graph = module.Graph()
        ids = graph.add_nodes(nodes)
        graph.add_edges([(ids[u], ids[v]) for u, v in edges])
    elif library == "networkx":
        graph = module.Graph()
        graph.add_nodes_from(range(nodes))
        graph.add_edges_from(edges)
    elif library == "igraph":
        graph = module.Graph(n=nodes, edges=list(edges), directed=False)
    else:
        graph = module.Graph(nodes, directed=False)
        for u, v in edges:
            graph.addEdge(u, v)
    return graph


def execute(
    library: str, algorithm: str, graph: Any, nodes: int, modules: Dict[str, Any]
) -> Any:
    """Execute once and materialize results within the measured call."""
    if library == "groggy":
        from groggy.algorithms import centrality, community

        handles = {
            "pagerank": lambda: centrality.pagerank(
                damping=0.85, max_iter=100, tolerance=1e-8
            ),
            "connected_components": lambda: community.connected_components(
                mode="undirected"
            ),
            "label_propagation": lambda: community.lpa(
                max_iter=100, seed=42, tolerance=0.0
            ),
            "betweenness": lambda: centrality.betweenness(normalized=True),
        }
        result, profile = graph.apply(
            handles[algorithm](),
            persist=algorithm == "betweenness",
            return_profile=True,
        )
        if algorithm == "betweenness":
            values = [0.0] * nodes
            for node in result.nodes:
                values[int(node.id)] = float(node.betweenness)
            return scores(values, nodes)
        raw = profile["outputs"][OUTPUT_KEYS[algorithm]]
        if algorithm == "pagerank":
            values = [float("nan")] * nodes
            for node, score in raw:
                values[int(node)] = score
            return scores(values, nodes)
        return partition(raw, nodes)
    if library == "networkx":
        nx = modules[library]
        if algorithm == "pagerank":
            # NetworkX uses an L1 stopping test scaled by n.
            values = nx.pagerank(graph, alpha=0.85, max_iter=100, tol=1e-8 / nodes)
            return scores([values[node] for node in range(nodes)], nodes)
        if algorithm == "connected_components":
            return partition(list(nx.connected_components(graph)), nodes)
        if algorithm == "label_propagation":
            return partition(
                list(nx.algorithms.community.label_propagation_communities(graph)),
                nodes,
            )
        values = nx.betweenness_centrality(graph, normalized=True, weight=None)
        return scores([values[node] for node in range(nodes)], nodes)
    if library == "igraph":
        if algorithm == "pagerank":
            return scores(graph.pagerank(damping=0.85, directed=False), nodes)
        if algorithm == "connected_components":
            return labels_to_partition(
                graph.connected_components(mode="weak").membership, nodes
            )
        if algorithm == "label_propagation":
            return labels_to_partition(
                graph.community_label_propagation().membership, nodes
            )
        raw = graph.betweenness(directed=False)
        factor = 2.0 / ((nodes - 1) * (nodes - 2))
        return scores([value * factor for value in raw], nodes)
    nk = modules[library]
    if algorithm == "pagerank":
        runner = nk.centrality.PageRank(graph, damp=0.85, tol=1e-8)
        runner.run()
        return scores(runner.scores(), nodes)
    if algorithm == "connected_components":
        runner = nk.components.ConnectedComponents(graph)
        runner.run()
        return labels_to_partition(
            [runner.componentOfNode(node) for node in range(nodes)], nodes
        )
    if algorithm == "label_propagation":
        nk.setSeed(42, False)
        runner = nk.community.PLP(graph, maxIterations=100)
        runner.run()
        clusters = runner.getPartition()
        return labels_to_partition(
            [clusters.subsetOf(node) for node in range(nodes)], nodes
        )
    runner = nk.centrality.Betweenness(graph, normalized=True)
    runner.run()
    return scores(runner.scores(), nodes)


def validate(algorithm: str, actual: Any, expected: Any, nodes: int) -> Dict[str, Any]:
    if algorithm == "label_propagation":
        partition(actual, nodes)
        return {"status": "partition_valid", "comparable": False}
    if algorithm == "connected_components":
        if actual != expected:
            raise ValueError("connected-components partition differs from NetworkX")
        return {"status": "matches_reference", "comparable": True}
    if len(actual) != nodes or len(expected) != nodes:
        raise ValueError("score vector has the wrong length")
    max_error = max(abs(a - b) for a, b in zip(actual, expected))
    if any(
        abs(a - b) > 1e-8 + 1e-3 * max(abs(a), abs(b)) for a, b in zip(actual, expected)
    ):
        raise ValueError(
            "{} scores differ from NetworkX: max error {:.6g}".format(
                algorithm, max_error
            )
        )
    return {
        "status": "matches_reference",
        "comparable": True,
        "max_abs_error": max_error,
    }


def measure(call, warmups: int, repeats: int) -> List[float]:
    for _ in range(warmups):
        call()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        timings.append(time.perf_counter() - start)
    return timings


def load_libraries(selected: Sequence[str]) -> Dict[str, Any]:
    loaded = {}
    for library in ("groggy", "networkx", "igraph", "networkit"):
        if library not in selected and library != "networkx":
            continue
        try:
            loaded[library] = importlib.import_module(library)
        except ImportError as exc:
            if library in ("groggy", "networkx"):
                raise RuntimeError("{} is required: {}".format(library, exc)) from exc
            print("Skipping {}: {}".format(library, exc), file=sys.stderr)
    return loaded


def run(
    sizes: Sequence[Tuple[int, int]],
    algorithms: Sequence[str],
    libraries: Sequence[str],
    repeats: int,
    warmups: int,
    seed: int,
) -> Dict[str, Any]:
    loaded = load_libraries(libraries)
    results = []
    graph_fingerprints = {}
    for nodes, count in sizes:
        if "betweenness" in algorithms and nodes > 300:
            raise ValueError(
                "betweenness is limited to 300 nodes; use a smaller --sizes value"
            )
        edges = make_edges(nodes, count, seed)
        graph_fingerprints["{}:{}".format(nodes, count)] = hashlib.sha256(
            json.dumps(edges, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        graphs = {
            lib: prepare(lib, edges, nodes, loaded)
            for lib in libraries
            if lib in loaded
        }
        reference = graphs.get("networkx") or prepare("networkx", edges, nodes, loaded)
        reference_components = execute(
            "networkx", "connected_components", reference, nodes, loaded
        )
        component_of = {
            node: index
            for index, group in enumerate(reference_components)
            for node in group
        }
        for algorithm in algorithms:
            expected = execute("networkx", algorithm, reference, nodes, loaded)
            for library, graph in graphs.items():

                def call() -> Any:
                    return execute(library, algorithm, graph, nodes, loaded)

                actual = call()
                check = validate(algorithm, actual, expected, nodes)
                if algorithm == "label_propagation":
                    if any(
                        len({component_of[node] for node in group}) != 1
                        for group in actual
                    ):
                        raise ValueError("LPA community spans disconnected components")
                    check["modularity"] = loaded[
                        "networkx"
                    ].algorithms.community.modularity(
                        reference, [set(group) for group in actual]
                    )
                samples = measure(call, warmups, repeats)
                result = {
                    "library": library,
                    "algorithm": algorithm,
                    "nodes": nodes,
                    "edges": count,
                    "validation": check,
                    "samples_seconds": samples,
                    "median_seconds": statistics.median(samples),
                }
                results.append(result)
                print(
                    "{:>20} {:>10} {:>8} nodes  {:9.3f} ms  {}".format(
                        algorithm,
                        library,
                        nodes,
                        result["median_seconds"] * 1000,
                        check["status"],
                    ),
                    flush=True,
                )
    versions = {}
    for lib, module in loaded.items():
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = getattr(module, "__version__", "unknown")
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        git_revision = revision.stdout.strip() if revision.returncode == 0 else None
    except OSError:
        git_revision = None
    return {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "library_versions": versions,
        "git_revision": git_revision,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "graph_sha256": graph_fingerprints,
        "seed": seed,
        "warmups": warmups,
        "repeats": repeats,
        "graph": "two-component undirected simple unweighted",
        "timing": "public algorithm call plus result materialization; graph construction excluded",
        "results": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=parse_sizes, default=parse_sizes("1000:2000,10000:20000")
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=["pagerank", "connected_components", "label_propagation"],
    )
    parser.add_argument(
        "--libraries", nargs="+", choices=LIBRARIES, default=list(LIBRARIES)
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, help="write JSON only when explicitly requested"
    )
    parser.add_argument(
        "--force", action="store_true", help="replace an existing output file"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups cannot be negative")
    if args.output and args.output.exists() and not args.force:
        parser.error("output exists; choose another path or pass --force")
    try:
        report = run(
            args.sizes,
            args.algorithms,
            args.libraries,
            args.repeats,
            args.warmups,
            args.seed,
        )
    except (RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        print("Saved {}".format(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
