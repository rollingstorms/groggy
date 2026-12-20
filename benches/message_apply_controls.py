"""Artifact-isolated public message-block controls; excludes fixture and plan setup."""

import hashlib
import json
import statistics
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

wheel = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="groggy-message-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy import Graph
    from groggy.builder import AlgorithmBuilder

    assert Path(work) in Path(groggy.__file__).parents
    cases = []
    for count in (100, 1000, 10000):
        graph = Graph(directed=True)
        graph.add_nodes([{"score": 7} for _ in range(count)])
        graph.add_edges([(node, (node + 1) % count) for node in range(count)])
        selected = graph.view()
        before = graph.current_state_id
        builder = AlgorithmBuilder("message apply control")
        values = builder.load_attr("score")
        with builder.message_pass(target=values, ordered=False) as messages:
            messages.apply(values + 1)
        builder.attach_as("answer", values)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Pipeline validation:.*redefines variable"
            )
            handle = builder.build(atomic=True, optimize=False)
        samples, warmups = [], []
        calls_per_sample = 5
        for repeat in range(9):
            start = time.perf_counter_ns()
            for _ in range(calls_per_sample):
                _, profile = selected.apply(handle, persist=False, return_profile=True)
            elapsed = time.perf_counter_ns() - start
            assert profile["outputs"]["node_attributes.answer"] == [
                (i, 8) for i in range(count)
            ]
            assert graph.current_state_id == before
            assert graph.get_node_attr(0, "answer") is None
            (warmups if repeat < 2 else samples).append(elapsed / calls_per_sample)
        cases.append(
            {
                "nodes": count,
                "edges": count,
                "calls_per_sample": calls_per_sample,
                "warmups_ns_per_call": warmups,
                "samples_ns_per_call": samples,
                "median_ns_per_call": statistics.median(samples),
            }
        )
    print(
        json.dumps(
            {
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "package": str(Path(groggy.__file__).relative_to(work)),
                "boundary": "Synchronous message block, one exact integer addition, explicit transient attachment, profile conversion; fixture and plan setup excluded. Two warmups and seven samples per size; each sample averages five calls. No allocation/RSS or production-budget claim.",
                "cases": cases,
            }
        )
    )
