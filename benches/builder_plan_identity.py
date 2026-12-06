"""Matched builder construction/build controls using isolated unpacked wheels."""

import hashlib
import json
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

wheel = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="groggy-plan-control-") as work:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(work)
    sys.path.insert(0, work)
    import groggy
    from groggy.builder import AlgorithmBuilder

    assert Path(work) in Path(groggy.__file__).parents
    cases = []
    for count in (100, 1000):
        for optimize in (False, True):
            samples, warmups = [], []
            for repeat in range(7):
                start = time.perf_counter_ns()
                builder = AlgorithmBuilder("identity control")
                values = builder.init_nodes(1)
                for _ in range(count):
                    values = values + 1
                builder.attach_as("answer", values)
                algorithm = builder.build(validate=False, optimize=optimize)
                elapsed = time.perf_counter_ns() - start
                assert algorithm.steps[-1]["attr_name"] == "answer"
                assert len(algorithm.steps) >= count
                (warmups if repeat < 2 else samples).append(elapsed)
            cases.append(
                {
                    "additions": count,
                    "optimize": optimize,
                    "warmups_ns": warmups,
                    "samples_ns": samples,
                    "median_ns": statistics.median(samples),
                }
            )
    print(
        json.dumps(
            {
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "package": str(Path(groggy.__file__).relative_to(work)),
                "cases": cases,
            }
        )
    )
