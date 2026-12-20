"""Measure real Python callbacks against one unpacked, independently qualified wheel.

No installation or third-party graph implementation. Source is a declaration;
connect it to the wheel hash using the separate build/qualification receipt.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path


def run(args):
    artifact = args.artifact.resolve()
    sys.path.insert(0, str(artifact))
    import groggy
    from groggy import GraphMatrix, _groggy

    assert artifact in Path(groggy.__file__).resolve().parents
    assert artifact in Path(_groggy.__file__).resolve().parents
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    load_before = os.getloadavg() if hasattr(os, "getloadavg") else None
    cases = []
    for sparse in [False, True]:
        for rows, cols in [(0, 32), (32, 0), (32, 32), (512, 32)]:
            logical = [
                [float(r % 7 + 1) if c == r % cols else 0.0 for c in range(cols)]
                for r in range(rows)
            ]
            source = (
                GraphMatrix.from_data([list(c) for c in zip(*logical)])
                if rows and cols
                else GraphMatrix.zeros(rows, cols)
            )
            if sparse:
                source = source.to_csr()
            for method in (
                ["apply_to_list"] if args.workflow_only else ["apply", "filter"]
            ):
                workflow = method == "apply_to_list"
                matrix_method = "apply" if workflow else method
                transform = (
                    (lambda v: v + 1.0)
                    if matrix_method == "apply"
                    else (lambda v: v > 0)
                )
                expected = [
                    [
                        v + 1.0 if matrix_method == "apply" else (v if v > 0 else 0.0)
                        for v in row
                    ]
                    for row in logical
                ]

                def verify(output):
                    assert output.shape == (rows, cols)
                    assert output.columns == source.columns
                    assert output.row_labels == source.row_labels
                    assert not output.is_sparse
                    assert output.to_list() == expected
                    assert source.to_list() == logical

                seen = []

                def record(value):
                    seen.append(value)
                    return transform(value)

                warm = getattr(source, matrix_method)(record)
                verify(warm)
                assert seen == [logical[r][c] for c in range(cols) for r in range(rows)]
                del warm
                samples = []
                operation = getattr(source, matrix_method)
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    output = operation(transform)
                    if workflow:
                        output = output.to_list()
                    seconds = time.perf_counter() - start
                    if workflow:
                        assert output == expected
                        assert source.to_list() == logical
                    else:
                        verify(output)
                    samples.append(seconds)
                    del output
                cases.append(
                    {
                        "shape": [rows, cols],
                        "sparse": sparse,
                        "method": method,
                        "seconds": samples,
                    }
                )
    return {
        "runtime_source_revision": args.source,
        "runtime_package": str(Path(groggy.__file__).resolve()),
        "runtime_extension_sha256": hashlib.sha256(
            Path(_groggy.__file__).read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runner_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip(),
        "started_utc": started,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load_before": load_before,
        "load_after": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "machine": platform.platform(),
        "python": sys.version,
        "gil_switch_seconds": sys.getswitchinterval(),
        "scope": "Real public apply/filter wall time including Python callback calls and native/Python output construction. Fixtures, warmup, full-output/order/source checks and final output destruction excluded. Optional apply_to_list includes conversion and intermediate matrix destruction, measuring the consumer workflow rather than exclusive phases. No native allocation, peak-memory or RSS measurement. Source declaration requires independent wheel/build provenance. Run without local builds/tests and record background load; compare isolated artifacts in counterbalanced order.",
        "fixture_metadata": "Default column names/no row labels. Native controls use duplicate names and row labels; these timings are not exclusive phases to subtract from each other.",
        "workflow_only": args.workflow_only,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", default=7, type=int)
    parser.add_argument(
        "--workflow-only",
        action="store_true",
        help="Measure apply followed by owned Python list conversion",
    )
    args = parser.parse_args()
    if not args.artifact.is_dir() or not re.fullmatch(r"[0-9a-f]{40}", args.source):
        parser.error("require an unpacked artifact directory and full source SHA")
    if args.output.exists() or args.repeats < 1:
        parser.error("output must be fresh and repeats must be positive")
    report = run(args)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print("Verified and measured", len(report["cases"]), "cases at", args.source)


if __name__ == "__main__":
    main()
