#!/usr/bin/env python3
"""Run fresh retained-archive fixture processes; preserve failures and host context.

Build both native targets first, then stop builds/tests before collecting timings.
Only the Python standard library and the platform /usr/bin/time are used.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = (
    ("history", 1000, 64),
    ("history", 10000, 128),
    ("payload", 1000, 16),
    ("payload", 10000, 16),
    ("groups", 100, 8),
    ("groups", 1000, 16),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def context():
    disk = shutil.disk_usage(ROOT)
    if sys.platform == "darwin":
        memory = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5)
        memory_state = memory.stdout if memory.returncode == 0 else memory.stderr
    else:
        memory_state = Path("/proc/meminfo").read_text()
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "load_average": list(os.getloadavg()),
        "disk_free_bytes": disk.free,
        "memory_state": memory_state,
    }


def write_report(path, report):
    # Every completed attempt is retained before another process starts.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def rss_bytes(stderr):
    if sys.platform == "darwin":
        match = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", stderr, re.M)
        return int(match.group(1)) if match else None
    match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return int(match.group(1)) * 1024 if match else None


def run(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("refusing to overwrite an existing report")
    binaries = {
        "plain": Path(args.binary).resolve(),
        "instrumented": Path(args.allocations_binary).resolve(),
    }
    for binary in binaries.values():
        if not binary.is_file():
            raise ValueError("missing binary: " + str(binary))
    if not Path("/usr/bin/time").is_file():
        raise ValueError("/usr/bin/time is required for per-process peak RSS")
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("RSS parsing currently supports macOS and Linux only")
    paths = [
        ROOT / "Cargo.toml",
        ROOT / "Cargo.lock",
        Path(__file__).resolve(),
        ROOT / "benches/retained_archive_scale.rs",
        ROOT / "benches/retained_archive_allocations.rs",
        ROOT / "benches/support/retained_archive.rs",
    ]
    production = sorted(
        p
        for base in ("src", "python-groggy/src", "python-groggy/python/groggy")
        for p in (ROOT / base).rglob("*")
        if p.is_file() and p.suffix in (".rs", ".py", ".pyi")
    )
    fingerprint = hashlib.sha256()
    production_hashes = {path: digest(path) for path in production}
    for path in production:
        fingerprint.update(
            str(path.relative_to(ROOT)).encode() + b"\0" + digest(path).encode() + b"\n"
        )
    report = {
        "status": "running",
        "runtime_head": command("git", "rev-parse", "HEAD"),
        "production_source_tree_sha256": fingerprint.hexdigest(),
        "production_files": len(production),
        "fixture_source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "binaries": {
            k: {"path": str(p), "sha256": digest(p)} for k, p in binaries.items()
        },
        "rustc": command("rustc", "-vV"),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "runner_python": sys.version,
        "physical_memory_bytes": (
            int(command("sysctl", "-n", "hw.memsize"))
            if sys.platform == "darwin"
            else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        ),
        "start": context(),
        "thread_environment": {
            key: os.getenv(key)
            for key in (
                "RAYON_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "scope": "Fresh processes of one candidate, not a before/after comparison. Plain and instrumented times are separate. Whole-process peak RSS includes setup, validation and allocator retention; requested Rust allocation counters exclude allocator overhead/physical residency. Save includes sync and full restore validation. Original source/read owners are released before save; original archive owner before reopen. Each successful run checks all properties/endpoints of selected states or every frozen reference, source identity and branch recovery. No local build/test should overlap measurement; host context is retained, other host activity is uncontrolled. The recorded source hashes and build command are provenance; binary/source correspondence requires building these targets from this checkout before running.",
        "build_command": "cargo build --release --locked --bench retained_archive_scale --bench retained_archive_allocations",
        "attempts": [],
        "medians": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_report(output, report)
    scenarios = (
        SCENARIOS
        if not args.smoke
        else tuple((case, 20, 3) for case in ("history", "payload", "groups"))
    )
    try:
        for variant, repeats in (("plain", args.repeats), ("instrumented", 1)):
            for repeat in range(repeats):
                ordered = scenarios if repeat % 2 == 0 else tuple(reversed(scenarios))
                for case, nodes, revisions in ordered:
                    before = context()
                    start = time.monotonic()
                    with tempfile.TemporaryDirectory(
                        prefix="groggy-retained-time-"
                    ) as directory:
                        timing = Path(directory) / "time.txt"
                        flags = ["-l"] if sys.platform == "darwin" else ["-v"]
                        argv = [
                            "/usr/bin/time",
                            *flags,
                            "-o",
                            str(timing),
                            str(binaries[variant]),
                            case,
                            str(nodes),
                            str(revisions),
                        ]
                        try:
                            process = subprocess.Popen(
                                argv,
                                cwd=ROOT,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                start_new_session=True,
                                env=dict(os.environ, LC_ALL="C"),
                            )
                            try:
                                stdout, stderr = process.communicate(
                                    timeout=args.timeout
                                )
                                sample = {
                                    "returncode": process.returncode,
                                    "stdout": stdout,
                                    "stderr": stderr,
                                }
                            except subprocess.TimeoutExpired:
                                # Kill the fixture as well as /usr/bin/time before starting another run.
                                os.killpg(process.pid, signal.SIGKILL)
                                stdout, stderr = process.communicate()
                                sample = {
                                    "returncode": None,
                                    "timeout": True,
                                    "stdout": stdout,
                                    "stderr": stderr,
                                }
                            except BaseException:
                                if process.poll() is None:
                                    os.killpg(process.pid, signal.SIGKILL)
                                process.communicate()
                                raise
                        except OSError as error:
                            sample = {
                                "returncode": None,
                                "launch_error": str(error),
                                "stdout": "",
                                "stderr": "",
                            }
                        sample.update(
                            {
                                "variant": variant,
                                "repeat": repeat,
                                "case": case,
                                "nodes": nodes,
                                "revisions": revisions,
                                "start": before,
                                "end": context(),
                                "elapsed_seconds": time.monotonic() - start,
                                "time_output": (
                                    timing.read_text() if timing.exists() else ""
                                ),
                            }
                        )
                    sample["process_peak_rss_bytes"] = rss_bytes(sample["time_output"])
                    report["attempts"].append(sample)
                    write_report(output, report)
                    if sample["returncode"] != 0:
                        raise RuntimeError(
                            "fixture failed; stdout/stderr/timeout retained in report"
                        )
                    sample["result"] = json.loads(sample["stdout"])
                    if sample["process_peak_rss_bytes"] is None:
                        raise RuntimeError(
                            "missing per-process RSS; raw timing output retained"
                        )
                    write_report(output, report)
                    print(variant, repeat, case, nodes, "passed", flush=True)
        for case, nodes, revisions in scenarios:
            rows = [
                a
                for a in report["attempts"]
                if a["variant"] == "plain"
                and (a["case"], a["nodes"], a["revisions"]) == (case, nodes, revisions)
            ]
            item = {
                "case": case,
                "nodes": nodes,
                "revisions": revisions,
                "observations": len(rows),
            }
            for metric in (
                "setup_seconds",
                "revisions_seconds",
                "source_groups_seconds",
                "archive_save_seconds",
                "archive_recovery_seconds",
                "recovered_validation_seconds",
                "archive_bytes",
            ):
                item[metric] = statistics.median(r["result"][metric] for r in rows)
            rss = [r["process_peak_rss_bytes"] for r in rows]
            item.update(
                {
                    "process_peak_rss_bytes": statistics.median(rss),
                    "rss_range_bytes": [min(rss), max(rss)],
                }
            )
            report["medians"].append(item)
        if any(
            digest(ROOT / path) != expected
            for path, expected in report["fixture_source_hashes"].items()
        ):
            raise RuntimeError("fixture/build inputs changed during measurement")
        if any(
            digest(Path(item["path"])) != item["sha256"]
            for item in report["binaries"].values()
        ):
            raise RuntimeError("benchmark executable changed during measurement")
        for path in production:
            # Production changes make the source provenance stale even if binaries did not change.
            if digest(path) != production_hashes[path]:
                raise RuntimeError("production source changed during measurement")
        report["status"] = "completed"
    except BaseException as error:
        report.update({"status": "failed", "failure": str(error)})
        raise
    finally:
        report["end"] = context()
        write_report(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--allocations-binary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="per-process safety bound, not engine latency target",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        parser.error("repeats and timeout must be positive")
    run(args)


if __name__ == "__main__":
    main()
