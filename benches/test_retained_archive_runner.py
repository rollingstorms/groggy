"""Guard measurement integrity: retain failures and terminate timed-out children."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from run_retained_archives import rss_bytes


@unittest.skipUnless(sys.platform in ("darwin", "linux"), "platform timing parser")
class RunnerFailureTests(unittest.TestCase):
    def invoke(self, script, directory, timeout=10):
        binary = directory / "fixture"
        binary.write_text("#!" + sys.executable + "\n" + script)
        binary.chmod(0o700)
        report = directory / "report.json"
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_retained_archives.py")),
                "--binary",
                str(binary),
                "--allocations-binary",
                str(binary),
                "--smoke",
                "--repeats",
                "1",
                "--timeout",
                str(timeout),
                "--output",
                str(report),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result, report

    def test_failed_process_keeps_partial_output_and_stops_sampling(self):
        with tempfile.TemporaryDirectory() as name:
            result, path = self.invoke(
                'import sys\nprint("partial", flush=True)\n'
                'print("fixture error", file=sys.stderr, flush=True)\nsys.exit(7)\n',
                Path(name),
            )
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(len(report["attempts"]), 1)
            attempt = report["attempts"][0]
            self.assertEqual(attempt["returncode"], 7)
            self.assertIn("partial", attempt["stdout"])
            self.assertIn("fixture error", attempt["stderr"])
            self.assertIn("end", report)

    def test_timeout_kills_fixture_descendants_and_keeps_output(self):
        with tempfile.TemporaryDirectory() as name:
            result, path = self.invoke(
                "import subprocess, sys, time\n"
                'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
                "print(child.pid, flush=True)\ntime.sleep(60)\n",
                Path(name),
                timeout=1,
            )
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(len(report["attempts"]), 1)
            attempt = report["attempts"][0]
            self.assertTrue(attempt["timeout"])
            child = int(attempt["stdout"].strip())
            # A killed child may briefly remain as a zombie awaiting its OS reaper.
            status = subprocess.run(
                ["ps", "-p", str(child), "-o", "stat="],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertTrue(
                status.returncode != 0 or status.stdout.strip().startswith("Z"),
                status.stdout,
            )

    def test_peak_rss_uses_platform_units(self):
        if sys.platform == "darwin":
            self.assertEqual(rss_bytes("  123456 maximum resident set size\n"), 123456)
        else:
            self.assertEqual(
                rss_bytes("Maximum resident set size (kbytes): 123\n"), 123 * 1024
            )
        self.assertIsNone(rss_bytes("unknown output"))


if __name__ == "__main__":
    unittest.main()
