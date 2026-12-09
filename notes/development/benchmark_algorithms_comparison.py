#!/usr/bin/env python3
"""Compatibility CLI; the maintained comparison lives in benches/algorithm_comparison.py."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(
            Path(__file__).resolve().parents[2] / "benches" / "algorithm_comparison.py"
        ),
        run_name="__main__",
    )
