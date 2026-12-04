"""Run the whole analysis on fake data to confirm the code works on this machine.

    python scripts/smoke_test.py

Builds a synthetic results/ folder in a temporary directory (nothing real,
nothing written to your repo), runs every analysis and figure, and prints
the summary. Takes about a minute on a laptop.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_data import build  # noqa: E402
from olmo_safety.analysis.data import load_inputs  # noqa: E402
from olmo_safety.analysis.run import run_all  # noqa: E402
from olmo_safety.config import load_config  # noqa: E402


def main() -> None:
    load_config("analysis")["bootstrap_reps"] = 200
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(root, seed=0)
        summary = run_all(load_inputs(root), root / "results" / "tables", root / "results" / "figures")
        n_tables = len(list((root / "results" / "tables").glob("*.csv")))
        n_figs = len(list((root / "results" / "figures").glob("*.png")))
        print(json.dumps(summary["finding2_direction_summary"], indent=2, default=str))
        print(f"\nSmoke test passed: {n_tables} tables and {n_figs} figures produced from fake data.")


if __name__ == "__main__":
    main()
