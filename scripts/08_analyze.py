"""Step 8: run every pre-registered analysis, the backup checks and the figures.

    python scripts/08_analyze.py

Reads only public files in results/ and writes
  results/tables/*.csv          one file per table (see the README's result map)
  results/tables/summary.json   headline numbers and which labels were used
  results/figures/fig*.png|pdf  the three paper figures
Runs on a laptop (CPU) in a few minutes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from olmo_safety.analysis.data import load_inputs  # noqa: E402
from olmo_safety.analysis.run import run_all  # noqa: E402
from olmo_safety.config import repo_path  # noqa: E402
from olmo_safety.io_utils import get_logger  # noqa: E402

log = get_logger("08_analyze")


def main() -> None:
    inputs = load_inputs()
    if inputs.hand_labels.empty:
        log.warning("No hand labels yet: label-based results (Findings 1 and 3) will be empty.")
    summary = run_all(inputs, repo_path("tables_dir"), repo_path("figures_dir"))
    log.info("Done. Labels used for Findings 1 and 3: %s", summary["label_source_findings_1_3"])


if __name__ == "__main__":
    main()
