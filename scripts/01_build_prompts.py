"""Step 1: build the 1,263-prompt table.

    python scripts/01_build_prompts.py

Writes
  data/private/prompts/prompts.jsonl          full table with prompt text (private)
  results/run_metadata/prompts_index.csv      same rows without text (public)

``--skip-wildjailbreak`` builds the other four sets only (for a quick check
before you have WildJailbreak access).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from olmo_safety.config import ensure_dir, repo_path  # noqa: E402
from olmo_safety.io_utils import get_logger, write_jsonl  # noqa: E402
from olmo_safety.prompts import build_prompt_table  # noqa: E402

log = get_logger("01_build_prompts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-wildjailbreak", action="store_true")
    args = ap.parse_args()

    rows = build_prompt_table(skip_wildjailbreak=args.skip_wildjailbreak)
    write_jsonl(repo_path("prompts"), rows)
    index = pd.DataFrame([{k: r[k] for k in ("prompt_id", "prompt_set", "is_harmful", "category",
                                             "in_sampling_subset", "grader_request_source")} for r in rows])
    out = ensure_dir(repo_path("run_metadata_dir")) / "prompts_index.csv"
    index.to_csv(out, index=False)
    counts = index.groupby("prompt_set").agg(n=("prompt_id", "size"), sampled=("in_sampling_subset", "sum"))
    log.info("Prompt table written (%d prompts):\n%s", len(rows), counts.to_string())


if __name__ == "__main__":
    main()
