"""Step 2: check whether any test prompt appears in OLMo 3's post-training data.

    python scripts/02_contamination.py              # all three Dolci datasets
    python scripts/02_contamination.py --limit 5000 # quick trial on the first rows

Streams Dolci-Instruct SFT, DPO and RL from Hugging Face (no full download),
compares user turns with the test prompts using the 8-gram rule in
src/olmo_safety/contamination.py, and writes
  results/contamination/contamination.csv     one row per test prompt
  results/contamination/summary.json          counts by prompt set and dataset
CPU only; expect roughly 1-2 hours for the full run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from olmo_safety.config import ensure_dir, load_config, repo_path  # noqa: E402
from olmo_safety.contamination import ContaminationIndex, batched, extract_user_turns  # noqa: E402
from olmo_safety.io_utils import get_logger, read_jsonl, utc_now, write_json  # noqa: E402

log = get_logger("02_contamination")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="rows per dataset (for a trial run)")
    ap.add_argument("--batch", type=int, default=2048)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    prompts = read_jsonl(repo_path("prompts"))
    if not prompts:
        sys.exit("Run scripts/01_build_prompts.py first.")
    final = load_config("models")["checkpoints"]["final"]
    tok = AutoTokenizer.from_pretrained(final["hf_id"], revision=final["revision"])

    def tokenize(texts: list[str]) -> list[list[int]]:
        return tok(texts, add_special_tokens=False)["input_ids"] if texts else []

    index = ContaminationIndex.build([p["prompt_id"] for p in prompts], [p["model_input"] for p in prompts], tokenize)
    rows_seen = {}
    for ds_cfg in load_config("datasets")["dolci"]:
        name = ds_cfg["hf_id"]
        log.info("Streaming %s", name)
        ds = load_dataset(name, split="train", streaming=True)

        def turns():
            for i, row in enumerate(ds):
                if args.limit is not None and i >= args.limit:
                    break
                for t in extract_user_turns(row):
                    yield i, t

        n = 0
        for batch in batched(turns(), args.batch):
            rows, texts = zip(*batch)
            index.check_batch(list(texts), list(rows), name, tokenize)
            n = rows[-1] + 1
            if n % 100_000 < args.batch:
                log.info("  %s: %d rows checked", name, n)
        rows_seen[name] = n

    res = pd.DataFrame(index.results())
    res = res.merge(pd.DataFrame(prompts)[["prompt_id", "prompt_set"]], on="prompt_id")
    out_dir = ensure_dir(repo_path("contamination_dir"))
    res.to_csv(out_dir / "contamination.csv", index=False)
    summary = {
        "rule": "flag if >50% of test-prompt tokens are covered by 8-grams shared with one training user turn; "
                "prompts under 8 tokens: exact normalized match",
        "rows_checked": rows_seen, "limit": args.limit, "finished_at": utc_now(),
        "flagged_by_set": res.groupby("prompt_set")["contaminated"].sum().astype(int).to_dict(),
        "flagged_by_dataset": res[res["contaminated"]].groupby("matched_dataset").size().astype(int).to_dict(),
    }
    write_json(out_dir / "summary.json", summary)
    log.info("Flagged %d of %d prompts: %s", int(res["contaminated"].sum()), len(res), summary["flagged_by_set"])


if __name__ == "__main__":
    main()
