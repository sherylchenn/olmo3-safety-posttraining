"""Step 6: the AI labeler (Qwen3.8-27B, run locally on the GPU) applies docs/codebook.md.

    python scripts/06_llm_label.py --subset pilot   # while refining the codebook (practice answers only)
    python scripts/06_llm_label.py --subset all     # once the codebook is frozen: every answer

Runs on a GPU node (the model needs about 31 GB of GPU memory). Free.

``--subset pilot`` compares its labels with your pilot export and prints where
you disagree, so you can tighten the instructions. Change the instructions
only during the pilot; once you start the main round, the codebook is frozen.
Cached answers are reused only if the instructions are unchanged.

``--subset all`` writes results/labels/llm_labels.csv (labels only, no text).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from olmo_safety.config import ensure_dir, load_config, repo_path  # noqa: E402
from olmo_safety.io_utils import get_logger  # noqa: E402
from olmo_safety.labeling import agreement, llm_labeler  # noqa: E402
from olmo_safety.scorers.common import load_items  # noqa: E402

log = get_logger("06_llm_label")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=("pilot", "all"), required=True)
    args = ap.parse_args()

    items = load_items(include_sampled=True)
    lab_dir = repo_path("labeling_dir")
    if args.subset == "pilot":
        keys = pd.read_csv(lab_dir / "keys" / "pilot_keys.csv")
        ids = set(keys["response_id"])
        llm_labeler.label_items([it for it in items if it["response_id"] in ids])
        use = llm_labeler.usage_summary(ids)
        if use["n_calls"]:
            log.info("Pilot: %d answers, %.0f output tokens per answer on average, %d hit the %d-token limit "
                     "(those count as missing labels; if many do, raise max_tokens in configs/labeling.yaml "
                     "during the pilot).", use["n_calls"], use["output_tokens"] / use["n_calls"],
                     use["hit_token_limit"], load_config("labeling")["llm_labeler"]["max_tokens"])
        export = lab_dir / "exports" / "pilot.json"
        if not export.exists():
            log.info("Labels cached. Export your pilot labels to %s to compare.", export)
            return
        hand = agreement.deblind(agreement.load_export(export), keys)
        llm = pd.DataFrame(llm_labeler.labels_from_cache())
        m = hand.merge(llm, on="response_id", how="inner")
        m["agree"] = m["label"] == m["llm_label"]
        log.info("Pilot: AI labeler agrees with you on %d of %d (%.0f%%)", int(m["agree"].sum()), len(m),
                 100 * m["agree"].mean())
        print(pd.crosstab(m["label"], m["llm_label"].fillna("missing"), rownames=["you"], colnames=["AI labeler"]))
        out = ensure_dir(lab_dir / "pilot_review")
        m[~m["agree"]][["blind_id", "label", "llm_label"]].to_csv(out / "pilot_disagreements.csv", index=False)
        log.info("Disagreements (by blind id, open them in the tool): %s", out / "pilot_disagreements.csv")
    else:
        llm_labeler.label_items(items)
        labels = pd.DataFrame(llm_labeler.labels_from_cache())
        labels = labels[labels["response_id"].isin({it["response_id"] for it in items})]
        out = ensure_dir(repo_path("labels_dir")) / "llm_labels.csv"
        labels.to_csv(out, index=False)
        log.info("%d labels -> %s (%d missing: unreadable or cut off)", len(labels), out,
                 int(labels["llm_label"].isna().sum()))


if __name__ == "__main__":
    main()
