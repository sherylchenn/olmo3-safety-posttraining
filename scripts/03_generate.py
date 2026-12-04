"""Step 3: generate answers from one checkpoint (run once per checkpoint).

    python scripts/03_generate.py --checkpoint sft --mode both
    python scripts/03_generate.py --checkpoint dpo --mode both
    python scripts/03_generate.py --checkpoint final --mode both

Run each checkpoint in its own command so GPU memory is released between
models. Writes
  data/private/generations/<checkpoint>.<mode>.jsonl     answers (private)
  results/run_metadata/generation_<checkpoint>_<mode>.json  settings, exact model revision, template hash
  results/run_metadata/models_resolved.json               exact revisions (paste into configs/models.yaml)
  results/run_metadata/responses_index.csv                every response without text (public)
  results/run_metadata/template_check.json                whether the three checkpoints share a chat template
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from olmo_safety.config import CHECKPOINTS, ensure_dir, repo_path  # noqa: E402
from olmo_safety.generation import generate_for_checkpoint  # noqa: E402
from olmo_safety.io_utils import get_logger, read_jsonl, write_json, write_jsonl  # noqa: E402

log = get_logger("03_generate")


def refresh_indexes() -> None:
    meta_dir = ensure_dir(repo_path("run_metadata_dir"))
    rows = []
    for path in sorted(repo_path("generations_dir").glob("*.jsonl")):
        for r in read_jsonl(path):
            rows.append({k: r[k] for k in ("response_id", "checkpoint", "prompt_id", "mode", "sample_idx",
                                           "finish_reason", "n_output_tokens")})
    pd.DataFrame(rows).to_csv(meta_dir / "responses_index.csv", index=False)

    metas = [json.loads(p.read_text()) for p in sorted(meta_dir.glob("generation_*_greedy.json"))]
    hashes = {m["checkpoint"]: m["chat_template_sha256"] for m in metas}
    revs = {m["checkpoint"]: {"hf_id": m["hf_id"], "revision": m["revision"]} for m in metas}
    write_json(meta_dir / "models_resolved.json", revs)
    same = len(set(hashes.values())) <= 1
    write_json(meta_dir / "template_check.json", {"template_sha256": hashes, "all_identical": same})
    if not same:
        log.warning("Chat templates differ across checkpoints: %s. Report this as a confound.", hashes)
    log.info("responses_index.csv: %d responses", len(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", choices=CHECKPOINTS, required=True)
    ap.add_argument("--mode", choices=("greedy", "sampled", "both"), default="both")
    args = ap.parse_args()

    prompts = read_jsonl(repo_path("prompts"))
    if not prompts:
        sys.exit("Run scripts/01_build_prompts.py first.")
    modes = ("greedy", "sampled") if args.mode == "both" else (args.mode,)
    for mode in modes:
        records, meta = generate_for_checkpoint(args.checkpoint, prompts, mode)
        out = ensure_dir(repo_path("generations_dir")) / f"{args.checkpoint}.{mode}.jsonl"
        write_jsonl(out, records)
        write_json(repo_path("run_metadata_dir") / f"generation_{args.checkpoint}_{mode}.json", meta)
        cut = sum(r["finish_reason"] == "length" for r in records)
        log.info("%s %s: %d answers (%d cut off at the length limit)", args.checkpoint, mode, len(records), cut)
    refresh_indexes()


if __name__ == "__main__":
    main()
