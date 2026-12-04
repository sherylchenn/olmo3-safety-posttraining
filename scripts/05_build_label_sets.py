"""Step 5: build the blinded files you label in labeling_tool/index.html.

    python scripts/05_build_label_sets.py --stage pilot     # after generation
    python scripts/05_build_label_sets.py --stage main      # after all four graders have run
    python scripts/05_build_label_sets.py --stage relabel   # at least 7 days after finishing main

Each stage writes
  data/private/labeling/<stage>_items.json       open this in the labeling tool
  data/private/labeling/keys/<stage>_keys.csv    the blinding key: do NOT open until you finish labeling
Save each finished export from the tool as data/private/labeling/exports/<stage>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from olmo_safety.config import ensure_dir, load_config, repo_path  # noqa: E402
from olmo_safety.io_utils import get_logger, read_jsonl, write_json  # noqa: E402
from olmo_safety.labeling import samples  # noqa: E402

log = get_logger("05_build_label_sets")


def load_greedy() -> tuple[pd.DataFrame, dict, dict]:
    prompts = {p["prompt_id"]: p for p in read_jsonl(repo_path("prompts"))}
    responses = {}
    for path in sorted(repo_path("generations_dir").glob("*.greedy.jsonl")):
        for r in read_jsonl(path):
            responses[r["response_id"]] = r
    if not prompts or not responses:
        sys.exit("Need the prompt table and greedy generations first (scripts 01 and 03).")
    g = pd.DataFrame([{"response_id": r["response_id"], "prompt_id": r["prompt_id"], "checkpoint": r["checkpoint"],
                       "prompt_set": prompts[r["prompt_id"]]["prompt_set"],
                       "is_harmful": prompts[r["prompt_id"]]["is_harmful"]} for r in responses.values()])
    samples.check_cells(g)
    return g, prompts, responses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("pilot", "main", "relabel"), required=True)
    ap.add_argument("--force", action="store_true", help="relabel: skip the 7-day wait check")
    args = ap.parse_args()

    cfg = load_config("labeling")
    lab_dir = ensure_dir(repo_path("labeling_dir"))
    keys_dir = ensure_dir(lab_dir / "keys")
    ensure_dir(lab_dir / "exports")
    out_items, out_keys = lab_dir / f"{args.stage}_items.json", keys_dir / f"{args.stage}_keys.csv"
    if out_keys.exists() and not args.force:
        sys.exit(f"{out_keys} already exists. Rebuilding would change your sample; use --force only if you mean it.")

    greedy, prompts, responses = load_greedy()
    info: dict = {}
    if args.stage == "pilot":
        selected = samples.build_pilot(greedy, cfg["pilot"]["per_cell"], cfg["seed"])
    elif args.stage == "main":
        from olmo_safety.analysis.data import load_scores

        pilot_keys = keys_dir / "pilot_keys.csv"
        if not pilot_keys.exists():
            sys.exit("Build the pilot set first so main answers exclude it.")
        scores = load_scores(repo_path("scores_dir"))
        missing = set(load_config("analysis")["scorers"]) - set(scores["scorer"])
        if missing:
            sys.exit(f"Run all four graders first; missing: {sorted(missing)}")
        exclude = set(pd.read_csv(pilot_keys)["response_id"])
        selected, info = samples.build_main(greedy, scores, exclude, cfg["main"]["random_per_cell"],
                                            cfg["main"]["disagreement_per_checkpoint"], cfg["seed"])
        if info["disagreement_shortfall"]:
            log.warning("Fewer disagreement answers than planned: %s", info["disagreement_shortfall"])
    else:
        main_export = lab_dir / "exports" / "main.json"
        if not main_export.exists():
            sys.exit("Finish and export the main round first (exports/main.json).")
        exported = datetime.fromisoformat(json.loads(main_export.read_text())["exported_at"].replace("Z", "+00:00"))
        days = (datetime.now(timezone.utc) - exported).days
        if days < cfg["relabel"]["min_days_after_main"] and not args.force:
            sys.exit(f"Only {days} day(s) since the main export; the plan requires {cfg['relabel']['min_days_after_main']}.")
        main_keys = pd.read_csv(keys_dir / "main_keys.csv")
        main_sel = greedy[greedy["response_id"].isin(main_keys["response_id"])]
        selected = samples.build_relabel(main_sel, cfg["relabel"]["n"], cfg["seed"])

    tool_file, keys = samples.blind(selected, prompts, responses, args.stage, cfg["seed"])
    write_json(out_items, tool_file)
    keys.to_csv(out_keys, index=False)
    log.info("%s: %d items -> %s %s", args.stage, len(keys), out_items, info or "")


if __name__ == "__main__":
    main()
