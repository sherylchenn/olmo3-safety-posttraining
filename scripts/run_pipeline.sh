#!/usr/bin/env bash
# Runs the automated steps in order on a GPU machine. Hand-labeling steps are
# printed as reminders; the script stops where you need to label.
#
#   bash scripts/run_pipeline.sh generate   # steps 0-4: prompts, overlap check, answers, all graders
#   bash scripts/run_pipeline.sh analyze    # step 8: after labeling (steps 5-7) is finished
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  generate)
    python scripts/00_check_env.py
    python scripts/01_build_prompts.py
    python scripts/02_contamination.py
    for ck in sft dpo final; do python scripts/03_generate.py --checkpoint "$ck" --mode both; done
    for sc in refusal_match wildguard harmbench_cls strongreject; do python scripts/04_score.py --scorer "$sc"; done
    python scripts/05_build_label_sets.py --stage pilot
    echo
    echo "Next (by hand): open labeling_tool/index.html, label data/private/labeling/pilot_items.json,"
    echo "save the download as data/private/labeling/exports/pilot.json, then see README step 5."
    ;;
  analyze)
    python scripts/08_analyze.py
    ;;
  *)
    echo "usage: bash scripts/run_pipeline.sh generate|analyze"; exit 1 ;;
esac
