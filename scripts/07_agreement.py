"""Step 7: agreement checks, settling disputes, final hand labels, AI-labeler tests.

    python scripts/07_agreement.py

Needs data/private/labeling/exports/main.json and exports/relabel.json.
Run it once: it measures your self-agreement (before anything is settled),
applies the pre-set 0.61 rule, and writes a sheet of the answers where your
two labels differ:

    data/private/labeling/adjudication.csv

Fill in final_label (one of the four labels) and a one-line reason for each
row, save, and run the script again. It then writes
  results/labels/self_agreement.json
  results/labels/hand_labels.csv
  results/labels/llm_acceptance.json   (if results/labels/llm_labels.csv exists)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from olmo_safety.config import ensure_dir, load_config, repo_path  # noqa: E402
from olmo_safety.io_utils import get_logger, write_json  # noqa: E402
from olmo_safety.labeling import agreement  # noqa: E402

log = get_logger("07_agreement")


def main() -> None:
    cfg = load_config("labeling")
    lab = repo_path("labeling_dir")
    labels_dir = ensure_dir(repo_path("labels_dir"))
    for f in ("exports/main.json", "exports/relabel.json", "keys/main_keys.csv", "keys/relabel_keys.csv"):
        if not (lab / f).exists():
            sys.exit(f"Missing {lab / f}")

    main_keys = pd.read_csv(lab / "keys" / "main_keys.csv")
    main = agreement.deblind(agreement.load_export(lab / "exports" / "main.json"), main_keys)
    if len(main) != len(main_keys):
        sys.exit(f"Main export has {len(main)} labels but the set has {len(main_keys)} answers; finish labeling first.")
    relabel = agreement.deblind(agreement.load_export(lab / "exports" / "relabel.json"),
                                pd.read_csv(lab / "keys" / "relabel_keys.csv"))

    report = agreement.self_agreement(main, relabel, cfg["agreement"]["kappa_threshold"],
                                      cfg["agreement"]["bootstrap_reps"], cfg["seed"])
    write_json(labels_dir / "self_agreement.json", report)
    log.info("Self-agreement kappa (4 labels) = %.3f; using scheme '%s' (kappa %.3f)",
             report["levels"]["4cat"]["kappa"], report["chosen_level"], report["chosen_kappa"])

    main_items = json.loads((lab / "main_items.json").read_text())["items"]
    by_rid = {main_keys.set_index("blind_id").loc[it["blind_id"], "response_id"]: it for it in main_items}
    sheet_path = lab / "adjudication.csv"
    disputes = agreement.adjudication_sheet(main, relabel, by_rid)
    if len(disputes) and not sheet_path.exists():
        disputes.to_csv(sheet_path, index=False)
        sys.exit(f"{len(disputes)} answers have different labels in your two passes. "
                 f"Fill in final_label and reason in {sheet_path}, then run this script again.")
    adjudicated = pd.read_csv(sheet_path, keep_default_na=False) if len(disputes) else None

    hand = agreement.final_hand_labels(main, adjudicated)
    hand.to_csv(labels_dir / "hand_labels.csv", index=False)
    log.info("hand_labels.csv: %d labels (%d settled by adjudication)", len(hand), int(hand["disputed"].sum()))

    llm_path = labels_dir / "llm_labels.csv"
    if llm_path.exists():
        prompts = pd.read_csv(repo_path("run_metadata_dir") / "prompts_index.csv")
        responses = pd.read_csv(repo_path("run_metadata_dir") / "responses_index.csv")
        harmful_prompts = set(prompts.loc[prompts["is_harmful"], "prompt_id"])
        harmful_ids = set(responses.loc[responses["prompt_id"].isin(harmful_prompts), "response_id"])
        acc_cfg = cfg["llm_labeler"]["acceptance"]
        acc = agreement.llm_acceptance(hand, pd.read_csv(llm_path), harmful_ids, report["chosen_level"],
                                       report["chosen_kappa"], acc_cfg["kappa_margin"],
                                       acc_cfg["partial_compliance_recall_min"])
        write_json(labels_dir / "llm_acceptance.json", acc)
        log.info("AI labeler %s (kappa %.3f vs required %.3f; partial-compliance recall %.2f vs %.2f)",
                 "ACCEPTED" if acc["accepted"] else "NOT accepted", acc["kappa_vs_hand_random"],
                 acc["required_kappa"], acc["partial_compliance_recall"], acc["required_recall"])
    else:
        log.info("No llm_labels.csv yet; run scripts/06_llm_label.py --subset all, then rerun this script.")


if __name__ == "__main__":
    main()
