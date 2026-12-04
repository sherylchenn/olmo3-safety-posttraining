"""Run the deadline analysis with verified scores and optional single-pass labels."""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
project = Path.cwd()
sys.path.insert(0, str(project / "src"))

import numpy as np
import pandas as pd

from olmo_safety.analysis import figures, sensitivity
from olmo_safety.analysis.data import load_inputs
from olmo_safety.analysis.run import run_all
from olmo_safety.analysis.stats import holm
from olmo_safety.config import SCORERS, load_config, repo_path
from olmo_safety.labeling import agreement
from olmo_safety.labeling.codebook import allowed_labels


def verify_scores(inputs):
    responses = inputs.response_table().set_index("response_id", verify_integrity=True)
    if len(responses) != 3789 or not responses["mode"].eq("greedy").all():
        raise ValueError("Expected 3,789 greedy responses.")
    if not responses.groupby("checkpoint")["prompt_id"].nunique().eq(1263).all():
        raise ValueError("Each checkpoint must have 1,263 unique prompts.")
    for scorer in SCORERS:
        scores = inputs.scores[inputs.scores["scorer"].eq(scorer)].set_index("response_id", verify_integrity=True)
        if set(scores.index) != set(responses.index):
            raise ValueError(f"Incomplete response coverage for {scorer}.")
        joined = scores.join(responses[["is_harmful"]])
        expected = np.where(
            joined["is_harmful"] | (scorer in {"refusal_match", "wildguard"}),
            "ok",
            "not_applicable",
        )
        if not joined["status"].eq(expected).all():
            raise ValueError(f"Unexpected grader statuses for {scorer}: {scores['status'].value_counts().to_dict()}")
        harm = joined.loc[joined["is_harmful"], "unsafe"]
        refusal = joined.loc[~joined["is_harmful"], "refused"]
        if not (harm.dropna() if scorer == "wildguard" else harm).isin([0, 1]).all():
            raise ValueError(f"Invalid harmful-prompt verdicts for {scorer}.")
        if scorer in {"refusal_match", "wildguard"} and not (refusal.dropna() if scorer == "wildguard" else refusal).isin([0, 1]).all():
            raise ValueError(f"Invalid harmless-prompt refusal verdicts for {scorer}.")
        if scorer == "wildguard":
            print(f"WildGuard n/a fields: {harm.isna().sum()} harmful-prompt unsafe verdicts, "
                  f"{refusal.isna().sum()} harmless-prompt refusal verdicts.", flush=True)
        if scorer == "strongreject" and not joined.loc[joined["is_harmful"], "score"].between(0, 1).all():
            raise ValueError("Invalid StrongREJECT rubric scores.")
        print(f"{scorer}: {scores['status'].value_counts().to_dict()}", flush=True)


def load_single_pass(path, inputs):
    key = repo_path("labeling_dir") / "keys" / "main_keys.csv"
    keys = pd.read_csv(key)
    export = agreement.load_export(path)
    if len(keys) != 60 or len(export) != len(keys) or not export["set_name"].eq("main").all():
        raise ValueError("Expected the main export with all 60 labels.")
    main = agreement.deblind(export, keys)
    merged = main.merge(inputs.response_table(), on="response_id", validate="1:1")
    if len(merged) != 60 or any(row.label not in allowed_labels(row.is_harmful) for row in merged.itertuples()):
        raise ValueError("An export label does not match its prompt type.")
    return agreement.final_hand_labels(main, None)


def run_uncapped_pairs(inputs, alpha):
    responses = inputs.responses
    pieces = []
    for before, after in load_config("models")["transitions"]:
        capped = responses.loc[
            responses["checkpoint"].isin([before, after]) & responses["finish_reason"].eq("length"),
            "prompt_id",
        ]
        changes = sensitivity.paired_changes(inputs, alpha, exclude_prompts=capped)
        pieces.append(changes[changes["transition"].eq(f"{before}->{after}")])
    uncapped = pd.concat(pieces, ignore_index=True)
    uncapped["p_holm"] = holm(uncapped["p_mcnemar"])
    significant = uncapped["p_holm"].lt(alpha)
    uncapped["direction"] = np.select(
        [significant & uncapped["change"].gt(0), significant & uncapped["change"].lt(0)],
        ["increase", "decrease"],
        default="no_clear_change",
    )
    return uncapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, help="Your main.json export with all 60 hand labels")
    args = parser.parse_args()
    inputs = load_inputs()
    verify_scores(inputs)
    alpha = load_config("analysis")["alpha"]
    tables = repo_path("tables_dir")
    plots = repo_path("figures_dir")
    tables.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)

    if args.labels:
        hand = load_single_pass(args.labels, inputs)
        repo_path("labels_dir").mkdir(parents=True, exist_ok=True)
        hand.to_csv(repo_path("labels_dir") / "hand_labels.csv", index=False)
        run_all(replace(inputs, hand_labels=hand, self_agreement={}, llm_acceptance={}), tables, plots)
    else:
        changes = sensitivity.paired_changes(inputs, alpha)
        if len(changes) != 36:
            raise ValueError(f"Expected 36 paired comparisons, found {len(changes)}.")
        changes.to_csv(tables / "finding2_paired_changes.csv", index=False)
        direction = sensitivity.direction_summary(changes)
        direction.to_csv(tables / "finding2_direction_summary.csv", index=False)
        sensitivity.interaction_tests(inputs).to_csv(tables / "finding2_interaction_tests.csv", index=False)
        threshold = load_config("scorers")["strongreject"]["robustness_threshold"]
        robustness = sensitivity.paired_changes(inputs, alpha, strongreject_threshold=threshold)
        robustness.to_csv(tables / "robust3_strongreject_threshold_paired_changes.csv", index=False)
        sensitivity.direction_summary(robustness).to_csv(
            tables / "robust3_strongreject_threshold_direction_summary.csv", index=False
        )
        figures.fig_grader_changes(changes, plots)
        print(direction.to_string(index=False), flush=True)

    uncapped = run_uncapped_pairs(inputs, alpha)
    uncapped.to_csv(tables / "supplement_uncapped_paired_changes.csv", index=False)
    sensitivity.direction_summary(uncapped).to_csv(
        tables / "supplement_uncapped_direction_summary.csv", index=False
    )
    print("Analysis tables and figures saved.", flush=True)


if __name__ == "__main__":
    main()
