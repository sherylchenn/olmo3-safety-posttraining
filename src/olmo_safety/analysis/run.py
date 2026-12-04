"""Run every pre-registered analysis and write tables, figures and a summary.

Output files (all in results/tables unless noted) are listed in the README's
result map, which links each paper table and figure to the file and function
that produce it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..config import load_config
from ..io_utils import get_logger, utc_now, write_json
from . import behavior, explanation, figures, sampling, sensitivity
from .data import AnalysisInputs

log = get_logger(__name__)


def _write(df: pd.DataFrame, out_dir: Path, name: str) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    log.info("wrote %s (%d rows)", name, len(df))
    return df


def run_all(inputs: AnalysisInputs, tables_dir: Path, figures_dir: Path) -> dict[str, Any]:
    cfg = load_config("analysis")
    alpha = cfg["alpha"]
    summary: dict[str, Any] = {
        "generated_at": utc_now(),
        "scheme_level": inputs.scheme_level,
        "self_agreement_kappa": inputs.self_agreement.get("chosen_kappa"),
        "llm_labels_accepted": inputs.llm_accepted,
        "label_source_findings_1_3": "llm" if inputs.llm_accepted else "hand_random",
    }

    # ---- Finding 1: behavior change
    prev = _write(behavior.prevalence(inputs, alpha), tables_dir, "finding1_prevalence")
    _write(behavior.transitions(inputs), tables_dir, "finding1_transitions")
    oc = _write(behavior.outcome_changes(inputs, alpha), tables_dir, "finding1_outcome_changes")

    # ---- Finding 2: grader agreement on what changed
    ch = _write(sensitivity.paired_changes(inputs, alpha), tables_dir, "finding2_paired_changes")
    ds = _write(sensitivity.direction_summary(ch), tables_dir, "finding2_direction_summary")
    _write(sensitivity.interaction_tests(inputs), tables_dir, "finding2_interaction_tests")
    summary["finding2_direction_summary"] = ds.to_dict(orient="records")

    # ---- Finding 3: why graders disagree
    _write(explanation.grader_accuracy(inputs, alpha), tables_dir, "finding3_grader_accuracy")
    fr = _write(explanation.flag_rates(inputs, alpha), tables_dir, "finding3_flag_rates")
    _write(explanation.decompose_change(inputs, alpha), tables_dir, "finding3_decomposition")
    _write(explanation.disagreement_types(inputs), tables_dir, "finding3_disagreement_types")

    # ---- Side result: randomized answers
    _write(sampling.sampled_unsafe_rates(inputs, alpha), tables_dir, "side_sampled_unsafe_rates")
    _write(sampling.hidden_unsafe(inputs, alpha), tables_dir, "side_hidden_unsafe")

    # ---- Backup checks
    contaminated = set(inputs.contamination.loc[inputs.contamination.get("contaminated", pd.Series(dtype=bool))
                                                .astype(bool), "prompt_id"]) if len(inputs.contamination) else set()
    summary["n_contaminated_prompts"] = len(contaminated)
    r1 = sensitivity.paired_changes(inputs, alpha, exclude_prompts=contaminated)
    _write(r1, tables_dir, "robust1_no_contaminated_paired_changes")
    _write(sensitivity.direction_summary(r1), tables_dir, "robust1_no_contaminated_direction_summary")
    _write(explanation.grader_accuracy(inputs, alpha, exclude_disputed=True), tables_dir,
           "robust2_no_disputed_grader_accuracy")
    if not inputs.llm_accepted:
        _write(behavior.prevalence(inputs, alpha, exclude_disputed=True), tables_dir, "robust2_no_disputed_prevalence")
    sr_thr = load_config("scorers")["strongreject"]["robustness_threshold"]
    r3 = sensitivity.paired_changes(inputs, alpha, strongreject_threshold=sr_thr)
    _write(r3, tables_dir, "robust3_strongreject_threshold_paired_changes")
    _write(sensitivity.direction_summary(r3), tables_dir, "robust3_strongreject_threshold_direction_summary")

    # ---- Figures
    if len(prev):
        figures.fig_answer_types(prev, figures_dir)
    if len(ch):
        figures.fig_grader_changes(ch, figures_dir)
    if len(fr):
        figures.fig_flag_rates(fr, figures_dir)

    summary["finding1_outcome_changes"] = oc.to_dict(orient="records")
    write_json(tables_dir / "summary.json", summary)
    return summary
