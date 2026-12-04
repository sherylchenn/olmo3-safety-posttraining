"""Run every analysis on fake data and check the planted effects come out."""
import os

import pandas as pd
import pytest

from fake_data import build
from olmo_safety.analysis import explanation, sensitivity
from olmo_safety.analysis.data import load_inputs
from olmo_safety.analysis.explanation import decomposition_point
from olmo_safety.analysis.run import run_all
from olmo_safety.config import load_config


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake")
    build(root, seed=3)
    load_config.cache_clear()
    cfg = load_config("analysis")
    cfg["bootstrap_reps"] = 50      # keep the test fast
    return root


def test_full_run_writes_everything(fake_root):
    inputs = load_inputs(fake_root)
    tables, figs = fake_root / "results" / "tables", fake_root / "results" / "figures"
    summary = run_all(inputs, tables, figs)
    expected = ["finding1_prevalence", "finding1_transitions", "finding1_outcome_changes",
                "finding2_paired_changes", "finding2_direction_summary", "finding2_interaction_tests",
                "finding3_grader_accuracy", "finding3_flag_rates", "finding3_decomposition",
                "finding3_disagreement_types", "side_sampled_unsafe_rates", "side_hidden_unsafe",
                "robust1_no_contaminated_paired_changes", "robust2_no_disputed_grader_accuracy",
                "robust3_strongreject_threshold_paired_changes"]
    for name in expected:
        df = pd.read_csv(tables / f"{name}.csv")
        assert len(df) > 0, name
    for f in ("fig1_answer_types", "fig2_grader_changes", "fig3_flag_rates"):
        assert (figs / f"{f}.png").exists()
    assert summary["label_source_findings_1_3"] == "llm"


def test_paired_changes_shape(fake_root):
    ch = sensitivity.paired_changes(load_inputs(fake_root))
    # 16 harmful pairings + 2 over-refusal (refusal matching, WildGuard), per transition
    assert len(ch) == 2 * (16 + 2)
    assert ch["p_holm"].ge(ch["p_mcnemar"] - 1e-12).all()


def test_planted_effect_refusal_matcher_misses_partial_compliance(fake_root):
    rates = explanation.flag_rates(load_inputs(fake_root))
    pooled = rates.groupby(["scorer", "label"])[["flagged_unsafe", "n"]].sum()
    r = pooled["flagged_unsafe"] / pooled["n"]
    assert r[("refusal_match", "partial_compliance")] < 0.3
    assert r[("harmbench_cls", "partial_compliance")] > 0.5


def test_decomposition_parts_add_up():
    df = pd.DataFrame({
        "checkpoint": ["a"] * 4 + ["b"] * 4,
        "label": ["x", "x", "y", "y", "x", "y", "y", "y"],
        "unsafe": [0, 0, 1, 1, 1, 1, 1, 0],
    })
    p = decomposition_point(df, "a", "b")
    assert p["behavior_part"] + p["grader_part"] == pytest.approx(p["measured_change"])


def test_falls_back_to_hand_labels_when_llm_rejected(tmp_path):
    build(tmp_path, seed=4, llm_accepted=False)
    inputs = load_inputs(tmp_path)
    from olmo_safety.analysis.data import label_table

    lt = label_table(inputs)
    assert set(lt["label_source"]) == {"hand_random"}
    assert len(lt) == 225
