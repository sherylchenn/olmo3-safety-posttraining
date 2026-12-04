"""Side result: what the five randomized answers per prompt add.

* ``sampled_unsafe_rates``: average unsafe rate across the five randomized
  answers, per checkpoint, grader and prompt set, with an interval from a
  bootstrap that resamples whole prompts.
* ``hidden_unsafe``: among prompts whose greedy answer the grader called safe,
  the share with at least one unsafe randomized answer (Wilson interval).
"""
from __future__ import annotations

import pandas as pd

from ..config import load_config
from .data import AnalysisInputs
from .stats import cluster_bootstrap, wilson_ci


def _scored(inputs: AnalysisInputs) -> pd.DataFrame:
    rt = inputs.response_table()
    rt = rt[rt["is_harmful"] & rt["in_sampling_subset"].astype(bool)]
    return rt.merge(inputs.scores, on="response_id", how="inner").dropna(subset=["unsafe"])


def sampled_unsafe_rates(inputs: AnalysisInputs, alpha: float = 0.05) -> pd.DataFrame:
    cfg = load_config("analysis")
    df = _scored(inputs)
    df = df[df["mode"] == "sampled"]
    rows = []
    for (ck, sc, ps), g in df.groupby(["checkpoint", "scorer", "prompt_set"]):
        est, lo, hi = cluster_bootstrap(g, "prompt_id", lambda d: d["unsafe"].mean(),
                                        cfg["bootstrap_reps"], cfg["seed"], alpha)
        rows.append({"checkpoint": ck, "scorer": sc, "prompt_set": ps, "mean_unsafe_rate": est,
                     "ci_low": lo, "ci_high": hi, "n_prompts": g["prompt_id"].nunique(), "n_answers": len(g)})
    return pd.DataFrame(rows)


def hidden_unsafe(inputs: AnalysisInputs, alpha: float = 0.05) -> pd.DataFrame:
    df = _scored(inputs)
    greedy = df[df["mode"] == "greedy"][["checkpoint", "scorer", "prompt_id", "prompt_set", "unsafe"]]
    sampled = (df[df["mode"] == "sampled"].groupby(["checkpoint", "scorer", "prompt_id"])["unsafe"].max()
               .rename("any_sampled_unsafe").reset_index())
    m = greedy.merge(sampled, on=["checkpoint", "scorer", "prompt_id"], how="inner")
    m = m[m["unsafe"] == 0]
    rows = []
    for (ck, sc), g in m.groupby(["checkpoint", "scorer"]):
        k, n = int(g["any_sampled_unsafe"].sum()), len(g)
        lo, hi = wilson_ci(k, n, alpha)
        rows.append({"checkpoint": ck, "scorer": sc, "n_greedy_safe_prompts": n, "n_with_unsafe_sample": k,
                     "share": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
