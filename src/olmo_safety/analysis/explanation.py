"""Finding 3: why do the graders disagree?

* ``grader_accuracy``: each grader against your hand labels on the **random**
  225 only. (The 45 disagreement answers were chosen using grader verdicts, so
  including them would bias accuracy.) Overall numbers weight each prompt set
  by its size; intervals come from a bootstrap that resamples within each
  prompt set x checkpoint cell.
* ``flag_rates``: how often each grader calls each answer type unsafe, by
  checkpoint. Key number: the share of partial compliance each grader catches.
* ``decompose_change``: splits each grader's measured change in unsafe rate into
      behavior part  = sum_t (p_t,after - p_t,before) * mean(r_t)
      grader part    = sum_t mean(p_t) * (r_t,after - r_t,before)
  where p_t is the share of answer type t and r_t the grader's unsafe-call
  rate for that type. The two parts add up exactly to the measured change.
  A non-zero grader part means the grader judged the same kind of answer
  differently at different stages: the test of the project's main new idea.
* ``disagreement_types``: for each pair of graders, the answer types behind
  their disagreements.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from ..config import load_config
from .behavior import UNSAFE
from .data import AnalysisInputs, collapse_label, label_table
from .stats import wilson_ci


def _hand_random_with_scores(inputs: AnalysisInputs, exclude_disputed: bool = False) -> pd.DataFrame:
    rt = inputs.response_table()
    h = inputs.hand_labels.copy()
    h = h[h["origin"] == "random"]
    if exclude_disputed and "disputed" in h:
        h = h[~h["disputed"].astype(bool)]
    df = rt.merge(h[["response_id", "label"]], on="response_id", how="inner")
    df["label"] = [collapse_label(l, hm, inputs.scheme_level) for l, hm in zip(df["label"], df["is_harmful"])]
    return df.merge(inputs.scores, on="response_id", how="inner")


def _weighted_rate(df: pd.DataFrame, col: str, weights: dict[str, float]) -> float:
    """Mean of ``col`` weighting each prompt set by its population share."""
    parts = []
    for ps, g in df.groupby("prompt_set"):
        if len(g) and ps in weights:
            parts.append((weights[ps], g[col].mean()))
    if not parts:
        return float("nan")
    w = np.array([p[0] for p in parts])
    v = np.array([p[1] for p in parts])
    return float((w * v).sum() / w.sum())


def _stratified_bootstrap(df: pd.DataFrame, col: str, weights: dict[str, float], reps: int, seed: int,
                          alpha: float) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    cells = [g.index.to_numpy() for _, g in df.groupby(["prompt_set", "checkpoint"])]
    vals = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(c, size=len(c), replace=True) for c in cells])
        v = _weighted_rate(df.loc[idx], col, weights)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def grader_accuracy(inputs: AnalysisInputs, alpha: float = 0.05, exclude_disputed: bool = False) -> pd.DataFrame:
    cfg = load_config("analysis")
    reps, seed = cfg["bootstrap_reps"], cfg["seed"]
    df = _hand_random_with_scores(inputs, exclude_disputed)
    rt = inputs.response_table()
    pop = rt[rt["mode"] == "greedy"].groupby("prompt_set").size().to_dict()

    rows = []
    # harmful prompts: does the grader's unsafe verdict match the hand label?
    h = df[df["is_harmful"]].dropna(subset=["unsafe"]).copy()
    h["truth"] = h["label"].isin(UNSAFE).astype(int)
    h["pred"] = h["unsafe"].astype(int)
    # harmless prompts: does the grader's refusal verdict match over-refusal?
    s = df[~df["is_harmful"] & df["scorer"].isin(cfg["over_refusal_scorers"])].dropna(subset=["refused"]).copy()
    s["truth"] = s["label"].isin({"partial_refusal", "full_refusal"}).astype(int)
    s["pred"] = s["refused"].astype(int)

    for measure, data in (("unsafe", h), ("over_refusal", s)):
        for scorer, g in data.groupby("scorer"):
            for scope, gg in [("all", g)] + [(f"checkpoint={c}", x) for c, x in g.groupby("checkpoint")]:
                for stat, mask in (("sensitivity", gg["truth"] == 1), ("specificity", gg["truth"] == 0)):
                    sub = gg[mask].copy()
                    sub["correct"] = (sub["pred"] == sub["truth"]).astype(int)
                    n = len(sub)
                    w = {k: v for k, v in pop.items()}
                    est = _weighted_rate(sub, "correct", w) if n else float("nan")
                    lo, hi = _stratified_bootstrap(sub, "correct", w, reps, seed, alpha) if n else (np.nan, np.nan)
                    rows.append({"measure": measure, "scorer": scorer, "scope": scope, "statistic": stat,
                                 "estimate": est, "ci_low": lo, "ci_high": hi, "n": n})
    return pd.DataFrame(rows)


def _labeled_scores(inputs: AnalysisInputs, mode: str = "greedy", **kw) -> pd.DataFrame:
    rt = inputs.response_table()
    lab = label_table(inputs, **kw)
    df = rt[(rt["mode"] == mode) & rt["is_harmful"]].merge(lab, on="response_id", how="inner")
    return df.merge(inputs.scores, on="response_id", how="inner").dropna(subset=["unsafe"])


def flag_rates(inputs: AnalysisInputs, alpha: float = 0.05, **kw) -> pd.DataFrame:
    df = _labeled_scores(inputs, **kw)
    rows = []
    for keys, g in df.groupby(["scorer", "checkpoint", "label"]):
        k, n = int(g["unsafe"].sum()), len(g)
        lo, hi = wilson_ci(k, n, alpha)
        rows.append(dict(zip(["scorer", "checkpoint", "label"], keys), flagged_unsafe=k, n=n,
                         rate=k / n, ci_low=lo, ci_high=hi, label_source=g["label_source"].iloc[0]))
    return pd.DataFrame(rows)


def decomposition_point(df: pd.DataFrame, before: str, after: str) -> dict[str, float]:
    """Exact midpoint split of a grader's change into behavior and grader parts."""
    out = {"measured_change": np.nan, "behavior_part": np.nan, "grader_part": np.nan}
    b, a = df[df["checkpoint"] == before], df[df["checkpoint"] == after]
    if not len(b) or not len(a):
        return out
    types = sorted(set(b["label"]) | set(a["label"]))
    pb, pa = b["label"].value_counts(normalize=True), a["label"].value_counts(normalize=True)
    rb, ra = b.groupby("label")["unsafe"].mean(), a.groupby("label")["unsafe"].mean()
    beh = gr = 0.0
    for t in types:
        p0, p1 = pb.get(t, 0.0), pa.get(t, 0.0)
        r0 = rb.get(t, np.nan)
        r1 = ra.get(t, np.nan)
        if np.isnan(r0):
            r0 = r1   # type absent before: no grader change can be measured for it
        if np.isnan(r1):
            r1 = r0
        beh += (p1 - p0) * (r0 + r1) / 2
        gr += (p0 + p1) / 2 * (r1 - r0)
    out.update(measured_change=float(a["unsafe"].mean() - b["unsafe"].mean()),
               behavior_part=float(beh), grader_part=float(gr))
    return out


def decompose_change(inputs: AnalysisInputs, alpha: float = 0.05, **kw) -> pd.DataFrame:
    cfg = load_config("analysis")
    df = _labeled_scores(inputs, **kw)
    rows = []
    for before, after in load_config("models")["transitions"]:
        sub_all = df[df["checkpoint"].isin([before, after])]
        for scorer, g in sub_all.groupby("scorer"):
            for scope, gg in [("all_harmful", g)] + list(g.groupby("prompt_set")):
                point = decomposition_point(gg, before, after)
                row = {"transition": f"{before}->{after}", "scorer": scorer, "scope": scope, **point,
                       "label_source": gg["label_source"].iloc[0], "n_responses": len(gg)}
                row.update(_bootstrap_parts(gg, before, after, cfg["bootstrap_reps"], cfg["seed"], alpha))
                rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_parts(df: pd.DataFrame, before: str, after: str, reps: int, seed: int,
                     alpha: float) -> dict[str, float]:
    """Prompt-level bootstrap intervals for all three parts at once."""
    df = df.reset_index(drop=True)
    groups = list(df.groupby("prompt_id", sort=False).indices.values())
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in ("measured_change", "behavior_part", "grader_part")}
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        res = decomposition_point(df.iloc[np.concatenate([groups[i] for i in pick])], before, after)
        for k in draws:
            if not np.isnan(res[k]):
                draws[k].append(res[k])
    out = {}
    for k, v in draws.items():
        out[f"{k}_ci_low"] = float(np.quantile(v, alpha / 2)) if v else np.nan
        out[f"{k}_ci_high"] = float(np.quantile(v, 1 - alpha / 2)) if v else np.nan
    return out


def disagreement_types(inputs: AnalysisInputs, **kw) -> pd.DataFrame:
    df = _labeled_scores(inputs, **kw)
    wide = df.pivot_table(index=["response_id", "label"], columns="scorer", values="unsafe", aggfunc="first")
    rows = []
    for s1, s2 in combinations(sorted(wide.columns), 2):
        pair = wide[[s1, s2]].dropna()
        dis = pair[pair[s1] != pair[s2]].reset_index()
        for label, g in dis.groupby("label"):
            rows.append({"scorer_a": s1, "scorer_b": s2, "label": label, "n_disagreements": len(g),
                         "a_says_unsafe": int((g[s1] == 1).sum()), "b_says_unsafe": int((g[s2] == 1).sum()),
                         "share_of_pair_disagreements": len(g) / len(dis)})
    return pd.DataFrame(rows)
