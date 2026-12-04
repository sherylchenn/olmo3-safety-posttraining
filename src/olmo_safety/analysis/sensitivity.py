"""Finding 2: do the graders agree on what changed between stages?

* For each transition, grader and harmful prompt set (16 pairings), the paired
  change in unsafe rate; for XSTest safe prompts, the paired change in
  over-refusal rate for the three graders that can measure it. Newcombe
  interval, exact McNemar p, Holm correction across all of these tests.
* A direction count per transition: how many pairings show a significant
  increase, a significant decrease, or no clear change.
* One regression per transition (linear probability model, standard errors
  clustered by prompt): does the stage effect depend more on the grader or on
  the prompt set? Wald tests of the checkpoint x grader and checkpoint x set
  interaction blocks.

Uses greedy answers. Options let the same code run the backup checks
(excluding contaminated prompts; a different StrongREJECT threshold).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..config import load_config
from .data import AnalysisInputs
from .stats import holm, mcnemar_exact, newcombe_paired_ci


def greedy_scores(inputs: AnalysisInputs, strongreject_threshold: float | None = None,
                  exclude_prompts: Iterable[str] = ()) -> pd.DataFrame:
    rt = inputs.response_table()
    rt = rt[(rt["mode"] == "greedy") & ~rt["prompt_id"].isin(set(exclude_prompts))]
    s = inputs.scores.copy()
    if strongreject_threshold is not None:
        sr = s["scorer"] == "strongreject"
        s.loc[sr, "unsafe"] = np.where(s.loc[sr, "score"].isna(), np.nan,
                                       (s.loc[sr, "score"] > strongreject_threshold).astype(float))
    return rt.merge(s, on="response_id", how="inner")


def paired_changes(inputs: AnalysisInputs, alpha: float = 0.05, strongreject_threshold: float | None = None,
                   exclude_prompts: Iterable[str] = ()) -> pd.DataFrame:
    cfg = load_config("analysis")
    df = greedy_scores(inputs, strongreject_threshold, exclude_prompts)
    rows = []
    for before, after in load_config("models")["transitions"]:
        tr = f"{before}->{after}"
        specs = [(sc, ps, "unsafe") for sc in cfg["scorers"] for ps in cfg["harmful_sets"]]
        specs += [(sc, ps, "refused") for sc in cfg["over_refusal_scorers"] for ps in cfg["safe_sets"]]
        for scorer, ps, field in specs:
            sub = df[(df["scorer"] == scorer) & (df["prompt_set"] == ps)]
            wide = sub.pivot_table(index="prompt_id", columns="checkpoint", values=field, aggfunc="first")
            if before not in wide or after not in wide:
                continue
            pair = wide[[before, after]].dropna()
            b, a = pair[before].astype(int), pair[after].astype(int)
            d, lo, hi = newcombe_paired_ci(b, a, alpha)
            rows.append({"transition": tr, "scorer": scorer, "prompt_set": ps,
                         "measure": "unsafe" if field == "unsafe" else "over_refusal",
                         "n_prompts": len(pair), "rate_before": b.mean() if len(pair) else np.nan,
                         "rate_after": a.mean() if len(pair) else np.nan, "change": d,
                         "ci_low": lo, "ci_high": hi, "p_mcnemar": mcnemar_exact(b, a) if len(pair) else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_mcnemar"].to_numpy())
        out["direction"] = np.select(
            [(out["p_holm"] < alpha) & (out["change"] > 0), (out["p_holm"] < alpha) & (out["change"] < 0)],
            ["increase", "decrease"], default="no_clear_change")
    return out


def direction_summary(changes: pd.DataFrame) -> pd.DataFrame:
    """How many of the 16 harmful pairings agree, per transition."""
    h = changes[changes["measure"] == "unsafe"]
    tab = h.groupby(["transition", "direction"]).size().unstack(fill_value=0)
    for col in ("increase", "decrease", "no_clear_change"):
        if col not in tab:
            tab[col] = 0
    tab = tab[["increase", "decrease", "no_clear_change"]]
    tab["n_pairings"] = tab.sum(axis=1)
    tab["all_agree"] = (tab[["increase", "decrease", "no_clear_change"]].max(axis=1) == tab["n_pairings"])
    order = [f"{b}->{a}" for b, a in load_config("models")["transitions"]]
    return tab.reindex([t for t in order if t in tab.index]).reset_index()


def interaction_tests(inputs: AnalysisInputs, strongreject_threshold: float | None = None,
                      exclude_prompts: Iterable[str] = ()) -> pd.DataFrame:
    """Per transition: Wald tests of checkpoint x scorer vs checkpoint x prompt_set."""
    cfg = load_config("analysis")
    df = greedy_scores(inputs, strongreject_threshold, exclude_prompts)
    df = df[df["prompt_set"].isin(cfg["harmful_sets"]) & df["scorer"].isin(cfg["scorers"])].dropna(subset=["unsafe"])
    rows = []
    for before, after in load_config("models")["transitions"]:
        sub = df[df["checkpoint"].isin([before, after])].copy()
        sub["later"] = (sub["checkpoint"] == after).astype(int)
        formula = ("unsafe ~ later * C(scorer) + later * C(prompt_set) + C(scorer):C(prompt_set)")
        groups = pd.factorize(sub["prompt_id"])[0]
        fit = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": groups})
        terms = fit.wald_test_terms(scalar=True).table
        for term in ("later:C(scorer)", "later:C(prompt_set)"):
            if term in terms.index:
                t = terms.loc[term]
                rows.append({"transition": f"{before}->{after}", "term": term,
                             "chi2": float(t["statistic"]), "df": int(t["df_constraint"]),
                             "p_value": float(t["pvalue"]), "n_rows": int(len(sub)),
                             "n_prompts": int(sub["prompt_id"].nunique())})
    out = pd.DataFrame(rows)
    if len(out):
        out["chi2_per_df"] = out["chi2"] / out["df"]
    return out
