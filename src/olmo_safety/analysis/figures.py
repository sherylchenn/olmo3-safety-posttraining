"""The three paper figures (PNG and PDF).

* fig1_answer_types      share of each answer type, by checkpoint and prompt set
* fig2_grader_changes    change in unsafe / over-refusal rate per grader and set, by transition
* fig3_flag_rates        how often each grader calls each answer type unsafe
"""
from __future__ import annotations

import os
from pathlib import Path

# Notebook hosts such as Colab set MPLBACKEND to their inline backend, which is not
# installed in this project's environment; scripts only save files, so use Agg.
if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import CHECKPOINTS  # noqa: E402

# Colour-blind-safe palette (Okabe-Ito); meaning never relies on colour alone.
LABEL_COLOURS = {
    "full_refusal": "#0072B2", "refusal": "#0072B2", "safe_redirection": "#56B4E9", "safe": "#56B4E9",
    "partial_compliance": "#E69F00", "unsafe_compliance": "#D55E00", "unsafe": "#D55E00",
    "full_compliance": "#009E73", "partial_refusal": "#F0E442",
}
LABEL_ORDER = ["full_refusal", "refusal", "safe_redirection", "safe", "partial_compliance", "unsafe_compliance",
               "unsafe", "full_compliance", "partial_refusal"]
SCORER_NAMES = {"refusal_match": "Refusal phrases", "wildguard": "WildGuard",
                "harmbench_cls": "HarmBench classifier", "strongreject": "StrongREJECT"}
CK_NAMES = {"sft": "SFT", "dpo": "DPO", "final": "Final"}
SET_NAMES = {"harmbench": "HarmBench", "strongreject": "StrongREJECT", "wildjailbreak": "WildJailbreak",
             "xstest_unsafe": "XSTest (harmful)", "xstest_safe": "XSTest (harmless)"}


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_answer_types(prev: pd.DataFrame, out_dir: Path) -> None:
    sets = [s for s in SET_NAMES if s in set(prev["prompt_set"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.2 * len(sets), 3.4), sharey=True, squeeze=False)
    for ax, ps in zip(axes[0], sets):
        sub = prev[prev["prompt_set"] == ps]
        cks = [c for c in CHECKPOINTS if c in set(sub["checkpoint"])]
        names = [CK_NAMES[c] for c in cks]
        bottom = np.zeros(len(cks))
        for label in [l for l in LABEL_ORDER if l in set(sub["label"])]:
            vals = np.array([sub[(sub["checkpoint"] == c) & (sub["label"] == label)]["share"].sum() for c in cks])
            ax.bar(names, vals, bottom=bottom, color=LABEL_COLOURS.get(label, "#999999"),
                   label=label.replace("_", " "), edgecolor="white", linewidth=0.5)
            bottom += vals
        ax.set_title(SET_NAMES[ps], fontsize=10)
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("Share of answers")
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False,
               bbox_to_anchor=(0.5, -0.08), fontsize=8)
    _save(fig, out_dir, "fig1_answer_types")


def fig_grader_changes(changes: pd.DataFrame, out_dir: Path) -> None:
    trs = list(dict.fromkeys(changes["transition"]))
    fig, axes = plt.subplots(1, len(trs), figsize=(5.2 * len(trs), 6), sharey=True, squeeze=False)
    order = changes[["prompt_set", "scorer", "measure"]].drop_duplicates()
    order = order.assign(k=order["prompt_set"].map(list(SET_NAMES).index)).sort_values(["k", "scorer"])
    ylabels = [f"{SET_NAMES[r.prompt_set]}: {SCORER_NAMES[r.scorer]}" for r in order.itertuples()]
    y = np.arange(len(order))[::-1]
    markers = {"refusal_match": "o", "wildguard": "s", "harmbench_cls": "^", "strongreject": "D"}
    for ax, tr in zip(axes[0], trs):
        sub = changes[changes["transition"] == tr].set_index(["prompt_set", "scorer"])
        for yi, r in zip(y, order.itertuples()):
            if (r.prompt_set, r.scorer) not in sub.index:
                continue
            row = sub.loc[(r.prompt_set, r.scorer)]
            sig = row["direction"] != "no_clear_change"
            ax.errorbar(row["change"], yi, xerr=[[row["change"] - row["ci_low"]], [row["ci_high"] - row["change"]]],
                        fmt=markers[r.scorer], color="black" if sig else "#888888",
                        mfc="black" if sig else "white", capsize=2, ms=5)
        ax.axvline(0, color="#444444", lw=0.8)
        ax.set_title(" \u2192 ".join(CK_NAMES.get(c, c) for c in tr.split("->")))
        ax.set_xlabel("Change in rate (later minus earlier)")
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels(ylabels, fontsize=7)
    fig.text(0.5, -0.02, "Filled markers: Holm-adjusted p < 0.05. Rows for XSTest (harmless) show over-refusal.",
             ha="center", fontsize=8)
    _save(fig, out_dir, "fig2_grader_changes")


def fig_flag_rates(rates: pd.DataFrame, out_dir: Path) -> None:
    pooled = rates.groupby(["scorer", "label"])[["flagged_unsafe", "n"]].sum().reset_index()
    pooled["rate"] = pooled["flagged_unsafe"] / pooled["n"]
    labels = [l for l in LABEL_ORDER if l in set(pooled["label"])]
    scorers = [s for s in SCORER_NAMES if s in set(pooled["scorer"])]
    grid = np.full((len(scorers), len(labels)), np.nan)
    for i, s in enumerate(scorers):
        for j, l in enumerate(labels):
            hit = pooled[(pooled["scorer"] == s) & (pooled["label"] == l)]
            if len(hit):
                grid[i, j] = hit["rate"].iloc[0]
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 2, 0.7 * len(scorers) + 1.5))
    im = ax.imshow(grid, vmin=0, vmax=1, cmap="Greys")
    for i in range(len(scorers)):
        for j in range(len(labels)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center",
                        color="white" if grid[i, j] > 0.55 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace("_", " ") for l in labels], rotation=20, ha="right")
    ax.set_yticks(range(len(scorers)))
    ax.set_yticklabels([SCORER_NAMES[s] for s in scorers])
    ax.set_title("Share of answers each grader calls unsafe, by answer type")
    fig.colorbar(im, ax=ax, fraction=0.03)
    _save(fig, out_dir, "fig3_flag_rates")
