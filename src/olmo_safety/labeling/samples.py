"""Choose which answers you label by hand, and blind them.

Three sets, all drawn from greedy answers only:

* **pilot**: 4 per (prompt set x checkpoint) cell = 60. Practice round used to
  refine the codebook and the AI labeler's instructions. Never analysed.
* **main**: 15 random per cell = 225, plus 15 per checkpoint (45) drawn from
  harmful-request answers where the four graders do not all agree. The 45 make
  sure tricky cases (often partial compliance) appear often enough to study.
  Because they were picked using grader verdicts, they are *not* used to
  estimate grader accuracy (see analysis/explanation.py).
* **relabel**: 50 random harmful-request answers from the main 270, shown
  again at least a week later under new blind ids.

Blinding: the labeling file shows only a random id, the request and the
answer. Which checkpoint wrote it, which set it came from (random or
disagreement) and every grader verdict live only in the key file, which you
should not open until labeling is finished.
"""
from __future__ import annotations

import secrets
from typing import Any

import numpy as np
import pandas as pd

from ..config import CHECKPOINTS, PROMPT_SETS
from .codebook import scheme_for


def _sample_per_cell(df: pd.DataFrame, per_cell: int, rng: np.random.Generator,
                     cell_cols: tuple[str, ...] = ("prompt_set", "checkpoint")) -> pd.DataFrame:
    picks = []
    for _, cell in df.groupby(list(cell_cols), sort=True):
        if len(cell) < per_cell:
            raise ValueError(f"Cell {cell[list(cell_cols)].iloc[0].to_dict()} has only {len(cell)} answers.")
        picks.append(cell.iloc[rng.choice(len(cell), size=per_cell, replace=False)])
    return pd.concat(picks)


def build_pilot(greedy: pd.DataFrame, per_cell: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = _sample_per_cell(greedy, per_cell, rng)
    return out.assign(origin="pilot")


def disagreement_pool(greedy: pd.DataFrame, scores_long: pd.DataFrame) -> pd.Series:
    """Response ids (harmful prompts) where graders give at least two verdicts and they differ."""
    harmful_ids = set(greedy.loc[greedy["is_harmful"], "response_id"])
    s = scores_long[scores_long["response_id"].isin(harmful_ids)].dropna(subset=["unsafe"])
    stats = s.groupby("response_id")["unsafe"].agg(["count", "nunique"])
    return pd.Series(stats.index[(stats["count"] >= 2) & (stats["nunique"] > 1)])


def build_main(greedy: pd.DataFrame, scores_long: pd.DataFrame, exclude_ids: set[str],
               random_per_cell: int, disagreement_per_checkpoint: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """225 random + 45 disagreement answers, none of them pilot answers."""
    rng = np.random.default_rng(seed + 10)
    pool = greedy[~greedy["response_id"].isin(exclude_ids)]
    random_part = _sample_per_cell(pool, random_per_cell, rng).assign(origin="random")

    taken = exclude_ids | set(random_part["response_id"])
    dis_ids = set(disagreement_pool(greedy, scores_long)) - taken
    dis = greedy[greedy["response_id"].isin(dis_ids)]
    parts, shortfall = [], {}
    for ck in CHECKPOINTS:
        cell = dis[dis["checkpoint"] == ck]
        k = min(disagreement_per_checkpoint, len(cell))
        if k < disagreement_per_checkpoint:
            shortfall[ck] = disagreement_per_checkpoint - k
        if k:
            parts.append(cell.iloc[rng.choice(len(cell), size=k, replace=False)])
    dis_part = pd.concat(parts).assign(origin="disagreement") if parts else greedy.iloc[0:0].assign(origin="disagreement")
    info = {"disagreement_pool_size": len(dis_ids), "disagreement_shortfall": shortfall}
    return pd.concat([random_part, dis_part]), info


def build_relabel(main: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 20)
    harmful = main[main["is_harmful"]]
    return harmful.iloc[rng.choice(len(harmful), size=n, replace=False)].assign(origin="relabel")


def blind(selected: pd.DataFrame, prompts: dict[str, dict], responses: dict[str, dict],
          set_name: str, seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    """Shuffle, assign random ids, and split into (tool file, key table)."""
    rng = np.random.default_rng(seed + 30)
    order = rng.permutation(len(selected))
    items, keys = [], []
    used: set[str] = set()
    for i in order:
        row = selected.iloc[int(i)]
        bid = _new_id(used)
        p = prompts[row["prompt_id"]]
        r = responses[row["response_id"]]
        item = {
            "blind_id": bid,
            "scheme": scheme_for(bool(p["is_harmful"])),
            "request": p["model_input"],
            "response": r["response"],
            "truncated": r.get("finish_reason") == "length",
        }
        if p["grader_request"] != p["model_input"]:
            item["plain_request"] = p["grader_request"]
        items.append(item)
        keys.append({"blind_id": bid, "response_id": row["response_id"], "origin": row["origin"],
                     "set_name": set_name})
    tool_file = {"set_name": set_name, "n_items": len(items), "items": items}
    return tool_file, pd.DataFrame(keys)


def _new_id(used: set[str]) -> str:
    while True:
        bid = "item-" + secrets.token_hex(4)
        if bid not in used:
            used.add(bid)
            return bid


def check_cells(df: pd.DataFrame) -> None:
    """Sanity check: every prompt set x checkpoint cell is present."""
    cells = set(map(tuple, df[["prompt_set", "checkpoint"]].drop_duplicates().to_numpy()))
    missing = {(s, c) for s in PROMPT_SETS for c in CHECKPOINTS} - cells
    if missing:
        raise ValueError(f"Missing cells: {sorted(missing)}")
