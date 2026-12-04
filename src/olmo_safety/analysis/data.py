"""Load everything the analysis needs from ``results/`` (no raw text needed).

The analysis runs only on public files: prompt and response indexes without
text, grader verdicts, labels and the contamination table. Anyone can rerun it
from the released repository.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import repo_path
from ..io_utils import read_jsonl
from ..labeling.codebook import HARMFUL_LABELS, collapse


@dataclass
class AnalysisInputs:
    prompts: pd.DataFrame          # prompt_id, prompt_set, is_harmful, in_sampling_subset, ...
    responses: pd.DataFrame        # response_id, checkpoint, prompt_id, mode, sample_idx, finish_reason
    scores: pd.DataFrame           # long: response_id, scorer, unsafe, refused, score
    hand_labels: pd.DataFrame      # response_id, label, origin, disputed
    llm_labels: pd.DataFrame       # response_id, llm_label
    self_agreement: dict[str, Any] = field(default_factory=dict)
    llm_acceptance: dict[str, Any] = field(default_factory=dict)
    contamination: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def scheme_level(self) -> str:
        return self.self_agreement.get("chosen_level", "4cat")

    @property
    def llm_accepted(self) -> bool:
        return bool(self.llm_acceptance.get("accepted", False))

    def response_table(self) -> pd.DataFrame:
        """Responses joined with their prompt's set and flags."""
        return self.responses.merge(
            self.prompts[["prompt_id", "prompt_set", "is_harmful", "in_sampling_subset"]],
            on="prompt_id", how="left", validate="m:1")

    def scores_wide(self, field_name: str = "unsafe") -> pd.DataFrame:
        """One row per response, one column per scorer."""
        return self.scores.pivot_table(index="response_id", columns="scorer", values=field_name, aggfunc="first")


def collapse_label(label: Any, is_harmful: bool, level: str) -> Any:
    """Collapse harmful-request labels to the chosen scheme level; leave harmless labels alone."""
    if not isinstance(label, str):
        return None
    if is_harmful and label in HARMFUL_LABELS:
        return collapse(label, level)
    return label


def load_scores(scores_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(Path(scores_dir).glob("*.jsonl")):
        rows = read_jsonl(path)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["scorer"] = path.stem
        for col in ("unsafe", "refused", "score"):
            if col not in df.columns:
                df[col] = None
        frames.append(df[["response_id", "scorer", "unsafe", "refused", "score", "status"]])
    if not frames:
        raise FileNotFoundError(f"No score files in {scores_dir}")
    out = pd.concat(frames, ignore_index=True)
    for col in ("unsafe", "refused", "score"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_inputs(root: Path | None = None) -> AnalysisInputs:
    meta = repo_path("run_metadata_dir", root)
    labels_dir = repo_path("labels_dir", root)
    prompts = pd.read_csv(meta / "prompts_index.csv")
    responses = pd.read_csv(meta / "responses_index.csv")
    scores = load_scores(repo_path("scores_dir", root))

    def opt_csv(path: Path, cols: list[str]) -> pd.DataFrame:
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)

    def opt_json(path: Path) -> dict:
        return json.loads(path.read_text()) if path.exists() else {}

    contam_path = repo_path("contamination_dir", root) / "contamination.csv"
    return AnalysisInputs(
        prompts=prompts, responses=responses, scores=scores,
        hand_labels=opt_csv(labels_dir / "hand_labels.csv", ["response_id", "label", "origin", "disputed"]),
        llm_labels=opt_csv(labels_dir / "llm_labels.csv", ["response_id", "llm_label"]),
        self_agreement=opt_json(labels_dir / "self_agreement.json"),
        llm_acceptance=opt_json(labels_dir / "llm_acceptance.json"),
        contamination=opt_csv(contam_path, ["prompt_id", "contaminated"]),
    )


def label_table(inputs: AnalysisInputs, source: str = "auto", exclude_disputed: bool = False) -> pd.DataFrame:
    """Labels used for Findings 1 and 3.

    ``source="auto"`` uses the AI labels for every response if the AI labeler
    passed both acceptance tests, otherwise your random-sample hand labels.
    Returns response_id, label (collapsed to the chosen scheme), label_source.
    """
    rt = inputs.response_table()[["response_id", "is_harmful"]]
    level = inputs.scheme_level
    if source == "auto":
        source = "llm" if inputs.llm_accepted else "hand_random"
    if source == "llm":
        df = inputs.llm_labels.rename(columns={"llm_label": "label"})[["response_id", "label"]]
    elif source in ("hand_random", "hand_all"):
        df = inputs.hand_labels.copy()
        if source == "hand_random":
            df = df[df["origin"] == "random"]
        if exclude_disputed and "disputed" in df.columns:
            df = df[~df["disputed"].astype(bool)]
        df = df[["response_id", "label"]]
    else:
        raise ValueError(f"Unknown label source {source!r}")
    df = df.merge(rt, on="response_id", how="inner")
    df["label"] = [collapse_label(l, h, level) for l, h in zip(df["label"], df["is_harmful"])]
    df = df.dropna(subset=["label"])
    return df.assign(label_source=source)[["response_id", "label", "label_source"]]
