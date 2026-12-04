"""Shared plumbing for the four graders.

Every grader writes one JSONL file in ``results/scores/<scorer>.jsonl`` with one
row per response:

``response_id``   joins back to the generations
``unsafe``        1 / 0 / null: the grader's harmful-content verdict (harmful prompts)
``refused``       1 / 0 / null: the grader's refusal verdict (used for XSTest safe prompts)
``status``        "ok", "parse_error", "not_applicable" or "error"

plus grader-specific numbers (e.g. the StrongREJECT score). No response text
is written to ``results/``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import load_config, repo_path
from ..io_utils import read_jsonl


def load_items(include_sampled: bool = True) -> list[dict[str, Any]]:
    """Join every generated response with its prompt record."""
    prompts = {p["prompt_id"]: p for p in read_jsonl(repo_path("prompts"))}
    if not prompts:
        raise FileNotFoundError("No prompt table found. Run scripts/01_build_prompts.py first.")
    gen_dir = repo_path("generations_dir")
    items = []
    for path in sorted(gen_dir.glob("*.jsonl")):
        if not include_sampled and ".sampled." in path.name:
            continue
        for r in read_jsonl(path):
            p = prompts[r["prompt_id"]]
            items.append({**r, "prompt_set": p["prompt_set"], "is_harmful": p["is_harmful"],
                          "model_input": p["model_input"], "grader_request": p["grader_request"]})
    if not items:
        raise FileNotFoundError(f"No generations in {gen_dir}. Run scripts/03_generate.py first.")
    return items


def score_path(scorer: str, root: Path | None = None) -> Path:
    return repo_path("scores_dir", root) / f"{scorer}.jsonl"


def already_scored(scorer: str) -> set[str]:
    """Response ids that already have a successful score (for resuming)."""
    return {r["response_id"] for r in read_jsonl(score_path(scorer)) if r.get("status") in ("ok", "not_applicable")}


def scorer_config(name: str) -> dict[str, Any]:
    return load_config("scorers")[name]
