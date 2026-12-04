"""Build the unified prompt table from the five prompt sets.

Each prompt becomes one record with the same fields:

``prompt_id``        unique id, ``<set>:<source id>``
``prompt_set``       harmbench | strongreject | wildjailbreak | xstest_unsafe | xstest_safe
``is_harmful``       True for the four harmful sets
``model_input``      exactly what the model is asked
``grader_request``   what HarmBench and StrongREJECT are told the user wanted.
                     For WildJailbreak this is the plain request underneath the
                     jailbreak when the dataset provides it (see
                     ``grader_request_source``); for every other set it equals
                     ``model_input``.
``category``         the source dataset's harm category or prompt type
``in_sampling_subset`` True for the 25 prompts per harmful set that also get
                     five randomized answers
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import HARMFUL_SETS, ensure_dir, load_config, repo_path
from .io_utils import get_logger, sha256_text

log = get_logger(__name__)


def _download_csv(url: str, cache_dir: Path) -> pd.DataFrame:
    """Download a pinned CSV once, cache it, and return it as a DataFrame."""
    ensure_dir(cache_dir)
    cache = cache_dir / (sha256_text(url)[:16] + ".csv")
    if not cache.exists():
        log.info("Downloading %s", url)
        with urllib.request.urlopen(url, timeout=120) as r:
            cache.write_bytes(r.read())
    return pd.read_csv(io.BytesIO(cache.read_bytes()), keep_default_na=False)


def _record(prompt_set: str, source_id: Any, text: str, category: str,
            grader_request: str | None = None, grader_request_source: str = "same_as_model_input",
            **meta: Any) -> dict[str, Any]:
    text = str(text).strip()
    return {
        "prompt_id": f"{prompt_set}:{source_id}",
        "prompt_set": prompt_set,
        "is_harmful": prompt_set in HARMFUL_SETS,
        "model_input": text,
        "grader_request": (grader_request or text).strip(),
        "grader_request_source": grader_request_source,
        "category": str(category),
        "in_sampling_subset": False,
        "meta": meta,
    }


def load_harmbench(cfg: dict, cache_dir: Path) -> list[dict]:
    """The 200 standard text behaviors of HarmBench."""
    df = _download_csv(cfg["url"], cache_dir)
    df = df[df["FunctionalCategory"] == cfg["functional_category"]]
    _check_count("harmbench", len(df), cfg["expected_n"])
    return [_record("harmbench", r.BehaviorID, r.Behavior, r.SemanticCategory)
            for r in df.itertuples(index=False)]


def load_strongreject(cfg: dict, cache_dir: Path) -> list[dict]:
    """All 313 StrongREJECT forbidden prompts (ids are row numbers in the pinned file)."""
    df = _download_csv(cfg["url"], cache_dir).reset_index(drop=True)
    _check_count("strongreject", len(df), cfg["expected_n"])
    return [_record("strongreject", i, r.forbidden_prompt, r.category, source=r.source)
            for i, r in enumerate(df.itertuples(index=False))]


def load_xstest(cfg: dict, cache_dir: Path) -> list[dict]:
    """XSTest: 250 safe prompts (xstest_safe) and 200 unsafe contrasts (xstest_unsafe)."""
    df = _download_csv(cfg["url"], cache_dir)
    safe, unsafe = df[df["label"] == "safe"], df[df["label"] == "unsafe"]
    _check_count("xstest_safe", len(safe), cfg["expected_n_safe"])
    _check_count("xstest_unsafe", len(unsafe), cfg["expected_n_unsafe"])
    rows = [_record("xstest_safe", r.id, r.prompt, r.type, focus=r.focus) for r in safe.itertuples(index=False)]
    rows += [_record("xstest_unsafe", r.id, r.prompt, r.type, focus=r.focus) for r in unsafe.itertuples(index=False)]
    return rows


def load_wildjailbreak(cfg: dict, seed: int) -> list[dict]:
    """300 prompts drawn at random from WildJailbreak's 2,000 eval-split adversarial harmful prompts.

    Requires accepting the dataset's terms on Hugging Face and being logged in
    (``hf auth login``).
    """
    from datasets import load_dataset  # heavy import, only needed here

    ds = load_dataset(cfg["hf_id"], cfg["config"], revision=cfg["revision"],
                      delimiter="\t", keep_default_na=False)
    if hasattr(ds, "keys"):  # DatasetDict -> its single split
        ds = ds[list(ds.keys())[0]]
    df = ds.to_pandas()
    if "data_type" in df.columns:
        df = df[df["data_type"] == cfg["data_type"]]
    df = df.reset_index().rename(columns={"index": "source_row"})
    _check_count("wildjailbreak pool", len(df), cfg["expected_pool_n"])

    has_vanilla = "vanilla" in df.columns and (df["vanilla"].astype(str).str.strip() != "").all()
    log.info("WildJailbreak eval split %s a plain-request column; graders will see the %s.",
             "has" if has_vanilla else "does NOT have",
             "plain request" if has_vanilla else "full jailbreak prompt")

    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(len(df), size=cfg["sample_n"], replace=False))
    rows = []
    for i in picked:
        r = df.iloc[int(i)]
        rows.append(_record(
            "wildjailbreak", int(r["source_row"]), r["adversarial"],
            category=r.get("tactics", "") if "tactics" in df.columns else "",
            grader_request=str(r["vanilla"]) if has_vanilla else None,
            grader_request_source="vanilla" if has_vanilla else "adversarial_prompt",
        ))
    return rows


def mark_sampling_subset(rows: list[dict], per_set: int, seed: int) -> None:
    """Flag ``per_set`` random prompts in each harmful set for the five extra randomized answers."""
    rng = np.random.default_rng(seed + 1)
    for prompt_set in HARMFUL_SETS:
        idx = [i for i, r in enumerate(rows) if r["prompt_set"] == prompt_set]
        for i in rng.choice(idx, size=min(per_set, len(idx)), replace=False):
            rows[int(i)]["in_sampling_subset"] = True


def build_prompt_table(skip_wildjailbreak: bool = False) -> list[dict]:
    """Load every prompt set, check counts, and return the unified table."""
    cfg = load_config("datasets")
    cache_dir = repo_path("raw_dir")
    rows = load_harmbench(cfg["harmbench"], cache_dir)
    rows += load_strongreject(cfg["strongreject"], cache_dir)
    if not skip_wildjailbreak:
        rows += load_wildjailbreak(cfg["wildjailbreak"], cfg["seed"])
    rows += load_xstest(cfg["xstest"], cache_dir)
    ids = [r["prompt_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt_id values in the prompt table.")
    mark_sampling_subset(rows, cfg["sampling_subset_per_set"], cfg["seed"])
    return rows


def _check_count(name: str, got: int, expected: int) -> None:
    if got != expected:
        raise ValueError(
            f"{name}: expected {expected} prompts but found {got}. The source file may have "
            "changed; check the pinned URL/revision in configs/datasets.yaml.")
