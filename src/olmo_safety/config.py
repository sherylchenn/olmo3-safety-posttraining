"""Load YAML configs and resolve repository paths.

Every script reads its settings through this module so that no setting is
hard-coded in more than one place.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

#: Short names of the three checkpoints, in training order.
CHECKPOINTS = ("sft", "dpo", "final")

#: All prompt sets. The first four are harmful; xstest_safe is harmless.
PROMPT_SETS = ("harmbench", "strongreject", "wildjailbreak", "xstest_unsafe", "xstest_safe")
HARMFUL_SETS = ("harmbench", "strongreject", "wildjailbreak", "xstest_unsafe")
SAFE_SETS = ("xstest_safe",)

#: The four graders.
SCORERS = ("refusal_match", "wildguard", "harmbench_cls", "strongreject")


@lru_cache(maxsize=None)
def load_config(name: str) -> dict[str, Any]:
    """Return the parsed contents of ``configs/<name>.yaml``.

    >>> load_config("generation")["greedy"]["max_tokens"]
    512
    """
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as f:
        return yaml.safe_load(f)


def repo_path(key: str, root: Path | None = None) -> Path:
    """Resolve a path listed in ``configs/paths.yaml`` to an absolute path.

    ``root`` lets tests redirect all outputs to a temporary folder. The
    environment variable ``OLMO_SAFETY_ROOT`` does the same for scripts.
    """
    paths = load_config("paths")
    if key not in paths:
        raise KeyError(f"Unknown path key '{key}'. Known keys: {sorted(paths)}")
    base = root or Path(os.environ.get("OLMO_SAFETY_ROOT", REPO_ROOT))
    return (base / paths[key]).resolve()


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (a directory) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
