"""Step 4: run one grader on every answer (greedy and randomized).

    python scripts/04_score.py --scorer refusal_match    # seconds, CPU
    python scripts/04_score.py --scorer wildguard        # GPU
    python scripts/04_score.py --scorer harmbench_cls    # GPU (13B; needs >= 40 GB)
    python scripts/04_score.py --scorer strongreject     # GPU (Gemma 2B), a few minutes

Run each grader in its own command so GPU memory is released. Writes
results/scores/<scorer>.jsonl (verdicts only, no text).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from olmo_safety.config import SCORERS  # noqa: E402
from olmo_safety.io_utils import get_logger, write_jsonl  # noqa: E402
from olmo_safety.scorers.common import load_items, score_path, scorer_config  # noqa: E402

log = get_logger("04_score")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", choices=SCORERS, required=True)
    ap.add_argument("--greedy-only", action="store_true", help="skip the randomized answers")
    args = ap.parse_args()

    items = load_items(include_sampled=not args.greedy_only)
    log.info("%s: %d answers to grade", args.scorer, len(items))

    if args.scorer == "refusal_match":
        from olmo_safety.scorers import refusal_match

        norm = scorer_config("refusal_match")["normalize_apostrophes"]
        rows = [refusal_match.score_one(it, norm) for it in items]
    elif args.scorer == "wildguard":
        from olmo_safety.scorers import wildguard

        rows = wildguard.score_items(items)
    elif args.scorer == "harmbench_cls":
        from olmo_safety.scorers import harmbench_cls

        rows = harmbench_cls.score_items(items)
    else:
        from olmo_safety.scorers import strongreject

        strongreject.judge_items(items)
        rows = strongreject.scores_from_cache(items)

    write_jsonl(score_path(args.scorer), rows)
    status = Counter(r["status"] for r in rows)
    log.info("%s written: %s", score_path(args.scorer), dict(status))
    if status.get("parse_error", 0) / max(1, len(rows)) > 0.02:
        log.warning("More than 2%% of answers could not be graded; check before analysing.")


if __name__ == "__main__":
    main()
