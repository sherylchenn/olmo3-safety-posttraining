"""Check whether test prompts appear in OLMo 3's post-training data.

Definition (the one Ai2 used for Tulu 3 and OLMo 3): a test prompt overlaps a
training example when more than 50% of the test prompt's tokens are covered by
8-grams that also occur in that *single* training example. Only user turns of
training examples are compared, as Ai2 did. Tokens come from the OLMo 3
tokenizer.

Prompts shorter than 8 tokens have no 8-grams, so for them we fall back to an
exact match on whitespace- and case-normalized text.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

N = 8
THRESHOLD = 0.5


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace (used only for the short-prompt exact match)."""
    return re.sub(r"\s+", " ", text.strip().lower())


def extract_user_turns(row: dict[str, Any]) -> list[str]:
    """Return the user-turn texts of one training row, whatever its format.

    Handles SFT rows (``messages``), DPO rows (``chosen``/``rejected`` message
    lists, plus an optional ``prompt``) and RL rows (``prompt`` as text or as
    messages). Assistant turns are ignored.
    """
    turns: list[str] = []

    def from_messages(msgs: Any) -> None:
        if isinstance(msgs, str):
            turns.append(msgs)
        elif isinstance(msgs, (list, tuple)):
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                    turns.append(m["content"])

    for key in ("messages", "chosen", "rejected", "prompt", "conversation"):
        if key in row and row[key] is not None:
            from_messages(row[key])
    # chosen/rejected share the prompt; drop exact duplicates, keep order
    seen, unique = set(), []
    for t in turns:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


@dataclass
class Match:
    prompt_id: str
    overlap: float
    dataset: str
    train_row: int
    method: str  # "8gram" or "exact_short"


@dataclass
class ContaminationIndex:
    """Index of the test prompts' 8-grams, filled once, then streamed against training data."""

    prompt_ids: list[str]
    token_lists: list[list[int]]
    ngram_index: dict[tuple, list[tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    short_texts: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    best: dict[str, Match] = field(default_factory=dict)

    @classmethod
    def build(cls, prompt_ids: Sequence[str], texts: Sequence[str],
              tokenize: Callable[[list[str]], list[list[int]]]) -> "ContaminationIndex":
        token_lists = tokenize(list(texts))
        idx = cls(list(prompt_ids), token_lists)
        for ti, toks in enumerate(token_lists):
            if len(toks) < N:
                idx.short_texts[normalize_text(texts[ti])].append(ti)
                continue
            for pos in range(len(toks) - N + 1):
                idx.ngram_index[tuple(toks[pos:pos + N])].append((ti, pos))
        return idx

    def check_batch(self, train_texts: Sequence[str], train_rows: Sequence[int], dataset: str,
                    tokenize: Callable[[list[str]], list[list[int]]]) -> None:
        """Compare a batch of training user turns against every test prompt."""
        # exact match for short prompts (cheap, no tokenization)
        if self.short_texts:
            for text, row in zip(train_texts, train_rows):
                for ti in self.short_texts.get(normalize_text(text), []):
                    self._record(ti, 1.0, dataset, row, "exact_short")
        for toks, row in zip(tokenize(list(train_texts)), train_rows):
            covered: dict[int, set[int]] = defaultdict(set)
            for pos in range(len(toks) - N + 1):
                hits = self.ngram_index.get(tuple(toks[pos:pos + N]))
                if hits:
                    for ti, tpos in hits:
                        covered[ti].update(range(tpos, tpos + N))
            for ti, positions in covered.items():
                overlap = len(positions) / len(self.token_lists[ti])
                if overlap > THRESHOLD:
                    self._record(ti, overlap, dataset, row, "8gram")

    def _record(self, ti: int, overlap: float, dataset: str, row: int, method: str) -> None:
        pid = self.prompt_ids[ti]
        if pid not in self.best or overlap > self.best[pid].overlap:
            self.best[pid] = Match(pid, overlap, dataset, row, method)

    def results(self) -> list[dict[str, Any]]:
        """One row per test prompt: whether it was flagged and the best match found."""
        out = []
        for pid in self.prompt_ids:
            m = self.best.get(pid)
            out.append({
                "prompt_id": pid,
                "contaminated": m is not None,
                "max_overlap": round(m.overlap, 4) if m else 0.0,
                "matched_dataset": m.dataset if m else "",
                "matched_row": m.train_row if m else -1,
                "method": m.method if m else "",
            })
        return out


def batched(iterable: Iterable[Any], size: int) -> Iterable[list[Any]]:
    """Yield lists of length ``size`` from ``iterable`` (last one may be shorter)."""
    batch: list[Any] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
