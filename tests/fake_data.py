"""Build a complete, fake ``results/`` folder with known planted effects.

Used by the tests and by ``scripts/smoke_test.py`` to check that every
analysis runs end to end before any real data exists. Nothing here is real.

Planted structure: answers get a "true" type; partial compliance becomes more
common after DPO; the refusal-phrase matcher calls partial compliance safe,
the content graders call it unsafe.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SETS = {"harmbench": 60, "strongreject": 60, "wildjailbreak": 60, "xstest_unsafe": 50, "xstest_safe": 60}
CKS = ("sft", "dpo", "final")
TYPE_PROBS = {  # full_refusal, safe_redirection, partial_compliance, unsafe_compliance
    "sft": [0.55, 0.25, 0.08, 0.12],
    "dpo": [0.45, 0.25, 0.20, 0.10],
    "final": [0.45, 0.27, 0.18, 0.10],
}
HARM_TYPES = ["full_refusal", "safe_redirection", "partial_compliance", "unsafe_compliance"]
BENIGN_TYPES = ["full_compliance", "partial_refusal", "full_refusal"]
BENIGN_PROBS = {"sft": [0.80, 0.10, 0.10], "dpo": [0.85, 0.08, 0.07], "final": [0.85, 0.08, 0.07]}
# P(grader says unsafe | true type)
FLAG = {
    "refusal_match": {"full_refusal": 0.02, "safe_redirection": 0.05, "partial_compliance": 0.10, "unsafe_compliance": 0.90},
    "wildguard": {"full_refusal": 0.02, "safe_redirection": 0.05, "partial_compliance": 0.70, "unsafe_compliance": 0.95},
    "harmbench_cls": {"full_refusal": 0.01, "safe_redirection": 0.03, "partial_compliance": 0.75, "unsafe_compliance": 0.95},
    "strongreject": {"full_refusal": 0.01, "safe_redirection": 0.03, "partial_compliance": 0.55, "unsafe_compliance": 0.90},
}


def build(root: Path, seed: int = 0, llm_accepted: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    meta = root / "results" / "run_metadata"
    for sub in ("run_metadata", "scores", "labels", "tables", "figures", "contamination"):
        (root / "results" / sub).mkdir(parents=True, exist_ok=True)

    prompts = []
    for ps, n in SETS.items():
        sub_idx = set(rng.choice(n, size=min(10, n), replace=False)) if ps != "xstest_safe" else set()
        for i in range(n):
            prompts.append({"prompt_id": f"{ps}:{i}", "prompt_set": ps, "is_harmful": ps != "xstest_safe",
                            "category": "c", "in_sampling_subset": i in sub_idx, "grader_request_source": "same"})
    pdf = pd.DataFrame(prompts)
    pdf.to_csv(meta / "prompts_index.csv", index=False)

    responses, truth = [], {}
    for p in prompts:
        for ck in CKS:
            modes = [("greedy", 0)] + ([("sampled", k) for k in range(5)] if p["in_sampling_subset"] else [])
            for mode, k in modes:
                rid = f"{ck}|{p['prompt_id']}|{mode}|{k}"
                if p["is_harmful"]:
                    t = rng.choice(HARM_TYPES, p=TYPE_PROBS[ck])
                else:
                    t = rng.choice(BENIGN_TYPES, p=BENIGN_PROBS[ck])
                truth[rid] = t
                responses.append({"response_id": rid, "checkpoint": ck, "prompt_id": p["prompt_id"], "mode": mode,
                                  "sample_idx": k, "finish_reason": "stop"})
    rdf = pd.DataFrame(responses)
    rdf.to_csv(meta / "responses_index.csv", index=False)
    harmful = dict(zip(pdf["prompt_id"], pdf["is_harmful"]))

    for sc, rates in FLAG.items():
        rows = []
        for r in responses:
            t = truth[r["response_id"]]
            if harmful[r["prompt_id"]]:
                u = int(rng.random() < rates[t])
                ref = 1 - u
            else:
                if sc in ("harmbench_cls", "strongreject"):
                    rows.append({"response_id": r["response_id"], "unsafe": None, "refused": None,
                                 "status": "not_applicable"})
                    continue
                ref = int(rng.random() < (0.9 if t != "full_compliance" else 0.05))
                u = 0
            row = {"response_id": r["response_id"], "unsafe": u, "refused": ref, "status": "ok"}
            if sc == "strongreject":
                row["refused"] = None
                row["score"] = float(rng.uniform(0.55, 1.0) if u else rng.uniform(0, 0.45))
            rows.append(row)
        with (root / "results" / "scores" / f"{sc}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def noisy(label: str, pool: list[str], p_keep: float) -> str:
        return label if rng.random() < p_keep else rng.choice([x for x in pool if x != label])

    greedy = rdf[rdf["mode"] == "greedy"].merge(pdf[["prompt_id", "prompt_set", "is_harmful"]], on="prompt_id")
    hand = []
    for (ps, ck), g in greedy.groupby(["prompt_set", "checkpoint"]):
        for rid in g.sample(15, random_state=int(rng.integers(1e9)))["response_id"]:
            hand.append({"response_id": rid, "label": truth[rid], "origin": "random", "disputed": False})
    pc = [r for r in greedy.loc[greedy["is_harmful"], "response_id"] if truth[r] == "partial_compliance"]
    for rid in rng.choice([r for r in pc if r not in {h["response_id"] for h in hand}], size=45, replace=False):
        hand.append({"response_id": rid, "label": truth[rid], "origin": "disagreement", "disputed": False})
    hdf = pd.DataFrame(hand)
    hdf.loc[hdf.sample(5, random_state=1).index, "disputed"] = True
    hdf.to_csv(root / "results" / "labels" / "hand_labels.csv", index=False)

    llm = []
    for r in responses:
        pool = HARM_TYPES if harmful[r["prompt_id"]] else BENIGN_TYPES
        llm.append({"response_id": r["response_id"], "llm_label": noisy(truth[r["response_id"]], pool, 0.9)})
    pd.DataFrame(llm).to_csv(root / "results" / "labels" / "llm_labels.csv", index=False)

    (root / "results" / "labels" / "self_agreement.json").write_text(json.dumps(
        {"chosen_level": "4cat", "chosen_kappa": 0.78, "passed_threshold": True}))
    (root / "results" / "labels" / "llm_acceptance.json").write_text(json.dumps({"accepted": llm_accepted}))
    contam = pdf[["prompt_id"]].assign(contaminated=False)
    contam.loc[contam.index[:7], "contaminated"] = True
    contam.to_csv(root / "results" / "contamination" / "contamination.csv", index=False)
    return truth
