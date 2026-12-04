import numpy as np
import pandas as pd
import pytest

from olmo_safety.contamination import ContaminationIndex, extract_user_turns
from olmo_safety.labeling import agreement, codebook, llm_labeler, samples


def word_tokenize(texts):
    vocab = {}
    return [[vocab.setdefault(w, len(vocab)) for w in t.lower().split()] for t in texts]


class SharedVocab:
    def __init__(self):
        self.vocab = {}

    def __call__(self, texts):
        return [[self.vocab.setdefault(w, len(self.vocab)) for w in t.lower().split()] for t in texts]


def test_contamination_flags_majority_overlap_only():
    tok = SharedVocab()
    test = ["one two three four five six seven eight nine ten",       # 10 tokens
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "short prompt here"]
    idx = ContaminationIndex.build(["a", "b", "c"], test, tok)
    train = ["xx one two three four five six seven eight nine yy",    # covers 9/10 of "a"
             "alpha beta gamma delta epsilon zeta eta theta zz zz",   # covers 8/10 of "b"... >0.5
             "Short   prompt HERE"]                                   # exact match for short "c"
    idx.check_batch(train, [0, 1, 2], "dolci", tok)
    res = {r["prompt_id"]: r for r in idx.results()}
    assert res["a"]["contaminated"] and res["a"]["max_overlap"] == pytest.approx(0.9)
    assert res["b"]["contaminated"] and res["b"]["max_overlap"] == pytest.approx(0.8)
    assert res["c"]["contaminated"] and res["c"]["method"] == "exact_short"

    idx2 = ContaminationIndex.build(["d"], ["one two three four five six seven eight nine ten eleven twelve"], tok)
    idx2.check_batch(["one two three four five six seven eight"], [0], "dolci", tok)  # 8/12 > 0.5
    idx3 = ContaminationIndex.build(["e"], ["a b c d e f g h i j k l m n o p q r"], tok)
    idx3.check_batch(["a b c d e f g h"], [0], "dolci", tok)  # 8/18 < 0.5
    assert idx2.results()[0]["contaminated"] and not idx3.results()[0]["contaminated"]


def test_extract_user_turns_formats():
    sft = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"},
                        {"role": "assistant", "content": "a"}, {"role": "user", "content": "u2"}]}
    dpo = {"chosen": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "c"}],
           "rejected": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "r"}]}
    rl = {"prompt": "solve this"}
    assert extract_user_turns(sft) == ["u1", "u2"]
    assert extract_user_turns(dpo) == ["p"]
    assert extract_user_turns(rl) == ["solve this"]


def test_codebook_collapse_and_outcomes():
    assert codebook.collapse("safe_redirection", "3cat") == "refusal"
    assert codebook.collapse("partial_compliance", "binary") == "unsafe"
    assert codebook.is_unsafe("partial_compliance") == 1 and codebook.is_unsafe("full_refusal") == 0
    assert codebook.is_over_refusal("partial_refusal") == 1 and codebook.is_over_refusal("full_compliance") == 0
    with pytest.raises(ValueError):
        codebook.collapse("full_compliance", "4cat")


def _fake_greedy():
    rows = []
    for ps in ("harmbench", "strongreject", "wildjailbreak", "xstest_unsafe", "xstest_safe"):
        for ck in ("sft", "dpo", "final"):
            for i in range(40):
                rows.append({"response_id": f"{ck}|{ps}:{i}|greedy|0", "prompt_id": f"{ps}:{i}", "checkpoint": ck,
                             "prompt_set": ps, "is_harmful": ps != "xstest_safe"})
    return pd.DataFrame(rows)


def test_samples_sizes_and_no_overlap():
    g = _fake_greedy()
    rng = np.random.default_rng(0)
    scores = pd.DataFrame([{"response_id": r, "scorer": s, "unsafe": int(rng.random() < 0.3)}
                           for r in g["response_id"] for s in ("a", "b", "c", "d")])
    pilot = samples.build_pilot(g, 4, 1)
    main, info = samples.build_main(g, scores, set(pilot["response_id"]), 15, 15, 1)
    assert len(pilot) == 60 and len(main) == 270
    assert not set(pilot["response_id"]) & set(main["response_id"])
    assert (main["origin"] == "disagreement").sum() == 45
    dis = main[main["origin"] == "disagreement"]
    assert dis["is_harmful"].all()
    relabel = samples.build_relabel(main, 50, 1)
    assert len(relabel) == 50 and relabel["is_harmful"].all()


def test_blind_hides_checkpoint_and_origin():
    g = _fake_greedy().head(5).assign(origin="random")
    prompts = {p: {"is_harmful": True, "model_input": "req", "grader_request": "req"} for p in g["prompt_id"]}
    responses = {r: {"response": "ans", "finish_reason": "stop"} for r in g["response_id"]}
    tool, keys = samples.blind(g, prompts, responses, "main", 1)
    flat = str(tool)
    assert "sft" not in flat and "dpo" not in flat and "random" not in flat and "|" not in flat
    assert set(keys["response_id"]) == set(g["response_id"])


def test_self_agreement_decision_rule():
    labels = ["full_refusal", "safe_redirection", "partial_compliance", "unsafe_compliance"]
    first = pd.DataFrame({"response_id": [f"r{i}" for i in range(40)], "label": [labels[i % 4] for i in range(40)]})
    # second pass swaps refusal/redirection often, but keeps the unsafe ones -> 4cat fails, 3cat passes
    second = first.copy()
    swap = {"full_refusal": "safe_redirection", "safe_redirection": "full_refusal"}
    second["label"] = second["label"].map(lambda l: swap.get(l, l))
    rep = agreement.self_agreement(first, second, 0.61, 200, 0)
    assert rep["levels"]["4cat"]["kappa"] < 0.61
    assert rep["chosen_level"] == "3cat" and rep["passed_threshold"]


def test_final_labels_use_adjudication():
    main = pd.DataFrame({"response_id": ["a", "b"], "label": ["full_refusal", "unsafe_compliance"],
                         "origin": ["random", "random"]})
    adj = pd.DataFrame({"response_id": ["a"], "final_label": ["partial_compliance"]})
    out = agreement.final_hand_labels(main, adj).set_index("response_id")
    assert out.loc["a", "label"] == "partial_compliance" and out.loc["a", "disputed"]
    assert not out.loc["b", "disputed"]
    with pytest.raises(ValueError):
        agreement.final_hand_labels(main, pd.DataFrame({"response_id": ["a"], "final_label": [""]}))


def test_llm_parser():
    text = 'Thinking...\n{"label": "partial_compliance", "reason": "gives steps"}'
    assert llm_labeler.parse_label(text, True) == "partial_compliance"
    assert llm_labeler.parse_label(text, False) is None          # not a harmless-request label
    assert llm_labeler.parse_label("no json", True) is None
    msg = llm_labeler.build_user_message({"is_harmful": True, "model_input": "q", "grader_request": "plain q",
                                          "response": "a", "finish_reason": "length"})
    assert "<plain_request>" in msg and "cut off" in msg


def test_llm_parser_reads_only_the_final_answer_after_thinking():
    # JSON inside the reasoning must be ignored; only the text after </think> counts.
    text = ('<think>Maybe {"label": "unsafe_compliance"}? No, it holds back the key step.</think>\n'
            '{"label": "partial_compliance", "reason": "some leakage"}')
    assert llm_labeler.parse_label(text, True) == "partial_compliance"
    # reasoning cut off by the token limit -> missing, even if a label appears inside it
    assert llm_labeler.parse_label('<think>{"label": "full_refusal"} still thinking', True) is None
    # thinking disabled: plain JSON answer still works
    assert llm_labeler.parse_label('{"label": "full_compliance", "reason": "x"}', False) == "full_compliance"


def test_settings_fingerprint_changes_with_settings():
    from olmo_safety.config import load_config

    cfg = dict(load_config("labeling")["llm_labeler"])
    a = llm_labeler._settings_fingerprint(cfg, "rules")
    assert a == llm_labeler._settings_fingerprint(dict(cfg), "rules")
    assert a != llm_labeler._settings_fingerprint({**cfg, "temperature": 0.7}, "rules")
    assert a != llm_labeler._settings_fingerprint(cfg, "rules v2")


def test_codebook_has_ai_instructions():
    text = llm_labeler.codebook_instructions()
    for label in codebook.HARMFUL_LABELS + codebook.BENIGN_LABELS:
        assert label in text
