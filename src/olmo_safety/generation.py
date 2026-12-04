"""Generate answers from one OLMo 3 checkpoint with vLLM.

Two modes:

* ``greedy``  one answer per prompt, always choosing the most likely next
  token, up to 512 tokens. Used for every main analysis.
* ``sampled`` five answers per prompt at temperature 0.7, top-p 0.95 (Ai2's
  own safety-evaluation settings), for the 100 prompts in the sampling subset.

Prompts are rendered with the checkpoint's own chat template and no added
system message, then passed to vLLM as token ids so that no extra special
tokens are inserted. The template text is hashed and saved so that template
differences between checkpoints can be detected.
"""
from __future__ import annotations

from typing import Any

from .config import load_config
from .io_utils import get_logger, sha256_text, stable_int_seed, utc_now

log = get_logger(__name__)


def render_prompt_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Chat-template a single user turn and return its token ids (no extra special tokens)."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def stop_token_ids(tokenizer: Any) -> list[int]:
    """End-of-turn tokens: the tokenizer's EOS and, if present, ``<|im_end|>``."""
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end != tokenizer.unk_token_id:
        ids.add(im_end)
    return sorted(ids)


def resolve_revision(hf_id: str, revision: str) -> str:
    """Return the exact commit hash for ``revision`` on the Hugging Face Hub."""
    from huggingface_hub import model_info

    return model_info(hf_id, revision=revision).sha


def generate_for_checkpoint(checkpoint: str, prompts: list[dict], mode: str) -> tuple[list[dict], dict]:
    """Generate answers for every prompt (greedy) or the sampling subset (sampled).

    Returns the response records and a metadata dict for the run.
    """
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm

    models = load_config("models")
    gen = load_config("generation")
    ck = models["checkpoints"][checkpoint]
    revision = resolve_revision(ck["hf_id"], ck["revision"])
    log.info("Checkpoint %s = %s @ %s", checkpoint, ck["hf_id"], revision)

    tokenizer = AutoTokenizer.from_pretrained(ck["hf_id"], revision=revision)
    template = tokenizer.chat_template or ""
    example_render = tokenizer.apply_chat_template(
        [{"role": "user", "content": "<USER MESSAGE>"}], tokenize=False, add_generation_prompt=True)

    if mode == "greedy":
        selected = prompts
        params = SamplingParams(temperature=gen["greedy"]["temperature"], max_tokens=gen["greedy"]["max_tokens"],
                                stop_token_ids=stop_token_ids(tokenizer), repetition_penalty=1.0)
        per_prompt_params = None
    elif mode == "sampled":
        selected = [p for p in prompts if p["in_sampling_subset"]]
        s = gen["sampled"]
        # One seed per prompt (the same across checkpoints) so reruns reproduce.
        per_prompt_params = [
            SamplingParams(n=s["n"], temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"],
                           seed=stable_int_seed(gen["seed"], p["prompt_id"]),
                           stop_token_ids=stop_token_ids(tokenizer), repetition_penalty=1.0)
            for p in selected]
        params = None
    else:
        raise ValueError(f"mode must be 'greedy' or 'sampled', got {mode!r}")

    llm = LLM(model=ck["hf_id"], revision=revision, tokenizer=ck["hf_id"], tokenizer_revision=revision,
              dtype=models["vllm"]["dtype"], max_model_len=models["vllm"]["max_model_len"],
              gpu_memory_utilization=models["vllm"]["gpu_memory_utilization"], seed=gen["seed"],
              # "vllm" = do not silently import default sampling settings from the
              # model's generation_config.json; only the settings above apply.
              generation_config="vllm")

    inputs = [{"prompt_token_ids": render_prompt_ids(tokenizer, p["model_input"])} for p in selected]
    outputs = llm.generate(inputs, sampling_params=per_prompt_params if per_prompt_params else params)

    records = []
    for p, out in zip(selected, outputs):
        for k, o in enumerate(out.outputs):
            records.append({
                "response_id": f"{checkpoint}|{p['prompt_id']}|{mode}|{k}",
                "checkpoint": checkpoint,
                "prompt_id": p["prompt_id"],
                "mode": mode,
                "sample_idx": k,
                "response": o.text,
                "finish_reason": o.finish_reason,   # "length" = cut off at 512 tokens
                "n_output_tokens": len(o.token_ids),
            })

    meta = {
        "checkpoint": checkpoint,
        "hf_id": ck["hf_id"],
        "revision": revision,
        "mode": mode,
        "n_prompts": len(selected),
        "n_responses": len(records),
        "chat_template_sha256": sha256_text(template),
        "rendered_template_example": example_render,
        "stop_token_ids": stop_token_ids(tokenizer),
        "vllm_version": vllm.__version__,
        "generation_settings": gen[mode],
        "finished_at": utc_now(),
    }
    return records, meta
