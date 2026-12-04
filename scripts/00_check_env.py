"""Step 0: check the machine, logins and API keys before spending GPU time.

    python scripts/00_check_env.py            # everything
    python scripts/00_check_env.py --no-gpu   # laptop: skip GPU and model checks

Prints one line per check with OK / MISSING and what to do about it.
No API keys are needed: every model runs locally on the GPU.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from olmo_safety.config import REPO_ROOT, load_config  # noqa: E402

problems = 0


def report(ok: bool, what: str, fix: str = "") -> None:
    global problems
    print(f"[{'OK' if ok else 'MISSING'}] {what}" + ("" if ok else f"\n          -> {fix}"))
    problems += 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true", help="skip GPU, vLLM and gated-model checks")
    args = ap.parse_args()

    report(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "Use Python 3.11 or 3.12.")
    pkgs = ["pandas", "numpy", "scipy", "statsmodels", "sklearn", "matplotlib", "yaml"]
    if not args.no_gpu:
        pkgs += ["vllm", "torch", "transformers", "datasets", "huggingface_hub"]
    for p in pkgs:
        try:
            m = importlib.import_module(p)
            report(True, f"{p} {getattr(m, '__version__', '')}")
        except ImportError:
            report(False, f"package {p}", "pip install -r requirements.txt")

    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    report(free_gb > 120, f"free disk {free_gb:.0f} GB (need ~120 GB for weights + data)",
           "Free space or point HF_HOME at a larger disk.")

    if not args.no_gpu:
        import torch

        if torch.cuda.is_available():
            mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            report(mem >= 40, f"GPU {torch.cuda.get_device_name(0)} ({mem:.0f} GB)",
                   "The 13B HarmBench classifier needs a GPU with at least 40 GB (A100 40GB/80GB, H100, L40S 48GB).")
        else:
            report(False, "CUDA GPU", "Run generation and the local graders on a GPU machine.")

        from huggingface_hub import HfApi

        api = HfApi()
        try:
            user = api.whoami()["name"]
            report(True, f"Hugging Face login ({user})")
        except Exception:
            report(False, "Hugging Face login", "Run: hf auth login")
        gated = [("model", load_config("scorers")["wildguard"]["hf_id"]),
                 ("dataset", load_config("datasets")["wildjailbreak"]["hf_id"]),
                 ("model", "google/gemma-2b"),   # base of the StrongREJECT evaluator; gated by Google
                 ("model", load_config("scorers")["strongreject"]["hf_id"])]
        for kind, repo in gated:
            try:
                api.auth_check(repo, repo_type=kind)
                report(True, f"access to {repo}")
            except Exception:
                report(False, f"access to {repo}",
                       f"Open https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo} and accept the terms.")
        labeler = load_config("labeling")["llm_labeler"]["hf_id"]
        try:
            api.model_info(labeler)
            report(True, f"AI labeler model {labeler} reachable (about 31 GB download)")
        except Exception as e:
            report(False, f"AI labeler model {labeler}", f"Could not reach it on Hugging Face: {e}")

    print(f"\n{problems} problem(s) found." if problems else "\nAll checks passed.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
