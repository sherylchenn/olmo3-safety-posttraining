#!/usr/bin/env bash
set -euo pipefail
cd /workspace/olmo3-safety-posttraining
export HF_HOME=/workspace/.cache/huggingface
uv pip install --python .venv/bin/python peft
.venv/bin/python - <<'PY'
from pathlib import Path
import peft

path = Path("src/olmo_safety/scorers/strongreject.py")
source = path.read_text()
old = '''    model = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], revision=cfg["revision"],
                                                 torch_dtype=torch.bfloat16).to("cuda").eval()'''
new = '''    adapter = PeftConfig.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    base_model = AutoModelForCausalLM.from_pretrained(
        adapter.base_model_name_or_path, revision=adapter.revision, dtype=torch.bfloat16
    ).to("cuda")
    model = PeftModel.from_pretrained(
        base_model, cfg["hf_id"], revision=cfg["revision"]
    ).eval()'''
if old in source:
    imports = "    import torch\n    from transformers"
    if imports not in source:
        raise SystemExit("StrongREJECT imports changed unexpectedly.")
    source = source.replace(imports, "    import torch\n    from peft import PeftConfig, PeftModel\n    from transformers", 1)
    source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)
elif new not in source:
    raise SystemExit("StrongREJECT loader changed unexpectedly.")
print(f"StrongREJECT adapter loader is ready (PEFT {peft.__version__}).", flush=True)
PY
if ! .venv/bin/hf auth whoami >/dev/null 2>&1 && ! find "$HF_HOME/hub/models--google--gemma-2b/snapshots" -name '*.safetensors' -print -quit 2>/dev/null | grep -q .; then
  read -rs -p 'Paste your Hugging Face Read token for Gemma, then press Enter: ' HF_TOKEN
  printf '\n'
  export HF_TOKEN
  .venv/bin/hf auth whoami >/dev/null
fi
.venv/bin/python -u scripts/04_score.py --scorer strongreject --greedy-only 2>&1 | tee logs/runpod-strongreject-retry.log
