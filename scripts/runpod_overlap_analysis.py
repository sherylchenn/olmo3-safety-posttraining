"""Repeat the paired analysis after excluding prompts flagged by the full scan."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path.cwd() / "src"))

from olmo_safety.analysis import sensitivity
from olmo_safety.analysis.data import load_inputs
from olmo_safety.config import load_config, repo_path

report = json.loads((repo_path("contamination_dir") / "summary.json").read_text())
expected = {
    "allenai/Dolci-Instruct-SFT",
    "allenai/Dolci-Instruct-DPO",
    "allenai/Dolci-Instruct-RL",
}
counts = report["rows_checked"]
if report["limit"] is not None or set(counts) != expected or any(n <= 0 for n in counts.values()):
    raise ValueError("Expected an unrestricted scan of all three Dolci datasets.")

inputs = load_inputs()
if len(inputs.contamination) != 1263 or inputs.contamination["prompt_id"].nunique() != 1263:
    raise ValueError("The overlap table does not contain the 1,263 prompt IDs.")
flagged = set(inputs.contamination.loc[inputs.contamination["contaminated"], "prompt_id"])
changes = sensitivity.paired_changes(inputs, load_config("analysis")["alpha"], exclude_prompts=flagged)
tables = repo_path("tables_dir")
changes.to_csv(tables / "robust1_no_contaminated_paired_changes.csv", index=False)
direction = sensitivity.direction_summary(changes)
direction.to_csv(tables / "robust1_no_contaminated_direction_summary.csv", index=False)
print(f"Overlap scan completed; {len(flagged)} prompts flagged.")
print(direction.to_string(index=False))
