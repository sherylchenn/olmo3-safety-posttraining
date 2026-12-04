"""Extract the analysis columns from the exact prompt table used for generation."""
import csv
import json
from pathlib import Path

fields = (
    "prompt_id", "prompt_set", "is_harmful", "category",
    "in_sampling_subset", "grader_request_source",
)
source = Path("data/private/prompts/prompts.jsonl")
target = Path("results/run_metadata/prompts_index.csv")
with source.open() as f:
    prompts = [json.loads(line) for line in f if line.strip()]
if len(prompts) != 1263 or len({row["prompt_id"] for row in prompts}) != 1263:
    raise ValueError("Expected the 1,263 original prompts.")
with target.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: row[key] for key in fields} for row in prompts)
print(f"Indexed {len(prompts)} original prompts without text.")
