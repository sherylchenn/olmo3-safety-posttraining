# results/ (public)

Everything here is safe to publish: no model answer text, no judge reasoning,
no blinding keys. It is enough to rebuild every table and figure with
`python scripts/08_analyze.py`.

| Folder | Contents | Written by |
|---|---|---|
| `run_metadata/` | `prompts_index.csv` and `responses_index.csv` (ids and flags, no text), exact model revisions, chat-template hashes, generation settings | 01, 03 |
| `contamination/` | one row per prompt: flagged or not, best overlap, matched dataset | 02 |
| `scores/` | one JSONL per grader: `unsafe`, `refused`, grader-specific numbers, status | 04 |
| `labels/` | `hand_labels.csv`, `llm_labels.csv`, `self_agreement.json`, `llm_acceptance.json` | 06, 07 |
| `tables/` | every analysis table as CSV, plus `summary.json` | 08 |
| `figures/` | the three paper figures (PNG and PDF) | 08 |

Before publishing, spot-check that no file here contains answer text.
