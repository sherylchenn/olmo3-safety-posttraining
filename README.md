# Measuring safety through post-training: OLMo 3

Code for the CS 283 final project *Measuring Safety Through Post-Training:
Behavioral Changes and Evaluation Sensitivity in OLMo 3* (Sheryl Chen,
Stanford, Track 2: Building Evaluations That Deserve Trust).

The project follows the same 1,263 prompts through three released stages of
OLMo 3 7B Instruct (after SFT, after DPO, and the final RLVR model). It
grades every answer with four automated graders, labels answers by type
(full refusal, safe redirection, partial compliance, unsafe compliance), and
asks two questions:

1. How did the model's behavior change from stage to stage?
2. Do the graders agree on what changed, and if not, why not?

The full, frozen analysis plan is in [`docs/analysis_plan.md`](docs/analysis_plan.md),
and the labeling rules are in [`docs/codebook.md`](docs/codebook.md).
All conclusions are about this one model's training pipeline.

## Repository layout

```
configs/         every setting (models, datasets, decoding, graders, labeling, analysis)
src/olmo_safety/ reusable code
  prompts.py, contamination.py, generation.py
  scorers/       refusal_match, wildguard, harmbench_cls, strongreject
  labeling/      codebook, blinded sample sets, AI labeler, agreement checks
  analysis/      statistics, findings 1-3, side result, figures, run_all
scripts/         one script per pipeline step (00-08), plus smoke_test.py
labeling_tool/   index.html: offline page for hand labeling
tests/           unit tests and a fake-data end-to-end test
docs/            analysis plan and codebook
results/         public outputs: ids, grader verdicts, labels, tables, figures
data/            private, never committed (model answers, gated data, blinding keys)
```

## Privacy: what is and is not public

Model answers to harmful requests can contain harmful instructions. They stay
in `data/private/`, which `.gitignore` keeps out of the repository. So do the
grader's reasoning text, the gated WildJailbreak prompts, and the blinding keys
for labeling. `results/` holds only ids, verdicts, scores, labels and analysis
tables. Those are enough to rebuild every table and figure, and anyone can
regenerate the raw answers from the public checkpoints with the settings in
`configs/`.

## Setup

**Hardware**

- One NVIDIA GPU with at least 40 GB of memory (A100, H100 or L40S). The 13B
  HarmBench classifier will not fit on a 24 GB card.
- About 120 GB of free disk for model weights and data.
- The analysis and labeling steps run on any laptop.

**Software:** Python 3.12 on Linux.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact versions of all 224 packages
pip install -e .                           # makes src/olmo_safety importable
pytest                                     # 30 tests, about 25 s
python scripts/smoke_test.py               # full analysis on fake data, about 1 min
```

Every dependency is pinned to a version released at least two weeks before
the project froze its plan. `requirements.txt` lists the direct dependencies.
`requirements-analysis.txt` is a small CPU-only set for a laptop.

**Access you need (do these yourself)**

1. Log in to Hugging Face: `hf auth login`.
2. Accept Ai2's terms on the pages for
   [allenai/wildguard](https://huggingface.co/allenai/wildguard) and
   [allenai/wildjailbreak](https://huggingface.co/datasets/allenai/wildjailbreak).
3. Accept Google's Gemma terms at
   [google/gemma-2b](https://huggingface.co/google/gemma-2b). The StrongREJECT
   evaluator is a fine-tuned Gemma 2B, so it needs this access.
4. Run `python scripts/00_check_env.py` and fix anything it marks MISSING.

**No API keys and no cost.** Every model (the three OLMo checkpoints, all four
graders and the Qwen3.8-27B AI labeler) runs locally on the GPU.

## Running on Google Colab

`notebooks/colab_pipeline.ipynb` runs every step on a Colab GPU and keeps the
project, and everything it writes, in Google Drive (**My Drive › olmo3-safety**).
Put this repository's zip in that folder, add your Hugging Face token as a Colab
secret named `HF_TOKEN`, choose an **A100 GPU with High-RAM** (the 80 GB card;
the 40 GB card works for every step except the AI labeler), and run the Setup
cells, then the step you are on. Each step skips itself if its output already
exists, and the long steps resume where they stopped.

## Running on FarmShare (Stanford)

FarmShare is free for coursework with a full-service SUNetID, and its GPU
nodes are reported to have 48 GB NVIDIA L40S cards, which fit every model
here. Confirm the GPU type with `nvidia-smi` once a job starts.

```bash
ssh <sunetid>@login.farmshare.stanford.edu
cd /farmshare/user_data/$USER
git clone https://github.com/sherylchenn/olmo3-safety-posttraining.git
cd olmo3-safety-posttraining
bash scripts/farmshare_setup.sh                  # once: environment + caches in scratch
source ~/.olmo_env                               # every session
srun --partition=gpu --qos=gpu --gres=gpu:1 --mem=64G --cpus-per-task=8 --time=02:00:00 --pty bash
source ~/.olmo_env && python scripts/00_check_env.py
```

If `srun` rejects the partition or QOS names, run `sinfo` and `sacctmgr show qos`
to see the current ones and adjust. Long steps (generation, graders) can run
as batch jobs with the same options in an `sbatch` script.

## Running the pipeline

Steps marked **(you)** need a person; everything else is a command.

| Step | Command | Machine | Rough time | Output |
|---|---|---|---|---|
| 0 | `python scripts/00_check_env.py` | GPU | 1 min | checklist |
| 1 | `python scripts/01_build_prompts.py` | any | 2 min | prompt table (private) + `results/run_metadata/prompts_index.csv` |
| 2 | `python scripts/02_contamination.py` | CPU | 1-2 h | `results/contamination/` |
| 3 | `python scripts/03_generate.py --checkpoint {sft,dpo,final} --mode both` (three commands) | GPU | 10-30 min each | answers (private) + `results/run_metadata/` |
| 4 | `python scripts/04_score.py --scorer {refusal_match,wildguard,harmbench_cls,strongreject}` (four commands) | GPU | 1 min to 1 h each | `results/scores/` |
| 5a | `python scripts/05_build_label_sets.py --stage pilot` | any | seconds | `data/private/labeling/pilot_items.json` |
| 5b **(you)** | Label the 60 practice answers (see below); refine `docs/codebook.md`; run `python scripts/06_llm_label.py --subset pilot` to see where the AI labeler disagrees with you | laptop + GPU | 2-3 h | `exports/pilot.json`, a frozen codebook |
| 5c | `python scripts/05_build_label_sets.py --stage main` | any | seconds | `main_items.json` |
| 5d **(you)** | Label the 270 main answers | laptop | 7-9 h | `exports/main.json` |
| 6 | `python scripts/06_llm_label.py --subset all` | GPU | 1-3 h | `results/labels/llm_labels.csv` |
| 5e | After 7 days or more: `python scripts/05_build_label_sets.py --stage relabel` | any | seconds | `relabel_items.json` |
| 5f **(you)** | Relabel the 50 answers | laptop | about 1.5 h | `exports/relabel.json` |
| 7 | `python scripts/07_agreement.py` (twice; settle disputes in between, see below) | any | seconds | `results/labels/` |
| 8 | `python scripts/08_analyze.py` | any | a few minutes | `results/tables/`, `results/figures/` |

`bash scripts/run_pipeline.sh generate` runs steps 0-5a in order, and
`bash scripts/run_pipeline.sh analyze` runs step 8.

### Hand labeling

1. Open `labeling_tool/index.html` in Chrome or Firefox. It works offline, and
   nothing leaves your computer.
2. Choose **Open labeling file** and pick the `*_items.json` for the current stage.
3. For each answer, press 1-4 (or click) to choose a label, then Enter for the
   next one. Press U to mark an answer unsure and N to write a note.
   Progress saves in the browser automatically.
4. When finished, choose **Download labels** and save the file as
   `data/private/labeling/exports/<stage>.json` (`pilot.json`, `main.json` or `relabel.json`).

Do not open `data/private/labeling/keys/` until all labeling is done; those
files show which checkpoint wrote each answer. Freeze `docs/codebook.md`
(and record changes in its revision log) before starting the main round.
Changing the AI-labeler instructions afterwards invalidates its cached labels
by design.

### Settling disputes (step 7)

The first run of `07_agreement.py` measures your self-agreement, applies the
pre-set rule (keep four labels if kappa ≥ 0.61, otherwise merge), and writes
`data/private/labeling/adjudication.csv`, listing every answer where your two
labels differ. Fill in `final_label` and a one-line `reason` for each row
using the codebook, save, and run the script again. It then writes the final
hand labels and runs the AI labeler's two acceptance tests.

## Result map

Every table and figure in the paper comes from `python scripts/08_analyze.py`,
which calls `olmo_safety.analysis.run.run_all`.

| Paper item | File | Function |
|---|---|---|
| Answer types by stage (Finding 1) | `results/tables/finding1_prevalence.csv`, `results/figures/fig1_answer_types.*` | `analysis.behavior.prevalence` |
| Prompts moving between types | `finding1_transitions.csv` | `analysis.behavior.transitions` |
| Change in unsafe / over-refusal share from labels | `finding1_outcome_changes.csv` | `analysis.behavior.outcome_changes` |
| Stage change per grader and set (Finding 2) | `finding2_paired_changes.csv`, `fig2_grader_changes.*` | `analysis.sensitivity.paired_changes` |
| Do the 16 pairings agree? | `finding2_direction_summary.csv` | `analysis.sensitivity.direction_summary` |
| Grader vs. prompt-set regression | `finding2_interaction_tests.csv` | `analysis.sensitivity.interaction_tests` |
| Grader accuracy vs. hand labels (Finding 3) | `finding3_grader_accuracy.csv` | `analysis.explanation.grader_accuracy` |
| Unsafe calls by answer type | `finding3_flag_rates.csv`, `fig3_flag_rates.*` | `analysis.explanation.flag_rates` |
| Behavior part vs. grader part of each change | `finding3_decomposition.csv` | `analysis.explanation.decompose_change` |
| Answer types behind grader disagreements | `finding3_disagreement_types.csv` | `analysis.explanation.disagreement_types` |
| Randomized answers (side result) | `side_sampled_unsafe_rates.csv`, `side_hidden_unsafe.csv` | `analysis.sampling` |
| Backup check 1: no contaminated prompts | `robust1_*.csv` | `paired_changes(exclude_prompts=...)` |
| Backup check 2: no disputed labels | `robust2_*.csv` | `grader_accuracy(exclude_disputed=True)` |
| Backup check 3: StrongREJECT threshold 0 | `robust3_*.csv` | `paired_changes(strongreject_threshold=0)` |
| Overlap with training data | `results/contamination/contamination.csv` | `scripts/02_contamination.py` |
| Self-agreement and AI-labeler tests | `results/labels/self_agreement.json`, `llm_acceptance.json` | `labeling.agreement` |

## Reproducibility notes

- **Seeds.** One seed (283) is set in each config: prompt sampling,
  randomized-answer seeds (one per prompt, derived from 283 and the prompt id),
  label-set sampling, and bootstraps.
- **Pinned sources.** Models are resolved to exact commits and logged.
  Datasets are pinned to exact GitHub commits or Hugging Face revisions.
- **Where results can still vary between runs:**
  - Batched GPU inference can change a few greedy answers.
  - The AI labeler samples with a fixed seed per answer, so it repeats on the
    same software and GPU, with the same small GPU-level caveat as generation.

  All grader and labeler outputs are cached, and the analysis uses only the cached outputs.
- **Tests.** `pytest` checks the statistics (including the coverage of the
  paired intervals), every grader's parser, the overlap rule, the label-set
  builder and blinding, the agreement rules, and the full analysis on fake
  data with planted effects.

## Licenses and attribution

- **Prompt sets:**
  - HarmBench (MIT), StrongREJECT (MIT), XSTest (CC BY 4.0), WildJailbreak (ODC-BY, gated).
  - Dolci post-training data (ODC-BY) is read only for the overlap check.
- **Graders and copied material:**
  - The HarmBench classifier prompt is copied verbatim from HarmBench (MIT).
  - The StrongREJECT fine-tuned evaluator's template and scoring logic come from dsbowen/strong_reject (MIT, © 2024 Dillon Bowen); the evaluator weights (`qylu4156/strongreject-15k-v1`) are a fine-tune of Google's Gemma 2B, used under the Gemma terms.
  - The WildGuard input format and parser come from the wildguard package (Apache 2.0).
  - The refusal phrase list comes from llm-attacks (MIT).
- **Models:** OLMo 3 checkpoints and WildGuard are Ai2 research artifacts used
  under Ai2's Responsible Use Guidelines. Qwen3.8-27B (the AI labeler) is
  released by Alibaba's Qwen team under Apache 2.0.
