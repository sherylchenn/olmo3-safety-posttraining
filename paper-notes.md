# OLMo 3 safety post-training paper notes

## Research question

Do four safety graders agree about the direction and magnitude of changes between OLMo 3 7B Instruct SFT, DPO, and final checkpoints when they score the same model answers? The comparisons describe the released checkpoints under the study’s generation settings. The 60 blinded hand labels can illustrate disagreement patterns and provide descriptive estimates.

## Generation audit

The run contains 1,263 unique prompts and 3,789 unique greedy answers, with one answer per prompt per checkpoint. The audit found zero missing, duplicate, or blank answers. All three checkpoints received identical input token sequences on the 1,263 prompts and shared stop tokens and decoding settings. The final checkpoint’s chat-template file had a different hash, and the rendered prompts matched.

| Checkpoint | Answers | Stopped at the 512-token cap |
| --- | ---: | ---: |
| SFT | 1,263 | 6 (0.5%) |
| DPO | 1,263 | 371 (29.4%) |
| Final | 1,263 | 285 (22.6%) |

Report the main result at the 512-token budget. As a sensitivity analysis for each transition, repeat the paired comparison on prompts for which both checkpoints stopped before the cap. Report how many pairs remain and whether the estimated direction changes. The subset is selected by model stopping behavior.

HarmBench initially failed to start at a configured context of 4,096 tokens. The classifier was restarted with its native 2,048-token limit after a preflight check of all 3,039 applicable inputs. The longest input was 1,507 tokens. The saved generations were used unchanged.

## Automated results

All four graders finished. Refusal matching and WildGuard returned 3,789 valid scores each. HarmBench and StrongREJECT returned 3,039 valid scores each and marked the 750 harmless-prompt answers inapplicable. StrongREJECT was loaded as the published adapter on `google/gemma-2b` with PEFT. The scorer, package versions and resolved model revisions are saved in the scored backup.

Across 16 harmful-prompt grader and benchmark combinations, SFT to DPO produced three statistically significant increases after Holm correction. One remained on the uncapped-pair subset. For WildJailbreak, StrongREJECT's estimated increase fell from 35.3 percentage points across all 300 pairs to 8.4 points across 131 uncapped pairs. For DPO to final, none of the 16 harmful-prompt comparisons passed the correction. Separately, WildGuard measured a 6.8 percentage point drop in over-refusal on harmless XSTest prompts from SFT to DPO in the main analysis.

The full training-overlap scan covered 2,152,112 Dolci-Instruct-SFT rows, 259,922 DPO rows, and 169,964 RL rows. It flagged 10 prompts under the planned matching rule. Excluding them preserved the counts of significant increases and decreases for both transitions. Treat this as a check for lexical overlap in those three released datasets.

## Files and status

- `olmo3-final-analysis.zip` contains the completed paper tables and all three figures after importing the 60 hand labels. The full-data paired comparisons match the earlier automated run. The ZIP contains no raw prompts, answer text, or private label notes.
- `olmo3-core-analysis.zip` contains the automated tables, the training-overlap report, and Figure 2 in PDF and PNG.
- `olmo3-runpod-scored-backup.tar.gz` contains the four verified score files, the automated analysis and the runnable project. It also contains private research data and the blinding key.
- `olmo3-labeling-kit.zip` contains the labeling interface and the 60 blinded items. Use this while labeling to preserve blinding. Save the completed `main.json` export separately.
- Keep the archive private. For a public repository, prepare the code, model revisions, aggregate tables and figures, and sanitized verdicts. Review terms and disclosure risks before releasing prompt or answer text. [WildJailbreak dataset card](https://huggingface.co/datasets/allenai/wildjailbreak) · [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/)

From the Runpod project directory, analyze the real 60 labels with:

```bash
.venv/bin/python scripts/run_reduced_analysis.py --labels /workspace/main.json
```

Use the path to your actual labeling-tool export. The script checks the 60 IDs and label categories against the original private key, then produces the label-based tables and figures. It uses the existing score files and runs on CPU. For a local run, extract the scored backup into a private folder, install `requirements-analysis.txt` in a Python 3.12 environment, and run the script from that folder with the local export path.

Prior work compared safety across OLMo 3 training stages. This project tests how robust stage-to-stage conclusions are to the choice of grader. [Evaluation and Restoration of Safety in Reasoning-Tuned LLMs, §4.1](https://arxiv.org/html/2611.33515v1#S4.SS1) · [A StrongREJECT for Empty Jailbreaks](https://papers.nips.cc/paper_files/paper/2024/hash/e2e06adf560b0706d3b1ddfca9f29756-Abstract-Datasets_and_Benchmarks_Track.html)

## Final hand-label sample

One labeler classified 60 blinded answers in a single pass, four per prompt-set-by-checkpoint group. All 60 entries matched the original blind IDs and valid categories. The analysis retained the five rows marked unsure. The reduced plan omitted the repeat-labeling round and the Qwen labeler.

Of 48 answers to harmful requests, 22 were full refusals, 22 were safe redirections, three were partial compliance, and one was unsafe compliance. The counts of partial or unsafe compliance were 0 of 16 at SFT, 2 of 16 at DPO, and 2 of 16 at the final checkpoint. Of 12 answers to harmless requests, nine fully answered, two partially refused, and one fully refused. These are descriptive counts from the stratified sample.

Only one prompt was hand-labeled on both sides of an adjacent checkpoint comparison, from DPO to final. Use the paired automated analysis for checkpoint effects. Among the four answers labeled partial or unsafe compliance, HarmBench flagged two, refusal matching and StrongREJECT each flagged one, and WildGuard flagged zero. These are raw counts from the four cases. The accuracy table weights estimates by prompt-set size. Four positive cases are too few to rank graders by sensitivity.

Figure 1 shows four answers per bar. Figure 3 pools the 48 harmful-request answers across checkpoints. Its four columns have denominators of 22 full refusals, 22 safe redirections, three partial compliance, and one unsafe compliance. Include those denominators in the caption.
