# Project handoff

Start with paper-notes.md for the research question, methods, and interpretation. The project ran 1,263 prompts at three OLMo 3 Instruct checkpoints and produced 3,789 answers. All four automated graders are complete. The 60 blinded hand labels have been incorporated.

- results/tables and results/figures contain final analyses for the paper.
- results/scores contains verdicts and numeric grader outputs.
- results/labels/hand_labels.csv contains label categories keyed by response ID.
- results/run_metadata records model revisions and indexes.
- scripts, src, configs, and docs contain the project code and methods.

The analysis can be rerun on CPU with Python 3.12. Install from requirements-analysis.txt, then run python scripts/08_analyze.py from the project directory. Saved results include the additional uncapped-pair sensitivity tables.

This copy omits raw prompts and model answers, the blinding key, free-text hand-label notes, credentials, and the installed environment. Answer generation and label import require the original private inputs. Qwen labeling and randomized generation were omitted under the reduced plan.
