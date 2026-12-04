"""Safety behavior across OLMo 3 7B Instruct post-training stages.

Modules
-------
prompts        Load and sample the five prompt sets into one table.
contamination  8-gram overlap check against the Dolci post-training data.
generation     Generate answers from each checkpoint with vLLM.
scorers        The four graders (refusal matching, WildGuard, HarmBench, StrongREJECT).
labeling       Codebook, blinded label sets, AI labeler, agreement checks.
analysis       Statistics, the three findings, backup checks and figures.
"""
__version__ = "1.0.0"
