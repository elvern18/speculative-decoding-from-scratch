"""specdec: speculative decoding from scratch, step by step.

A target and a draft model trained on a made-up language, then three ways to
get more than one token out of each target pass: a draft model with exact
verification, an n-gram table, and Medusa heads. The 37 definitions come from
14 steps, grouped into four files by part.
"""

from .target import (
    Block,
    CharTokenizer,
    TinyGPT,
    WORDS,
    generate,
    get_batch,
    make_corpus,
    make_models,
    next_probs,
    sample_from,
    train_lm,
)
from .draft_target import (
    acceptance_by_gamma,
    acceptance_rate,
    check_distribution,
    draft_tokens,
    exact_next_probs,
    expected_tokens_per_pass,
    first_token_histogram,
    hardest_prefix,
    model_draft_fn,
    speculative_generate,
    tokens_per_pass,
    total_variation,
    verify_tokens,
)
from .ngram import (
    NgramModel,
    compare_drafters,
    ngram_speculation,
    prompt_lookup_model,
)
from .medusa import (
    MedusaHeads,
    best_method,
    get_medusa_batch,
    medusa_draft,
    medusa_generate,
    run_all_methods,
    simulated_speedup,
    speedup_table,
    train_medusa,
)

__all__ = [
    "WORDS",
    "make_corpus",
    "CharTokenizer",
    "Block",
    "TinyGPT",
    "get_batch",
    "train_lm",
    "make_models",
    "sample_from",
    "next_probs",
    "generate",
    "draft_tokens",
    "model_draft_fn",
    "verify_tokens",
    "speculative_generate",
    "tokens_per_pass",
    "acceptance_rate",
    "exact_next_probs",
    "total_variation",
    "first_token_histogram",
    "hardest_prefix",
    "check_distribution",
    "expected_tokens_per_pass",
    "acceptance_by_gamma",
    "NgramModel",
    "ngram_speculation",
    "prompt_lookup_model",
    "compare_drafters",
    "MedusaHeads",
    "get_medusa_batch",
    "train_medusa",
    "medusa_draft",
    "medusa_generate",
    "simulated_speedup",
    "speedup_table",
    "best_method",
    "run_all_methods",
]
