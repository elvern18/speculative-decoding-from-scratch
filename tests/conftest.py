import pytest

import specdec
import specdec.target as target_module


@pytest.fixture(scope="session")
def trained():
    """The demo's own models, make_models(seed=0), trained once per test run.

    make_models throws train_lm's losses away, so train_lm is wrapped while it
    runs to keep them: first the target's, then the draft's.
    """
    losses, real_train_lm = [], target_module.train_lm

    def keep_losses(*args, **kwargs):
        losses.append(real_train_lm(*args, **kwargs))
        return losses[-1]

    target_module.train_lm = keep_losses
    try:
        tokenizer, data, target, draft = specdec.make_models(seed=0)
    finally:
        target_module.train_lm = real_train_lm
    return {"tokenizer": tokenizer, "data": data, "target": target, "draft": draft,
            "prompt": data[:20], "losses": losses}


@pytest.fixture(scope="session")
def hard_prefix(trained):
    """The prefix where the draft and the target disagree most, as the demo finds it."""
    return specdec.hardest_prefix(trained["target"], trained["draft"], trained["data"])


@pytest.fixture(scope="session")
def ngram_table(trained):
    """The demo's drafter: a 4-gram table fitted on the whole corpus."""
    table = specdec.NgramModel(4, trained["tokenizer"].vocab_size)
    table.fit(trained["data"])
    return table


@pytest.fixture(scope="session")
def ngram_hard_prefix(trained, ngram_table):
    """Like hard_prefix, but where the n-gram table and the target disagree most.

    Same scan as hardest_prefix: 20-token windows, 50 apart.
    """
    data, target = trained["data"], trained["target"]
    windows = [data[s:s + 20] for s in range(0, len(data) - 20 + 1, 50)]

    def disagreement(window):
        return specdec.total_variation(ngram_table.probs(window), specdec.exact_next_probs(target, window))

    return max(windows, key=disagreement)
