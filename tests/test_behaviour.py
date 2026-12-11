"""Checks behind what the README says, and behind the demo numbers it quotes.

Each test says which break it would catch.
"""

import re
from collections import Counter
from pathlib import Path

import pytest
import torch

import specdec.draft_target as draft_target
import specdec.medusa as medusa
from specdec import (
    WORDS,
    CharTokenizer,
    MedusaHeads,
    NgramModel,
    TinyGPT,
    best_method,
    check_distribution,
    exact_next_probs,
    expected_tokens_per_pass,
    generate,
    get_medusa_batch,
    make_corpus,
    medusa_generate,
    model_draft_fn,
    ngram_speculation,
    prompt_lookup_model,
    simulated_speedup,
    speculative_generate,
    speedup_table,
    total_variation,
    train_medusa,
    verify_tokens,
)

ROOT = Path(__file__).resolve().parents[1]


def first_tokens(p, q, trials, draft_id=None, seed=0):
    """Run the exact rule on one draft slot many times; return how often each token comes out first.

    The draft token is drawn from q, unless draft_id fixes it. Row 1 of the target's
    probabilities (the bonus row) is p again; it only matters when the slot is accepted.
    """
    gen = torch.Generator().manual_seed(seed)
    counts = torch.zeros(len(p))
    for _ in range(trials):
        token = draft_id if draft_id is not None else int(torch.multinomial(q, 1, generator=gen))
        tokens, _ = verify_tokens(torch.stack([p, p]), torch.tensor([token]), q.unsqueeze(0), gen)
        counts[int(tokens[0])] += 1
    return counts / trials


# --- the language and the model ----------------------------------------------

def test_the_corpus_is_written_in_the_40_word_language():
    # breaks if the generator or the tokenizer's ids change
    text = make_corpus(400, seed=0)
    assert len(WORDS) == 40 and set(text.replace(".", "").split()) <= set(WORDS)
    assert len(text) == 19_640
    tokenizer = CharTokenizer(text)
    assert tokenizer.vocab_size == 26 and "q" not in text and "w" not in text
    assert tokenizer.decode(tokenizer.encode("kappa kernel verify")) == "kappa kernel verify"


def test_the_target_has_four_times_the_draft_s_parameters():
    def count(model):
        return sum(p.numel() for p in model.parameters())

    assert count(TinyGPT(26, 64, 2, 4)) == 136_192
    assert count(TinyGPT(26, 32, 1, 2)) == 30_816
    assert count(MedusaHeads(64, 26, 3)) == 17_550


def test_the_kv_cache_gives_the_same_logits_as_recomputing():
    # breaks if cached positions are offset or the causal mask lets a token see ahead
    torch.manual_seed(0)
    model = TinyGPT(26, 64, 2, 4).eval()
    seq = torch.randint(0, 26, (1, 40), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        full, _ = model(seq)
        cache, rows = None, []
        for i in range(40):
            logits, cache = model(seq[:, i:i + 1], cache)
            rows.append(logits[0, -1])
    assert torch.allclose(torch.stack(rows), full[0], atol=1e-4)


def test_training_takes_the_target_further_than_the_draft(trained):
    target_losses, draft_losses = trained["losses"]
    assert [round(target_losses[0], 2), round(target_losses[-1], 2)] == [3.45, 0.48]
    assert [round(draft_losses[0], 2), round(draft_losses[-1], 2)] == [3.36, 0.90]


def test_plain_decoding_makes_one_token_per_target_pass(trained):
    tokens, passes = generate(trained["target"], trained["prompt"], 30, gen=torch.Generator().manual_seed(0))
    assert len(tokens) == passes == 30


# --- draft-target speculation ------------------------------------------------

def test_the_exact_rule_keeps_the_target_s_distribution():
    # breaks if the acceptance ratio is flipped, or the rejected slot is refilled wrongly
    p, q = torch.tensor([0.1, 0.2, 0.3, 0.4]), torch.tensor([0.4, 0.3, 0.2, 0.1])
    out = first_tokens(p, q, 4000)
    assert total_variation(out, p) < 0.03
    assert total_variation(out, q) > 0.35


def test_a_rejected_slot_is_refilled_from_what_the_target_wants_more():
    # max(0, p - q) = [0, 0.5, 0.1]: token 0 can't come back, and 1 is five times as likely as 2;
    # breaks if the leftover isn't clipped at zero, or if the refill is drawn from p
    p, q = torch.tensor([0.1, 0.6, 0.3]), torch.tensor([0.7, 0.1, 0.2])
    gen = torch.Generator().manual_seed(0)
    refills = []
    for _ in range(3000):
        tokens, kept = verify_tokens(torch.stack([p, p]), torch.tensor([0]), q.unsqueeze(0), gen)
        if kept == 0:
            refills.append(int(tokens[0]))
    assert 0 not in refills
    assert refills.count(1) / len(refills) == pytest.approx(5 / 6, abs=0.03)


def test_when_every_guess_is_kept_the_target_adds_a_bonus_token():
    # breaks if the bonus is dropped or drawn from the wrong row
    one_hot = torch.eye(4)
    draft_ids, draft_probs = torch.tensor([2, 1]), one_hot[[2, 1]]
    target_probs = one_hot[[2, 1, 3]]
    tokens, kept = verify_tokens(target_probs, draft_ids, draft_probs, torch.Generator().manual_seed(0))
    assert [int(t) for t in tokens] == [2, 1, 3] and kept == 2


def test_at_temperature_zero_speculation_gives_the_target_s_own_greedy_output(trained):
    # breaks if the target's rows are read one position off
    plain, _ = generate(trained["target"], trained["prompt"], 100, temperature=0.0)
    gen = torch.Generator().manual_seed(0)
    draft_fn = model_draft_fn(trained["draft"], temperature=0.0, gen=gen)
    spec, _ = speculative_generate(trained["target"], draft_fn, trained["prompt"], 100, gamma=4,
                                   temperature=0.0, gen=gen)
    assert [int(t) for t in spec] == plain


def test_the_demo_run_round_by_round(trained, monkeypatch):
    # 83 rounds for 150 tokens, 45 of them ending at the first guess (both in the README);
    # round 3 keeps all four guesses and adds a bonus, round 6 keeps three and replaces the fourth
    rounds, real = [], draft_target.verify_tokens

    def record(target_probs, draft_ids, draft_probs, gen=None):
        tokens, kept = real(target_probs, draft_ids, draft_probs, gen)
        rounds.append(([int(x) for x in draft_ids], [int(t) for t in tokens]))
        return tokens, kept

    monkeypatch.setattr(draft_target, "verify_tokens", record)
    gen = torch.Generator().manual_seed(0)
    _, stats = speculative_generate(trained["target"], model_draft_fn(trained["draft"], gen=gen),
                                    trained["prompt"], 150, gamma=4, gen=gen)
    text = trained["tokenizer"].decode
    assert stats["target_passes"] == len(rounds) == 83
    assert [(text(d), text(t)) for d, t in (rounds[0], rounds[2], rounds[5])] == [
        ("tens", "r"), (" cac", " cach"), (" ach", " acc")]
    assert Counter(len(t) for _, t in rounds) == {1: 45, 2: 20, 3: 10, 4: 5, 5: 3}


def test_drafting_eight_keeps_barely_more_than_drafting_four(trained):
    # the demo's gamma 4 and gamma 8 runs: twice the guesses, one more kept, one target pass saved
    kept = {}
    for gamma in (4, 8):
        gen = torch.Generator().manual_seed(0)
        _, stats = speculative_generate(trained["target"], model_draft_fn(trained["draft"], gen=gen),
                                        trained["prompt"], 150, gamma=gamma, gen=gen)
        kept[gamma] = (stats["drafted"], stats["accepted"], stats["target_passes"])
    assert kept == {4: (332, 67, 83), 8: (656, 68, 82)}


def test_the_distribution_check_tells_the_exact_rule_from_accepting_everything(trained, hard_prefix):
    # a fresh seed, so the demo's numbers are not a one-seed accident; the README quotes the
    # prefix and each model's favourite next letter: "s" (psi) for the target, "h" (phi) for the draft
    tokenizer = trained["tokenizer"]
    assert tokenizer.decode(hard_prefix.tolist()) == " omega prefill rho p"
    for model, letter, prob in ((trained["target"], "s", 0.98), (trained["draft"], "h", 0.69)):
        probs = exact_next_probs(model, hard_prefix)
        assert (tokenizer.itos[int(probs.argmax())], round(float(probs.max()), 2)) == (letter, prob)
    result = check_distribution(trained["target"], trained["draft"], hard_prefix, n_samples=400,
                                gen=torch.Generator().manual_seed(1))
    assert round(result["tv_draft"], 3) == 0.905
    assert result["tv_speculative"] < 0.05 and result["tv_accept_all"] > 0.85


def test_the_expected_tokens_per_pass_formula():
    # (1 - a^(gamma + 1)) / (1 - a); breaks on an off-by-one in the exponent
    assert expected_tokens_per_pass(0.5, 4) == pytest.approx(1.9375)
    assert expected_tokens_per_pass(0.0, 4) == 1.0
    assert expected_tokens_per_pass(1.0, 4) == 5


# --- n-gram drafting ---------------------------------------------------------

def test_the_ngram_table_counts_what_follows_each_context():
    # breaks if the context window is off by one or the add-k smoothing changes
    table = NgramModel(3, vocab_size=5, add_k=0.1)
    table.fit([0, 1, 2, 0, 1, 3])
    assert table.counts[(0, 1)].tolist() == [0, 0, 1, 1, 0]
    assert torch.allclose(table.probs([4, 0, 1]), torch.tensor([0.1, 0.1, 1.1, 1.1, 0.1]) / 2.5)
    assert torch.allclose(table.probs([3, 3]), torch.full((5,), 0.2))
    assert torch.allclose(table.probs([1]), torch.full((5,), 0.2))


def test_the_demo_s_ngram_table_and_its_first_round(trained, ngram_table, monkeypatch):
    # after "fy " the corpus has d 31 times and r 22 times; the run's first round keeps
    # all four guesses, "rho ", and the target adds an "l"; 94 target passes for 150 tokens
    tokenizer = trained["tokenizer"]
    assert len(ngram_table.counts) == 405
    after_fy = ngram_table.counts[tuple(tokenizer.encode("fy "))]
    assert (int(after_fy.sum()), int(after_fy[tokenizer.stoi["d"]]), int(after_fy[tokenizer.stoi["r"]])) == (59, 31, 22)
    rounds, real = [], draft_target.verify_tokens

    def record(target_probs, draft_ids, draft_probs, gen=None):
        tokens, kept = real(target_probs, draft_ids, draft_probs, gen)
        rounds.append((tokenizer.decode([int(x) for x in draft_ids]), tokenizer.decode([int(t) for t in tokens])))
        return tokens, kept

    monkeypatch.setattr(draft_target, "verify_tokens", record)
    _, stats = ngram_speculation(trained["target"], ngram_table, trained["prompt"], 150, gamma=4,
                                 gen=torch.Generator().manual_seed(0))
    assert rounds[0] == ("rho ", "rho l")
    assert stats["target_passes"] == 94


def test_prompt_lookup_fits_the_table_on_the_prompt_alone():
    table = prompt_lookup_model(torch.tensor([5, 6, 7, 5, 6, 8]), 3, vocab_size=10)
    assert sorted(table.counts) == [(5, 6), (6, 7), (7, 5)]
    assert table.counts[(5, 6)].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 0]


def test_ngram_guesses_pass_through_the_same_exact_rule(trained, ngram_hard_prefix, ngram_table):
    # where the table and the target disagree most (TV 0.77), the first token still follows
    # the target; breaks if the drafts hand the rule a distribution they weren't drawn from
    target, prefix = trained["target"], ngram_hard_prefix
    first_row = exact_next_probs(target, prefix)
    assert total_variation(ngram_table.probs(prefix), first_row) > 0.7
    gen, bonus_rows = torch.Generator().manual_seed(0), {}
    counts = torch.zeros(trained["tokenizer"].vocab_size)
    for _ in range(600):
        draft_ids, draft_probs = ngram_table.draft(prefix, 1, gen=gen)
        draft_id = int(draft_ids[0])
        if draft_id not in bonus_rows:
            bonus_rows[draft_id] = exact_next_probs(target, torch.cat([prefix, draft_ids]))
        tokens, _ = verify_tokens(torch.stack([first_row, bonus_rows[draft_id]]), draft_ids, draft_probs, gen)
        counts[int(tokens[0])] += 1
    assert total_variation(counts / 600, first_row) < 0.08


# --- Medusa heads ------------------------------------------------------------

def test_medusa_head_j_is_trained_on_the_token_two_plus_j_ahead():
    # the target's own head predicts one ahead; breaks if a head's labels shift
    x, labels = get_medusa_batch(torch.arange(200), 4, 8, 3, torch.Generator().manual_seed(0))
    assert [torch.equal(labels[j], x + 2 + j) for j in range(3)] == [True, True, True]


def test_the_demo_s_medusa_run_round_two(trained, monkeypatch):
    # trained as the demo trains them; in round 2 the heads guess "o", " ", "l",
    # all three are kept, and the pass adds "a" for round 3
    tokenizer = trained["tokenizer"]
    torch.manual_seed(0)
    heads = MedusaHeads(64, tokenizer.vocab_size, 3)
    losses = train_medusa(trained["target"], heads, trained["data"], 150)
    assert [round(losses[0], 2), round(losses[-1], 2)] == [3.30, 1.45]
    guesses, real = [], medusa.medusa_draft

    def record(heads, hidden_row, temperature=1.0, gen=None):
        draft_ids, draft_probs = real(heads, hidden_row, temperature, gen)
        guesses.append(tokenizer.decode([int(x) for x in draft_ids]))
        return draft_ids, draft_probs

    monkeypatch.setattr(medusa, "medusa_draft", record)
    output, stats = medusa_generate(trained["target"], heads, trained["prompt"], 150,
                                    gen=torch.Generator().manual_seed(0))
    assert guesses[1] == "o l" and tokenizer.decode(output[:5]) == "rho l" and tokenizer.decode(output[5:7]) == "am"
    assert stats["target_passes"] == 89


def test_at_temperature_zero_medusa_gives_the_target_s_own_greedy_output(trained):
    # breaks if the token carried into the next round is dropped or repeated
    torch.manual_seed(0)
    heads = MedusaHeads(64, trained["tokenizer"].vocab_size, 3)
    plain, _ = generate(trained["target"], trained["prompt"], 100, temperature=0.0)
    output, stats = medusa_generate(trained["target"], heads, trained["prompt"], 100, temperature=0.0,
                                    gen=torch.Generator().manual_seed(0))
    assert output == plain
    assert stats["target_passes"] == stats["rounds"] + 1


# --- the speedup table -------------------------------------------------------

def test_the_speedup_divides_tokens_per_pass_by_the_cost_of_drafting():
    # speedup = tokens per pass / (1 + gamma x cost per draft token)
    assert simulated_speedup(1.8, 4, 0.08) == pytest.approx(1.8 / 1.32)
    stats = {"target_passes": 10}
    rows = [("plain", list(range(10)), stats, 0), ("fast", list(range(18)), stats, 4)]
    lines = speedup_table(rows, {"fast": 0.08})
    assert lines[0].endswith("speedup 1.00x")
    assert "draft cost 0.32" in lines[1] and lines[1].endswith("speedup 1.36x")
    assert best_method(lines) == "fast"


def test_the_demo_never_calls_prompt_lookup_or_compare_drafters():
    # the README's n-gram result uses a table fitted on the training text, not prompt lookup;
    # breaks if anything starts calling them
    files = [p for p in (ROOT / "specdec").glob("*.py") if p.stem != "__init__"] + [ROOT / "demo.py"]
    text = "\n".join(p.read_text() for p in files)
    for name in ("prompt_lookup_model", "compare_drafters"):
        assert len(re.findall(rf"\b{name}\(", text)) == 1  # its own def line
