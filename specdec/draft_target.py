"""Draft-target speculation with exact verification.

The draft proposes gamma tokens and the target scores them all in one pass.
verify_tokens keeps each with probability min(1, p/q) and resamples the first
rejection from max(0, p - q), so the output follows the target's distribution.
check_distribution tests that claim, and expected_tokens_per_pass is the
formula that tokens per pass is compared with. Steps 5 to 9.
"""

import torch

from .target import next_probs, sample_from


# Step 5 - draft_tokens
@torch.no_grad()
def draft_tokens(draft, prefix, gamma, temperature=1.0, gen=None):
    # gamma samples from the draft, one after another; returns (draft_ids (gamma,), draft_probs (gamma, vocab_size)).
    draft_ids = []
    draft_probs = []
    cache = None
    model_input = prefix
    for _ in range(gamma):
        logits, cache = draft(model_input.unsqueeze(0), cache)
        probs = next_probs(logits[0, -1], temperature)
        draft_id = sample_from(probs, gen)
        draft_ids.append(draft_id)
        draft_probs.append(probs)
        model_input = torch.tensor([draft_id], dtype=torch.long, device=prefix.device)   # (1,)

    draft_ids = torch.tensor(draft_ids, dtype=torch.long)
    draft_probs = torch.stack(draft_probs)
    return (draft_ids, draft_probs)

def model_draft_fn(draft, temperature=1.0, gen=None):
    # A closure draft_fn(prefix, gamma).
    def draft_fn(prefix, gamma):
        return draft_tokens(draft, prefix, gamma, temperature, gen)
    return draft_fn


# Step 6 - verify_tokens
def verify_tokens(target_probs, draft_ids, draft_probs, gen=None):
    # Accept with probability min(1, p/q); at the first rejection, resample from max(0, p - q) and stop;
    # if all are accepted, sample a bonus from the last row. Returns (tokens, n_accepted).

    tokens = []
    n_accepted = 0

    for i in range(len(draft_ids)):
        token = draft_ids[i]
        p_row = target_probs[i]
        q_row = draft_probs[i]

        u = torch.rand((), generator=gen)

        if u < min(1, p_row[token] / q_row[token]):
            tokens.append(token)
            n_accepted += 1
        else:
            residual = p_row - q_row
            residual = torch.clip(residual, min = 0)
            residual = residual / torch.sum(residual)
            replacement = sample_from(residual, gen)
            tokens.append(replacement)
            break

    if n_accepted == len(draft_ids):
        bonus = sample_from(target_probs[-1], gen)
        tokens.append(bonus)


    return (tokens, n_accepted)


# Step 7 - speculative_generate
@torch.no_grad()
def speculative_generate(target, draft_fn, prompt, n_new, gamma=4, temperature=1.0, gen=None):
    # Rounds of draft -> one target pass -> verify; counts target passes; returns (tokens[:n_new], stats).

    target_passes = 0
    accepted = 0
    drafted = 0
    examined = 0
    rounds = 0
    context = prompt
    n_produced = 0

    output = []

    while n_produced < n_new:
        draft_ids, draft_probs = draft_fn(context, gamma)
        seq = torch.concat((context, draft_ids), dim =0 )  # (len(context) + gamma,)
        target_logits, _ = target(seq.unsqueeze(0))   # (1, len(seq), vocab_size)

        first_row = len(context) - 1
        target_probs = torch.stack([next_probs(target_logits[0, first_row + i], temperature)
                                    for i in range(len(draft_ids) + 1)])

        tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen)

        accepted += n_accepted
        drafted += len(draft_ids)
        rounds += 1
        examined += n_accepted if n_accepted == len(draft_ids) else n_accepted + 1
        # check if rounds == target_passes
        n_produced += len(tokens)
        output.extend(tokens)

        context = torch.cat([context, torch.tensor(tokens)])

    return (output[:n_new],
        {
            "target_passes": rounds,
            "rounds": rounds,
            "drafted": drafted,
            "examined": examined,
            "accepted": accepted
        }
    )




def tokens_per_pass(tokens, stats):
    return len(tokens) / stats["target_passes"]

def acceptance_rate(stats):
    return stats["accepted"] / stats["examined"]


# Step 8 - check_distribution
@torch.no_grad()
def exact_next_probs(model, prefix, temperature=1.0):
    logits, _ = model(prefix.unsqueeze(0))
    probs = next_probs(logits[0, -1], temperature)
    return probs

def total_variation(p, q):
    return float(0.5 * (p - q).abs().sum())

@torch.no_grad()
def first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False):
    vocab_size = target.vocab_size
    counts = torch.zeros(vocab_size)
    first_row = exact_next_probs(target, prefix)                # target row for draft slot 0
    bonus_rows = {}                                             # target row after prefix + draft_id, per draft token

    for _ in range(n_samples):
        draft_ids, draft_probs = draft_tokens(draft, prefix, 1, 1.0, gen)
        draft_id = int(draft_ids[0])
        if accept_all:
            first_token = draft_id
        else:
            if draft_id not in bonus_rows:
                seq = torch.cat([prefix, draft_ids])
                bonus_rows[draft_id] = exact_next_probs(target, seq)
            target_probs = torch.stack([first_row, bonus_rows[draft_id]])  # (gamma + 1, vocab_size)
            tokens, _ = verify_tokens(target_probs, draft_ids, draft_probs, gen)
            first_token = int(tokens[0])
        counts[first_token] += 1

    return counts / n_samples



@torch.no_grad()
def hardest_prefix(target, draft, data, length=20, stride=50):
    best_tv, best_start = -1.0, 0
    for start in range(0, len(data) - length + 1, stride):
        window = data[start:start + length]
        tv = total_variation(exact_next_probs(target, window), exact_next_probs(draft, window))
        if tv > best_tv:
            best_tv, best_start = tv, start
    return data[best_start:best_start + length]

def check_distribution(target, draft, prefix, n_samples=2000, gen=None):
    # Returns {'tv_speculative', 'tv_accept_all', 'tv_draft'}.
    p_target = exact_next_probs(target, prefix)
    spec_freqs = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False)
    accept_all_freqs = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=True)
    return {
        "tv_speculative": total_variation(spec_freqs, p_target),
        "tv_accept_all": total_variation(accept_all_freqs, p_target),
        "tv_draft": total_variation(exact_next_probs(draft, prefix), p_target),
    }


# Step 9 - expected_tokens_per_pass
def expected_tokens_per_pass(alpha, gamma):
    if alpha < 1:
        return (1 - alpha ** (gamma + 1)) / (1 - alpha)
    elif alpha == 1:
        return gamma + 1
    else:
        return

def acceptance_by_gamma(target, draft, prompt, n_new, gammas, gen_seed=0):
    # Returns gamma -> {'alpha', 'measured', 'formula'}.


    table = {}
    temperature = 1.0
    for gamma in gammas:
        gen = torch.Generator().manual_seed(gen_seed)
        draft_fn = model_draft_fn(draft, temperature, gen)
        tokens, stats = speculative_generate(target, draft_fn, prompt, n_new, gamma, temperature, gen)

        alpha = acceptance_rate(stats)
        measured = tokens_per_pass(tokens, stats)
        formula = expected_tokens_per_pass(alpha, gamma)

        table[gamma] = {
            "alpha": alpha,
            "measured": measured,
            "formula": formula
        }

    return table
