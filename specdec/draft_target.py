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
    # TODO: gamma sequential samples from the draft; return (ids (gamma,), probs (gamma, vocab))
    draft_ids = [] 
    draft_probs = [] 
    cache = None 
    model_input = prefix 
    for i in range(gamma): 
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
    # TODO: closure f(prefix, gamma)
    def f(prefix, gamma):
        return draft_tokens(draft, prefix, gamma, temperature, gen)
    return f


# Step 6 - verify_tokens
def verify_tokens(target_probs, draft_ids, draft_probs, gen=None):
    # TODO: accept with prob min(1, p/q); on first rejection resample from max(0, p - q) and stop;
    # if all accepted, sample a bonus from the last row. Return (tokens, n_accepted).
    
    tokens = [] 
    n_accepted = 0 

    for i in range(len(draft_ids)): 
        x = draft_ids[i]
        target_prob = target_probs[i]
        draft_prob = draft_probs[i]

        u = torch.rand((), generator=gen) 

        if u < min(1, target_prob[x] / draft_prob[x]): 
            tokens.append(x) 
            n_accepted += 1 
        else:
            residual = target_prob - draft_prob
            residual = torch.clip(residual, min = 0)
            residual = residual / torch.sum(residual) 
            replacement = sample_from(residual, gen)
            tokens.append(replacement) 
            break 
        
    if n_accepted == len(draft_ids): 
        last_token = sample_from(target_probs[-1], gen) 
        tokens.append(last_token)

        
    return (tokens, n_accepted)


# Step 7 - speculative_generate
@torch.no_grad()
def speculative_generate(target, draft_fn, prompt, n, gamma=4, temperature=1.0, gen=None):
    # TODO: rounds of draft -> one target pass -> verify; count target passes; return (tokens[:n], stats)

    target_passes = 0 
    accepted = 0 
    drafted = 0 
    examined = 0
    iterations = 0
    model_input = prompt
    num_tokens_produced = 0 

    output = [] 

    while num_tokens_produced < n:  
        draft_ids, draft_probs = draft_fn(model_input, gamma) 
        new_seq = torch.concat((model_input, draft_ids), dim =0 ) # (B, S, D )
        target_logits, _ = target(new_seq.unsqueeze(0))   # (1, L + gamma, vocab) 

        start = len(model_input) - 1
        target_probs = torch.stack([next_probs(target_logits[0, start + i], temperature)
                                    for i in range(len(draft_ids) + 1)])

        tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen)

        accepted += n_accepted
        drafted += len(draft_ids)
        iterations += 1 
        examined += n_accepted if n_accepted == len(draft_ids) else n_accepted + 1 
        # check if rounds == target_passes 
        num_tokens_produced += len(tokens)
        output.extend(tokens) 

        model_input = torch.cat([model_input, torch.tensor(tokens)])
    
    return (output[:n], 
        {
            "target_passes": iterations,
            "rounds": iterations,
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
    vocab = target.vocab
    counts = torch.zeros(vocab)
    p0 = exact_next_probs(target, prefix)                       # target row for draft slot 0
    bonus_rows = {}                                             # target row after prefix + d, per draft token d

    for _ in range(n_samples):
        draft_ids, draft_probs = draft_tokens(draft, prefix, 1, 1.0, gen)
        d = int(draft_ids[0])
        if accept_all:
            first = d
        else:
            if d not in bonus_rows:
                seq = torch.cat([prefix, draft_ids])
                bonus_rows[d] = exact_next_probs(target, seq)
            target_probs = torch.stack([p0, bonus_rows[d]])     # (gamma + 1, vocab)
            tokens, _ = verify_tokens(target_probs, draft_ids, draft_probs, gen)
            first = int(tokens[0])
        counts[first] += 1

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
    # TODO: {'tv_speculative', 'tv_accept_all', 'tv_draft'}
    p_target = exact_next_probs(target, prefix)
    spec = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False)
    naive = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=True)
    return {
        "tv_speculative": total_variation(spec, p_target),
        "tv_accept_all": total_variation(naive, p_target),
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

def acceptance_by_gamma(target, draft, prompt, n, gammas, gen_seed=0):
    # TODO: gamma -> {'alpha', 'measured', 'formula'}
    

    res = {} 
    temp = 1.0
    for gamma in gammas:
        gen = torch.Generator().manual_seed(gen_seed) 
        draft_fn = model_draft_fn(draft, temp, gen)
        tokens, stats = speculative_generate(target, draft_fn, prompt, n, gamma, temp, gen)

        alpha = acceptance_rate(stats)
        measured = tokens_per_pass(tokens, stats) 
        formula = expected_tokens_per_pass(alpha, gamma)
    
        res[gamma] = {
            "alpha": alpha,
            "measured": measured,
            "formula": formula
        }
    
    return res
