"""Medusa heads, and the speedup table.

Extra heads on the target's last hidden state guess the tokens two, three and
four positions ahead, so the target drafts for itself, and the pass that checks
one round's guesses also starts the next round. speedup_table turns tokens per
pass into a simulated speedup, using an assumed cost per draft token.
Steps 12 to 14.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .draft_target import model_draft_fn, speculative_generate, tokens_per_pass, verify_tokens
from .ngram import ngram_speculation
from .target import generate, next_probs, sample_from


# Step 12 - MedusaHeads
class MedusaHeads(nn.Module):
    def __init__(self, d_model, vocab_size, n_heads):
        super().__init__()
        # n_heads heads, each Linear(d_model, d_model) -> SiLU -> Linear(d_model, vocab_size).
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, vocab_size)
            )
            for _ in range(n_heads)
        ])

    def forward(self, hidden):
        return torch.stack([
            head(hidden) for head in self.heads
        ], dim=0)

def get_medusa_batch(data, batch_size, seq_len, n_heads, gen):
    # x (batch_size, seq_len); labels (n_heads, batch_size, seq_len) with labels[j, :, t] = token at t + 2 + j.
    starts = torch.randint(
        0,
        len(data) - seq_len - n_heads - 2,
        (batch_size,),
        generator=gen
    )

    x = torch.stack([
        data[start : start + seq_len]
        for start in starts
    ])

    labels = torch.stack([
        torch.stack([
            data[start + j + 2 : start + j + 2 + seq_len]
            for start in starts
        ])
        for j in range(n_heads)
    ])

    return x, labels

def train_medusa(target, heads, data, steps, lr=3e-3, batch_size=32, seq_len=64, seed=0):
    # Frozen target hidden states; trains the heads on mean cross-entropy; returns the losses.
    gen = torch.Generator().manual_seed(seed)

    optimizer = torch.optim.AdamW(
        heads.parameters(),
        lr=lr
    )

    losses = []

    target.eval()
    heads.train()

    for _ in range(steps):
        x, labels = get_medusa_batch(
            data, batch_size, seq_len, len(heads.heads), gen
        )

        # Get target hidden representations.
        with torch.no_grad():
            _, _, hidden = target(x, return_hidden=True)     # (B, T, d_model)

        # Predict future tokens with all Medusa heads.
        logits = heads(hidden)

        # logits: (H, B, T, V) for H heads, batch B, length T, vocabulary V
        # labels: (H, B, T)

        H, B, T, V = logits.shape

        loss = F.cross_entropy(
            logits.reshape(H * B * T, V),
            labels.reshape(H * B * T)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return losses


# Step 13 - medusa_generate
@torch.no_grad()
def medusa_draft(heads, hidden_row, temperature=1.0, gen=None):
    # Samples one token from each head; returns (draft_ids (n_heads,), draft_probs (n_heads, vocab_size)).
    logits = heads(hidden_row)  # (n_heads, vocab_size)
    draft_probs = torch.stack([next_probs(row, temperature) for row in logits])
    draft_ids = torch.tensor([sample_from(dist, gen) for dist in draft_probs], dtype=torch.long)
    return draft_ids, draft_probs

@torch.no_grad()
def medusa_generate(target, heads, prompt, n_new, temperature=1.0, gen=None):
    # One target pass per round; carries context, next_token and hidden between rounds.
    stats = {"target_passes": 0, "rounds": 0, "drafted": 0, "examined": 0, "accepted": 0}
    output = []

    # Prompt pass: next_token = the token after the prompt; hidden = the row that predicted it.
    logits, _, hiddens = target(prompt.unsqueeze(0), return_hidden=True)
    stats["target_passes"] += 1
    next_token = sample_from(next_probs(logits[0, -1], temperature), gen)
    hidden = hiddens[0, -1]                                          # (d_model,)
    context = prompt

    while len(output) < n_new:
        draft_ids, draft_probs = medusa_draft(heads, hidden, temperature, gen)
        n_guesses = len(draft_ids)

        seq = torch.cat([context, torch.tensor([next_token]), draft_ids])
        logits, _, hiddens = target(seq.unsqueeze(0), return_hidden=True)
        stats["target_passes"] += 1

        next_pos = len(context)                                      # position of next_token
        target_probs = torch.stack([next_probs(logits[0, next_pos + i], temperature)
                                    for i in range(n_guesses + 1)])  # (n_guesses + 1, vocab_size)

        tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen)
        tokens = [int(token) for token in tokens]                    # n_accepted kept + 1 extra

        new_tokens = [next_token] + tokens[:n_accepted]
        output.extend(new_tokens)
        context = torch.cat([context, torch.tensor(new_tokens, dtype=torch.long)])
        next_token = tokens[n_accepted]                              # extra token → next round
        hidden = hiddens[0, next_pos + n_accepted]                   # row at last accepted position

        stats["rounds"] += 1
        stats["drafted"] += n_guesses
        stats["accepted"] += n_accepted
        stats["examined"] += n_accepted + (1 if n_accepted < n_guesses else 0)

    return output[:n_new], stats


# Step 14 - speedup_table
def simulated_speedup(tokens_per_target_pass, gamma, draft_cost):
    return tokens_per_target_pass / (1 + gamma * draft_cost)

def speedup_table(rows, draft_costs):
    lines = []
    for name, tokens, stats, gamma in rows:
        tpp = tokens_per_pass(tokens, stats)
        cost_per_guess = draft_costs.get(name, 0.0)
        speedup = simulated_speedup(tpp, gamma, cost_per_guess)
        lines.append(f"{name:12s} tokens/pass {tpp:5.2f}  draft cost {gamma * cost_per_guess:4.2f}  speedup {speedup:4.2f}x")
    return lines

def best_method(lines):
    def speedup(line):
        return float(line.rsplit("speedup", 1)[1].strip().rstrip("x"))
    return max(lines, key=speedup).split()[0]

def run_all_methods(target, draft, ngram, heads, prompt, n_new, gamma=4, seed=0):
    # Rows (name, tokens, stats, gamma) for plain, draft-target, ngram and medusa.

    rows = []

    gen = torch.Generator().manual_seed(seed)
    tokens, passes = generate(target, prompt, n_new, gen=gen)
    stats = {"target_passes": passes, "rounds": passes, "drafted": 0, "examined": 0, "accepted": 0}
    rows.append(("plain", tokens, stats, 0))

    gen = torch.Generator().manual_seed(seed)
    tokens, stats = speculative_generate(target, model_draft_fn(draft, gen=gen), prompt, n_new, gamma, gen=gen)
    rows.append(("draft-target", tokens, stats, gamma))

    gen = torch.Generator().manual_seed(seed)
    tokens, stats = ngram_speculation(target, ngram, prompt, n_new, gamma=gamma, gen=gen)
    rows.append(("ngram", tokens, stats, gamma))

    gen = torch.Generator().manual_seed(seed)
    tokens, stats = medusa_generate(target, heads, prompt, n_new, gen=gen)
    rows.append(("medusa", tokens, stats, heads.n_heads))

    return rows
