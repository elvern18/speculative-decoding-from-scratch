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
    def __init__(self, d, vocab, k):
        super().__init__()
        # TODO: k heads Linear(d, d) -> SiLU -> Linear(d, vocab)
        self.d = d 
        self.vocab = vocab 
        self.k = k 
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, vocab)
            )
            for _ in range(k)
        ])
         
    def forward(self, hidden):
        return torch.stack([
            head(hidden) for head in self.heads
        ], dim=0)

def get_medusa_batch(data, batch, seq_len, k, gen):
    # TODO: x (batch, seq_len); ys (k, batch, seq_len) with ys[j, :, t] = token at t + 2 + j
    starts = torch.randint(
        0,
        len(data) - seq_len - k - 2,
        (batch,),
        generator=gen
    )

    x = torch.stack([
        data[s : s + seq_len]
        for s in starts
    ])

    ys = torch.stack([
        torch.stack([
            data[s + j + 2 : s + j + 2 + seq_len]
            for s in starts
        ])
        for j in range(k)
    ])

    return x, ys

def train_medusa(target, heads, data, steps, lr=3e-3, batch=32, seq_len=64, seed=0):
    # TODO: frozen target hidden states; train heads on mean cross-entropy; return losses
    gen = torch.Generator().manual_seed(seed)

    optimizer = torch.optim.AdamW(
        heads.parameters(),
        lr=lr
    )

    losses = []

    target.eval()
    heads.train()

    for _ in range(steps):
        x, ys = get_medusa_batch(
            data, batch, seq_len, len(heads.heads), gen
        )

        # Get target hidden representations.
        with torch.no_grad():
            _, _, hidden = target(x, return_hidden=True)     # (B, T, d)

        # Predict future tokens with all Medusa heads.
        logits = heads(hidden)

        # logits: (k, batch, seq_len, vocab)
        # ys:     (k, batch, seq_len)

        k, B, T, V = logits.shape

        loss = F.cross_entropy(
            logits.reshape(k * B * T, V),
            ys.reshape(k * B * T)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return losses


# Step 13 - medusa_generate
@torch.no_grad()
def medusa_draft(heads, hidden_row, temperature=1.0, gen=None):
    # TODO: sample one token from each head; (ids (k,), probs (k, vocab))
    logits = heads(hidden_row)                                   # (k, vocab)
    probs = torch.stack([next_probs(row, temperature) for row in logits])
    ids = torch.tensor([sample_from(p, gen) for p in probs], dtype=torch.long)
    return ids, probs                        

@torch.no_grad()
def medusa_generate(target, heads, prompt, n, temperature=1.0, gen=None):
    # TODO: one target pass per round; carry ids, x_next and hidden between rounds
    stats = {"target_passes": 0, "rounds": 0, "drafted": 0, "examined": 0, "accepted": 0}
    out = []

    # Prompt pass: x_next = token after the prompt; hidden = the row that predicted it.
    logits, _, hid = target(prompt.unsqueeze(0), return_hidden=True)
    stats["target_passes"] += 1
    x_next = sample_from(next_probs(logits[0, -1], temperature), gen)
    hidden = hid[0, -1]                                          # (d,)
    ids = prompt

    while len(out) < n:
        draft_ids, draft_probs = medusa_draft(heads, hidden, temperature, gen)
        k = len(draft_ids)

        seq = torch.cat([ids, torch.tensor([x_next]), draft_ids])
        logits, _, hid = target(seq.unsqueeze(0), return_hidden=True)
        stats["target_passes"] += 1

        pos = len(ids)                                           # position of x_next
        target_probs = torch.stack([next_probs(logits[0, pos + i], temperature)
                                    for i in range(k + 1)])      # (k + 1, vocab)

        tokens, a = verify_tokens(target_probs, draft_ids, draft_probs, gen)
        tokens = [int(t) for t in tokens]                        # a accepted + 1 extra

        new = [x_next] + tokens[:a]
        out.extend(new)
        ids = torch.cat([ids, torch.tensor(new, dtype=torch.long)])
        x_next = tokens[a]                                       # extra token → next round
        hidden = hid[0, pos + a]                                 # row at last accepted position

        stats["rounds"] += 1
        stats["drafted"] += k
        stats["accepted"] += a
        stats["examined"] += a + (1 if a < k else 0)

    return out[:n], stats


# Step 14 - speedup_table
def simulated_speedup(tokens_per_pass, gamma, draft_cost):
    return tokens_per_pass / (1 + gamma * draft_cost) 

def speedup_table(rows, draft_costs):
    lines = []
    for name, tokens, stats, gamma in rows:
        tpp = tokens_per_pass(tokens, stats)
        cost = draft_costs.get(name, 0.0)
        speedup = simulated_speedup(tpp, gamma, cost)
        lines.append(f"{name:12s} tokens/pass {tpp:5.2f}  draft cost {gamma * cost:4.2f}  speedup {speedup:4.2f}x")
    return lines

def best_method(lines):
    def speedup(line):
        return float(line.rsplit("speedup", 1)[1].strip().rstrip("x"))
    return max(lines, key=speedup).split()[0]

def run_all_methods(target, draft, ngram, heads, prompt, n, gamma=4, seed=0):
    # TODO: rows (name, tokens, stats, gamma) for plain, draft-target, ngram, medusa
    
    rows = []

    g = torch.Generator().manual_seed(seed)
    tokens, passes = generate(target, prompt, n, gen=g)
    stats = {"target_passes": passes, "rounds": passes, "drafted": 0, "examined": 0, "accepted": 0}
    rows.append(("plain", tokens, stats, 0))

    g = torch.Generator().manual_seed(seed)
    tokens, stats = speculative_generate(target, model_draft_fn(draft, gen=g), prompt, n, gamma, gen=g)
    rows.append(("draft-target", tokens, stats, gamma))

    g = torch.Generator().manual_seed(seed)
    tokens, stats = ngram_speculation(target, ngram, prompt, n, gamma=gamma, gen=g)
    rows.append(("ngram", tokens, stats, gamma))

    g = torch.Generator().manual_seed(seed)
    tokens, stats = medusa_generate(target, heads, prompt, n, gen=g)
    rows.append(("medusa", tokens, stats, heads.k))

    return rows
