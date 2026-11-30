"""
Speculative Decoding from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_corpus
import numpy as np

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
         "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
         "phi", "chi", "psi", "omega", "tensor", "kernel", "cache", "token", "batch", "decode",
         "prefill", "draft", "verify", "accept", "reject", "sample", "layer", "head", "logit", "stream"]

def make_corpus(n_sentences=400, seed=0):
    # TODO: successor table, then sentences from the chain; return one string
    rng = np.random.default_rng(seed)
    n = len(WORDS)

    # Three likely successors per word index, computed in word order.
    successors = [rng.choice(n, size=3, replace=False) for _ in range(n)]

    sentences = []
    for _ in range(n_sentences):
        w = int(rng.integers(n))
        length = int(rng.integers(5, 10))
        words = [WORDS[w]]
        for _ in range(length):
            if rng.random() < 0.9:
                w = int(successors[w][rng.integers(3)])
            else:
                w = int(rng.integers(n))
            words.append(WORDS[w])
        sentences.append(" ".join(words) + ".")
    return " ".join(sentences)


class CharTokenizer:
    def __init__(self, text):
        # TODO: sorted character set, stoi/itos
        self.text = text 
        self._vocab = sorted(set(text)) 
        self.stoi = {char: i for i, char in enumerate(self._vocab)}
        self.itos = {i: char for i, char in enumerate(self._vocab)}

    def encode(self, s):
        return [self.stoi[char] for char in s] 

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    @property 
    def vocab(self):
        return len(self._vocab)

# Step 2 - TinyGPT
import math
import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        # TODO: ln1, ln2, qkv, proj, mlp, n_heads
        self.n_heads = n_heads 
        self.qkv = nn.Linear(d, 3 * d) 
        self.proj = nn.Linear(d, d) 
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) 
        self.ln1 = nn.LayerNorm(d) 
        self.ln2 = nn.LayerNorm(d) 
        self.head_dim = d // n_heads 
        

    def forward(self, x, kv=None):
        # TODO: pre-norm attention with cached k/v and an absolute-position causal mask, then the MLP
        B, T, d = x.shape 
        
        h = self.ln1(x) 
        qkv = self.qkv(h)  # (B, T, 3d) 
        q, k, v = qkv.chunk(3, dim = -1)

        # (B, T, d) -> (B, H, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # append kv cache 
        if kv is not None:
            k_past, v_past = kv 
            seq_past = k_past.shape[2] 
            k_all = torch.cat([k_past, k], dim = 2)
            v_all = torch.cat([v_past, v], dim = 2)
        else:
            seq_past = 0 
            k_all = k
            v_all = v 
        
        # compute attention 
        scores = q @ k_all.transpose(-2, -1) 
        scores = scores / (self.head_dim ** 0.5)

        # scores:
        # (B, H, T, seq_past + T)
        #
        # Query i has absolute position:
        #     S_past + i
        #
        # Therefore it can attend to keys:
        #     0 ... S_past + i
        #
        # The cached keys are ALWAYS visible.
        # Within the newly generated T tokens, we need a lower
        # triangular mask.

        seq_total = seq_past + T 
        q_pos = torch.arange(
            seq_past,
            seq_total
        )

        # Absolute positions of all keys:
        # [0, 1, ..., S_total - 1]
        k_pos = torch.arange(
            seq_total,
            device=x.device,
        )

        # True where attention is allowed.
        mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
        # (T, S_total)

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )

        attn = torch.softmax(scores, dim=-1)

        out = attn @ v_all  # (B, H, T, head_dim)

        # (B, H, T, head_dim) -> (B, T, d)
        out = out.transpose(1, 2).contiguous().view(B, T, d)

        # Attention output projection
        x = x + self.proj(out)

        x = x + self.mlp(self.ln2(x))

        return x, (k_all, v_all)


class TinyGPT(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, max_len=512):
        super().__init__()
        # TODO: tok, pos, blocks, ln, head
        self.vocab = vocab 
        self.d = d 
        self.n_layers = n_layers
        self.n_heads = n_heads 
        self.max_len = max_len 

        self.tok = nn.Embedding(vocab, d) 
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])   
        self.head = nn.Linear(d, vocab, bias = False) 
        self.ln = nn.LayerNorm(d) 

    def forward(self, idx, cache=None, return_hidden=False):
        # TODO: positions offset by the cached length; return (logits, new_cache[, hidden])

        B, T = idx.shape 
        if cache is None:
            past_len = 0 
            cache = [None] * len(self.blocks)
        
        else:
            if len(cache) > 0 and cache[0] is not None:
                past_len = cache[0][0].shape[2]
            else:
                past_len = 0 

        # token and positional embeddings 
        tok = self.tok(idx) 
        positions = torch.arange(
            past_len,
            past_len + T,
        )

        x = tok + self.pos(positions)[None, : , :]

        # transformer blocks
        new_cache = [] 
        for block, block_cache in zip(self.blocks, cache): 
            x, block_cache = block(x, block_cache) 
            new_cache.append(block_cache) 

        hidden = self.ln(x) 
        logits = self.head(hidden) 

        if return_hidden:
            return logits, new_cache, hidden
        
        return logits, new_cache

# Step 3 - train_lm
import torch
import torch.nn as nn

def get_batch(data, batch, seq_len, gen):
    # TODO: random offsets; x and y shifted by one
    random_ints = torch.randint(0, len(data) - seq_len - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + seq_len] for i in random_ints])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in random_ints])
    return x, y


def train_lm(model, data, steps, lr=3e-3, batch=32, seq_len=64, seed=0):
    # TODO: AdamW, cross-entropy, clip at 1.0, return losses
    gen = torch.Generator().manual_seed(seed) 
    opt = torch.optim.AdamW(model.parameters(), lr = lr) 
    model.train() 
    losses = [] 
    for _ in range(steps):
        x, y = get_batch(data, batch, seq_len, gen) 
        logits, _ = model(x) 
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses

def make_models(seed=0, target_steps=300, draft_steps=300):
    # TODO: corpus, tokenizer, data tensor; target (64, 2, 4) and draft (32, 1, 2); train; eval
    text = make_corpus(400, seed)
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    vocab = tok.vocab  # int (vocab size), per step 1's tests

    torch.manual_seed(seed)
    target = TinyGPT(vocab, 64, 2, 4)
    torch.manual_seed(seed + 1)
    draft = TinyGPT(vocab, 32, 1, 2)

    train_lm(target, data, target_steps, seed=seed)
    train_lm(draft, data, draft_steps, seed=seed)

    target.eval()
    draft.eval()
    return tok, data, target, draft

# Step 4 - generate
import torch
import torch.nn.functional as F 

def sample_from(probs, gen):
    # TODO: multinomial draw as an int
    return int(torch.multinomial(probs, 1, generator=gen).item())

def next_probs(logits_row, temperature):
    # TODO: softmax at temperature, or one-hot argmax at temperature 0
    if temperature == 0:
        p = torch.zeros_like(logits_row, dtype=torch.float)
        p[logits_row.argmax()] = 1.0
        return p
    return F.softmax(logits_row / temperature, dim=-1)

@torch.no_grad()
def generate(model, prompt, n, temperature=1.0, gen=None):
    # TODO: prompt pass, then n sampled tokens through the cache; return (tokens, passes) with passes == n
    tokens = [] 
    model_input = prompt.unsqueeze(0) 
    cache = None 
    for i in range(n):
        logits, cache = model(model_input, cache) 
        probs = next_probs(logits[0, -1], temperature) 
        token = sample_from(probs, gen) 
        tokens.append(token) 
        model_input = torch.tensor([[token]])

    return (tokens, i + 1)

# Step 5 - draft_tokens
import torch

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
import torch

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
import torch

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
import torch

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
import torch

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

# Step 10 - NgramModel
import torch

class NgramModel:
    def __init__(self, n, vocab, k=0.1):
        self.n, self.vocab, self.k = n, vocab, k
        self.counts = {}

    def fit(self, ids):
        # TODO: count next tokens per (n-1)-token context

        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        for i in range(len(ids) - (self.n - 1)):
            key = tuple(ids[i: i + self.n - 1])
            next_token = ids[i + self.n - 1]
            if key not in self.counts:
                self.counts[key] = torch.zeros(
                    self.vocab,
                    dtype=torch.float32,
                )

            self.counts[key][next_token] += 1
            
    def probs(self, context):
        if isinstance(context, torch.Tensor):
            context = context.tolist()

        context_size = self.n - 1

        # Too-short context -> uniform distribution
        if len(context) < context_size:
            return torch.full(
                (self.vocab,),
                1.0 / self.vocab,
                dtype=torch.float32,
            )

        # Only the last n-1 tokens matter
        context = tuple(context[-context_size:])

        counts = self.counts.get(
            context,
            torch.zeros(self.vocab, dtype=torch.float32),
        )

        total = counts.sum()

        return (counts + self.k) / (
            total + self.k * self.vocab
        )


    def draft(self, prefix, gamma, gen=None, greedy=False):
        if isinstance(prefix, torch.Tensor):
            ids = prefix.clone()
        else:
            ids = torch.tensor(prefix, dtype=torch.long)

        probs = []

        for _ in range(gamma):
            p = self.probs(ids)

            if greedy:
                next_token = torch.argmax(p)
            else:
                next_token = sample_from(p, gen)

            next_token = torch.as_tensor(next_token, dtype=torch.long)

            ids = torch.cat([
                ids,
                next_token.reshape(1),
            ])

            probs.append(p)

        # Return only the newly generated tokens,
        # plus their probability distributions.
        new_ids = ids[-gamma:]

        probs = torch.stack(probs)

        return new_ids, probs

    def draft_fn(self, gen=None, greedy=False):
        def f(prefix, gamma):
            return self.draft(
                prefix,
                gamma,
                gen=gen,
                greedy=greedy,
            )

        return f

# Step 11 - ngram_speculation
import torch

def ngram_speculation(target, ngram, prompt, n, gamma=4, gen=None):
    temp = 1.0
    draft_fn = ngram.draft_fn(gen)
    return speculative_generate(target, draft_fn, prompt, n, gamma, temp, gen)

def prompt_lookup_model(prompt, n, vocab):
    ngram = NgramModel(n, vocab) 
    ngram.fit(prompt)
    return ngram 

def compare_drafters(target, draft, ngram, prompt, n, gamma=4, seed=0):
    # TODO: {'model': tokens_per_pass, 'ngram': tokens_per_pass}

    gen = torch.Generator().manual_seed(seed) 
    ngram_tokens, ngram_stats = ngram_speculation(target, ngram, prompt, n, gamma, gen)

    temperature = 1.0 
    gen = torch.Generator().manual_seed(seed) 
    draft_fn = model_draft_fn(draft, temperature, gen = gen)
    draft_tokens, draft_stats = speculative_generate(target, draft_fn, prompt, n, gamma, temperature, gen)


    draft_tokens_per_pass = tokens_per_pass(draft_tokens, draft_stats)
    ngram_tokens_per_pass = tokens_per_pass(ngram_tokens, ngram_stats)

    return {
        "model": draft_tokens_per_pass,
        "ngram": ngram_tokens_per_pass
    }

# Step 12 - MedusaHeads
import torch
import torch.nn as nn
import torch.nn.functional as F 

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
import torch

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
import torch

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

