"""The target and the draft: a made-up language, a tiny GPT, and plain decoding.

make_corpus writes sentences in a 40-word language, CharTokenizer gives each
character an id, TinyGPT is a small causal transformer with a KV cache, and
make_models trains a target and a smaller draft on the same text. generate is
the baseline: one new token per target pass. Steps 1 to 4.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Step 1 - make_corpus
WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
         "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
         "phi", "chi", "psi", "omega", "tensor", "kernel", "cache", "token", "batch", "decode",
         "prefill", "draft", "verify", "accept", "reject", "sample", "layer", "head", "logit", "stream"]

def make_corpus(n_sentences=400, seed=0):
    # A successor table, then sentences from the chain; returns one string.
    rng = np.random.default_rng(seed)
    n_words = len(WORDS)

    # Three likely successors per word index, computed in word order.
    successors = [rng.choice(n_words, size=3, replace=False) for _ in range(n_words)]

    sentences = []
    for _ in range(n_sentences):
        word_id = int(rng.integers(n_words))
        length = int(rng.integers(5, 10))
        words = [WORDS[word_id]]
        for _ in range(length):
            if rng.random() < 0.9:
                word_id = int(successors[word_id][rng.integers(3)])
            else:
                word_id = int(rng.integers(n_words))
            words.append(WORDS[word_id])
        sentences.append(" ".join(words) + ".")
    return " ".join(sentences)


class CharTokenizer:
    def __init__(self, text):
        # The sorted character set, then stoi and itos.
        self.text = text
        self._chars = sorted(set(text))
        self.stoi = {char: i for i, char in enumerate(self._chars)}
        self.itos = {i: char for i, char in enumerate(self._chars)}

    def encode(self, text):
        return [self.stoi[char] for char in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    @property
    def vocab_size(self):
        return len(self._chars)


# Step 2 - TinyGPT
class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        # LayerNorms ln1 and ln2, the qkv and output projections, and the MLP.
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.head_dim = d_model // n_heads


    def forward(self, x, kv_cache=None):
        # Pre-norm attention with cached k/v and an absolute-position causal mask, then the MLP.
        B, T, d_model = x.shape

        x_norm = self.ln1(x)
        qkv = self.qkv(x_norm)  # (B, T, 3 * d_model)
        q, k, v = qkv.chunk(3, dim = -1)

        # (B, T, d_model) -> (B, H, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # append kv cache
        if kv_cache is not None:
            k_past, v_past = kv_cache
            past_len = k_past.shape[2]
            k_all = torch.cat([k_past, k], dim = 2)
            v_all = torch.cat([v_past, v], dim = 2)
        else:
            past_len = 0
            k_all = k
            v_all = v

        # compute attention
        scores = q @ k_all.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)

        # scores:
        # (B, H, T, past_len + T)
        #
        # Query i has absolute position:
        #     past_len + i
        #
        # Therefore it can attend to keys:
        #     0 ... past_len + i
        #
        # The cached keys are ALWAYS visible.
        # Within the newly generated T tokens, we need a lower
        # triangular mask.

        total_len = past_len + T
        query_pos = torch.arange(
            past_len,
            total_len
        )

        # Absolute positions of all keys:
        # [0, 1, ..., total_len - 1]
        key_pos = torch.arange(
            total_len,
            device=x.device,
        )

        # True where attention is allowed.
        mask = key_pos.unsqueeze(0) <= query_pos.unsqueeze(1)
        # (T, total_len)

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )

        weights = torch.softmax(scores, dim=-1)

        attn_out = weights @ v_all  # (B, H, T, head_dim)

        # (B, H, T, head_dim) -> (B, T, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, d_model)

        # Attention output projection
        x = x + self.proj(attn_out)

        x = x + self.mlp(self.ln2(x))

        return x, (k_all, v_all)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, max_len=512):
        super().__init__()
        # Token and position embeddings, the blocks, a final LayerNorm and the LM head.
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias = False)
        self.ln_final = nn.LayerNorm(d_model)

    def forward(self, token_ids, cache=None, return_hidden=False):
        # Positions offset by the cached length; returns (logits, new_cache[, hidden]).

        B, T = token_ids.shape
        if cache is None:
            past_len = 0
            cache = [None] * len(self.blocks)

        else:
            if len(cache) > 0 and cache[0] is not None:
                past_len = cache[0][0].shape[2]
            else:
                past_len = 0

        # token and positional embeddings
        tok_emb = self.tok_emb(token_ids)
        positions = torch.arange(
            past_len,
            past_len + T,
        )

        x = tok_emb + self.pos_emb(positions)[None, : , :]

        # transformer blocks
        new_cache = []
        for block, block_cache in zip(self.blocks, cache):
            x, block_cache = block(x, block_cache)
            new_cache.append(block_cache)

        hidden = self.ln_final(x)
        logits = self.lm_head(hidden)

        if return_hidden:
            return logits, new_cache, hidden

        return logits, new_cache


# Step 3 - train_lm
def get_batch(data, batch_size, seq_len, gen):
    # Random start offsets; y is x shifted by one.
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + seq_len] for i in starts])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in starts])
    return x, y


def train_lm(model, data, steps, lr=3e-3, batch_size=32, seq_len=64, seed=0):
    # AdamW, cross-entropy, gradients clipped at 1.0; returns the losses.
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr = lr)
    model.train()
    losses = []
    for _ in range(steps):
        x, y = get_batch(data, batch_size, seq_len, gen)
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses

def make_models(seed=0, target_steps=300, draft_steps=300):
    # Corpus, tokenizer, data; target (d_model, layers, heads) = (64, 2, 4), draft (32, 1, 2); train; eval.
    text = make_corpus(400, seed)
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    vocab_size = tokenizer.vocab_size

    torch.manual_seed(seed)
    target = TinyGPT(vocab_size, 64, 2, 4)
    torch.manual_seed(seed + 1)
    draft = TinyGPT(vocab_size, 32, 1, 2)

    train_lm(target, data, target_steps, seed=seed)
    train_lm(draft, data, draft_steps, seed=seed)

    target.eval()
    draft.eval()
    return tokenizer, data, target, draft


# Step 4 - generate
def sample_from(probs, gen):
    # One multinomial draw, as an int.
    return int(torch.multinomial(probs, 1, generator=gen).item())

def next_probs(logits_row, temperature):
    # Softmax at the temperature, or a one-hot argmax at temperature 0.
    if temperature == 0:
        one_hot = torch.zeros_like(logits_row, dtype=torch.float)
        one_hot[logits_row.argmax()] = 1.0
        return one_hot
    return F.softmax(logits_row / temperature, dim=-1)

@torch.no_grad()
def generate(model, prompt, n_new, temperature=1.0, gen=None):
    # Prompt pass, then n_new sampled tokens through the cache; returns (tokens, passes), passes == n_new.
    tokens = []
    model_input = prompt.unsqueeze(0)
    cache = None
    for i in range(n_new):
        logits, cache = model(model_input, cache)
        probs = next_probs(logits[0, -1], temperature)
        token = sample_from(probs, gen)
        tokens.append(token)
        model_input = torch.tensor([[token]])

    return (tokens, i + 1)
