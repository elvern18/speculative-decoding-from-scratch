"""N-gram speculation: a lookup table as the drafter.

NgramModel counts which token follows each context of n - 1 tokens and drafts
from those counts, so a draft needs no model pass. It can be fitted on a
corpus, or on the prompt alone (prompt lookup). Steps 10 and 11.
"""

import torch

from .draft_target import model_draft_fn, speculative_generate, tokens_per_pass
from .target import sample_from


# Step 10 - NgramModel
class NgramModel:
    def __init__(self, n, vocab_size, add_k=0.1):
        self.n, self.vocab_size, self.add_k = n, vocab_size, add_k
        self.counts = {}

    def fit(self, ids):
        # Counts the next token after each (n-1)-token context.

        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        for i in range(len(ids) - (self.n - 1)):
            context = tuple(ids[i: i + self.n - 1])
            next_token = ids[i + self.n - 1]
            if context not in self.counts:
                self.counts[context] = torch.zeros(
                    self.vocab_size,
                    dtype=torch.float32,
                )

            self.counts[context][next_token] += 1

    def probs(self, context):
        if isinstance(context, torch.Tensor):
            context = context.tolist()

        context_size = self.n - 1

        # Too-short context -> uniform distribution
        if len(context) < context_size:
            return torch.full(
                (self.vocab_size,),
                1.0 / self.vocab_size,
                dtype=torch.float32,
            )

        # Only the last n-1 tokens matter
        context = tuple(context[-context_size:])

        counts = self.counts.get(
            context,
            torch.zeros(self.vocab_size, dtype=torch.float32),
        )

        total = counts.sum()

        return (counts + self.add_k) / (
            total + self.add_k * self.vocab_size
        )


    def draft(self, prefix, gamma, gen=None, greedy=False):
        if isinstance(prefix, torch.Tensor):
            seq = prefix.clone()
        else:
            seq = torch.tensor(prefix, dtype=torch.long)

        draft_probs = []

        for _ in range(gamma):
            dist = self.probs(seq)

            if greedy:
                next_token = torch.argmax(dist)
            else:
                next_token = sample_from(dist, gen)

            next_token = torch.as_tensor(next_token, dtype=torch.long)

            seq = torch.cat([
                seq,
                next_token.reshape(1),
            ])

            draft_probs.append(dist)

        # Return only the newly generated tokens,
        # plus their probability distributions.
        draft_ids = seq[-gamma:]

        draft_probs = torch.stack(draft_probs)

        return draft_ids, draft_probs

    def draft_fn(self, gen=None, greedy=False):
        def draft_fn(prefix, gamma):
            return self.draft(
                prefix,
                gamma,
                gen=gen,
                greedy=greedy,
            )

        return draft_fn


# Step 11 - ngram_speculation
def ngram_speculation(target, ngram, prompt, n_new, gamma=4, gen=None):
    temperature = 1.0
    draft_fn = ngram.draft_fn(gen)
    return speculative_generate(target, draft_fn, prompt, n_new, gamma, temperature, gen)

def prompt_lookup_model(prompt, n, vocab_size):
    ngram = NgramModel(n, vocab_size)
    ngram.fit(prompt)
    return ngram

def compare_drafters(target, draft, ngram, prompt, n_new, gamma=4, seed=0):
    # Returns {'model': tokens_per_pass, 'ngram': tokens_per_pass}.

    gen = torch.Generator().manual_seed(seed)
    ngram_tokens, ngram_stats = ngram_speculation(target, ngram, prompt, n_new, gamma, gen)

    temperature = 1.0
    gen = torch.Generator().manual_seed(seed)
    draft_fn = model_draft_fn(draft, temperature, gen = gen)
    model_tokens, model_stats = speculative_generate(target, draft_fn, prompt, n_new, gamma, temperature, gen)


    model_tokens_per_pass = tokens_per_pass(model_tokens, model_stats)
    ngram_tokens_per_pass = tokens_per_pass(ngram_tokens, ngram_stats)

    return {
        "model": model_tokens_per_pass,
        "ngram": ngram_tokens_per_pass
    }
