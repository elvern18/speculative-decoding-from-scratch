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
