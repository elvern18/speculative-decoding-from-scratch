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

