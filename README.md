# Speculative decoding from scratch

Speculative decoding is an optimization method that makes LLM inference faster without changing its outputs. A small, cheap drafter guesses the next few tokens, and the large model checks all of the guesses in one forward pass, keeping the ones it agrees with.

In this repo I implement three speculative decoding methods by hand, in PyTorch:

1. **Draft model:** a smaller language model guesses the next tokens.
2. **N-gram table:** a lookup table built from the training text guesses them, with no model at all.
3. **Medusa heads:** extra heads on the large model guess 2, 3 and 4 tokens ahead, so it drafts for itself.

All three run on two tiny character-level models, on a laptop CPU, in under 30 seconds. Every measured number below comes from that run.

![Each line is one forward pass of the large model: green guesses were kept, red was the first one rejected, blue is the large model's own token](docs/img/paper-fig1.png)

*Speculative decoding in the original paper. Each line is one forward pass of the large model: green tokens are guesses it kept, red is the first guess it rejected, and blue is the token it wrote itself. Figure 1 of [Leviathan, Kalman and Matias (2023)](https://arxiv.org/abs/2211.17192), CC BY 4.0.*

## Why speculative decoding is needed

- An LLM generates one token per forward pass, and each token needs the one before it. A 500-token answer takes 500 forward passes, one after another.
- That is inefficient. At batch size 1, every pass reads all of the model's weights from GPU memory to produce a single token, and the math it does with them is tiny next to that reading.

![Reading 16 GB of weights takes 4.8 ms per token, while the math for that token takes 0.016 ms; checking 5 tokens in one pass still takes 4.8 ms](docs/img/fig-bottleneck.svg)

- For example, an 8B model in bf16 is 16 GB. An H100 reads memory at 3.35 TB/s, so each pass takes at least 4.8 ms. The math for one token, about 16 GFLOP, takes 0.016 ms at roughly 990 TFLOPS ([NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)). The compute units sit idle for more than 99% of the pass.
- Google's speculative decoding team describes the same gap: hardware can do hundreds of operations for every byte it reads, and decoding does only a few ([Google Research, 2024](https://research.google/blog/looking-back-at-speculative-decoding/)).
- So checking 5 tokens in one pass costs about the same as generating 1: the weights are read once either way.
- Speculative decoding uses that idle compute. The drafter guesses several tokens cheaply, and the large model, the **target**, checks them all in one pass and keeps every guess it agrees with. Its accept rule keeps the output distribution exactly the target's ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192); [Chen et al., 2023](https://arxiv.org/abs/2302.01318)).
- It runs in production: Google uses it for AI Overviews in Search, and vLLM ships draft models, n-gram drafting, EAGLE and MTP ([vLLM docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/)).

## How it works under the hood

![Plain decoding takes 8 target passes for 8 tokens; speculative decoding takes 2 target passes, each after 4 cheap draft passes](docs/img/fig-plain-vs-spec.svg)

- Plain decoding: one target pass, one token.
- Speculative decoding works in rounds: guess, check, keep. A round always ends with at least 1 new token (the target's own) and at most γ + 1, where γ is the number of guesses.
- The **drafter** is anything cheap that can guess: a small model, a lookup table, or a few extra heads on the target. The three sections after this one are the three drafters.

![One round with 4 guesses A, B, X, Y: the target keeps A and B, rejects X, writes C itself and throws Y away](docs/img/fig-one-round.svg)

One round, with γ = 4. Letters are tokens: A, B and C are what the target wants, X and Y are wrong guesses.

1. **Draft.** The drafter guesses 4 tokens, one after another, and keeps how sure it was of each one: q.
2. **Verify.** The target runs once over the text so far plus all 4 guesses. A transformer predicts the next token at every position, so this one pass gives 5 rows of probabilities p: one per guess, and one for the token after the last guess.
3. **Check, left to right.** Keep a guess if a random number u between 0 and 1 is below p/q. A guess the target likes at least as much as the drafter did (p ≥ q) is always kept. A guess the drafter overrated is kept only sometimes.
4. **Fix the first miss.** At the first rejection the target picks the token itself, only from tokens it likes more than the drafter did: max(0, p − q), rescaled to sum to 1. Every guess after it is thrown away.
5. **Bonus.** If all 4 guesses pass, the 5th row gives one more token, free.

![Left: the draft over-proposes B, the rejected 0.40 is redrawn as 0.25 for A and 0.15 for C, so kept plus refilled equals p. Right: in the demo, verified samples match the target (TV 0.005) and accepting every guess matches the draft (TV 0.906)](docs/img/fig-exact.svg)

Why the output is exactly the target's:

- In the toy on the left, the drafter proposes B far too often (q 0.50, p 0.10). The check keeps B with probability 0.10 / 0.50, so 0.10 of it survives and 0.40 is rejected.
- The rejected 0.40 is drawn again from max(0, p − q): it goes to A, which was 0.25 short, and C, which was 0.15 short.
- Kept plus refilled equals p for every token. That holds for any p and q, so the rule never changes what the target would write. It only changes how many passes it takes.
- The demo checks this on the real models, at the point in the text where they disagree most: after "omega prefill rho p" the target expects "s" (as in psi, 0.98) and the draft expects "h" (as in phi, 0.69). Over 1,500 samples, the accept rule lands 0.005 from the target, and accepting every guess lands 0.906 away. (Total variation distance: 0 means the same distribution, 1 means no overlap.)

## Three ways to draft

Each method is described in the same three parts: what it is, how it works in general, and its result in this repo.

### 1. Draft-target

**What it is.** Draft-target speculative decoding uses two models: a lightweight draft model that guesses, and the heavyweight target model whose output we want, which checks the guesses.

**How it works.**

![The draft model runs once per guess to write A, B, X and Y; the target checks all four in one pass, keeps A and B, writes C itself and drops Y](docs/img/fig-draft-target.svg)

- The draft model is a much smaller model with the same vocabulary, often from the same family. Chen et al. used a 4B draft model for the 70B Chinchilla.
- Each round, the draft model runs γ times, writing one guess per pass. The target then runs once over all γ guesses and keeps or rejects them with the rule above.
- A round costs γ draft passes plus 1 target pass, so it pays off only when the draft model is much cheaper than the target and its guesses are often kept.
- In the papers: 2 to 3 times faster on T5-XXL ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192)), and 2 to 2.5 times on Chinchilla 70B ([Chen et al., 2023](https://arxiv.org/abs/2302.01318)).

**Result in this repo.** The target generated 150 tokens in 83 forward passes instead of 150: 1.81 tokens per target pass, with 46% of the checked guesses kept.

### 2. N-gram lookup

**What it is.** N-gram speculative decoding drops the draft model and guesses from a lookup table: for every run of n − 1 tokens seen before, the table records which token came next.

**How it works.**

![An n-gram table maps the last 3 tokens to the next one; drafting looks it up 4 times, sliding the window each time; the target checks the 4 guesses in one pass](docs/img/fig-ngram.svg)

- The table is built from text already seen: the prompt and the tokens generated so far (prompt lookup), or a larger corpus.
- To draft, look up the last n − 1 tokens, take the next token, slide the window by one, and repeat γ times. No model runs, so a guess costs almost nothing.
- The target checks the guesses with the same rule, so the output is still exactly the target's, however poor the table is.
- It works best when the output repeats its input, as in code editing, summarising or answering questions about a document. Prompt lookup reports 2 to 4 times faster decoding on such tasks ([Saxena, 2023](https://github.com/apoorvumang/prompt-lookup-decoding)).

**Result in this repo.** With a 4-gram table built from the training text, the target needed 94 forward passes for the 150 tokens: 1.60 tokens per target pass, with 39% of guesses kept.

### 3. Medusa heads

**What it is.** Medusa adds a few extra decoding heads on top of the target model, each predicting a token further ahead, so the target drafts for itself and no second model is needed.

**How it works.**

![Three heads read the target's last hidden state and guess tokens t+2 to t+4; each target pass checks the last guesses and makes the next ones](docs/img/fig-medusa.svg)

- The normal LM head reads the last hidden state and predicts the next token, t+1. Head 1 reads the same hidden state and guesses t+2, head 2 guesses t+3, and head 3 guesses t+4.
- The heads are small networks trained on the hidden states of the frozen target. Medusa-2 trains them together with the target for better guesses.
- Each target pass checks the previous guesses and, in the same pass, gives the next token and the heads' next guesses. A round costs one target pass and no draft passes.
- The original Medusa takes the top few tokens from each head and checks many combinations at once with a tree-shaped attention mask (below). It reports over 2.2 times faster decoding with Medusa-1, and 2.3 to 3.6 times with Medusa-2 ([Cai et al., 2024](https://arxiv.org/abs/2401.10774)).
- The same idea grew into EAGLE ([Li et al., 2025](https://arxiv.org/abs/2503.01840)) and the multi-token prediction heads of DeepSeek-V3 ([DeepSeek-AI, 2024](https://arxiv.org/abs/2412.19437)).

![The Medusa architecture from its authors: Medusa heads on the last hidden state propose top-k tokens, and candidate continuations are checked together](https://raw.githubusercontent.com/FasterDecoding/Medusa/main/assets/medusa_pipeline.jpg)

*The Medusa architecture, from its authors. Figure from [FasterDecoding/Medusa](https://github.com/FasterDecoding/Medusa), Apache-2.0.*

**Result in this repo.** With 3 heads, the target needed 89 forward passes for the 150 tokens, one of them for the prompt: 1.69 tokens per target pass, with 43% of guesses kept. This repo takes one guess per head, with no tree.

## Results: four experiments

The same task, four ways: generate 150 tokens from the same 20-token prompt, at temperature 1, with the same random seed. The target is a 2-layer transformer with 136,192 parameters and the draft model has 1 layer and 30,816 parameters, both trained on 19,640 characters of synthetic text, one token per character. Each round makes 4 guesses (3 for Medusa, one per head).

![Target passes for 150 tokens: 150 without speculative decoding, 83 with draft-target, 94 with n-gram, 89 with Medusa. Simulated speedup: 1.00x, 1.37x, 1.60x, 1.59x](docs/img/fig-compare.svg)

| Experiment | Target passes | Tokens per target pass | Guesses kept | Drafting cost per round | Simulated speedup |
| --- | ---: | ---: | ---: | --- | ---: |
| No speculative decoding | 150 | 1.00 | | none | 1.00x |
| Draft-target | 83 | 1.81 | 46% | 4 draft-model passes | 1.37x |
| N-gram | 94 | 1.60 | 39% | 4 table lookups | 1.60x |
| Medusa | 89 | 1.69 | 43% | 3 heads, inside the target's pass | 1.59x |

- All three methods cut the target's forward passes by 37 to 45%, and none changes the output distribution.
- The draft model keeps the most guesses, because it is a real language model trained like the target. The n-gram table keeps the fewest.
- Counting the cost of drafting changes the order. The simulated speedup divides tokens per pass by 1 + γ × the cost of one guess, with costs I assumed: 0.08 of a target pass for a draft-model guess, nothing for a lookup, 0.02 for a Medusa head. N-gram comes first because its guesses are free, and Medusa is close behind because its heads ride on the target's own pass.
- Most rounds end early: in 45 of the draft-target's 83 rounds, the first guess was rejected. Longer drafts barely help: 8 guesses per round instead of 4 doubles the drafting (332 guesses to 656) and saves one target pass (83 to 82).
- Nothing here is timed. These models are tiny and run on a CPU, where Python's overhead costs more than their math, so a stopwatch would hide the effect. Tokens per target pass is the speedup a method gives when the target's forward pass dominates the time, as it does when a GPU serves a large model.

## Run it

You need Python 3.10 or newer. The CPU build of torch is enough.

```bash
git clone https://github.com/elvern18/speculative-decoding-from-scratch.git
cd speculative-decoding-from-scratch
python -m venv .venv
source .venv/bin/activate
pip install numpy
pip install torch --index-url https://download.pytorch.org/whl/cpu
python demo.py
```

The demo trains both models and runs every method in under half a minute. It prints the numbers used above. To run the tests: `pip install pytest`, then `pytest` (28 tests).

The figures are drawn by `docs/figures/make_figures.py` from a replay of the demo: `pip install matplotlib brotli`, then `python docs/figures/make_figures.py`.

## References

- Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), ICML 2023. The accept rule, the tokens-per-pass formula and the speedup formula come from here.
- Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318), 2023. The same method, found independently.
- Leviathan, Kalman and Matias, [Looking back at speculative decoding](https://research.google/blog/looking-back-at-speculative-decoding/), Google Research blog, 2024.
- Hugging Face, [Assisted Generation: a new direction toward low-latency text generation](https://huggingface.co/blog/assisted-generation), 2023.
- Cai et al., [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774), ICML 2024.
- Saxena, [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding), 2023. Yang et al., [Inference with Reference: Lossless Acceleration of Large Language Models](https://arxiv.org/abs/2304.04487), 2023.
- Li et al., [EAGLE-3](https://arxiv.org/abs/2503.01840), 2025. DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), 2024.
- Philip Kiely, [Inference Engineering](https://www.baseten.co/inference-engineering/), section 5.2 (Baseten, 2026).

## Credits

- The project and its 14 steps come from [Deep-ML](https://www.deep-ml.com/projects/speculative-decoding-from-scratch-in-pytorch). `git log --reverse` shows the order I solved them in.
- The figures are drawn in the style of [Excalidraw](https://excalidraw.com), with its font [Excalifont](https://plus.excalidraw.com/excalifont) (OFL-1.1).

## License

MIT. See [LICENSE](LICENSE).
