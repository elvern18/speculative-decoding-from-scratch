# speculative-decoding-from-scratch

Speculative decoding, built from scratch in PyTorch. A small target model is trained on a made-up language, and three drafters guess ahead of it so that one pass of the target can produce several tokens: a smaller model, an n-gram table and Medusa heads. Everything runs on a CPU in under half a minute.

![One round: the draft guesses four letters, one target pass scores them, three are kept and the fourth is replaced by the target's own pick](docs/img/fig1-round.svg)

*Figure 1. One round of speculative decoding, taken from the demo (round 6 of 83). The draft guesses four letters. One pass of the target scores all four, and each guess is kept if a random number u comes out below min(1, p/q), where q is the draft's probability for that letter and p is the target's. The first rejected guess is replaced by a letter drawn from max(0, p − q), which here puts all its weight on `c`. That gives four tokens from one target pass. When every guess is kept, the target adds a fifth from its last position, as it does in round 3.*

## What this is

Generating text one token at a time is slow because every token needs a full pass of the model. Speculative decoding lets a cheap drafter guess a few tokens ahead, and the big model checks all the guesses in one pass. A careful acceptance rule makes the output follow exactly the distribution the big model alone would sample from, so it gets faster without changing what it would say.

I built this in 14 steps, going from a made-up 40-word language and a tiny GPT up to a table of speedups. The steps started out in one long file. This repo is the same code split into four files, with tests and a write-up of how the pieces fit.

The models are teaching-sized: the target has 136,192 parameters, the draft 30,816, and both read one character at a time. [How it compares to a real engine](#how-it-compares-to-a-real-engine), near the end, lists what's simplified.

## Running it

You need Python 3.10 or newer. Everything runs on the CPU, so the CPU build of torch is enough: under 1 GB installed, against about 5 GB for the default CUDA build.

```bash
git clone https://github.com/elvern18/speculative-decoding-from-scratch.git
cd speculative-decoding-from-scratch
python -m venv .venv
source .venv/bin/activate
pip install numpy
pip install torch --index-url https://download.pytorch.org/whl/cpu
python demo.py
```

On Ubuntu and Debian, `python -m venv` may need the `python3-venv` package first (`sudo apt install python3-venv`).

The demo trains both models from scratch and then runs every method. It takes under half a minute and prints:

```text
plain decoding: 150 tokens in 150 target passes, 1.00 tokens per pass
  sample: 'rho lambda omicron kappa stream psilon rhead. st dead d o. t'

draft-target (gamma 4): 150 tokens in 83 target passes, 1.81 tokens per pass, acceptance 0.46
  distribution check at the prefix where draft and target disagree most (TV draft vs target 0.905):
    verified speculative samples vs target: TV 0.005   accept-everything: TV 0.906
  tokens per pass by draft length: gamma 1: 1.49 (formula 1.49)  gamma 2: 1.61 (formula 1.60)  gamma 4: 1.81 (formula 1.80)  gamma 8: 1.83 (formula 1.84)

n-gram draft (4-gram table, gamma 4): 1.60 tokens per pass, acceptance 0.39
medusa (3 heads, loss 3.30 -> 1.45): 1.69 tokens per pass, acceptance 0.43

simulated speedup with per-token draft costs 0.08 (model), 0.00 (n-gram), 0.02 (medusa):
  plain        tokens/pass  1.00  draft cost 0.00  speedup 1.00x
  draft-target tokens/pass  1.81  draft cost 0.32  speedup 1.37x
  ngram        tokens/pass  1.60  draft cost 0.00  speedup 1.60x
  medusa       tokens/pass  1.69  draft cost 0.06  speedup 1.59x
  best method on this workload: ngram
```

Reading it from the top: plain decoding is the baseline, one target pass per token, and its sample shows what the target writes. The words are only roughly the language's, because the model is tiny and trained for 300 steps. Draft-target speculation gets the same 150 tokens out of 83 target passes, and 46% of the guesses it checked were kept. The distribution check and the formula lines are explained under [A smaller model as the drafter](#a-smaller-model-as-the-drafter) and [Tokens per pass against the formula](#tokens-per-pass-against-the-formula). The n-gram and Medusa lines are the other two drafters. The last block is a simulation: it divides tokens per pass by an assumed cost of drafting, and nothing in the demo is timed (see [The speedup table](#the-speedup-table)).

To run the tests:

```bash
pip install pytest
pytest
```

You should see `27 passed`, after about half a minute, most of it spent running the demo and training the models once.

## How it fits together

All three drafters plug into the same round (Figure 1):

1. The drafter guesses γ tokens, one after another.
2. The target runs once over the text plus all γ guesses. That one pass gives its probabilities at every guessed position.
3. Going left to right, each guess is kept with probability min(1, p/q), until one is rejected.
4. The rejected slot gets a token drawn from max(0, p − q). If every guess was kept, the target adds one more token from its last position instead.
5. The kept guesses and that one extra token join the text, and the next round starts.

So a round always makes between 1 and γ + 1 tokens for one pass of the target. The drafters differ only in where the guesses come from: a smaller model, a lookup table, or extra heads on the target itself.

The code is split by part, one file per part (Figure 2). Each file imports only from the ones before it, so they read in order: `target.py`, `draft_target.py`, `ngram.py`, `medusa.py`.

![The four files, their steps, and their imports](docs/img/fig2-code-map.svg)

*Figure 2. The four files in `specdec/`, with the main function or class of each step. Arrows point at what a file imports. Imports already implied by another arrow are left out: `medusa.py` also imports `draft_target.py` and `target.py`, for example. `demo.py` uses all four through `from specdec import *`.*

## One round at a time

Here is the start of the demo's draft-target run, with γ = 4, followed round by round. The numbers are real: they come from running `demo.py` and recording every check.

![The first twelve rounds of the run, and how many tokens each of the 83 rounds made](docs/img/fig3-rounds.svg)

*Figure 3. Left: the first 12 of the run's 83 rounds. Each row shows the draft's four guesses, then what the round emitted: the kept guesses and one token from the target. Right: how many tokens each round made, over all 83 rounds.*

1. **The prompt** is the first 20 characters of the training text, `kappa kernel verify `.
2. **Round 1.** The draft guesses `tens`, the start of "tensor". The target gives `t` almost no chance at that point, so it is rejected straight away, and the target fills the slot from max(0, p − q) with `r`. One token for one pass, no better than plain decoding.
3. **Round 3.** The draft guesses ` cac` and all four are kept. The target's last position adds an `h`, so this pass makes five tokens.
4. **Round 6** is Figure 1: ` ach` is guessed, three letters are kept, and the target replaces the `h` with `c`. Two rounds later the word is "accept".
5. **Over the whole run**, 45 rounds made one token, 20 made two, 10 three, 5 four and 3 five: 150 tokens from 83 target passes, 1.81 per pass. Plain decoding needs 150 passes for the same length.

The text after twelve rounds reads `rho cacho. accept iota head lo`. The odd spellings are the target's own: the draft can't make them worse, because every token that comes out has been through the target's check.

## Three ways to draft

### A smaller model as the drafter

The first drafter is a second, smaller TinyGPT trained on the same text: one layer instead of two, 32 wide instead of 64. `draft_tokens` samples γ guesses from it and keeps its probability for each. `verify_tokens` applies the acceptance rule, and `speculative_generate` runs the rounds.

The rule's promise is that the output follows the target's distribution exactly, however poor the draft. The demo puts that to a hard test. It scans the training text for the 20-character prefix where the two models disagree most, which is `…omega prefill rho p`. The target is nearly sure the next letter is `s`, for "psi". The draft bets on `h`, for "phi" (Figure 4a).

![The distribution check at the hardest prefix](docs/img/fig4-distribution.svg)

*Figure 4. (a) What each model says comes after "…rho p". (b) The first token of 1,500 samples each. With the acceptance rule the samples follow the target (TV 0.005). Keeping every guess without the check gives the draft's distribution instead (TV 0.906).*

TV is the total variation distance, half the summed difference between two distributions: 0 means identical, 1 means no overlap. The 0.005 left over is about what chance alone leaves after 1,500 samples. The test `test_the_exact_rule_keeps_the_target_s_distribution` checks the same promise on a small made-up case, and `test_at_temperature_zero_speculation_gives_the_target_s_own_greedy_output` checks that with sampling turned off, speculation produces exactly the target's own output, token for token.

Code: `specdec/draft_target.py`, steps 5 to 9.

### A lookup table as the drafter

An n-gram drafter needs no model at all. `NgramModel` counts which character follows each run of n − 1 characters in a text. The demo uses n = 4 on the whole training text, which gives a table of 405 three-character contexts. To draft, it looks up the last three characters, adds 0.1 to every count so that no character has zero chance, and samples from the result (Figure 5).

![The n-gram table after "fy " and the first round of the n-gram run](docs/img/fig5-ngram.svg)

*Figure 5. (a) In the training text, "fy " (the end of "verify") is followed by `d` 31 times, `r` 22 times and six other letters once each. (b) The first round of the demo's n-gram run: each guess extends the context for the next one. All four guesses are kept, and the target adds an `l`.*

The guesses go through the same acceptance rule, so the output still follows the target. The table guesses less well than the draft model (39% of its checked guesses are kept, against 46%), but a guess costs nothing to make: 1.60 tokens per pass for free.

`prompt_lookup_model` fits the same table on the prompt alone. That's the idea behind prompt lookup decoding, which pays off when the output repeats the prompt, as in code edits. The demo doesn't call it.

Code: `specdec/ngram.py`, steps 10 and 11.

### Medusa heads: the target drafts for itself

Medusa adds a few small heads on top of the target. Each one reads the target's last hidden state, the vector its own output layer turns into the next token's probabilities, and guesses a token further ahead. Here there are three heads, each a linear layer, a SiLU and a second linear layer. The first head learns the token two positions ahead, the second three and the third four, while the target itself stays frozen. They train in 150 steps, from a loss of 3.30 to 1.45.

![Round 2 of the Medusa run](docs/img/fig6-medusa.svg)

*Figure 6. Round 2 of the demo's Medusa run. The token after "r", an `h`, was already settled by the target in round 1. From the hidden state at "r", the three Medusa heads guess the three tokens after it. One target pass checks them with the same rule, keeps all three, and its last row gives an `a` that starts round 3, together with the hidden state for the next guesses.*

The pass that checks one round's guesses also produces the next round's first token and hidden state, so no extra pass is needed between rounds. The run takes 89 target passes for 150 tokens: one for the prompt, then 88 rounds, 1.69 tokens per pass.

Code: `specdec/medusa.py`, steps 12 and 13.

## The smaller pieces

### TinyGPT and its KV cache

Both models are the same small transformer, TinyGPT, at two sizes (Figure 7). Each character's embedding is added to a learned position embedding, then goes through pre-norm blocks of attention and an MLP. The attention keeps a KV cache: plain decoding stores the keys and values of every earlier position, so a new token computes only its own row.

![TinyGPT's layers, and the target's and draft's sizes](docs/img/fig7-tinygpt.svg)

*Figure 7. TinyGPT. The target and the draft differ only in width, number of blocks and number of attention heads.*

`test_the_kv_cache_gives_the_same_logits_as_recomputing` checks the promise the cache rests on: feeding tokens one at a time through the cache gives the same logits as running the whole sequence at once.

Code: `specdec/target.py`, steps 2 and 4.

### The made-up language and training

`make_corpus` writes 400 sentences from 40 words, mostly Greek letters plus a few inference terms (`tensor`, `kernel`, `cache`, `draft`, `verify` and so on). Each word is followed by one of three likely next words 90% of the time and by a random word otherwise. That makes 19,640 characters using 26 different ones, and each character is one token.

Both models train for 300 steps with AdamW, each step on 32 random windows of 64 characters (Figure 8). The Medusa heads then train for 150 steps on the frozen target's hidden states.

![Training curves of the target, the draft and the Medusa heads](docs/img/fig8-training.svg)

*Figure 8. Training loss, in cross-entropy per character. The target ends at 0.48 and the draft at 0.90.*

Code: `specdec/target.py`, steps 1 and 3; `specdec/medusa.py`, step 12.

### Tokens per pass against the formula

If every guess were kept with the same chance α, independently, a round with γ guesses would make (1 − α<sup>γ+1</sup>) / (1 − α) tokens on average. The demo measures tokens per pass at γ = 1, 2, 4 and 8, works out α from the same runs, and prints the formula next to each (Figure 9a).

![Tokens per pass against gamma, and guesses drafted and kept](docs/img/fig9-gamma.svg)

*Figure 9. (a) Tokens per target pass, measured and from the formula with each run's α. The dashed curve is the formula with α = 0.46, from the γ = 4 run, and it levels off at 1/(1 − α) = 1.84. (b) Guesses drafted and kept for 150 tokens.*

The two agree within 0.01. At γ = 1 the agreement says little, because each round checks exactly one guess, so tokens per pass is just 1 + α. The larger γ are real checks. The curve also shows why long drafts stop paying: going from 4 guesses a round to 8 doubles the guesses drafted, 656 against 332, to keep one more, 68 against 67.

Code: `specdec/draft_target.py`, step 9.

### The speedup table

The last part of the demo turns tokens per pass into a speedup with the formula from Leviathan et al.: tokens per pass divided by 1 + γc, where c is the cost of one draft guess as a fraction of one target pass. The costs are assumed, not measured: 0.08 per guess for the draft model, 0 for the table, 0.02 per Medusa head (Figure 10).

![Measured tokens per pass and the simulated speedup for each method](docs/img/fig10-speedup.svg)

*Figure 10. (a) Tokens per target pass, measured. (b) The simulated speedup, from those and the assumed costs. Hatched bars are computed, not timed.*

Nothing here is timed with a clock. Speculative decoding saves time when one pass of the model is limited by reading its weights from memory, as on a GPU serving a large model: checking several tokens in one pass then costs about as much as making one. These models are tiny and run on a CPU, and every round runs both of them over the whole text again, so a stopwatch here would not show the gain. The table answers a narrower question: given these acceptance rates and those costs, which drafter would win? On this workload the n-gram table does, 1.60 against 1.59 for Medusa.

Code: `specdec/medusa.py`, step 14.

## Code map

```text
specdec/         the 37 definitions, one file per part of the project
demo.py          the end-to-end demo
tests/           checks behind what this README says
docs/figures/    the script that draws the figures from real runs
docs/img/        the figures
```

Every step still has its `# Step N` comment, which shows the order it was built in. The demo uses 44 of the 46 functions and methods. The other two are complete, but nothing in the demo calls them: `prompt_lookup_model` and `compare_drafters`.

<details>
<summary>All 14 steps, by file</summary>

| File | Steps | Definitions |
| --- | --- | --- |
| `target.py` | 1-4 | `WORDS`, `make_corpus`, `CharTokenizer`, `Block`, `TinyGPT`, `get_batch`, `train_lm`, `make_models`, `sample_from`, `next_probs`, `generate` |
| `draft_target.py` | 5-9 | `draft_tokens`, `model_draft_fn`, `verify_tokens`, `speculative_generate`, `tokens_per_pass`, `acceptance_rate`, `exact_next_probs`, `total_variation`, `first_token_histogram`, `hardest_prefix`, `check_distribution`, `expected_tokens_per_pass`, `acceptance_by_gamma` |
| `ngram.py` | 10-11 | `NgramModel`, `ngram_speculation`, `prompt_lookup_model`, `compare_drafters` |
| `medusa.py` | 12-14 | `MedusaHeads`, `get_medusa_batch`, `train_medusa`, `medusa_draft`, `medusa_generate`, `simulated_speedup`, `speedup_table`, `best_method`, `run_all_methods` |

</details>

## How it compares to a real engine

It's sized for learning, not for serving anything real. Some things to know before reading the code:

| In this repo | In a real engine (vLLM, SGLang) |
| --- | --- |
| A made-up 40-word language, one token per character (26 tokens) | Subword vocabularies of 32k to 150k tokens |
| A 136K-parameter target and a draft 4.4 times smaller | Targets with billions of parameters, and drafts at least ten times smaller, or small heads and layers trained on the target's hidden states |
| Every round, the target reads the whole text again and the draft rebuilds its cache; only plain decoding keeps a cache between steps | The check reads the target's KV cache and computes only the new positions; the draft keeps its own cache |
| One request at a time | Batches of requests, where the spare compute that speculation uses shrinks as the batch grows |
| One chain of guesses per round | Often a tree of guesses, checked in one pass with a tree attention mask |
| Medusa heads are small MLPs, checked with the exact rule | Medusa's heads add a residual connection and start from the LM head, and it also offers a faster acceptance rule that is not exact |
| The speedup is simulated from tokens per pass and assumed draft costs | Speedups are measured in wall-clock time, on GPUs |
| PyTorch on the CPU, with at most 512 positions | GPU kernels, and contexts of thousands of tokens and more |

None of that changes how the acceptance rule works, which is the point.

## Where it could go next

- Give the check a KV cache, so each round computes only the γ + 1 new positions, then time it against plain decoding.
- Run it on a GPU with a larger target, where a pass is limited by memory bandwidth and the gain can show up on a clock.
- Draft a tree instead of a chain: several candidates per position, checked together in one pass.
- EAGLE-3: a one-layer drafter that reads the target's hidden states from three of its layers.
- Multi-token prediction, where extra prediction modules are trained along with the model itself, as in DeepSeek-V3.
- Serve several requests at once and measure how the gain shrinks as the batch grows.

## Credits

- The project and its 14 steps come from [Deep-ML](https://www.deep-ml.com/projects/speculative-decoding-from-scratch-in-pytorch). `git log --reverse` shows the order I solved them in.
- The project follows section 5.2, "Speculative Decoding", of [Inference Engineering](https://www.baseten.co/inference-engineering/) by Philip Kiely (Baseten, 2026).
- Speculative decoding: Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), ICML 2023. The acceptance rule, the expected-tokens formula and the speedup formula used here come from this paper.
- Speculative sampling, found independently: Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318), 2023.
- Medusa: Cai et al., [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774), ICML 2024.
- Prompt lookup decoding: Apoorv Saxena, [prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding), 2023.
- EAGLE-3: Li et al., [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840), 2025. Multi-token prediction: DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), 2024.
- The figures are drawn by `docs/figures/make_figures.py` from real runs of the code. To redraw them: `pip install matplotlib`, then `python docs/figures/make_figures.py`.

## License

MIT. See [LICENSE](LICENSE).
