"""Draws the README figures in docs/img, by hand-drawn rules (sketch.py).

The three method figures are general, with letters for tokens. The figures with
numbers (the distribution check and the four experiments) rerun the demo's own
calls, with its seeds, so they show what python demo.py prints.
Needs matplotlib and brotli: pip install matplotlib brotli

    python docs/figures/make_figures.py                  # all eight figures
    python docs/figures/make_figures.py exact compare    # just these two
"""

import functools
import sys
from pathlib import Path

import torch
from sketch import (FAINT, INK, MUTED, Canvas, arrow, badge, cell, check, cross, dark, ellipse,
                    hachure, light, line, mid, rect, text, width_of)

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "docs" / "img"
sys.path.insert(0, str(ROOT))

import specdec  # noqa: E402

N_NEW, N_SAMPLES = 150, 1500  # as in demo.py
W = 838


@functools.cache
def demo_numbers():
    """The demo's distribution check and its four experiments, with the demo's seeds."""
    tokenizer, data, target, draft = specdec.make_models(seed=0)
    prefix = specdec.hardest_prefix(target, draft, data)
    p_target = specdec.exact_next_probs(target, prefix)
    gen = torch.Generator().manual_seed(0)  # check_distribution draws both histograms from one generator
    hist_spec = specdec.first_token_histogram(target, draft, prefix, N_SAMPLES, gen, accept_all=False)
    hist_all = specdec.first_token_histogram(target, draft, prefix, N_SAMPLES, gen, accept_all=True)
    ngram = specdec.NgramModel(4, tokenizer.vocab_size)
    ngram.fit(data)
    torch.manual_seed(0)
    heads = specdec.MedusaHeads(64, tokenizer.vocab_size, 3)
    specdec.train_medusa(target, heads, data, 150)
    rows = specdec.run_all_methods(target, draft, ngram, heads, data[:20], N_NEW, gamma=4)
    return {
        "itos": [tokenizer.itos[i] for i in range(tokenizer.vocab_size)],
        "prefix": tokenizer.decode(prefix.tolist()),
        "target": p_target.tolist(),
        "draft": specdec.exact_next_probs(draft, prefix).tolist(),
        "hist_spec": hist_spec.tolist(),
        "hist_all": hist_all.tolist(),
        "tv_spec": specdec.total_variation(hist_spec, p_target),
        "tv_all": specdec.total_variation(hist_all, p_target),
        "passes": {name: stats["target_passes"] for name, _, stats, _ in rows},
    }


def favourite(probs, itos, prefix):
    """The likeliest next letter, the word it starts after the prefix, and its probability."""
    i = max(range(len(probs)), key=probs.__getitem__)
    word = next(w for w in specdec.WORDS if w.startswith(prefix.split()[-1] + itos[i]))
    return f"{itos[i]} ({word}) {probs[i]:.2f}"


def label(cv, x, y, s, size=14.5, color=INK, **kw):
    return text(cv, x, y, s, size=size, color=color, **kw)


def small(cv, x, y, s, color=MUTED, size=13, **kw):
    return text(cv, x, y, s, size=size, color=color, **kw)


# ------------------------------------------------------- 1. bottleneck ---

def memory_box(cv):
    rect(cv, 16, 26, 250, 150, fill=light("blue"))
    label(cv, 141, 50, "GPU memory (HBM)", anchor="middle", size=16)
    for i in range(5):
        rect(cv, 40, 66 + i * 15, 202, 10, fill=mid("blue"), width=1.0, radius=3, roughness=0.5)
    label(cv, 141, 158, "model weights: 16 GB", anchor="middle")
    small(cv, 141, 196, "an 8B model, 2 bytes per weight", anchor="middle")


def compute_box(cv):
    rect(cv, 572, 26, 250, 150, fill=light("green"))
    label(cv, 697, 50, "compute units", anchor="middle", size=16)
    for i in range(18):
        x, y = 600 + (i % 9) * 22, 68 + (i // 9) * 24
        busy = i == 0
        rect(cv, x, y, 16, 16, fill=mid("green") if busy else "#ffffff", width=1.0, radius=3, roughness=0.5)
    label(cv, 697, 140, "989 TFLOPS (bf16)", anchor="middle")
    small(cv, 697, 160, "busy less than 1% of each pass", anchor="middle", color=dark("green"))


def pipe(cv):
    line(cv, 266, 92, 572, 92, width=1.3)
    line(cv, 266, 112, 572, 112, width=1.3)
    arrow(cv, (300, 102), (540, 102), color=dark("blue"), width=1.6)
    label(cv, 419, 80, "3.35 TB/s", anchor="middle", color=dark("blue"))
    label(cv, 419, 136, "every new token reads all 16 GB", anchor="middle")
    label(cv, 419, 156, "= 4.8 ms per token", anchor="middle", color=dark("orange"))


def time_row(cv, y, title, math_ms, note):
    small(cv, 16, y + 17, title, color=INK, size=14)
    x0, span = 236, 470
    rect(cv, x0, y, span, 24, fill=mid("orange"), width=1.1, radius=4, roughness=0.6)
    small(cv, x0 + 10, y + 17, "read the weights: 4.8 ms", color=INK)
    sliver = max(3.0, span * math_ms / 4.8)
    rect(cv, x0 + span, y, sliver, 24, fill=dark("green"), color=None)
    small(cv, x0 + span + sliver + 8, y + 17, note, color=dark("green"))


def fig_bottleneck():
    cv = Canvas(W, 318, "bottleneck")
    memory_box(cv)
    pipe(cv)
    compute_box(cv)
    time_row(cv, 222, "1 token per pass", 0.016, "math 0.016 ms")
    time_row(cv, 260, "5 tokens in one pass", 0.08, "math 0.08 ms")
    small(cv, 236, 306, "same 4.8 ms either way: checking 5 tokens costs about as much as making 1",
          color=INK, size=13.5)
    cv.save(IMG / "fig-bottleneck.svg")



# ------------------------------------------------ 2. plain vs speculative ---

def pass_box(cv, x, y, w, hue, h=30):
    rect(cv, x, y, w, h, fill=mid(hue), width=1.1, radius=5, roughness=0.6)


def token_row(cv, x, y, letters, hues, size=26, gap=4):
    for i, (ch, hue) in enumerate(zip(letters, hues)):
        cell(cv, x + i * (size + gap), y, ch, fill=mid(hue), size=size, font=15)


def plain_row(cv, y):
    label(cv, 16, y + 12, "plain decoding", size=15.5)
    small(cv, 16, y + 32, "1 target pass, 1 token")
    for i, ch in enumerate("ABCDEFGH"):
        pass_box(cv, 200 + i * 60, y, 52, "blue")
        cell(cv, 213 + i * 60, y + 38, ch, fill=mid("blue"), size=26, font=15)
    label(cv, 692, y + 20, "8 target passes", size=15)
    small(cv, 692, y + 40, "for 8 tokens", color=INK, size=14)


def spec_round(cv, x, y, letters, hues):
    for i in range(4):
        pass_box(cv, x + i * 18, y + 8, 14, "orange", h=22)
    pass_box(cv, x + 72, y, 52, "blue")
    token_row(cv, x + 98 - len(letters) * 15, y + 38, letters, hues)


def spec_row(cv, y):
    label(cv, 16, y + 12, "speculative decoding", size=15.5)
    small(cv, 16, y + 32, "guess 4, check once")
    spec_round(cv, 200, y, "ABC", ["green", "green", "blue"])
    spec_round(cv, 352, y, "DEFGH", ["green"] * 4 + ["blue"])
    label(cv, 692, y + 20, "2 target passes", size=15)
    small(cv, 692, y + 40, "same 8 tokens", color=INK, size=14)


def timing_legend(cv, y):
    arrow(cv, (200, y), (680, y), color=FAINT, width=1.1)
    small(cv, 690, y + 5, "time", color=FAINT)
    items = (("orange", 14, "draft pass (small model)"), ("blue", 28, "target pass (big model)"),
             ("green", 14, "guess kept"), ("blue", 14, "the target's own token"))
    for k, (hue, w, s) in enumerate(items):
        x, yy = 200 + (k % 2) * 250, y + 22 + (k // 2) * 24
        rect(cv, x, yy, w, 15, fill=mid(hue), width=1.0, radius=3, roughness=0.4)
        small(cv, x + w + 8, yy + 13, s)


def fig_plain_vs_spec():
    cv = Canvas(W, 250, "plainspec")
    plain_row(cv, 14)
    spec_row(cv, 100)
    timing_legend(cv, 186)
    cv.save(IMG / "fig-plain-vs-spec.svg")


# ------------------------------------------------------- 3. one round ---

COLS = [262, 362, 462, 562, 662, 762]  # centres of positions t, t+1 ... t+5


def step_label(cv, y, n, hue, title, note):
    badge(cv, 28, y, n, hue)
    label(cv, 48, y + 5, title, size=15.5)
    small(cv, 16, y + 26, note)


def round_draft(cv, y):
    step_label(cv, y + 18, 1, "orange", "draft", "small model, 4 cheap passes")
    rect(cv, 206, y, 92, 36, fill=light("grey"), width=1.1, radius=6, roughness=0.55)
    small(cv, 252, y + 23, "tokens[0..t]", anchor="middle", color=INK)
    for i, (ch, q) in enumerate(zip("ABXY", ("0.70", "0.60", "0.50", "0.40"))):
        x = COLS[i + 1]
        cell(cv, x - 18, y, ch, fill=mid("orange"), size=36)
        small(cv, x, y + 56, "q " + q, anchor="middle", color=dark("orange"), size=13.5)
        if i:
            arrow(cv, (COLS[i] + 14, y - 4), (x - 14, y - 4), bend=10, color=FAINT, width=1.0, head=7)


def round_verify(cv, y):
    step_label(cv, y + 18, 2, "blue", "verify", "big model, 1 pass, 5 rows")
    rect(cv, 206, y, 474, 38, fill=light("blue"))
    label(cv, 443, y + 25, "target model: ONE pass over tokens[0..t] + A B X Y", anchor="middle", size=14.5)
    outs = ("p 0.80", "p 0.45", "p 0.10", "p 0.30", "p for a bonus")
    for i, s in enumerate(outs):
        x0, x1 = COLS[i], COLS[i + 1]
        arrow(cv, (x0 + 8, y + 40), (x1 - 6, y + 66), color=dark("blue"), width=1.1, head=7)
        small(cv, x1, y + 84, s, anchor="middle", color=dark("blue"), size=13.5)


def verdict(cv, x, y, lines, color, mark):
    for k, s in enumerate(lines):
        small(cv, x, y + k * 19, s, anchor="middle", color=color if k else INK, size=13.5)
    if mark:
        mark(cv, x + 40, y - 5)


def round_check(cv, y):
    step_label(cv, y + 8, 3, "green", "check, left to right", "keep if u < p/q (u is random)")
    verdict(cv, COLS[1], y, ("p/q 1.14", "always keep"), dark("green"), check)
    verdict(cv, COLS[2], y, ("p/q 0.75", "u 0.31: keep"), dark("green"), check)
    verdict(cv, COLS[3], y, ("p/q 0.20", "u 0.64: reject"), dark("red"), cross)
    verdict(cv, COLS[4], y, ("", "not checked"), FAINT, None)
    verdict(cv, COLS[5], y, ("", "not used"), FAINT, None)


def round_fix(cv, y):
    step_label(cv, y + 18, 4, "blue", "fix the first miss", "then stop")
    cell(cv, COLS[3] - 18, y, "C", fill=mid("blue"), size=36)
    cell(cv, COLS[4] - 18, y, "Y", fill="#ffffff", color=FAINT, size=36, dash="4 4", text_color=FAINT, strike=True)
    small(cv, 206, y + 12, "C comes from the target's row", color=INK)
    small(cv, 206, y + 30, "at t+3, only where p > q", color=INK)
    small(cv, 206, y + 48, "Y is thrown away", color=INK)


def round_result(cv, y):
    step_label(cv, y + 18, 5, "green", "result", "")
    rect(cv, 206, y, 92, 36, fill=light("grey"), width=1.1, radius=6, roughness=0.55)
    small(cv, 252, y + 23, "tokens[0..t]", anchor="middle", color=INK)
    for i, (ch, hue) in enumerate(zip("ABC", ("green", "green", "blue"))):
        cell(cv, COLS[i + 1] - 18, y, ch, fill=mid(hue), size=36)
    label(cv, COLS[4] - 24, y + 16, "3 new tokens", size=15.5)
    small(cv, COLS[4] - 24, y + 35, "from 1 target pass", color=INK, size=14)
    small(cv, 206, y + 66, "If all 4 guesses pass, row t+5 adds a bonus token: 5 tokens from 1 pass.")


def fig_one_round():
    cv = Canvas(W, 520, "oneround")
    for x, s in zip(COLS, ("t", "t+1", "t+2", "t+3", "t+4", "t+5")):
        small(cv, x, 22, s, anchor="middle", color=FAINT)
    round_draft(cv, 44)
    round_verify(cv, 128)
    round_check(cv, 262)
    round_fix(cv, 318)
    round_result(cv, 424)
    cv.save(IMG / "fig-one-round.svg")


# --------------------------------------------------------- 4. exactness ---

TOY = {"A": (0.30, 0.55), "B": (0.50, 0.10), "C": (0.20, 0.35)}  # token: (q, p)


def toy_bar(cv, x, base, scale, q, p):
    kept = min(p, q)
    rect(cv, x, base - q * scale, 44, q * scale, fill=None, color=dark("orange"), width=1.2, radius=3, dash="5 4")
    rect(cv, x, base - kept * scale, 44, kept * scale, fill=mid("green"), color=dark("green"), width=1.1, radius=2)
    if q > p:
        hachure(cv, x + 2, base - q * scale + 2, 40, (q - p) * scale - 4, dark("red"))
    else:
        rect(cv, x, base - p * scale, 44, (p - q) * scale, fill=mid("blue"), color=dark("blue"), width=1.1, radius=2)
    line(cv, x - 8, base - p * scale, x + 52, base - p * scale, dark("blue"), 2.0, roughness=0.4)


def toy_labels(cv, x, base, name, q, p):
    label(cv, x + 22, base + 22, name, anchor="middle", size=16)
    small(cv, x + 22, base + 42, f"q {q:.2f}", anchor="middle", color=dark("orange"))
    small(cv, x + 22, base + 60, f"p {p:.2f}", anchor="middle", color=dark("blue"))


def toy_chart(cv):
    base, scale = 300, 360
    line(cv, 40, base, 420, base, width=1.2)
    for k, (name, (q, p)) in enumerate(TOY.items()):
        x = 70 + k * 130
        toy_bar(cv, x, base, scale, q, p)
        toy_labels(cv, x, base, name, q, p)
    arrow(cv, (232, 158), (128, 92), bend=22, color=dark("red"), width=1.3)
    arrow(cv, (262, 158), (366, 166), bend=-18, color=dark("red"), width=1.3)
    small(cv, 247, 74, "B's extra 0.40", anchor="middle", color=dark("red"), size=13.5)
    small(cv, 247, 92, "goes to A (0.25), C (0.15)", anchor="middle", color=dark("red"), size=13.5)


def toy_steps(cv):
    rows = ((1, "orange", "the draft proposes from q (dashed)"),
            (2, "green", "a guess survives with min(1, p/q): green"),
            (3, "red", "the rest is rejected: B loses 0.40"),
            (4, "blue", "refills come from max(0, p - q): blue"),
            (5, "blue", "green + blue = p (the blue line), exactly"))
    for k, (n, hue, s) in enumerate(rows):
        badge(cv, 30, 384 + k * 27, n, hue, size=20)
        small(cv, 48, 389 + k * 27, s, color=INK, size=13.5)


def demo_pairs(cv, x0, y, base_key, bar_key, outline_hue, bar_hue, title, tv):
    e = demo_numbers()
    itos = e["itos"]
    label(cv, x0, y, title, size=14.5)
    small(cv, x0, y + 19, f"distance from the target: TV {tv:.3f}", color=dark(bar_hue))
    who = "the target's p" if base_key == "target" else "the draft's q"
    small(cv, x0, y + 37, f"filled: what came out · dashed: {who}", size=12.5)
    base, scale = y + 150, 110
    line(cv, x0, base, x0 + 290, base, width=1.1)
    for k, ch in enumerate("shri"):
        i, x = itos.index(ch), x0 + 18 + k * 70
        rect(cv, x, base - e[base_key][i] * scale, 34, max(e[base_key][i] * scale, 1), fill=None,
             color=dark(outline_hue), width=1.2, radius=2, dash="5 4")
        if e[bar_key][i] * scale > 1.5:
            rect(cv, x + 5, base - e[bar_key][i] * scale, 24, e[bar_key][i] * scale, fill=mid(bar_hue),
                 color=dark(bar_hue), width=1.0, radius=2)
        label(cv, x + 17, base + 20, ch, anchor="middle", size=16)
        small(cv, x + 17, base + 38, f"{e[bar_key][i]:.2f}", anchor="middle", color=dark(bar_hue), size=12.5)


def fig_exact():
    cv = Canvas(W, 530, "exact")
    label(cv, 16, 30, "the rule on a 3-token vocabulary", size=16)
    toy_chart(cv)
    toy_steps(cv)
    line(cv, 470, 20, 470, 510, color=light("grey"), width=1.0)
    label(cv, 494, 30, "in the demo: next letter after", size=16)
    e = demo_numbers()
    label(cv, 494, 50, f"'{e['prefix']}', {N_SAMPLES:,} samples", size=16)
    small(cv, 494, 72, f"target: {favourite(e['target'], e['itos'], e['prefix'])} · "
                       f"draft: {favourite(e['draft'], e['itos'], e['prefix'])}")
    demo_pairs(cv, 494, 100, "target", "hist_spec", "blue", "green", "with the accept rule", e["tv_spec"])
    demo_pairs(cv, 494, 318, "draft", "hist_all", "orange", "red", "accepting every guess", e["tv_all"])
    cv.save(IMG / "fig-exact.svg")


# ------------------------------------------- 5-7. the three methods (general) ---

STEP_X = 300  # where the right-hand "one round" panel starts


def round_step(cv, y, n, hue, title, note):
    badge(cv, STEP_X + 12, y, n, hue, size=22)
    label(cv, STEP_X + 30, y + 5, title, size=15)
    if note:
        small(cv, STEP_X + 30, y + 23, note, size=12.5)


def keep_row(cv, x, y, letters, cost):
    """Step 3, the same for every method: A and B kept, C is the target's fix, Y dropped."""
    for k, (ch, hue) in enumerate(zip(letters, ("green", "green", "blue"))):
        cell(cv, x + k * 42, y, ch, fill=mid(hue), size=32, font=17)
    cell(cv, x + 3 * 42, y, "Y", fill="#ffffff", color=FAINT, size=32, font=17, dash="4 4", text_color=FAINT, strike=True)
    small(cv, x + 4 * 42 + 6, y + 14, "3 new tokens:", color=INK, size=13.5)
    small(cv, x + 4 * 42 + 6, y + 32, cost, color=INK, size=13.5)


def verify_bar(cv, x, y, w, what):
    rect(cv, x, y, w, 30, fill=light("blue"), width=1.2, radius=6)
    small(cv, x + w / 2, y + 20, what, anchor="middle", color=INK, size=13.5)


def guess_cells(cv, x, y, letters="ABXY", gap=42):
    for k, ch in enumerate(letters):
        cell(cv, x + k * gap, y, ch, fill=mid("orange"), size=32, font=17)


def context_box(cv, x, y, w=86, s="tokens[0..t]"):
    rect(cv, x, y, w, 32, fill=light("grey"), width=1.0, radius=6, roughness=0.5)
    small(cv, x + w / 2, y + 21, s, anchor="middle", color=INK, size=12.5)


def model_box(cv, x, y, w, h, hue, title, lines):
    rect(cv, x, y, w, h, fill=light(hue))
    label(cv, x + 14, y + 24, title, size=16)
    for k, s in enumerate(lines):
        small(cv, x + 14, y + 46 + k * 19, s, color=INK, size=13)


def fig_draft_target():
    cv = Canvas(W, 300, "drafttarget")
    model_box(cv, 16, 24, 254, 118, "blue", "target model", ("large and slow: its output is", "the one we want", "e.g. Chinchilla 70B"))
    model_box(cv, 16, 160, 254, 98, "orange", "draft model", ("small and fast, same vocabulary", "e.g. a 4B model"))
    small(cv, 16, 286, "sizes from Chen et al. (2023)", size=12.5)
    round_step(cv, 30, 1, "orange", "draft", "the draft model runs once per guess")
    context_box(cv, STEP_X + 30, 64)
    guess_cells(cv, STEP_X + 130, 64)
    round_step(cv, 120, 2, "blue", "verify", "")
    verify_bar(cv, STEP_X + 30, 136, 260, "the target: ONE pass over all of it")
    round_step(cv, 200, 3, "green", "keep", "")
    keep_row(cv, STEP_X + 130, 212, "ABC", "4 draft passes + 1 target pass")
    cv.save(IMG / "fig-draft-target.svg")


NGRAM_ROWS = (("KLM", "A"), ("LMA", "B"), ("MAB", "X"), ("ABX", "Y"))


def ngram_table_panel(cv):
    rect(cv, 16, 24, 262, 214, fill=light("orange"))
    label(cv, 30, 48, "n-gram table (n = 4)", size=16)
    small(cv, 30, 68, "last 3 tokens: most common next", color=INK, size=13)
    for k, (ctx, nxt) in enumerate(NGRAM_ROWS):
        y = 84 + k * 36
        for j, ch in enumerate(ctx):
            cell(cv, 30 + j * 28, y, ch, fill="#ffffff", size=25, font=14)
        arrow(cv, (118, y + 12), (150, y + 12), width=1.1, head=7)
        cell(cv, 158, y, nxt, fill=mid("orange"), size=25, font=14)
    small(cv, 16, 262, "built from text already seen: the prompt", color=INK, size=13)
    small(cv, 16, 281, "(prompt lookup) or a corpus", color=INK, size=13)


def lookup_brackets(cv, x, y, gap):
    """Four sliding windows of 3 tokens over K L M A B X Y, each pointing at the token it adds."""
    for k in range(4):
        x1, x2, top = x + k * gap + 4, x + (k + 2) * gap + 26, y - 8 - k * 9
        line(cv, x1, top + 5, x1, top, FAINT, 1.0, roughness=0.3)
        line(cv, x1, top, x2, top, FAINT, 1.0, roughness=0.3)
        line(cv, x2, top, x2, top + 5, FAINT, 1.0, roughness=0.3)
        arrow(cv, (x2, top), (x + (k + 3) * gap + 16, y - 2), bend=-6, color=dark("orange"), width=1.0, head=6)


def fig_ngram():
    cv = Canvas(W, 300, "ngramgen")
    ngram_table_panel(cv)
    round_step(cv, 30, 1, "orange", "draft", "4 lookups, no model runs")
    gap = 38
    for k, ch in enumerate("KLM"):
        cell(cv, STEP_X + 130 + k * gap, 92, ch, fill=light("grey"), size=30, font=16)
    for k, ch in enumerate("ABXY"):
        cell(cv, STEP_X + 130 + (k + 3) * gap, 92, ch, fill=mid("orange"), size=30, font=16)
    lookup_brackets(cv, STEP_X + 130, 92, gap)
    round_step(cv, 144, 2, "blue", "verify", "")
    verify_bar(cv, STEP_X + 30, 156, 360, "the target: ONE pass over all of it")
    round_step(cv, 218, 3, "green", "keep", "")
    keep_row(cv, STEP_X + 130, 230, "ABC", "4 lookups + 1 target pass")
    cv.save(IMG / "fig-ngram.svg")


def medusa_model_general(cv):
    rect(cv, 16, 130, 150, 120, fill=light("blue"))
    label(cv, 91, 154, "target model", anchor="middle", size=15)
    small(cv, 91, 178, "its usual layers", anchor="middle", color=INK)
    small(cv, 91, 236, "tokens[0..t]", anchor="middle", color=INK)
    rect(cv, 16, 70, 150, 40, fill=mid("blue"), width=1.1, radius=6)
    small(cv, 91, 88, "last hidden state", anchor="middle", color=INK)
    small(cv, 91, 104, "at position t", anchor="middle", color=INK)
    arrow(cv, (91, 130), (91, 112), width=1.1, head=7)
    rect(cv, 16, 18, 150, 32, fill=light("blue"), width=1.1, radius=6)
    small(cv, 91, 39, "LM head: token t+1", anchor="middle", color=INK)
    arrow(cv, (91, 70), (91, 52), width=1.1, head=7)
    for k in range(3):
        y = 30 + k * 52
        arrow(cv, (166, 90), (196, y + 16), width=1.1, head=7, bend=4 * (1 - k))
        rect(cv, 200, y, 96, 34, fill=mid("orange"), width=1.1, radius=6)
        small(cv, 248, y + 22, f"head {k + 1}: t+{k + 2}", anchor="middle", color=INK, size=13)
    small(cv, 186, 214, "small extra heads,", color=INK, size=13)
    small(cv, 186, 232, "trained on the frozen", color=INK, size=13)
    small(cv, 186, 250, "target", color=INK, size=13)


def medusa_round(cv, y, carried, guesses, kept, fix, next_note, name, context):
    small(cv, STEP_X + 52, y - 8, name, color=FAINT, size=12.5)
    context_box(cv, STEP_X + 52, y, w=74, s=context)
    cell(cv, STEP_X + 134, y, carried, fill=mid("blue"), size=30, font=16)
    small(cv, STEP_X + 149, y + 46, "carried", anchor="middle", color=dark("blue"), size=12)
    for k, ch in enumerate(guesses):
        ok = k < kept
        cell(cv, STEP_X + 174 + k * 38, y, ch, fill=mid("green" if ok else "red"), size=30, font=16, strike=not ok)
    cell(cv, STEP_X + 174 + 3 * 38 + 10, y, fix, fill=mid("blue"), size=30, font=16)
    small(cv, STEP_X + 174 + 3 * 38 + 25, y + 46, "fix" if kept < 3 else "bonus", anchor="middle", color=dark("blue"), size=12)
    small(cv, STEP_X + 340, y + 12, next_note[0], color=INK, size=13)
    small(cv, STEP_X + 340, y + 30, next_note[1], color=dark("orange"), size=13)


def fig_medusa():
    cv = Canvas(W, 300, "medusagen")
    medusa_model_general(cv)
    label(cv, STEP_X + 52, 26, "each target pass checks the last guesses", size=15)
    label(cv, STEP_X + 52, 46, "and makes the next ones", size=15)
    medusa_round(cv, 92, "A", "BCX", 2, "D", ("heads read the row at C:", "next guesses E F G"), "pass k", "tokens[0..t]")
    arrow(cv, (STEP_X + 303, 140), (STEP_X + 150, 184), bend=-22, color=dark("blue"), width=1.1, head=7)
    medusa_round(cv, 198, "D", "EFG", 3, "H", ("all 3 kept, bonus H:", "next guesses I J K"), "pass k+1", "... A B C")
    small(cv, STEP_X + 52, 286, "no draft passes: 1 target pass per round", color=INK, size=13.5)
    cv.save(IMG / "fig-medusa.svg")


# ------------------------------------------------- 8. four experiments ---

# (label, name in run_all_methods, assumed cost of one guess, guesses per round), as in demo.py
EXPERIMENTS = (("no speculative decoding", "plain", 0.0, 0), ("draft-target", "draft-target", 0.08, 4),
               ("n-gram", "ngram", 0.0, 4), ("Medusa", "medusa", 0.02, 3))


def experiment_rows(cv, y0):
    for k, (name, key, cost, gamma) in enumerate(EXPERIMENTS):
        y = y0 + k * 44
        passes = demo_numbers()["passes"][key]
        tpp = N_NEW / passes
        label(cv, 16, y + 18, name, size=14.5)
        hue = "grey" if key == "plain" else "blue"
        rect(cv, 190, y, passes * 1.9, 26, fill=mid(hue), width=1.1, radius=4, roughness=0.6)
        small(cv, 190 + passes * 1.9 + 8, y + 18, f"{passes}", color=INK, size=14)
        small(cv, 190 + passes * 1.9 + 8 + width_of(str(passes), 14) + 8, y + 18,
              f"({tpp:.2f} per pass)", size=12.5)
        speed = tpp / (1 + gamma * cost)
        rect(cv, 630, y, speed * 84, 26, fill=None, color=dark("orange"), width=1.1, radius=4, roughness=0.6)
        hachure(cv, 631, y + 1, speed * 84 - 2, 24, dark("orange"), gap=6)
        small(cv, 630 + speed * 84 + 8, y + 18, f"{speed:.2f}x", color=INK, size=14)


def fig_compare():
    cv = Canvas(W, 282, "compare4")
    label(cv, 190, 26, "target passes to generate 150 tokens", size=15)
    small(cv, 190, 45, "fewer is better", size=12.5)
    label(cv, 630, 26, "simulated speedup", size=15)
    small(cv, 630, 45, "assumed draft costs, not timed", size=12.5)
    experiment_rows(cv, 64)
    small(cv, 16, 250, "speedup = tokens per pass / (1 + γ × cost of one guess). Assumed cost of one guess, as a share of a target pass:", size=12.5)
    small(cv, 16, 268, "draft model 0.08, lookup 0, Medusa head 0.02.", size=12.5)
    cv.save(IMG / "fig-compare.svg")

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("fig_") and (len(sys.argv) < 2 or name[4:] in sys.argv[1:]):
            fn()
            print("drew", name)
