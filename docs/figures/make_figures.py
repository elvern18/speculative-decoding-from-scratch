"""Draws the README figures.

The numbers in every figure come from running the code in this repo: the demo is
replayed unchanged, with wrappers that record each round, and the script checks that
it still prints exactly what tests/data/demo_output.txt says before drawing anything.
Needs matplotlib: pip install matplotlib

    python docs/figures/make_figures.py              # writes docs/img/*.svg
    python docs/figures/make_figures.py --png out/   # plus PNG previews
"""

import argparse
import contextlib
import io
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "docs" / "img"
sys.path.insert(0, str(ROOT))

import specdec  # noqa: E402
import specdec.draft_target as sd_draft  # noqa: E402
import specdec.medusa as sd_medusa  # noqa: E402
import specdec.ngram as sd_ngram  # noqa: E402
import specdec.target as sd_target  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "font.monospace": ["DejaVu Sans Mono"],
    "mathtext.fontset": "stix", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 10.6, "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5, "legend.frameon": False,
    "svg.fonttype": "path", "svg.hashsalt": "specdec",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

INK, EDGE, MUTED = "#1a1a1a", "#3a3a3a", "#505050"
BLUE, ORANGE, GREEN, PURPLE = "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"
FILL = {"blue": "#dbe8f5", "orange": "#fde5cf", "green": "#e3f1df", "gray": "#ececec",
        "purple": "#e8e1f0", "red": "#f7dcdb", "white": "#ffffff"}

# Sized for a normal (1x) screen, where small, thin, grey text blurs: labels are drawn
# 12% bigger than the sizes given below and never under 8.6 pt, and every figure is
# 7.6 in wide but shown 838 px wide, the width of GitHub's README column.
GROW, SMALLEST, PAD = 1.12, 8.6, 0.08
SHOW_PX = 838


# ---------------------------------------------------------------- drawing ---

def fs(size, mono=False):
    """Font size on screen. DejaVu Sans Mono runs large, so code is set 10% smaller."""
    size = max(SMALLEST, size * GROW)
    return round(size * 0.9 if mono else size, 2)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=9, mono=False, color=INK, backed=False, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    if backed:
        kw["bbox"] = dict(fc="white", ec="none", pad=0.8)
    ax.text(x, y, s, size=fs(size, mono), family="monospace" if mono else "serif", color=color, **kw)


def box(ax, x, y, w, h, fill="white", ls="-", lw=0.8, edge=EDGE, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=FILL.get(fill, fill), ec=edge, lw=lw, ls=ls))


def arrow(ax, a, b, rad=0.0, ls="-", color=INK, lw=0.9, halo=False):
    patch = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=lw, color=color,
                            ls=ls, shrinkA=1.5, shrinkB=1.5, connectionstyle=f"arc3,rad={rad}")
    if halo:
        patch.set_path_effects([patheffects.withStroke(linewidth=3.2, foreground="white")])
    ax.add_patch(patch)


def cell(ax, x, y, ch, fill, size=0.26, ls="-", edge=EDGE, mono_size=9):
    """A one-character token, centred on (x, y)."""
    ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size, fc=FILL.get(fill, fill), ec=edge,
                           lw=0.7, ls=ls))
    text(ax, x, y, glyph(ch), mono_size, mono=True)


def glyph(ch):
    return "␣" if ch == " " else ch


def drawn_extent(fig):
    """What is drawn, in inches: plots with their labels, and the shapes and text on
    a blank canvas, but not the canvas's empty margins."""
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in fig.texts if t.get_text()]
    for ax in fig.axes:
        if ax.axison:
            boxes.append(ax.get_tightbbox(renderer))
            continue
        for artist in [*ax.patches, *ax.lines, *ax.texts, *ax.collections]:
            empty_text = isinstance(artist, matplotlib.text.Text) and not artist.get_text()
            if artist.get_visible() and not empty_text:
                boxes.append(artist.get_window_extent(renderer))
    return Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())


def show_wide(path, width_in):
    """Change the SVG's display size, not its drawing, so it shows SHOW_PX wide."""
    svg = path.read_text()
    size = re.search(r'width="([\d.]+)pt" height="([\d.]+)pt"', svg)
    k = SHOW_PX * 0.75 / (width_in * 72)  # 1 px is 0.75 pt
    new = f'width="{float(size[1]) * k:.2f}pt" height="{float(size[2]) * k:.2f}pt"'
    path.write_text(svg.replace(size[0], new, 1))


def save(fig, name, png_dir):
    """Keep the full width, crop the empty space above and below, and save."""
    IMG.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    drawn = drawn_extent(fig)
    if drawn.x0 < 0 or drawn.x1 > width or drawn.y0 < 0 or drawn.y1 > height:
        print(f"warning: {name} draws outside its canvas: {drawn}")
    frame = Bbox.from_extents(0, max(0, drawn.y0 - PAD), width, min(height, drawn.y1 + PAD))
    fig.savefig(IMG / f"{name}.svg", metadata={"Date": None}, bbox_inches=frame)
    show_wide(IMG / f"{name}.svg", width)
    if png_dir:
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=170, bbox_inches=frame)
    plt.close(fig)


def plain_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------- data ---

@contextlib.contextmanager
def wrapped(modules, wrappers):
    """Point every module's name at its wrapper for the duration, then put the originals back."""
    saved = [(m, name, getattr(m, name)) for name in wrappers for m in modules if hasattr(m, name)]
    for m, name, _ in saved:
        setattr(m, name, wrappers[name])
    try:
        yield
    finally:
        for m, name, fn in saved:
            setattr(m, name, fn)


class DemoRecorder:
    """Wrappers that record what the demo does: each verification with its coin flips, the
    training losses, the distribution check and the Medusa guesses. Each one calls the real
    function with the same arguments and draws no random numbers of its own."""

    HOME = {"verify_tokens": sd_draft, "speculative_generate": sd_draft, "medusa_generate": sd_medusa,
            "medusa_draft": sd_medusa, "train_lm": sd_target, "train_medusa": sd_medusa,
            "first_token_histogram": sd_draft, "check_distribution": sd_draft, "make_models": sd_target}

    def __init__(self):
        self.real = {name: getattr(module, name) for name, module in self.HOME.items()}
        self.real_rand = torch.rand
        self.log = {"losses": {}, "calls": [], "hist": [], "exact": None, "models": None}
        self.open_calls, self.coins, self.recording = [], [], False

    def wrappers(self):
        return {name: getattr(self, name) for name in self.HOME}

    def rand(self, *args, **kwargs):
        value = self.real_rand(*args, **kwargs)
        if self.recording:
            self.coins.append(float(value))
        return value

    def verify_tokens(self, target_probs, draft_ids, draft_probs, gen=None):
        self.coins.clear()
        self.recording = True
        try:
            tokens, kept = self.real["verify_tokens"](target_probs, draft_ids, draft_probs, gen)
        finally:
            self.recording = False
        if self.open_calls and self.open_calls[-1]["kind"] != "histogram":
            ids = [int(x) for x in draft_ids]
            self.open_calls[-1]["rounds"].append({
                "draft": ids, "kept": int(kept), "tokens": [int(t) for t in tokens], "u": list(self.coins),
                "q": [float(draft_probs[i][x]) for i, x in enumerate(ids)],
                "p": [float(target_probs[i][x]) for i, x in enumerate(ids)]})
        return tokens, kept

    def run(self, kind, call, **info):
        self.open_calls.append({"kind": kind, "rounds": [], "drafts": [], **info})
        try:
            tokens, stats = call()
        finally:
            done = self.open_calls.pop()
        self.log["calls"].append({**done, "tokens": [int(t) for t in tokens], "stats": dict(stats)})
        return tokens, stats

    def speculative_generate(self, target, draft_fn, prompt, n, gamma=4, temperature=1.0, gen=None):
        real = self.real["speculative_generate"]
        drafter = "ngram" if "Ngram" in draft_fn.__qualname__ else "model"
        return self.run("speculative", lambda: real(target, draft_fn, prompt, n, gamma, temperature, gen),
                        drafter=drafter, gamma=gamma, prompt=[int(x) for x in prompt])

    def medusa_generate(self, target, heads, prompt, n, temperature=1.0, gen=None):
        real = self.real["medusa_generate"]
        return self.run("medusa", lambda: real(target, heads, prompt, n, temperature, gen),
                        drafter="medusa", gamma=heads.n_heads, prompt=[int(x) for x in prompt])

    def medusa_draft(self, heads, hidden_row, temperature=1.0, gen=None):
        ids, probs = self.real["medusa_draft"](heads, hidden_row, temperature, gen)
        if self.open_calls and self.open_calls[-1]["kind"] == "medusa":
            self.open_calls[-1]["drafts"].append([int(x) for x in ids])
        return ids, probs

    def train_lm(self, model, data, steps, *args, **kwargs):
        losses = self.real["train_lm"](model, data, steps, *args, **kwargs)
        self.log["losses"]["draft" if "target" in self.log["losses"] else "target"] = losses
        return losses

    def train_medusa(self, target, heads, data, steps, *args, **kwargs):
        self.log["losses"]["medusa"] = self.real["train_medusa"](target, heads, data, steps, *args, **kwargs)
        return self.log["losses"]["medusa"]

    def first_token_histogram(self, target, draft, prefix, n_samples, gen, accept_all=False):
        self.open_calls.append({"kind": "histogram"})
        try:
            freq = self.real["first_token_histogram"](target, draft, prefix, n_samples, gen, accept_all)
        finally:
            self.open_calls.pop()
        self.log["hist"].append(freq.tolist())
        return freq

    def check_distribution(self, target, draft, prefix, n_samples=2000, gen=None):
        result = self.real["check_distribution"](target, draft, prefix, n_samples, gen)
        # exact_next_probs draws no random numbers, so these two calls change nothing
        self.log["exact"] = {"prefix": prefix.tolist(), "result": result,
                             "target": specdec.exact_next_probs(target, prefix).tolist(),
                             "draft": specdec.exact_next_probs(draft, prefix).tolist()}
        return result

    def make_models(self, *args, **kwargs):
        self.log["models"] = self.real["make_models"](*args, **kwargs)
        return self.log["models"]


EXPECTED_RUNS = [("speculative", "model", 4), ("speculative", "model", 1), ("speculative", "model", 2),
                 ("speculative", "model", 4), ("speculative", "model", 8), ("speculative", "ngram", 4),
                 ("medusa", "medusa", 3), ("speculative", "model", 4), ("speculative", "ngram", 4),
                 ("medusa", "medusa", 3)]


def trace_demo():
    """Run demo.py unchanged under the recorder, and check it still prints the recorded output."""
    import demo

    recorder = DemoRecorder()
    modules = [demo, specdec, sd_target, sd_draft, sd_ngram, sd_medusa]
    torch.rand = recorder.rand
    try:
        with wrapped(modules, recorder.wrappers()), contextlib.redirect_stdout(io.StringIO()) as out:
            demo.main()
    finally:
        torch.rand = recorder.real_rand
    expected = (ROOT / "tests" / "data" / "demo_output.txt").read_text()
    assert out.getvalue() == expected, "the wrappers changed what the demo prints"
    order = [(c["kind"], c["drafter"], c["gamma"]) for c in recorder.log["calls"]]
    assert order == EXPECTED_RUNS, order
    return recorder.log


def decode(log, ids):
    return log["models"][0].decode(list(ids))


# ---------------------------------------------------------------- figures ---

ROUND_X0, ROUND_SPAN = 1.3, 2.1  # where Figure 1's probability bars start, and how long p = 1 is


def round_header(ax, so_far):
    text(ax, 0.12, 2.88, "text so far", 8, color=MUTED, ha="left")
    text(ax, 0.95, 2.88, "…" + so_far[-24:], 8.6, mono=True, ha="left")
    heads = [(0.55, "draft's guess"), (2.35, "how likely each model finds it"), (4.55, "keep if  u < min(1, p/q)"),
             (5.85, "result"), (6.95, "emitted")]
    for x, label in heads:
        text(ax, x, 2.48, label, 8.2, color=MUTED)
    x0, span = ROUND_X0, ROUND_SPAN
    ax.plot([x0, x0 + span], [0.26, 0.26], color=MUTED, lw=0.8)
    for tick in (0, 0.5, 1):
        ax.plot([x0 + span * tick] * 2, [0.26, 0.21], color=MUTED, lw=0.8)
        text(ax, x0 + span * tick, 0.1, f"{tick:g}", 7.5, color=MUTED)


def round_slot(ax, itos, r, i):
    """One guess of the round: the letter, q and p, the coin test, the result, what came out."""
    y, x0, span = 2.0 - i * 0.52, ROUND_X0, ROUND_SPAN
    tok, q, p, u = r["draft"][i], r["q"][i], r["p"][i], r["u"][i]
    cell(ax, 0.55, y, itos[tok], "orange", size=0.34, mono_size=11)
    for dy, val, colour, name in [(0.08, q, ORANGE, "q"), (-0.1, p, BLUE, "p")]:
        ax.add_patch(Rectangle((x0, y + dy - 0.065), max(0.01, span * val), 0.13, fc=colour, lw=0))
        text(ax, x0 + span * val + 0.06, y + dy, f"{name} {val:.2f}", 7.6, ha="left")
    ratio, kept = min(1.0, p / q), i < r["kept"]
    sign = "<" if kept else r"\geq"
    text(ax, 4.55, y, rf"${u:.2f} {sign} {ratio:.2f}$", 9)
    box(ax, 5.45, y - 0.15, 0.8, 0.3, "green" if kept else "red", r=0.04)
    text(ax, 5.85, y, "kept" if kept else "rejected", 8.6)
    cell(ax, 6.95, y, itos[r["tokens"][i]], "green" if kept else "blue", size=0.34, mono_size=11)


def fig_round(log, png):
    """Figure 1: round 6 of the demo's gamma-4 run, slot by slot."""
    run = log["calls"][0]
    r, done = run["rounds"][5], sum(len(x["tokens"]) for x in run["rounds"][:5])
    so_far = decode(log, run["prompt"]) + decode(log, [t for x in run["rounds"][:5] for t in x["tokens"]])
    assert len(so_far) == 20 + done
    fig, ax = canvas(7.6, 3.05)
    round_header(ax, so_far)
    for i in range(4):
        round_slot(ax, log["models"][0].itos, r, i)
    text(ax, 6.95, 0.2, "drawn from max(0, p − q)", 7.6, color=MUTED)
    save(fig, "fig1-round", png)


CODE_MAP = {  # file: (x, top, fill, role, steps)
    "medusa.py": (0.25, 3.45, "purple", "Medusa heads and the speedup table",
                  [(12, "MedusaHeads"), (13, "medusa_generate"), (14, "speedup_table")]),
    "ngram.py": (4.05, 3.45, "green", "n-gram drafting and prompt lookup",
                 [(10, "NgramModel"), (11, "ngram_speculation")]),
    "draft_target.py": (4.05, 1.85, "orange", "draft, verify, check the distribution",
                        [(5, "draft_tokens"), (6, "verify_tokens"), (7, "speculative_generate"),
                         (8, "check_distribution"), (9, "expected_tokens_per_pass")]),
    "target.py": (0.25, 1.85, "blue", "the language, TinyGPT, training",
                  [(1, "make_corpus"), (2, "TinyGPT"), (3, "train_lm"), (4, "generate")]),
}


def fig_code_map(png):
    """Figure 2: the four files, their steps, and which file imports which."""
    fig, ax = canvas(7.6, 3.6)
    w, row = 3.3, 0.21
    extent = {}
    for name, (x, top, fill, role, steps) in CODE_MAP.items():
        h = 0.58 + row * len(steps)
        box(ax, x, top - h, w, h, fill)
        text(ax, x + 0.14, top - 0.17, name, 9.5, mono=True, ha="left")
        text(ax, x + 0.14, top - 0.38, role, 7.8, color=MUTED, ha="left")
        for k, (n, fn) in enumerate(steps):
            text(ax, x + 0.38, top - 0.6 - k * row, str(n), 7.8, color=MUTED, ha="right")
            text(ax, x + 0.5, top - 0.6 - k * row, fn, 8, mono=True, ha="left")
        extent[name] = (x, top - h, top)
    arrow(ax, (0.25 + w, 3.0), (4.05, 3.0))
    arrow(ax, (4.05 + w / 2, extent["ngram.py"][1]), (4.05 + w / 2, 1.85))
    arrow(ax, (4.05, 1.2), (0.25 + w, 1.2))
    text(ax, 3.82, 3.12, "imports", 7.6, color=MUTED)
    text(ax, 3.82, 1.32, "imports", 7.6, color=MUTED)
    save(fig, "fig2-code-map", png)


def rounds_strip(ax, log, run, itos):
    """The first twelve rounds, one row each: guesses, what came out, the text so far."""
    top, step = 2.92, 0.215
    for x, label in [(0.3, "round"), (1.1, "the draft's 4 guesses"), (2.75, "emitted"), (3.75, "text after the round")]:
        text(ax, x, 3.2, label, 8, color=MUTED, ha="left" if x > 3.5 else "center")
    text_so_far = decode(log, run["prompt"])
    for k, r in enumerate(run["rounds"][:12]):
        y = top - k * step
        text(ax, 0.3, y, str(k + 1), 8, color=MUTED)
        for i, tok in enumerate(r["draft"]):
            state = "green" if i < r["kept"] else ("red" if i == r["kept"] else "white")
            cell(ax, 0.65 + i * 0.3, y, itos[tok], state, size=0.19, ls="-" if state != "white" else (0, (1.5, 1.5)),
                 edge=EDGE if state != "white" else "#9a9a9a", mono_size=7.6)
        for i, tok in enumerate(r["tokens"]):
            cell(ax, 2.2 + i * 0.25, y, itos[tok], "green" if i < r["kept"] else "blue", size=0.19, mono_size=7.6)
        text_so_far += decode(log, r["tokens"])
        text(ax, 3.75, y, text_so_far[20:], 7.8, mono=True, ha="left")


def rounds_legend(ax):
    legend = [("green", "-", "kept"), ("red", "-", "rejected"), ("white", (0, (1.5, 1.5)), "not checked"),
              ("blue", "-", "the target's own token")]
    for i, (fill, ls, label) in enumerate(legend):
        lx = 0.2 + i * 1.18
        ax.add_patch(Rectangle((lx, 0.12), 0.15, 0.13, fc=FILL[fill], ec=EDGE if fill != "white" else "#9a9a9a",
                               lw=0.7, ls=ls))
        text(ax, lx + 0.22, 0.185, label, 7.6, ha="left")


def rounds_histogram(fig, run):
    counts = Counter(len(r["tokens"]) for r in run["rounds"])
    inset = fig.add_axes((0.8, 0.2, 0.185, 0.58))
    sizes = sorted(counts)
    inset.bar(sizes, [counts[s] for s in sizes], 0.62, color=BLUE)
    for s in sizes:
        inset.text(s, counts[s] + 1.2, str(counts[s]), ha="center", size=fs(7.5))
    inset.set_xticks(sizes)
    inset.set_yticks([])
    inset.spines[["top", "right", "left"]].set_visible(False)
    inset.set_xlabel("tokens from one pass", size=fs(7.8))
    inset.set_title(f"all {len(run['rounds'])} rounds", size=fs(8.2), pad=4)


def fig_rounds(log, png):
    """Figure 3: the first twelve rounds of the gamma-4 run, and tokens per round over all 83."""
    run, itos = log["calls"][0], log["models"][0].itos
    fig, ax = canvas(7.6, 3.45)
    rounds_strip(ax, log, run, itos)
    rounds_legend(ax)
    rounds_histogram(fig, run)
    save(fig, "fig3-rounds", png)


def distribution_panel(fig, k, title, series, note):
    ax = fig.add_axes((0.07 + k * 0.5, 0.3, 0.41, 0.6))
    xs = np.arange(4)
    for j, (label, vals, colour, hatch) in enumerate(series):
        kw = dict(color=colour) if hatch is None else dict(fc="white", ec=colour, hatch=hatch, lw=0.9)
        ax.bar(xs + (j - 0.5) * 0.36, vals, 0.34, label=label, **kw)
        for x, v in zip(xs + (j - 0.5) * 0.36, vals):
            ax.text(x, v + 0.025, f"{v:.2f}", ha="center", size=fs(6.6))
    ax.set_xticks(xs, ["s", "h", "r", "other"], family="monospace", size=fs(8.5, mono=True))
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1])
    plain_axes(ax)
    ax.legend(loc="upper right", handlelength=1.2, fontsize=fs(7.8))
    ax.text(0.5, -0.24, title, transform=ax.transAxes, ha="center", size=fs(8.6))
    ax.text(0.5, -0.4, note, transform=ax.transAxes, ha="center", size=fs(7.8), color=MUTED)


def fig_distribution(log, png):
    """Figure 4: the distribution check at the prefix where draft and target disagree most."""
    e, stoi = log["exact"], log["models"][0].stoi

    def four(row):
        vals = [row[stoi[c]] for c in ("s", "h", "r")]
        return vals + [1 - sum(vals)]

    result = e["result"]
    panels = [
        ("(a) next letter after “…rho p”", [("target", four(e["target"]), BLUE, None),
                                             ("draft", four(e["draft"]), ORANGE, None)],
         f"TV between them {result['tv_draft']:.3f}"),
        ("(b) first token of 1,500 samples each", [("exact rule", four(log["hist"][0]), BLUE, "////"),
                                                     ("accept every guess", four(log["hist"][1]), ORANGE, "////")],
         f"TV to the target: {result['tv_speculative']:.3f} with the rule, {result['tv_accept_all']:.3f} without"),
    ]
    fig = plt.figure(figsize=(7.6, 2.75))
    for k, (title, series, note) in enumerate(panels):
        distribution_panel(fig, k, title, series, note)
    save(fig, "fig4-distribution", png)


def ngram_counts(fig, tok, table):
    """Panel (a): what the 4-gram table holds after "fy "."""
    context = tuple(tok.encode("fy "))
    counts, q = table.counts[context], table.probs(list(context))
    seen = sorted(((int(c), i) for i, c in enumerate(counts) if c > 0), reverse=True)
    ax = fig.add_axes((0.07, 0.3, 0.38, 0.58))
    ax.bar(range(len(seen)), [float(q[i]) for _, i in seen], 0.62, color=GREEN)
    for x, (c, i) in enumerate(seen):
        ax.text(x, float(q[i]) + 0.015, f"{c}", ha="center", size=fs(7, mono=True), family="monospace")
    ax.set_xticks(range(len(seen)), [tok.itos[i] for _, i in seen], family="monospace", size=fs(8.5, mono=True))
    ax.set_ylabel("q, after add-0.1 smoothing", size=fs(8))
    ax.set_ylim(0, 0.6)
    plain_axes(ax)
    ax.text(0.5, -0.27, f"(a) what followed “fy␣” in the corpus ({int(counts.sum())} times;", transform=ax.transAxes,
            ha="center", size=fs(8.6))
    ax.text(0.5, -0.42, f"counts above the bars), {len(table.counts)} contexts in all", transform=ax.transAxes,
            ha="center", size=fs(8.6))


def ngram_round(fig, log, tok):
    """Panel (b): the n-gram run's first round, guess by guess."""
    first = log["calls"][5]["rounds"][0]
    assert first["kept"] == 4, "the caption says all four were kept"
    cv = fig.add_axes((0.5, 0.0, 0.5, 1.0))
    cv.set_xlim(0, 3.8)
    cv.set_ylim(0, 2.85)
    cv.axis("off")
    for x, label in [(0.45, "context"), (1.3, "guess"), (2.2, "q, table"), (3.05, "p, target")]:
        text(cv, x, 2.6, label, 7.8, color=MUTED)
    ctx = list("fy ")
    for i, tok_id in enumerate(first["draft"]):
        y = 2.25 - i * 0.38
        text(cv, 0.45, y, "".join(glyph(c) for c in ctx[-3:]), 8.4, mono=True)
        arrow(cv, (0.82, y), (1.1, y))
        cell(cv, 1.3, y, tok.itos[tok_id], "green", size=0.26, mono_size=9)
        text(cv, 2.2, y, f"{first['q'][i]:.2f}", 8.4)
        text(cv, 3.05, y, f"{first['p'][i]:.2f}", 8.4)
        ctx.append(tok.itos[tok_id])
    text(cv, 1.9, 0.62, f"all four kept, and the target adds “{tok.itos[first['tokens'][-1]]}”:", 8.2)
    text(cv, 1.9, 0.4, f"“{decode(log, first['tokens'])}” from one pass", 8.2, mono=False)
    cv.text(1.9, 0.06, "(b) the n-gram run's first round", ha="center", size=fs(8.6))


def fig_ngram(log, png):
    """Figure 5: the n-gram table after "fy ", and the n-gram run's first round."""
    tok, data = log["models"][0], log["models"][1]
    table = specdec.NgramModel(4, tok.vocab_size)
    table.fit(data)
    fig = plt.figure(figsize=(7.6, 2.85))
    ngram_counts(fig, tok, table)
    ngram_round(fig, log, tok)
    save(fig, "fig5-ngram", png)


def medusa_heads(ax, r, guesses, itos, carried, last_kept):
    """Left: the hidden state, the target's own head, and the three Medusa heads."""
    box(ax, 0.15, 1.05, 1.25, 0.7, "blue")
    text(ax, 0.775, 1.52, "hidden state", 8.6)
    text(ax, 0.775, 1.3, f"at “{last_kept}”, the last", 7.8, color=MUTED)
    text(ax, 0.775, 1.13, "token kept", 7.8, color=MUTED)
    rows = [("LM head", carried, "t + 1, chosen last round"), ("head 1", itos[guesses[0]], "t + 2"),
            ("head 2", itos[guesses[1]], "t + 3"), ("head 3", itos[guesses[2]], "t + 4")]
    for k, (name, ch, where) in enumerate(rows):
        y = 2.45 - k * 0.48
        arrow(ax, (1.4, 1.4), (1.85, y), lw=0.8)
        box(ax, 1.85, y - 0.15, 0.95, 0.3, "gray" if k == 0 else "purple")
        text(ax, 2.325, y, name, 8.2)
        arrow(ax, (2.8, y), (3.1, y), lw=0.8)
        cell(ax, 3.3, y, ch, "blue" if k == 0 else "purple", size=0.28, mono_size=9.5)
        text(ax, 3.55, y, where if k == 0 else f"{where},  q {r['q'][k - 1]:.2f}", 7.6, color=MUTED, ha="left")


def medusa_pass(ax, r, guesses, itos, carried):
    """Right: one target pass checks the guesses and hands a token to the next round."""
    box(ax, 5.05, 0.55, 2.4, 1.95, "white", ls=(0, (3, 2)), edge=MUTED)
    text(ax, 6.25, 2.32, "one target pass", 8.6)
    for k, ch in enumerate([carried] + [itos[g] for g in guesses]):
        x = 5.35 + k * 0.42
        cell(ax, x, 1.9, ch, "blue" if k == 0 else "purple", size=0.28, mono_size=9.5)
        if k:
            text(ax, x, 1.52, f"p {r['p'][k - 1]:.2f}", 7.2)
            text(ax, x, 1.3, "kept" if k - 1 < r["kept"] else "rejected", 7.2, color=MUTED)
    bonus = itos[r["tokens"][-1]]
    cell(ax, 5.35 + 4 * 0.42, 1.9, bonus, "blue", size=0.28, mono_size=9.5)
    text(ax, 6.25, 0.98, f"its last row gives “{bonus}”, carried to round 3,", 7.8)
    text(ax, 6.25, 0.76, "and the hidden state for the next guesses", 7.8)


def fig_medusa(log, png):
    """Figure 6: round 2 of the Medusa run."""
    run, itos = log["calls"][6], log["models"][0].itos
    r, guesses, first = run["rounds"][1], run["drafts"][1], run["rounds"][0]
    carried = itos[first["tokens"][-1]]
    last_kept = itos[run["tokens"][first["kept"]]]  # round 1 emitted out[0 : 1 + kept]
    fig, ax = canvas(7.6, 2.9)
    medusa_heads(ax, r, guesses, itos, carried, last_kept)
    medusa_pass(ax, r, guesses, itos, carried)
    emitted = decode(log, [first["tokens"][-1]] + r["tokens"][:r["kept"]])
    text(ax, 0.775, 0.7, f"emitted this round: “{emitted}”", 7.8, ha="left")
    save(fig, "fig6-medusa", png)


def tinygpt_stack(ax):
    """Left: the layers, bottom of the page last."""
    stack = [("token ids, one per character", "white"), ("token + position embedding", "gray"),
             ("LayerNorm → attention, with K/V cache", "blue"), ("LayerNorm → MLP, 4× wide", "blue"),
             ("LayerNorm → linear head", "gray"), ("logits over 26 characters", "white")]
    y = 3.2
    for k, (label, fill) in enumerate(stack):
        box(ax, 0.3, y - 0.17, 3.0, 0.34, fill)
        text(ax, 1.8, y, label, 8.4)
        if k < len(stack) - 1:
            arrow(ax, (1.8, y - 0.17), (1.8, y - 0.38))
        y -= 0.55
    ax.plot([3.42, 3.52, 3.52, 3.42], [2.27, 2.27, 1.38, 1.38], color=INK, lw=0.8)
    text(ax, 3.62, 1.98, "a block,\nrepeated", 7.8, ha="left")
    text(ax, 3.62, 1.58, "residual adds\nafter each", 7.4, color=MUTED, ha="left")


def tinygpt_sizes(ax, target, draft):
    """Right: the two sizes, and what the cache keeps."""
    def count(model):
        return sum(p.numel() for p in model.parameters())

    rows = [("", "target", "draft"), ("width", "64", "32"), ("blocks", f"{len(target.blocks)}", f"{len(draft.blocks)}"),
            ("heads", f"{target.n_heads}", f"{draft.n_heads}"), ("positions", f"{target.max_len}", f"{draft.max_len}"),
            ("parameters", f"{count(target):,}", f"{count(draft):,}")]
    for k, (name, a, b) in enumerate(rows):
        yy = 3.05 - k * 0.3
        text(ax, 5.0, yy, name, 8.4, ha="left", color=MUTED)
        text(ax, 6.35, yy, a, 8.6)
        text(ax, 7.15, yy, b, 8.6)
        if k == 0:
            ax.plot([5.0, 7.45], [yy - 0.15, yy - 0.15], color=EDGE, lw=0.7)
    lines = ["Plain decoding keeps each block's K and V", "for every earlier position, so a new token",
             "computes only its own row, then attends", "over all of them."]
    for line, y in zip(lines, (1.0, 0.8, 0.6, 0.4)):
        text(ax, 5.0, y, line, 7.8, ha="left")


def fig_tinygpt(log, png):
    """Figure 7: TinyGPT, the target and the draft."""
    fig, ax = canvas(7.6, 3.5)
    tinygpt_stack(ax)
    tinygpt_sizes(ax, log["models"][2], log["models"][3])
    save(fig, "fig7-tinygpt", png)


def fig_training(log, png):
    """Figure 8: training curves."""
    fig = plt.figure(figsize=(7.6, 2.6))
    ax = fig.add_axes((0.08, 0.18, 0.7, 0.75))
    for key, colour, name in [("target", BLUE, "target"), ("draft", ORANGE, "draft"), ("medusa", GREEN, "Medusa heads")]:
        losses = log["losses"][key]
        ax.plot(range(1, len(losses) + 1), losses, color=colour, lw=1.0)
        ax.text(len(losses) + 6, losses[-1], f"{name}, {losses[-1]:.2f}", va="center", size=fs(8.2), color=INK)
    ax.set_xlabel("training step (32 windows of 64 characters each)")
    ax.set_ylabel("cross-entropy per character")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 3.7)
    plain_axes(ax)
    save(fig, "fig8-training", png)


def gamma_panel(fig, runs):
    """Panel (a): tokens per pass against gamma, measured and from the formula."""
    gammas = [c["gamma"] for c in runs]
    alpha = [c["stats"]["accepted"] / c["stats"]["examined"] for c in runs]
    measured = [len(c["tokens"]) / c["stats"]["target_passes"] for c in runs]
    formula = [specdec.expected_tokens_per_pass(a, g) for a, g in zip(alpha, gammas)]
    ax = fig.add_axes((0.08, 0.3, 0.4, 0.62))
    a4, grid = alpha[2], np.linspace(1, 8.4, 100)
    ax.plot(grid, [(1 - a4 ** (g + 1)) / (1 - a4) for g in grid], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.axhline(1 / (1 - a4), color="#b0b0b0", lw=0.8, ls=(0, (1, 2)))
    ax.text(5.6, 1 / (1 - a4) + 0.03, f"ceiling 1/(1 − α) = {1 / (1 - a4):.2f}", ha="center", va="bottom",
            size=fs(7.4), color=MUTED)
    ax.plot(gammas, formula, "x", color=ORANGE, ms=6, mew=1.2, label="formula, from each run's α")
    ax.plot(gammas, measured, "o", color=BLUE, ms=4.5, label="measured")
    for g, m, a in zip(gammas, measured, alpha):
        ax.text(g, m - 0.09, f"α {a:.2f}", ha="center", va="top", size=fs(7))
    ax.set_xticks(gammas)
    ax.set_xlim(0.5, 8.6)
    ax.set_ylim(1.0, 2.05)
    plain_axes(ax)
    ax.legend(loc="lower right", handlelength=1.0, fontsize=fs(7.8))
    ax.set_xlabel("γ, guesses per round")
    ax.text(0.5, -0.38, "(a) tokens per target pass", transform=ax.transAxes, ha="center", size=fs(8.6))


def drafted_panel(fig, runs):
    """Panel (b): guesses drafted and kept, per gamma."""
    bx = fig.add_axes((0.58, 0.3, 0.4, 0.62))
    xs = np.arange(len(runs))
    drafted = [c["stats"]["drafted"] for c in runs]
    kept = [c["stats"]["accepted"] for c in runs]
    bx.bar(xs - 0.19, drafted, 0.36, color=ORANGE, label="drafted")
    bx.bar(xs + 0.19, kept, 0.36, color=BLUE, label="kept")
    for x, d, k in zip(xs, drafted, kept):
        bx.text(x - 0.19, d + 12, str(d), ha="center", size=fs(7))
        bx.text(x + 0.19, k + 12, str(k), ha="center", size=fs(7))
    bx.set_xticks(xs, [f"γ {c['gamma']}" for c in runs])
    bx.set_ylim(0, 740)
    bx.set_yticks([0, 300, 600])
    plain_axes(bx)
    bx.legend(loc="upper left", handlelength=1.0, fontsize=fs(7.8))
    bx.text(0.5, -0.38, "(b) guesses drafted and kept, 150 tokens each", transform=bx.transAxes, ha="center",
            size=fs(8.6))


def fig_gamma(log, png):
    """Figure 9: tokens per pass against gamma, measured and from the formula."""
    runs = log["calls"][1:5]
    fig = plt.figure(figsize=(7.6, 2.75))
    gamma_panel(fig, runs)
    drafted_panel(fig, runs)
    save(fig, "fig9-gamma", png)


def fig_speedup(log, png):
    """Figure 10: the speedup table, measured tokens per pass against the simulated speedup."""
    costs = {"plain": 0.0, "draft-target": 0.08, "ngram": 0.0, "medusa": 0.02}
    calls = log["calls"]
    rows = [("plain", 1.0, 0), ("draft-target", len(calls[7]["tokens"]) / calls[7]["stats"]["target_passes"], 4),
            ("ngram", len(calls[8]["tokens"]) / calls[8]["stats"]["target_passes"], 4),
            ("medusa", len(calls[9]["tokens"]) / calls[9]["stats"]["target_passes"], 3)]
    names = ["plain", "draft model", "n-gram table", "Medusa heads"]
    fig = plt.figure(figsize=(7.6, 2.45))
    for k, (title, values, style) in enumerate([
            ("(a) tokens per pass, measured", [tpp for _, tpp, _ in rows], dict(color=BLUE)),
            ("(b) speedup, simulated: tokens per pass / (1 + γc)",
             [specdec.simulated_speedup(tpp, g, costs[n]) for n, tpp, g in rows],
             dict(fc="white", ec=BLUE, hatch="////", lw=0.9))]):
        ax = fig.add_axes((0.17 + k * 0.42, 0.32, 0.33, 0.6))
        ys = np.arange(len(rows))[::-1]
        ax.barh(ys, values, 0.55, **style)
        for y, v, (n, _, g) in zip(ys, values, rows):
            note = f"{v:.2f}" if k == 0 else f"{v:.2f}   (γc = {g * costs[n]:.2f})"
            ax.text(v + 0.04, y, note, va="center", size=fs(7.6))
        ax.set_yticks(ys, names if k == 0 else [""] * len(rows))
        ax.set_xlim(0, 2.6)
        ax.set_xticks([0, 1, 2])
        ax.axvline(1, color="#b0b0b0", lw=0.7, ls=(0, (2, 2)))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(0.5, -0.33, title, transform=ax.transAxes, ha="center", size=fs(8.4))
    save(fig, "fig10-speedup", png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", help="also write PNG previews to this folder")
    args = parser.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    log = trace_demo()
    fig_round(log, args.png)
    fig_code_map(args.png)
    fig_rounds(log, args.png)
    fig_distribution(log, args.png)
    fig_ngram(log, args.png)
    fig_medusa(log, args.png)
    fig_tinygpt(log, args.png)
    fig_training(log, args.png)
    fig_gamma(log, args.png)
    fig_speedup(log, args.png)
    print(f"wrote {len(list(IMG.glob('fig*.svg')))} figures to {IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
