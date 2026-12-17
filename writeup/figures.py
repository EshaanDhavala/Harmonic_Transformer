"""The paper's figures, drawn from the saved files in results/ only."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
from matplotlib import font_manager                                           # noqa: E402

from experiments.common import load                                           # noqa: E402

OUT = Path(__file__).with_name("figures")
MODEL, CADENCE, OTHER, INK, SOFT, GRID, PAGE = "#1f6f9c", "#c9591f", "#8b9693", "#16201f", "#4d5957", "#dfe3de", "#ffffff"
FONT = next((f for f in ("Helvetica Neue", "Arial") if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 9.5, "axes.edgecolor": SOFT, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.major.size": 0, "figure.facecolor": PAGE,
                     "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "axes.axisbelow": True,
                     "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False})


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def dot(ax, d, y, color, marker="o", hollow=False, scale=1.0, label=None, size=6):
    if "low" in d:
        ax.plot([d["low"] * scale, d["high"] * scale], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot(d["mean"] * scale, y, marker, ms=size, color=color, mfc=PAGE if hollow else color, mec=color, zorder=3, label=label)


def rows(ax, names):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)


def models():
    """1. Perplexity of every model, over all chords, new moves and repeated moves."""
    table = load("01_model_vs_baselines")["table"]
    names = {"bigram": "bigram", "trigram": "trigram", "copy": "copy", "trigram + copy": "trigram + copy",
             "transformer (5 seeds)": "transformer"}
    panels = {"all": "All chords", "move is new to the song": "Move is new to the song", "move heard earlier": "Move heard earlier"}
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.1), sharey=True)
    for ax, (key, title) in zip(axes, panels.items()):
        values = [table[n][key]["perplexity"] for n in names]
        ax.barh(range(len(names)), values, height=0.55, color=[MODEL if n.startswith("transf") else OTHER for n in names])
        for y, v in enumerate(values):
            ax.text(v + max(values) * 0.02, y, f"{v:.1f}", va="center", fontsize=8.5)
        ax.set_title(title)
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_xlabel("perplexity (lower is better)")
    rows(axes[0], list(names.values()))
    finish(fig, "1_models")


def every_head():
    """2. Every head of every seed: what removing it costs at new cadences and at matched other moves."""
    seeds = load("02_head_ablation")["seeds"]
    names = [n for n in seeds["0"]["components"] if n.startswith("L")]
    fig, axes = plt.subplots(1, len(seeds), figsize=(9, 0.5 + 0.27 * len(names)), sharey=True, sharex=True)
    for ax, (s, r) in zip(axes, seeds.items()):
        base = r["baseline"]["cadence_new"]["mean"]
        for y, n in enumerate(names):
            drop = r["components"][n]["drop"]["mean"]
            dot(ax, drop["control_new"], y + 0.17, OTHER, scale=100 / base, size=4.5, label="other new moves" if y == 0 else None)
            dot(ax, drop["cadence_new"], y - 0.17, CADENCE, scale=100 / base, size=5, label="new V to I" if y == 0 else None)
        ax.axvline(0, color=SOFT, lw=0.8)
        ax.axvline(10, color=INK, lw=1, ls=(0, (3, 3)))
        ax.set_title(f"Seed {s}")
    rows(axes[0], names)
    axes[len(seeds) // 2].set_xlabel("share of the V to I logit difference lost when the head is removed, % (dashed line: 10% pass mark)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.9, 0.9 + 0.05), ncols=2)
    finish(fig, "2_every_head")


def patching():
    """3. Share of the V to I answer brought back by each part."""
    seeds = load("03_patching")["seeds"]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    for y, r in enumerate(seeds.values()):
        for n, d in r["cadence_new"]["denoise"].items():
            if n.startswith("L"):
                ax.plot(100 * d["mean"], y, "o", ms=5.5, color=MODEL, alpha=0.55, mec="none", label="one head" if y == 0 and n == "L0H0" else None)
        dot(ax, r["cadence_new"]["denoise"]["all heads"], y, MODEL, "D", scale=100, label="all heads" if y == 0 else None, size=7)
        dot(ax, r["cadence_new"]["denoise"]["all MLPs"], y, INK, "s", scale=100, label="all MLPs" if y == 0 else None, size=6.5)
    ax.axvline(0, color=SOFT, lw=0.8)
    ax.axvline(20, color=INK, lw=1, ls=(0, (3, 3)))
    rows(ax, [f"seed {s}" for s in seeds])
    ax.set_xlabel("share of the gap restored, % (dashed line: 20% pass mark for one head)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, borderaxespad=0.2)
    finish(fig, "3_patching")


def without():
    """4. What is left of V to I when all attention, or all MLPs, are removed."""
    seeds = load("06_is_it_just_a_bigram")["seeds"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.2), sharey=True, sharex=True)
    for ax, (key, title) in zip(axes, {"cadence_new": "First V to I in the song", "cadence_repeated": "V to I heard before"}.items()):
        for y, r in enumerate(seeds.values()):
            for part, color, marker, off in (("all heads", MODEL, "o", -0.13), ("all MLPs", INK, "s", 0.13)):
                dot(ax, r["without"][part][key]["share_kept"], y + off, color, marker, scale=100,
                    label={"all heads": "attention removed", "all MLPs": "MLPs removed"}[part] if y == 0 else None)
        ax.axvline(0, color=SOFT, lw=0.8)
        ax.axvline(50, color=INK, lw=1, ls=(0, (3, 3)))
        ax.set_title(title)
        ax.set_xlabel("logit difference kept, %")
    rows(axes[0], [f"seed {s}" for s in seeds])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.9, 0.98), ncols=2)
    finish(fig, "4_without_attention")


def copying():
    """5. What attention is for: the cost of removing the copying heads, and undoing an edited history."""
    seeds = {s: r for s, r in load("07_what_attention_does")["seeds"].items() if r["induction_heads"]}
    if not seeds:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.3), sharey=True)
    for y, r in enumerate(seeds.values()):
        cost, edit = r["cost_of_removing_induction_heads"], r["edit_history"]
        dot(axes[0], cost["repeated"], y - 0.13, MODEL, label="move heard earlier" if y == 0 else None)
        dot(axes[0], cost["new"], y + 0.13, OTHER, label="move new to the song" if y == 0 else None)
        dot(axes[1], edit["clean"], y, INK, label="real history" if y == 0 else None)
        dot(axes[1], edit["corrupt"], y, CADENCE, label="earlier endings changed" if y == 0 else None)
    for ax in axes:
        ax.axvline(0, color=SOFT, lw=0.8)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0.2, columnspacing=1, handletextpad=0.3)
    axes[0].set_xlabel("log probability lost without the copying heads")
    axes[1].set_xlabel("logit difference at a repeated V to I")
    rows(axes[0], [f"seed {s}" for s in seeds])
    finish(fig, "5_copying")


def draw_all():
    for draw in (models, every_head, patching, without, copying):
        draw()
