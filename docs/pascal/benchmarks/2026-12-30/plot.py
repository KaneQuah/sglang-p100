"""Draw one PNG per model from data.py:  python plot.py"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import MODELS

SETUP = ("2x Tesla P100 16 GB on consumer AM4: Ryzen 5 3400G, 32 GB DDR4-3200  |  "
         "GPU 0 on PCIe 3.0 x8, GPU 1 on PCIe 3.0 x4  |  2026-12-30, commit c852047d")
COLORS = ["#257de0", "#f47230"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
})


def num(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.0f}" if v >= 10 else f"{v:.2g}"


def style(ax, title, grid="y"):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bars(ax, title, labels, sets, xlabel):
    """Grouped bars; sets is one value list per series."""
    style(ax, title)
    n = len(sets)
    w = 0.7 / n
    for i, vals in enumerate(sets):
        for x, v in enumerate(vals):
            if v is None:
                continue
            pos = x + (i - (n - 1) / 2) * w
            ax.bar(pos, v, w * 0.9, color=COLORS[i])
            ax.annotate(num(v), (pos, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8 if n == 1 else 6.5)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, max(v for s in sets for v in s if v is not None) * 1.15)


def mixed_panel(ax, m):
    style(ax, "Mixed load: write speed per chat while long prompts are read (tok/s)", "x")
    settings = []
    for rows in m["mixed"]:
        settings += [r[0] for r in rows if r[0] not in settings]
    n = len(m["mixed"])
    h = 0.75 / n
    top = max(r[1] for rows in m["mixed"] for r in rows)
    for i, rows in enumerate(m["mixed"]):
        for name, speed, pause in rows:
            y = settings.index(name) + (i - (n - 1) / 2) * h
            ax.barh(y, speed, h * 0.9, color=COLORS[i])
            text = num(speed) + ("" if pause is None else f"   longest pause {pause:g} s")
            ax.annotate(text, (speed, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8 if n == 1 else 7)
    ax.set_yticks(range(len(settings)), settings)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.35)
    alone = " / ".join(str(a) for a in m["alone"])
    ax.set_xlabel(f"with no prompts arriving, each chat writes about {alone} tok/s")


def draw(slug, m):
    full = "batch" in m
    fig = plt.figure(figsize=(12, 11 if full else 4.6), dpi=150, facecolor="white")
    gs = fig.add_gridspec(3 if full else 1, 6, height_ratios=[1, 1, 1.35] if full else [1])
    labels = [c[0] for c in m["ctx"][0]]
    col = lambda k: [[c[k] for c in s] for s in m["ctx"]]
    bars(fig.add_subplot(gs[0, 0:2]), "Prompt reading (tok/s)", labels, col(1), "prompt length")
    bars(fig.add_subplot(gs[0, 2:4]), "Writing (tok/s)", labels, col(2), "context length")
    ax = fig.add_subplot(gs[0, 4:6])
    if any(v is not None for s in col(3) for v in s):
        bars(ax, "Time to first token (s)", labels, col(3), "prompt length")
    else:
        style(ax, "Time to first token (s)")
        ax.text(0.5, 0.5, "not recorded", ha="center", transform=ax.transAxes, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
    if full:
        chats = ["1", "2", "4", "6", "8"]
        bars(fig.add_subplot(gs[1, 0:3]), "Batched reading, total (tok/s)", chats,
             [b[0] for b in m["batch"]], "chats at once")
        bars(fig.add_subplot(gs[1, 3:6]), "Batched writing, total (tok/s)", chats,
             [b[1] for b in m["batch"]], "chats at once")
        mixed_panel(fig.add_subplot(gs[2, 1:6]), m)

    height = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0.35 / height, 1, 1 - 0.85 / height), h_pad=2.5, w_pad=2)
    fig.text(0.012, 1 - 0.22 / height, f"{m['title']}  ({m['quant']})", fontsize=16,
             fontweight="bold", va="center")
    fig.text(0.012, 1 - 0.55 / height, SETUP, fontsize=8.5, color=MUTED, va="center")
    for i, name in enumerate(m.get("series", [])):
        fig.text(0.72 + 0.0, 1 - (0.15 + 0.2 * i) / height, "■", color=COLORS[i], va="center")
        fig.text(0.737, 1 - (0.15 + 0.2 * i) / height, name, va="center")
    if "note" in m:
        fig.text(0.012, 0.15 / height, m["note"], fontsize=8.5, color=MUTED, va="center")
    fig.savefig(f"{slug}.png")
    plt.close(fig)


for slug, model in MODELS.items():
    draw(slug, model)
