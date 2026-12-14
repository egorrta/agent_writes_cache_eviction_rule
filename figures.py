"""Draw the two charts of the README from the recorded scores.

    python3 figures.py

figures/attempts.png  the agent's eight submissions on the development sessions, against LRU
figures/heldout.png   tokens recomputed by every rule on the held-out sessions

The third chart, extension/results/regroup_both.png, is drawn by extension/analyze_regroup.py.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#c9c7bd"
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"]})


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", axis="x", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, length=3, color=AXIS, which="both")
    ax.minorticks_off()


def heldout():
    size = 15
    scores = pd.read_csv(HERE / "results" / "scores.csv")
    total = scores[scores.split == "heldout"].groupby("policy").recomputed_tokens.sum() / 1e6
    rows = [("agent", "the agent's rule", BLUE), ("lru", "least recently used", MUTED), ("cost_age", "rebuild cost and age", MUTED),
            ("gds", "GreedyDual-Size", MUTED), ("ttl_lru", "5-minute expiry", MUTED), ("largest", "largest context first", MUTED),
            ("foresight", "a rule that knows the future", NEUTRAL)]
    clip = 1300
    fig, ax = plt.subplots(figsize=(9.4, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.315, right=0.97, top=0.975, bottom=0.125)
    style(ax)
    ax.tick_params(labelsize=size - 2)
    ys = [0, 1, 2, 3, 4, 5, 6.35]
    for y, (key, _, colour) in zip(ys, rows):
        v = float(total[key])
        ax.barh(y, min(v, clip), height=0.66, color=colour, zorder=3)
        if v > clip:                                   # off the scale: a break in the bar, and the value inside it
            for bx in (clip * 0.80, clip * 0.825):
                ax.plot([bx - 9, bx + 9], [y + 0.42, y - 0.42], color=SURFACE, lw=3.2, zorder=4, solid_capstyle="butt")
            ax.text(clip - 14, y, f"{v:,.0f}", ha="right", va="center", fontsize=size, color=SURFACE, fontweight="bold", zorder=5)
        else:
            ax.text(v + 14, y, f"{v:,.0f}", ha="left", va="center", fontsize=size, color=INK, fontweight="bold" if key == "agent" else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows], fontsize=size, color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, clip)
    ax.set_xticks([0, 250, 500, 750, 1000, 1250])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("million tokens recomputed on the held-out sessions (less is better)", fontsize=size - 1, color=INK2)
    fig.savefig(OUT / "heldout.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def attempts():
    size = 17
    trials = {p.stem[:2]: json.loads(p.read_text()) for p in sorted((HERE / "trials").glob("*.json"))}
    lru = trials["01"]["development_totals"]["lru"]
    lru_groups = trials["01"]["development_groups"]          # submission 01 is LRU itself
    names = {"01": "1  last use only (LRU, the standard rule)", "02": "2  predict when the session returns", "03": "3  keep large contexts longer",
             "04": "4  add recent call frequency", "05": "5  drop sub-agents sooner", "06": "6  keep sub-agents longer",
             "07": "7  clock time, not call order", "08": "8  frequency counts more"}
    worse = sum(trials["02"]["development_groups"][g] > lru_groups[g] for g in lru_groups)
    best = min(trials, key=lambda k: trials[k]["dev_recomputed_tokens"])
    assert worse == len(lru_groups) == 8 and best == "04"    # the two labels below state exactly this
    note = {"02": f"worse than LRU in all {worse} groups", "04": "the best of the eight: this rule was frozen"}
    colour = {"02": ORANGE, "04": BLUE}
    fig, ax = plt.subplots(figsize=(16.64, 5.9), facecolor=SURFACE)
    fig.subplots_adjust(left=0.29, right=0.985, top=0.975, bottom=0.125)
    style(ax)
    ax.tick_params(labelsize=size - 3)
    for i, (key, name) in enumerate(names.items()):
        v = (trials[key]["dev_recomputed_tokens"] / lru - 1) * 100
        marked = key in note
        ax.barh(i, v, height=0.64, color=colour.get(key, NEUTRAL), zorder=3)
        ax.text(v + (0.25 if v >= 0 else -0.25), i, f"{v:+.1f} %".replace("-", "−") if abs(v) >= 0.05 else "0 %",
                ha="left" if v >= 0 else "right", va="center", fontsize=size, color=INK if marked else INK2,
                fontweight="bold" if marked else "normal")
        if marked:
            ax.text(max(v, 0) + (2.6 if v > 0 else 0.5), i, note[key], ha="left", va="center", fontsize=size, color=INK, fontweight="bold")
        ax.text(-0.405, i, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=size,
                color=INK if marked else INK2, fontweight="bold" if marked else "normal")
    ax.axvline(0, color=INK2, lw=1.2, zorder=4)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlim(-3.4, 23.5)
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f} %".replace("-", "−") if v else "LRU")
    ax.set_xlabel("recomputed tokens on the development sessions, against LRU (left of the line is better)",
                  fontsize=size - 2, color=INK2, loc="left")
    fig.savefig(OUT / "attempts.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    heldout()
    attempts()
    print("wrote figures/heldout.png and figures/attempts.png")
