"""Tables and the figure of the regrouped held-out test and of the rules written again.

    python3 analyze_regroup.py

Reads results/regroup_scores.csv.gz (built by regroup.py). For every rule and regrouping it sums the eight
groups and compares with least recently used (LRU) on the same regrouping, in recomputed tokens and in
accelerator seconds per call. Writes results/regroup_summary.csv, results/regroup_facts.json and
results/regroup_gain.png.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"]})
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = HERE / "results"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NAMES = {"agent": "the agent's rule (first run)", "lru": "least recently used", "gds": "GreedyDual-Size", "cost_age": "rebuild cost and age",
         "ttl_lru": "5-minute expiry", "largest": "largest context first", "foresight": "knows the future"}


def main():
    s = pd.read_csv(RESULTS / "regroup_scores.csv.gz")
    t = s.groupby(["regrouping", "policy"]).agg(tokens=("recomputed_tokens", "sum"), prefill=("prefill_s", "sum"), decode=("decode_s", "sum"),
                                                 calls=("calls", "sum")).reset_index()
    t["seconds_per_call"] = (t.prefill + t.decode) / t.calls
    tok = t.pivot(index="regrouping", columns="policy", values="tokens")
    sec = t.pivot(index="regrouping", columns="policy", values="seconds_per_call")
    published_tok, published_sec = tok.loc[-1], sec.loc[-1]
    tok, sec = tok[tok.index >= 0], sec[sec.index >= 0]
    n = len(tok)
    groups = s[s.regrouping >= 0].pivot_table(index=["regrouping", "group"], columns="policy", values="recomputed_tokens")
    rows = []
    for p in tok.columns:
        g, h = 100 * (tok[p] / tok.lru - 1), 100 * (sec[p] / sec.lru - 1)
        rows.append(dict(rule=p, regroupings=n,
                         tokens_vs_lru_median_pct=g.median(), tokens_vs_lru_p05_pct=g.quantile(0.05), tokens_vs_lru_p95_pct=g.quantile(0.95),
                         tokens_better_than_lru=int((g < 0).sum()),
                         seconds_vs_lru_median_pct=h.median(), seconds_vs_lru_p05_pct=h.quantile(0.05), seconds_vs_lru_p95_pct=h.quantile(0.95),
                         seconds_better_than_lru=int((h < 0).sum()),
                         groups_with_fewer_tokens_than_lru=int((groups[p] < groups.lru).sum()), groups=len(groups),
                         published_tokens_vs_lru_pct=100 * (published_tok[p] / published_tok.lru - 1),
                         published_seconds_vs_lru_pct=100 * (published_sec[p] / published_sec.lru - 1),
                         published_seconds_per_call=published_sec[p], published_million_tokens=published_tok[p] / 1e6))
    summary = pd.DataFrame(rows).set_index("rule")
    summary.to_csv(RESULTS / "regroup_summary.csv")

    real = [p for p in ("agent", "lru", "gds", "cost_age", "ttl_lru", "largest") if p in tok.columns]
    fewest = tok[real].idxmin(axis=1).value_counts().to_dict()
    fastest = sec[real].idxmin(axis=1).value_counts().to_dict()
    authors = sorted(p for p in tok.columns if p.startswith("author:"))
    author_info = {}
    try:
        import regroup
        for run, (path, objective, dev) in regroup.winners().items():
            author_info[f"author:{run}"] = {"objective": objective, "winner": path.name, "development_score": dev,
                                            "submissions": len(list((path.parent.parent / "trials").glob("*.json")))}
    except Exception as exc:                                        # the facts stay usable without the run folders
        author_info = {"error": str(exc)}
    runnable = real + authors                                    # every rule a server could run, the rules written again included
    versus = {a: {"seconds_better_than_gds": int((sec[a] < sec.gds).sum()), "seconds_better_than_first_rule": int((sec[a] < sec.agent).sum()),
                  "tokens_better_than_first_rule": int((tok[a] < tok.agent).sum()), "tokens_better_than_gds": int((tok[a] < tok.gds).sum())}
              for a in authors + ["agent"]}
    facts = {"regroupings": n, "groups": int(len(groups)),
             "fewest_tokens_among_real_rules": {k: int(v) for k, v in fewest.items()},
             "least_seconds_among_real_rules": {k: int(v) for k, v in fastest.items()},
             "fewest_tokens_among_runnable_rules": {k: int(v) for k, v in tok[runnable].idxmin(axis=1).value_counts().items()},
             "least_seconds_among_runnable_rules": {k: int(v) for k, v in sec[runnable].idxmin(axis=1).value_counts().items()},
             "head_to_head": versus,
             "rules": {p: {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in summary.loc[p].items()} for p in summary.index},
             "authors": author_info}
    (RESULTS / "regroup_facts.json").write_text(json.dumps(facts, indent=1) + "\n")

    show = ["tokens_vs_lru_median_pct", "tokens_vs_lru_p05_pct", "tokens_vs_lru_p95_pct", "tokens_better_than_lru",
            "seconds_vs_lru_median_pct", "seconds_better_than_lru", "published_tokens_vs_lru_pct", "published_seconds_vs_lru_pct"]
    print(f"{n} regroupings of the 192 held-out sessions, {len(groups)} groups")
    print(summary[show].round(2).to_string())
    print("fewest tokens among the six real rules:", fewest, "| least seconds:", fastest)
    for a in authors:
        print(a, author_info.get(a))

    # figure: the spread of the gain over LRU, in tokens, for the rules a server could run
    on_time = [a for a in authors if author_info.get(a, {}).get("objective") == "seconds"]
    on_tokens = [a for a in authors if a not in on_time]
    order = [p for p in ["agent", *on_tokens, *on_time, "cost_age", "gds"] if p in tok.columns]
    models = [a.split(":", 1)[1].split("_", 1)[1] for a in authors]
    fig, ax = plt.subplots(figsize=(9.4, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.36, right=0.965, top=0.965, bottom=0.135)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.axvline(0, color=INK2, lw=1.4, zorder=2)
    labels = []
    rng = np.random.default_rng(0)
    for i, p in enumerate(order):
        g = 100 * (tok[p] / tok.lru - 1)
        colour = BLUE if p == "agent" or p.startswith("author:") else MUTED
        ax.scatter(g, i + rng.uniform(-0.16, 0.16, len(g)), s=22, color=colour, alpha=0.5, lw=0, zorder=3)
        ax.plot([g.quantile(0.05), g.quantile(0.95)], [i, i], color=colour, lw=2.6, zorder=4, solid_capstyle="round")
        ax.plot([g.median()], [i], marker="o", ms=11, mfc=colour, mec=SURFACE, mew=2, zorder=5)
        if p.startswith("author:"):
            run = p.split(":", 1)[1]
            model = run.split("_", 1)[1]
            same = [a for a in (on_time if p in on_time else on_tokens) if a.endswith("_" + model)]
            number = f" ({same.index(p) + 1})" if len(same) > 1 else ""
            labels.append(f"written again, {model.capitalize()}{number}" + (", scored on time" if p in on_time else ""))
        else:
            labels.append(NAMES.get(p, p))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=14, color=INK)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, length=3, color=AXIS, labelsize=13)
    lo = min(-8.0, float(min(100 * (tok[p] / tok.lru - 1).min() for p in order)) - 1)
    hi = max(10.0, float(max(100 * (tok[p] / tok.lru - 1).quantile(0.95) for p in order)) + 1)
    ax.set_xlim(lo, min(hi, 12.5))
    ax.set_xticks(np.arange(-8, 13, 4))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f} %" if v else "LRU")
    ax.set_xlabel("recomputed tokens against LRU, 50 regroupings (left is better)", fontsize=14, color=INK2)
    fig.savefig(RESULTS / "regroup_gain.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # figure 2, for a slide: the same rows twice, in recomputed tokens and in seconds per call, both against LRU
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.36), facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.305, right=0.985, top=0.9, bottom=0.115, wspace=0.09)
    panels = [(tok, "recomputed tokens", np.arange(-8, 13, 4), (-8.6, 12.5)), (sec, "chip time per call", np.arange(-3, 3, 1), (-3.4, 2.4))]
    for ax, (frame, title_, ticks, lim) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="x", color=GRID, lw=0.9)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.axvline(0, color=INK2, lw=1.4, zorder=2)
        rng = np.random.default_rng(0)
        for i, p in enumerate(order):
            g = 100 * (frame[p] / frame.lru - 1)
            colour = ORANGE if p in on_time else BLUE if (p == "agent" or p in on_tokens) else MUTED
            shown = g.clip(lim[0] + 0.25, lim[1] - 0.25)
            ax.scatter(shown, i + rng.uniform(-0.17, 0.17, len(g)), s=16, color=colour, alpha=0.4, lw=0, zorder=3)
            ax.plot([max(g.quantile(0.05), lim[0]), min(g.quantile(0.95), lim[1])], [i, i], color=colour, lw=2.6, zorder=4, solid_capstyle="round")
            if lim[0] < g.median() < lim[1]:
                ax.plot([g.median()], [i], marker="o", ms=10, mfc=colour, mec=SURFACE, mew=2, zorder=5)
            else:                                           # off the scale: say where the median is
                ax.text(lim[1] - 0.15, i - 0.34, f"median {g.median():+.0f} %", ha="right", va="center", fontsize=11.5, color=INK2)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f} %" if v else "LRU")
        ax.tick_params(axis="x", colors=INK2, length=3, color=AXIS, labelsize=12.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title_ + " against LRU", fontsize=14.5, color=INK, loc="left", pad=10)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labels, fontsize=13.5, color=INK)
    axes[0].invert_yaxis()
    fig.text(0.645, 0.012, "50 regroupings of the 192 held-out sessions. Left of the line is better.", ha="center", va="bottom", fontsize=12.5, color=INK2)
    fig.savefig(RESULTS / "regroup_both.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote results/regroup_summary.csv, regroup_facts.json, regroup_gain.png, regroup_both.png")


if __name__ == "__main__":
    main()
