"""Build the held-out comparison from the frozen replay's saved scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd


LABEL = {
    "agent": "Agent-written rule",
    "lru": "Least recently used",
    "largest": "Largest context first",
    "gds": "GreedyDual-Size",
    "ttl_lru": "5-minute expiry + LRU",
    "cost_age": "Rebuild cost and age",
    "foresight": "Farthest next reuse",
}
FIXED = ["lru", "largest", "gds"]


def comparison(agent: int, base: int) -> str:
    if agent == base:
        return "matched its recomputation total"
    direction = "fewer" if agent < base else "more"
    diff = abs(agent - base)
    percent = f" ({100 * diff / base:.2f}% {direction})" if base else ""
    return f"recomputed {diff:,} {direction} tokens{percent}"


def plot(out: Path, totals, paired, comparator):
    # Both panels use the same set of held-out groups. Pool the bars by event;
    # normalize each group's paired difference by its own input volume.
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.6, max(4.8, 2.1 + .29 * len(paired))),
        gridspec_kw={"width_ratios": [1.15, 1]}, layout="constrained",
    )
    names = list(LABEL)
    count_m = totals.loc[names, "recomputed_tokens"].to_numpy() / 1e6
    palette = ["#08736e" if name == "agent" else "#ba7940" if name == "foresight" else "#55728d"
               for name in names]
    bars = left.barh(range(len(names)), count_m, color=palette, height=.58)
    left.bar_label(bars, labels=[f"{n:,.1f}" for n in count_m], padding=4, fontsize=9)
    left.set_yticks(range(len(names)), [LABEL[name] for name in names])
    left.invert_yaxis()
    left.set_xlim(0, max(count_m.max() * 1.24, .1))
    left.set_xlabel("Recomputed prefix tokens (millions)")
    left.set_title("All held-out requests", loc="left", weight="bold")

    spread = paired.to_numpy()
    idx = np.arange(len(paired))
    right.axvline(0, color="#354449", lw=1.1)
    right.hlines(idx, 0, spread, color="#a3b2b6", lw=1.6)
    right.scatter(spread, idx, color=["#08736e" if x >= 0 else "#b34d41" for x in spread], zorder=3)
    right.set_yticks(idx, paired.index)
    right.invert_yaxis()
    right.margins(x=.12, y=.06)
    right.set_title(f"Each group vs. {LABEL[comparator]}", loc="left", weight="bold")
    right.set_xlabel("Tokens saved by the agent per 1,000 input tokens\n(negative values indicate extra recomputation)")
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
    for ax in (left, right):
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7e9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Recomputing evicted prefixes on unseen sessions", size=15, weight="bold")
    fig.savefig(out / "heldout_recomputation.png", dpi=165, facecolor="white")
    plt.close(fig)


def write_report(out: Path) -> None:
    out = Path(out)
    scores = pd.read_csv(out / "scores.csv")
    run = json.loads((out / "run.json").read_text())
    held = scores.loc[scores.split.eq("heldout")]
    pairs = held.pivot(index="group", columns="policy", values="recomputed_tokens").sort_index()
    if pairs.empty or set(pairs) != set(LABEL) or pairs.isna().any().any():
        raise ValueError("Each held-out group needs one score for every policy")
    same_work = ["roots", "calls", "input_tokens", "cacheable_tokens", "decode_s"]
    if (held.groupby("group")[same_work].nunique() != 1).any().any():
        raise ValueError("The policies must serve identical requests in each held-out group")

    totals = held.groupby("policy").sum(numeric_only=True)
    agent = totals.loc["agent"]
    groups = len(pairs)
    roots, calls = int(agent.roots), int(agent.calls)
    if roots != run["heldout_roots"]:
        raise ValueError("Saved group sizes do not match held-out root count")
    candidates = totals.loc[FIXED, "recomputed_tokens"]
    best = candidates.idxmin()
    ties = candidates[candidates.eq(candidates.min())].index
    baseline = " and ".join(LABEL[p] for p in ties)
    delta = pairs[best] - pairs.agent
    volumes = held.loc[held.policy.eq("agent")].set_index("group").input_tokens
    if (volumes <= 0).any() or calls <= 0:
        raise ValueError("Held-out groups must each contain calls and input tokens")
    paired = 1000 * delta / volumes
    hardware, freeze = run["hardware"], run["freeze"]
    stronger = totals.loc[[*FIXED, "ttl_lru", "cost_age"], "recomputed_tokens"].idxmin()

    lines = [
        "# An agent writes the eviction policy",
        "",
        f"On **{roots:,} held-out coding sessions** ({calls:,} calls in {groups} groups), the frozen rule "
        f"recomputed **{int(agent.recomputed_tokens):,} prefix tokens**. Against the best of LRU, "
        f"largest-first and GreedyDual-Size ({baseline}), the agent **{comparison(int(agent.recomputed_tokens), int(candidates.min()))}**.",
        "",
        f"All policies shared the same {hardware['preset']} configuration, with "
        f"{hardware['kv_GiB']:.1f} GiB available for KV state ({hardware['kv_budget_tokens']:,} tokens). "
        "Sessions in a group start together, retain their recorded call offsets, and share one chip "
        "that serves calls in arrival order. A recomputed token is part of a prefix the trace identifies "
        "as reusable, lost because the stream's saved state was evicted or expired.",
        "",
        "## Held-out results",
        "",
        "| Policy | Recomputed tokens | Share of reusable tokens lost | Calls losing reuse | Mean prefill (ms/call) | Mean service (ms/call) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in LABEL.items():
        row = totals.loc[name]
        lost_share = f"{100 * row.recomputed_tokens / row.cacheable_tokens:.2f}%" if row.cacheable_tokens else "—"
        lines.append(f"| {label} | {int(row.recomputed_tokens):,} | {lost_share} | {int(row.miss_calls):,} | "
                     f"{1000 * row.prefill_s / row.calls:,.1f} | {1000 * (row.prefill_s + row.decode_s) / row.calls:,.1f} |")
    if stronger not in FIXED:
        lines += ["", f"Among all five online baselines, **{LABEL[stronger]}** had the lowest token total. "
                  f"Against this baseline the agent {comparison(int(agent.recomputed_tokens), int(totals.loc[stronger, 'recomputed_tokens']))}."]
    online = totals.drop(index="foresight")
    service = (online.prefill_s + online.decode_s) / online.calls
    fastest = service.idxmin()
    lines += ["", f"**{LABEL[fastest]}** had the lowest mean modeled service time among the online rules "
              f"({service[fastest]:.3f} s per call). The agent averaged {service['agent']:.3f} s "
              f"and LRU averaged {service['lru']:.3f} s."]
    lru = totals.loc["lru"]
    if agent.miss_calls and lru.miss_calls:
        lines += ["", f"The agent rebuilt an average of {agent.recomputed_tokens / agent.miss_calls:,.0f} "
                  f"prefix tokens per affected call, compared with {lru.recomputed_tokens / lru.miss_calls:,.0f} "
                  "under LRU. The number of misses alone gives each lost prefix equal weight."]
    lines += [
        "",
        "Totals pool all held-out calls. Mean prefill divides total simulated input-processing seconds by "
        "the number of calls. Mean service includes output generation as well. Actual user wait also "
        "depends on queueing, tool execution and other unmodeled overhead. Farthest next reuse sees future "
        "requests. With variable snapshot sizes and rebuild costs, it can miss the minimum possible recomputation.",
        "",
        "![Held-out token totals and paired group differences](heldout_recomputation.png)",
        "",
        "## Variation across session groups",
        "",
        f"Compared with {LABEL[best]}, the agent recomputed fewer tokens in **{int((delta > 0).sum())}** "
        f"of {groups} groups, tied in **{int((delta == 0).sum())}**, and recomputed more in "
        f"**{int((delta < 0).sum())}**. Per 1,000 input tokens, its median saving across groups was "
        f"**{paired.median():,.2f}** (range {paired.min():,.2f} to {paired.max():,.2f}). Negative savings "
        "mean the agent rebuilt more. The median weights each group equally. The headline counts every token.",
    ]
    if len(ties) > 1:
        lines += ["", f"The comparison of the three rules had an aggregate tie. The paired comparisons use {LABEL[best]}."]
    sample = run["example"]
    if sample:
        diff_s = sample["agent_prefill_s"] - sample["lru_prefill_s"]
        direction = "longer" if diff_s > 0 else "shorter"
        time_change = f"{abs(diff_s):.3f} s {direction}" if diff_s else "identical"
        lines += [
            "", "## One held-out request", "",
            f"Request `{sample['request_id']}` in `{sample['group']}` contained {sample['input_tokens']:,} input "
            f"tokens, including {sample['cacheable_tokens']:,} reusable tokens. LRU reused "
            f"{sample['lru_hit_tokens']:,} tokens and spent {sample['lru_prefill_s']:.3f} s on prefill. "
            f"The agent's rule reused {sample['agent_hit_tokens']:,} tokens and spent "
            f"{sample['agent_prefill_s']:.3f} s. Its modeled prefill was **{time_change}**. "
            "This call was closest to the median absolute prefill difference among held-out calls with different hits.",
        ]
    lines += [
        "", "## Policy and data", "",
        f"The frozen candidate was `{freeze['candidate']}`, with {int(freeze['dev_recomputed_tokens']):,} "
        f"recomputed tokens in development. The split assigned {run['development_roots']} roots to "
        f"development and {roots} to evaluation, with {run['unused_roots']} unused. "
        f"The frozen policy's SHA-256 digest is `{freeze['policy_sha256']}`. "
        "[Frozen Python source](../frozen/policy.py) · [Session assignments](../data/sessions.csv)",
        "",
        "The score table contains one row per group and policy. To reproduce the headline, filter to "
        "`split == heldout`, sum `recomputed_tokens` by policy, and compare the agent with the smallest "
        "of the LRU, largest-first and GreedyDual-Size totals. "
        "[Group scores](scores.csv) · [Run metadata](run.json)",
    ]
    plot(out, totals, paired, best)
    (out / "FINDINGS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results")
    write_report(parser.parse_args().out)
