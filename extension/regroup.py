"""Held-out scores of eviction rules over many ways of dealing the sessions into groups.

    python3 regroup.py [--regroupings 50] [--jobs 8]

The published test puts the 192 held-out sessions into eight fixed groups of 24. Here the same 192
sessions are dealt into eight groups of 24 again, `--regroupings` times (seeds 0, 1, ...), and every
rule is replayed on every group. Regrouping -1 is the published grouping and must reproduce
`../results/scores.csv`. Nothing about a rule is chosen on these sessions.

Rules: the six fixed rules of the replay, the frozen agent rule (`agent`), three cut-down copies of it
(`ablation:*`), and the winner of every authoring run under runs/ that has scored submissions
(`author:<run>`, the submission with the best development score in that run's own measure).
One part file per (regrouping, rule) is kept in results/regroup_parts, so a rerun adds what is missing.
Writes results/regroup_scores.csv.gz.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import experiment as ex            # noqa: E402
from replay import POLICIES        # noqa: E402
from workload import SIZE, inputs  # noqa: E402

RESULTS = HERE / "results"
PARTS = RESULTS / "regroup_parts"
_CACHE = {}


def winners():
    """run id -> (path of the winning submission, objective, development score)."""
    out = {}
    for run in sorted((HERE / "runs").iterdir()):
        trials = [json.loads(p.read_text()) for p in sorted((run / "trials").glob("*.json"))] if (run / "trials").is_dir() else []
        if not trials:
            continue
        objective = json.loads((run / "run.json").read_text())["objective"]
        key = "dev_seconds_per_call" if objective == "seconds" else "dev_recomputed_tokens"
        best = min(trials, key=lambda r: (r[key], r["candidate"]))
        out[run.name] = (run / "candidates" / best["candidate"], objective, best[key])
    return out


def rule_sources(authors=True, closed=None):
    rules = {name: name for name in POLICIES}
    rules["agent"] = HERE.parent / "frozen" / "policy.py"
    for p in sorted((HERE / "ablations").glob("*.py")):
        rules[f"ablation:{p.stem}"] = p
    if authors:                                    # only authoring runs that are closed
        for run, (path, _, _) in winners().items():
            if closed is None or run in closed:
                rules[f"author:{run}"] = path
    return rules


def heldout():
    if "calls" not in _CACHE:
        calls, _, hardware, _ = inputs("heldout")
        _CACHE["calls"], _CACHE["hardware"] = calls, hardware
    return _CACHE["calls"], _CACHE["hardware"]


def dealt(calls, regrouping):
    if regrouping < 0:
        return calls
    roots = np.array(sorted(calls.root_id.unique()))
    np.random.default_rng(regrouping).shuffle(roots)
    place = {root: (f"regroup_{i // SIZE + 1:02d}", i % SIZE) for i, root in enumerate(roots)}
    q = calls.copy()
    q["group"] = q.root_id.map(lambda r: place[r][0])
    q["slot"] = q.root_id.map(lambda r: place[r][1])
    return q.sort_values(["group", "arrival_s", "slot", "trace_row"])


def run_task(task):
    regrouping, label, source = task
    calls, hardware = heldout()
    rule = source if isinstance(source, str) and source in POLICIES else ex.policy_from(Path(source).read_bytes(), source)
    rows, _ = ex.evaluate(dealt(calls, regrouping), hardware, {label: rule})
    part = pd.DataFrame(rows)[["group", "policy", "calls", "recomputed_tokens", "prefill_s", "decode_s", "miss_calls", "evictions"]]
    part.insert(0, "regrouping", regrouping)
    part.to_csv(PARTS / f"{regrouping:03d}__{label.replace(':', '-')}.csv", index=False)
    return regrouping, label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regroupings", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--skip-authors", action="store_true", help="leave out the authoring runs (use while they are still open)")
    ap.add_argument("--closed", default="", help="comma list of authoring runs to include; default all with scored submissions")
    a = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    rules = rule_sources(not a.skip_authors, set(a.closed.split(",")) if a.closed else None)
    tasks = [(r, label, str(src)) for r in range(-1, a.regroupings) for label, src in rules.items()
             if not (PARTS / f"{r:03d}__{label.replace(':', '-')}.csv").exists()]
    print(f"{len(rules)} rules, {len(tasks)} replays of eight groups to run", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        done = 0
        for future in as_completed([pool.submit(run_task, t) for t in tasks]):
            future.result()
            done += 1
            if done % 100 == 0:
                print(f"{done} of {len(tasks)}", flush=True)
    scores = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("*.csv"))], ignore_index=True)
    scores = scores[scores.policy.isin(list(rules))]
    published = pd.read_csv(HERE.parent / "results" / "scores.csv")
    published = published[published.split == "heldout"].groupby("policy").recomputed_tokens.sum()
    mine = scores[scores.regrouping == -1].groupby("policy").recomputed_tokens.sum()
    for name in published.index:
        if int(mine[name]) != int(published[name]):
            raise SystemExit(f"the published grouping does not reproduce for {name}")
    scores.to_csv(RESULTS / "regroup_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{len(scores):,} group scores; the published grouping reproduces results/scores.csv")


if __name__ == "__main__":
    main()
