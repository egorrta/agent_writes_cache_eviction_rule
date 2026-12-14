"""Develop, freeze and score an agent-written cache eviction rule.

    python3 experiment.py verify     replay the eight recorded submissions on the development sessions
    python3 experiment.py freeze     pick the submission with the lowest development score
    python3 experiment.py score      replay the frozen rule and six known rules on the held-out sessions

    python3 experiment.py --run-dir my_run try my_run/candidates/01_rule.py     a new authoring run

The author of a rule only ever calls `try`, which reads the development sessions. `score` refuses to
run before a rule is frozen, and checks that the frozen source, the split, the chip, the replay and
the scoring code are the ones the rule was developed against.
"""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from workload import HERE, SIZE, inputs, sha256_file
from replay import POLICIES, replay

TRIALS = HERE / "trials"
FROZEN = HERE / "frozen"
RESULTS = HERE / "results"
MAX_TRIALS = 8


def payload(obj):
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


@contextmanager
def ledger_lock():
    """Coordinate immutable submissions and freeze across concurrent CLI processes."""
    TRIALS.mkdir(exist_ok=True)
    fd = os.open(TRIALS, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def policy_from(source, label):
    # This study runs trusted, inspectable local submissions from the named author.
    scope = {"__name__": "eviction_policy"}
    exec(compile(source, str(label), "exec"), scope)
    fn = scope.get("keep_priority")
    if not callable(fn):
        raise ValueError(f"{label} must define keep_priority(f)")
    return fn


def evaluate(calls, hardware, policies, collect_examples=False):
    scores, examples = [], []
    for group, q in calls.groupby("group", sort=True):
        if q.root_id.nunique() != SIZE:
            raise ValueError(f"{group} needs {SIZE} complete roots")
        prefix = q.potential_cached_tokens.to_numpy()
        common = dict(stream=q.stream.to_numpy(), arrival_s=q.arrival_s.to_numpy(),
                      kv_tokens=q.kv_tokens.to_numpy(), cacheable=prefix,
                      warm_s=q.warm_s.to_numpy(), cold_s=q.cold_s.to_numpy(),
                      decode_s=q.decode_s.to_numpy(), is_subagent=q.is_subagent.to_numpy(),
                      budget_tokens=hardware["kv_budget_tokens"])
        matched = {}
        for label, rule in policies.items():
            run = replay(**common, policy=rule)
            lost = prefix - run["hit_tokens"]
            peak = int(run["resident_tokens"].max())
            if (lost < 0).any() or peak > hardware["kv_budget_tokens"]:
                raise ValueError("impossible replay occupancy or token hit count")
            scores.append(dict(split=q.split.iat[0], group=group, policy=label, roots=SIZE,
                               calls=len(q), input_tokens=int(q.input_tokens.sum()),
                               cacheable_tokens=int(prefix.sum()), recomputed_tokens=int(lost.sum()),
                               prefill_s=float(run["prefill_s"].sum()), decode_s=float(q.decode_s.sum()),
                               miss_calls=int(np.count_nonzero(lost)), evictions=int(run["evictions"].sum()),
                               expirations=int(run["expirations"].sum()), peak_kv_tokens=peak))
            if collect_examples and label in ("agent", "lru"):
                matched[label] = run
        if matched:
            agent, lru = matched["agent"], matched["lru"]
            for i in np.flatnonzero(agent["hit_tokens"] != lru["hit_tokens"]):
                examples.append(dict(group=group, request_id=q.request_id.iat[i],
                                     input_tokens=int(q.input_tokens.iat[i]), cacheable_tokens=int(prefix[i]),
                                     agent_hit_tokens=int(agent["hit_tokens"][i]), lru_hit_tokens=int(lru["hit_tokens"][i]),
                                     agent_prefill_s=float(agent["prefill_s"][i]), lru_prefill_s=float(lru["prefill_s"][i])))
    return scores, examples


def representative(examples):
    """A median-sized absolute prefill difference among all calls with different hits."""
    if not examples:
        return None
    diffs = np.array([abs(e["agent_prefill_s"] - e["lru_prefill_s"]) for e in examples])
    return examples[int(np.argmin(abs(diffs - np.median(diffs))))]


def signature(meta, hardware):
    """What a score depends on besides the rule: the calls, the split, the chip and the replay."""
    return dict(calls_sha256=meta["calls_sha256"], manifest_sha256=meta["manifest_sha256"],
                hardware=hardware, replay_sha256=sha256_file(inspect.getfile(replay)))


def same_protocol(recorded, current):
    """Every field that both signatures have must agree.

    The records of the published run (trials/, frozen/) were written in the working tree the
    experiment was first run in. Their signature names the split, the chip and the replay, which
    are compared here, and also files of that tree that this repository does not contain (the raw
    trace, the simulator checkout, the timing code); those fields are kept as recorded.
    """
    shared = [key for key in current if key in recorded]
    return bool(shared) and all(recorded[key] == current[key] for key in shared)


def submission(path, calls, hardware, protocol):
    source = path.read_bytes()
    rule = policy_from(source, path)
    rows, _ = evaluate(calls, hardware, {"agent": rule, "lru": "lru", "gds": "gds"})
    totals = {label: sum(r["recomputed_tokens"] for r in rows if r["policy"] == label)
              for label in ("agent", "lru", "gds")}
    by_group = {r["group"]: r["recomputed_tokens"] for r in rows if r["policy"] == "agent"}
    return dict(candidate=path.name, policy_sha256=hashlib.sha256(source).hexdigest(),
                dev_recomputed_tokens=totals["agent"], development_totals=totals,
                development_groups=by_group, protocol=protocol)


def record_trial(path):
    path = path.resolve()
    if path.parent != TRIALS.parent / "candidates" or path.suffix != ".py" or not path.is_file():
        raise ValueError("submit a .py file in candidates/")
    with ledger_lock():
        if FROZEN.exists():
            raise ValueError("development is closed for this frozen experiment")
        dest = TRIALS / (path.stem + ".json")
        if dest.exists():
            record = json.loads(dest.read_text())
            if record["policy_sha256"] != sha256_file(path):
                raise ValueError("submission changed after it was scored, use a new candidate name")
        else:
            if len(list(TRIALS.glob("*.json"))) >= MAX_TRIALS:
                raise ValueError("development evaluation budget exhausted")
            calls, _, hardware, meta = inputs("development")
            record = submission(path, calls, hardware, signature(meta, hardware))
            with tempfile.TemporaryDirectory(dir=TRIALS) as tmp:
                staged = Path(tmp) / dest.name
                staged.write_text(payload(record))
                staged.replace(dest)
    print(payload({k: v for k, v in record.items() if k != "protocol"}), end="")


def trial_records():
    records = [json.loads(p.read_text()) for p in sorted(TRIALS.glob("*.json"))]
    if not 1 <= len(records) <= MAX_TRIALS:
        raise ValueError("expected one to eight development submissions")
    if len({r["candidate"] for r in records}) != len(records):
        raise ValueError("duplicate candidate in the trial records")
    for r in records:
        if r["protocol"] != records[0]["protocol"] or sha256_file(TRIALS.parent / "candidates" / r["candidate"]) != r["policy_sha256"]:
            raise ValueError(f"protocol or source differs for {r['candidate']}")
    return records


def verify_trials():
    records = trial_records()
    calls, _, hw, meta = inputs("development")
    for r in records:
        rebuilt = submission(TRIALS.parent / "candidates" / r["candidate"], calls, hw, signature(meta, hw))
        scores_agree = all(rebuilt[key] == r[key] for key in rebuilt if key != "protocol")
        if not scores_agree or not same_protocol(r["protocol"], rebuilt["protocol"]):
            raise ValueError(f"development score did not reproduce for {r['candidate']}")
        print(f"{r['candidate']}: {r['dev_recomputed_tokens']:,} recomputed tokens, reproduced")
    print(f"Verified {len(records)} development submissions.")


def freeze():
    with ledger_lock():
        freeze_locked()


def scoring_digest():
    source = "\n".join(inspect.getsource(fn) for fn in (policy_from, evaluate, representative, submission))
    return hashlib.sha256(source.encode()).hexdigest()


def freeze_locked():
    records = trial_records()
    winner = min(records, key=lambda r: (r["dev_recomputed_tokens"], r["candidate"]))
    lock = dict(candidate=winner["candidate"], policy_sha256=winner["policy_sha256"],
                dev_recomputed_tokens=winner["dev_recomputed_tokens"], protocol=winner["protocol"],
                scoring_sha256=scoring_digest(), trials={r["candidate"]: r["dev_recomputed_tokens"] for r in records})
    if FROZEN.exists():
        if read_frozen()[0] != lock:
            raise ValueError("existing freeze differs from the development record")
    else:
        # Publish both immutable inputs together, after writing them completely.
        with tempfile.TemporaryDirectory(dir=FROZEN.parent) as tmp:
            ready = Path(tmp) / "frozen"
            ready.mkdir()
            (ready / "freeze.json").write_text(payload(lock))
            source = (TRIALS.parent / "candidates" / winner["candidate"]).read_bytes()
            if hashlib.sha256(source).hexdigest() != lock["policy_sha256"]:
                raise ValueError("source changed during freeze")
            (ready / "policy.py").write_bytes(source)
            ready.rename(FROZEN)
    print(f"Frozen {lock['candidate']} at {lock['policy_sha256']}.")


def read_frozen():
    if not FROZEN.is_dir():
        raise ValueError("freeze the development winner before scoring held-out sessions")
    lock = json.loads((FROZEN / "freeze.json").read_text())
    path = FROZEN / "policy.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != lock["policy_sha256"]:
        raise ValueError("frozen source hash mismatch")
    return lock, policy_from(source, path)


def score():
    lock, policy = read_frozen()
    if scoring_digest() != lock["scoring_sha256"]:
        raise ValueError("score definition differs from the frozen experiment")
    policies = {"agent": policy, **{name: name for name in POLICIES}}
    rows = []
    for split in ("development", "heldout"):
        calls, manifest, hardware, meta = inputs(split)
        if not same_protocol(lock["protocol"], signature(meta, hardware)):
            raise ValueError("the evaluation protocol differs from the frozen development protocol")
        scores, examples = evaluate(calls, hardware, policies, collect_examples=(split == "heldout"))
        if split == "development":
            reproduced = sum(r["recomputed_tokens"] for r in scores if r["policy"] == "agent")
            if reproduced != lock["dev_recomputed_tokens"]:
                raise ValueError("frozen policy did not reproduce its development score")
        rows.extend(scores)
    meta.update(freeze=lock, hardware=hardware, example=representative(examples))
    from report_results import write_report
    with tempfile.TemporaryDirectory(dir=RESULTS.parent) as tmp:
        out = Path(tmp)
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        (out / "run.json").write_text(payload(meta))
        write_report(out)
        RESULTS.mkdir(exist_ok=True)
        for p in out.iterdir():
            p.replace(RESULTS / p.name)
    print(f"Scored {meta['heldout_roots']} held-out sessions. See {RESULTS / 'FINDINGS.md'}.")


def main():
    global TRIALS, FROZEN, RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE,
                        help="experiment directory containing candidates/, trials/, frozen/, and results/")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("try", help="score one candidate on development only").add_argument("source", type=Path)
    sub.add_parser("verify", help="replay every recorded development submission")
    sub.add_parser("freeze", help="freeze the lowest development score")
    sub.add_parser("score", help="replay the frozen program and fixed comparators")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    TRIALS, FROZEN, RESULTS = (run_dir / name for name in ("trials", "frozen", "results"))
    if args.command == "try":
        record_trial(args.source)
    else:
        {"verify": verify_trials, "freeze": freeze, "score": score}[args.command]()


if __name__ == "__main__":
    main()
