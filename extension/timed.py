"""Development tool of the time-scored authoring runs.

    python3 timed.py --run-dir RUN try RUN/candidates/NN_name.py

Same replay, sessions, budget of eight submissions and immutability rule as `../experiment.py try`.
The only difference is the score it returns: mean accelerator seconds per call (prefill plus decode)
on the development split, for the candidate, LRU and GreedyDual-Size, and for the candidate per group.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import experiment as ex            # noqa: E402
from workload import inputs        # noqa: E402

MAX_TRIALS = 8


def seconds_per_call(rows, label):
    rows = [r for r in rows if r["policy"] == label]
    return sum(r["prefill_s"] + r["decode_s"] for r in rows) / sum(r["calls"] for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("command", choices=["try"])
    ap.add_argument("source", type=Path)
    a = ap.parse_args()
    run, path = a.run_dir.resolve(), a.source.resolve()
    if path.parent != run / "candidates" or path.suffix != ".py" or not path.is_file():
        raise SystemExit("submit a .py file in the run's candidates/ folder")
    trials = run / "trials"
    trials.mkdir(exist_ok=True)
    dest = trials / (path.stem + ".json")
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if dest.exists():
        record = json.loads(dest.read_text())
        if record["policy_sha256"] != digest:
            raise SystemExit("submission changed after it was scored, use a new candidate name")
    else:
        if len(list(trials.glob("*.json"))) >= MAX_TRIALS:
            raise SystemExit("development evaluation budget exhausted")
        calls, _, hardware, _ = inputs("development")
        rows, _ = ex.evaluate(calls, hardware, {"agent": ex.policy_from(source, path), "lru": "lru", "gds": "gds"})
        totals = {label: round(seconds_per_call(rows, label), 5) for label in ("agent", "lru", "gds")}
        groups = {r["group"]: round((r["prefill_s"] + r["decode_s"]) / r["calls"], 5) for r in rows if r["policy"] == "agent"}
        record = dict(candidate=path.name, policy_sha256=digest, dev_seconds_per_call=totals["agent"],
                      development_seconds_per_call=totals, development_groups_seconds_per_call=groups,
                      dev_recomputed_tokens=sum(r["recomputed_tokens"] for r in rows if r["policy"] == "agent"))
        dest.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "dev_recomputed_tokens"}, indent=2))


if __name__ == "__main__":
    main()
