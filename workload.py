"""The calls of the experiment: 384 coding-agent sessions, split into development and held-out groups.

`data/calls.csv.gz` has one row per model call, with the chip time of the call already attached
(see data/README.md for the columns and timing/ for how the times were computed).
`data/sessions.csv` says which split and group every session belongs to.

A session (a "root") is one recorded run of a coding agent: its main stream plus the streams of
the sub-agents it started. A session is never divided between splits.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIZE = 24                 # sessions that share one chip
GROUPS_PER_SPLIT = 8      # 8 x 24 = 192 sessions per split
SALT = "agentx-eviction-policy-v1"


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def ordered(roots, purpose):
    def key(root):
        return hashlib.sha256(f"{SALT}/{purpose}/{root}".encode()).digest()

    return sorted(roots, key=key)


def partition(roots, familiar):
    """Put the sessions in `familiar` in development, then assign the others by salted hash.

    `familiar` are sessions that earlier analyses of this trace had already looked at one by one.
    Keeping them in development means the held-out sessions were never inspected before the test.
    """
    n = GROUPS_PER_SPLIT * SIZE
    if not familiar <= roots or len(familiar) > n or len(roots) < 2 * n:
        raise ValueError("root inventory cannot support the declared experiment")
    rest = ordered(roots - familiar, "split")
    take = n - len(familiar)
    development = list(familiar) + rest[:take]
    heldout = rest[take:take + n]
    rows = []
    for split, cohort in (("development", development), ("heldout", heldout)):
        for pos, root in enumerate(ordered(cohort, split)):
            rows.append((root, split, f"{split}_{pos // SIZE + 1:02d}", pos % SIZE))
    rows.extend((root, "unused", "unused", -1) for root in rest[take + n:])
    return pd.DataFrame(rows, columns=["root_id", "split", "group", "slot"])


def manifest():
    """The split of all 393 sessions, rebuilt from the session list and checked against the file."""
    sessions = pd.read_csv(DATA / "sessions.csv")
    rebuilt = partition(set(sessions.root_id), set(sessions.root_id[sessions.anchored_in_development]))
    recorded = sessions[["root_id", "split", "group", "slot"]]
    pd.testing.assert_frame_equal(rebuilt, recorded)
    return rebuilt


def inputs(split):
    """Calls of one split in replay order, the split manifest, the chip, and what identifies them."""
    table = manifest()
    selected = table[table.split == split]
    if selected.empty:
        raise ValueError(f"unknown split {split!r}")
    # round_trip parsing returns exactly the seconds that were written
    calls = pd.read_csv(DATA / "calls.csv.gz", float_precision="round_trip")
    calls = calls[calls.split == split].copy()
    if set(calls.root_id) != set(selected.root_id) or not calls.request_id.is_unique or calls.is_subagent.dtype != bool:
        raise ValueError("data/calls.csv.gz does not match data/sessions.csv")
    calls = calls.sort_values(["group", "arrival_s", "slot", "trace_row"])
    hardware = json.loads((DATA / "chip.json").read_text())
    meta = dict(calls_sha256=sha256_file(DATA / "calls.csv.gz"),
                manifest_sha256=hashlib.sha256(table.to_csv(index=False).encode()).hexdigest(),
                split_salt=SALT,
                development_roots=int((table.split == "development").sum()),
                heldout_roots=int((table.split == "heldout").sum()),
                unused_roots=int((table.split == "unused").sum()))
    return calls, table, hardware, meta
