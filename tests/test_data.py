"""The shipped data and records are the ones the published numbers were computed from."""
import hashlib
import json

import pandas as pd

import experiment
import workload


def test_split_is_rebuilt_from_the_session_list():
    table = workload.manifest()                      # raises if it differs from data/sessions.csv
    assert table.split.value_counts().to_dict() == {"development": 192, "heldout": 192, "unused": 9}
    recorded = json.loads((workload.HERE / "frozen" / "freeze.json").read_text())["protocol"]
    assert hashlib.sha256(table.to_csv(index=False).encode()).hexdigest() == recorded["manifest_sha256"]


def test_calls_match_the_split_and_the_chip():
    sessions = pd.read_csv(workload.DATA / "sessions.csv")
    for split, calls_expected in (("development", 57_712), ("heldout", 39_804)):
        calls, _, hardware, _ = workload.inputs(split)
        assert len(calls) == calls_expected and calls.root_id.nunique() == 192
        assert calls.groupby("group").root_id.nunique().eq(workload.SIZE).all()
        expected = sessions[sessions.split == split].set_index("root_id").calls
        assert calls.groupby("root_id").size().sort_index().equals(expected.sort_index())
        assert (calls.kv_tokens <= hardware["kv_budget_tokens"]).all()
        assert (calls.potential_cached_tokens <= calls.input_tokens).all()
        # a warm call is never meaningfully slower than a cold one (with a tiny reusable prefix the
        # 8,192-token pieces fall differently, which costs up to 0.2 %)
        assert (calls.warm_s <= calls.cold_s * 1.002).all()


def test_recorded_run_names_this_replay_and_this_rule():
    lock, _ = experiment.read_frozen()               # raises if frozen/policy.py was changed
    assert lock["candidate"] == "04_recent_frequency.py"
    assert lock["protocol"]["replay_sha256"] == workload.sha256_file(workload.HERE / "replay.py")
    assert lock["scoring_sha256"] == experiment.scoring_digest()
    chip = json.loads((workload.DATA / "chip.json").read_text())
    assert lock["protocol"]["hardware"] == chip
