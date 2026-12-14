"""Synthetic regression checks for the split, policy freeze, and paired scoring."""
import hashlib
import json

import pandas as pd
import pytest

import experiment
import workload


def test_partition_is_disjoint_anchored_and_order_invariant(monkeypatch):
    monkeypatch.setattr(workload, "SIZE", 3)
    monkeypatch.setattr(workload, "GROUPS_PER_SPLIT", 2)
    names = [f"root-{i}" for i in range(14)]
    familiar = {names[0], names[4]}
    manifest = workload.partition(set(names), familiar)
    reordered = workload.partition(set(reversed(names)), set(reversed(sorted(familiar))))
    pd.testing.assert_frame_equal(manifest, reordered)
    assert manifest.root_id.is_unique
    assert set(manifest.root_id) == set(names)
    assert familiar <= set(manifest.loc[manifest.split.eq("development"), "root_id"])
    assert manifest.split.value_counts().to_dict() == {"development": 6, "heldout": 6, "unused": 2}
    used = manifest.loc[manifest.split.ne("unused")]
    assert used.groupby("split").group.nunique().to_dict() == {"development": 2, "heldout": 2}
    assert all(slots.tolist() == [0, 1, 2] for _, slots in used.groupby("group").slot)
    with pytest.raises(ValueError, match="root inventory"):
        workload.partition(set(names), {"missing"})


def synthetic_calls(split):
    # Three equal snapshots compete for two slots. On A,B,C,A an oldest-first
    # rule rebuilds A. On A,B,C,B the same rule retains B. The two held-out
    # groups differ in reusable prefix length, so counting wins cannot recover
    # the pooled token difference.
    rows = []
    for g in range(2):
        ending = "B" if split == "heldout" and g == 1 else "A"
        for i, stream in enumerate("ABC" + ending):
            prefix = 0 if i < 3 else (32 if ending == "B" else 64)
            rows.append(dict(split=split, group=f"{split}_{g}", root_id=f"{split}-{g}-{stream}",
                             request_id=f"{split}-{g}-{i}", stream=stream, input_tokens=64,
                             kv_tokens=64, potential_cached_tokens=prefix, arrival_s=i,
                             warm_s=1, cold_s=3, decode_s=1, is_subagent=False))
    return pd.DataFrame(rows)


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    # Give the real commands an isolated study tree. The mock replaces only
    # trace loading and code/hardware fingerprinting. Scores use the real replay.
    monkeypatch.setattr(experiment, "HERE", tmp_path)
    monkeypatch.setattr(experiment, "SIZE", 3)
    for name in ("TRIALS", "FROZEN", "RESULTS"):
        monkeypatch.setattr(experiment, name, tmp_path / name.lower())
    (tmp_path / "candidates").mkdir()
    reads = []

    def inputs(split):
        reads.append(split)
        calls = synthetic_calls(split)
        manifest = calls[["root_id", "split", "group"]].drop_duplicates()
        hardware = dict(kv_budget_tokens=128, kv_GiB=1, preset="synthetic")
        meta = dict(development_roots=6, heldout_roots=6, unused_roots=0)
        return calls, manifest, hardware, meta

    monkeypatch.setattr(experiment, "inputs", inputs)
    monkeypatch.setattr(experiment, "signature", lambda meta, hardware: {"fixture": 1})
    return reads


def submit(tmp_path, filename, expression):
    path = tmp_path / "candidates" / filename
    path.write_text(f"def keep_priority(f):\n    return {expression}\n")
    experiment.record_trial(path)
    return path


def test_score_requires_freeze_before_reading_traces(protocol):
    with pytest.raises(ValueError, match="freeze the development winner"):
        experiment.score()
    assert protocol == []


def test_freeze_uses_development_only_then_scores_paired_calls(tmp_path, protocol):
    submit(tmp_path, "01_lru.py", "-f.age_calls")
    submit(tmp_path, "03_tied_winner.py", "2 * f.age_calls")
    winner = submit(tmp_path, "02_winner.py", "f.age_calls")
    assert protocol == ["development"] * 3
    experiment.freeze()
    experiment.freeze()  # A retry publishes the same frozen choice.
    assert protocol == ["development"] * 3
    lock, _ = experiment.read_frozen()
    assert lock["trials"] == {"01_lru.py": 128, "02_winner.py": 0, "03_tied_winner.py": 0}
    assert lock["candidate"] == winner.name
    assert lock["policy_sha256"] == hashlib.sha256(winner.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="development is closed"):
        experiment.record_trial(winner)
    experiment.score()
    assert protocol == ["development"] * 4 + ["heldout"]
    rows = pd.read_csv(experiment.RESULTS / "scores.csv")
    assert len(rows) == 2 * 2 * 7  # splits × replay groups × policies
    held = rows[rows.split == "heldout"]
    paired = held.pivot(index="group", columns="policy", values="recomputed_tokens")
    assert (paired.lru - paired.agent).tolist() == [64, -32]
    assert paired.agent.sum() == 32
    assert paired.lru.sum() == 64
    result = json.loads((experiment.RESULTS / "run.json").read_text())
    assert result["freeze"] == lock
    assert result["example"]["request_id"] == "heldout-0-3"
    assert result["example"]["agent_prefill_s"] == 1
    assert result["example"]["lru_prefill_s"] == 3
    assert "32 fewer tokens (50.00% fewer)" in (experiment.RESULTS / "FINDINGS.md").read_text()


def test_reject_changed_candidate_and_frozen_source(tmp_path, protocol):
    path = submit(tmp_path, "1_rule.py", "f.age_calls")
    original = path.read_bytes()
    path.write_bytes(original + b"# changed after development\n")
    with pytest.raises(ValueError, match="source differs"):
        experiment.freeze()
    path.write_bytes(original)
    experiment.freeze()
    (experiment.FROZEN / "policy.py").write_bytes(original + b"# changed after freeze\n")
    with pytest.raises(ValueError, match="frozen source hash mismatch"):
        experiment.score()
    assert protocol == ["development"]


def test_changed_scoring_definition_never_opens_the_holdout(tmp_path, protocol, monkeypatch):
    submit(tmp_path, "score.py", "f.age_calls")
    experiment.freeze()
    monkeypatch.setattr(experiment, "scoring_digest", lambda: "changed")
    with pytest.raises(ValueError, match="score definition differs"):
        experiment.score()
    assert protocol == ["development"]
