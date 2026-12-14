# Ablation of the frozen rule (../../frozen/policy.py), not written by the agent: the size term is removed.
def keep_priority(f):
    recent_gap = f.previous_gap_calls if f.calls > 1 else 24.0
    frequency = 1.0 / (6.0 + recent_gap) ** 0.5
    return frequency / (4.0 + f.age_calls)
