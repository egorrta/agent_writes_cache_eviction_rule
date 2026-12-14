# Ablation of the frozen rule (../../frozen/policy.py), not written by the agent: the term for the gap between the last two calls is removed.
def keep_priority(f):
    return f.tokens ** 0.5 / (4.0 + f.age_calls)
