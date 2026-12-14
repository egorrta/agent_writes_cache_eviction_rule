def keep_priority(f):
    recent_gap = f.previous_gap_calls if f.calls > 1 else 24.0
    frequency = 1.0 / (6.0 + recent_gap) ** 0.5
    role_weight = 2.0 if f.is_subagent else 1.0
    return role_weight * f.tokens ** 0.5 * frequency / (4.0 + f.age_calls)
