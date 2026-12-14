def keep_priority(f):
    # 04 (LRU + mild dead-subagent ageing) plus a Belady-style credit for
    # streams that are not yet due: while age < previous gap, the effective
    # age is the smaller of the LRU age and the predicted positions left, so a
    # stream about to return is kept like a fresh one. Fresh streams keep their
    # LRU protection (unlike 03, a big previous gap is never a penalty).
    age = float(f.age_calls)
    gap = float(f.previous_gap_calls)
    eff_age = age
    if gap > 0.0 and age < gap:
        eff_age = min(age, gap - age)
    if f.is_subagent:
        g = gap if gap > 0.0 else 24.0
        overdue = age / g
        if overdue > 1.5:
            eff_age = age * (1.0 + (overdue - 1.5))
    return -eff_age
