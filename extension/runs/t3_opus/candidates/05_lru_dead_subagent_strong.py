def keep_priority(f):
    # As 04 (LRU base, finished delegated agents age faster), but the penalty
    # starts as soon as a delegated agent is past its own gap and grows twice
    # as steeply, so likely-finished subagents leave before live streams.
    age = float(f.age_calls)
    eff_age = age
    if f.is_subagent:
        gap = float(f.previous_gap_calls)
        if gap <= 0.0:
            gap = 24.0
        overdue = age / gap
        if overdue > 1.0:
            eff_age = age * (1.0 + 2.0 * (overdue - 1.0))
    return -eff_age
