def keep_priority(f):
    # LRU base (strongest baseline so far). Only change: a delegated agent
    # that is well past its own usual inter-call gap has probably finished and
    # will never return, so age it faster than LRU would.
    age = float(f.age_calls)
    eff_age = age
    if f.is_subagent:
        gap = float(f.previous_gap_calls)
        if gap <= 0.0:
            gap = 24.0
        overdue = age / gap
        if overdue > 1.5:
            eff_age = age * (1.0 + (overdue - 1.5))
    return -eff_age
