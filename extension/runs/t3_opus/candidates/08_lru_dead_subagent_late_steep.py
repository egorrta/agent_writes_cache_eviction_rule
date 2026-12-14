def keep_priority(f):
    # 04 retuned: the dead-subagent ageing starts later (2x own gap instead of
    # 1.5x) so live subagents in a slightly long tool call are left alone, but
    # grows twice as steeply so clearly finished subagents leave sooner.
    # Main streams stay plain LRU.
    age = float(f.age_calls)
    eff_age = age
    if f.is_subagent:
        gap = float(f.previous_gap_calls)
        if gap <= 0.0:
            gap = 24.0
        overdue = age / gap
        if overdue > 2.0:
            eff_age = age * (1.0 + 2.0 * (overdue - 2.0))
    return -eff_age
