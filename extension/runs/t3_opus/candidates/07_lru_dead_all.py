def keep_priority(f):
    # 04 (LRU + delegated agents past 1.5x their gap age faster) extended to
    # main streams with a more tolerant threshold (2x their gap): a main agent
    # far past its usual gap has often finished its session (or is a one-shot
    # call) and never returns. Fresh streams keep plain LRU protection.
    age = float(f.age_calls)
    gap = float(f.previous_gap_calls)
    if gap <= 0.0:
        gap = 24.0
    overdue = age / gap
    start = 1.5 if f.is_subagent else 2.0
    eff_age = age
    if overdue > start:
        eff_age = age * (1.0 + (overdue - start))
    return -eff_age
