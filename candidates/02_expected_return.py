def keep_priority(f):
    typical_gap = 24.0
    if f.previous_gap_calls > 0:
        typical_gap = 0.75 * f.previous_gap_calls + 0.25 * typical_gap
    early = max(0.0, typical_gap - f.age_calls)
    overdue = max(0.0, f.age_calls - 1.3 * typical_gap)
    return -(early + 2.0 * overdue + 0.15 * typical_gap)
