def keep_priority(f):
    # Least-recently-used, except that a delegated agent which has been silent
    # for much longer than its own previous gap is treated as finished and
    # ages four times faster from that point on.
    a = float(f.age_calls)
    if f.is_subagent:
        g = float(f.previous_gap_calls)
        limit = 2.0 * g + 6.0 if g > 0.0 else 16.0
        if a > limit:
            return -(limit + 4.0 * (a - limit))
    return -a
