def keep_priority(f):
    # Candidate 04 with the size term limited to streams that are still inside
    # their own rhythm (age no more than about twice the previous gap). A
    # stream past that point is treated as paused and falls back to plain
    # recency, and a delegated agent past it ages four times faster.
    a = float(f.age_calls)
    g = float(f.previous_gap_calls)
    if g > 32.0:
        g = 32.0
    limit = 2.0 * g + 6.0 if g > 0.0 else 16.0
    if a <= limit:
        size = float(f.tokens) / 32000.0
        if size < 1.0:
            size = 1.0
        return -(a + 2.0) / size ** 0.5
    if f.is_subagent:
        a = limit + 4.0 * (a - limit)
    return -(a + 2.0)
