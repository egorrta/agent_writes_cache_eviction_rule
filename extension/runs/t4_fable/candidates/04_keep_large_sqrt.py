def keep_priority(f):
    # Candidate 03 plus a size term. When the cache is only slightly too
    # small, covering the shortfall with one large stream throws away far more
    # tokens than needed, so larger residents age more slowly.
    a = float(f.age_calls)
    if f.is_subagent:
        g = float(f.previous_gap_calls)
        limit = 2.0 * g + 6.0 if g > 0.0 else 16.0
        if a > limit:
            a = limit + 4.0 * (a - limit)
    size = float(f.tokens) / 32000.0
    if size < 1.0:
        size = 1.0
    return -(a + 2.0) / size ** 0.5
