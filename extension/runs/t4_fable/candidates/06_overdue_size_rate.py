def keep_priority(f):
    # Plain recency while a stream is inside its own rhythm. Past that point
    # the age grows at a rate inversely proportional to the footprint, so a
    # paused large stream is kept longer than a paused small one, and a
    # delegated agent well past its rhythm ages four times faster again.
    a = float(f.age_calls)
    g = float(f.previous_gap_calls)
    if g > 32.0:
        g = 32.0
    pivot = g + 2.0 if g > 0.0 else 6.0
    if a <= pivot:
        return -a
    rate = 64000.0 / float(f.tokens)
    if rate < 0.2:
        rate = 0.2
    if rate > 4.0:
        rate = 4.0
    extra = a - pivot
    if f.is_subagent:
        limit = 2.0 * g + 6.0 if g > 0.0 else 16.0
        if a > limit:
            extra = extra + 3.0 * (a - limit)
    return -(pivot + rate * extra)
