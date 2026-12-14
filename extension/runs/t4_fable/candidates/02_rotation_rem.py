def keep_priority(f):
    # Predict how many service positions remain until this stream's next call.
    # In a closed loop behind one FIFO server a live stream comes back about
    # previous_gap_calls positions after its last call, so the stream that
    # just ran is the farthest from its next use. A stream well past its usual
    # gap is paused or finished and goes first, oldest first.
    a = float(f.age_calls)
    g = float(f.previous_gap_calls)
    if g <= 0.0:
        g = 24.0
    if g > 48.0:
        g = 48.0
    limit = 1.5 * g + 3.0
    if a <= limit:
        remaining = g - a
        if remaining < 0.0:
            remaining = 0.0
        return -remaining
    weight = 8.0 if f.is_subagent else 1.0
    return -100.0 - weight * (a - limit)
