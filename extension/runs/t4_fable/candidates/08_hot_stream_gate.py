import math


def keep_priority(f):
    # Candidate 04 with the size protection inside a stream's own rhythm made
    # conditional. Only a stream with a long call history that is in a tight
    # loop keeps the full protection there. A young stream, or one whose last
    # call came after a long gap, falls back to plain recency inside its
    # rhythm. Past the rhythm every stream ages as in candidate 04: at a rate
    # divided by the square root of its size, four times faster for a
    # delegated agent.
    a = float(f.age_calls)
    g = float(f.previous_gap_calls)
    calls = float(f.calls)
    size = float(f.tokens) / 32000.0
    if size < 1.0:
        size = 1.0
    if f.is_subagent:
        limit = 2.0 * g + 6.0 if g > 0.0 else 16.0
    else:
        limit = 2.0 * min(g, 32.0) + 6.0 if g > 0.0 else 16.0
    history = calls / (calls + 150.0)
    tight = (36.0 - g) / 24.0
    if tight < 0.0:
        tight = 0.0
    if tight > 1.0:
        tight = 1.0
    inner = size ** (0.5 * history * tight)
    if a <= limit:
        return -(a + 2.0) / inner
    over = a - limit
    if f.is_subagent:
        over = 4.0 * over
    return -((limit + 2.0) / inner + over / math.sqrt(size))
