import math


def keep_priority(f):
    # Candidate 04 inside a stream's own rhythm. Past it, the handling depends
    # on the stream type. A delegated agent that has gone quiet is most likely
    # finished, so it ages six times faster and gets no size protection. A
    # main stream that has gone quiet is waiting and will come back, so a
    # large one ages more slowly than in candidate 04.
    a = float(f.age_calls)
    g = float(f.previous_gap_calls)
    size = float(f.tokens) / 32000.0
    if size < 1.0:
        size = 1.0
    root = math.sqrt(size)
    if f.is_subagent:
        limit = 2.0 * g + 6.0 if g > 0.0 else 16.0
        if a <= limit:
            return -(a + 2.0) / root
        return -((limit + 2.0) / root + 6.0 * (a - limit))
    limit = 2.0 * min(g, 32.0) + 6.0 if g > 0.0 else 16.0
    if a <= limit:
        return -(a + 2.0) / root
    return -((limit + 2.0) / root + (a - limit) / min(size, 12.0) ** 0.75)
