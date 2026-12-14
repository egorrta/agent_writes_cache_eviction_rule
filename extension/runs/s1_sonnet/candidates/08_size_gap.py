def keep_priority(f):
    # 05 plus: aging measured against the stream's own previous gap, so streams
    # that are overdue relative to their rhythm are evicted first.
    scale = (0.25 + f.tokens / 4096.0) ** 0.5
    rhythm = 1.0 + 0.1 * min(f.previous_gap_s, 60.0)
    return -f.age_s / (scale * rhythm)
