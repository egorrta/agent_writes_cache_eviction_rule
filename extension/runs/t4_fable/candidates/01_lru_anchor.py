def keep_priority(f):
    # Anchor: plain least-recently-used. Older residents get lower scores.
    return -float(f["age_calls"])
