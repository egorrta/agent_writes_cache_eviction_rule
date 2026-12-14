def keep_priority(f):
    # Pure recency: recently used streams are kept.
    return -float(f.age_s)
