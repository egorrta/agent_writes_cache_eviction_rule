def keep_priority(f):
    # As 02, but streams that are not yet due (age < previous gap) are expected back in
    # about (gap - age) positions instead of (gap + age).
    def g(name):
        return f[name] if isinstance(f, dict) else getattr(f, name)

    tokens = max(float(g("tokens")), 64.0)
    a = max(float(g("age_calls")), 0.0)
    n = float(g("calls"))
    gap = float(g("previous_gap_calls"))
    reuse = float(g("reuse_fraction"))
    sub = 1.0 if g("is_subagent") else 0.0

    if n <= 1.0:
        reuse = max(reuse, 0.75)
    reuse = 0.1 + 0.9 * min(max(reuse, 0.0), 1.0)

    cost = reuse * (1.0 + tokens / 32768.0)

    has_gap = gap > 0.0
    scale = max(gap if has_gap else 20.0, 1.0)

    surv = 1.0 / ((1.0 + max(a - scale, 0.0) / scale) ** 2) if has_gap else 1.0 / ((1.0 + a / scale) ** 2)
    p_end = 0.12 if sub > 0.5 else 0.03
    p_alive = (1.0 - p_end) * surv / ((1.0 - p_end) * surv + p_end)

    if has_gap:
        if a <= scale:
            wait = (scale - a) + 0.25 * scale + 1.0
        else:
            wait = 2.0 * (a - scale) + 0.25 * scale + 1.0
    else:
        wait = scale + a + 1.0

    return p_alive * cost / wait
