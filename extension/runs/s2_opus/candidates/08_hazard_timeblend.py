import math


def keep_priority(f):
    # 06, with the overdue ratio taken as the geometric mean of the call-position ratio and
    # the wall-clock ratio against the stream's previous gap.
    def g(name):
        return f[name] if isinstance(f, dict) else getattr(f, name)

    tokens = max(float(g("tokens")), 64.0)
    a = max(float(g("age_calls")), 0.0)
    a_s = max(float(g("age_s")), 0.0)
    n = float(g("calls"))
    gap = float(g("previous_gap_calls"))
    gap_s = float(g("previous_gap_s"))
    reuse = float(g("reuse_fraction"))
    sub = 1.0 if g("is_subagent") else 0.0

    if n <= 1.0:
        reuse = max(reuse, 0.75)
    reuse = 0.1 + 0.9 * min(max(reuse, 0.0), 1.0)

    cost = reuse * (1.0 + tokens / 8192.0)

    scale = gap if gap > 0.0 else 20.0
    scale = max(scale, 1.0)

    ratio = a / scale
    if gap > 0.0 and gap_s > 0.0:
        ratio_s = a_s / max(gap_s, 2.0)
        ratio = math.sqrt(ratio * ratio_s)

    surv = 1.0 / ((1.0 + ratio) ** 2)
    p_end = 0.25 if sub > 0.5 else 0.01
    p_alive = (1.0 - p_end) * surv / ((1.0 - p_end) * surv + p_end)
    wait = scale + a + 1.0

    return p_alive * cost / wait
