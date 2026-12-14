# Author notes (t3_opus)

Objective: minimize reusable input tokens recomputed across 8 dev groups (24 coding-agent sessions each).
Score = keep priority; lowest evicted first, ties by oldest access.

## 01_lru
Baseline to calibrate the score scale: score = -age_calls (pure LRU by global position).
Crashed: the replay passes a `PolicyFeatures` object, not a dict (`f["age_calls"]` -> TypeError).
No score. Not edited afterwards (each source saved once). Later candidates use attribute access.
The command output also reports built-in baselines, so a separate LRU run is unnecessary.

## 02_predicted_return -> 889,904,320 (LRU 845,520,704; GDS 901,922,432)
Idea: keep density = reuse_fraction / expected positions until next call, with expected
remaining = max(prev_gap - age, 0.5*age, 1); first-call gap defaulted to 24.
Result: worse than LRU by ~5%. Groups 04/06/08 dominate (~230M each vs ~30-48M).
Suspected causes: (a) reuse_fraction describes the *last* call; first calls have ~0 so fresh
streams were evicted first although their next call reuses everything; (b) the 0.5*age floor
kicks in before the stream is due, making about-to-return streams look far away.

## 03_gap_belady -> 861,891,584
Change: dropped reuse_fraction; remaining = gap - age + 1 while not due, 1 + 2*(age - gap) once
overdue. Improved 28M over 02 (rf weighting and floor were harmful) but still 16M worse than LRU.
Interpretation: previous gap is a poor predictor of the next gap (bimodal: a main agent that just
waited on a subagent has a huge previous gap but a short next one, and gets evicted at once
under this rule although it has the largest context). Workload looks LRU-friendly (heavy-tailed
tool times + streams that die). Switch to LRU as the base and add targeted changes.

## 04_lru_dead_subagent
LRU base; only delegated agents well past 1.5x their own gap age faster (likely finished,
never return). Isolates the dead-stream effect.
Result: 841,550,336 -> first candidate below LRU (-3.97M, ~0.5%). Versus 03 it is better in 7 of 8
groups; 03 was better only in group 06 (218.7M vs 226.5M), which hints that group has a more
cyclic pattern where "about to return" information helps.

## 05_lru_dead_subagent_strong
Same structure as 04, stronger subagent penalty: starts at overdue > 1.0 and slope 2 instead of
1.5 / slope 1. Tests whether the dead-subagent direction keeps paying when pushed harder.
Result: 844,068,416 -> worse than 04 by 2.5M, worse in 7 of 8 groups (only 06 slightly better).
Pushing harder evicts live subagents that are in a long tool call. Keep 04's milder setting.

## 06_lru_due_credit
04 plus the part of 03 that seemed to help group 06: while age < previous gap, effective age =
min(age, gap - age), i.e. a stream predicted to return soon is protected like a fresh one. Unlike
03, a large previous gap never lowers a fresh stream's priority (LRU protection stays), which was
the suspected failure in 03. First calls (gap 0) stay plain LRU.
Result: 842,056,704 -> 0.5M worse than 04; group-level changes are mixed and small (noise level),
and group 06 did not move toward 03 (227.5M). So the due-soon credit is not what helped 03 in 06.

Re-reading 03 vs 04 by group: 03 is worse by a nearly constant 3-5M in every group except 06,
regardless of group size, which fits a per-session structural cost (mains returning from a long
subagent wait evicted immediately). In 06, 03 is 7.8M better, so its other difference - an
overdue penalty for *all* streams, including main agents and first-call mains - likely helps where
many sessions/one-shot streams finish. 05 showed subagent-only aggressiveness barely moves 06.

## 07_lru_dead_all
04's overdue ageing applied to main streams as well, with a more tolerant start (2x own gap vs
1.5x for subagents) because a main far past its gap may just be waiting on a subagent.
First-call streams use a default gap of 24 positions.
Result: 853,781,824 -> worse than LRU and 04 (+12.2M vs 04); group 06 also worse (228.3M). Main
agents far past their gap are mostly waiting on subagents and do return with large contexts, so
ageing them is costly. The 03 gain in group 06 is therefore not from dead-main detection; the
remaining 03 behaviour is MRU-like eviction of fresh streams with a large previous gap, which costs
3-5M in every other group, so it is not worth chasing for held-out groups.

## 08_lru_dead_subagent_late_steep (last submission)
Retune 04 along the only lever that has paid. Strength vs score so far (multiplier at 3x overdue):
LRU 1.0 -> 845.5M, 04 2.5 -> 841.6M, 05 5.0 -> 844.1M; 05 was worse in 6 of 8 groups, most likely
because its start at 1.0x hits live subagents with jittery gaps. 08 starts later (2.0x) but with
slope 2, so it is gentler than 04 near the threshold and harsher on clearly finished subagents
(3x at 3x overdue, 5x at 4x, 9x at 6x).
Result: 840,794,432 -> best of the run, 0.76M below 04 and 4.73M (0.56%) below LRU. Versus 04 it is
better in 01, 02, 04, 05, 06, equal in 07, and slightly worse in 03 and 08.

## Summary
| candidate | dev recomputed tokens | vs LRU |
|---|---|---|
| 01_lru | crashed (dict access) | - |
| 02_predicted_return | 889,904,320 | +44.4M |
| 03_gap_belady | 861,891,584 | +16.4M |
| 04_lru_dead_subagent | 841,550,336 | -4.0M |
| 05_lru_dead_subagent_strong | 844,068,416 | -1.5M |
| 06_lru_due_credit | 842,056,704 | -3.5M |
| 07_lru_dead_all | 853,781,824 | +8.3M |
| 08_lru_dead_subagent_late_steep | 840,794,432 | -4.7M |

Best: 08_lru_dead_subagent_late_steep.py. Lessons: LRU is a strong base for this workload;
reuse_fraction and previous-gap Belady predictions hurt; main agents far past their gap should be
kept (they are usually waiting on a subagent); the only robust gain is ageing delegated agents
that are well past their own gap. The margin over LRU is small (~0.6%), so held-out gains may be
small or noisy. All eight submission slots used (01 counted conservatively).
