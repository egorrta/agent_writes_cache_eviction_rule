# Author notes (s2_opus)

Objective: minimise mean simulated accelerator seconds per call over eight development groups.
The replay evicts the lowest `keep_priority` first (ties by oldest access).

Working model: keeping a resident is worth roughly
`P(stream comes back) * recompute cost saved / (tokens held * time until it comes back)`.
Recompute cost is the reusable prefix, and prefill per token grows with context length (attention),
so cost per held token is about `reuse * (1 + tokens / T0)`.

## 01_lru.py
Baseline: `-age_calls`. Used to calibrate the replay. The tool also prints its own
LRU (9.39835) and GDS (9.26167) references. Mine matches LRU exactly.
Dev: 9.39835. Groups 04 and 08 are by far the costliest (12.5, 13.3), so memory pressure
is concentrated there.

## 02_hazard_density.py
First full model. `p_alive * reuse * (1 + tokens/32768) / (gap + age + 1)` where the gap
distribution is treated as heavy-tailed (Lomax shape 2, scale = previous_gap_calls, prior 20 for
first calls), so mean residual wait is `gap + age`; `p_alive` folds in a per-call end-of-stream
probability (0.03 main, 0.12 subagent) that grows as the stream becomes overdue.
First calls get a reuse prior of 0.75, all reuse floored at 0.1.
Dev: 9.28057. Beats LRU (9.398), slightly behind GDS (9.262). Gains mostly in groups 06 and 08.
Next question: is the lever size/cost weighting (GDS-like) or the gap/hazard term? 03 drops the
hazard term and strengthens the size weight to isolate it.

## 03_density_recency.py
`reuse * (1 + tokens/8192) / (age_calls + 1)`, no gap/hazard/subagent terms.
Dev: 9.30494, worse than 02. Group 08 lost most (13.08 vs 12.98), while groups 01, 03, 05
improved slightly. So the gap-aware term carries the 08 gain; the heavier size weight may help a
little elsewhere. Keep the gap term.
Next: 02's Lomax residual `gap + age` grows with age even before the stream is due. Agent loops
under FIFO are fairly regular (tool time plus queue wait), so a stream with `age < gap` is
probably about to return. 04 tests a "due-time" residual `max(gap - age, 0)` before the stream is
due, with the overdue penalty after.

## 04_due_time.py
Same as 02 except: when `age <= gap` the residual wait is `(gap - age) + 0.25*gap + 1` (falls as
the stream approaches its due time); when overdue it is `2*(age - gap) + ...` and the survival
term only starts decaying after the due time.
Dev: 9.31913, worse than 02 in almost every group. Inter-call gaps are not regular enough to
predict a due time; a recency-shaped (heavy-tailed) residual is the better prior. Drop this idea.
Next: 02 vs 03 changed both the hazard term and the size weight (T0 32768 vs 8192). 05 is 02
with only T0 changed to 8192 to see whether the stronger size weight helps on top of the hazard.

## 05_hazard_bigctx.py
02 with T0 = 8192. Dev: 9.27692 (02 was 9.28057). Small gain, mostly groups 04 and 06.
So the stronger size weight helps a little; 03's gains in groups 01/03/05 came from removing
the hazard term, i.e. the hazard slightly hurts there but helps a lot in 08.
Next: separate main agents from subagents more sharply. A subagent stream dies for good when it
returns its result, so an overdue subagent is likely dead weight; a main stream only ends once
per session, and an overdue main stream is more likely waiting on a subagent or a long tool,
with a large context that is expensive to rebuild. 06 lowers main p_end to 0.01 and raises
subagent p_end to 0.25.

## 06_hazard_subsplit.py
05 with p_end main 0.01, subagent 0.25. Dev: 9.27073 (best so far; 05 was 9.27692).
Gains in 02, 03, 04, 08 (the heavy group), small losses in 01, 05, 06, 07. Still about 0.009
behind the tool's GDS reference.
Both changes so far (stronger size weight, sharper main/subagent split) had a consistent sign.
Next: 07 pushes both a step further at once (T0 4096, p_end main 0.007, subagent 0.35), since
only two submissions remain and each knob looked near-flat but favourable.

## 07_hazard_push.py
Dev: 9.27313, slightly worse than 06. Groups 01 and 03 improved, 04/05/07/08 got worse.
Both knobs are at or past their optimum around the 06 settings; stop tuning them.
Next (last submission): the overdue signal is what wins the heavy group, so try to measure it
better rather than retune. 08 keeps 06 exactly but computes the overdue ratio as the geometric
mean of the call-position ratio (`age_calls / previous_gap_calls`) and the wall-clock ratio
(`age_s / previous_gap_s`, gap floored at 2 s). Two noisy estimates of the same quantity; the
recency ordering itself is unchanged because positions and time are monotone together.

## 08_hazard_timeblend.py
Dev: 9.27037, the best of the eight by a hair (06 was 9.27073). Group 01 improved clearly
(5.793 vs 5.857); the others moved by a few thousandths either way. The difference from 06 is
within what I would expect from noise on disjoint groups, so 06 and 08 should be treated as
equivalent; 08 is what the evaluator will freeze.

## Summary
| Candidate | Dev s/call |
|---|---|
| 01_lru | 9.39835 |
| 02_hazard_density | 9.28057 |
| 03_density_recency | 9.30494 |
| 04_due_time | 9.31913 |
| 05_hazard_bigctx | 9.27692 |
| 06_hazard_subsplit | 9.27073 |
| 07_hazard_push | 9.27313 |
| 08_hazard_timeblend | 9.27037 |

What mattered: an overdue/likely-dead penalty (heavy-tailed survival against the stream's own
previous gap) and treating subagents as much more likely to be finished than main agents.
Weighting long contexts more per token helped a little. Predicting a due time from the previous
gap hurt. None of my candidates beat the tool's GDS reference (9.26167); the best is about
0.009 s/call (0.1%) behind it and about 1.4% better than LRU.
