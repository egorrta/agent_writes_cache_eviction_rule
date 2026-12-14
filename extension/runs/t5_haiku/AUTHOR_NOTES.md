# Author notes

## 01 to 04: failed submissions
- Written with dict-style access (`f["tokens"]`). Every replay failed with
  `TypeError: 'PolicyFeatures' object is not subscriptable`, so no development score was produced.
- Fix: the replay passes feature objects, so the fields are read as attributes (`f.tokens`).
- The brief says to save each source once, so the fixed versions were saved as new files 05 to 08 instead of overwriting 01 to 04.

## 05: reuse per token
- Score = reuse_fraction * calls / max(tokens, 64). Plain value density, no recency term.
- Dev recomputed tokens: 2,541,361,728. Worse than LRU (845,520,704) and GDS (901,922,432).

## 06: density with recency discount
- Adds a 1 / (1 + age_calls / 8) recency discount to 05.
- Dev recomputed tokens: 932,397,952. Best so far, but still above LRU.
- Reason for the change: 05 ignored staleness, so streams that had gone idle kept their tokens.

## 07: gap-predicted proximity
- Expects the next call after the last inter-call gap (previous_gap_calls, default 16 when zero) and penalizes only overdue streams.
- Multiplies by reuse_fraction and (1 + calls), divided by tokens.
- Dev recomputed tokens: 984,352,960. Slightly worse than 06.

## 08: gap-predicted with subagent discount
- Same as 07, with residents that are subagents weighted by 0.5 and a log1p(calls) factor.
- Dev recomputed tokens: 1,134,745,024. Worst of the valid candidates.

## Ranking (dev recomputed tokens, lower is better)
- 06: 932,397,952 (best submitted)
- 07: 984,352,960
- 08: 1,134,745,024
- 05: 2,541,361,728
- Baselines: LRU 845,520,704, GDS 901,922,432

## Open issue
No submission beat plain LRU on development. The score form, weights and constants were not tuned against the per-group breakdown, because the brief limits feedback to the command's output and eight candidates.
