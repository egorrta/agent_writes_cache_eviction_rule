# Author notes

Best candidate: `08_hot_stream_gate.py`, 822,128,256 recomputed tokens on development.
The replay's own references on the same groups are 845,520,704 for LRU and 901,922,432 for GDS.

## Scores

| Candidate | Development recomputed tokens | Against LRU |
|---|---|---|
| `01_lru_anchor.py` | no score, the source raised an error | |
| `02_rotation_rem.py` | 869,084,672 | +2.8% |
| `03_lru_subagent_overdue.py` | 841,447,360 | -0.5% |
| `04_keep_large_sqrt.py` | 836,751,552 | -1.0% |
| `05_keep_large_in_cycle.py` | 842,031,360 | -0.4% |
| `06_overdue_size_rate.py` | 847,471,552 | +0.2% |
| `07_paused_type_size.py` | 839,211,456 | -0.7% |
| `08_hot_stream_gate.py` | 822,128,256 | -2.8% |

Per-group results in millions of tokens:

| Group | 02 | 03 | 04 | 05 | 06 | 07 | 08 |
|---|---|---|---|---|---|---|---|
| development_01 | 35.79 | 31.21 | 32.32 | 31.43 | 32.11 | 32.76 | 31.36 |
| development_02 | 41.06 | 37.02 | 37.36 | 38.46 | 37.07 | 38.17 | 36.32 |
| development_03 | 39.14 | 32.70 | 32.13 | 32.48 | 33.69 | 31.96 | 33.82 |
| development_04 | 224.40 | 221.09 | 218.24 | 220.20 | 220.72 | 218.43 | 213.91 |
| development_05 | 30.01 | 25.19 | 26.07 | 26.03 | 24.44 | 26.15 | 25.77 |
| development_06 | 221.95 | 226.60 | 228.76 | 230.47 | 230.90 | 229.68 | 224.54 |
| development_07 | 26.42 | 25.88 | 27.50 | 27.57 | 26.73 | 27.00 | 24.58 |
| development_08 | 250.31 | 241.75 | 234.38 | 235.39 | 241.82 | 235.05 | 231.83 |

Three groups (04, 06, 08) carry about 80% of the total, so they decide the ranking.

## Reasoning before any feedback

- Recomputing an evicted stream costs roughly its whole footprint when it returns, and evicting it frees the
  same footprint. Cost per freed token is therefore about P(return soon), so size should matter little and
  the return-time prediction should matter most.
- With 24 sessions behind one FIFO server, a live stream's next call might come about
  `previous_gap_calls` positions after its last one. Plain LRU would then evict the stream that is about to
  be served next.
- Streams well past their usual gap are probably paused for a long time or finished. Finished subagents never
  come back.

## 01_lru_anchor

Plain LRU (`-age_calls`), meant as a reference point. It read the observations as a dictionary and the
replay raised `TypeError: 'PolicyFeatures' object is not subscriptable`. The observations are attributes
(`f.age_calls`). I did not resubmit it under another name, because the replay prints the LRU total with
every result anyway. I counted it as one of the eight submissions.

## 02_rotation_rem

Tested the rotation idea directly. Inside its rhythm (age at most 1.5 times the previous gap plus 3) a
stream is scored by the positions left until its predicted next call, so the stream that just ran goes first.
Past the rhythm a stream is evicted before any in-rhythm stream, oldest first, eight times faster for a
subagent. First calls were given an assumed gap of 24.

Result: 2.8% worse than LRU. It was best only in group 06 and clearly worse in every light group. The
previous gap is a poor predictor of the next gap, so the workload is not a steady rotation. Recency carries
real information and I kept it as the base from here on.

## 03_lru_subagent_overdue

Went back to LRU and kept only the part of 02 I trusted most: a subagent silent for longer than twice its
previous gap plus 6 positions (16 for a first call) is probably finished, so it ages four times faster from
that point. Main streams are untouched.

Result: 0.5% better than LRU, and the best or near best candidate in the light groups.

## 04_keep_large_sqrt

Added a size term to 03. The age is divided by the square root of the footprint in units of 32,000 tokens,
with no effect below 32,000. The motive was to avoid freeing a whole large stream to cover a small shortfall.

Result: 1.0% better than LRU. The gain came from groups 08 and 04. Group 06 and most light groups got
slightly worse.

## 05_keep_large_in_cycle

Checked where the size term earns its gain by applying it only inside the rhythm (age at most twice the
previous gap plus 6, gap capped at 32) and using plain recency past it.

Result: worse than 04 and about equal to 03. Read together with 03 and 04, this splits the size term in two.
Inside the rhythm it is mixed: a large gain in group 08, a loss in group 06 and in the light groups, net
about zero. Past the rhythm it gives a small gain in nearly every group.

## 06_overdue_size_rate

Tried a stronger size effect past the rhythm only. Plain recency up to the previous gap plus 2, then an
aging rate of 64,000 divided by the footprint, clipped to the range 0.2 to 4.

Result: slightly worse than LRU. The early pivot and the up-to-fourfold faster aging of small streams
punish streams that are only a little late, the same failure as 02.

## 07_paused_type_size

Pushed 04 further in the direction that looked consistent. Past the rhythm, subagents age six times faster
with no size protection, and main streams age at a rate divided by size to the power 0.75 instead of 0.5.

Result: 0.3% worse than 04, with small losses in most groups. Candidate 04 is already near the best
setting on these two axes.

## 08_hot_stream_gate

The mixed result of the in-rhythm size term suggested it helps only for one kind of stream. My reading was
that it pays off for a large stream with a long history in a tight loop, and hurts for a young stream or for
one that has just come back from a long gap. This candidate keeps 04 past the rhythm and gates the
in-rhythm size exponent by two factors:

- history: `calls / (calls + 150)`
- tight loop: 1 for a previous gap up to 12 positions, falling to 0 at 36

Result: 822,128,256, which is 1.7% better than 04 and 2.8% better than LRU. Groups 04, 06 and 08 all
improved against 04, and so did four of the five light groups. Group 03 is the one that got worse.

This was the eighth submission, so the two gate constants (150 calls, 12 to 36 positions) were set once from
reasoning and never tuned. I also did not test the two gates separately, so I cannot say how much each one
contributes.
