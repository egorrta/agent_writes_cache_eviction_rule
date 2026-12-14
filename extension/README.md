# Extension: is the result stable, and what carries it?

Three checks on top of the published held-out test. Nothing here was used to choose or change the frozen rule.

## 1. Fifty regroupings

`regroup.py` deals the same 192 held-out sessions into eight groups of 24 again, 50 times (seeds 0 to 49),
and replays every rule on every group. `analyze_regroup.py` compares each rule with LRU on the same regrouping.
Results: [results/regroup_summary.csv](results/regroup_summary.csv), [results/regroup_facts.json](results/regroup_facts.json),
one row per regrouping, group and rule in `results/regroup_scores.csv.gz`.

## 2. The rule written again

Seven more agents were given the task in a fresh conversation, each with eight submissions. Their folders under
[runs/](runs) hold the brief, the submissions, the recorded development scores and the agent's notes.
The submission with the best development score of each run was then replayed on the regrouped held-out sessions.

| Run | Agent | Score it saw | Scored submissions | Recomputed tokens against LRU (median of 50) | Chip time per call against LRU |
|---|---|---|---:|---:|---:|
| the published rule | Codex | tokens | 8 | −4.5 % | −1.7 % |
| `t1_sonnet` | Claude Sonnet | tokens | 8 | −0.1 % | −0.0 % |
| `t2_sonnet` | Claude Sonnet | tokens | 8 | −0.4 % | −0.2 % |
| `t3_opus` | Claude Opus | tokens | 7 | −0.3 % | −0.1 % |
| `t4_fable` | Claude Fable | tokens | 7 | −3.7 % | −1.1 % |
| `t5_haiku` | Claude Haiku | tokens | 4 | +5.9 % | +1.4 % |
| `s1_sonnet` | Claude Sonnet | chip time | 8 | −0.9 % | −0.7 % |
| `s2_opus` | Claude Opus | chip time | 8 | −2.1 % | −2.4 % |

- `s2_opus` is faster than GreedyDual-Size in 47 of 50 regroupings and is the fastest of all rules a server could run in those 47.
- `t5_haiku` read the features as a dictionary in its first four submissions, which raised an error and gave no score.
- The time-scored runs used `timed.py`, which returns mean chip seconds per call instead of recomputed tokens.
- In the briefs, absolute paths of the machine the runs were made on are shortened to paths inside this repository.

## 3. Cut-down copies of the frozen rule

[ablations/](ablations) holds three copies of the frozen rule with one term removed each. They were written by hand, not by an agent.

| Copy | Recomputed tokens against LRU (median of 50) | Chip time per call against LRU |
|---|---:|---:|
| the frozen rule | −4.5 % | −1.7 % |
| without the call-gap term (`no_frequency`) | +0.4 % | −1.2 % |
| without the age term (`no_recency`) | +64.8 % | +5.7 % |
| without the size term (`no_size`) | −4.0 % | −0.7 % |
