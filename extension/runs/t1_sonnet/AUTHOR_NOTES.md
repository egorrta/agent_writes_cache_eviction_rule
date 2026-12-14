# Author notes (development recomputed tokens, lower is better)

Replay passes attribute-style features (f.age_s), not dict access.

1. 01_lru: -age_s. 845,520,704 (reference LRU; GDS reference 901.9M).
2. 02_reuse_size: log of reuse*tokens minus log age_calls. 876,099,328. Worse; size/value weighting hurts.
3. 03_lru_calls: -age_calls. 845,520,704. Same as LRU.
4. 04_lru_reuse: age scaled by (1.3 - 0.3*reuse_fraction). 842,902,528. Best.
5. 05_lru_subagent: subagents evicted sooner. 859,282,048. Worse.
6. 06_lru_gap: age divided by previous gap. 1,029,440,000. Much worse.
7. 07_lru_reuse_sub: stronger reuse plus subagents slightly sooner. 847,347,392.
8. 08_lru_reuse_strong: age scaled by (1.6 - 0.6*reuse). 843,397,632. Slightly worse than 04.

Conclusion: plain LRU is hard to beat; a mild reuse_fraction bias gives a small gain.
