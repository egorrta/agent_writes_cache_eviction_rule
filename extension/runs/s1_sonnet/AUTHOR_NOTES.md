# Author notes (dev seconds per call)

- 01_lru: -age_s. 9.39835 (baseline; reference gds 9.26167 was printed).
- 02_reuse_size: exp-decay likelihood x cost/size. 9.54364, worse; complex value model hurt.
- 03_size_aged: age slowed by log of size. 9.37774, small gain, so size matters a bit.
- 04_calls_aged: age_calls slowed by log calls. 9.39157, small gain.
- 05_size_strong: age / sqrt(size). 9.37627.
- 06_size_reuse: 03 plus reuse_fraction. 9.38301, no help.
- 07_size_calls: age_calls / (sqrt(size) * log calls). 9.35135, best, combines 04 and 05.
- 08_size_gap: 05 plus previous gap. 9.41128, worse; gap signal hurts.
