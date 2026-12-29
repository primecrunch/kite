# kite 0.1.48 against PRPS 3.0 by kernel, and the tests-at-once margin, 2026-12-29

## Kernels, one test at a time

Rented RTX 5070 (250 W) and RTX 3070 (240 W), release binaries, `nsys` with `--cuda-graph-trace=node`, two captures of
each, which agree within 1%. Microseconds a squaring. kite's forward and inverse top groups share one kernel name, so
`kern.py` counts two squarings for one and its kite figures are half of these.

| card, n | program | top group, both ways | low group | carry | idle | total |
| --- | --- | --- | --- | --- | --- | --- |
| 5070, 1,286,601 | kite | 5.4 | 6.0 | 6.1 | 1.2 | 18.6 |
| | PRPS | 4.6 | 4.3 | 2.6 | 0.4 | 11.9 |
| 5070, 1,900,002 | kite | 9.2 | 6.6 | 6.0 | 1.2 | 23.0 |
| | PRPS | 7.7 | 6.3 | 3.2 | 0.5 | 17.7 |
| 5070, 5,520,152 | kite (three primes) | 16.8 | 13.1 | 9.8 | 1.2 | 40.8 |
| | PRPS | 27.6 | 14.0 | 6.5 | 0.4 | 48.5 |
| 5070, 10,000,029 | kite | 30.2 | 26.6 | 14.0 | 1.1 | 71.8 |
| | PRPS | 28.9 | 25.1 | 9.3 | 0.4 | 63.6 |
| 3070, 1,900,002 | kite | 13.5 | 9.8 | 7.8 | 2.6 | 33.7 |
| | PRPS | 13.4 | 7.3 | 4.5 | 0.3 | 25.4 |
| 3070, 10,000,029 | kite | 82.3 | 53.4 | 31.8 | 2.7 | 170.2 |
| | PRPS (CRT in the inverse top group) | 67.7 | 50.1 | 16.0 | 0.0 | 132.7 |

- The carry is kite's largest gap at every size on the 5070, 2.8 to 4.7 us, even at 5.5M where kite is faster overall.
  On 20 December, on a 5090, it was the top group; the computed twiddles of 0.1.45 have closed most of that.
- Production runs several tests at once, where the gap is far smaller. From the whole-card rates on a 5070 the same day,
  a squaring costs kite 0.35 us more at 1.29M, 0.40 at 1.9M and 1.5 at 10M. Part of the carry's time for one test is
  waiting, which other tests fill, so these times alone don't show what a faster carry would gain.
- PRPS's profiles at 5.5M and 10M have to start with the test. It seems to queue its launch graphs far ahead, and a
  capture that starts later records nothing.

## Tests at once: within 1% of the best, not 3%

0.1.48 against a release-toolchain build of this branch, `-gpu-tests`, fresh caches, in the order old, new, new, old. Each
build picked the same count both times. Speeds are means over all four sweeps.

| card | n | 3% picks | 1% picks | squarings a second |
| --- | --- | --- | --- | --- |
| 5070 | 600,002 | 16 | 17 | +1.1% |
| 5070 | 1,286,601 | 7 | 7 | same |
| 5070 | 1,900,002 | 4 | 5 | +1.9% |
| 5070 | 3,420,001 | 3 | 4 | +1.6% |
| 5070 | 5,520,152 | 2 | 3 | +2.1% |
| 3070 | 1,286,601 | 4 | 4 | same |
| 3070 | 5,520,152 | 3 | 3 | same |

A test takes longer with more at once: 23% longer at 1.9M and 47% at 5.5M. Not run: whole tests, Windows, a 4090 or 5090.
