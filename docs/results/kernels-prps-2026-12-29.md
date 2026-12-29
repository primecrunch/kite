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

A test takes longer with more at once: 23% longer at 1.9M and 47% at 5.5M. Not run: Windows, a 5090.

Whole tests with 512-point proofs, one build at the two counts, in the order old, new, new, old. Seconds a test, every
residue right (`whole-5070.jsonl`, `whole-4090.jsonl`):

| card | n | 3% margin's count | 1% margin's count | tests an hour |
| --- | --- | --- | --- | --- |
| 5070 | 600,002 | 16: 1.780, 1.791 | 17: 1.764, 1.764 | +1.2% |
| 5070 | 1,900,002 | 4: 22.996, 23.006 | 5: 22.540, 22.543 | +2.0% |
| 5070 | 3,420,001 | 3: 66.037, 65.971 | 4: 64.766, 64.781 | +1.9% |
| 5070 | 5,520,152 | 2: 179.915, 179.491 | 3: 176.182, 176.225 | +2.0% |
| 4090, 380 W | 600,002 | 20: 1.200, 1.165 | 23: 1.165, 1.146 | +2%, runs vary by 3% |
| 4090, 380 W | 1,900,002 | 12: 11.008, 11.035 | 11: 11.069, 11.032 | same |

- On the 4090 the count picked varies as much from run to run as between the margins at 600k, 1.29M and 1.9M. It was 7
  against 8 at 3.42M, and 5, 4 against 5, 5 at 5.52M; those two sizes were not run as whole tests.
- Two of the twelve 600k batches on the 5070 took 13 and 32 s longer than the others, at lower power, one at each count
  (2.578 s a test with 17, 2.288 with 16). In both, crunch
  had been stopped 120 s before some moment in the batch, which is when its idle kite host exits and frees its GPU memory
  (`HOST_IDLE`). That is the likely cause, but not shown: a second host exiting next to crunch's tests at n = 2.3M, which run
  without graphs, cost nothing. The first set of four, with one of them in it, was run again and
  the table has the second set.

## What a cheaper carry could gain

Three timing-only builds of this branch with parts of `k_reduce` removed (`carry-patch.py`; their residues are wrong), on a
rented 5070 at 250 W: release toolchain, two primes, graphs off, `-gpu-tests`, fresh caches, mirrored order, two runs
each. Change in the best rate with several tests at once:

| build | 1,286,601 | 1,900,002 | 10,000,029 |
| --- | --- | --- | --- |
| this branch, squarings a second | 157.0k | 90.9k | 16.6k |
| blocks don't wait for the one before | +0.3% | +0.7% | +0.7% |
| also no block tickets, ready flags, last-block count or fold 2 | +5.0% | +6.0% | +6.3% |
| `k_reduce` returns at once | +27.8% | +24.5% | +27.2% |
| PRPS 3.0's lead the same day, on another 5070 | 5.6% | 3.8% | 2.6% |

- Waiting costs under 1%, so deferring the block carry to the next squaring just to avoid the wait is not worth doing.
- Tickets, flags, the last-block count and fold 2 together cost 5 to 6%. Fold 2 has to be done somewhere, so not all of that
  can be had. How it divides between them was not measured.

## The bookkeeping in two parts, and a launch of its own

The same day on orca's 5070 (250 W), crunch stopped: release toolchain, graphs as kite picks, `-gpu-tests`, fresh caches,
mirrored order, two runs each. Change in the best rate with several tests at once:

| build | 600,002 | 1,286,601 | 1,900,002 | 10,000,029 |
| --- | --- | --- | --- | --- |
| no block tickets, ready flags or waiting (timing only) | +1.9% | +1.4% | +1.3% | +1.5% |
| no last-block count or fold 2 (timing only) | +4.8% | +3.3% | +4.1% | +5.0% |
| block carries and fold 2 in a launch of their own | +1.7% | +1.4% | -0.3% | 0.0% |

- The third build is a working design, branch `cuda-carry-patch`. It passes the eight CUDA tests; full tests at production
  sizes were not run. The extra launch costs most of what it saves, so it is not adopted.
- The last-block count and fold 2 were only measured together.
