# A lazier inverse transform, 2026-12-30

With two primes kite squares 2.8 to 3.6% faster on an RTX 5070 and 2.1 to 3.0% faster on an RTX 4090, with several tests at once.
With three primes the change is about 1% or less.

## What changed

**Inverse transform** (`tp_dit`): sums and differences stay below 4p until something needs them smaller, as the forward transform
already did. That is 128 additions and minimums for 16 points, where it was 192. Compiled, a squaring takes 3 to 5% fewer
instructions on sm_86, sm_89 and sm_120.

## Speed

Release toolchain, `-gpu-tests`, fresh caches, mirrored order, two runs each. Change in the best squarings a second against 0.1.49:

| n | primes | RTX 5070, 250 W | RTX 4090, 450 W |
| --- | --- | --- | --- |
| 600,002 | 3 | +1.1% | -0.8% |
| 1,286,601 | 2 | +3.4% | +2.1% |
| 1,900,002 | 2 | +2.8% | +3.0% |
| 5,520,152 | 3 | +0.4% | +1.0% |
| 10,000,029 | 2 | +3.6% | +2.5% |

- **The 4090's -0.8% at 600k is within the noise**: 0.1.49's own two runs peaked at 686k and 672k, the new build's at 675k and 672k. At
  the same number of tests, 1 to 22, the new build is ahead at every count, by 1.1% at the median.
- The 4090's two-prime figures come from a build that also had the 8-digit carry below, which two primes do not use.
- At 600k the 4090 picks three primes. Forced to two, its best is 2.5% lower than 0.1.49's, and 2 to 7% higher from 3 to 19 tests.

### As a release build

The whole release build (all seven GPU generations) against the published 0.1.49 on the 5070, kite choosing primes, launch graphs and
tests at once. Squarings a second at the count it picks, mean of two runs:

| n | primes | 0.1.49 | this branch | change |
| --- | --- | --- | --- | --- |
| 600,002 | 3 | 399,361 | 404,183 | +1.2% |
| 1,000,011 | 2 | 187,002 | 192,433 | +2.9% |
| 1,927,265 | 2 | 88,838 | 91,188 | +2.6% |
| 5,520,152 | 3 | 32,197 | 32,257 | +0.2% |

## Dropped: 8 digits a thread in the three-prime carry

`k_reduce3` with 128 threads of 8 digits a block, not 256 of 4 ([patch](lazy-inverse-2026-12-30/k_reduce3-8-digits.patch)), on top
of the lazy inverse. Change against 0.1.49:

| n | RTX 5070 | RTX 4090 | 4090, tests at once |
| --- | --- | --- | --- |
| 600,002 | +3.0% | +3.2% and +3.9% (two sessions) | 22 to 25 before, 28 or 29 after |
| 5,520,152 | +1.9% | -0.4% and -0.5% | 5 before and after |

On the 4090 at 600k it is 6 to 8% slower at the same count from 4 to 17 tests, and up to 28% slower at 18 to 24. It only
wins when kite can run 28 or 29. Why it needs more tests is not known. It could be chosen by card and size, as the
number of primes is.

With two primes the same change cut the carry's instructions by 19% and gained nothing on the 5070.

## Checks

All residues were right. "Both changes" has this branch's two-prime code exactly; only its three-prime carry differs.

| build | card | tests |
| --- | --- | --- |
| lazy inverse alone (this branch) | 4090 | 140 to n = 1.3M: two and three primes, launch graphs off and on |
| lazy inverse alone (this branch) | 4090 | n = 5.4M, 8.3M and 10M, kite choosing the number of primes |
| lazy inverse alone (this branch) | 4090 | `ctest -R cuda`, 8 of 8, built from the final source |
| lazy inverse alone (this branch) | 5070 | 31 with two primes, to 1.0M |
| both changes | 5070 | 159 to 1.3M: two and three primes, low groups of 2^8 and 2^12, the radix stage on its own |
| both changes | 4090 | 140 to 1.3M, and 10 from 1.9M to 8.3M |

- The release build on a 5070: 30 known residues to n = 1.0M, eight reference residues from 1.46M to 4.2M, and n = 3.45M with the low
  group forced to 2^8, 2^10 and 2^12 and with the radix stage on its own.
- `ctest -LE long` on an M4 Pro, 25 of 25, because GitHub had no Mac runner free for the version bump.
- Not run: Windows on a GPU; an older card such as a 2080 Ti; five of the 36 reference residues, from 5.4M to 9.97M.
- A Python model of the 16-point inverse gives the same residues for all three primes, with every value inside its bound.

## Tried on paper, not adopted

- Cutting both halves of the two-prime fold at once, as `k_reduce3` does: 9% more instructions in the kernel.
- The digit size as a compile-time constant: 2 to 3% fewer instructions in the carry, for a copy of the kernel for every size.

Raw output: `lazy-inverse-2026-12-30/`.
