# The proof stage as launch graphs, 2026-12-28

On a rented RTX 5090 at n = 600k kite finishes 20% more tests: 1.10 s each against 1.32 s. That is level with PRPS 3.0, 1.11 s on the
same machine. On an RTX 5070 the gain in whole tests is too small to tell from the variation between runs. Every residue was right.

"Old" is main at 4238456 plus the fix for the FFT table race (below), "new" adds this change.

## What changed

Compressing 512 proof points takes about 500 powers with 64-bit exponents: 31,642 squarings and 16,311 products at n = 600k, 90% of
the proof stage. kite launched each kernel of each one by itself. Beside other tests that launch 32 squarings at a time, they waited.

`kite_pow` now does a whole power as one graph. The launches are the same whatever the exponent: a table of y^0 to y^7, then three
squarings and a product for every three bits, with the GPU reading the exponent to pick the table entry. That is also about a seventh less
arithmetic. It covers two and three primes and exponents up to 66 bits. Anything else, the check of the products in Goldilocks arithmetic
included, uses squarings and products as before.

## Whole tests with proofs, n = 600k

9993\*2^600002-1 on a rented RTX 5090 (575 W, Xeon Gold 6530), 19 kite tests at once, 39 for PRPS, in the order run:

| | seconds a test | squaring, each test | compress and check | power while compressing |
| --- | --- | --- | --- | --- |
| new | 1.10 | 15.6 s | 2.2 s | 538 W |
| old | 1.35 | 14.9 s | 9.2 s | 368 W |
| old | 1.30 | 15.4 s | 8.1 s | 374 W |
| new | 1.09 | 15.5 s | 2.0 s | 541 W |
| PRPS 3.0 | 1.11 | | | 522 W (whole run) |
| new | 1.11 | 15.6 s | 2.0 s | 525 W |

The old build took 1.77 s on the EPYC 7K62 machine in [reuse-2026-12-28.md](reuse-2026-12-28.md), so the server matters as much as this change:
compare only runs from the same one.

orca's RTX 5070, 16 at once:

| launch graphs | old | new | building the products, old | new |
| --- | --- | --- | --- | --- |
| on | 1.77, 1.78 | 1.68, 1.77 | 3.6, 3.7 s | 2.3, 2.2 s |
| off (kite's choice there) | lost to the race below | 1.72 | | 2.3 s |

One test by itself: 0.82 s to 0.74 s for the products.

## Checks, on orca's RTX 5070

- `test_gmp` now compares powers with GMP: 8 exponents from 1 to 128 bits for each number, in two-prime, three-prime and Goldilocks arithmetic, with graphs on and off.
- All 8 CUDA tests pass; `gmp_cuda_graphs` is new.
- `tools/check-host.py` to n = 2.2M: 41 known residues with graphs on and the same 41 with graphs off, no failures.

Not run on Windows. Larger n was checked for right answers, not timed; the proof stage is a smaller share of a test there.

## A crash found on the way

One timing run ended when the old build's host aborted a second after it started. The first test to need the table of FFT timings (`load_times`)
reads it, and nothing stopped several from reading it at once, which freed its arrays twice. It is older than any of today's changes and 0.1.47 has it.
In a stress test it took about 140 host starts with 16 tests to see it again. 16 threads asking together crashed 4 times in 3,000 before the fix
and never in 3,000 after it. The GPU does not use the table, so it cost tests, not right answers.

Raw output: `proof-powers-2026-12-28/`.
