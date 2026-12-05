# CUDA TODO

Open work on the CUDA backend (`src/cuda.cu`, `src/cuda_tp.cuh`) and the kite-prst GPU host, from
3C-714's GPU benchmark runs on primecrunch (runs 62 to 66, RTX 3090, 4090, 5090, A4000, 4060
Laptop) and run 61 on the RTX 5070, as of kite 0.1.19. Forum thread: primecrunch.com/forum/threads/120.

## What the runs show

- **Single-test speed is the same on every big card.** At n around 1.9M: 5070 28.2 µs per bit,
  4090 29.3, 5090 27.0. The 5090 has about 3.5× the 5070's SMs and 2.7× its memory bandwidth, so
  one test is limited by launch and dependency latency, not compute or bandwidth.
- **Several tests at once doesn't use big cards fully.** Best 30 s stretches: 5070 about 480
  TeraOps an hour, 4090 606, 5090 633 to 690. kite gets about 1.3× from a 5090 over a 5070.
- **The GPU is shared unevenly between tests.** In every run the last test to join a round ran at
  about 2.4× the time per bit of the others (5090: 101 against 42 µs per bit), then finished alone.
- **Gap to PRPS (3C's CUDA program) on the 5090.** One test: PRPS 18.7 µs per bit at n = 2.0M,
  kite 27.0 at 1.93M, so PRPS is about 1.45× faster. 4 at once: PRPS 8.6 µs per bit per test,
  kite 13.2 at 1.9M, about 1.55×. kite's gain from 4 at once (2.05×) is close to PRPS's (2.18×),
  so nearly all of the gap is in single-test speed.
- **Tests-at-once measurement misses sustained load.** On the 4060 Laptop the 4 at once kite picked
  did worse than 2 at once at similar n (141 against 170 TeraOps an hour). On the A4000 the time
  per bit per test rose from 164 µs at n = 1.9M to 237 µs at 1.1M while running 2 at once, the
  opposite of what a smaller transform should do. Probably the clocks dropping under sustained
  load, which the runs don't show directly.

## 1. Find out where the time per squaring goes

1. [x] Per-kernel times on the 5070 (2026-12-05, kite 0.1.19 built for sm_120 on orca, nothing
   else on the GPU), `KITE_CUDA_KBENCH=1 kite time 2393 N --backend cuda`, in µs:

   | n | field, P | radix fwd | top/groups fwd | low fused | top/groups inv | radix inv | reduce | squaring |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | 500,000 | two primes, 3·2^14 | 1.39 | 3.33 | 3.81 | 1.61 | 1.22 | 5.97 | 17.48 |
   | 1,000,000 | two primes, 3·2^15 | 1.74 | 3.44 | 4.68 | 1.90 | 1.51 | 5.96 | 19.40 |
   | 1,927,265 | two primes, 3·2^16 | 2.50 | 4.75 | 6.58 | 3.54 | 2.07 | 6.39 | 25.95 |
   | 3,500,000 | two primes, 3·2^17 | 3.94 | 6.29 | 11.24 | 5.79 | 3.33 | 8.29 | 38.15 |
   | 8,000,000 | Goldilocks, 3·2^18 | 6.24 | 13.58 | 30.16 | 12.70 | 5.89 | 11.72 | 80.09 |

   The kernels alone add up to the full squaring (25.8 against 25.95 µs at 1.93M), so almost no
   time is lost between launches. The cost is in the number of passes: each has a floor of about
   2 µs, and `reduce` (the carry, with its block-to-block chain) sits near 6 µs up to n = 2M. A test
   4× smaller (500k against 1.93M) only saves a third of the time.
2. [x] Launch cost on the 5070, from a micro-benchmark (`~/kite-scratch/empty.cu` on orca): an empty
   kernel is 1.20 µs a launch in a stream and 0.41 µs from a CUDA Graph, but a kernel that reads
   and writes 1.5 MB (the two-prime data at n = 2M) takes 2.30 µs in a stream and 2.19 µs from a
   graph. Graphs would save about 0.1 µs a pass, under 1 µs a squaring. Not worth doing first.
3. [ ] `nsys` isn't installed on orca. Install it if the pass floor needs explaining (block
   scheduling, tail effect).
4. [ ] Time PRPS (github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools) on the 5070 at the same
   n, one test and 4 at once, as a reference. PRPS uses the same transform length at n = 2M
   (196608), so the gap is per pass or in the number of passes, not the size.

The 5070 is in orca, which is also the primecrunch prod DB host. It no longer runs crunch
(2026-12-05). An orphaned `kite-prst -host` from the old client was still holding 168 MiB on the GPU,
idle; see section 6.

## 2. Single-test speed

A squaring at n = 2M is six passes over the data: `k_radix_fwd`, the top `k_ntt` group, the fused
low group with the square, the inverse top group, `k_radix_inv`, `k_reduce`. Cutting passes
helps less than first thought (see 2.1): each pass is short of threads, so work moved into
another pass costs nearly as much there.

1. [x] **Fuse the radix step into the top group**, forward and inverse (branch `cuda-fuse-radix`,
   2026-12-05, two-prime path, radix 3 and 5, where R slices of shared memory fit in 48 KB, so
   Gu ≤ 6; `KITE_CUDA_FUSE=0` turns it off). A block takes its columns in all R slices, with a
   group of threads for each slice. Running the slices one after another in a block made it
   slower (33.8 against 26.0 µs at 1.93M): a third as many blocks of 64 threads.

   | n (radix) | one test, off | one test, on | best tests/hour, off | best tests/hour, on |
   | --- | --- | --- | --- | --- |
   | 860,001 (5) | 19.3 µs | 18.8 µs | | |
   | 1,000,000 (3) | 19.6 µs | 19.5 µs | | |
   | 1,700,003 (5) | 24.4 µs | 22.3 µs | | |
   | 1,927,265 (3) | 26.3 µs | 24.5 µs | 121 (5 at once) | 137 (3 at once) |
   | 3,400,001 (5) | 35.6 µs | 33.9 µs | | |
   | 3,500,000 (3) | 38.5 µs | 35.7 µs | | |

   The fused kernels cost nearly what the two they replace did (forward 6.55 against 2.49 + 4.77
   µs, inverse 4.57 against 3.59 + 2.05), so the passes are not a fixed 2 µs each. They are
   short of threads: at n = 2M there are 393k residues at 16 per thread, about 24.5k threads,
   some 16 warps per SM on the 5070 and far fewer per SM on a 5090. Checked: CUDA ctest (6/6),
   1119·2^2000003−1 against its known residue, and fused against unfused residues at 860,001,
   1,700,003 and 3,400,001 (radix 5).
2. [ ] **More threads per pass.** Fewer residues per thread (radix-4 or radix-8 levels with
   shuffles, or two threads per 16-point column) so a single test keeps more warps in flight.
   The likely main lever for single-test speed, given 1.
3. [ ] **Rework the carry.** Replace `k_reduce`'s block-to-block chain with a per-block carry whose
   carry-out is added by the next squaring's first pass, so the carry is not a pass of its own.
   Saves up to 6.4 µs at 1.93M.
4. [ ] **CUDA Graphs.** Under 1 µs a squaring on the 5070 (see 1.2). Only after the above.
5. [ ] **Persistent kernel.** One launch per squaring with grid-wide syncs. Only if fused passes
   still leave a large floor.

## 3. Fair sharing and filling big cards

Each test is its own CUDA stream in the host process (`cuda_state.s`). CUDA doesn't share the GPU
fairly between streams, which gives the slow last test in each round.

1. [ ] **Batch tests of the same transform length into one launch**, with the test as a grid
   dimension. Every test moves at the same rate, launch overhead is paid once for all of them, and
   big cards get enough threads to fill them. The biggest change here, and the one most likely to
   make a 5090 worth more than about 1.3× a 5070. 2.1 makes it more likely to pay: one test at
   n = 2M has about 24.5k threads a pass, and batching multiplies that by the tests in the batch.

## 4. Tests-at-once and field measurement

1. [ ] `kite_cuda_best_tests` gives each count about 0.4 s per test on a cool card. Measure for
   longer, or re-measure from the rates real tests achieve, so a card that drops its clocks under
   sustained load gets a lower count.
2. [ ] Raise the cap of 6 tests at once. A 5090 may want more, especially once batching is in.
3. [ ] The choice between two primes and Goldilocks (`cuda_init`, `time_squarings`) is also timed
   briefly once per size, so it needs the same treatment.

## 5. Re-check on other cards

1. [ ] Ask 3C-714 to rerun GPU benchmarks after each change.
2. [ ] Get `nvidia-smi dmon -s pc` output from the A4000 and 4060 Laptop during a run to confirm
   whether the clocks drop.

## 6. Host lifetime

1. [ ] A `kite-prst -host` outlived the crunch client that started it. On orca on 2026-12-05 it
   had been up 9h40m with init as its parent, no clients on its socket, and 168 MiB on the GPU.
   The host should exit when its last client goes and its parent is gone.

## Outside kite (primecrunch)

These distort the GPU numbers but are fixed in primecrunch, not here.

- The benchmark throughput phase is about three rounds of tests, and its last minute runs one or
  two tests at around 200 TeraOps an hour, which counts against the score. Needs more rounds, or
  the clock stopping when the GPU first runs out of work.
- GPU benchmark runs report `utility` as PRST, not kite.
