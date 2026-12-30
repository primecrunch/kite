# CUDA TODO

Open work on the CUDA backend (`src/cuda.cu`, `src/cuda_tp.cuh`) and the kite-prst GPU host, from
3C-714's GPU benchmark runs on primecrunch (runs 62 to 66, RTX 3090, 4090, 5090, A4000, 4060
Laptop) and run 61 on the RTX 5070, as of kite 0.1.19. Forum thread: primecrunch.com/forum/threads/120.
How a change gets built, measured, checked and released: [cuda-workflow.md](cuda-workflow.md).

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
  opposite of what a smaller transform should do. Not clock throttling (see 5.2): the 4060 held
  2700 MHz throughout a rerun, and the A4000 is at its 140 W power limit with 2 tests at once.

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
3. [x] `nsys` is on orca (`/usr/local/bin/nsys`, Nsight Systems 2026.5.2, checked 2026-12-06).
   Use it if the pass floor needs explaining (block scheduling, tail effect), and for 7.4's stall.
4. [ ] Time PRPS (github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools) on the 5070 at the same
   n, one test and 4 at once, as a reference. PRPS uses the same transform length at n = 2M
   (196608), so the gap is per pass or in the number of passes, not the size.
   Read 2026-12-07 (PRPS 2.7, release v2026.12.7): the number of passes is the same as kite's
   with fusion on. A squaring is `ntt_top_fused_dif_kernel` (radix 3 or 5 fused into the top
   group), `ntt_tile4096_kernel` (low group, square fused), `ntt_top_fused_dit_kernel`,
   `crt_mont_fold_block_carry_kernel`, and a one-block `resolve_and_patch_carries_kernel`. The
   arithmetic matches too: two primes below 2^30, planar with the prime on `blockIdx.y`, Harvey
   [0, 2p) values with Shoup twiddles. Their README now gives 17.90 µs a squaring at n = 2M on a
   5090 (18.7 when the gap above was measured). So the gap is in how fast each kernel runs, not in
   the plan: `ncu` both programs kernel by kernel on the 5070 (`PRPS --bench-square 1129 2 1927265
   -1 <iters>`) and compare achieved occupancy, eligible warps and DRAM/L2 bytes per pass.
   **Kernel times measured 2026-12-20 on a rented 5090** (kite 0.1.42 built for sm_120, PRPS 2.9
   release binary, `nsys` with `--cuda-graph-trace=node`; `ncu` refused there, ERR_NVGPUCTRPERM,
   so occupancy and bytes still need orca, where PRPS may not run). One test, medians per squaring:

   | part | kite 1,927,265 | PRPS 1,927,265 | kite 5.5M | PRPS 5.5M |
   | --- | --- | --- | --- | --- |
   | transform length | 196,608 | 196,608 | 524,288 | 655,360 |
   | top group fwd + inv | 5.44 + 5.44 | 3.14 + 2.74 | 6.22 + 6.22 | 5.70 + 5.86 |
   | low group with square | 4.91 | 4.46 | 6.78 | 6.82 |
   | carry | 5.28 | 5.33 + 2.39 | 6.50 | 5.02 + 2.69 |
   | kernels | 21.1 | 18.1 | 25.7 | 26.1 |
   | GPU idle between kernels | 5.5 | ~0 (graphs) | 6.9 | ~0 |
   | wall | 26.6 | 18.1 | 32.6 | 26.2 |

   So at 5.5M, where production runs, kite's kernels are as fast as PRPS's and the single-test
   gap is all launch gaps, which several tests at once fill anyway. At 1.93M PRPS's fused top
   group (Gu = 5, radix 3) takes 5.9 µs against kite's 10.9: that is the kernel gap. kite's: grid
   64×2, 192 threads, 56 registers, 12 KB shared. Next step for it: read PRPS's
   `ntt_top_fused_dif/dit_kernel` against `k_tp<5, 32, 3>`.
   Graphs on the 5090 (`KITE_CUDA_GRAPH=1 KITE_CUDA_GRAPH_N=32`, off by default on native Linux
   since the 5070 measured them slower): one test 26.6 to 19.3 µs at 1.93M. `-gpu-tests`, fresh
   caches, ABBA, at the count kite chose: 1M 218.7k to 283.1k (+29%), 1.93M 172.2k to 197.0k
   (+14%), 3.5M 101.2k to 102.3k/105.0k (+1 to 4%), 4,666,096 and 5.5M level, 8,000,001 −2% (it
   picks 3 instead of 4; level at 4). RES64 D922C4B1858B921A at 1,927,265 with graphs. So graphs
   should be chosen per card and size, by timing them in the tests-at-once measurement as two
   primes against Goldilocks already is, not by platform alone. Done in 4.5.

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
   Tried 2026-12-05 and dropped: two threads per 16-point column in `k_tp`, 8 points each, the
   h = 8 stage of the 16-point DFT through `__shfl_xor_sync` (residues matched at 9 sizes from
   120,001 to 4,666,096). RTX 5070, squarings a second, one test then best tests at once:

   | n | one test, off | one test, on | best at once, off | best at once, on |
   | --- | --- | --- | --- | --- |
   | 1,000,000 | 51.2k | 58.2k | 169k (7) | 147k (6) |
   | 1,927,265 | 40.2k | 40.0k | 77.9k (4) | 66.5k (3) |
   | 4,666,096 | 22.5k | 19.1k | 29.4k (2) | 22.2k (2) |

   Several tests at once already fill the card, so twice the threads adds no work in flight
   there, only shuffles and half the work per thread: throughput fell 13 to 25%, and one test
   gained only at small n. Anything here has to raise single-test speed without costing the
   tests-at-once rate, which is what production and the benchmark's throughput score run.
3. [ ] **Rework the carry.** Replace `k_reduce`'s block-to-block chain with a per-block carry whose
   carry-out is added by the next squaring's first pass, so the carry is not a pass of its own.
   Saves up to 6.4 µs at 1.93M (5.6 since 7.5).
   Since 7.5 the carry is inside `k_reduce`, and 5.6 µs is that whole pass: reading the product,
   the CRT, the pieces. 7.5's ncu run found that skipping the carry, the look-back and fold 2
   together saved 1.5 µs, so deferring the block carry to the next squaring saves under that,
   and less at several tests at once, where another test runs during the wait. Removing the pass
   means doing the reduction in the first forward pass, which reads digits by column across
   blocks while each digit takes pieces from up to five below it: a redesign, not this item.
4. [x] **CUDA Graphs.** Under 1 µs a squaring on the 5070 (see 1.2), but large on a 4090 and 5090. In since 0.1.43; see 11.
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

1. [x] `kite_cuda_best_tests` gave each count about 0.4 s per test on a cool card. Since 0.1.23 it
   warms the card for 2 s, then runs each count for about 1 s twice (1 to 6, then 6 to 1) and
   keeps the better rate, about 15 s a size. Still open: re-measuring from the rates real tests
   achieve, and whether a card at its power limit (the A4000 at 136 of 140 W with 2 tests)
   reads differently over seconds than over minutes.
4. [ ] The gain from several at once depends strongly on n. 4060 Laptop, run 67: 4 at once at
   n ≈ 1.9M run at 182 to 190 µs per bit each against 58.5 alone, about 1.25×; at n ≈ 1.1M to
   1.25M, 4 to 6 at once still run at 117 to 129 µs per bit each, a much bigger gain. Check the
   counts kite picks at large n buy enough to be worth the extra units held.
2. [x] Raise the cap of 6 tests at once. Since 0.1.24 counts go up to 32, stopping once two in a
   row beat the best rate by under 1%, then the same counts again downwards. On the 5070 at
   n = 1M it now picks 7 (168k squarings a second against 163k at 6, +3%); larger sizes are
   unchanged (4 at 1.93M, 2 at 4.67M). About 10 s a size. Bigger cards are where it should show.
3. [x] The choice between two primes and Goldilocks (`cuda_init`) was timed on 100 squarings
   after 30. Since 0.1.24: 1 s of warm-up, then two primes, Goldilocks, Goldilocks, two primes,
   about 0.5 s each, the faster of each kept. Two primes still wins at 1M, 1.93M and 4.67M on
   the 5070 (16.9 against 22.9, 24.5 against 30.2, 51.9 against 55.3 µs).
5. [x] **Graphs or not, timed per GPU and transform** (2026-12-20, branch `cuda-graph-choice`).
   `kite_cuda_best_tests` sweeps the counts with graphs off and on (32 squarings a graph) and
   keeps graphs only if their best rate beats the platform default's by 2% (`GRAPH_MARGIN`); the
   choice is a line of its own in the tests cache, `<tests key>|graphs on|off <rate off> <rate on>`,
   which `graph_mode` reads for every new context. `kite_cuda_known_tests` counts a size as known
   only with that line. `KITE_CUDA_GRAPH` still overrides, and then only its mode is measured.
   `graph_default` (Windows and WSL2 on) is now only the first mode tried and the fallback.
   Measuring a size takes about twice as long (about 25 s on a 5090). Best squarings a second off
   → on, two fresh-cache runs each, choice in brackets:

   | n | RTX 5070, orca (Core Ultra 7 270K) | RTX 4090, rented (i7-7700) | RTX 5090, rented (Ryzen 7800X3D) |
   | --- | --- | --- | --- |
   | 600,000 | 261.9k → 266.5k (off, on) | 104.0k → 334.8k (on, on) | 242.5k → 328.0k (on, on) |
   | 1,000,000 | 183.1k → 182.2k (off, off) | 91.8k → 265.7k (on, on) | 220.3k → 281.6k (on, on) |
   | 1,927,265 | 85.4k → 84.7k (off, off) | 75.7k → 159.4k (on, on) | 171.2k → 197.6k (on, on) |
   | 3,500,000 | 41.4k → 41.1k (off, off) | 65.2k → 82.1k (on, on) | 101.5k → 104.3k (on, on) |
   | 5,500,000 | 33.4k → 33.7k (off, off) | 59.6k → 63.6k (on, on) | 77.8k → 79.0k (off, on) |
   | 8,000,001 | 16.9k → 17.1k (off, off) | 37.1k → 38.1k (on, on) | 48.0k → 48.3k (off, off) |
   | 12,000,000 | 9.0k → 9.1k (off, off) | 18.8k → 19.2k (on, on) | 27.6k → 27.8k (off, off) |

   Where the two runs differ the gain is at the 2% margin, so either answer is within 2%. The 4090
   shows why this cannot be a rule of the card: on a 2017 4-core host, stream launches cannot keep
   up, so without graphs it runs at under half the 5090's rate at 600k, and with them nearly level.
   The gain belongs to the card and host together, which only a measurement on the member's
   machine sees. Checked: CUDA ctest 7/7 on the 5070; a cached "on" gives the same 16.0 µs as
   `KITE_CUDA_GRAPH=1` at 1M, "off" or no line 17.6; `KITE_CUDA_GRAPH=0` writes no graph line;
   graphs' residue at 1,927,265 equals base (D922C4B1858B921A, 5090). Graphs themselves have run
   in production on Windows since 0.1.38.
   Release binaries, 0.1.42 against 0.1.43, `-gpu-tests`, fresh caches, ABBA, at the count each
   chose: RTX 5070 (orca) off at 600k, 1M and 1.93M, same counts, within 0.3%. A third RTX 5090
   (rented, EPYC 7402 host, 600 W): 600k 190k to 356k (+87%), 1M 180 to 186k to 296k (+59 to
   65%), 1.93M 171 to 176k to 205k (+17 to 20%), all on; 3.5M and 5.5M off, level.

## 5. Re-check on other cards

1. [ ] Ask 3C-714 to rerun GPU benchmarks after each change.
2. [x] `nvidia-smi dmon -s pc` from 3C-714 (thread 120, comment 758). 4060 Laptop (Windows, WSL2,
   115 W limit), run 67: SM clock 2700 to 2715 MHz throughout, peak 109 W, 76 °C, no throttling;
   150 TeraOps an hour throughput against 125 straight-line, where run 65 on the same laptop
   scored 125 against 131. A4000 (rental, CPU idle): 2 tests at once draw 136 of 140 W at 99 to
   100% utilisation, 1530 to 1680 MHz, so the flat throughput is a power wall. No CPU work ran
   during any of the runs looked at.
3. [ ] The 4060 numbers come from WSL2, where GPU calls go through the Windows display driver
   and may add time to every launch. Compare a single test under WSL2 and native Linux on one
   card before reading too much into the 4060's single-test speed.
4. [ ] 3C-714 offers SSH to rented data-centre cards at under $1 an hour (comment 759). A 4090
   or 5090 would say more about big-card behaviour than a data-centre card; ask whether one is
   available. Useful once batching (3.1) is in.

## 6. Host lifetime

1. [x] A `kite-prst -host` outlived the crunch client that started it. On orca on 2026-12-05 it
   had been up 9h40m with init as its parent, no clients on its socket, and 168 MiB on the GPU.
   Cause not found: SIGINT and SIGKILL to the thin clients, mid-test and during a measurement,
   all left a host that exited after its 120 s. Since 0.1.23 the host covers both ways its count
   of active connections could stay up: a connection that sends no request within 10 s is
   dropped, and a host whose clients have all been gone for 5 minutes exits even with tests still
   running (checked with a test held in syncfs for 400 s: the host exited 301 s after its client
   was killed).
2. [ ] **A client hung on the A4000 and the hang survived a restart** (thread 120, comment 758,
   client v3.8.9, kite 0.1.19). During a GPU benchmark, the first time kite measured a new size
   mid-run (`GPU tests at once n=1187492 tests=4`, right after starting a test at n = 1341336),
   the GPU went idle for 3+ minutes. The goroutine dump showed `workerpool.crunchOnEngine`
   (pool.go:223) blocked on a channel receive with the os/exec pipes in IO wait. It left a
   `kite-prst -host /tmp/primecrunch-0/kite-*.sock` and two `kite-prst-cuda` children, none with a
   CUDA context. The next client run started two tests that got no CUDA context and made no
   progress; only removing `/tmp/primecrunch-0` and killing the leftovers recovered it. The 4060
   raised its count 4 -> 5 -> 6 in one benchmark without hanging. 3C-714 has the full dmon log and
   the goroutine dump.
   Investigation, 2026-12-05: the client side is only waiting (pool.go:223 is the receive of the
   engine's outcome, and the thin `kite-prst-cuda` relays wait on the host). The host's admission
   and measurement locking (`admit`, `host_tests`, `release_slot`) reads as consistent, session
   state is thread-local, and a CUDA error aborts the host, which clients would see as "the kite
   host went away", not a hang. Not reproduced on the 5070 with kite 0.1.19 and empty caches:
   `~/kite-scratch/repro/pool.py` on orca drives a host the way the client does (40 tests over
   n = 150k to 450k, then 15 tests from 2M to 1M with `-d -fermat a 3 -proof save 512`), measuring
   new transform lengths with tests queued behind them, without a stall. Differences from the
   A4000: sm_86, driver 580, probably a container (where `nvidia-smi` can't list processes, so
   "no CUDA context" may not mean anything). Next time it happens, capture the host's thread
   states (`/proc/<pid>/task/*/wchan` and `syscall`, or `gdb -p <pid> -batch -ex "thread apply
   all bt"`) and GPU utilisation during the stall: a kernel stuck spinning in `k_reduce`'s
   block-to-block wait would show the GPU busy, a test stuck in admission would show it idle.
3. [ ] A new client must detect a dead or stuck host behind an existing socket and replace it,
   not reuse it. The restart hang follows from the first: same kite build and directory, so the
   same socket name, and `host_connect` only starts a host when `connect()` fails, which a stuck
   host never makes it do.
4. [x] Whatever the cause, the client should notice a GPU test that reports no progress for
   several minutes, stop it, and restart the host, so a stall costs minutes, not a machine.
   Done in primecrunch (client `internal/prst/gpu_watchdog.go`, 2026-12-05): a GPU with tests
   running and no progress from any of them for 10 minutes, or a `-gpu-tests` question unanswered
   for 10 minutes with none running, gets its host SIGKILLed (found by its command line, so a
   stale host from an earlier client too) and its socket removed. The tests exit with "the kite
   host went away", fail retryably and resume on a fresh host; an interrupted question is asked
   again, not cached as 1. Checked on orca by freezing a real host with SIGSTOP. This also covers
   3 in practice: a new client's tests stuck on a stale host are recovered within 10 minutes.
5. [x] A thin client can't be stopped while its host is stuck: on SIGTERM it sends 'A' to the host
   and keeps waiting for the host's exit frame, which a stuck host never sends (seen on orca with
   a SIGSTOPped host: `timeout 10` never returned). So the crunch client's stop and shutdown wait
   on it until they fall back to SIGKILL. After a stop request, the thin client should give the
   host a grace period (say 30 s) and then exit on its own. Done 2026-12-05 (`client_recv_all`,
   `CLIENT_STOP_GRACE` 30 s): the thin client polls, so it sees the stop while the host is silent,
   and exits 2 with "the kite host did not stop the test within 30 s; leaving it". On orca: a
   healthy host still stops the test in 0.19 s ("Terminating...", exit 1); a SIGSTOPped host's
   test exits after 30.04 s.
6. [ ] kite's test suite has no host-mode test. Add one: two tests through one host, a stop
   request, and a stop with the host frozen.

## 7. From the outside review (2026-12-06)

3C-714's AI assistant read the CUDA backend and prototyped changes on the 4060 Laptop (sm_89,
WSL2), sent by email. Line references checked against f07c6c0. Their throughput figures are 3 s
runs (see 4) and their correctness checks stop at n = 100k, so each change needs residues at
production n against prst before it ships. 3C offered the prototype diff; ask for one patch per
item.

**Needs** names the card that can show the gain. Every item can be built and checked for
correctness on the 5070 in orca.

1. [x] **Twiddle tables count against L2 once per test.** Each context builds its own
   `tcw`/`tcwi`/`trt`/`trti`, and the full-table choice (`tp_setup`, full while the tables fit in
   60% of L2) budgets for one context. n = 1.93M: 8.4 MB a test, so 4 at once hold 33.6 MB of
   identical tables on the 4060's 32 MB L2. Their ablation at 4 at once: shared tables +28% at
   1.93M, +51% at 3.5M. Fix: share the immutable tables across contexts in the host process (keyed
   by prime, G0, radix, full), and divide the L2 budget by the tests at once for whatever is not
   shared. First check needs no code: 4 at once with `KITE_CUDA_TWFULL=0` against 1. Does not
   explain the A4000 (4 MB L2 already gets factored tables).
   **Needs:** 4060 Laptop (3C) for the gain; 5070 to see whether 1.93M at 4 at once or 4.67M at
   2 already spills its 48 MB.
   Checked 2026-12-06 on the 5070, 0.1.27, `-gpu-tests` with `KITE_CUDA_TWFULL` 1 (the default
   here) and 0, ABBA, squarings a second by tests at once:

   | n | full tables | factored tables |
   | --- | --- | --- |
   | 1,927,265 | 39.1k, 61.5k, 75.5k, **79.2k**, 76.8k, 65.6k | 36.0k, 55.9k, 68.3k, 70.8k, 71.1k, 71.1k |
   | 3,500,000 | 27.9k, **37.7k**, 33.1k, 30.1k | 25.4k, 34.5k, **35.3k**, 34.8k, 34.4k |
   | 4,666,096 | 22.7k, **28.8k**, 22.1k, 21.0k | 19.9k, 27.0k, **27.2k**, 26.5k |

   Full tables are 9 to 14% faster for one test, but each test past the best count costs
   throughput, while factored tables hold flat: the tables crowd L2 on the 5070 too. Sharing one
   copy should give full-table speed with the flat curve. Scaling the factored curve by the
   single-test ratio suggests +7% at 4.67M, +2 to 3% at 3.5M, nothing at 1.93M (n = 1M was 166.5k
   full against 150.4k factored at 7, no fall-off within the counts measured).
   Done in 0.1.28: one reference-counted copy of the tables per (GPU, radix, length, low group,
   full) in the process, shared by every test in a host (`KITE_CUDA_SHARETW=0` keeps private
   copies). Release toolchain against 0.1.27, `-gpu-tests` ABBA, at kite's pick: 4.67M 29.4k to
   30.7k (+4.6%), 3.5M +1.0%, 1.93M +0.2%, 1M unchanged; past the pick the curve now stays flat
   (4.67M at 4 tests: 21.1k before, 30.0k now). Whole tests, 4 through one host: 4.67M 673.6 s to
   631.0 s (−6.3%), 3.5M 384.9 s to 384.1 s, residues identical. compute-sanitizer memcheck clean
   with 4 contexts sharing. The 4060's 32 MB L2 should gain more; 3C to measure.
2. [x] **`LPAD` gives 32-bit shared memory a 2-way bank conflict.** One pad word per 16 suits
   64-bit Goldilocks words; on `uint32_t` with C = 32, c = 0 and c = 31 land on the same bank.
   Shipped in 0.1.25 (2026-12-06), reverted in 0.1.26 (see below): no pad words in the two-prime path; the plain
   index for C = 32 (already conflict-free), their XOR swizzle `TP_SWZ` for C = 16 and the low
   group (a simulation of every access pattern gives one wavefront per warp at G0 = 11, 12 and
   Gu = 9). ncu at n = 1.93M: bank conflicts in the fused top group from about 49k to under 1.2k
   a launch, shared wavefronts 104k to 55k, but its time unchanged (11.2/15.2 µs), so the top
   group is not limited by shared memory on the 5070; the low group 126k to 100k wavefronts,
   13.1 to about 11 µs. The swizzle at C = 32 as well (their version) cost 3.9% at 1.93M with 4
   at once, from the index arithmetic. Final version against 0.1.24, both built on orca with nvcc
   13.1, ABBA, squarings a second:

   | n | one test | best at once |
   | --- | --- | --- |
   | 1,000,000 | 50.1k to 51.6k (+3.0%) | 165.5k to 164.6k (7, −0.6%) |
   | 1,927,265 | 39.6k to 40.3k (+1.9%) | 77.9k to 77.8k (4, −0.15%) |
   | 3,500,000 | 27.9k to 27.8k (0%) | 32.2k to 32.5k (3, +0.9%) |
   | 4,666,096 | 22.9k to 24.1k (+5.2%) | 28.4k to 30.1k (2, +5.8%) |

   The full-load figures at 1M and 1.93M are 20 s runs, 4 of each, and overlap. The 4060 saw 11
   to 19% on the NTT kernels; ask 3C to run this build. Without the pad words radix 3 fits the
   48 KB fusion limit at Gu = 7 too. Checked: CUDA ctest (6/6) and residues against 0.1.24 at
   1M, 1.7M, 1.93M, 3.4M, 3.5M and 4.67M, plus forced shapes at 3.5M (G0 = 8: Gu = 9, C = 16;
   G0 = 10: radix 3 fused at Gu = 7; G0 = 12) and 4.67M (G0 = 12).
   **Reverted in 0.1.26.** The release build (kite's workflow, CUDA 12.8) of the same source was
   slower: 0.1.25 against 0.1.24, both release binaries, `kite-prst -gpu-tests` ABBA on the 5070:
   1.93M one test 36.2k against 38.0k squarings a second (−4.7%), 4 at once 70.3k against 73.2k
   (−4.0%); 1M one test −4.4%, 7 at once 148.6k against 157.5k (−5.6%). Found from Andy's GPU
   benchmark run 83 (534 TeraOps an hour against 571 for run 73). nvcc 12.8 makes slower code of
   the swizzle's index arithmetic than 13.1 does. Before trying again: compare the 12.8 code for
   `k_tp` (`cuobjdump -sass`) with 13.1's, and time a 12.8 build (the release toolchain, see
   cuda-workflow.md step 8) of every variant, not only 13.1 builds.
   **Needs:** 5070 with the release toolchain; then 4060 Laptop (3C) for the gain there.
   **C = 32 part shipped in 0.1.31** (branch `cuda-small`, 2026-12-06): the 32-column top group
   indexes shared memory plainly (`tp_si`/`tp_words` in cuda_tp.cuh), with no swizzle anywhere, so
   none of 0.1.25's index arithmetic; C = 16 and the low group keep `LPAD`. The 48 KB fusion limit
   still counts the pad words: without them radix 3 also fuses at Gu = 7 (n around 7M), and that
   was 3.3% slower at the best count than the radix stage on its own, so the rule is unchanged.
   Orca builds, `kite throughput` ABBA against 0.1.30's source, at kite's count: +0.9% at 1M (7),
   +0.7% at 1.93M (4), +0.9% at 3.5M (3), +4.7% at 4.67M (2); one test +1.5%, +0.4%, +0.8%,
   +5.8%; 7M level. Release toolchain (CUDA 13.0) against the 0.1.30 release, `-gpu-tests`, fresh
   caches, ABBA, squarings a second:

   | n | one test | best at once |
   | --- | --- | --- |
   | 1,000,000 | 52.5k to 53.1k (+1.1%) | 176.5k to 180.1k (8, +2.1%) |
   | 1,927,265 | 40.5k to 41.5k (+2.3%) | 81.3k to 82.9k (4, +2.0%) |
   | 4,670,000 | 23.2k to 23.6k (+1.7%) | 30.8k to 31.9k (2, +3.7%) |

   Checked: CUDA ctest 6/6; residues identical to 0.1.30's source at the production sizes,
   Goldilocks and the forced shapes. The swizzle for C = 16 and the low group stays untried with
   the release toolchain.
3. [x] **Drop the SNAP copies on an exact backend.** `prp.c` copies x every 32 squarings for a
   round-off replay; the NTT backends never report round-off, so the copy is dead work (up to 3 MB
   D2D each time, a few percent). Also unblocks graphs over several squarings (6).
   **Needs:** 5070.
   Done on branch `cuda-nosnap` (2026-12-06), not released: no measurable gain. `-gpu-tests` times
   bare squarings and cannot see it, so whole tests were timed: 4 kite-prst tests at once through
   a host at n = 1.93M with `-proof save 512`, release toolchain, ABBA: 104.05 s against 104.3 s
   for 0.1.27, residues identical. A 1.5 MB copy every 32 squarings is under 1%, not the review's
   few percent. Released with 7.1 in 0.1.28.
4. [x] **Context setup stalls every other test.** `kite_ctx_new` uploads `c_tp_*` with
   `cudaMemcpyToSymbol`, does its copies and memsets on the legacy stream, and ends with
   `cudaDeviceSynchronize()`, so each new test in a host briefly stops the others (and would break
   graph capture in another thread). kite-prst also makes three contexts per test (probe, test,
   proof compression). Fix: constants once (`pthread_once`), create `st->s` first, async copies on
   it, `cudaStreamSynchronize(st->s)`. Small gain, once a test.
   **Needs:** 5070 (correctness with tests at once; the stall shows in an `nsys` timeline, see 1.3).
   Done on branch `cuda-graphs` (2026-12-17). The test streams are `cudaStreamNonBlocking`, so the
   legacy-stream copies never held them; what `cudaDeviceSynchronize()` did was hold the new test's
   thread until every other test's queued work had run, and fail graph capture in another thread.
   Now the stream and pace events come first in `setup`, every table upload goes through `h2d`
   (async on `st->s`, then a wait on that stream alone, so a shared table is whole before its lock
   is released), the memsets are async on `st->s`, and setup ends with
   `cudaStreamSynchronize(st->s)`. `c_tp_*` depend only on the two primes and are uploaded once
   per GPU (a bit per device under a mutex, not `pthread_once`, which would cover one GPU). Not
   changed: kite-prst's three contexts per test (probe, test, compression) cost setup time once
   per test of hours and would need `kite_prp` to take a context; `cudaFree` in `release` still
   synchronises the device when a test ends, which graph capture tolerates (thread-local mode).
   Throughput unchanged, as expected for once-a-test work: orca builds, `KITE_CUDA_GRAPH=0`, ABBA,
   1M 7 at once 175.8k/176.0k base against 175.8k/175.9k, 1.93M 4 at once 82.4k/82.4k against
   82.4k/82.2k. Release toolchain against the 0.1.36 release, `-gpu-tests`, fresh caches, ABBA:
   same count chosen (7 at 1M, 4 at 1.93M) and every rate within 0.6%.
5. [x] **Stateless `k_reduce`.** Same goal as 2.3 by a different route. Today 1 warp of 8 works the
   `i128` carry loop, `sv` takes 16.9 KB of shared memory, blocks chain through a spin on
   `flags[blk-1] == gen`, and `fold2_warp` divides an `i128` by k. Their prototype: 4 warps,
   `int64` pieces split before multiplying by k, swizzled 8 KB shared memory, a small patch kernel
   for the block carries. 4060 `kbench square` at 1.93M: 50.6 to 40.2 µs. `reduce` is 6.4 of 26 µs
   on the 5070 (1.1), the largest single-test target we can measure ourselves. Also removes the
   per-launch `gen` that stops graph capture, and the spin that 6.2 suspects in the A4000 hang.
   **Needs:** 5070.
   Done on branch `cuda-reduce` (2026-12-06), not released. One kernel still, not their two: the
   time was latency, not arithmetic. ncu at 1.93M: 86 blocks on 48 SMs, 86% of cycles with no
   eligible warp, the stalls on the load loop's global reads (about 38% of samples) and on
   barriers while 32 threads ran the i128 carry; skipping the carry, the look-back and fold 2
   together saved only 1.5 µs. Now: every load of a thread issued before its first CRT; each z cut
   into np = ceil(60/b) (Goldilocks ceil(64/b)) balanced b-bit pieces, piece i adding to digit
   j + i, so a digit's sum fits in int64 (k < 2^30); 4 consecutive digits per thread, all 256
   carrying, carries between threads by warp shuffle; the look-back and the overflow check at
   lim unchanged in meaning; fold 2 divides by k in three 64-bit steps. Block order and the
   finished count are two 64-bit device counters that only grow (launch g draws g*nb to
   g*nb + nb - 1, flags[i] == g + 1), so no kernel argument changes between launches: graph
   capture no longer blocked by `gen`. The spin on the predecessor block stays (ticket order
   means it has started). Shared memory 18.7 KB and 48 registers, so 5 blocks an SM as before (a
   22.7 KB version fitted 4 and ran 4.67M in two waves, +2 µs). Letting each warp finish on its
   own instead of at a block barrier was 8.4 against 5.6 µs at 1.93M; dropped.
   kbench `reduce`, µs: 1M 6.02 to 4.71, 1.93M 6.47 to 5.64, 4.67M 8.33 to 7.70.
   `kite throughput`, orca builds, ABBA, squarings a second:

   | n | one test | best at once |
   | --- | --- | --- |
   | 1,000,000 | 50.1k to 53.9k (+7.6%) | 166.6k to 170.7k (7, +2.5%) |
   | 1,927,265 | 39.5k to 40.9k (+3.5%) | 78.7k to 80.2k (4, +1.9%) |
   | 3,500,000 | 27.9k to 28.2k (+1.1%) | 39.0k to 39.9k (3, +2.2%) |
   | 4,666,096 | 22.9k to 23.2k (+1.2%) | 30.5k to 31.1k (2, +1.8%) |

   Release toolchain (CUDA 13.0, sm_120) against the 0.1.28 release, `-gpu-tests`, fresh caches,
   ABBA, at kite's pick: 1M 166.3k to 169.6k (7, +2.0%), 1.93M 78.6k to 80.1k (4, +1.9%), 4.67M
   30.5k to 30.8k (2, +1.1%); one test +6.5%, +3.0%, +0.9%. Checked: CUDA ctest 6/6; residues
   identical to base at 1M, 1.7M, 1.93M, 3.4M, 3.5M, 4.67M, Goldilocks at 1M, 3.5M with
   G0 = 8, 10 and 12, and 1.93M with `KITE_CUDA_FUSE=0`.
   **Needs:** 4060 Laptop (3C) for the gain there, against their prototype's.
6. [x] **CUDA Graphs.** 4060 under WSL2, one test at n = 1M: 59.4 to 24.2 µs a squaring, 4 at once
   2.5× the tests an hour. That is WSL2 launch cost (their baseline is slower at 1M than at 1.93M);
   on native Linux the 5070 saves under 1 µs a squaring (1.2). Needs 5 first, and 3 for graphs of
   several squarings. Ship behind an env flag and have 3C measure.
   **Needs:** 4060 Laptop under WSL2 (3C), or any Windows GPU user; answers 5.3 at the same time.
   Built on branch `cuda-graphs` (2026-12-17), off by default, `KITE_CUDA_GRAPH=1` turns it on.
   `cuda_square` captures a squaring's kernels (`square_launch`) on `st->s` in
   `cudaStreamCaptureModeThreadLocal` the first time each (x->g, r) pair comes up, and replays it
   with one `cudaGraphLaunch` after; up to 8 pairs a context, else it launches directly. `pace`
   moved out of `reduce_product` to `cuda_square`/`cuda_mul` so it stays outside the capture.
   One squaring a graph, not several: on the 5070 a graph is slower, so longer graphs wait for a
   card where one helps. nsys at 1M: 510 `cudaGraphLaunch` for 500 squarings, 2 graphs captured,
   4.4 ms each to instantiate. Checked with graphs on: CUDA ctest 7/7, 1203*2^90001-1 RES64
   4BE9F1953E350085 as without, 4 at once with no capture error.
   **Slower on the 5070, native Linux.** Orca builds, ABBA, squarings a second, base against
   `KITE_CUDA_GRAPH=1`:

   | n | one test | best at once |
   | --- | --- | --- |
   | 1,000,000 | 55.6k to 49.5k (-11%) | 176.7k to 167.5k (7, -5.2%) |
   | 1,927,265 | 42.3k to 40.7k (-3.8%) | 82.4k to 79.2k (4, -3.8%) |
   | 3,500,000 | 28.9k to 27.3k (-5.7%) | 40.9k to 40.6k (3, -0.7%) |
   | 4,666,096 | 24.7k to 24.3k (-1.8%) | 33.5k to 32.8k (2, -2.3%) |

   Runs of a side agree within 0.3%. About 2 µs a squaring added at one test, so a graph's kernel
   nodes start later after one another than stream launches do here; why is open (an `nsys` GPU
   timeline of the gaps between kernels, base against graph, shows where). Default stays off
   until a Windows or WSL2 card measures it; if it wins there, turn it on for Windows builds only.
   **Needs:** 4060 Laptop (3C), WSL2 and the native Windows build, `KITE_CUDA_GRAPH=1` against 0.
   **Measured by 3C-714** (2026-12-17, forum thread 120 comment 850): RTX 4060 Laptop, driver
   617.71, idle, 0.1.37 `kite-prst -gpu-tests` ABBA, squarings a second at the count picked, the
   two runs of each averaged:

   | | n | graphs off | graphs on |
   | --- | --- | --- | --- |
   | native Windows | 1M | 20.4k (1 at once) | 60.7k (4), +197% |
   | native Windows | 1.93M | 17.3k (1-2) | 30.8k (2-3), +78% |
   | WSL2 | 1M | 42.7k (6-7) | 68.1k (4-5), +60% |
   | WSL2 | 1.93M | 27.0k (4-6) | 34.2k (2), +26% |

   Without graphs native Windows gains nothing from a second test (the host cannot launch fast
   enough to keep the card busy), and WSL2's rates jump between counts; with graphs both scale and
   the runs agree within 3%. Answers 5.3 as well: the 4060's odd tests-at-once behaviour under
   WSL2 was launch cost. **0.1.38 turns graphs on by default for Windows builds and for Linux where
   `/dev/dxg` exists (WSL2's path to the Windows driver), off on native Linux** (`graph_default`;
   `KITE_CUDA_GRAPH` overrides). Checked: orca has no `/dev/dxg`, and nsys shows no graph launches
   there by default. Open: graphs of several squarings (a `square_n` hook in prp.c), which 3C
   suggests would also help native Linux; the 5070's 2 us a squaring may be per node rather than
   per launch, so measure before believing it.
   **Graphs of several squarings** (branch `cuda-graph-batch`, 2026-12-17): `KITE_CUDA_GRAPH_N=B`
   captures B squarings a graph in `kite_square_n` (new optional backend op `square_n`); default 1.
   The PRP loop on an exact backend now squares a run at once with `kite_square_n`, up to the
   block's end, the next proof point or the fault injection. `kite throughput` steps 64 squarings
   a call (was 4) so the batches fit. 5070, orca build, same binary, order 0 1 8 32 32 8 1 0,
   squarings a second, pairs averaged:

   | | 1M one | 1M 7 at once | 1.93M one | 1.93M 4 at once |
   | --- | --- | --- | --- | --- |
   | no graphs | 56.7k | 177.5k | 42.4k | 82.6k |
   | graphs of 1 | 54.0k (-4.8%) | 168.2k (-5.3%) | 40.7k (-4.1%) | 79.5k (-3.8%) |
   | graphs of 8 | 56.3k | 176.5k | 42.6k | 82.5k |
   | graphs of 32 | 56.8k (+0.2%) | 177.5k (0.0%) | 42.8k (+1.0%) | 82.9k (+0.3%) |

   So the native-Linux cost was per graph launch, not between nodes: 32 to a graph removes it,
   and lands level with stream launches, not faster. Native Linux stays on stream launches. On
   Windows each graph launch still goes through the display driver, so 32 to a graph may add to
   0.1.38's gain there. Checked with graphs of 32: 2393*2^1000000-1 and 2393*2^1927265-1 RES64 as
   base, no Gerbicz errors; kite-prst with 64 proof points at 1M, RES64 and raw certificate RES64
   (06D652B310EF6FF6) as base; CUDA ctest.
   0.1.39 left the host's tests-at-once measurement (`conc_run`, which `-gpu-tests` and the
   count choice use) squaring one `kite_square` at a time, so `KITE_CUDA_GRAPH_N` did not reach
   it; 0.1.40 has it call `kite_square_n` as the PRP loop does. At N = 1 that is the same loop.
   4060 Laptop (3C-714, 2026-12-18), 0.1.40, order 1 32 32 1, squarings a second at the count
   picked, pairs averaged:

   | | 1M batch 1 | 1M batch 32 | 1.93M batch 1 | 1.93M batch 32 |
   | --- | --- | --- | --- | --- |
   | native Windows | 59.8k | 72.8k (+22%) | 30.6k | 30.1k |
   | WSL2 | 63.8k | 68.3k | 31.7k | 31.6k |

   At 1.93M and on WSL2 the gap is inside the spread between the two batch-1 runs (WSL2 at 1M:
   68.5k and 59.2k); at 1M on Windows both batch-32 runs beat both batch-1 runs at 2 to 5 at once.
   At 3*2^16 a squaring takes twice as long, so the launch is a smaller share. 0.1.41 makes 32 the
   default wherever graphs are on by default (Windows, `/dev/dxg`); native Linux stays at 1.
7. [x] **Skip the zero slices on the first forward pass.** Digits above about P/2 are zero, so for
   radix 3 slice 2, and for radix 5 slices 3 and 4, are zero going into `tp_dft_odd`.
   **Needs:** 5070.
   Nothing to do (checked 2026-12-17). The loads are already skipped: `k_tp` and `k_tp_radix_fwd`
   read a digit only where g < lim (lim = Lw, a little over P/2), and those slices start at
   2·m2 = 2P/3 and 3·m2 = 3P/5, so no thread there loads. What is left is a few modular adds in
   `tp_dft_odd` on known zeros, in a pass limited by memory; not worth a third kernel variant.
8. [x] **Digits as 32 bits.** `x->g` and `st->r` are `uint64_t`; with b ≤ 28 an `int32_t` holds a
   balanced digit, halving the digit buffers' traffic in every pass that touches them.
   **Needs:** 5070.
   Done on branch `cuda-dig32` (2026-12-06), two-prime path only: Goldilocks uses x->g as its
   transform buffer as well, so its digits stay 64-bit. `tdig_t` (int32) digits are written by
   `k_reduce` (one 16-byte store a thread) and read by the first forward pass (`k_tp`, `tp_cols`,
   `k_tp_radix_fwd`); `mul_small` and add/sub work in 64 bits in `st->t2`, carry there, and
   narrow back (`k_narrow`); get/set widen and narrow on the host; copies move Lw digits of
   `dig_bytes`. Orca builds, `kite throughput` ABBA against 0.1.29's source, squarings a second:

   | n | one test | best at once |
   | --- | --- | --- |
   | 1,000,000 | 54.0k to 55.3k (+2.4%) | 170.7k to 173.8k (7, +1.8%) |
   | 1,927,265 | 40.8k to 42.0k (+2.9%) | 80.2k to 81.4k (4, +1.5%) |
   | 3,500,000 | 28.2k to 28.7k (+1.6%) | 39.9k to 40.3k (3, +1.0%) |
   | 4,666,096 | 23.2k to 23.4k (+0.7%) | 31.1k to 31.9k (2, +2.5%) |

   Release toolchain (CUDA 13.0, sm_120) against the 0.1.29 release, `-gpu-tests`, fresh caches,
   ABBA, at kite's pick: 1M 170.8k to 173.1k (7, +1.3%), 1.93M 79.9k to 81.2k (4, +1.6%), 4.67M
   30.8k to 31.2k (2, +1.1%); one test −0.2%, +1.1%, +1.7%. Checked: CUDA ctest 6/6; residues
   identical to 0.1.29 at 1M, 1.7M, 1.93M, 3.4M, 3.5M, 4.67M, Goldilocks at 1M, 3.5M with
   G0 = 8, 10 and 12, and 1.93M with `KITE_CUDA_FUSE=0`.
   A first prototype that changed only the two kernels measured +7 to 10% at full load. It left
   the host's digits 64-bit, tripped the bound check (flags 7) and ran on garbage: time a build
   only once its residue is right.
9. [x] **TP_P0 = 975175681** (465·2^21 + 1, prime, < 2^30, radix 3 and 5 roots): +10.7% CRT range
   for every radix, so each b step reaches a higher n. 880803841's 2^23 is unused (logm ≤ 21).
   For radix 1 only, {998244353, 1004535809} gives +20.6%.
   **Needs:** 5070 (residues; the gain is arithmetic, not timing).
   Done on branch `cuda-p0` (2026-12-07). The primes are now 943718401 (225·2^22 + 1, p0, since
   `tp_crt` needs p0 < p1) and 975175681 (p1), the largest pair below 2^30 with 15·2^21 dividing
   p − 1, and every root derives from one of order `TP_ORD` = 15·2^21 (it was 15·2^22, which
   975175681 does not have; logm ≤ 21 never needed it). The bound is 2^58.7, so k_reduce's
   pieces (|z| < 2^59) are unchanged. The wider range moves the transform down a size in three
   bands only, for k = 2393 (kbits 12; a larger k shifts them slightly lower); elsewhere b or
   nothing changes:

   | n | before | after |
   | --- | --- | --- |
   | 540,563 to 565,133 | 2^16 | 3·2^14 |
   | 2,074,689 to 2,162,578 | 2^18 | 3·2^16 |
   | 7,927,900 to 8,257,431 | 2^20 | 3·2^18 |

   Orca builds, `kite throughput` ABBA, squarings a second, one test and best of 3 to 5 at once:
   2.1M 38.2k to 42.1k (+10.4%), 69.0k to 81.9k (5, +18.8%); 1.93M unchanged (42.2k, 82.7k);
   550k 62.9k to 58.5k (−7%) for one test but 207.3k to 220.9k (5, +6.5%) at once, radix 3 at
   3·2^14 being slower alone than 2^16. Release toolchain against the 0.1.31 release,
   `-gpu-tests`, fresh caches, ABBA, at kite's pick: 2.1M 69.3k to 81.8k (4, +18.0%), one test
   37.3k to 41.5k (+11.2%); 1.93M 82.4k both (4); 1M 140.9k to 141.0k (7).
   Outside the bands, orca builds ABBA, best at once: 3.5M 40.6k both (3); 4.67M 34.2k to 34.1k
   (3, −0.3%, ranges overlap); 2.2M (b 21 to 22 at 2^18) 68.3k to 68.7k (5, +0.5%). The third
   band, n = 8,000,001: two primes forced, 12.2k to 15.6k (2, +28%), one test 11.5k to 13.5k
   (+17%); by default 0.1.31 picks Goldilocks there and the branch two primes, 13.0k to 15.5k
   (2, +19.5%), one test 12.0k to 13.4k (+12%). Checked: CUDA ctest
   6/6; residues identical to 0.1.31's source at 550,001, 564,001, 1M, 1,927,265, 2,075,001,
   2,100,001, 2,161,001, 2,170,001, 3.5M, 4,666,096 and 8,000,001, with no Gerbicz errors or retries; forced
   on the branch, G0 = 8, 10 and 12 at 3.5M, `KITE_CUDA_FUSE=0` at 1,927,265 and 2,100,001, G0 = 10
   at 2,100,001.
10. [x] **C = 16 top group on big cards.** At 1.93M the fused top group is 128 blocks, under a
    5090's 170 SMs; C = 16 doubles the blocks, halves shared memory, and lets the radix fuse up to
    Gu = 7. Overlaps with 3.1, which is the bigger change.
    **Measured 2026-12-20, not adopted: C = 16 is slower on the 5090 at every size.** Branch
    `cuda-topc16` adds `KITE_CUDA_TOPC=16` (16 columns a block at any Gu; default unchanged).
    Rented RTX 5090 on vast.ai (`vastcrunch bench`; driver 580.178.04, power limit 500 W of 575),
    CUDA 12.8 devel image, sm_120 builds of main and the branch. `kite-prst -gpu-tests 2393 n`,
    fresh caches, order base, 32, 16, 16, 32, base; squarings a second at the count kite chose:

    | n | C = 32 | C = 16 | change |
    | --- | --- | --- | --- |
    | 1,000,000 | 218.4k, 219.7k (8) | 216.2k, 216.6k (8) | −1.2% |
    | 1,927,265 | 173.4k, 172.7k (8) | 169.5k, 169.4k (8) | −2.1% |
    | 3,500,000 | 102.7k, 102.3k (7) | 96.4k, 96.3k (6) | −6.0% (−3.4% at 7) |
    | 4,666,096 | 79.8k, 79.8k (5) | 79.1k, 79.2k (6) | −0.8% |
    | 5,500,000 | 78.6k, 78.4k (5) | 75.8k, 75.9k (5) | −3.4% |
    | 8,000,001 | 49.1k, 49.1k (4) | 47.8k, 47.7k (4) | −2.7% |

    Base matched the branch's default within 0.5% at every size. With several tests at once the
    card is already full, so twice the blocks per test buys nothing and the padded (LPAD) 16-column
    layout costs. One test alone is the same at every size except 3.5M, where C = 16 was 5.4%
    faster (34.7k against 33.0k): not what production runs. Correct: RES64 D922C4B1858B921A at
    1,927,265 with C = 16 forced, on the 5090 and the 5070, matching base; ctest 7/7 on the 5070
    with it forced. Not merged; the branch stays for a 4090 (sm_89, 72 MB L2), not yet tried.
    Seen on the way: on the 5090 kite's count stops a little early. At 4,666,096 it picks 5 where 7
    gives 81.4k against 79.8k (+2%), at 5.5M 5 where 6 to 7 give +0.9%, at 1M 8 where 10 gives
    +0.5 to 1%; base and branch alike. Production runs the chosen count, so this is up to 2% on a 5090.
11. [x] **Comment 805 (thread 120), a second review.** Checked 2026-12-06 on the 5070:
    - L2 size read from device 0 in `tp_setup`: fixed in 0.1.31, it now asks the context's own
      device. Only a machine with two different GPUs could pick the wrong table size.
    - `tp_mont` in 32-bit pieces: residues right, 0.6 to 0.8% slower at every size than the
      64-bit form nvcc already handles. Dropped.
    - Uneven rows per thread in the radix loop: no gain to be had. A block has R·N·C/16 threads
      for N·C butterflies, so some threads do 6 rows at R = 3 (4 at R = 5) however they are
      spread; moving rows changes which threads wait, not the block's time.
    - Radix 3 fused at Gu = 7 once the C = 32 pad words go: 3.3% slower (see 2). Off.
    - Kernel parameter size (about 550 bytes a launch): small next to the launch. Not pursued.
12. [x] **Headroom under the coefficient bound** (2026-12-08, branch `cuda-headroom`). After 9,
    7777·2^n−1 from n = 2,280,593 to the top of the b = 22 band (2,297,218) ran two primes at
    up to 99.2% of the CRT bound. Some n failed the Gerbicz check six times running (error −3),
    and the retry at "the next larger FFT length" repeats the same b and P on CUDA, so the test
    gave up. primecrunch orca stopped on it. `choose_size` now finds the largest exact b and its
    length, then walks b down while the length and the reduction's piece count stay the same,
    and takes the first b at or under 90% of the bound (`KITE_CUDA_HEADROOM`, then `SIZE_HEADROOM`). The length never grows,
    so only b changes: 6% of two-prime sizes and 8% of Goldilocks sizes. The highest two-prime
    use left is 94.4%, at band tops where no smaller b fits the same length. Goldilocks still
    reaches 100% at some sizes (7777, n = 3,140,056, b = 24); no failure seen there yet.
    Cost: at 7777·2^2281113−1 (b 22 to 21 at 2^18), orca builds, ABBA BAAB, 20 s: 4 at once
    108.8k to 108.2k (−0.5%, ranges 108.6 to 108.9 and 108.1 to 108.3), one test −0.2%. That is
    7.9's +0.5% for b 21 to 22 at 2.2M given back, from 22/21 as many digits to carry.
    2393·2^1927265−1 (unchanged b) 154.2 both. Checked: CUDA ctest 6/6; two primes on the branch
    finish 2,280,593, 2,280,599, 2,280,605 and 2,281,113 with the Goldilocks residues (60.8 s
    against 67 s on Goldilocks); residues identical to base at 2,250,001 (two primes, b 22 to 21)
    and 786,287 (Goldilocks, b 25 to 24).
13. [x] **Loaded values had unsigned digits** (2026-12-16, branch `cuda-balanced-set-value`). The
    cause of 12's failures. `cuda_set_value` wrote digits in [0, 2^b), not balanced, while
    `size_use` bounds coefficients for |digit| <= 2^(b-1) + 2. Unsigned digits average 2^(b-1),
    so the first product after any `kite_set_limbs` (prp.c's `s->r`, checkpoint loads, the tail,
    `pp_to_num`, LLR) has middle coefficients averaging about the bound itself, and at 99.2% use
    about half of the data wraps. prp.c's `s->r` is a fixed value, so the failure repeated on
    every attempt. Now balanced on the host with a carry. The 90% headroom stays (0.5% cost);
    `SIZE_HEADROOM` became `KITE_CUDA_HEADROOM` (percent, runtime) so ctest `headroom_cuda` can
    run 7777·2^2281113−1 at 100: it passes with the fix and fails (2 Gerbicz errors) without.

## 8. Release toolchain

1. [x] **Build releases with CUDA 13.1 instead of 12.8?** Same source (0.1.26), same release
   build (`tools/build-linux-cuda.sh`, Ubuntu 22.04, static runtime) but the
   `nvidia/cuda:13.1.0-devel-ubuntu22.04` image, sm_120 only, against the 0.1.26 release, ABBA
   `-gpu-tests` on the 5070, squarings a second:

   | n | one test | best at once |
   | --- | --- | --- |
   | 1,000,000 | 46.9k to 51.0k (+8.7%) | 157.6k to 164.9k (7, +4.6%) |
   | 1,927,265 | 37.9k to 40.1k (+5.7%) | 73.3k to 77.4k (4, +5.6%) |
   | 4,666,096 | 20.9k to 22.5k (+7.5%) | 26.5k to 28.6k (2, +8.1%) |

   The cost: CUDA 13 needs NVIDIA driver 580 or newer (12.8 needs 570). With an older driver
   the runtime reports an insufficient driver, `-gpu-info` exits 1 and the client runs CPU work
   only. On 2026-12-06, 18 of the 20 CUDA machines reporting to primecrunch had a driver for
   CUDA 13.0 or newer; two did not (12.2 on an RTX 4070 SUPER, 12.8 on an A100). nvcc 13.1 still
   builds sm_75 (RTX 20 series) and up, so the GPU list is unchanged. Options: switch (those
   two need a driver update), ship both builds and let the client pick by driver version (about
   19 MB more in the Linux client), or stay. Andy's call. Not yet checked: the gain on other
   cards (needs 3C-714), and a full seven-architecture 13.1 build.
   **Decided 2026-12-06: CUDA 13.0 from kite 0.1.27, driver 580 or newer.** 13.0.2 built the same
   way, ABBA against 13.1 and the 0.1.26 release, best tests at once: 1M 158.0k (12.8), 166.8k
   (13.0, +5.6%), 164.8k (13.1); 1.93M 73.6k, 79.3k (+7.7%), 77.6k; 4.67M 26.3k, 29.1k (+10.4%),
   28.2k. 13.1 is about 3% faster for one test at 1M and 1.93M, 13.0 faster at once everywhere,
   and 13.0's PTX compiles on any 580 driver (13.1's needs a 13.1 driver). The A100 on driver
   12.8 (25 GPU tests in the week before) stops GPU work until its driver is updated; the 4070
   SUPER on 12.2 had never run a GPU test.
   **Needs:** other cards via 3C-714, to confirm the gain beyond the 5070.

## 9. From PRPS's source (2026-12-07)

Differences between PRPS 2.7 (`PRPS/src/PRPS.cu`) and kite that the items above do not cover.
Already covered elsewhere: CUDA Graphs (PRPS keeps nine, one per power of two; 2.4 and 7.6), a
carry with a separate block-carry kernel (PRPS's fold + one-block patch, the shape 7.5 measured
and kept as one kernel), primes chosen for a cheap CRT (PRPS's pair has inv(p0) mod p1 = 15;
kite chose CRT range in 7.9). PRPS's digits are unsigned, so kite's balanced digits already
have half a bit a digit more room.

1. [x] **Column twiddles from one root per column.** kite's top group reads each element's
   column twiddle from a full table (8 bytes a point and prime) or builds it from two factored
   tables (two Shoup products). PRPS (`apply_top_col_tw_1root`) loads one 32-bit root w for the
   column and builds the 16 powers a thread needs in registers: w², w⁴, w⁸, w¹⁶ by squaring, a
   base power from the bits of the thread's row, then products, about 1.5 Montgomery products a
   point. GFPS 4.8 does the same ("1 col_psi load per 16 elements"). The column tables shrink by
   2^Gu, so the full-or-factored choice and its L2 budget (7.1) stop mattering for the top group,
   and kite's passes are short of threads (2.1), so the extra multiplies may cost little.
   Compare against full tables for one test (7.1 found full 9 to 14% faster than factored) and at
   the best count. Radix twiddles in PRPS are factored by row and column (`rad_row[row] ×
   rad_col[col]`, then w², w³, w⁴ by products), the same trade.
   **Needs:** 5070.
   Shipped in kite 0.1.45 (2026-12-27). `tp_col_roots` and `tp_radix_tw`
   build the twiddles by Montgomery products from one 32-bit root a column (and one a row for the
   radix stage). It needs the
   prime as a compile-time constant (`tp_p`, one branch on `blockIdx.y` a kernel): with the prime
   read at run time, computed twiddles were 10% (1.93M) and 16% (5.5M) slower than main. With full
   tables, constant primes were slower than main for one test at 1.93M and 5.5M, so neither half
   works alone. Conditional subtractions by `min()` add about 2% (1.93M +2.6%, 5.5M +2.5%). The last
   butterfly of a level that a Shoup product follows skips its reduction (`tp_dif`'s LAZY): 0.1 to
   0.3 us a squaring for one test at 1.93M and up.
   RTX 5070, release toolchain (CUDA 13.0, sm_120) against the 0.1.43 release, `-gpu-tests`, fresh
   caches, graphs off, ABBA, squarings a second (each the mean of two, which agree within 0.7%):

   | n | one test | at kite's count |
   | --- | --- | --- |
   | 600,000 | 59.8k to 72.4k (+21%) | 253.1k to 282.9k (8, +11.8%) |
   | 1,000,000 | 52.6k to 64.4k (+22%) | 180.9k to 190.8k (7, +5.5%) |
   | 1,927,265 | 41.1k to 46.7k (+14%) | 83.2k to 89.0k (4, +7.0%) |
   | 5,500,000 | 22.8k to 25.6k (+12%) | 31.7k to 34.7k (2, +9.5%) |

   orca builds (13.1), `kite throughput`, ABBA: 3.5M +6.7% (3 at once), 4.67M +3.3% (2), 8M +19%
   and 12M +17% (2; tests an hour to one decimal). 5*2^17 (n = 5,505,534) +5.4% (2). At 8M and 12M main is also faster on two primes
   than on Goldilocks. The G0 rule still holds: at 2^19 G0 = 12 is level with 11 (+0.7% at 4.67M),
   at 3*2^18 it is 4.5% faster, and 10 is 7% slower at both 2^19 sizes.
   Checked: CUDA ctest 7/7; RES64 equal to main's at 200,001, 430,001, 600,000, 860,001, 1M, 3.5M
   and 5.5M, and to the known values at 1,927,265 (D922C4B1858B921A) and 7M (FC13AE955FF45CB9);
   equal with G0 = 8, 9 and 10, `KITE_CUDA_FUSE=0` and both table modes, at 430,001 to 1.4M.
   RTX 5090 (rented 2026-12-27, capped at 500 W, Ryzen 7 7800X3D), the same two builds, `-gpu-tests`,
   fresh caches, ABBA, graphs chosen by kite; best rate, each the mean of two that agree within 1.1%:

   | candidate | one test | best count |
   | --- | --- | --- |
   | 2393*2^600000-1 | 58.6k to 72.2k (+23%) | 369.2k to 404.1k (8, +9.5%) |
   | 7143*2^1286601-1 | 55.0k to 67.7k (+23%) | 284.0k to 326.4k (8, +14.9%) |
   | 1225*2^2200001-1 | 47.3k to 60.3k (+28%) | 177.1k to 204.5k (8, +15.5%) |
   | 1225*2^3420001-1 | 42.7k to 51.8k (+21%) | 141.7k to 154.1k (8 to 7, +8.7%) |
   | 2393*2^5500000-1 | 32.5k to 45.1k (+39%) | 88.4k to 103.6k (6 to 5, +17%) |

   At 5.5M kite chose graphs for the new build and not for 0.1.43, so that row includes graphs.
   RES64 there matches at 600k, 1M and 1,927,265 (a CUDA 12.8 build on the instance).
   3C-714 reports PRPS 3.0 36.5%, 42.4% and 17.8% faster than kite on a 5090 at the middle three, on
   whole tests with proofs (forum thread 140, comment 933). If that carries over, about 19%, 23% and
   8% remain; not measured here.
   **0.1.46: one copy of the low group, tables removed.** 0.1.45 on four more rented cards the same
   day was faster than 0.1.43 everywhere but on the RTX 4090 at n = 600k, 8% slower at 8 tests at
   once, though 14% faster for one. It was not embedded in a client release. Ablations there (0.1.43
   341k, 0.1.45 315k): each arithmetic change helped (without `min()` 295k, without LAZY 309k, primes
   at run time 288k); 96 bytes less in each launch's `tp_pow2`s 327k, and moving the radix-3 and 5
   constants out of the launch as well gained no more; constant primes in the top group only, with
   the low group one copy of its code, 369k. The likely cause is instruction cache with many tests at
   once, not measured. `KITE_CUDA_TWFULL`, `KITE_CUDA_SHARETW` and both table modes are gone:
   0.1.45's computed twiddles beat full tables or tied, and beat factored ones, but for the 3080 at
   5.5M (factored 21.2k, computed 20.6k). The Linux binary is 20.7 MB (0.1.45 28.5, 0.1.43 19.9).
   Best rate against 0.1.43, `-gpu-tests`, fresh caches, mirrored order, two runs each:

   | card | n | 0.1.45 | 0.1.46 |
   | --- | --- | --- | --- |
   | RTX 5070 | 600k | +11.4% | +10.3% |
   | RTX 5070 | 1M | +5.7% | +4.1% |
   | RTX 5070 | 1,927,265 | +6.7% | +5.4% |
   | RTX 5070 | 5.5M | +9.8% | +9.4% |
   | RTX 4090 | 600k | -8% | +9% |
   | RTX 4090 | 1,927,265 | +9% | +9% |
   | RTX 4090 | 5.5M | +11% | +10% |
   | RTX 2080 Ti | 600k | +0.1% | +8.9% |
   | RTX 2080 Ti | 1,927,265 | +24.4% | +28.6% |
   | RTX 2080 Ti | 5.5M | +9.4% | +14.0% |
   | RTX 5090 | 600k | +9.5% | +13.8% |
   | RTX 5090 | 1,927,265 | +11.5% | +9.5% |
   | RTX 5090 | 5.5M | +14.3% | +13.5% |
   | RTX 4060 | 600k, 1.93M, 5.5M | +14.7%, +11.8%, +16.3% | not run |
   | RTX 3080 | 600k, 1.93M, 5.5M | +5.8%, +12.7%, +4.1% | not run |

   A new kernel change should be timed on a 4090 at n = 600k as well as the 5070 before it ships.
2. [ ] **Pick the transform shape by timing it on the card.** PRPS times its candidate
   `(tile_log, outer radix)` per GPU and caches the winner for 24 h (`.gprps_tuning_cache`).
   kite fixes the shape by rule: G0 = 11, or 12 from logm 20 and at 3 or 5 times 2^18 (`setup` in cuda.cu), and the smallest
   length's radix. kite already times tests at once and two primes against Goldilocks per size
   (4.1, 4.3); adding G0 (10 to 12) and C (16 or 32) to that measurement would let a 5090 choose
   C = 16 (7.10) without a rule for it. Only worth it if a forced shape beats the rule somewhere:
   check with `KITE_CUDA_G0` on the 5070 first, then on a big card.
   **Needs:** 5070 to find out whether the rule is ever wrong there; 4090 or 5090 (5.4) for the
   gain.
   Checked on the 5070 2026-12-18 (0.1.41, `kite throughput`, 10 s, ABBA), after 3C-714's
   2026-12-16 audit proposed G0 = 12 from logm 19, or at logm 18 with a radix (+24% at 8M on
   their 5090). G0 = 12 against 11, squarings a second at 1 test / the best count:

   | n | shape | 1 test | best |
   | --- | --- | --- | --- |
   | 3,500,000 | 3·2^17 | −3.5% | −2.6% |
   | 4,666,096 | 2^19 | −9.5% | −5.5% |
   | 5,500,000 | 2^19 | −9.3% | −5.6% |
   | 8,000,001 | 3·2^18 | +2.6% | +7.2% (2 at once) |
   | 12,000,000 | 5·2^18 | −1.3% | +4.7% (2 at once) |

   So the rule was wrong at 3·2^18 and 5·2^18, and 12 is now used there (branch `cuda-g0-radix`);
   at 2^19 the rule was right and 3C's change would cost 5 to 9% on this card. Shape still by
   rule, not timed: the only win is at n above 6.6M.
   On a 5090 too (2026-12-20, rented, see 7.10; `kite-prst -gpu-tests`, fresh caches, ABBA ×3,
   branch `cuda-topc16` at its default): G0 = 12 against the rule's 11 at 2^19, squarings a
   second at the count kite chose (best count in brackets):

   | n | G0 = 11 | G0 = 12 | change |
   | --- | --- | --- | --- |
   | 4,666,096 | 79.6k, 79.8k, 79.7k at 5 (81.3k at 7) | 79.6k, 79.7k, 79.9k at 6 (80.3k at 7) | level (−1.2%) |
   | 5,500,000 | 78.5k, 78.5k, 78.6k at 5 (79.1k at 6) | 78.0k, 78.0k, 78.1k at 6 (78.2k at 7) | −0.6% (−1.1%) |

   So the rule is right at 2^19 on the 5090 as well, and timing the shape per card would find
   nothing to choose at the sizes production runs. The card drew 369 W of its 500 W limit at
   2917 MHz during these runs, so the limit did not shape them.

3. [x] **CRT in the inverse top group** (PRPS 3.0, `ntt_top_fused_dit_crt_relax_kernel`).
   Tried 2026-12-27 on branch `cuda-crt-fuse`, not adopted. `k_tp_inv_crt` does both primes in one
   block, then the CRT, and writes one 32-bit relaxed digit a point plus two carried pieces for each
   run of columns; `k_reduce_relaxed` then has no CRT and no shared-memory staging.
   `KITE_CUDA_CRTC=16` or `32` turns it on (digits of 20 bits and up). Residues match at 200,001 to
   1M. On the 5070, on top of item 1: one test 36.4 against 37.3 us at 5.5M and level from 1M to
   3.5M, but at the best count 0.8% slower at 1.93M (4) and 2.5% slower at 5.5M (2). A block needs
   twice the shared memory and threads, so fewer run at once, and with several tests the card is
   already full. 6 and 8 blocks an SM for the reduction, and staging it through shared memory, were
   no better. PRPS leaves its version off by default from 96 SMs up.
4. [x] **Block carries added by the next forward pass** (PRPS 3.0's absorber). Not tried. It assumes
   a carry stops within a few digits, which real primes break (their last residues are all ones or
   all zeros), so PRPS runs the last 64 squarings another way and keeps snapshots to roll back to.
   7.5 put the most it could save here under 1.5 us on the 5070.

## 10. Fewer instructions a squaring (2026-12-27)

Counters on orca's 5070 (0.1.46, `nsys --gpu-metrics-devices=0`, best tests at once at n = 1.93M,
5.5M and 10M): GPU 100% busy, 63 to 64% of issue slots used, DRAM all but idle to 5.5M (15% writes
at 10M), and the card at its 250 W limit with the clock down from about 2,900 to 2,500 MHz. The limit is
arithmetic and power, not memory.

1. [x] **Three primes** (branch `cuda-three-primes`, `src/cuda_tp3.cuh`). With 420*2^21 + 1 as a
   third prime a digit holds 36 or 37 bits, not 21 or 22: about 0.6 of the points, three residues
   each. Against two primes that is 0.75, 0.90, 0.94 or 1.0 of the residues, depending on where n
   falls among the lengths. Digits are 64-bit. `k_reduce3` adds both halves of fold 1 in 128 bits
   and cuts the sum once, which made the carry cost what two primes' does; the first version cut
   each half and was 5 to 10% slower overall. `cuda_init` times three primes where they take at
   most 0.92 of the residues; `KITE_CUDA_FIELD=tp3` forces them.
   Rented 5070s (250 W), release toolchain, `-gpu-tests`, graphs off, fresh caches, mirrored
   order, two runs each; best rate, thousand squarings a second:

   | n | residues | 0.1.46 | three primes | change |
   | --- | --- | --- | --- | --- |
   | 1,150,000 | 0.75 | 158.9 | 186.8 | +17.6% |
   | 4,400,000 | 0.75 | 36.9 | 46.0 | +24.5% |
   | 8,600,000 | 0.75 | 17.1 | 22.0 | +29.0% |
   | 11,000,000 | 0.75 | 11.8 | 15.4 | +30.3% |
   | 3,200,000 | 0.90 | 53.1 | 56.1 | +5.7% |
   | 1,300,000 | 0.94 | 158.1 | 146.0 | -7.7% |
   | 5,500,000 | 0.94 | 35.2 | 32.7 | -7.2% |
   | 10,005,806 | 0.94 | 16.6 | 15.8 | -5.2% |

   Two primes in the same build are within 0.3% of 0.1.46. (The index of the prime has its own type
   with three, `tp_q3`: a three-way choice shared by both had cost two primes 4 to 5%.) Left to choose, kite
   took three primes at 740k, 4.4M and 5.6M and two at 10M.
   Checked: CUDA ctest with `KITE_CUDA_FIELD=tp3`, 6/6 (headroom_cuda is about two primes, and
   passes as usual); RES64 equal to two primes' for k = 7 to 1073741789, n = 200,001 to 610,000,
   radix 1, 3 and 5 forced, `KITE_CUDA_FUSE=0`, G0 = 8; known values at 600k and 1M. The first version also matched at 1,927,280.
   Other cards (rented, release toolchain, kite choosing graphs, best of two mirrored runs, thousand
   squarings a second, 0.1.46 then three primes):

   | n | RTX 4090 | RTX 5090 | RTX 2080 Ti |
   | --- | --- | --- | --- |
   | 600,000 | 376.5, 334.4 (-11%) | 407.1, 418.9 (+3%) | 129.6, 129.9 (0%) |
   | 1,150,000 | 265.8, 253.9 (-4%) | 323.6, 320.8 (-1%) | 74.1, 82.4 (+11%) |
   | 3,200,000 | 98.0, 121.5 (+24%) | 147.0, 151.7 (+3%) | 28.3, 29.6 (+4%) |
   | 4,400,000 | 73.9, 96.6 (+31%) | 103.0, 120.5 (+17%) | 16.7, 22.7 (+36%) |
   | 8,600,000 | 34.7, 46.0 (+32%) | 46.0, 58.9 (+28%) | 8.1, 10.5 (+30%) |
   | 11,000,000 | 22.0, 29.8 (+36%) | 33.3, 42.7 (+28%) | 5.9, 7.7 (+31%) |

   **The choice.** One test alone does not fill a large card: on the 5090 at 4.4M it timed both at
   28.7 us, so kite kept two primes and lost the 17%. `kite_cuda_best_tests` now sweeps the counts for
   both and the better rate decides (`tests-at-once` in cuda_field.txt); `cuda_init`'s one-test timing
   only says which goes first, or decides where the tests at once are never asked for. It chose the
   faster at 600k, 1.15M, 3.2M, 4.4M and 10M on all three cards. A new size takes 20 to 42 s to
   measure, once.
   **Checked:** the 36 residues in tests/reference_residues.txt (primecrunch's, n = 600k to 10M), with
   `KITE_CUDA_FIELD=tp3` through `tools/check-residues.sh`, half on the 4090 and half on the 5090; on the 2080 Ti
   600k, 1M and 4,400,006 (against two primes); the CUDA ctests, known residues with two and with three. No residue
   check above 10M: primecrunch has no composite Fermat residues there yet.
   **Needs:** a Windows build; the same choice check from primecrunch's client.
2. [ ] **A radix-7 stage** would shorten the two-prime transform for 18% of n from 600k to 12M, 2.3%
   on average (counted, not built). Worth recounting on top of item 1.

## 11. Many small tests on big cards (0.1.48, 2026-12-28)

At n = 600k a 4090 or 5090 needs about 20 tests at once, and 0.1.47 lost most of the card to the work around the squaring.

1. [x] **Hardware queues.** CUDA gives a process 8, so a ninth test shared one. kite asks for 32.
2. [x] **Memory, streams and graphs kept between tests**, and launch graphs with buffers of their own
   ([results](results/reuse-2026-12-28.md)).
3. [x] **Each power of the proof stage as one launch graph** ([results](results/proof-powers-2026-12-28.md)).
4. [x] **A race in `load_times`** that could abort the host when several tests started together. In 0.1.47 too.
5. [x] Release builds, 0.1.47 against 0.1.48, in the order old, new, new, old. Best squarings a second from `-gpu-tests`:

   | card | n | 0.1.47 | 0.1.48 | tests at once |
   | --- | --- | --- | --- | --- |
   | RTX 5070 | 600,002 | 313,884, 316,172 | 399,764, 399,915 | 8, 16 |
   | RTX 5070 | 1,000,000 | 186,080, 185,586 | 186,902, 187,130 | 7, 8 |
   | RTX 5070 | 1,927,265 | 89,468, 89,361 | 89,184, 89,091 | 4, 4 |
   | RTX 4090 | 600,002 | 376,824, 374,934 | 683,498, 675,843 | 8, 21 to 22 |
   | RTX 4090 | 1,927,265 | 186,862, 184,546 | 193,725, 192,729 | 7 to 8, 11 |

   Whole tests with proofs at n = 600k on the 4090: 3.14 and 3.19 s a test with 0.1.47 (8 at once), 1.25 and 1.12 s
   with 0.1.48 (21 at once).
6. [ ] The first seconds of a set of tests, before every test is squaring, leave a big card partly idle.

**Needs:** a run on Windows, where launch graphs are on by default.

## 12. The carry, and tests at once (2026-12-29)

[Kernel times against PRPS 3.0](results/kernels-prps-2026-12-29.md) on a 5070 and a 3070.

1. [x] **Tests at once within 1% of the best, not 3%** (`COUNT_MARGIN`, 0.1.49): +1 to 2% on the 5070 at four of five sizes, no change
   on the 3070. Each test takes longer.
2. [x] **Find what a faster carry could gain with several tests at once.** Timing-only builds on a 5070: not waiting for the
   block before gains 0.3 to 0.7%, so 9.4's deferred carry is not worth it for the wait. Dropping the block tickets, ready
   flags, last-block count and fold 2 as well gains 5 to 6%, at least PRPS's lead at 1.9M and 10M and close to it at 1.29M.
3. [x] **Block carries and fold 2 in a small launch after `k_reduce`.** Not adopted (branch `cuda-carry-patch`): +1.7% at 600k,
   +1.4% at 1.29M, nothing at 1.9M and 10M. The last-block count and fold 2 cost 3 to 5%, tickets and waiting 1 to 2%.
4. [ ] **Fold 2 inside a kernel that already runs**, such as the start of the next squaring. At most 3 to 5%. First time the
   last-block count and fold 2 apart. The last squaring needs its own handling.
   **Needs:** 5070, then a 4090 at 600k.

## 13. Fewer instructions in the inverse transform (2026-12-30)

1. [x] **Lazy reduction in `tp_dit`** (0.1.50, [results](results/lazy-inverse-2026-12-30.md), branch `cuda-lazy-inverse`): with two primes +2.8
   to 3.6% on the 5070 and +2.1 to 3.0% on a 4090, with several tests at once; with three primes about 1% or less.
   Known residues to n = 10M and `ctest -R cuda` pass on the 4090. **Needs:** Windows.
2. [x] **8 digits a thread in `k_reduce3`.** Not adopted, patch kept with the results. +1.9 to 3.0% on the 5070 together with 1, but on a
   4090 it is 6 to 28% slower at the same count from 4 to 24 tests at n = 600k and only wins (+3 to 4%) with 28 or 29. At 5.5M it loses 0.5%.
   With two primes it gained nothing.
3. [ ] **Fold 2 by a stored reciprocal.** It does six 64-bit divisions by k every squaring, and k is fixed for a test. Try it before
   12.4, which moves fold 2 elsewhere.

## 14. A spoiled measurement of tests at once (2026-12-30)

1. [x] **Measure each size a second time, and search further** (0.1.51, branch `gpu-tests-recheck`). With another program on an
   RTX 5070 for 5 s of the measurement, 0.1.50 picks 6 or 7 tests at n = 600k instead of 17 or 18, a third less work, and
   keeps that until the next version. An RTX 4070 SUPER in production stayed at 4 where two like it took 9 and 13.
   - `-gpu-tests K N again` measures a size a second time, once, an hour or more after the first, and the better sweep stays.
     Only when asked: the running tests have to finish first, which a benchmark must not have in its timed part.
   - A sweep whose better rates are still rising at its last count now goes on. With 48 busy CPU threads for 6 s it
     picked 16 and 18 where 0.1.50 picked 14 twice. On a quiet machine both builds pick the same at 600k, 1.93M and 5.5M.

## Outside kite (primecrunch)

These distort the GPU numbers but are fixed in primecrunch, not here.

- [ ] The benchmark throughput phase is about three rounds of tests, and its last minute runs one
  or two tests at around 200 TeraOps an hour, which counts against the score. Needs more rounds,
  or the clock stopping when the GPU first runs out of work (with credit for partial tests). Since
  SpreadTail (v3.7.7) CPU runs lose a median 2% to it; GPU runs lose 3 to 6%, and 14% on run 64,
  which had only 6 tests. Andy's call.
  Since #1380 (no measuring inside the timed phase): run 90 on the 5070 lost about 0.3%. The
  5090 (runs 88 and 89) still loses 3.5 to 6%: 7 slots, 21 tests largest first, and kite's count
  at n around 1.9M is 5, so `fillGPU` (it takes only the head of the queue) ran rounds of
  5, 7, 7 and 2. Proposed: in the benchmark only, fill a round's spare room from the back of the
  queue. Not built.
- [x] GPU benchmark runs reported `utility` as PRST, not kite. Fixed in primecrunch #1381: the run
  and leaderboard queries use `sp_job_utility`, so a GPU run reads "kite (GPU)".
- [x] A machine's first GPU benchmark measured tests at once for each new size inside the timed
  window (run 65 against 67 on the 4060). Fixed in primecrunch #1380: `gpuBenchMachine.Calibrate`
  asks for one n in every 10k bucket of the run's range before the timer starts.
