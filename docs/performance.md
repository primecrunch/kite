# Performance

Measurements of kite, with the machine, version and date of each. Older rows are kept as a history
and were not remeasured on the current version. The GPU prototype mentioned in the Apple Silicon
sections is the Metal one in `gpu/`, not the CUDA backend.

## NVIDIA GPUs

Squarings a second with as many tests at once as kite picks for the card, measured 2026-12-20 on the
0.1.43 code ([cuda-todo.md](cuda-todo.md) 4.5; the better of graphs on and off). A test of k·2^n − 1
takes about n squarings, so tests an hour is about 3600 × rate / n.

| n | RTX 5070 | RTX 4090 (i7-7700 host) | RTX 5090 (Ryzen 7800X3D host) |
|---|--:|--:|--:|
| 600,000 | 266.5k | 334.8k | 328.0k |
| 1,000,000 | 183.1k | 265.7k | 281.6k |
| 1,927,265 | 85.4k | 159.4k | 197.6k |
| 3,500,000 | 41.4k | 82.1k | 104.3k |
| 5,500,000 | 33.7k | 63.6k | 79.0k |
| 8,000,001 | 17.1k | 38.1k | 48.3k |
| 12,000,000 | 9.1k | 19.2k | 27.8k |

## kite vs PRST (Apple Silicon)

`tools/kite-bench.sh` runs both programs on the same Fermat and LLR tests, one test alone and
then one per core, checks the residues and writes a Markdown report. Each release carries a
copy that downloads kite and PRST 14.0 and checks their SHA-256s:

```sh
curl -fsSLO https://github.com/primecrunch/kite/releases/latest/download/kite-bench.sh
sh kite-bench.sh
```

| Machine | Test | 1 test: PRST / kite | All cores: PRST / kite | kite vs PRST |
|---|---|---|---|---|
| M4 Pro (10P+4E), quiet, 2026-10-16 | Fermat 9357·2^650001−1 | 91.3 s / 73.1 s | 345/h / 410/h (14 tests) | 1.25× alone, 1.19× all cores |
| | LLR 4299·2^522773−1 | 131.6 s / 47.9 s | 237/h / 655/h (14 tests) | 2.75× alone, 2.76× all cores |

That table is at n ≈ 650K. At primecrunch's current sizes, with every core busy (one test per
core, as primecrunch runs), `tools/load-bench.sh` gives kite against PRST in tests per hour
(0.1.10, 2026-10-18; `results/load-bench-2026-10-18-*-0.1.10*.md`):

| Test | kite FFT / PRST FFT | M4 (4P + 6E), 10 tests | M4 Pro (10P + 4E), 14 tests |
|---|---|--:|--:|
| 1021·2^2300003−1 | 160K / 160K | 1.02× | 1.13× |
| 6073·2^2290815−1 | 175K / 192K | 1.06× | 1.10× |
| 2009·2^3322280−1 | 240K / 240K | 0.99× | 1.01× |
| 6767·2^3322174−1 | 256K / 256K | 0.96× | 0.99× |
| 999·2^4000000−1 | 270K / 288K (0.1.12) | 1.02× | 1.03× (288K) |
| 6119·2^4838048−1 | 384K / 384K | 0.97× | 1.00× |
| 4813·2^5500155−1 | 400K / 400K (0.1.12) | 0.98× | 0.94× (432K) |

The M4 Pro column is ABBA (kite, PRST, PRST, kite), since its clocks fall ~30% over minutes of
full load. With 0.1.8 the same rows were 0.65–0.93×: the normaliser's 6 MB table did not fit the
cache with a test on every core (`large-fft-plan.md`). PRST is ahead where gwnum runs a
shorter FFT: it runs ~0.3 bits per word closer to the round-off limit, not with a more accurate
transform (journal, 2026-10-18). Since 0.1.12 kite does the same: a squaring over 0.40 is redone
carefully at the same length, so Fermat lengths sit up to 0.15 bits per word past the fit
(`kite_edge_bpw`), and the two rows marked 0.1.12 moved to 270K and 400K (M4 column, ABBA).

PRST 14.0.1888 runs under Rosetta. On LLR kite does half the work for a prime: PRST computes
the Lucas U and V sequences together so that a Gerbicz–Li check can verify them, kite computes
V alone and confirms a composite result with a second run (see `prst-compat.md`).

## Reference benchmark

```sh
tools/bench.sh
# 9001*2^662695-1  ok  74.6s  reference 195s (primecrunch fermat job on wolf (darwin/arm64))  speedup 2.61x
```

`tests/benchmarks.csv` lists numbers with known residues and reference times. The script runs
the full Gerbicz-checked test, checks the residue, and reports the speedup.

### Speed history

9001·2^662695−1, full Gerbicz-checked Fermat test on a quiet M4 Pro. µs/squaring is the full
test time divided by n. Throughput is complete concurrent single-thread tests, timed end to end:
10 on the P-cores, and 14 on all cores (P + E; "—" where it was not measured). Each row adds
one improvement; details are in `journal.md`. Each figure is one round of tests (~2 minutes)
started on a cool machine. The machine is a 16" MacBook Pro: under sustained load its clocks drop
~10% as thermal pressure rises, and 14 tests sustain ~372 tests/h at `3631fc5` (25-minute run,
2026-10-12). The first 14-test measurement at `3631fc5` read 408 tests/h with `duetexpertd`
holding a core; the quiet rerun gave 423.

| Version | Commit | FFT | One core | µs/squaring | 10-test throughput | 14-test throughput |
|---|---|---|---|---|---|---|
| prst (gwnum via Rosetta 2), for reference | — | 49152 | 90.2 s | 136 | 283–307 tests/h | 329 tests/h |
| First NEON build | `10b8039` | 51200 | 91.6 s | 138 | 298 tests/h | 321 tests/h |
| Exact fixed-point IBDWT weights (shorter FFT) | `9dca186` | 49152 | 85.7 s | 129 | 295–313 tests/h | — |
| Row transpose fused into the row FFT | `3780a4b` | 49152 | 80.3 s | 121 | 336–340 tests/h | — |
| In-place normaliser, tangent DIT twiddles, tuned stage order | `3631fc5` | 49152 | 74.6 s | 113 | 371 tests/h | 423 tests/h |

GPU prototype (`gpu/`, on hold): `gpu/gpu_prp.m` runs complete Gerbicz-checked tests on the GPU,
173 tests/hour alone for 9001·2^662695−1 with 64 in flight. On this MacBook Pro, running it
alongside the CPU tests loses throughput: within a minute macOS caps the P-cores at 1800 MHz and
~5 W to give the GPU its power, and the combination sustains ~244 tests/hour against ~372 for the
CPU alone. The +22% from 30 s squaring-rate samples measured the first minute, before the cap.
On a desktop it pays: an M4 Mac (4P + 6E, 10-core GPU) holds ~27 W for the package, and for
25 minutes 9 CPU tests + the GPU gave 183 + 70 = 253 tests/hour against 224 for 10 CPU tests
alone (+13%), P-cores 3460 → ~2920 MHz, thermal pressure Nominal throughout; 10 CPU tests + the
GPU gave 179 + 67 = 246. The prototype has one length (32768), so production sizes are untested.

## Measured (M4 Pro, 10P+4E, quiet machine)

| number | FFT | config | time/squaring | per test |
|---|---|---|---|---|
| 9357·2^369717−1 | 26880 | 1 thread | 64.3 µs | 24 s |
| 9001·2^662695−1 | 49152 | 1 thread | 113 µs | 74.6 s |
| 9001·2^662695−1 | 49152 | 10 tests × 1 thread | — | 371 tests/hour (97 s each) |
| 9001·2^662695−1 | 49152 | 14 tests × 1 thread (P+E), first round | — | 423 tests/hour (119 s each) |
| 9001·2^662695−1 | 49152 | 14 tests × 1 thread (P+E), sustained 25 min | — | ~372 tests/hour (~135 s each) |
| 9001·2^662695−1 | 49152 CPU, 32768 NTT on GPU | 13 tests × 1 thread + GPU prototype, sustained | — | ~244 tests/hour (85 CPU + 159 GPU) |
| 9001·2^662695−1 | 32768 NTT on GPU | GPU prototype alone, 64 numbers in flight | 30.6 µs | 173 tests/hour |
| 9357·2^369717−1 | 26880 | 10 tests × 1 thread | 74 µs each | 1314 tests/hour |
| 9357·2^369717−1 | 26880 | 14 tests × 1 thread (P+E) | 97 µs each | 1405 tests/hour |
| 69·2^24612729−1 | 1638400 | 1 thread | 6.5 ms | 45 h |
| 69·2^24612729−1 | 1638400 | 10 threads | 0.77 ms | 5.3 h |

The 9001·2^662695−1 throughput rows are complete tests with checked residues (2026-10-12). The
GPU path (`gpu/`) is a prototype on hold: a complete squaring mod k·2^n−1 (4-prime integer NTT,
Garner CRT, Montgomery reduction with R = 2^n) with Gerbicz checks and checkpoints, at one
transform length (32768).

## Measured at production sizes (0.1.10)

M4 (4P + 6E), one core, `kite time --iters 3000` (2026-10-18): 6767·2^3322174−1 at 256K 0.689 ms
per squaring (stage order 3; order 0 0.719), 2009·2^3322280−1 at 240K 0.665 ms, 4813·2^5500155−1
at 432K 1.267 ms. Phase split at 256K, µs per squaring, 1 → 10 tests: p1 inverse 133 → 302,
normalise 113 (pattern records; 190 compressed, 102 full table), p1 forward 124 → 231, p2 rows
in 42 → 112, p2 stages 110 + 94 → 205 + 196, split 71 → 117. The FP-bound phases slow 1.64× with
every core busy (clocks and E-cores); the rest is memory.

Every core busy, tests per hour (`tools/load-bench.sh`): M4 at 2009·2^3322280−1 8.3 (PRST
8.4), 6767·2^3322174−1 7.8 (8.2); M4 Pro, sustained, 12.5 (12.4) and 11.1 (11.2).

At n ≈ 370K, splitting a test across threads loses throughput (5×2 gives 892 tests/hour, 1×10
gives 510), so run one test per core. For record sizes, run one test across all P-cores.
`kite throughput` measures the best split for a given size.

## SME (M4) — measured, not used by default

`--backend sme` runs the pass-1 radix-8 column stages on the SME unit. Each stage becomes 8×8
complex matrix products (FP64 FMOPA), with the twiddles folded into per-j matrices
(`kite_sme_r8`). It is correct (GMP and primecrunch tests pass), but it is slower end to end:

- The FMOPA rate is 492 GFLOPS from one core. A radix-8 stage needs 32 outer products per
  8-point × 8-lane item, which gives 0.85 cycles/point against 1.3 for NEON in isolation.
- The SME unit works from L2. Handing a group between NEON (normalisation) and SME (FFT) costs
  about 400 ns per 8 KB group each way, about 28 cycles per cache line. Normalising in
  streaming mode is not an option because streaming-SVE vector arithmetic runs at about 15
  GFLOPS.
- Result: 96 µs per squaring against 72 µs for NEON at FFT 28672 (35.6 s against 26.7 s for
  9357·2^369717−1). The unit is also shared by the 5 cores of a cluster, so throughput mode
  cannot gain from it either.

The probes are in `tools/sme_probe.*`, plus `kbench 4.49 sme` and `kbench 4.49 handoff`.
