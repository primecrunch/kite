# Testing kite

kite's test suite checks each of its engines against answers worked out in advance by
[GMP](https://gmplib.org), slow arithmetic that shares no FFT code with kite. This page says how to run it,
what each test does and on what, how the answers were made, and what the suite does not cover.

## Running it

```sh
tools/test.sh             # build kite and test every engine this machine has
tools/test.sh --long      # with the long tests too, as before a release
tools/test.sh NAME...     # the same on other machines, over ssh
```

It works on macOS and Linux and needs bash, CMake 3.20 or later, Python 3 and a C compiler. GPU tests
need the CUDA toolkit with `nvcc` on the `PATH`. GMP is not needed, as its answers are in the repository.
On x86-64 the script downloads gwnum's source from mersenne.org the first time and builds it
(`tools/get-gwnum.sh`), which also takes a C++ compiler. The version and its SHA-256 are in
`tools/gwnum-version.txt`.

Everything is built in `build-test/`, so your own `build/` is left alone. The last lines say what was tested:

```
neon: not tested, this is not Apple Silicon
sme: not tested, this is not Apple Silicon
gwnum: tested, 6 of 6 passed
cuda: not tested, no CUDA compiler
c2p: tested, 5 of 5 passed
PASSED on myserver
```

The exit status is 0 only if every test passed. Read the engine lines as well: a missing compiler also
means a missing engine, and on your own machine that is not a failure.

| Machine | Tests | Time |
|---|---|---|
| Mac with an M4, with `--long` | 45 (39 without) | 35 minutes |
| Core Ultra 7 270K Plus and RTX 5070 | 56 (66 with `--long`) | 15 minutes |
| the same, without CUDA | 31 (35 with `--long`) | 3.5 minutes |
| 2018 MacBook Pro, i5-8259U | 31 (35 with `--long`) | 14 minutes |

With an otherwise idle RTX 5070, `--long` adds about 35 minutes for each of the GPU's three arithmetics.

### On Windows

```powershell
tools/test-windows.ps1          # build kite and test gwnum and the portable C
tools/test-windows.ps1 -Long    # with the long tests too
```

It needs Visual Studio 2022 with the C++ tools and clang-cl, CMake, Python 3 and Git, whose bash runs the
shell scripts. gwnum comes ready built in its source zip. The script does not test CUDA, and it cannot be
started from another machine with `tools/test.sh NAME`.

### On other machines

Copy [`tests/machines/example.sh`](../tests/machines/example.sh) to `tests/machines/NAME.sh` and fill in the
ssh name. git ignores every file there but the example. A machine file can also have:

- `must_run`: engines that have to be tested. If one is missing, the run fails. Use this for a machine you
  rely on for an engine, so that a broken driver does not pass as "not tested".
- `pre_run` and `post_run`: commands to run there before and after the tests, such as stopping a program that
  uses the processor and starting it again. The build comes before `pre_run`, to keep the gap short.

The script copies your working tree over, changes included, and builds and tests it there. The tests and
`post_run` run on that machine by themselves, so they finish if the connection drops. Ctrl-C stops the
tests, and `post_run` is still done. Tests run at low priority (`nice`).

### One test, or part of one

After a build, `ctest` runs tests by name or by engine:

```sh
cd build-test
ctest -N                               # list them
ctest -L neon -LE long                 # one engine, without its long tests
ctest -R reference_sme --output-on-failure
```

The engine labels are `neon`, `sme`, `gwnum`, `cuda_tp`, `cuda_tp3`, `cuda_gold`, `c2p`, `ref` and `auto`.
The other two labels are `long` and `timed`. `-L` takes a pattern, so `-L cuda` is all three GPU arithmetics.

The test programs also run by themselves, on any backend and any part of a file. Set `KITE_FFT_TIMES` as
here, or kite may choose other FFT lengths from your own `~/.kite/fft_times.txt`:

```sh
export KITE_FFT_TIMES=built-in
build-test/test_reference tests/reference.csv neon 8 20000       # 8 at a time, n up to 20,000
build-test/test_reference tests/reference.csv auto 4 99999 1/8   # the first of 8 parts
build-test/test_fft_lengths tests/fft_lengths.csv sme 4          # every FFT length on SME
KITE_CUDA_FIELD=gold build-test/test_stop tests/reference.csv cuda
```

They write their files in the folder you run them from and remove them afterwards.

### When a test fails

The line starting `FAIL` names the number, the engine and the step, with the answer wanted and the one it got.
For an FFT length it also has the length and the largest round-off. To repeat one number by itself, give the
program a file with only that line:

```sh
grep '^1769472,' tests/fft_lengths.csv > one.csv
KITE_FFT_TIMES=built-in build-test/test_fft_lengths one.csv neon
```

| What fails | Where to look first |
|---|---|
| one length in `fft_lengths` | the code or twiddles of that length's shape |
| many lengths on one engine | that engine's kernels, carry or weights |
| `reference` on every engine | the code they share: the Fermat and LLR tests, proofs |
| `stop` only | checkpoints and restarts |
| `repeat` only | memory used before it is set, or the order threads run in |
| `proof files`, with the residue right | the proof's products or certificate |

The full output is in `build-test/ctest.log`, on the machine that ran the tests.

## The engines

| Engine | Arithmetic | Tested on |
|---|---|---|
| `neon` | floating-point FFT, Apple Silicon's NEON units | any Apple Silicon Mac. kite's own choice there |
| `sme` | the same FFT on the SME units | M4 and later |
| `gwnum` | gwnum's floating-point FFT | x86-64. kite's own choice there |
| `cuda_tp` | whole numbers modulo two primes below 2^30 | an NVIDIA GPU |
| `cuda_tp3` | the same with three primes | an NVIDIA GPU |
| `cuda_gold` | whole numbers modulo one prime, 2^64 − 2^32 + 1 (Goldilocks) | an NVIDIA GPU |
| `c2p` | the NEON engine's algorithm in portable C | every machine, on small numbers: it is 20 to 50 times slower |
| `ref` | a plain FFT in portable C | every machine, arithmetic only |
| `auto` | whichever kite picks by itself | every machine, n up to 5,000 |

On a GPU kite normally times the arithmetics and keeps the fastest, so which one runs depends on the card and
the day. The tests set `KITE_CUDA_FIELD` to give each its turn, or a fault in one could go unseen on the test
machine and give wrong results on another card.

## How the tests work

**Every answer comes from GMP.** `tools/make_reference.c` and `tools/make_arithmetic.c` do the same sums with
GMP's big integers. They share only `md5.c` and the code that picks the numbers with kite. An answer never
comes from a kite run, or a bug in kite would be recorded as correct. Where an answer can also be checked
against PRST, the two agree.

**Answers are kept as hashes.** A residue is usually reported as its last 64 bits (RES64), and that is checked.
The tests also compare an MD5 of whole numbers, so one wrong bit anywhere shows. For a proof it is one MD5 of
all its files, one after the other. Those files hold the complete state of the test at 17 or 513 points.

**Numbers are chosen to be hard.** At each FFT length the number is close to the largest kite allows there,
where the round-off is greatest. The value being squared is as long as the number itself. A Fermat test
starts at 3, so its first squarings would say little.

**Errors are put in on purpose.** kite's own error checks are also tested: a test has a value corrupted part way
through, and must notice, go back, and still reach the right answer.

**Nothing depends on the machine or the clock.** The same build runs the same sums every time:

- FFT lengths come from kite's built-in times, not from a tuning file.
- Every other `KITE_` variable you have set is ignored (with CMake before 3.22, only by `tools/test.sh`).
- Random numbers have fixed seeds.
- Tests are stopped and "killed" at set iterations.

Three tests are the exception, labelled `timed`. They send real signals to `kite-prst`, which arrive at a
slightly different iteration each run.

**Refusals are counted, not hidden.** NEON, SME and the portable C may have no FFT short enough for n below
1,500. Nor may gwnum below 600, or below 2,500 when k is over 16 million. gwnum's licence rules out Mersenne
numbers (k = 1). Those are reported as skipped. Any other refusal is a failure, and `auto` may refuse nothing:
where gwnum has no FFT, kite uses the portable C.

**The portable C has one allowance.** kite's limits on n were fitted to the NEON engine, and at a few lengths the
portable C has more round-off. If it is wrong at a length with a round-off over 0.40, where a real test would
have moved to a longer FFT, the test reports "over the round-off limit" and goes on. It fails if more than one
number in 20 does that. The fast engines get no such allowance.

## The tests

### For each engine

Each name ends in the engine, such as `reference_neon`.

| Test | What it does | What it is for |
|---|---|---|
| `arithmetic` | every operation kite has (load, square, multiply, add, subtract, powers, LLR steps) on 40 numbers, with 28 checks on each | the basic operations, at full and at loose FFT lengths, in all four orders of the FFT's stages |
| `arithmetic_threads` | the same with 3 or 4 threads (NEON, SME, gwnum) | work split between threads |
| `fft_lengths` | 500 squarings at every FFT length kite can use up to n = 20 million: 479 lengths, and five more numbers for the GPU | a fault in one length, which no test at another length can see |
| `fft_lengths_variant` | the same with the arithmetic a GPU test is checked with | the second opinion has to be right too |
| `reference` | every tenth number of `reference.csv`, 235 in all, n from 301 to 98,000: see below | whole tests, from the start to a verified proof |
| `stop` | 28 numbers, stopped or killed at five places each and run again | checkpoints: nothing lost but the last block, and the same answer |
| `repeat` | 20 numbers, each run twice on 1, 2 and 4 threads (no more than the machine has cores) | the same round-off to the last bit, the same redos and the same files |
| `reference_all` (long) | all 2,348 numbers, 402 of them prime | as `reference` |
| `full_size` (long) | whole tests with proofs at n = 600,002, 1,000,011 and 2,054,769 | the sizes primecrunch tests. The last is one that kite 0.1.31 got wrong on a GPU |

`c2p` has the first, `fft_lengths`, `reference`, `stop` and `repeat`, with n up to 10,000 and lengths up to
20,000. `ref` has `arithmetic` only, and `auto` has `reference` only.

**What `reference` does with each number:**

1. A Fermat test that saves a proof with 16 points. The residue and every file of the proof must be GMP's. The
   proof's steps use two FFT lengths between them.
2. The same test at the next FFT length, stopped half way and resumed from its checkpoint.
3. The same with an error injected. It must be caught, and the residue still be right. From n = 512 this one
   saves 512 points, as primecrunch's tests do, and its proof is checked in the same way.
4. An LLR test, with an error injected in every eighth number.

**What `stop` does:** a clean stop must save the block it reached. A kill leaves only the files on the disk at that
moment. An error just before a kill, which no check has seen yet, must be caught after the restart. A proof
stopped part way must carry on from the products already made. LLR tests are stopped and killed too.

### For kite as a whole

These run once on each machine, on the engine kite picks there: NEON, gwnum or the portable C. The three `timed`
tests are left out on Windows, which has no such signals. `stop` covers the same restarts there.

| Test | What it does |
|---|---|
| `known_residues`, `known_residues_threads` | 12 residues from GMP, up to n = 100,000. The second uses 2 threads |
| `known_residues_long` (long) | those, 14 from primecrunch and two known primes, up to n = 872,226 |
| `prst_compat` | the proof files of 1203·2^90001 − 1 must be PRST 14.0.1888's, byte for byte |
| `prst_faults` | damaged proof files must be refused, or give a wrong certificate, just as with PRST |
| `prst_resume` (timed) | SIGTERM during a test: stops within a second and resumes where it was. Broken up to 0.1.4 |
| `prst_kill` (timed) | SIGKILL: resumes from the last file, and catches an error made before the kill |
| `prst_proof_stop` (timed) | SIGTERM while the proof is being made: the proof is not lost. Broken up to 0.1.7 |
| `llr_prime_*`, `llr_composite_*` | five LLR results, checked against PRST |
| `llr_faults` | every error path of the LLR test, including giving up |
| `gerbicz_fault` | an error in the middle of a test, caught by the Gerbicz check |
| `tail_fault` | an error after the last Gerbicz check, caught by running the end twice |
| `gerbicz_repeat_longer_fft` (long) | a squaring that is wrong every time at one length: the test must move to a longer FFT. 0.1.16 gave up |
| `fft_choices` | each length kite picks by itself up to n = 20 million must be in `fft_lengths.csv` |
| `kite_rejects_plus_one` | k·2^n + 1 is refused, not tested as k·2^n − 1 |
| `gwnum_rejects_mersenne` | builds with gwnum: Mersenne numbers are refused on it |
| `asm_stages` | Apple Silicon: each generated FFT stage against a plain C version |
| `edge_careful` | Apple Silicon: squarings over the round-off limit are redone, and too many move the test to a longer FFT |
| `sum_check` | Apple Silicon: the sum check catches an injected error at the next squaring |

### For CUDA only

| Test | What it does |
|---|---|
| `arithmetic_graphs_cuda_tp` | the arithmetic test with CUDA launch graphs on |
| `known_residues_cuda` | all 28 of those on the GPU |
| `gerbicz_fault_cuda`, `tail_fault_cuda` | the two injected errors above |
| `headroom_cuda` | 7777·2^2281113 − 1 at the very limit of two primes. 0.1.31 to 0.1.35 failed it there |
| `llr_prime_3_26459_cuda`, `llr_composite_9357_20000_cuda` | two LLR results |

## The answer files

All are in `tests/`, made by GMP.

| File | What it has | To make it again |
|---|---|---|
| `reference.csv` | 2,348 numbers: Fermat and LLR residues, and the certificate and files of proofs with 16 and 512 points | 90 minutes of processor time |
| `full_size.csv` | the same for three large numbers, without LLR | several hours |
| `fft_lengths.csv` | for each length, a number and the MD5 of a value after 500 squarings | about an hour |
| `arithmetic.csv` | 40 numbers with the hash of each of the 28 results | a second or two |

They need making again only if the numbers change or the proof files' format does. With GMP installed, CMake
also builds the programs that make them, and [`tools/make_reference.sh`](../tools/make_reference.sh) has the
commands. The same arguments always give the same file.

Two older files have answers that are not all GMP's: `known_residues.csv` (its last column says where each is
from) and `reference_residues.txt` (36 residues from primecrunch's database, made by PRST but for one).

## Testing the tests

A test that cannot fail is worth nothing, so old faults were put back in scratch copies of kite:

| Fault put back | What failed |
|---|---|
| a proof made with too much round-off | `prst_compat`, `reference_auto` |
| three GPU faults of 0.1.33: unsigned digits, no headroom, and the end of a test checked with the same arithmetic | three lengths and two proofs, in `fft_lengths`, `fft_lengths_variant` and `reference` |
| one twiddle factor wrong by 0.1%, at length 1,769,472 | `fft_lengths`, at that length |
| no move to a longer FFT when the Gerbicz check keeps failing | `gerbicz_repeat_longer_fft` |

The last is a long test, so a run without `--long` does not catch that fault.

## CI and releases

GitHub runs the tests, without the long ones, on a Mac with an M1 (NEON and the portable C; the SME tests skip)
and on x86-64 Linux and Windows (gwnum and the portable C). It has no GPU or SME, so before a release run:

```sh
tools/test.sh --long MACHINES     # between them, an M4 or later and an NVIDIA GPU
```

The Linux and Windows releases have gwnum in them. Each of those builds does a test on it and fails if the
answer is wrong or gwnum is missing (`tools/check-gwnum.sh`, and the same in `tools/build-windows-cuda.ps1`).

Three checks are not part of `tools/test.sh`:

- `tools/check-residues.sh KITE_PRST tests/reference_residues.txt`: 36 whole tests from n = 600,002 to
  10,000,029, for a change to the arithmetic
- `tools/check-host.py KITE_PRST`: tests of many sizes at once in one GPU process, which hand memory on to each
  other
- speed: [cuda-workflow.md](cuda-workflow.md) for GPUs, and `kite throughput` for processors

## What it does not cover

- **gwnum's AVX-512 code at full size.** GitHub's Linux machine had AVX-512 when this was written and ran the
  default tests on it. The long tests have not run on such a processor.
- **Windows on a GPU.** The release build is only checked to have code for each GPU. The long tests have not run on
  Windows either.
- **A whole test at every length.** 500 squarings show that a length's arithmetic is right. They would miss a fault
  that needs one rare value.
- **n above 20 million.**
- **Round-off figures between machines.** They can differ in the last digits, as the twiddles come from the system's
  maths library, so only residues and files are compared.

## Changing the suite

- **After fixing a bug,** add the number that showed it, and check that the test fails with the fix taken out.
- **If `fft_choices` fails,** kite has begun to pick a length with no answer. Add it with
  `test_fft_lengths list | tools/make_reference.sh ... lengths`.
- **A new engine** needs its name in `tests/common.h` and an `engine_tests(...)` line in `CMakeLists.txt`, which
  gives it every test in the first table. Add it to `engines` in `tools/test.sh` too, so that it is reported.
