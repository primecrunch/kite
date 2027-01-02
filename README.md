<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kite-dark.svg">
  <img src="docs/images/kite.svg" alt="The kite logo: a letter K shaped like a red kite in flight" width="120">
</picture>

# kite

kite tests whether very large numbers of the form **k·2^n − 1** are prime. These are called Riesel
numbers, and the ones people search today have hundreds of thousands to millions of digits.

It runs on **Apple Silicon Macs** and on **NVIDIA graphics cards** under Linux and Windows. It is
free and open source, and it is one of the programs behind
[primecrunch](https://primecrunch.com), a shared search for new primes.

- [Download](#download): ready-made programs, nothing to compile
- [Test your first number](#test-your-first-number)
- [How fast is it?](#how-fast-is-it)
- [Use kite in your own project](#use-kite-in-your-own-project)
- [Build from source](#build-from-source)

**Just want to help find primes?** You don't need to download kite yourself. The
[primecrunch](https://primecrunch.com) client includes it, picks numbers nobody has tested yet and
reports the results for you.

## Download

Get the file for your computer from the
**[latest release](https://github.com/primecrunch/kite/releases/latest)**:

| Your computer | File to download | You also need |
|---|---|---|
| Mac with an M1 or later chip | `kite-…-macos-arm64.tar.gz` | macOS 11 or later |
| Windows PC with an NVIDIA card | `kite-…-windows-amd64-cuda.zip` | Windows 10 (1803) or later, NVIDIA driver 580 or newer |
| Linux PC with an NVIDIA card | `kite-…-linux-amd64-cuda.tar.gz` | glibc 2.34 or newer (Ubuntu 22.04, for example), NVIDIA driver 580 or newer |

The NVIDIA card must be an RTX 20 series or later. There is no download for Intel Macs, AMD or Intel
graphics, or PCs without an NVIDIA card; for those, use [PRST](https://github.com/patnashev/prst).

kite has no window or buttons: you type commands into a terminal. There is no installer either, so
to remove it, delete the folder.

## Test your first number

These steps test 3·2^234760 − 1, a known prime with 70,671 digits. It takes about 15 seconds on an
M4 Pro Mac.

### Mac

Open **Terminal** (press Cmd+Space and type "Terminal"), then paste:

```sh
cd ~/Downloads
tar xf kite-*-macos-arm64.tar*
xattr -dr com.apple.quarantine kite-*-macos-arm64/
cd kite-*-macos-arm64/
./kite-prst "3*2^234760-1"
```

The `xattr` line is there because the programs are not notarised by Apple, so macOS blocks them when
they come from a browser. It removes that block for this folder only.

### Windows

Right-click the zip and choose **Extract All**. Open the extracted folder that contains
`kite-prst.exe`, right-click an empty area, choose **Open in Terminal**, then paste:

```powershell
$env:KITE_BACKEND = "cuda"
.\kite-prst.exe -gpu-info
.\kite-prst.exe "3*2^234760-1"
```

### Linux

```sh
tar xf kite-*-linux-amd64-cuda.tar.gz
cd kite-*-linux-amd64-cuda/
export KITE_BACKEND=cuda
./kite-prst -gpu-info
./kite-prst "3*2^234760-1"
```

On Windows and Linux, `KITE_BACKEND=cuda` tells kite to use the graphics card; without it the test
runs on the processor, which is far slower. `-gpu-info` lists the cards kite can use.

### Reading the result

```
3*2^234760-1 is prime! Time: 14.4 s.
```

A number that is not prime gives a line like this:

```
3*2^50000-1 is not a probable prime. Have you run Fermat test first? RES64: 61DFF62EB14A4BFA, time: 1.2 s.
```

or, when a small factor turns up straight away, `is not prime, divisible by 5`.

**RES64** is a fingerprint of the calculation. Two programs running the same kind of test on the same
number should get the same RES64, which is how results are double-checked.

Now try your own: put another odd number in place of 3 (below about a billion) and any whole number
in place of 234760. Most numbers are not prime, and doubling n makes a test take roughly four times
as long. To stop a test, press Ctrl+C; running the same command again carries on from where it
stopped.

### Two kinds of test

| Test | Command | What it tells you |
|---|---|---|
| LLR | `./kite-prst "3*2^234760-1"` | Proves the number prime, or shows it is not |
| Fermat | `./kite-prst "3*2^234760-1" -fermat a 3` | Shows the number is not prime, or is a "probable prime", which is then confirmed with LLR |

Large searches run Fermat first, because it can produce a small certificate that lets someone else
check the result without repeating the whole test. If you find a new prime, confirm it with a second
program such as PRST before you announce it.

## What it can and can't do

- It tests k·2^n − 1 with k odd and below 2^30 (about a billion). It does not test
  k·2^n + 1 or other forms.
- It checks its own work as it goes. Fermat tests use Gerbicz checks, which catch hardware errors,
  go back to the last good point and carry on. LLR tests that say "not prime" are confirmed by a
  second run.
- It does not choose numbers for you or remove those with small factors first ("sieving"). For
  organised searching, use primecrunch or a sieving program.

## How fast is it?

**Macs**, compared with PRST 14.0, which runs on Apple Silicon through Rosetta. M4 Pro, one test on
every core, October 2026:

| Test | PRST | kite | |
|---|--:|--:|--:|
| Fermat, 9357·2^650001 − 1 | 345 an hour | 410 an hour | 1.19× |
| LLR, 4299·2^522773 − 1 (a prime) | 237 an hour | 655 an hour | 2.76× |

For Fermat tests at larger sizes (n from 2.3 to 5.5 million) the two are close: kite measured between
0.94× and 1.13× PRST's speed. The LLR gain is for primes; kite runs a second test to confirm a number
is not prime, which PRST does not need.

**NVIDIA cards**, approximate Fermat tests an hour, worked out from squaring rates measured in
December 2026:

| n | Digits | RTX 5070 | RTX 4090 | RTX 5090 |
|---|--:|--:|--:|--:|
| 1,000,000 | 301,000 | 660 | 960 | 1,010 |
| 5,500,000 | 1,660,000 | 22 | 42 | 52 |
| 12,000,000 | 3,610,000 | 2.7 | 5.8 | 8.3 |

These need several tests running on the card at once, which the primecrunch client arranges.

All the measurements and how they were made: [docs/performance.md](docs/performance.md).

## Use kite in your own project

kite is MIT licensed, so you can include it in your own software, commercial or not, as long as you
keep the licence notice. If you use it somewhere, or something stops you using it, please
[open an issue](https://github.com/primecrunch/kite/issues).

**As a program.** `kite-prst` takes the same arguments as PRST for Fermat tests, LLR tests and
proofs of k·2^n − 1, and prints results in the same format, so software that already runs PRST can
often run kite instead:

```sh
./kite-prst "9001*2^2000003-1" -d -fermat a 3 -proof save 512    # test, saving proof points
./kite-prst "9001*2^2000003-1" -d -fermat a 3 -proof build 512   # build the certificate
./kite-prst "9001*2^2000003-1" -d -proof cert prst_<fingerprint>.cert   # check it
```

- kite and PRST verify each other's certificates.
- Checkpoints and `result.txt` are written to the current directory. An interrupted test (SIGTERM)
  resumes when you run the same command again.
- `-t T` uses T processor threads. `-gpu-info` lists GPUs, and `-gpu-tests K N` says how many tests of
  that size to run on the GPU at once. It measures that the first time and keeps the answer;
  `-gpu-tests K N again` measures once more if that was an hour or more ago, and keeps the better one.
- Anything kite does not support is handed to PRST, if you put `prst` next to `kite-prst` or set
  `KITE_PRST` to its path.

The arguments, output and file formats are in [docs/prst-compat.md](docs/prst-compat.md).

**As a C library.** Build from source, include [`include/kite.h`](include/kite.h) and link
`build/libkite.a`:

```c
#include <inttypes.h>
#include <stdio.h>
#include "kite.h"

int main(void) {
    kite_prp_opts o = {0};  // defaults: one thread, fastest CPU code for this machine
    kite_prp_result r;
    if (kite_prp(9357, 50001, 3, &o, &r) != 0) return 1;
    printf("%s, RES64 %016" PRIX64 "\n", r.is_prp ? "probable prime" : "composite", r.res64);
    return 0;
}
```

```sh
cc demo.c -Iinclude build/libkite.a -o demo && ./demo
# composite, RES64 29C9896F3837426D
```

`kite_llr` runs the LLR test. The header also has the lower-level calls for modular squaring and
multiplication (`kite_ctx_new`, `kite_square_n`, `kite_mul`, `kite_get_limbs`), for other algorithms
modulo k·2^n − 1.

## Build from source

On an Apple Silicon Mac you need the Xcode command line tools, Python 3 and CMake 3.20 or later:

```sh
xcode-select --install
brew install cmake
git clone https://github.com/primecrunch/kite.git
cd kite
cmake -S . -B build && cmake --build build -j
(cd build && ctest -LE long --output-on-failure)
```

On Linux the same `cmake` commands include GPU support if the CUDA toolkit is installed. The release
binaries are made by `tools/build-linux-cuda.sh` (needs Docker) and `tools/build-windows-cuda.ps1`.
Without CUDA or gwnum, a Linux or Windows build has only slow, portable code meant for checking
results. `-DKITE_GWNUM_DIR=<folder>` adds the gwnum backend for x86-64 processors: the folder holds
`gwnum.h` and the prebuilt libraries under `linux64`, `mac64` or `win64`, laid out as in the `gwnum` folder of
[PRST's framework](https://github.com/patnashev/arithmetic). On Linux and Mac `tools/get-gwnum.sh` makes one from
gwnum's source and prints its name. kite's Linux and Windows releases have gwnum in them. It has its own
licence, so send [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) with any such build.

### Testing it

```sh
tools/test.sh           # build kite and test every engine this machine has
tools/test.sh --long    # with the long tests too, such as n = 2 million with a proof
```

The last lines say which engines were tested: NEON and SME on Apple Silicon, gwnum on x86-64, CUDA with
an NVIDIA card and its compiler, and the portable C on all of them. On x86-64 it downloads gwnum's source from
mersenne.org and builds it, in the version named in `tools/gwnum-version.txt`. To test other machines over
ssh, give each a file like [`tests/machines/example.sh`](tests/machines/example.sh), which can also hold
commands to run there before and after the tests, and name them: `tools/test.sh server laptop`.

On Windows `tools/test-windows.ps1` tests gwnum and the portable C, but not CUDA.

The answers were computed once by GMP alone (`tools/make_reference.sh`) and are in the repository, so the
tests need neither GMP nor another prime-testing program:

| File in `tests/` | What it has |
|---|---|
| `reference.csv` | 2,348 numbers, 402 of them prime: Fermat and LLR residues, and the hash of every file of their proofs with 16 and 512 points |
| `full_size.csv` | the same without LLR at n = 600,002, 1,000,011 and 2,054,769 |
| `fft_lengths.csv` | all 479 FFT lengths kite can use up to n = 20 million: the hash of a number after 500 squarings at each |
| `arithmetic.csv` | every operation on 40 numbers |

Each build also has the tests one by one (`ctest -N` lists them, `ctest -L neon` runs one engine's), and
the programs take a backend and a range:

```sh
build/test_reference tests/reference.csv neon 8 20000       # NEON, 8 at a time, n up to 20,000
build/test_reference tests/reference.csv auto 4 99999 1/8   # the first of 8 parts
build/test_fft_lengths tests/fft_lengths.csv sme 4          # every FFT length on SME
```

[docs/testing.md](docs/testing.md) explains each test, how the answers were made and what is not covered.

### The `kite` tool

The Mac download and source builds also include `kite`, for benchmarking and development:

```sh
build/kite prp "9357*2^369717-1" --expect F5FDA01218F20439   # Fermat test, compare the residue
build/kite llr "3*2^234760-1"                                # LLR test
build/kite prp 69 24612729 --threads 8 --ckpt 69.ckpt        # record-size test, resumable
build/kite time 9357 369717                                  # microseconds per squaring
build/kite throughput 9357 369717 --configs 10x1,5x2,2x5     # tests x threads
build/kite tune 8192 196608 --out ~/.kite/fft_times.txt      # measure FFT lengths on this machine
```

Options: `--threads T`, `--backend neon|cuda|gwnum|c2p|ref`, `--fft L` (force a length), `--order 0..3`
(FFT stage order), `--base B`, `--ckpt FILE`, `--ckpt-secs S`, `--block B` (Gerbicz block) and
`--fault ITER` (inject an error to exercise the Gerbicz check). With `--expect`, the exit status says
whether the residue matched.

`tools/primecrunch_fetch.py 9357:369717` fetches known residues from primecrunch's public API to
test against, and `tests/run_known.sh` runs a file of them:

```sh
tools/primecrunch_fetch.py --k 9357 --n-from 369500 --n-to 369699 --append tests/known_residues.csv
tests/run_known.sh build/kite tests/known_residues.csv 1000000
```

For a Fermat test RES64 is the low 64 bits of 3^(N−1) mod N in upper-case hex, so a probable prime
has RES64 `0000000000000001`.

## Learn more

- [How it works](docs/how-it-works.md): the arithmetic, FFT, error checking and source layout
- [Performance](docs/performance.md): measurements and speed history
- [PRST compatibility](docs/prst-compat.md): arguments, output and proof files
- [Testing](docs/testing.md): what each test does, how the answers were made and what is not covered
- [CUDA workflow](docs/cuda-workflow.md): how GPU changes are tested and measured
- [primecrunch forum](https://primecrunch.com/forum): questions and discussion

## Licence

MIT, see [LICENSE](LICENSE). [PRST](https://github.com/patnashev/prst) is a separate project by Pavel
Atnashev with its own terms. kite's proof code reimplements PRST's proof construction and file format
so that the two work together.
