# PRST compatibility (`kite-prst`)

PRST is by Pavel Atnashev (https://github.com/patnashev/prst). kite's proof code
(`src/prstproof.c`) reimplements PRST's proof construction and file format, following its
`src/proof.cpp` and the `arithmetic` framework's `file.cpp`, so that certificates made by
either program verify with the other.

`kite-prst` stands in for `prst` for Fermat tests and proofs of k·2^n − 1. This file lists the
arguments, output and files it reproduces, checked against PRST 14.0.1888 (x86, under
Rosetta) and the PRST 14.1 source.

Only numbers k·2^n − 1 with small k are in scope. For those PRST's Fermat test takes its
"smooth" path (`fermat.cpp`: b = 2, log2 k < n/4): x_0 = a^k, n squarings, then the tail
a^−2, so RES64 is the low 64 bits of a^(N−1), the same as kite's.

## Command lines

| Use | Arguments |
|---|---|
| Fermat test | `EXPR -d -fermat a 3 [-t T]` |
| Fermat test with proof points | `EXPR -d -fermat a 3 [-t T] -proof save 512` |
| Certificate build | `EXPR -d -fermat a 3 [-t T] -proof build 512` |
| Certificate check | `EXPR -d [-t T] -proof cert verify.cert` |
| LLR (Morrison) test | `EXPR -d [-t T]` |
| Benchmark | Fermat test plus `-time progress 5 coarse` |
| FFT probe | `EXPR -fermat a 3 -fft info` |
| Version | `-v` |
| Retry after a tail error | adds `-cpu SSE2`; accepted and ignored |

EXPR is `K*2^N-1`. Everything runs in the working directory: checkpoints, proof files,
`result.txt`.

## Output (stdout)

Lines end with `\n`, except progress readings, which end with ` \r` and are followed by 70
spaces and `\r` before the next line. Prefix = `EXPR ` on per-test lines.

    Using FFT length 6K.                                   (kite-prst: names its own transform)
    Fermat probabilistic test of EXPR, a = 3, complexity = C.
    EXPR Gerbicz check enabled, L2 = A*B.
    EXPR restarting at P%.                                 (resumed from a checkpoint)
    EXPR Saving 512 proof points.                          (save)
    EXPR P% done, time per op: T ms. \r
    EXPR is not prime. RES64: XXXXXXXXXXXXXXXX, time: S.s s.
    EXPR is a probable prime. Time: S.s s.
    EXPR is not prime, divisible by D.                     (trial division; no RES64)
    EXPR compressed 512 points to 9 products, time: S.s s. (save)
    EXPR raw certificate RES64: XXXXXXXXXXXXXXXX.          (save)
    Factorizing N-1 for roots of unity check, time: S.s s. (build; PRST only)
    EXPR Building certificate from 9 products.             (build)
    EXPR a^k is correct. Time: S.s s.                      (build; PRST only)
    EXPR restarting at 100.0%.                             (build; PRST only)
    EXPR certificate RES64: XXXXXXXXXXXXXXXX, time: S.s s. (build and cert)
    Verifying certificate of EXPR, complexity = C.         (cert)
    Morrison (LLR) test of EXPR, P = P, Q = -1, complexity = C.          (LLR)
    EXPR is prime! Time: S.s s.                                        (LLR)
    EXPR is not a probable prime. Have you run Fermat test first? RES64: X, time: S.s s.
    EXPR is not prime, divisible by D. Time: S.s s.                    (LLR, factor of 4P(P^2+4))
    EXPR max roundoff check enabled.                       (cert)

Patterns a caller can rely on: progress `(\d+(\.\d+)?)% (done|total), time per op: [0-9.]+ ms`,
`restarting at P%.`, `is not prime ... R??64: HEX`, `is prime[!.]`, `is a probable prime`,
`is not prime, divisible by D`, `raw certificate RES64:`, `certificate RES64:`,
`Fermat probabilistic test of .*, a = (\d+)`, `complexity = (\d+)`,
`Using (.*?)\s*FFT length (\d+)([KM]?)`.

`-v` prints `kite version a.b.c`, not PRST's `PRST version X, GWnum library version Y`.

LLR progress only goes forward, as PRST's does: the first run reports 0–99%, and if a composite
result needs confirming (see below), progress stays at 99% through the extra runs until the
result line. A note that a confirmation has started goes to stderr, not stdout.

## result.txt

One line appended per result, with whole seconds:

    EXPR is not prime. RES64: XXXXXXXXXXXXXXXX, time: 1 s.
    EXPR raw certificate RES64: XXXXXXXXXXXXXXXX, time: 0 s.
    EXPR certificate RES64: XXXXXXXXXXXXXXXX, time: 0 s.



## Process behaviour

- SIGTERM: write a checkpoint, print `Terminating...`, exit 1. The next run with the same
  arguments resumes and prints `restarting at P%.`. Checkpoint files are removed when the test
  completes.
- Exit 0 on a result.

## Proof files

All files are written with an `.md5` sidecar holding the lowercase hex MD5 of the file.

Header: `u32 0x9f2b3cd4`, `u32 appid | type << 16 | version << 24` (appid 4, version 0), `u32
fingerprint`, then the state. TaskState: `i32 iteration`. Giant: `i32 word count` (negative
for negative values), then that many little-endian 32-bit words, no leading zero words.

| File | Type | State |
|---|---|---|
| `prst_FP.proof.I` (I = 0..512) | 1 (value) | iteration = point position; giant x_pos (point 0: a^k, unreduced) |
| `prst_FP.prod.I` (I = 0..8) | 3 (product) | iteration = I; giant product |
| `prst_FP.cert` | 4 (certificate) | iteration = M; giant X; giant a_power = 0; giant a_base = 0 |

Fingerprints: `fp(N) = N mod 3417905339`; `unique(fp, s) = first u32 of MD5(u32 fp ‖ s)`.
File names use `fp(N)` (`prst_1107603830.*` for 1203·2^90001 − 1). In the headers, the
certificate carries `fp(N)` and the point and product files carry `unique(fp(N), "3." + n)`
(a = 3, last point position n); both checked against PRST 14.0 output.

Save deletes points 1..511 unless `keep`; build deletes points 0 and 512 and the products.
Point positions, the product tree, the challenge hashes (`MD5(u32 fp(N) ‖ Y words ‖ product
words)`, made odd and free of prime factors below 1000) and the certificate exponentiations
follow `src/proof.cpp` exactly; `src/prstproof.c` cites the lines it ports.

## kite-prst specifics and gaps

- `-v` prints `kite version a.b.c` (`KITE_VERSION` in `include/kite.h`).
- The FFT line names kite's transform, e.g. `Using NEON FFT length 48K.`; lengths that are
  not a multiple of 1024 print in full (`26880`), which the FFT pattern above accepts. On CUDA it
  gives the length of the NTT the GPU runs and the primes it works modulo, each with a transform of
  that length: `Using CUDA FFT length 192K, 2 primes.` Up to 0.1.48 it gave the length the CPU
  backends would use, which the GPU does not.
- `complexity` is n + n/B (squarings plus the Gerbicz multiplications), so complexity × time
  per op is the length of the test.
- Checkpoints are kite's own format, `kite_FP.A.ckpt`, written every 300 s and on SIGTERM.
  A PRST checkpoint left in the directory is ignored; the test starts again.
- Proof points are written only after the Gerbicz check covering them passes, so an
  interrupted run never leaves an unverified point on disk.
- Anything outside the table above is handed to PRST: `$KITE_PRST`, or
  `prst` next to the `kite-prst` binary.
- `-proof build` runs PRST's roots-of-unity check (`proof.cpp:82`, security 24) before it
  builds: for a composite result R = a^(N−1), raise R to 2 and to the largest power below
  2^31 of each odd prime below 2^12 that divides N−1, and refuse to build if that gives 1
  (`roots of unity check failed.` on stderr). A PRP result is not checked. kite-prst does
  not print PRST's `Factorizing N-1` line. The check changes no file or RES64.
  `tests/prst_faults.py` makes it fail with R = −1; a root of unity of odd order cannot be
  made without the factors of N.
- Build and certificate output is shorter than PRST's. PRST's `-proof build` also prints the
  test line, the Gerbicz line, `a^k is correct`, `restarting at 100.0%` and the test's
  `is not prime. RES64:` (or `is a probable prime`) line again before the certificate; kite-prst
  prints only `Building certificate` and `certificate RES64:`. Its `-proof cert` does not
  print the Gerbicz and `max roundoff check enabled` lines.
- Errors in a build or certificate check (`is missing or corrupt.`, `invalid a^k.`,
  `roots of unity check failed.`, `Invalid certificate file.`) go to stderr without the
  `EXPR ` prefix and are not appended to `result.txt`; PRST prefixes the build errors and
  writes all of them to `result.txt`. Exit status, files left behind and certificate RES64s
  are the same (`tests/prst_faults.py`).
- Not implemented yet: Gerbicz–Li certificates (only made for non-smooth tests, out of
  scope here), and resuming the product step part-way (it is redone; it takes seconds).

- Progress always reads `P% done`. PRST writes `P% stage / Q% total` during a proof save;
  the progress pattern above accepts both.

Tested (`tests/prst_compat.sh`, and by hand against PRST 14.0.1888 under Rosetta):
1203·2^90001 − 1 and 1203·2^400001 − 1 (interrupted with SIGTERM and resumed) give point,
product and certificate files identical to PRST's; PRST verifies kite-prst's certificates and
builds from its points; kite-prst verifies PRST's certificates. 9001·2^2000003 − 1, with 4
threads each: same RES64 (6B2FB550F09B6CBD), identical
certificate files (certificate RES64 3B9230016377CE4A), and each program verifies the
other's certificate.

Damaged files (`tests/prst_faults.py PROG`, passes with both kite-prst and PRST 14.0.1888):
a product with a stale `.md5`, a wrong header fingerprint or missing; point 0 not equal to
a^k; R = −1; and a certificate with a stale `.md5` are rejected with exit 1. A product, point
512 or certificate damaged with its `.md5` updated, R = 1 (a faked probable prime) and a
certificate with no `.md5` are accepted and give the same certificate RES64 in both programs;
only a server comparing RES64s catches these.

## LLR (Morrison) test

PRST's default test for k·2^n − 1 is its "Morrison (LLR) test" (`src/morrison.cpp`) with
Q = −1: P is the smallest P ≥ 1 with Jacobi(P² + 4 | N) ≠ 1; a common factor of 4P(P² + 4)
and N is reported as a factor before the test starts; otherwise N is prime iff
V_{k·2^(n−1)}(P, −1) ≡ 0, and the composite RES64 is the low 64 bits of that value. kite
(`src/llr.c`) computes V_k with a Lucas ladder, then V_2k = V_k² + 2 and n − 2 steps of
V² − 2, so P, the result and the RES64 agree with PRST's (checked on 3·2^26459 − 1 and
3·2^41628 − 1, prime; 9357·2^20000 − 1, 9357·2^25000 − 1, 4095·2^70000 − 1 and
33·2^99999 − 1 by RES64; 1203·2^90001 − 1 divisible by 5).

Error handling differs from PRST's. By default (`CheckStrong`) PRST computes the Lucas U and V
sequences together (`LucasUVMulFast`), which makes the test an exponentiation that a Gerbicz–Li
check can verify; carrying U is what doubles the work (its "complexity" is ~2n), while the
check itself is 16 check points. Its unchecked V-only path (`LucasVMulFast`) is what kite runs. kite checks round-off
on every step, including the Lucas ladder for V_k, and redoes a block from the last verified
state with a longer FFT when it is too high. It confirms a composite result with a second
complete run at a longer FFT length, and a third if the two disagree; the verdict and RES64
come from the two runs that agree, so a prime whose first run went wrong is still reported
prime. Three different answers end the test with an error and no result. An arithmetic error is far more likely to turn a prime's 0 into a
non-zero value than the reverse, and LLR is normally run only on numbers that passed the
Fermat test, so the confirmation run is rarely paid. The checkpoint (`kite_FP.llr.ckpt`) keeps
the earlier runs' RES64s, so a confirmation interrupted by SIGTERM resumes where it stopped.
`tests/test_llr.c` (ctest `llr_faults`) drives each of these paths with fault-injection hooks
in `kite_llr_opts`.

k must be odd and below 2^30 (for the Fermat test too). PRST rewrites an even k (20282·2^4000 − 1 becomes 10141·2^4001 − 1); kite-prst
does not, and hands the test to PRST. primecrunch searches only odd k.
