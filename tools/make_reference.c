// Reference answers for tests/reference.csv, computed with GMP alone: no FFT code of kite's, and
// nothing from PRST or gwnum. The one file shared with kite is md5.c, the hash in a proof.
// Usage: make_reference any|prime SEED COUNT KMIN KMAX NMIN NMAX
// Prints COUNT lines "k,n,fermat,llr,cert16,cert512" for random odd k and random n; the same arguments give
// the same lines. "prime" keeps only the N = k*2^n-1 that are prime.
//   fermat  low 64 bits of 3^(N-1) mod N (1 for a prime)
//   llr     "prime"; "factor" if choosing P finds one; else the low 64 bits of V_{(N+1)/2}(P, -1)
//   cert16  RES64 of the raw certificate of a proof with 16 points
//   cert512 the same with 512 points, as primecrunch's tests have; "-" for n < 512, too short for it
// tools/make_reference.sh has the arguments the file was made with.
#include <gmp.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "md5.h"

enum { LEVELS = 9, POINTS = 1 << LEVELS };  // the longest proof, of 2^LEVELS points

static uint64_t k;
static uint32_t n;
static mpz_t N, hi, q, r;

static uint64_t low64(const mpz_t x) {
    return (uint64_t)mpz_getlimbn(x, 0);  // 0 for x = 0
}

// x mod N for x >= 0. With x = h*2^n + l and h = q*k + r, and k*2^n = 1 mod N, x = q + r*2^n + l.
static void reduce(mpz_t x) {
    while (mpz_cmp(x, N) >= 0) {
        mpz_fdiv_q_2exp(hi, x, n);
        mpz_fdiv_r_2exp(x, x, n);
        mpz_fdiv_qr_ui(q, r, hi, k);
        mpz_mul_2exp(r, r, n);
        mpz_add(x, x, r);
        mpz_add(x, x, q);
        if (mpz_cmp(x, N) == 0) mpz_set_ui(x, 0);
    }
}

static void square(mpz_t x) {
    mpz_mul(x, x, x);
    reduce(x);
}

// ---- proof ------------------------------------------------------------------------------------
// The claim is X^(2^M) = Y, at first x_0^(2^n) = x_n, with x_i = 3^(k*2^i). One level halves M:
// with H = floor(M/2) and D = X^(2^(M-H)), D^(2^H) = Y, so for a challenge h
//   (X^(h*2^(M-2H)) * D)^(2^H) = D^h * Y.
// X is kept as a product of powers of the x_i: a term x_s^e gives x_(s+M-2H)^(e*h) and x_(s+M-H)^e.
typedef struct {
    uint32_t at;
    mpz_t e;
} term;

// h: the first 64 bits of MD5(N mod 3417905339, Y, D) as a little-endian number, made odd, its upper
// half at least 1, then the next odd number with no prime factor below 1000.
static void hash_giant(kite_md5 *m, const mpz_t x) {
    size_t words = 0;
    uint32_t *w = calloc(mpz_sizeinbase(x, 2) / 32 + 2, 4);
    mpz_export(w, &words, -1, 4, -1, 0, x);
    kite_md5_update(m, w, 4 * words);
    free(w);
}

static void challenge(mpz_t h, const mpz_t Y, const mpz_t D) {
    uint32_t fp = (uint32_t)mpz_fdiv_ui(N, 3417905339ul);
    uint8_t d[16];
    kite_md5 m;
    kite_md5_init(&m);
    kite_md5_update(&m, &fp, 4);
    hash_giant(&m, Y);
    hash_giant(&m, D);
    kite_md5_final(&m, d);
    mpz_import(h, 8, -1, 1, 0, 0, d);
    mpz_setbit(h, 0);
    if (mpz_sizeinbase(h, 2) <= 32) mpz_setbit(h, 32);
    for (;; mpz_add_ui(h, h, 2)) {
        unsigned p = 3;
        while (p < 1000 && !mpz_divisible_ui_p(h, p)) p += 2;
        if (p >= 1000) return;
    }
}

// The raw certificate of a proof with 2^levels points.
static uint64_t certificate(int levels, const uint32_t *at, mpz_t *x, int npoints, const mpz_t xn) {
    static term t[POINTS];
    static int from[POINTS];
    mpz_t Y, D, h, p;
    mpz_inits(Y, D, h, p, NULL);
    for (int i = 0; i < POINTS; i++) mpz_init(t[i].e);
    mpz_set(Y, xn);
    t[0].at = 0;
    mpz_set_ui(t[0].e, 1);
    uint32_t M = n;
    for (int level = 0; level < levels; level++) {
        int terms = 1 << level;
        uint32_t H = M / 2;
        size_t bits = 0;
        for (int i = 0; i < terms; i++) {
            int j = 0;
            while (j < npoints && at[j] != t[i].at + M - H) j++;
            if (j == npoints) abort();
            from[i] = j;
            if (mpz_sizeinbase(t[i].e, 2) > bits) bits = mpz_sizeinbase(t[i].e, 2);
        }
        mpz_set_ui(D, 1);  // the product of all x_(s+M-H)^e at once, from the top bit of the e down
        while (bits--) {
            square(D);
            for (int i = 0; i < terms; i++) {
                if (!mpz_tstbit(t[i].e, bits)) continue;
                mpz_mul(D, D, x[from[i]]);
                reduce(D);
            }
        }
        challenge(h, Y, D);
        mpz_powm(p, D, h, N);
        mpz_mul(Y, Y, p);
        reduce(Y);
        for (int i = 0; i < terms; i++) {
            t[terms + i].at = t[i].at + M - H;
            mpz_set(t[terms + i].e, t[i].e);
            t[i].at += M - 2 * H;
            mpz_mul(t[i].e, t[i].e, h);
        }
        M = H;
    }
    uint64_t res = low64(Y);
    for (int i = 0; i < POINTS; i++) mpz_clear(t[i].e);
    mpz_clears(Y, D, h, p, NULL);
    return res;
}

// The positions certificate() asks for: the midpoints of every level's terms, a level at a time, so
// those of a shorter proof come first.
static int positions(int levels, uint32_t *at) {
    uint32_t s[POINTS] = {0}, M = n;
    int count = 0;
    for (int level = 0; level < levels; level++) {
        int terms = 1 << level;
        uint32_t H = M / 2;
        for (int i = 0; i < terms; i++) {
            at[count++] = s[terms + i] = s[i] + M - H;
            s[i] += M - 2 * H;
        }
        M = H;
    }
    return count;
}

static int has_cert512(void) { return n >= 512; }

static void fermat(uint64_t *res, uint64_t *cert16, uint64_t *cert512) {
    uint32_t at[POINTS];
    mpz_t x, xs[POINTS], t;
    int count = positions(has_cert512() ? 9 : 4, at);
    mpz_inits(x, t, NULL);
    for (int j = 0; j < count; j++) mpz_init(xs[j]);
    mpz_set_ui(x, 3);
    mpz_powm_ui(x, x, k, N);
    for (uint32_t i = 1; i <= n; i++) {
        square(x);
        for (int j = 0; j < count; j++)
            if (at[j] == i) mpz_set(xs[j], x);
    }
    *cert16 = certificate(4, at, xs, count, x);
    if (has_cert512()) *cert512 = certificate(9, at, xs, count, x);
    mpz_set_ui(t, 9);  // x = 3^(N+1)
    mpz_invert(t, t, N);
    mpz_mul(x, x, t);
    mpz_mod(x, x, N);
    *res = low64(x);
    for (int j = 0; j < count; j++) mpz_clear(xs[j]);
    mpz_clears(x, t, NULL);
}

// ---- LLR --------------------------------------------------------------------------------------
// P >= 1 is the smallest with (P^2+4 | N) != 1. V_0 = 2, V_1 = P, V_(i+1) = P*V_i + V_(i-1), so
// V_2i = V_i^2 - 2(-1)^i and V_(2i+1) = V_i*V_(i+1) - (-1)^i*P. N is prime iff V_((N+1)/2) = 0.
enum { LLR_COMPOSITE, LLR_PRIME, LLR_FACTOR };

static int llr(uint64_t *res) {
    mpz_t v, w, t;
    mpz_inits(v, w, t, NULL);
    uint64_t P = 0;
    do {
        P++;
        mpz_set_ui(t, P * P + 4);
    } while (mpz_jacobi(t, N) == 1);
    int verdict = LLR_FACTOR;
    mpz_mul_ui(t, t, 4 * P);
    mpz_gcd(t, t, N);
    if (mpz_cmp_ui(t, 1) == 0) {
        mpz_set_ui(v, 2);  // v = V_i, w = V_(i+1), from i = 0 up the bits of k
        mpz_set_ui(w, P);
        int odd = 0;
        for (int b = 63; b >= 0; b--) {
            int bit = k >> b & 1;
            mpz_mul(t, v, w);  // V_(2i+1)
            if (odd) mpz_add_ui(t, t, P);
            else mpz_sub_ui(t, t, P);
            mpz_t *s = bit ? &w : &v;  // V_2i, or V_(2i+2)
            int sodd = bit ? !odd : odd;
            mpz_mul(*s, *s, *s);
            if (sodd) mpz_add_ui(*s, *s, 2);
            else mpz_sub_ui(*s, *s, 2);
            mpz_mod(*s, *s, N);
            mpz_mod(bit ? v : w, t, N);
            odd = bit;
        }
        for (uint32_t i = 0; i < n - 1; i++) {  // V_k to V_(k*2^(n-1)), k odd
            mpz_mul(v, v, v);
            if (i == 0) mpz_add_ui(v, v, 2);
            else mpz_sub_ui(v, v, 2);
            if (mpz_sgn(v) < 0) mpz_add(v, v, N);
            reduce(v);
        }
        *res = low64(v);
        verdict = mpz_sgn(v) == 0 ? LLR_PRIME : LLR_COMPOSITE;
    }
    mpz_clears(v, w, t, NULL);
    return verdict;
}

// ---- choosing the numbers ---------------------------------------------------------------------
static uint64_t state;
static uint64_t rng(void) {  // splitmix64
    uint64_t z = state += 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}

static uint32_t powmod2(uint32_t e, uint32_t p) {
    uint64_t v = 1;
    for (int b = 31; b >= 0; b--) {
        v = v * v % p;
        if (e >> b & 1) v = 2 * v % p;
    }
    return (uint32_t)v;
}

// N has a factor below limit
static int small_factor(uint32_t limit) {
    for (uint32_t p = 3; p < limit; p += 2)
        if (k % p * powmod2(n, p) % p == 1) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: %s any|prime SEED COUNT KMIN KMAX NMIN NMAX\n", argv[0]);
        return 2;
    }
    int primes = !strcmp(argv[1], "prime");
    state = strtoull(argv[2], 0, 10);
    int count = atoi(argv[3]);
    uint64_t kmin = strtoull(argv[4], 0, 10), kmax = strtoull(argv[5], 0, 10);
    uint32_t nmin = (uint32_t)atoi(argv[6]), nmax = (uint32_t)atoi(argv[7]);
    mpz_inits(N, hi, q, r, NULL);
    while (count > 0) {
        k = (kmin + rng() % (kmax - kmin + 1)) | 1;
        n = nmin + (uint32_t)(rng() % (nmax - nmin + 1));
        if (k < 3) continue;  // Mersenne numbers: the gwnum backend refuses them
        // multiples of 3 have no 3^-2, and for multiples of 5 choosing P always ends the LLR test
        if (small_factor(primes ? 20000 : 6)) continue;
        mpz_set_ui(N, k);
        mpz_mul_2exp(N, N, n);
        mpz_sub_ui(N, N, 1);
        uint64_t f, c16, c512, l = 0;
        if (primes) {  // the cheaper test first, as few get past it
            if (llr(&l) != LLR_PRIME) continue;
        }
        fermat(&f, &c16, &c512);
        int verdict = llr(&l);
        // two different tests: a prime passes both, and a composite passing Fermat is not expected
        if ((verdict == LLR_PRIME) != (f == 1)) {
            fprintf(stderr, "%" PRIu64 "*2^%" PRIu32 "-1: the Fermat and LLR tests disagree\n", k, n);
            return 1;
        }
        printf("%" PRIu64 ",%" PRIu32 ",%016" PRIX64 ",", k, n, f);
        if (verdict == LLR_COMPOSITE) printf("%016" PRIX64, l);
        else printf("%s", verdict == LLR_PRIME ? "prime" : "factor");
        printf(",%016" PRIX64 ",", c16);
        if (has_cert512()) printf("%016" PRIX64 "\n", c512);
        else printf("-\n");
        fflush(stdout);
        count--;
    }
    mpz_clears(N, hi, q, r, NULL);
    return 0;
}
