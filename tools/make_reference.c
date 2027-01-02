// Reference answers for the tests, computed with GMP alone: no FFT code of kite's, and nothing from
// PRST or gwnum. The one source file shared with kite is md5.c.
// Usage: make_reference any|prime SEED COUNT KMIN KMAX NMIN NMAX     (tests/reference.csv)
//        make_reference one K N                                      (tests/full_size.csv)
//        make_reference squarings COUNT < lines "length,k,n"         (tests/fft_lengths.csv)
// The first prints COUNT lines for random odd k and random n; the same arguments give the same lines.
// "prime" keeps only the N = k*2^n-1 that are prime. "one" does the number given, without the LLR test.
// Both print k,n,fermat,llr,cert16,cert512,files16,files512:
//   fermat  low 64 bits of 3^(N-1) mod N (1 for a prime)
//   llr     "prime"; "factor" if choosing P finds one; else the low 64 bits of V_{(N+1)/2}(P, -1);
//           "-" if not computed
//   cert16  RES64 of the raw certificate of a proof with 16 points
//   cert512 the same with 512 points, as primecrunch's tests have; "-" for n < 512, too short for it
//   files16, files512  MD5 of every file of that proof, one after the other: points 0 to 16 (or 512),
//           the products, and the certificate. docs/prst-compat.md has their format
// "squarings" adds to each line the MD5 of x^(2^COUNT) mod N, for the x of tests/start_value.h.
// tools/make_reference.sh has the arguments the files were made with.
#include <gmp.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../tests/start_value.h"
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

static void hash_u32(kite_md5 *m, uint32_t v) { kite_md5_update(m, &v, 4); }

// A proof file: its header, then x as a word count and words. A certificate ends with two more
// numbers, both 0 here, so two word counts of 0.
enum { POINT = 1, PRODUCT = 3, CERTIFICATE = 4 };

static void hash_file(kite_md5 *m, uint32_t type, uint32_t fingerprint, uint32_t iteration, const mpz_t x) {
    hash_u32(m, 0x9f2b3cd4);
    hash_u32(m, 4 | type << 16);
    if (fingerprint) hash_u32(m, fingerprint);
    hash_u32(m, iteration);
    hash_u32(m, mpz_sgn(x) ? (uint32_t)((mpz_sizeinbase(x, 2) + 31) / 32) : 0);
    hash_giant(m, x);
    if (type == CERTIFICATE) hash_u32(m, 0), hash_u32(m, 0);
}

// The fingerprint in point and product files: the first word of MD5(N mod 3417905339, "3.n")
static uint32_t points_fingerprint(uint32_t fp) {
    char id[32];
    uint8_t d[16];
    kite_md5 m;
    kite_md5_init(&m);
    hash_u32(&m, fp);
    kite_md5_update(&m, id, (size_t)snprintf(id, sizeof id, "3.%" PRIu32, n));
    kite_md5_final(&m, d);
    return d[0] | d[1] << 8 | d[2] << 16 | (uint32_t)d[3] << 24;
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

// The RES64 of the raw certificate of a proof with 2^levels points, and the MD5 of its files. The
// first 2^levels - 1 of the npoints values x, at positions at, are its points 1 to 2^levels - 1.
static uint64_t certificate(int levels, const uint32_t *at, mpz_t *x, int npoints, const mpz_t x0,
                            const mpz_t xn, char files[33]) {
    static term t[POINTS];
    static int from[POINTS];
    mpz_t X, Y, D, h, p;
    mpz_inits(X, Y, D, h, p, NULL);
    for (int i = 0; i < POINTS; i++) mpz_init(t[i].e);
    uint32_t fp = (uint32_t)mpz_fdiv_ui(N, 3417905339ul), fp_points = points_fingerprint(fp);
    kite_md5 md5;
    kite_md5_init(&md5);
    hash_file(&md5, POINT, fp_points, 0, x0);
    for (uint32_t last = 0, count = (1u << levels) - 1, i = 0; i < count; i++) {  // by position
        uint32_t next = 0;
        for (uint32_t j = 1; j < count; j++)
            if (at[j] > last && (at[next] <= last || at[j] < at[next])) next = j;
        last = at[next];
        hash_file(&md5, POINT, fp_points, last, x[next]);
    }
    hash_file(&md5, POINT, fp_points, n, xn);
    mpz_set(X, x0);  // as one number, for the certificate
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
        hash_file(&md5, PRODUCT, fp_points, (uint32_t)level, D);
        challenge(h, Y, D);
        mpz_powm(p, D, h, N);
        mpz_mul(Y, Y, p);
        reduce(Y);
        mpz_powm(X, X, h, N);
        if (M % 2) square(X);
        mpz_mul(X, X, D);
        reduce(X);
        for (int i = 0; i < terms; i++) {
            t[terms + i].at = t[i].at + M - H;
            mpz_set(t[terms + i].e, t[i].e);
            t[i].at += M - 2 * H;
            mpz_mul(t[i].e, t[i].e, h);
        }
        M = H;
    }
    hash_file(&md5, CERTIFICATE, fp, M, X);
    kite_md5_final_hex(&md5, files);
    uint64_t res = low64(Y);
    for (int i = 0; i < POINTS; i++) mpz_clear(t[i].e);
    mpz_clears(X, Y, D, h, p, NULL);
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

typedef struct {
    uint64_t res, cert16, cert512;
    char files16[33], files512[33];
} answers;

static void fermat(answers *a) {
    uint32_t at[POINTS];
    mpz_t x0, x, xs[POINTS], t;
    int count = positions(has_cert512() ? 9 : 4, at);
    mpz_inits(x0, x, t, NULL);
    for (int j = 0; j < count; j++) mpz_init(xs[j]);
    mpz_set_ui(x, 3);
    mpz_powm_ui(x, x, k, N);
    mpz_set(x0, x);
    for (uint32_t i = 1; i <= n; i++) {
        square(x);
        for (int j = 0; j < count; j++)
            if (at[j] == i) mpz_set(xs[j], x);
    }
    a->cert16 = certificate(4, at, xs, count, x0, x, a->files16);
    if (has_cert512()) a->cert512 = certificate(9, at, xs, count, x0, x, a->files512);
    mpz_set_ui(t, 9);  // x = 3^(N+1)
    mpz_invert(t, t, N);
    mpz_mul(x, x, t);
    mpz_mod(x, x, N);
    a->res = low64(x);
    for (int j = 0; j < count; j++) mpz_clear(xs[j]);
    mpz_clears(x0, x, t, NULL);
}

static void print_answers(const answers *a, const char *llr_result) {
    printf("%" PRIu64 ",%" PRIu32 ",%016" PRIX64 ",%s,%016" PRIX64, k, n, a->res, llr_result, a->cert16);
    if (has_cert512()) printf(",%016" PRIX64 ",%s,%s\n", a->cert512, a->files16, a->files512);
    else printf(",-,%s,-\n", a->files16);
    fflush(stdout);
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

// ---- squarings of one number -------------------------------------------------------------------
static void set_N(void) {
    mpz_set_ui(N, k);
    mpz_mul_2exp(N, N, n);
    mpz_sub_ui(N, N, 1);
}

static int squarings(int count) {
    char line[200];
    uint32_t length;
    while (fgets(line, sizeof line, stdin)) {
        if (sscanf(line, "%" SCNu32 ",%" SCNu64 ",%" SCNu32, &length, &k, &n) != 3) return 2;
        set_N();
        size_t limbs = START_LIMBS(n);
        uint64_t *l = malloc(8 * limbs);
        start_value(l, k, n);
        mpz_t x;
        mpz_init(x);
        mpz_import(x, limbs, -1, 8, 0, 0, l);
        free(l);
        for (int i = 0; i < count; i++) square(x);
        kite_md5 m;
        char hex[33];
        kite_md5_init(&m);
        hash_giant(&m, x);
        kite_md5_final_hex(&m, hex);
        printf("%" PRIu32 ",%" PRIu64 ",%" PRIu32 ",%s\n", length, k, n, hex);
        fflush(stdout);
        mpz_clear(x);
    }
    return 0;
}

// ---- choosing the numbers ---------------------------------------------------------------------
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
    mpz_inits(N, hi, q, r, NULL);
    if (argc == 3 && !strcmp(argv[1], "squarings")) return squarings(atoi(argv[2]));
    answers a;
    if (argc == 4 && !strcmp(argv[1], "one")) {
        k = strtoull(argv[2], 0, 10);
        n = (uint32_t)atoi(argv[3]);
        set_N();
        fermat(&a);
        print_answers(&a, "-");
        return 0;
    }
    if (argc != 8) {
        fprintf(stderr, "usage: %s any|prime SEED COUNT KMIN KMAX NMIN NMAX, or one K N, or squarings COUNT\n",
                argv[0]);
        return 2;
    }
    int primes = !strcmp(argv[1], "prime");
    uint64_t state = strtoull(argv[2], 0, 10);
    int count = atoi(argv[3]);
    uint64_t kmin = strtoull(argv[4], 0, 10), kmax = strtoull(argv[5], 0, 10);
    uint32_t nmin = (uint32_t)atoi(argv[6]), nmax = (uint32_t)atoi(argv[7]);
    while (count > 0) {
        k = (kmin + splitmix64(&state) % (kmax - kmin + 1)) | 1;
        n = nmin + (uint32_t)(splitmix64(&state) % (nmax - nmin + 1));
        if (k < 3) continue;  // Mersenne numbers: the gwnum backend refuses them
        // multiples of 3 have no 3^-2, and for multiples of 5 choosing P always ends the LLR test
        if (small_factor(primes ? 20000 : 6)) continue;
        set_N();
        uint64_t l = 0;
        if (primes) {  // the cheaper test first, as few get past it
            if (llr(&l) != LLR_PRIME) continue;
        }
        fermat(&a);
        int verdict = llr(&l);
        // two different tests: a prime passes both, and a composite passing Fermat is not expected
        if ((verdict == LLR_PRIME) != (a.res == 1)) {
            fprintf(stderr, "%" PRIu64 "*2^%" PRIu32 "-1: the Fermat and LLR tests disagree\n", k, n);
            return 1;
        }
        char result[17];
        if (verdict == LLR_COMPOSITE) snprintf(result, sizeof result, "%016" PRIX64, l);
        else strcpy(result, verdict == LLR_PRIME ? "prime" : "factor");
        print_answers(&a, result);
        count--;
    }
    return 0;
}
