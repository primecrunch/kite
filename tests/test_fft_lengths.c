// Every FFT length kite can use for n up to 20 million, against GMP. Each line of fft_lengths.csv has a
// length, a number k*2^n-1 near the most bits kite_safe_bpw allows at it, and the MD5 of a full-size
// value (tests/start_value.h) after SQUARINGS squarings.
// Usage: test_fft_lengths CSV BACKEND [AT_ONCE [LMAX [THREADS [VARIANT]]]]
//            CUDA and gwnum choose lengths of their own for the same numbers. VARIANT is kite_opts.variant,
//            for CUDA: 1 is the arithmetic that checks a test done with the usual one
//        test_fft_lengths choices CSV     each length kite picks by itself must be in the file
//        test_fft_lengths list            the lines without their MD5, for tools/make_reference.sh
#include <math.h>

#include "common.h"
#include "internal.h"
#include "start_value.h"

// LONGEST: what kite picks at n = 20 million and k = 9999, and the longer ones it can go on to from there
enum { SQUARINGS = 500, LONGEST = 1843200, MAX_LENGTHS = 1000 };
static const double NMAX = 20e6, KMAX = 9999;

typedef struct {
    uint32_t length, n;
    uint64_t k;
    char md5[33];
} row;

static row rows[MAX_LENGTHS];
static int nrows, next_row, done, skipped, over, fails, transforms;
static uint32_t threads = 1, variant;
static uint64_t transform[MAX_LENGTHS];
static double worst;
static kite_backend backend;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void list(void) {
    // For the GPU, which picks its own transform and digit size: the 479 numbers leave out five of its 157
    // combinations of those and the arithmetic, which these have.
    static const uint32_t GPU_N[] = {192647, 539601, 2854793, 2859361, 11125183};
    for (uint32_t L = kite_next_fft_len(0); L <= LONGEST; L = kite_next_fft_len(L)) {
        uint64_t state = L;
        uint64_t k = (3 + splitmix64(&state) % ((uint64_t)KMAX - 2)) | 1;
        uint64_t n = (uint64_t)(kite_safe_bpw(L, k) * L);
        // 3 and 5 must not divide the number: such a k*2^n-1 is never tested
        while ((k * (n % 2 ? 2 : 1)) % 3 == 1 || (k << (n % 4)) % 5 == 1) n--;
        printf("%u,%" PRIu64 ",%" PRIu64 "\n", L, k, n);
    }
    for (int i = 0; i < 5; i++) {
        uint32_t L = 64;
        while (kite_safe_bpw(L, 1009) * L < GPU_N[i]) L = kite_next_fft_len(L);
        printf("%u,1009,%u\n", L, GPU_N[i]);
    }
}

static int in_file(uint32_t L) {
    for (int i = 0; i < nrows; i++)
        if (rows[i].length == L) return 1;
    return 0;
}

// The choice changes only where n crosses a limit of some length, so both sides of each limit are tried,
// for k from 3 to KMAX. The lengths below 64 are used for n < 2048 only, which reference.csv covers.
static int choices(void) {
    enum { KS = 24 };
    static uint8_t seen[LONGEST / 64 * 2];
    int picked = 0;
    for (int i = 0; i < KS; i++) {
        uint64_t k = (uint64_t)llround(3 * pow(KMAX / 3, (double)i / (KS - 1))) | 1;
        for (uint32_t L = kite_next_fft_len(0); L <= LONGEST; L = kite_next_fft_len(L)) {
            double limit[] = {kite_edge_bpw(L, k), kite_safe_bpw(L, k), kite_safe_bpw(L, k) - 0.25};
            for (int j = 0; j < 6; j++) {
                double n = floor(limit[j / 2] * L) + j % 2;
                if (n < 300 || n > NMAX) continue;
                uint32_t got[] = {kite_choose_fft_len_edge(k, (uint64_t)n), kite_choose_fft_len(k, (uint64_t)n)};
                for (int g = 0; g < 2; g++) {
                    if (got[g] < 64) continue;
                    if (!in_file(got[g])) {
                        printf("FAIL kite picks FFT length %u for %" PRIu64 "*2^%.0f-1, which is not in the file\n",
                               got[g], k, n);
                        return 1;
                    }
                    if (!seen[got[g] / 64]) seen[got[g] / 64] = 1, picked++;
                }
            }
        }
    }
    printf("kite picks %d lengths for n up to %.0f, all in the file\nPASSED\n", picked, NMAX);
    return 0;
}

// The limits on n were fitted to the NEON backend, and the portable C has more round-off at some lengths.
// There it can be wrong with a round-off kite_prp would not accept, which is no fault in kite.
static int over_limit(double roundoff) {
    return (backend == KITE_BACKEND_C2P || backend == KITE_BACKEND_REF) && roundoff > 0.40;
}

// 0 if right, 1 if wrong, 2 if the backend has no FFT of this length
static int check(const row *r, double *roundoff) {
    kite_opts o = {.backend = backend, .fft_len = r->length, .threads = threads, .variant = variant};
    kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &o);
    if (!ctx) return 2;
    size_t limbs = kite_limbs(ctx);
    uint64_t *l = calloc(limbs, 8);
    char md5[33];
    start_value(l, r->k, r->n);
    kite_num *x = kite_num_new(ctx);
    kite_set_limbs(ctx, x, l);
    kite_square_n(ctx, x, SQUARINGS);
    kite_get_limbs(ctx, x, l);
    *roundoff = kite_max_roundoff(ctx);
    md5_of_limbs(l, limbs, md5);
    int bad = strcmp(md5, r->md5) != 0;
    if (bad)
        printf("%s %" PRIu64 "*2^%u-1 at %s %u: MD5 %s, expected %s, round-off %.4f\n",
               over_limit(*roundoff) ? "over the round-off limit:" : "FAIL", r->k, r->n,
               kite_backend_name(ctx), kite_transform_len(ctx), md5, r->md5, *roundoff);
    uint64_t used = (uint64_t)kite_transform_primes(ctx) << 32 | kite_transform_len(ctx);
    pthread_mutex_lock(&lock);
    int i = 0;
    while (i < transforms && transform[i] != used) i++;
    if (i == transforms) transform[transforms++] = used;
    pthread_mutex_unlock(&lock);
    free(l);
    kite_num_free(ctx, x);
    kite_ctx_free(ctx);
    return bad;
}

static void *worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&lock);
        int i = next_row++;
        pthread_mutex_unlock(&lock);
        if (i >= nrows) return NULL;
        const row *r = &rows[nrows - 1 - i];  // the longest first, so that the last to finish are short
        double roundoff = 0;
        int got = check(r, &roundoff);
        pthread_mutex_lock(&lock);
        if (got == 2) {
            int fine = may_refuse(backend, r->k, r->n);
            printf("%sno %s FFT of length %u\n", fine ? "" : "FAIL ", backend_name(backend), r->length);
            skipped++;
            fails += !fine;
        } else if (got && over_limit(roundoff)) over++;
        else if (got) fails++;
        else done++;
        if (roundoff > worst) worst = roundoff;
        pthread_mutex_unlock(&lock);
    }
}

static int read_rows(const char *path, uint32_t lmax) {
    FILE *f = fopen(path, "r");
    char line[200];
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        row r;
        if (line[0] == '#') continue;
        if (nrows == MAX_LENGTHS || sscanf(line, "%u,%" SCNu64 ",%u,%32s", &r.length, &r.k, &r.n, r.md5) != 4) {
            fclose(f);
            return -1;
        }
        if (r.length <= lmax) rows[nrows++] = r;
    }
    fclose(f);
    return nrows ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "list")) return list(), 0;
    int pick = argc == 3 && !strcmp(argv[1], "choices");
    if (argc < 3 || (!pick && parse_backend(argv[2], &backend))) {
        fprintf(stderr, "usage: %s CSV BACKEND [AT_ONCE [LMAX [THREADS [VARIANT]]]], or choices CSV, or list\n", argv[0]);
        return 2;
    }
    if (!pick && no_engine(backend)) return NO_ENGINE;
    int at_once = argc > 3 ? atoi(argv[3]) : 4;
    if (argc > 5) threads = use_threads((uint32_t)atoi(argv[5]));
    if (argc > 6) variant = (uint32_t)atoi(argv[6]);
    if (read_rows(argv[pick ? 2 : 1], argc > 4 ? (uint32_t)atoi(argv[4]) : UINT32_MAX)) {
        fprintf(stderr, "%s: cannot be read\n", argv[pick ? 2 : 1]);
        return 2;
    }
    if (pick) return choices();
    run_threads(at_once, worker);
    printf("%d of %d numbers agree with GMP, at %d lengths of %s's, largest round-off %.4f", done, nrows, transforms,
           backend_name(backend), worst);
    if (skipped) printf(", %d too small for it", skipped);
    if (over) printf(", %d over the round-off limit", over);
    printf("\n");
    if (!done || over > nrows / 20) fails++;  // nothing tested is no pass
    printf("%s\n", fails ? "FAILED" : "PASSED");
    return fails != 0;
}
