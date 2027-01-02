// Every operation kite has on a number, for the 40 numbers of arithmetic.h, against the answers GMP gave
// (arithmetic.csv). Every other one is at an FFT length with few bits a word, and the four FFT stage
// orders take turns.
// Usage: test_arithmetic CSV BACKEND [THREADS]
#include "common.h"
#include "arithmetic.h"

static kite_ctx *ctx;
static kite_num *v[VALUES];
static trial now;
static char answers[CHECKS][17];
static int at, fails;

static void op_random(int i, uint64_t *state) {
    uint64_t *l = malloc(8 * START_LIMBS(now.n));
    random_value(l, now.n, state);
    kite_set_limbs(ctx, v[i], l);
    free(l);
}
static void op_set(int i, uint64_t value) { kite_set_u64(ctx, v[i], value); }
static void op_square(int i, int count) { kite_square_n(ctx, v[i], (uint64_t)count); }
static void op_mul(int i, int j) { kite_mul(ctx, v[i], v[j]); }
static void op_mul_small(int i, int m) { kite_mul_small(ctx, v[i], m); }
static void op_add(int i, int j) { kite_add(ctx, v[i], v[j]); }
static void op_sub(int i, int j) { kite_sub(ctx, v[i], v[j]); }
static void op_pow(int i, int j, uint64_t hi, uint64_t lo) { kite_pow(ctx, v[i], v[j], hi, lo); }
static void op_check(int i, const char *what) {
    char hex[33];
    uint64_t *l = malloc(8 * kite_limbs(ctx));
    kite_get_limbs(ctx, v[i], l);
    md5_of_limbs(l, kite_limbs(ctx), hex);
    free(l);
    if (strncmp(hex, answers[at++], 16)) {
        printf("FAIL %" PRIu64 "*2^%u-1 at %s %u, check %d (%s): MD5 %.16s, expected %s\n", now.k, now.n,
               kite_backend_name(ctx), kite_transform_len(ctx), at, what, hex, answers[at - 1]);
        fails++;
    }
}

int main(int argc, char **argv) {
    static const operations op = {op_random, op_set, op_square, op_mul, op_mul_small,
                                  op_add,    op_sub, op_pow,    op_check};
    kite_opts o = {0};
    FILE *f = argc > 2 && !parse_backend(argv[2], &o.backend) ? fopen(argv[1], "r") : NULL;
    if (!f) {
        fprintf(stderr, "usage: %s CSV BACKEND [THREADS]\n", argv[0]);
        return 2;
    }
    if (no_engine(o.backend)) return NO_ENGINE;
    if (argc > 3) o.threads = use_threads((uint32_t)atoi(argv[3]));
    char line[1000];
    int done = 0, refused = 0, i = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        now = trial_number(i++);
        char *p = strtok(line, ",\n");
        if (!p || strtoull(p, 0, 10) != now.k || !(p = strtok(NULL, ",\n")) || strtoul(p, 0, 10) != now.n) {
            printf("FAIL line %d of %s is not for %" PRIu64 "*2^%u-1\n", i, argv[1], now.k, now.n);
            return 1;
        }
        at = 0;
        while ((p = strtok(NULL, ",\n")) && at < CHECKS) snprintf(answers[at++], 17, "%s", p);
        if (at != CHECKS || p) {
            printf("FAIL line %d of %s does not have %d answers\n", i, argv[1], CHECKS);
            return 1;
        }
        o.fft_len = now.length;
        o.plan_order = now.order;
        ctx = kite_ctx_new(now.k, now.n, -1, &o);
        if (!ctx) {
            int fine = may_refuse(o.backend, now.k, now.n);
            printf("%sno %s FFT for %" PRIu64 "*2^%u-1 at length %u\n", fine ? "" : "FAIL ", argv[2], now.k, now.n,
                   now.length);
            refused++;
            fails += !fine;
            continue;
        }
        for (int j = 0; j < VALUES; j++) v[j] = kite_num_new(ctx);
        at = 0;
        do_trial(&op, &now.state);
        for (int j = 0; j < VALUES; j++) kite_num_free(ctx, v[j]);
        kite_ctx_free(ctx);
        done++;
    }
    fclose(f);
    if (i != TRIALS || !done) fails++;  // nothing tested is no pass
    printf("%d of %d numbers tested on %s, %d refused, %d failures\n%s\n", done, TRIALS, argv[2], refused,
           fails, fails ? "FAILED" : "PASSED");
    return fails != 0;
}
