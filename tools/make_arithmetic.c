// The answers in tests/arithmetic.csv, computed with GMP alone: for each of the 40 numbers of
// tests/arithmetic.h, k, n and the MD5 of the value at each check.
// Usage: make_arithmetic > tests/arithmetic.csv
#include <gmp.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "../tests/arithmetic.h"
#include "md5.h"

static mpz_t N, v[VALUES];
static uint32_t n;

static void reduce(int i) { mpz_mod(v[i], v[i], N); }

static void op_random(int i, uint64_t *state) {
    uint64_t *l = malloc(8 * START_LIMBS(n));
    random_value(l, n, state);
    mpz_import(v[i], START_LIMBS(n), -1, 8, 0, 0, l);
    free(l);
}
static void op_set(int i, uint64_t value) { mpz_set_ui(v[i], value); }
static void op_square(int i, int count) {
    while (count--) mpz_mul(v[i], v[i], v[i]), reduce(i);
}
static void op_mul(int i, int j) { mpz_mul(v[i], v[i], v[j]), reduce(i); }
static void op_mul_small(int i, int m) { mpz_mul_si(v[i], v[i], m), reduce(i); }
static void op_add(int i, int j) { mpz_add(v[i], v[i], v[j]), reduce(i); }
static void op_sub(int i, int j) { mpz_sub(v[i], v[i], v[j]), reduce(i); }
static void op_pow(int i, int j, uint64_t hi, uint64_t lo) {
    mpz_t e;
    mpz_init_set_ui(e, hi);
    mpz_mul_2exp(e, e, 64);
    mpz_add_ui(e, e, lo);
    mpz_powm(v[i], v[j], e, N);
    mpz_clear(e);
}
static void op_check(int i, const char *what) {
    (void)what;
    size_t words = 0;
    uint32_t *w = calloc(mpz_sizeinbase(v[i], 2) / 32 + 2, 4);
    mpz_export(w, &words, -1, 4, -1, 0, v[i]);
    char hex[33];
    kite_md5_hex(w, 4 * words, hex);
    free(w);
    printf(",%.16s", hex);
}

int main(void) {
    static const operations op = {op_random, op_set, op_square, op_mul, op_mul_small,
                                  op_add,    op_sub, op_pow,    op_check};
    mpz_init(N);
    for (int i = 0; i < VALUES; i++) mpz_init(v[i]);
    printf("# k, n, and the first 16 digits of the MD5 of the value at each check of tests/arithmetic.h, from GMP\n"
           "# alone (tools/make_arithmetic.c). tests/test_arithmetic.c reads it.\n");
    for (int i = 0; i < TRIALS; i++) {
        trial t = trial_number(i);
        n = t.n;
        mpz_set_ui(N, t.k);
        mpz_mul_2exp(N, N, t.n);
        mpz_sub_ui(N, N, 1);
        printf("%" PRIu64 ",%" PRIu32, t.k, t.n);
        do_trial(&op, &t.state);
        printf("\n");
    }
    return 0;
}
