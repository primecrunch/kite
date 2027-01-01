// Compare kite arithmetic against GMP for random (k, n) and random inputs.
// Usage: test_gmp [ref|neon|sme] [trials]
#include <gmp.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kite.h"

static int kite_fft_len_ok_pub(uint32_t L) {
    if (L < 16 || (L & 1)) return 0;
    while (L % 2 == 0) L /= 2;
    while (L % 3 == 0) L /= 3;
    while (L % 5 == 0) L /= 5;
    while (L % 7 == 0) L /= 7;
    return L == 1;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static void to_mpz(mpz_t r, const uint64_t *l, size_t n) {
    mpz_import(r, n, -1, sizeof(uint64_t), 0, 0, l);
}

static void from_mpz(uint64_t *l, size_t n, const mpz_t x) {
    size_t cnt = 0;
    memset(l, 0, n * sizeof(uint64_t));
    mpz_export(l, &cnt, -1, sizeof(uint64_t), 0, 0, x);
}

static int check(kite_ctx *ctx, const kite_num *x, const mpz_t want, const char *what,
                 uint64_t k, uint64_t n) {
    size_t nl = kite_limbs(ctx);
    uint64_t *l = malloc(nl * sizeof(uint64_t));
    kite_get_limbs(ctx, x, l);
    mpz_t got;
    mpz_init(got);
    to_mpz(got, l, nl);
    int bad = mpz_cmp(got, want) != 0;
    if (bad) {
        gmp_printf("FAIL %s k=%" PRIu64 " n=%" PRIu64 " L=%u\n  got  %Zx\n  want %Zx\n", what, k,
                   n, kite_fft_len(ctx), got, want);
    }
    mpz_clear(got);
    free(l);
    return bad;
}

int main(int argc, char **argv) {
    kite_opts o = {0};
    if (argc > 1 && !strcmp(argv[1], "ref")) o.backend = KITE_BACKEND_REF;
    if (argc > 1 && !strcmp(argv[1], "neon")) o.backend = KITE_BACKEND_NEON;
    if (argc > 1 && !strcmp(argv[1], "sme")) o.backend = KITE_BACKEND_SME;
    if (argc > 1 && !strcmp(argv[1], "cuda")) o.backend = KITE_BACKEND_CUDA;
    if (argc > 1 && !strcmp(argv[1], "gwnum")) o.backend = KITE_BACKEND_GWNUM;
    if (argc > 1 && !strcmp(argv[1], "c2p")) o.backend = KITE_BACKEND_C2P;
    int trials = argc > 2 ? atoi(argv[2]) : 40;
    if (argc > 3) o.threads = (uint32_t)atoi(argv[3]);
    int fails = 0, ran = 0;
    mpz_t N, a, b, t;
    mpz_inits(N, a, b, t, NULL);
    for (int tr = 0; tr < trials; tr++) {
        uint64_t k = (rng() % 10000) | 1;
        if (tr == 0) k = 1;
        if (tr == 1) k = 9357;
        uint64_t n = 600 + rng() % (tr < trials / 2 ? 3000 : 60000);
        // Odd trials force a low bits/word so k spans several top words.
        kite_opts oo = o;
        oo.plan_order = 1 + (uint32_t)(tr / 2 % 4);  // all four FFT stage orders
        if (tr & 1) {
            uint32_t L = (uint32_t)(n / (6 + rng() % 6));
            L = (L + 63) & ~63u;
            while (!kite_fft_len_ok_pub(L)) L += 64;
            oo.fft_len = L;
        }
        kite_ctx *ctx = kite_ctx_new(k, n, -1, &oo);
        if (!ctx) {
            printf("skip k=%" PRIu64 " n=%" PRIu64 " (no ctx)\n", k, n);
            continue;
        }
        ran++;
        mpz_set_ui(N, k);
        mpz_mul_2exp(N, N, n);
        mpz_sub_ui(N, N, 1);
        size_t nl = kite_limbs(ctx);
        uint64_t *l = calloc(nl, sizeof(uint64_t));
        // random a, b in [0, N)
        for (size_t i = 0; i < nl; i++) l[i] = rng();
        to_mpz(a, l, nl);
        mpz_mod(a, a, N);
        for (size_t i = 0; i < nl; i++) l[i] = rng();
        to_mpz(b, l, nl);
        mpz_mod(b, b, N);

        kite_num *x = kite_num_new(ctx), *y = kite_num_new(ctx);
        from_mpz(l, nl, a);
        kite_set_limbs(ctx, x, l);
        fails += check(ctx, x, a, "roundtrip", k, n);

        // 20 squarings
        kite_square_n(ctx, x, 20);
        mpz_set_ui(t, 1);
        mpz_mul_2exp(t, t, 20);
        mpz_powm(t, a, t, N);
        fails += check(ctx, x, t, "square", k, n);

        // multiply by b
        from_mpz(l, nl, b);
        kite_set_limbs(ctx, y, l);
        kite_mul(ctx, x, y);
        mpz_mul(t, t, b);
        mpz_mod(t, t, N);
        fails += check(ctx, x, t, "mul", k, n);

        kite_mul_small(ctx, x, 3);
        mpz_mul_ui(t, t, 3);
        mpz_mod(t, t, N);
        fails += check(ctx, x, t, "mul_small", k, n);

        // add / sub, each followed by a square that renormalises
        kite_add(ctx, x, y);
        kite_square(ctx, x);
        mpz_add(t, t, b);
        mpz_mul(t, t, t);
        mpz_mod(t, t, N);
        fails += check(ctx, x, t, "add+square", k, n);
        kite_sub(ctx, x, y);
        mpz_sub(t, t, b);
        mpz_mod(t, t, N);
        fails += check(ctx, x, t, "sub", k, n);

        // LLR-style chain: u = 4, then u = u^2 - 2, 30 times
        {
            kite_num *two = kite_num_new(ctx);
            kite_set_u64(ctx, two, 2);
            kite_set_u64(ctx, x, 4);
            mpz_set_ui(t, 4);
            for (int i = 0; i < 30; i++) {
                kite_square(ctx, x);
                kite_sub(ctx, x, two);
                mpz_mul(t, t, t);
                mpz_sub_ui(t, t, 2);
                mpz_mod(t, t, N);
            }
            fails += check(ctx, x, t, "llr-chain", k, n);
            kite_num_free(ctx, two);
        }

        // powers y^(hi*2^64 + lo): a proof's lengths, short ones, and one too long for CUDA's graph
        {
            uint64_t e[][2] = {{0, rng() | 1ull << 63}, {1, rng()}, {0, rng() >> 31}, {0, 1},
                               {0, 5}, {1, 0}, {3, ~0ull}, {rng() | 4, rng()}};
            mpz_t ee;
            mpz_init(ee);
            for (size_t i = 0; i < sizeof e / sizeof e[0]; i++) {
                kite_pow(ctx, x, y, e[i][0], e[i][1]);
                uint64_t le[2] = {e[i][1], e[i][0]};
                to_mpz(ee, le, 2);
                mpz_powm(t, b, ee, N);
                fails += check(ctx, x, t, "pow", k, n);
                kite_mul(ctx, x, y);  // the state is left fit for the next operation
                mpz_mul(t, t, b);
                mpz_mod(t, t, N);
                fails += check(ctx, x, t, "pow+mul", k, n);
            }
            fails += check(ctx, y, b, "pow leaves y", k, n);
            mpz_clear(ee);
        }

        // res64 of 3^(2^m)
        kite_set_u64(ctx, x, 3);
        kite_square_n(ctx, x, 30);
        mpz_set_ui(t, 1);
        mpz_mul_2exp(t, t, 30);
        mpz_set_ui(a, 3);
        mpz_powm(t, a, t, N);
        fails += check(ctx, x, t, "small-start", k, n);

        printf("k=%-5" PRIu64 " n=%-6" PRIu64 " L=%-6u bits/w=%5.2f maxerr=%.4f\n", k, n,
               kite_fft_len(ctx), (double)n / kite_fft_len(ctx), kite_max_roundoff(ctx));
        kite_num_free(ctx, x);
        kite_num_free(ctx, y);
        free(l);
        kite_ctx_free(ctx);
    }
    mpz_clears(N, a, b, t, NULL);
    if (!ran) fails++;  // every trial skipped is no pass
    printf("%s: %d failures in %d trials run\n", fails ? "FAILED" : "PASSED", fails, ran);
    return fails != 0;
}
