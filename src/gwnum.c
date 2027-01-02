// gwnum backend (x86-64): George Woltman's gwnum library does the arithmetic, in its SSE2, AVX,
// FMA3 and AVX-512 assembly; kite does the test, its checks and the proof around it.
//
// Unlike the other backends it stores a value as itself, not as V = x/k (ops->plain), and gwnum
// lays out its own digits and picks its own FFT length, so ctx's layout arrays are not built and
// ctx->L is gwnum's length. A requested length is a minimum: gwnum never goes below what it holds
// safe for (k, n).
//
// A product is left with its next forward FFT started, which saves a pass over memory. Operations
// that need plain digits (add, sub, mul_small, reading the value) undo that first, at the cost of
// about one squaring. In a Fermat test they are rare; the LLR test subtracts 2 after every squaring,
// so the first product after a sum is left plain, for the next sum to take as it is.
//
// Mersenne numbers (k = 1) are refused: gwnum's licence makes GIMPS the discoverer of any Mersenne
// prime found with it. See THIRD-PARTY-NOTICES.md.
#include "internal.h"

#include <stdlib.h>
#include <string.h>

#include "plat.h"

#include "gwnum.h"

typedef struct {
    gwhandle h;
    gwnum tmp;      // scratch
    int checking;   // gwnum's round-off checking is on
    int summed;     // a sum was the last operation: don't start the next product's FFT
    uint64_t bad;   // conversions that failed
} gw_state;

// gwnum detects the CPU into globals on first use, so contexts are set up one at a time.
static pthread_mutex_t setup_mu = PTHREAD_MUTEX_INITIALIZER;

static void gw_free(kite_ctx *ctx) {
    gw_state *st = ctx->bk;
    gwdone(&st->h);  // frees every gwnum too
    free(st);
    ctx->bk = NULL;
}

static int gw_init(kite_ctx *ctx) {
    if (ctx->k == 1) return -1;
    gw_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    pthread_mutex_lock(&setup_mu);
    gwinit(&st->h);
    if (st->h.GWERROR) {  // it reports only this way that the header and the library differ
        pthread_mutex_unlock(&setup_mu);
        fprintf(stderr, "kite: gwnum.h (%s) does not match the gwnum library kite was linked with\n",
                GWNUM_VERSION);
        free(st);
        return -1;
    }
    gwset_num_threads(&st->h, ctx->threads);
    // Without fft.edge the caller has no recovery from a high round-off: the 0.2 bits per word
    // kite_safe_bpw keeps in hand on the other backends.
    if (!ctx->edge) gwset_safety_margin(&st->h, 0.2);
    if (ctx->L) gwset_minimum_fftlen(&st->h, ctx->L);
    int rc = gwsetup(&st->h, (double)ctx->k, 2, (unsigned long)ctx->n, ctx->c);
    pthread_mutex_unlock(&setup_mu);
    if (rc) {
        char why[256];
        gwerror_text(&st->h, rc, why, sizeof why);
        fprintf(stderr, "kite: gwnum setup failed: %s\n", why);
        gwdone(&st->h);
        free(st);
        return -1;
    }
    ctx->bk = st;
    ctx->L = (uint32_t)gwfftlen(&st->h);
    st->tmp = gwalloc(&st->h);
    if (!st->tmp) return -1;
    gwerror_checking(&st->h, 0);
    return 0;
}

static int gw_num_init(kite_ctx *ctx, kite_num *x) {
    gw_state *st = ctx->bk;
    x->g = gwalloc(&st->h);
    if (!x->g) return -1;
    dbltogw(&st->h, 0, x->g);
    return 0;
}

static void gw_num_release(kite_ctx *ctx, kite_num *x) {
    gw_state *st = ctx->bk;
    if (x->g) gwfree(&st->h, x->g);
    x->g = NULL;
}

static void gw_copy(kite_ctx *ctx, kite_num *dst, const kite_num *src) {
    gw_state *st = ctx->bk;
    if (dst->g != src->g) gwcopy(&st->h, src->g, dst->g);
}

// Turn round-off checking on or off for the next operation, every err_every-th being checked.
static void begin(kite_ctx *ctx, gw_state *st) {
    int on = ctx->op_count++ % ctx->err_every == 0;
    if (on != st->checking) gwerror_checking(&st->h, on);
    st->checking = on;
}

static int start_next(gw_state *st) {
    int summed = st->summed;
    st->summed = 0;
    return summed ? 0 : GWMUL_STARTNEXTFFT;
}

static void finish(kite_ctx *ctx, gw_state *st) {
    if (st->checking) {
        double e = gw_get_maxerr(&st->h);
        if (e > ctx->maxerr) ctx->maxerr = e;
        gw_clear_maxerr(&st->h);
    }
    if (gw_test_for_error(&st->h)) {  // the FFT produced a NaN or an infinity
        gw_clear_error(&st->h);
        ctx->sum_errors++;
        ctx->maxerr = 1.0;  // past any limit, so the operation is redone
    }
}

static void gw_square(kite_ctx *ctx, kite_num *x) {
    gw_state *st = ctx->bk;
    begin(ctx, st);
    gwsquare2(&st->h, x->g, x->g, start_next(st));
    finish(ctx, st);
}

// y's transform is kept in y: the same value, and quicker to use again.
static void gw_mul(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    gw_state *st = ctx->bk;
    begin(ctx, st);
    gwmul3(&st->h, x->g, y->g, x->g, (x->g == y->g ? 0 : GWMUL_FFT_S2) | start_next(st));
    finish(ctx, st);
}

// g as plain digits, undoing a forward FFT that was started or done
static gwnum settle(gw_state *st, gwnum g) {
    if (!gwnum_is_not_ffted(&st->h, g)) gwunfft(&st->h, g, g);
    return g;
}

// gwnum tracks how far a sum's digits have grown and normalises it here when the squaring to come
// could not take it as it is; kite_mul_small(x, 1) makes sure.
static void gw_add(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    gw_state *st = ctx->bk;
    gwadd3o(&st->h, settle(st, x->g), settle(st, y->g), x->g, GWADD_SQUARE_INPUT);
    st->summed = 1;
}

static void gw_sub(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    gw_state *st = ctx->bk;
    gwsub3o(&st->h, settle(st, x->g), settle(st, y->g), x->g, GWADD_SQUARE_INPUT);
    st->summed = 1;
}

static void gw_mul_small(kite_ctx *ctx, kite_num *x, int64_t m) {
    gw_state *st = ctx->bk;
    settle(st, x->g);
    if (m == 1) {
        if (gwnum_is_normalized(&st->h, x->g)) return;
        dbltogw(&st->h, 0, st->tmp);
        gwadd3o(&st->h, x->g, st->tmp, x->g, GWADD_FORCE_NORMALIZE);
        return;
    }
    gwsmallmul(&st->h, (double)(m < 0 ? -m : m), x->g);
    if (m < 0) {
        dbltogw(&st->h, 0, st->tmp);
        gwsub3o(&st->h, st->tmp, x->g, x->g, GWADD_FORCE_NORMALIZE);
    }
}

static void gw_set_value(kite_ctx *ctx, kite_num *x, const uint64_t *v) {
    gw_state *st = ctx->bk;
    binary64togw(&st->h, v, ctx->nlimbs, x->g);
}

// v has ctx->nlimbs + 2 limbs. gwtobinary64 works in v and leaves its workings above the limbs it
// returns. They must be cleared: a prime's last value is 9, one limb, and would be read as composite.
static void gw_get_value(kite_ctx *ctx, const kite_num *x, uint64_t *v) {
    gw_state *st = ctx->bk;
    gwnum g = x->g;
    if (!gwnum_is_not_ffted(&st->h, g)) {
        gwunfft(&st->h, g, st->tmp);
        g = st->tmp;
    }
    size_t room = ctx->nlimbs + 2;
    long len = gwtobinary64(&st->h, g, v, (uint32_t)room);
    if (len >= 0) {
        memset(v + len, 0, (room - (size_t)len) * sizeof *v);
    } else {
        // Never two alike, so that two failures don't compare equal and pass a check.
        memset(v, 0, room * sizeof *v);
        v[0] = ++st->bad;
        gw_clear_error(&st->h);
        ctx->sum_errors++;
        ctx->maxerr = 1.0;
    }
}

void kite_gwnum_description(const kite_ctx *ctx, char *buf, size_t len) {
    gw_state *st = ctx->bk;
    char d[256];
    gwfft_description(&st->h, d);
    snprintf(buf, len, "%s", d);
}

const kite_backend_ops kite_gwnum_ops = {
    .name = "gwnum",
    .init = gw_init,
    .free = gw_free,
    .square = gw_square,
    .mul = gw_mul,
    .mul_small = gw_mul_small,
    .num_init = gw_num_init,
    .num_release = gw_num_release,
    .copy = gw_copy,
    .add = gw_add,
    .sub = gw_sub,
    .get_value = gw_get_value,
    .set_value = gw_set_value,
    .plain = 1,
};
