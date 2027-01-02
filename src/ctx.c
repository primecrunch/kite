// Context setup, digit layout, weights, conversion to/from full integers.
#include "internal.h"
#include "plat.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void *kite_alloc(size_t bytes) {
    void *p = NULL;
#ifdef _WIN32
    p = _aligned_malloc(bytes ? bytes : 128, 128);
    if (!p) return NULL;
#else
    if (posix_memalign(&p, 128, bytes ? bytes : 128)) return NULL;
#endif
    memset(p, 0, bytes);
    return p;
}

#ifdef _WIN32
void kite_free_aligned(void *p) { _aligned_free(p); }  // free() can't take _aligned_malloc's memory
#else
void kite_free_aligned(void *p) { free(p); }
#endif

#ifndef __APPLE__
// x = q/2 + r, |r| <= 1/4: rotate by q quarter turns
static void sincospi(double x, double *s, double *c) {
    double q = nearbyint(2 * x), r = x - q / 2;
    double sr = sin(M_PI * r), cr = cos(M_PI * r);
    if (r == 0) sr = 0, cr = 1;
    switch ((int64_t)q & 3) {
    case 0: *s = sr, *c = cr; break;
    case 1: *s = cr, *c = -sr; break;
    case 2: *s = -sr, *c = -cr; break;
    default: *s = -cr, *c = sr; break;
    }
}
double kite_cospi(double x) {
    double s, c;
    sincospi(x, &s, &c);
    return c;
}
double kite_sinpi(double x) {
    double s, c;
    sincospi(x, &s, &c);
    return s;
}
#endif

bool kite_fft_len_ok(uint32_t L) {
    if (L < 16 || (L & 1)) return false;
    while (L % 2 == 0) L /= 2;
    while (L % 3 == 0) L /= 3;
    while (L % 5 == 0) L /= 5;
    while (L % 7 == 0) L /= 7;
    return L == 1;
}

// Safe average bits per word. Fitted from measured round-off (tools/fit_bpw.py:
// max error <= 0.25 over a few hundred squarings) on the NEON backend:
//   21.44 - 0.305*(log2 L - 12) - 0.50*log2 k
// less a margin so that the max error over a full test stays below 0.4.
// The fit itself is where gwnum puts its FFT limits (prst -fft info: 4813 at 400K 13.44 bits per
// word against a fit of 13.30, 2007 at 240K 14.23 against 14.15); kite_prp runs there, with
// round-off checked on every operation and a careful redo of any over the limit.
#define BPW_MARGIN 0.2
double kite_fit_bpw(uint32_t L, uint64_t k) {
    return 21.44 - 0.305 * (log2((double)L) - 12) - 0.50 * log2((double)k);
}
double kite_safe_bpw(uint32_t L, uint64_t k) { return kite_fit_bpw(L, k) - BPW_MARGIN; }

// How far past the fit kite_prp's careful redos stay cheap. Complete tests at fit + delta
// (2026-10-18, careful redos counted, every residue checked): 28K +0.05 (+0.10: a careful redo
// fails), 48K +0.15, 64K +0.20, 96K +0.15, 128K +0.15 (+0.20 fails), and 4813*2^5500155-1 at 400K
// (+0.13) ran with 349 careful redos and none failed. Each step is a notch inside the failures.
static double edge_delta(uint32_t L) { return L < 40960 ? 0.05 : L < 163840 ? 0.10 : 0.15; }
double kite_edge_bpw(uint32_t L, uint64_t k) { return kite_fit_bpw(L, k) + edge_delta(L); }

// Measured squaring times (us) per FFT length, loaded from a tuning file with
// lines "L us [order [rows]]" (see `kite tune`; order as kite_opts.plan_order bits, rows the
// matrix rows R or 0 for the default shape,
// 0 if absent). Path: $KITE_FFT_TIMES, else ~/.kite/fft_times.txt, else the
// built-in table from M4 and M4 Pro measurements (fft_times_default.h).
static struct {
    uint32_t n;
    uint32_t *L;
    double *us;
    uint8_t *ord;
    uint32_t *rows;
} g_times;

#include "fft_times_default.h"

static void add_time(uint32_t L, double us, uint32_t ord, uint32_t rows, uint32_t *cap) {
    if (g_times.n == *cap) {
        *cap = *cap ? 2 * *cap : 256;
        g_times.L = realloc(g_times.L, *cap * sizeof(uint32_t));
        g_times.us = realloc(g_times.us, *cap * sizeof(double));
        g_times.ord = realloc(g_times.ord, *cap);
        g_times.rows = realloc(g_times.rows, *cap * sizeof(uint32_t));
    }
    g_times.L[g_times.n] = L;
    g_times.ord[g_times.n] = (uint8_t)ord;
    g_times.rows[g_times.n] = rows;
    g_times.us[g_times.n++] = us;
}

static void load_default_times(void) {
    uint32_t cap = 0;
    for (size_t i = 0; i < sizeof kite_default_times / sizeof kite_default_times[0]; i++)
        add_time(kite_default_times[i].L, kite_default_times[i].us, kite_default_times[i].ord,
                 kite_default_times[i].rows, &cap);
}

static void read_times(void) {
    char path[1024];
    const char *p = getenv("KITE_FFT_TIMES");
    if (!p) {
        const char *home = plat_home();
        if (home) {
            snprintf(path, sizeof path, "%s/.kite/fft_times.txt", home);
            p = path;
        }
    }
    FILE *f = p ? fopen(p, "r") : NULL;
    if (!f) {
        if (!getenv("KITE_NO_DEFAULT_TIMES")) load_default_times();
        return;
    }
    uint32_t cap = 0, L, ord, rows;
    double us;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        int got = sscanf(line, "%u %lf %u %u", &L, &us, &ord, &rows);
        if (got < 2) continue;
        if (got < 3 || ord > 3) ord = 0;
        if (got < 4) rows = 0;
        add_time(L, us, ord, rows, &cap);
    }
    fclose(f);
}

// Read once, by the first test to ask, while any others starting with it wait: several of a host's
// tests filling the table together freed its arrays twice and took the host down.
static void load_times(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, read_times);
}

uint32_t kite_tuned_rows(uint32_t L) {
    load_times();
    for (uint32_t i = 0; i < g_times.n; i++) {
        if (g_times.L[i] == L) return g_times.rows[i];
    }
    return 0;
}

uint32_t kite_tuned_plan_order(uint32_t L) {
    load_times();
    for (uint32_t i = 0; i < g_times.n; i++) {
        if (g_times.L[i] == L) return g_times.ord[i];
    }
    return 0;
}

static double measured_us(uint32_t L) {
    for (uint32_t i = 0; i < g_times.n; i++) {
        if (g_times.L[i] == L) return g_times.us[i];
    }
    return -1;
}

// Heuristic relative cost when no measurement is available: odd radices cost more per point
// than radix 8/4/2. The penalties are fitted to tune/fft_times_m4pro.txt (one core, 32K-192K):
// each factor of 3, 5 or 7 costs about 2%, 4% and 5% at L near 2^17. Every length there with
// both 3 and 7 that ran 2.4-4x slow (100800, 108864, ..., 169344) is divisible by 21, so those
// are never chosen without a measurement.
static double cost_model(uint32_t L) {
    double c = log2((double)L);
    if (L % 21 == 0) c += 100;
    uint32_t m = L;
    while (m % 3 == 0) { m /= 3; c += 0.35; }
    while (m % 5 == 0) { m /= 5; c += 0.65; }
    while (m % 7 == 0) { m /= 7; c += 0.85; }
    return (double)L * c;
}

static bool len_usable(uint32_t L) { return L % 64 == 0 && kite_fft_len_ok(L); }

static uint32_t choose_len(uint64_t k, uint64_t n, int edge, double margin, double room);

uint32_t kite_choose_fft_len(uint64_t k, uint64_t n) { return choose_len(k, n, 0, BPW_MARGIN, 0.25); }
uint32_t kite_choose_fft_len_edge(uint64_t k, uint64_t n) { return choose_len(k, n, 1, 0, 0); }

// bits per word allowed at L: the fit less margin, or kite_edge_bpw
static double allowed(uint32_t L, uint64_t k, int edge, double margin) {
    return edge ? kite_edge_bpw(L, k) : kite_fit_bpw(L, k) - margin;
}

static uint32_t choose_len(uint64_t k, uint64_t n, int edge, double margin, double room) {
    if (n < 2048) {
        // tiny numbers (reference backend): short power-of-two lengths
        for (uint32_t L = 16; L <= n; L *= 2) {
            if ((double)n / L <= allowed(L, k, edge, margin)) return L;
        }
        return 0;
    }
    uint32_t Lmin = 0;
    for (uint32_t L = 64; L && L < (1u << 28); L += 64) {
        if (len_usable(L) && (double)n / L <= allowed(L, k, edge, margin)) {
            Lmin = L;
            break;
        }
    }
    if (!Lmin) return 0;
    load_times();
    // among safe lengths up to 30% longer, pick the cheapest of those with ROOM bits per word to
    // spare, unless none in the range has that room. At the edge of kite_safe_bpw the max error
    // reaches ~0.3 within a few thousand squarings (28672 for 2007*2^425985-1: 0.31 in 20000,
    // 172800 for 6073*2^2290815-1: 0.28 in 5000), so a full test runs into Gerbicz retries;
    // with the room it stays near 0.1 (30720: 0.08, 184320: 0.09)
    uint32_t best = Lmin;
    double bestc = 1e300;
    // With measurements, only measured lengths are candidates (`kite tune` records every length
    // the NEON backend can shape); without any in the range, the heuristic over all of them.
    int measured = 0, roomy = 0;
    const double ROOM = room;
    for (uint32_t L = Lmin; L <= Lmin + Lmin / 10 * 3; L += 64) {
        if (!len_usable(L)) continue;
        if (measured_us(L) >= 0) measured = 1;
    }
    for (uint32_t L = Lmin; L <= Lmin + Lmin / 10 * 3; L += 64) {
        if (!len_usable(L) || (measured && measured_us(L) < 0)) continue;
        if ((double)n / L <= allowed(L, k, edge, margin) - ROOM) roomy = 1;
    }
    for (uint32_t L = Lmin; L <= Lmin + Lmin / 10 * 3; L += 64) {
        if (!len_usable(L) || (measured && measured_us(L) < 0)) continue;
        if (roomy && (double)n / L > allowed(L, k, edge, margin) - ROOM) continue;
        double c = measured ? measured_us(L) : cost_model(L);
        if (c < bestc) {
            bestc = c;
            best = L;
        }
    }
    return best;
}

uint32_t kite_next_fft_len(uint32_t L) {
    for (uint32_t M = (L / 64 + 1) * 64; M && M < (1u << 28); M += 64) {
        if (kite_fft_len_ok(M)) return M;
    }
    return 0;
}

// log2(k) - floor(log2(k)) as a 64-bit binary fraction, by repeated squaring in
// fixed point (each square yields one bit). Accurate to a few units of 2^-60,
// far below what double weights can resolve.
static uint64_t log2_frac64(uint64_t k) {
    int e = 63 - __builtin_clzll(k);
    // y in [1, 2) with 62 fractional bits
    unsigned __int128 y = (unsigned __int128)k << (62 - e);
    uint64_t f = 0;
    for (int i = 0; i < 64; i++) {
        y = (y * y) >> 62;
        f <<= 1;
        if (y >> 63) {  // y >= 2
            f |= 1;
            y >>= 1;
        }
    }
    return f;
}

// T' = n + floor(log2 k) + frac/2^64. Everything (digit boundaries and weights)
// is defined from T' with exact integer arithmetic; z^L = 2^T' differs from
// k*2^n by a relative 2^-64, which is below double precision.
uint64_t kite_s_at(const kite_ctx *ctx, uint64_t j) {
    // s_j = ceil(j*T'/L), T'*2^64 = (n + ilog2k)*2^64 + lam
    unsigned __int128 num = (unsigned __int128)j * ctx->lam;
    unsigned __int128 den = (unsigned __int128)ctx->L << 64;
    uint64_t ik = (uint64_t)(63 - __builtin_clzll(ctx->k));
    unsigned __int128 whole = (unsigned __int128)j * (ctx->n + ik);
    // ceil((whole*2^64 + num) / (L*2^64)) without overflowing 128 bits:
    // whole = qa*L + ra; then ceil((ra*2^64 + num)/(L*2^64)) + qa
    unsigned __int128 qa = whole / ctx->L, ra = whole % ctx->L;
    unsigned __int128 top = (ra << 64) + num;
    return (uint64_t)(qa + (top + den - 1) / den);
}

// w_j = 2^{s_j - j*T'/L}; the exponent is an exact ratio of integers.
double kite_weight(const kite_ctx *ctx, uint64_t j, uint64_t sj) {
    uint64_t ik = (uint64_t)(63 - __builtin_clzll(ctx->k));
    unsigned __int128 whole = (unsigned __int128)j * (ctx->n + ik);
    unsigned __int128 qa = whole / ctx->L, ra = whole % ctx->L;
    // s_j - j*T'/L = (s_j - qa) - (ra*2^64 + j*lam) / (L*2^64)
    unsigned __int128 num = ((unsigned __int128)(sj - qa) * ctx->L << 64) -
                            ((ra << 64) + (unsigned __int128)j * ctx->lam);
    // num / (L*2^64) in [0, 1): take the top 64 bits of the fraction
    double frac = (double)(num / ctx->L) / 18446744073709551616.0;
    return exp2(frac);
}

static int build_layout(kite_ctx *ctx) {
    uint32_t L = ctx->L;
    uint64_t n = ctx->n, k = ctx->k;
    ctx->lam = log2_frac64(k);
    uint64_t s = 0;
    ctx->top_t = L;
    for (uint32_t j = 0; j < L; j++) {
        uint64_t s_next = kite_s_at(ctx, j + 1);
        if (s_next < s || s_next - s > 40) return -1;
        ctx->bits[j] = (uint8_t)(s_next - s);
        if (s_next > n && ctx->top_t == L) {
            ctx->top_t = j;
            ctx->top_st = s;
        }
        ctx->w[j] = kite_weight(ctx, j, s);
        ctx->oscale[j] = (double)k / ctx->w[j];
        s = s_next;
    }
    ctx->sL = s;
    if (ctx->top_t == L) ctx->top_st = s;  // k == 1: only the final carry folds
    ctx->top_m = (uint32_t)(n - ctx->top_st);
    if (ctx->sL - ctx->top_st > 100 || ctx->top_t == 0) return -1;
    return 0;
}

static kite_ctx *ctx_on(kite_backend b, uint64_t k, uint64_t n, int32_t c, const kite_opts *o) {
    if (c != -1 || k == 0 || (k & 1) == 0 || n < 8) return NULL;
    if (k >= (1ull << 30)) return NULL;
    kite_ctx *ctx = calloc(1, sizeof *ctx);
    if (!ctx) return NULL;
    ctx->k = k;
    ctx->n = n;
    ctx->c = c;
    int plain = b == KITE_BACKEND_GWNUM;  // the backend has its own layout and FFT length
    ctx->L = plain           ? (o ? o->fft_len : 0)
           : o && o->fft_len ? o->fft_len
           : o && o->edge   ? kite_choose_fft_len_edge(k, n)
                            : kite_choose_fft_len(k, n);
    ctx->threads = o && o->threads ? o->threads : 1;
    ctx->variant = o ? o->variant : 0;
    ctx->edge = o ? o->edge : 0;
    ctx->plan_order = o && o->plan_order ? (o->plan_order - 1) & 3 : kite_tuned_plan_order(ctx->L);
    ctx->rows = o && o->rows ? o->rows : kite_tuned_rows(ctx->L);
    ctx->err_every = 1;
    ctx->nlimbs = (n + 64 + 63) / 64;
    ctx->Nlimbs = calloc(ctx->nlimbs, sizeof(uint64_t));
    if (!ctx->Nlimbs) goto fail;
    if (!plain) {
        if (!kite_fft_len_ok(ctx->L) || ctx->L > n) goto fail;
        ctx->bits = malloc(ctx->L);
        ctx->w = kite_alloc(ctx->L * sizeof(double));
        ctx->oscale = kite_alloc(ctx->L * sizeof(double));
        ctx->tmpdig = kite_alloc(ctx->L * sizeof(int64_t));
        if (!ctx->bits || !ctx->w || !ctx->oscale || !ctx->tmpdig) goto fail;
        if (build_layout(ctx)) goto fail;
    }

    // N = k*2^n - 1
    {
        uint64_t sh = n % 64, lw = n / 64;
        ctx->Nlimbs[lw] = k << sh;
        if (sh && lw + 1 < ctx->nlimbs) ctx->Nlimbs[lw + 1] = k >> (64 - sh);
        for (size_t i = 0; i < ctx->nlimbs; i++) {  // subtract 1
            if (ctx->Nlimbs[i]--) break;
        }
    }

    switch (b) {
    case KITE_BACKEND_REF:
        ctx->ops = &kite_ref_ops;
        break;
#ifdef KITE_HAVE_NEON
    case KITE_BACKEND_AUTO:
    case KITE_BACKEND_NEON:
        ctx->ops = &kite_neon_ops;
        break;
    case KITE_BACKEND_SME:
        ctx->ops = &kite_sme_ops;
        break;
#else
    case KITE_BACKEND_AUTO:
#endif
    case KITE_BACKEND_C2P:
        ctx->ops = &kite_f2_ops;
        break;
#ifdef KITE_HAVE_CUDA
    case KITE_BACKEND_CUDA:
        ctx->ops = &kite_cuda_ops;
        break;
#endif
#ifdef KITE_HAVE_GWNUM
    case KITE_BACKEND_GWNUM:
        ctx->ops = &kite_gwnum_ops;
        break;
#endif
    default:
        goto fail;
    }
    if (ctx->ops->init(ctx)) {
        // tiny sizes the fast backend cannot shape fall back to the reference
        if (b != KITE_BACKEND_AUTO || ctx->ops == &kite_ref_ops) goto fail;
        if (ctx->bk) ctx->ops->free(ctx);
        ctx->ops = &kite_ref_ops;
        if (ctx->ops->init(ctx)) goto fail;
    }
    return ctx;
fail:
    kite_ctx_free(ctx);
    return NULL;
}

kite_ctx *kite_ctx_new(uint64_t k, uint64_t n, int32_t c, const kite_opts *o) {
    kite_backend b = o ? o->backend : KITE_BACKEND_AUTO;
#ifdef KITE_HAVE_GWNUM
    if (b == KITE_BACKEND_AUTO && k != 1) {
        // For a tiny n gwnum can have no FFT of the length asked for, as k has to fit in four words of it:
        // on AVX-512 up to n = 2,000 with the largest k. The portable C does those, at no less than the
        // length it needs, as the one asked for may be next after gwnum's.
        kite_ctx *ctx = ctx_on(KITE_BACKEND_GWNUM, k, n, c, o);
        if (ctx || n >= 10000) return ctx;
        kite_opts portable = o ? *o : (kite_opts){0};
        uint32_t L = kite_choose_fft_len(k, n);
        if (portable.fft_len && portable.fft_len < L) portable.fft_len = L;
        return ctx_on(b, k, n, c, &portable);
    }
#endif
    return ctx_on(b, k, n, c, o);
}

void kite_ctx_distrust(kite_ctx *ctx) { ctx->suspect = 1; }

void kite_ctx_free(kite_ctx *ctx) {
    if (!ctx) return;
    if (ctx->ops && ctx->bk) ctx->ops->free(ctx);
    free(ctx->bits);
    kite_free_aligned(ctx->w);
    kite_free_aligned(ctx->oscale);
    kite_free_aligned(ctx->tmpdig);
    free(ctx->Nlimbs);
    free(ctx);
}

uint32_t kite_fft_len(const kite_ctx *ctx) { return ctx->L; }
#ifdef KITE_HAVE_CUDA
uint32_t kite_cuda_transform_len(const kite_ctx *ctx);
uint32_t kite_cuda_transform_primes(const kite_ctx *ctx);
#endif
uint32_t kite_transform_len(const kite_ctx *ctx) {
#ifdef KITE_HAVE_CUDA
    if (ctx->ops == &kite_cuda_ops) return kite_cuda_transform_len(ctx);
#endif
    return ctx->L;
}
uint32_t kite_transform_primes(const kite_ctx *ctx) {
#ifdef KITE_HAVE_CUDA
    if (ctx->ops == &kite_cuda_ops) return kite_cuda_transform_primes(ctx);
#endif
    (void)ctx;
    return 0;
}
const char *kite_backend_name(const kite_ctx *ctx) { return ctx->ops->name; }
#ifdef KITE_HAVE_GWNUM
void kite_gwnum_description(const kite_ctx *ctx, char *buf, size_t len);
#endif
void kite_fft_description(const kite_ctx *ctx, char *buf, size_t len) {
#ifdef KITE_HAVE_GWNUM
    if (ctx->ops == &kite_gwnum_ops) {
        kite_gwnum_description(ctx, buf, len);
        return;
    }
#endif
    uint32_t L = kite_transform_len(ctx), primes = kite_transform_primes(ctx);  // primes: 0 on a CPU
    char lab[32];
    if (L % (1u << 20) == 0) snprintf(lab, sizeof lab, "%uM", L >> 20);
    else if (L % 1024 == 0) snprintf(lab, sizeof lab, "%uK", L >> 10);
    else snprintf(lab, sizeof lab, "%u", L);
    if (primes) snprintf(buf, len, "CUDA FFT length %s, %u prime%s", lab, primes, primes == 1 ? "" : "s");
    else snprintf(buf, len, "NEON FFT length %s", lab);
}
int kite_exact(const kite_ctx *ctx) { return ctx->ops->exact; }
uint32_t kite_variant(const kite_ctx *ctx) { return ctx->variant; }

#ifdef KITE_HAVE_CUDA
int kite_cuda_best_tests(uint64_t k, uint64_t n, int again);
int kite_cuda_known_tests(uint64_t k, uint64_t n, int again);
const char *kite_cuda_device_name(void);
#endif
static int gpu_tests(uint64_t k, uint64_t n, int again) {
#ifdef KITE_HAVE_CUDA
    return kite_cuda_best_tests(k, n, again);
#else
    (void)k;
    (void)n;
    (void)again;
    return 1;
#endif
}
static int gpu_tests_known(uint64_t k, uint64_t n, int again) {
#ifdef KITE_HAVE_CUDA
    return kite_cuda_known_tests(k, n, again);
#else
    (void)k;
    (void)n;
    (void)again;
    return 1;
#endif
}
int kite_gpu_tests(uint64_t k, uint64_t n) { return gpu_tests(k, n, 0); }
int kite_gpu_tests_known(uint64_t k, uint64_t n) { return gpu_tests_known(k, n, 0); }
int kite_gpu_tests_again(uint64_t k, uint64_t n) { return gpu_tests(k, n, 1); }
int kite_gpu_tests_again_known(uint64_t k, uint64_t n) { return gpu_tests_known(k, n, 1); }
const char *kite_gpu_name(const kite_ctx *ctx) {
#ifdef KITE_HAVE_CUDA
    if (ctx->ops == &kite_cuda_ops) return kite_cuda_device_name();
#endif
    (void)ctx;
    return NULL;
}
#ifdef KITE_HAVE_CUDA
int kite_cuda_devices(kite_gpu_device *out, int max, const char **why);
int kite_cuda_driver_version(void);
#endif
int kite_gpu_devices(kite_gpu_device *out, int max, const char **why) {
#ifdef KITE_HAVE_CUDA
    return kite_cuda_devices(out, max, why);
#else
    (void)out;
    (void)max;
    if (why) *why = "kite was built without CUDA";
    return -1;
#endif
}
int kite_gpu_driver_version(void) {
#ifdef KITE_HAVE_CUDA
    return kite_cuda_driver_version();
#else
    return 0;
#endif
}
double kite_max_roundoff(const kite_ctx *ctx) { return ctx->maxerr; }
void kite_reset_roundoff(kite_ctx *ctx) { ctx->maxerr = 0; }
void kite_set_roundoff_check(kite_ctx *ctx, uint32_t every) { ctx->err_every = every ? every : 1; }
void kite_set_sum_check(kite_ctx *ctx, int on) { ctx->sum_on = on; }
uint32_t kite_sum_errors(const kite_ctx *ctx) { return ctx->sum_errors; }
size_t kite_limbs(const kite_ctx *ctx) { return ctx->nlimbs; }

kite_num *kite_num_new(kite_ctx *ctx) {
    kite_num *x = calloc(1, sizeof *x);
    if (!x) return NULL;
    if (ctx->ops->num_init) {
        if (ctx->ops->num_init(ctx, x)) {
            free(x);
            return NULL;
        }
        return x;
    }
    x->d = kite_alloc(ctx->num_doubles * sizeof(double));
    if (!x->d) {
        free(x);
        return NULL;
    }
    return x;
}

void kite_num_free(kite_ctx *ctx, kite_num *x) {
    if (!x) return;
    if (ctx->ops->num_release) ctx->ops->num_release(ctx, x);
    kite_free_aligned(x->d);
    free(x);
}

void kite_copy(kite_ctx *ctx, kite_num *dst, const kite_num *src) {
    kite_sum_forget(ctx, dst);
    if (ctx->ops->copy) {
        ctx->ops->copy(ctx, dst, src);
        return;
    }
    memcpy(dst->d, src->d, ctx->num_doubles * sizeof(double));
}

void kite_square(kite_ctx *ctx, kite_num *x) { ctx->ops->square(ctx, x); }

void kite_square_n(kite_ctx *ctx, kite_num *x, uint64_t count) {
    if (ctx->ops->square_n) return ctx->ops->square_n(ctx, x, count);
    for (uint64_t i = 0; i < count; i++) ctx->ops->square(ctx, x);
}

void kite_mul(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    kite_sum_forget(ctx, x);
    ctx->ops->mul(ctx, x, y);
}
void kite_pow(kite_ctx *ctx, kite_num *x, const kite_num *y, uint64_t hi, uint64_t lo) {
    kite_sum_forget(ctx, x);
    if (ctx->ops->pow && !ctx->ops->pow(ctx, x, y, hi, lo)) return;
    int bit = 127;
    while (bit > 0 && !((bit > 63 ? hi >> (bit - 64) : lo >> bit) & 1)) bit--;
    kite_copy(ctx, x, y);
    while (--bit >= 0) {
        kite_square(ctx, x);
        if ((bit > 63 ? hi >> (bit - 64) : lo >> bit) & 1) kite_mul(ctx, x, y);
    }
}
void kite_mul_small(kite_ctx *ctx, kite_num *x, int64_t m) {
    kite_sum_forget(ctx, x);
    ctx->ops->mul_small(ctx, x, m);
}

// Every backend stores weighted digits put through linear FFT stages, so the arrays add.
void kite_add(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    kite_sum_forget(ctx, x);
    if (ctx->ops->add) {
        ctx->ops->add(ctx, x, y);
        return;
    }
    for (size_t i = 0; i < ctx->num_doubles; i++) x->d[i] += y->d[i];
}

void kite_sub(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    kite_sum_forget(ctx, x);
    if (ctx->ops->sub) {
        ctx->ops->sub(ctx, x, y);
        return;
    }
    for (size_t i = 0; i < ctx->num_doubles; i++) x->d[i] -= y->d[i];
}

// Fold the top region (digits t..L-1 plus carry c at 2^{s_L}) so that it
// holds a value in [-k*2^m/2, k*2^m/2) (m = n - s_t); returns the amount to
// add into digit 0.
static int64_t fold_top(const kite_ctx *ctx, int64_t *dig, int64_t c) {
    uint32_t L = ctx->L, t = ctx->top_t;
    __int128 H = (__int128)c << (ctx->sL - ctx->top_st);
    uint64_t pos = 0;
    for (uint32_t j = t; j < L; j++) {
        H += (__int128)dig[j] << pos;
        pos += ctx->bits[j];
    }
    unsigned m = ctx->top_m;
    __int128 lo = H & (((__int128)1 << m) - 1);
    __int128 hi = H >> m;  // floor
    __int128 kk = (__int128)ctx->k;
    __int128 q = hi >= 0 ? hi / kk : -((-hi + kk - 1) / kk);
    __int128 top = lo + ((hi - q * kk) << m);
    __int128 span = kk << m;
    if (2 * top >= span) {  // subtract k*2^n == 1
        top -= span;
        q += 1;
    }
    for (uint32_t j = t; j < L - 1; j++) {
        unsigned b = ctx->bits[j];
        __int128 qq = (top + ((__int128)1 << (b - 1))) >> b;
        dig[j] = (int64_t)(top - (qq << b));
        top = qq;
    }
    if (t < L) dig[L - 1] = (int64_t)top;  // for k == 1 there is no top region
    return (int64_t)q;
}

// Balanced-digit carry propagation with the top fold.
void kite_carry_digits(const kite_ctx *ctx, int64_t *dig) {
    uint32_t L = ctx->L;
    int64_t carry = 0;
    for (uint32_t j = 0; j < L; j++) {
        unsigned b = ctx->bits[j];
        int64_t v = dig[j] + carry;
        int64_t q = (v + (1ll << (b - 1))) >> b;  // digit in [-2^(b-1), 2^(b-1))
        dig[j] = v - (q << b);
        carry = q;
    }
    for (int pass = 0; pass < 64; pass++) {
        // carry is at place 2^{s_L}; the fold returns an amount for digit 0
        carry = fold_top(ctx, dig, carry);
        uint32_t j;
        for (j = 0; j < ctx->top_t && carry; j++) {
            unsigned b = ctx->bits[j];
            int64_t v = dig[j] + carry;
            int64_t q = (v + (1ll << (b - 1))) >> b;
            dig[j] = v - (q << b);
            carry = q;
        }
        if (!carry) return;
        // the ripple reached the top region: add it there and fold again
        // (for k == 1 there is no top region and the carry is at 2^{s_L})
        if (ctx->top_t < ctx->L) {
            dig[ctx->top_t] += carry;
            carry = 0;
        }
    }
}

// ---- conversion between digits and full integers -------------------------

void kite_limbs_add_bits(uint64_t *a, size_t na, uint64_t pos, uint64_t v) {
    // a += v << pos, v < 2^64
    size_t w = pos / 64;
    unsigned sh = pos % 64;
    unsigned __int128 t = (unsigned __int128)v << sh;
    uint64_t lo = (uint64_t)t, hi = (uint64_t)(t >> 64);
    unsigned __int128 s = (unsigned __int128)a[w] + lo;
    a[w] = (uint64_t)s;
    uint64_t c = (uint64_t)(s >> 64) + hi;
    for (size_t i = w + 1; c && i < na; i++) {
        s = (unsigned __int128)a[i] + c;
        a[i] = (uint64_t)s;
        c = (uint64_t)(s >> 64);
    }
}

int kite_limbs_cmp(const uint64_t *a, const uint64_t *b, size_t n) {
    for (size_t i = n; i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

void kite_limbs_sub(uint64_t *a, const uint64_t *b, size_t n) {
    uint64_t borrow = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned __int128 d = (unsigned __int128)a[i] - b[i] - borrow;
        a[i] = (uint64_t)d;
        borrow = (uint64_t)(d >> 64) & 1;
    }
}

// Bits [pos, pos+cnt) of a, cnt <= 64.
uint64_t kite_limbs_get_bits(const uint64_t *a, size_t na, uint64_t pos, unsigned cnt) {
    size_t w = pos / 64;
    unsigned sh = pos % 64;
    if (w >= na) return 0;
    unsigned __int128 v = a[w] >> sh;
    if (sh && w + 1 < na) v |= (unsigned __int128)a[w + 1] << (64 - sh);
    if (!sh && w + 1 < na) v |= (unsigned __int128)a[w + 1] << 64;
    return cnt >= 64 ? (uint64_t)v : (uint64_t)v & ((1ull << cnt) - 1);
}

// a = (a mod 2^n) + q + r*2^n where a>>n = q*k + r; then reduce below N.
// Requires a>>n < 2^120; uses k*2^n == 1 (mod N).
void kite_reduce_mod_N(const kite_ctx *ctx, uint64_t *a, size_t na) {
    uint64_t n = ctx->n, k = ctx->k;
    for (int pass = 0; pass < 4; pass++) {
        size_t w = n / 64;
        unsigned sh = n % 64;
        unsigned __int128 h = 0;
        for (size_t i = na; i-- > w;) h = (h << 64) | a[i];
        h >>= sh;
        if (!h) break;
        if (sh) a[w] &= (1ull << sh) - 1;
        else a[w] = 0;
        for (size_t i = w + 1; i < na; i++) a[i] = 0;
        unsigned __int128 q = h / k;
        uint64_t r = (uint64_t)(h % k);
        kite_limbs_add_bits(a, na, n, r);
        kite_limbs_add_bits(a, na, 0, (uint64_t)q);
        if (q >> 64) kite_limbs_add_bits(a, na, 64, (uint64_t)(q >> 64));
    }
    while (kite_limbs_cmp(a, ctx->Nlimbs, ctx->nlimbs) >= 0) kite_limbs_sub(a, ctx->Nlimbs, ctx->nlimbs);
}

// mul * (sum of the positive or negative digits) mod N, into a (na limbs).
static void signed_part_mod_N(const kite_ctx *ctx, const int64_t *dig, int sign, uint64_t mul,
                              uint64_t *a, size_t na) {
    memset(a, 0, na * sizeof(uint64_t));
    uint64_t s = 0;
    for (uint32_t j = 0; j < ctx->L; j++) {
        int64_t d = dig[j];
        if (sign > 0 && d > 0) kite_limbs_add_bits(a, na, s, (uint64_t)d);
        if (sign < 0 && d < 0) kite_limbs_add_bits(a, na, s, (uint64_t)-d);
        s += ctx->bits[j];
    }
    unsigned __int128 c = 0;
    for (size_t i = 0; i < na; i++) {
        c += (unsigned __int128)a[i] * mul;
        a[i] = (uint64_t)c;
        c >>= 64;
    }
    kite_reduce_mod_N(ctx, a, na);
}

// mul * (sum dig[j] 2^{s_j}) mod N, into out (ctx->nlimbs limbs, in [0, N)).
static void digits_mod_N(const kite_ctx *ctx, const int64_t *dig, uint64_t mul, uint64_t *out) {
    size_t na = (ctx->sL + 64) / 64 + 2;
    uint64_t *p = calloc(na, sizeof(uint64_t)), *m = calloc(na, sizeof(uint64_t));
    signed_part_mod_N(ctx, dig, 1, mul, p, na);
    signed_part_mod_N(ctx, dig, -1, mul, m, na);
    if (kite_limbs_cmp(p, m, ctx->nlimbs) < 0) {
        uint64_t carry = 0;  // p += N
        for (size_t i = 0; i < ctx->nlimbs; i++) {
            unsigned __int128 t = (unsigned __int128)p[i] + ctx->Nlimbs[i] + carry;
            p[i] = (uint64_t)t;
            carry = (uint64_t)(t >> 64);
        }
    }
    kite_limbs_sub(p, m, ctx->nlimbs);
    memcpy(out, p, ctx->nlimbs * sizeof(uint64_t));
    free(p);
    free(m);
}

void kite_digits_to_value(const kite_ctx *ctx, const int64_t *dig, uint64_t *v) {
    digits_mod_N(ctx, dig, 1, v);
}

void kite_value_to_digits(const kite_ctx *ctx, const uint64_t *v, int64_t *dig) {
    size_t nl = ctx->nlimbs;
    uint64_t s = 0;
    for (uint32_t j = 0; j + 1 < ctx->L; j++) {
        dig[j] = (int64_t)kite_limbs_get_bits(v, nl, s, ctx->bits[j]);
        s += ctx->bits[j];
    }
    dig[ctx->L - 1] = (int64_t)kite_limbs_get_bits(v, nl, s, 64);  // < 2^{s_L - s_{L-1}}
    kite_carry_digits(ctx, dig);
}

void kite_get_limbs(kite_ctx *ctx, const kite_num *x, uint64_t *limbs) {
    if (ctx->ops->plain) {
        size_t np = ctx->nlimbs + 2;
        uint64_t *v = calloc(np, sizeof(uint64_t));
        ctx->ops->get_value(ctx, x, v);
        kite_reduce_mod_N(ctx, v, np);
        memcpy(limbs, v, ctx->nlimbs * sizeof(uint64_t));
        free(v);
        return;
    }
    if (!ctx->ops->get_value) {
        int64_t *dig = ctx->tmpdig;
        ctx->ops->to_digits(ctx, x, dig);
        digits_mod_N(ctx, dig, ctx->k, limbs);  // stored V = x/k, so x = k*V
        return;
    }
    size_t na = ctx->nlimbs + 2;
    uint64_t *a = calloc(na, sizeof(uint64_t));
    ctx->ops->get_value(ctx, x, a);
    unsigned __int128 c = 0;  // x = k*V
    for (size_t i = 0; i < na; i++) {
        c += (unsigned __int128)a[i] * ctx->k;
        a[i] = (uint64_t)c;
        c >>= 64;
    }
    kite_reduce_mod_N(ctx, a, na);
    memcpy(limbs, a, ctx->nlimbs * sizeof(uint64_t));
    free(a);
}

void kite_set_limbs(kite_ctx *ctx, kite_num *x, const uint64_t *limbs) {
    kite_sum_forget(ctx, x);
    if (ctx->ops->plain) {
        ctx->ops->set_value(ctx, x, limbs);
        return;
    }
    size_t nl = ctx->nlimbs + 1;
    uint64_t *a = calloc(nl, sizeof(uint64_t));
    memcpy(a, limbs, ctx->nlimbs * sizeof(uint64_t));
    // V = x*2^n mod N: x = q*k + r  ->  V = q + r*2^n
    unsigned __int128 r = 0;
    for (size_t i = nl; i-- > 0;) {
        r = (r << 64) | a[i];
        a[i] = (uint64_t)(r / ctx->k);
        r %= ctx->k;
    }
    kite_limbs_add_bits(a, nl, ctx->n, (uint64_t)r);
    if (kite_limbs_cmp(a, ctx->Nlimbs, ctx->nlimbs) >= 0 && !a[nl - 1]) {
        kite_limbs_sub(a, ctx->Nlimbs, ctx->nlimbs);
    }
    if (ctx->ops->set_value) {
        ctx->ops->set_value(ctx, x, a);
    } else {
        int64_t *dig = ctx->tmpdig;
        kite_value_to_digits(ctx, a, dig);
        ctx->ops->from_digits(ctx, x, dig);
    }
    free(a);
}

void kite_set_u64(kite_ctx *ctx, kite_num *x, uint64_t v) {
    kite_sum_forget(ctx, x);
    uint64_t *t = calloc(ctx->nlimbs, sizeof(uint64_t));
    t[0] = v;
    kite_set_limbs(ctx, x, t);
    free(t);
}

uint64_t kite_res64(kite_ctx *ctx, const kite_num *x) {
    uint64_t *t = malloc(ctx->nlimbs * sizeof(uint64_t));
    kite_get_limbs(ctx, x, t);
    uint64_t r = t[0];
    free(t);
    return r;
}
