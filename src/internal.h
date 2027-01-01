// Internal definitions shared by the C glue and the backends.
//
// Representation for N = k*2^n - 1 with an FFT of L real words (the k-scaled
// IBDWT; k is folded into the irrational base so the weights stay in [1, 2)):
//   T = n + log2(k),  z = 2^{T/L},  z^L = k*2^n == 1 (mod N)
//   s_j = ceil(j*T'/L) for j = 0..L, T' = n + log2(k) to 64 fractional bits, so
//   s_L = n + ceil(log2 k) (s_L = n when k = 1)
//   value V = sum_j x_j 2^{s_j}; digit j has base 2^{s_{j+1}-s_j}.
//   After carrying, the part of V at or above 2^n (held in the top digits
//   t..L-1 plus the final carry) is "folded": H*2^n with H = q*k + r becomes
//   q + r*2^n since k*2^n == 1 (mod N).
//   weights w_j = 2^{s_j - j*T/L} in [1, 2)
// The weighted cyclic convolution yields, per output word, an integer plus
// (wrapped part)/k, so outputs are multiplied by k before rounding. Squaring V
// therefore produces k*V^2. To make that consistent the stored value is
// V = x/k (mod N), i.e. x*2^n: S(x)^2 * k = S(x^2).
// Multiplication by a small constant is done on the digits without the k.
#ifndef KITE_INTERNAL_H
#define KITE_INTERNAL_H

#include "kite.h"

#include <stdbool.h>
#include <stdio.h>

typedef struct kite_backend_ops kite_backend_ops;

struct kite_num {
    double *d;  // backend-defined layout, ctx->num_doubles doubles
    void *g;    // backends that keep numbers elsewhere (a GPU): their own storage, d unused
};

struct kite_ctx {
    uint64_t k, n;
    int32_t c;
    uint32_t L;           // FFT length in real words
    uint32_t threads;
    uint32_t plan_order;  // bit 0: column radices ascending, bit 1: row radices ascending
    uint32_t rows;        // NEON matrix rows R (H = R x C); 0 = choose_shape's balance
    uint32_t variant;     // kite_opts.variant
    uint32_t edge;        // kite_opts.edge
    uint8_t *bits;        // bits[j] = s_{j+1} - s_j
    uint64_t lam;         // log2(k) as a 64-bit binary fraction (T' = n + lam/2^64)
    uint64_t sL;          // s_L
    uint32_t top_t;       // first digit with s_{t+1} > n (L if none)
    uint64_t top_st;      // s_t
    uint32_t top_m;       // n - s_t
    double *w;            // w[j]
    double *oscale;       // k / w[j]: output unweight-and-scale factor
    size_t nlimbs;        // limbs for values in [0, N)
    uint64_t *Nlimbs;     // N itself
    double maxerr;
    uint32_t err_every;   // check round-off every N-th operation (1 = always)
    uint64_t op_count;
    const kite_backend_ops *ops;
    void *bk;             // backend private state
    int suspect;          // a check failed: bk must not serve another context
    size_t num_doubles;   // doubles per kite_num
    int64_t *tmpdig;      // L digits scratch
    // Sum check (NEON): on checked squarings the sum of the inverse FFT's outputs must be
    // sum_scale * (sum of the inputs)^2; sum_x is the number whose input sum is sum_in (NULL =
    // none known; any write to that number other than a squaring forgets it).
    int sum_on;
    const double *sum_x;
    double sum_in, sum_out, sum_abs, sum_scale;
    uint32_t sum_errors;
};

// Backends convert between their storage and balanced integer digits.
struct kite_backend_ops {
    const char *name;
    int (*init)(kite_ctx *ctx);
    void (*free)(kite_ctx *ctx);
    void (*to_digits)(kite_ctx *ctx, const kite_num *x, int64_t *dig);
    void (*from_digits)(kite_ctx *ctx, kite_num *x, const int64_t *dig);
    void (*square)(kite_ctx *ctx, kite_num *x);
    void (*mul)(kite_ctx *ctx, kite_num *x, const kite_num *y);
    void (*mul_small)(kite_ctx *ctx, kite_num *x, int64_t m);
    // Optional, for backends whose numbers are not ctx->num_doubles host doubles (x->g):
    // when num_init is set, all five are, and kite_num_new/free/copy/add/sub use them.
    int (*num_init)(kite_ctx *ctx, kite_num *x);
    void (*num_release)(kite_ctx *ctx, kite_num *x);
    void (*copy)(kite_ctx *ctx, kite_num *dst, const kite_num *src);
    void (*add)(kite_ctx *ctx, kite_num *x, const kite_num *y);
    void (*sub)(kite_ctx *ctx, kite_num *x, const kite_num *y);
    // Optional: the stored value V in [0, N) as ctx->nlimbs limbs, and back, for backends that
    // can convert faster than through to_digits/from_digits (which use ctx's FFT layout).
    void (*get_value)(kite_ctx *ctx, const kite_num *x, uint64_t *v);
    void (*set_value)(kite_ctx *ctx, kite_num *x, const uint64_t *v);
    // 1 for an exact (integer) transform: it never reports round-off, so kite_max_roundoff stays
    // 0 and callers need keep no copies for a round-off replay.
    int exact;
    // Optional: count squarings at once (kite_square_n), for a backend that does a run of them
    // faster than one at a time (CUDA: a graph of several squarings).
    void (*square_n)(kite_ctx *ctx, kite_num *x, uint64_t count);
    // Optional: kite_pow, for a backend that does a whole power faster than its operations one at
    // a time. 0 if done; -1, with x untouched, to have kite_pow do it from squarings and products.
    int (*pow)(kite_ctx *ctx, kite_num *x, const kite_num *y, uint64_t hi, uint64_t lo);
    // 1 for a backend that stores x itself, not V = x/k, in digits of its own (gwnum): get_value and
    // set_value then carry x, to_digits and from_digits are not set, ctx's layout arrays are not
    // built, and init sets ctx->L (on entry the length asked for, or 0).
    int plain;
};

extern const kite_backend_ops kite_ref_ops;
extern const kite_backend_ops kite_f2_ops;
extern const kite_backend_ops kite_neon_ops;
extern const kite_backend_ops kite_sme_ops;
#ifdef KITE_HAVE_CUDA
extern const kite_backend_ops kite_cuda_ops;
#endif
#ifdef KITE_HAVE_GWNUM
extern const kite_backend_ops kite_gwnum_ops;
#endif

// Carry-propagate integer digits (any magnitude < 2^62) into balanced form,
// wrapping the top carry into digit 0.
void kite_carry_digits(const kite_ctx *ctx, int64_t *dig);

// Choose an FFT length for (k, n).
uint32_t kite_choose_fft_len(uint64_t k, uint64_t n);
uint32_t kite_choose_fft_len_edge(uint64_t k, uint64_t n);
uint32_t kite_next_fft_len(uint32_t L);
uint32_t kite_tuned_plan_order(uint32_t L);
uint32_t kite_tuned_rows(uint32_t L);
// y = base^(N+1) mod N (n limbs) -> base^(N-1) mod N, also when gcd(base, N) > 1
// (src/prp.c); returns -1 if the base-prime part of N does not fit a word.
int kite_residue_nm1(uint64_t *y, const uint64_t *N, size_t n, uint64_t base);
double kite_safe_bpw(uint32_t L, uint64_t k);
static inline void kite_sum_forget(kite_ctx *ctx, const kite_num *x) {
    if (ctx->sum_x == x->d) ctx->sum_x = NULL;
}
double kite_fit_bpw(uint32_t L, uint64_t k);
double kite_edge_bpw(uint32_t L, uint64_t k);
// Layout helpers shared by the backends (exact rational arithmetic in T').
uint64_t kite_s_at(const kite_ctx *ctx, uint64_t j);
double kite_weight(const kite_ctx *ctx, uint64_t j, uint64_t sj);
bool kite_fft_len_ok(uint32_t L);
// Tangent-form DIT twiddles for a radix-p stage of block size p*s (p in 2, 3, 4,
// 8): writes s records of kite_tan_nscal(p) doubles; returns 0, or -1 for other p.
int kite_tan_table(uint32_t p, uint32_t s, double *out);
uint32_t kite_tan_nscal(uint32_t p);

// Multi-limb helpers (src/ctx.c), little-endian 64-bit limbs.
void kite_limbs_add_bits(uint64_t *a, size_t na, uint64_t pos, uint64_t v);  // a += v << pos
int kite_limbs_cmp(const uint64_t *a, const uint64_t *b, size_t n);
void kite_limbs_sub(uint64_t *a, const uint64_t *b, size_t n);               // a -= b
uint64_t kite_limbs_get_bits(const uint64_t *a, size_t na, uint64_t pos, unsigned cnt);
// a (na limbs, a >> n < 2^120) reduced into [0, N) using k*2^n == 1 (mod N)
void kite_reduce_mod_N(const kite_ctx *ctx, uint64_t *a, size_t na);
// Stored value V (limbs, in [0, N)) -> balanced digits in ctx's layout, and back
// (V = sum dig[j] 2^{s_j} mod N, into [0, N)); used by kite_set_limbs/kite_get_limbs.
void kite_value_to_digits(const kite_ctx *ctx, const uint64_t *v, int64_t *dig);
void kite_digits_to_value(const kite_ctx *ctx, const int64_t *dig, uint64_t *v);

#ifdef __APPLE__
#define kite_cospi __cospi
#define kite_sinpi __sinpi
#else
// cos(pi x) and sin(pi x), reduced to |x| <= 1/4 so the common angles stay exact.
double kite_cospi(double x);
double kite_sinpi(double x);
#endif

void *kite_alloc(size_t bytes);
void kite_free_aligned(void *p);

#endif
