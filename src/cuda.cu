// CUDA backend: modular squaring modulo N = k*2^n - 1 on an NVIDIA GPU.
//
// Consumer NVIDIA cards run FP64 at 1/64 of FP32, so instead of kite's floating-point IBDWT
// this backend squares with an integer NTT over the Goldilocks prime p = 2^64 - 2^32 + 1.
// The irrational-base weights the CPU backends use have no counterpart in a prime field, so
// the transform is zero padded: P >= 2*Ly points for Ly digits.
//
// Representation. A number is Ly balanced digits of b bits (int64, |digit| <= 2^(b-1) + 2) in a
// P-entry GPU buffer. Digits from Ly up to Lw (Ly rounded up to a carry block) are zero; entries
// at or above Lw are never read, so the reduction only writes below Lw. It holds the same
// stored value V as every kite backend: V = x*2^n (mod N), up to a small multiple of N, where
// x is the true residue (internal.h).
//
// One squaring (multiplication is the same with two transforms):
//   1. z = V^2 exactly: forward NTT, square pointwise, inverse NTT, then balanced carry.
//   2. Fold 1: with M = ceil(n/b) and d = M*b - n, k*2^(M*b) = 2^d (mod N), so
//      k*z = k*Lo + 2^d*H, Lo = digits [0, M), H = digits [M, ...). The result is digit-aligned
//      and carried again. This multiplies by k, which is what keeps V = x*2^n: k*V^2 =
//      k*x^2*2^(2n) = x^2*2^n.
//   3. Fold 2: what is left at or above 2^(M*b) is t*2^(M*b) with t small;
//      t*2^(M*b) = (t*2^d)*2^n, and with t*2^d = q*k + rr this is q + rr*2^n (mod N).
//      One warp of the last block of the final carry kernel does it.
// mul_small, add and sub work on digits and end with the carry and fold 2.
//
// Transform. P = r*2^m, r in {1, 3, 5}: a radix-r stage (k_radix_fwd/inv) when r > 1, then
// each 2^m-point part as a top group of strided columns and a low group of contiguous 2^G0
// point blocks, both k_ntt, with the square fused into the low group. Any primitive root gives
// a valid squaring, so the roots are chosen to make every DFT of 16 points or fewer use powers
// of 2, which are shifts. k_group (radix-4 stage pairs, stacked twiddles) covers the sizes
// k_ntt does not.
//
// The NTT is exact, so the backend reports no round-off. Internal bound checks set a flag
// that is read whenever a number comes back to the host; a wrong value is caught by the
// caller's Gerbicz check like any other error.
#include <cuda_runtime.h>
#include <atomic>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "plat.h"

extern "C" {
#include "internal.h"
// Two-prime digits are int32: |digit| <= 2^(b-1) + 2 after a carry, up to 3 times that after
// fold 2, and b <= 28. Goldilocks keeps 64-bit digits, as x->g is its transform buffer too.
typedef int32_t tdig_t;
}

// No __int128 here: MSVC, the host compiler nvcc uses on Windows, has no such type. Fold 2's
// signed 128-bit values are two 64-bit halves (s128), and the host's few 128-bit sums and
// products are spelled out in 64-bit words.
struct s128 {
    uint64_t lo;
    int64_t hi;
};
__host__ __device__ static inline s128 s128_of(int64_t v) { return {(uint64_t)v, v >> 63}; }
__host__ __device__ static inline s128 s128_add(s128 a, s128 b) {
    uint64_t lo = a.lo + b.lo;
    return {lo, (int64_t)((uint64_t)a.hi + (uint64_t)b.hi + (lo < a.lo))};
}
__host__ __device__ static inline s128 s128_neg(s128 a) {
    uint64_t lo = ~a.lo + 1;
    return {lo, (int64_t)(~(uint64_t)a.hi + (lo == 0))};
}
// a * 2^s, s < 128, bits past the top dropped
__host__ __device__ static inline s128 s128_shl(s128 a, uint32_t s) {
    if (s == 0) return a;
    if (s >= 64) return {0, (int64_t)(a.lo << (s - 64))};
    return {a.lo << s, (int64_t)(((uint64_t)a.hi << s) | (a.lo >> (64 - s)))};
}
// floor(a / 2^s), s < 128
__host__ __device__ static inline s128 s128_sar(s128 a, uint32_t s) {
    if (s == 0) return a;
    if (s >= 64) return {(uint64_t)(a.hi >> (s - 64)), a.hi >> 63};
    return {(a.lo >> s) | ((uint64_t)a.hi << (64 - s)), a.hi >> s};
}
__host__ __device__ static inline bool s128_lt(s128 a, s128 b) {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

// a*b as hi:lo, from 32-bit pieces (host setup only)
static inline void mul_64x64(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32, b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    *lo = (mid << 32) | (uint32_t)p00;
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

#define CK(x)                                                                                \
    do {                                                                                     \
        cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                             \
            fprintf(stderr, "kite cuda: %s:%d %s: %s\n", __FILE__, __LINE__, #x,             \
                    cudaGetErrorString(e_));                                                 \
            abort();                                                                         \
        }                                                                                    \
    } while (0)

// ---- Goldilocks field ------------------------------------------------------------------------

#define P_MOD 0xFFFFFFFF00000001ull
#define EPS 0xFFFFFFFFull  // 2^64 mod p

__device__ __forceinline__ uint64_t g_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s < a) s += EPS;  // wrapped: s + 2^64 = s + EPS (mod p)
    if (s >= P_MOD) s -= P_MOD;
    return s;
}
__device__ __forceinline__ uint64_t g_sub(uint64_t a, uint64_t b) {
    uint64_t d = a - b;
    if (a < b) d -= EPS;  // borrowed: d - 2^64 + p = d - EPS
    return d;
}
__device__ __forceinline__ uint64_t g_mul(uint64_t a, uint64_t b) {
    uint64_t lo = a * b, hi = __umul64hi(a, b);
    uint64_t hh = hi >> 32, hl = hi & EPS;
    // a*b = lo + hl*2^64 + hh*2^96, 2^64 = EPS, 2^96 = -1
    uint64_t t = lo - hh;
    if (lo < hh) t -= EPS;
    uint64_t u = (hl << 32) - hl;  // hl * EPS, < 2^64
    uint64_t r = t + u;
    if (r < t) r += EPS;
    if (r >= P_MOD) r -= P_MOD;
    return r;
}
// signed digit <-> field element (|v| < p/2)
__device__ __forceinline__ uint64_t to_field(uint64_t v) {
    return (int64_t)v < 0 ? v + P_MOD : v;
}
__device__ __forceinline__ uint64_t from_field(uint64_t v) {
    return v > P_MOD / 2 ? v - P_MOD : v;  // as int64: v - p
}

// a*b mod p for a, b < p: 2^64 = 2^32 - 1 and 2^96 = -1 (mod p), so hi:lo reduces with two
// 64-bit steps, then once more below p
static uint64_t h_mul(uint64_t a, uint64_t b) {
    uint64_t hi, lo;
    mul_64x64(a, b, &hi, &lo);
    const uint64_t eps = 0xffffffffull;  // 2^64 mod p
    uint64_t hh = hi >> 32, hl = hi & eps;
    uint64_t t0 = lo - hh;
    if (lo < hh) t0 -= eps;  // borrowed 2^64
    uint64_t t1 = hl * eps, t2 = t0 + t1;
    if (t2 < t0) t2 += eps;  // carried 2^64
    return t2 >= P_MOD ? t2 - P_MOD : t2;
}
static uint64_t h_add(uint64_t a, uint64_t b) { return a >= P_MOD - b ? a - (P_MOD - b) : a + b; }
static uint64_t h_sub(uint64_t a, uint64_t b) { return a >= b ? a - b : a + (P_MOD - b); }
static uint64_t h_pow(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = h_mul(r, a);
        a = h_mul(a, a);
        e >>= 1;
    }
    return r;
}

// ---- NTT ----------------------------------------------------------------------------------------

// k_group, the fallback: several stages in shared memory. tw/itw are the stacked tables: entry 2^l + j is the twiddle
// of the stage with half-length 2^l, so a stage reads them contiguously.
// The block takes a tile of R = 2^G rows by C columns: element (i, c) is global index
// g = hi*R*S + i*S + base, S = 2^lo, base = bc*C + c. The stage with half-length 2^(lo+m)
// (m < G) pairs rows i and i + 2^m, so a tile holds all G stages from lo to lo+G-1. C
// consecutive columns make the strided loads 8*C bytes wide. Stages go two at a time, four
// rows in registers.
//   mode 0: DIF stages lo+G-1 .. lo (natural order in, bit-reversed out over all groups)
//   mode 1: DIT stages lo .. lo+G-1 (inverse twiddles, bit-reversed in, natural out)
//   mode 2: DIF stages G-1 .. 0, square (times 1/P), DIT stages 0 .. G-1 (needs lo = 0)
// flags: 1 = the input is signed digits, 2 = write centred signed values.
enum { F_IN = 1, F_OUT = 2 };
__global__ void k_group(uint64_t *x, const uint64_t *tw, const uint64_t *itw, uint32_t lo,
                        uint32_t G, uint32_t logC, int mode, int flags, uint64_t pinv,
                        uint32_t lim) {
    extern __shared__ uint64_t sm[];
    uint32_t R = 1u << G, C = 1u << logC, S = 1u << lo;
    uint32_t nbc = S >> logC;  // column chunks per row block
    uint32_t u = blockIdx.x;
    uint32_t hi = u / nbc, bc = u % nbc;
    size_t g0 = (size_t)hi * R * S + (size_t)bc * C;
    uint32_t nt = blockDim.x, t = threadIdx.x, RC = R * C;
    for (uint32_t e = t; e < RC; e += nt) {
        size_t g = g0 + (size_t)(e >> logC) * S + (e & (C - 1));
        sm[e] = !(flags & F_IN) ? x[g] : g < lim ? to_field(x[g]) : 0;
    }
    __syncthreads();
    uint32_t half = RC / 2, quarter = RC / 4, bcC = bc * C;
    // J(row, lev): global index mod 2^(lo+lev), the twiddle offset within that stage's table
#define J(row, lev) ((((row) & ((1u << (lev)) - 1)) << lo) + bcC + c)
#define AT(row) sm[((row) << logC) | c]
    if (mode != 1) {
        int m = G - 1;
        for (; m >= 1; m -= 2) {  // stages m and m-1
            for (uint32_t e = t; e < quarter; e += nt) {
                uint32_t c = e & (C - 1), q = e >> logC, h = m - 1;
                uint32_t r0 = ((q >> h) << (h + 2)) | (q & ((1u << h) - 1));
                uint32_t r1 = r0 + (1u << h), r2 = r0 + (1u << m), r3 = r1 + (1u << m);
                uint64_t a0 = AT(r0), a1 = AT(r1), a2 = AT(r2), a3 = AT(r3);
                const uint64_t *tm = tw + (1u << (lo + m)), *th = tw + (1u << (lo + h));
                uint64_t b0 = g_add(a0, a2), b2 = g_mul(g_sub(a0, a2), tm[J(r0, m)]);
                uint64_t b1 = g_add(a1, a3), b3 = g_mul(g_sub(a1, a3), tm[J(r1, m)]);
                uint64_t wh = th[J(r0, h)];
                AT(r0) = g_add(b0, b1);
                AT(r1) = g_mul(g_sub(b0, b1), wh);
                AT(r2) = g_add(b2, b3);
                AT(r3) = g_mul(g_sub(b2, b3), wh);
            }
            __syncthreads();
        }
        if (m == 0) {
            for (uint32_t e = t; e < half; e += nt) {
                uint32_t c = e & (C - 1), r0 = (e >> logC) << 1;
                uint64_t a = AT(r0), b = AT(r0 + 1);
                AT(r0) = g_add(a, b);
                AT(r0 + 1) = g_mul(g_sub(a, b), tw[(1u << lo) + J(r0, 0)]);
            }
            __syncthreads();
        }
    }
    if (mode == 2) {
        for (uint32_t e = t; e < RC; e += nt) {
            uint64_t v = sm[e];
            sm[e] = g_mul(g_mul(v, v), pinv);
        }
        __syncthreads();
    }
    if (mode != 0) {
        uint32_t m = 0;
        if (G & 1) {
            for (uint32_t e = t; e < half; e += nt) {
                uint32_t c = e & (C - 1), r0 = (e >> logC) << 1;
                uint64_t a = AT(r0), b = g_mul(AT(r0 + 1), itw[(1u << lo) + J(r0, 0)]);
                AT(r0) = g_add(a, b);
                AT(r0 + 1) = g_sub(a, b);
            }
            __syncthreads();
            m = 1;
        }
        for (; m + 1 < G; m += 2) {  // stages m and m+1
            for (uint32_t e = t; e < quarter; e += nt) {
                uint32_t c = e & (C - 1), q = e >> logC, u1 = m + 1;
                uint32_t r0 = ((q >> m) << (m + 2)) | (q & ((1u << m) - 1));
                uint32_t r1 = r0 + (1u << m), r2 = r0 + (1u << u1), r3 = r1 + (1u << u1);
                const uint64_t *tm = itw + (1u << (lo + m)), *tu = itw + (1u << (lo + u1));
                uint64_t wm = tm[J(r0, m)];
                uint64_t a0 = AT(r0), a1 = g_mul(AT(r1), wm), a2 = AT(r2), a3 = g_mul(AT(r3), wm);
                uint64_t b0 = g_add(a0, a1), b1 = g_sub(a0, a1), b2 = g_add(a2, a3), b3 = g_sub(a2, a3);
                b2 = g_mul(b2, tu[J(r0, u1)]);
                b3 = g_mul(b3, tu[J(r1, u1)]);
                AT(r0) = g_add(b0, b2);
                AT(r2) = g_sub(b0, b2);
                AT(r1) = g_add(b1, b3);
                AT(r3) = g_sub(b1, b3);
            }
            __syncthreads();
        }
    }
#undef J
#undef AT
    for (uint32_t e = t; e < RC; e += nt) {
        uint64_t v = sm[e];
        x[g0 + (size_t)(e >> logC) * S + (e & (C - 1))] = (flags & F_OUT) ? from_field(v) : v;
    }
}

#define RMAX 5
typedef struct {
    uint64_t w[RMAX];  // w[e] = w_r^e (forward) or w_r^-e (inverse)
    uint64_t c[RMAX], e[RMAX];  // (w^e + w^-e)/2 and (w^e - w^-e)/2
} rdft;

// R-point DFT (R odd), natural order in and out. With s_i = a_i + a_(R-i) and
// d_i = a_i - a_(R-i): X_k = a_0 + sum s_i*c[ik] + sum d_i*e[ik], X_(R-k) the same with the
// d terms negated, so R = 5 takes 8 multiplications and R = 3 takes 2.
template <int R>
__device__ __forceinline__ void dft_odd(uint64_t *a, const rdft &W) {
    constexpr int H = (R - 1) / 2;
    uint64_t sm_[H], df[H], o[R];
    o[0] = a[0];
#pragma unroll
    for (int i = 1; i <= H; i++) {
        sm_[i - 1] = g_add(a[i], a[R - i]);
        df[i - 1] = g_sub(a[i], a[R - i]);
        o[0] = g_add(o[0], sm_[i - 1]);
    }
#pragma unroll
    for (int k = 1; k <= H; k++) {
        uint64_t A = a[0], B = 0;
#pragma unroll
        for (int i = 1; i <= H; i++) {
            A = g_add(A, g_mul(sm_[i - 1], W.c[(i * k) % R]));
            B = g_add(B, g_mul(df[i - 1], W.e[(i * k) % R]));
        }
        o[k] = g_add(A, B);
        o[R - k] = g_sub(A, B);
    }
#pragma unroll
    for (int i = 0; i < R; i++) a[i] = o[i];
}

// ---- low group, 16 points per thread ------------------------------------------------------------
//
// The low G0 stages of the transform are an independent N = 2^G0 point NTT on each contiguous
// block. Its output only meets the pointwise square or product, and the inverse undoes it, so
// the block transform may use any primitive N-th root w and any output order. k_ntt picks w
// with w^(N/16) = 2^12, so every DFT of 16 or fewer points has powers of 2 as roots (2 has
// order 192 mod p) and its twiddles are shifts. Each level splits L = 16*M points as
//   y[m][k1] = w_L^(m*k1) * sum_r x[m + M*r] w_16^(r*k1)
// (a 16-point DFT down a column, then a twiddle), leaving 16 independent M-point blocks.
// A thread keeps one column's 16 values in registers; columns move through shared memory
// between levels. The last level (16, 8, 4 or 2 points) stays in registers, where mode 2
// squares, and the inverse retraces the levels with inverse roots.

__device__ __forceinline__ uint64_t g_neg(uint64_t x) { return x ? P_MOD - x : 0; }

// 128-bit lo + hi*2^64 reduced mod p
__device__ __forceinline__ uint64_t g_red(uint64_t lo, uint64_t hi) {
    uint64_t hh = hi >> 32, hl = hi & EPS;
    uint64_t t = lo - hh;
    if (lo < hh) t -= EPS;
    uint64_t u = (hl << 32) - hl;
    uint64_t r = t + u;
    if (r < t) r += EPS;
    if (r >= P_MOD) r -= P_MOD;
    return r;
}

__device__ __forceinline__ uint64_t g_shl64(uint64_t x, int s) {  // 0 <= s < 64
    return s ? g_red(x << s, x >> (64 - s)) : x;
}
// x * 2^s; s is a constant once the callers' loops are unrolled
__device__ __forceinline__ uint64_t g_shl(uint64_t x, int s) {
    s %= 192;
    bool neg = s >= 96;  // 2^96 = -1
    if (neg) s -= 96;
    uint64_t r;
    if (s < 64) {
        r = g_shl64(x, s);
    } else {  // x*2^(s-64) = lo + hi*2^64, times 2^64: lo*2^64 + hi*2^128, and 2^128 = -2^32
        int u = s - 64;
        uint64_t lo = x << u, hi = u ? x >> (64 - u) : 0;
        r = g_sub(g_red(0, lo), hi << 32);
    }
    return neg ? g_neg(r) : r;
}

// L-point DFT with root 2^(192/L), natural order in, bit-reversed out
template <int L>
__device__ __forceinline__ void dif_reg(uint64_t *a) {
#pragma unroll
    for (int h = L / 2; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < L; i++)
            if (!(i & h)) {
                uint64_t u = a[i], v = a[i + h];
                a[i] = g_add(u, v);
                a[i + h] = g_shl(g_sub(u, v), (192 / (2 * h)) * (i & (h - 1)));
            }
}
// its inverse times L: bit-reversed in, natural out, root 2^(-192/L)
template <int L>
__device__ __forceinline__ void dit_reg(uint64_t *a) {
#pragma unroll
    for (int h = 1; h < L; h <<= 1)
#pragma unroll
        for (int i = 0; i < L; i++)
            if (!(i & h)) {
                uint64_t u = a[i], v = g_shl(a[i + h], 192 - (192 / (2 * h)) * (i & (h - 1)));
                a[i] = g_add(u, v);
                a[i + h] = g_sub(u, v);
            }
}

#define LPAD(i) ((i) + ((i) >> 4))  // one pad word per 16 keeps column reads off one bank

// k_ntt<G, C>: N = 2^G point NTTs as above, one per column of a tile.
//   C == 1, the low group: the block's N contiguous points are the column. mode 0 forward,
//     1 inverse, 2 forward, square (times 1/P), inverse.
//   C > 1, the top group: C adjacent columns of stride S, where S = 2^G0 is the low group's
//     length. Forward ends with the twiddle w^(col*k) for the frequency k each row ends up
//     holding (cw, same layout as x), so each row is then a low-group block; inverse starts
//     with cwi. mode 0 forward, 1 inverse. Blocks cover every 2^m-point part after a radix
//     stage (P = r*2^m).
// tf/ti: per level j (L = N/16^j, while M = L/16 > 1), entry i*M + m = w_N^(+-(N/L)*m*bitrev4(i))
// (i-major, so a warp's threads, consecutive m, read one contiguous run per i).
template <int G, int C>
__global__ void __launch_bounds__((1 << (G - 4)) * C)
    k_ntt(uint64_t *x, const uint64_t *tf, const uint64_t *ti, const uint64_t *cw,
          const uint64_t *cwi, uint32_t S, int mode, int flags, uint64_t pinv, uint32_t lim) {
    constexpr int N = 1 << G, REM = G % 4, RL = REM ? 1 << REM : 16;
    constexpr int NL = REM ? G / 4 : G / 4 - 1;  // levels exchanged through shared memory
    constexpr bool UP = C > 1;
    extern __shared__ uint64_t sm[];
    const int t = threadIdx.x, c = t % C, tt = t / C;
    // top group: S/C column tiles in each 2^m-point part
    const size_t st = UP ? S : 1, col = UP ? (size_t)(blockIdx.x % (S / C)) * C + c : 0;
    uint64_t *xb = x + (UP ? (size_t)(blockIdx.x / (S / C)) * ((size_t)S << G) + col
                           : (size_t)blockIdx.x * N);
#define SI(rho) LPAD((rho) * C + c)
    uint64_t a[16];
    if (mode != 1) {
        int toff = 0;
#pragma unroll
        for (int j = 0; j < NL; j++) {
            const int L = N >> (4 * j), M = L / 16, m = tt % M, base = (tt / M) * L + m;
#pragma unroll
            for (int r = 0; r < 16; r++) {
                if (j == 0) {
                    size_t o = st * (base + M * r);
                    a[r] = !(flags & F_IN)               ? xb[o]
                           : (size_t)(xb - x) + o < lim ? to_field(xb[o])
                                                        : 0;
                } else {
                    a[r] = sm[SI(base + M * r)];
                }
            }
            dif_reg<16>(a);
#pragma unroll
            for (int i = 1; i < 16; i++) a[i] = g_mul(a[i], tf[toff + i * M + m]);
#pragma unroll
            for (int i = 0; i < 16; i++) sm[SI(base + M * i)] = a[i];
            __syncthreads();
            toff += L;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            if (NL == 0) {
                size_t o = st * (16 * tt + i);
                a[i] = !(flags & F_IN)               ? xb[o]
                       : (size_t)(xb - x) + o < lim ? to_field(xb[o])
                                                    : 0;
            } else {
                a[i] = sm[SI(16 * tt + i)];
            }
        }
#pragma unroll
        for (int q = 0; q < 16; q += RL) dif_reg<RL>(a + q);
        if (UP) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                size_t e = st * (16 * tt + i);
                xb[e] = g_mul(a[i], cw[col + e]);
            }
            return;
        }
        if (mode == 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) sm[SI(16 * tt + i)] = a[i];
            __syncthreads();
            for (int e = t; e < N; e += N / 16) xb[e] = sm[LPAD(e)];
            return;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            a[i] = g_mul(a[i], a[i]);
            if (pinv) a[i] = g_mul(a[i], pinv);  // 0: the top group's cwi carries 1/P
        }
    } else if (UP) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
            size_t e = st * (16 * tt + i);
            a[i] = g_mul(xb[e], cwi[col + e]);
        }
    } else {
        for (int e = t; e < N; e += N / 16) sm[LPAD(e)] = xb[e];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = sm[SI(16 * tt + i)];
    }
#pragma unroll
    for (int q = 0; q < 16; q += RL) dit_reg<RL>(a + q);
    if constexpr (NL == 0) {
#pragma unroll
        for (int i = 0; i < 16; i++)
            xb[st * (16 * tt + i)] = (flags & F_OUT) ? from_field(a[i]) : a[i];
    } else {
#pragma unroll
        for (int i = 0; i < 16; i++) sm[SI(16 * tt + i)] = a[i];
        __syncthreads();
        int toff = 0;
#pragma unroll
        for (int j = 0; j < NL - 1; j++) toff += N >> (4 * j);
#pragma unroll
        for (int j = NL - 1; j >= 0; j--) {
            const int L = N >> (4 * j), M = L / 16, m = tt % M, base = (tt / M) * L + m;
#pragma unroll
            for (int i = 0; i < 16; i++) a[i] = sm[SI(base + M * i)];
#pragma unroll
            for (int i = 1; i < 16; i++) a[i] = g_mul(a[i], ti[toff + i * M + m]);
            dit_reg<16>(a);
#pragma unroll
            for (int r = 0; r < 16; r++) {
                if (j == 0) xb[st * (base + M * r)] = (flags & F_OUT) ? from_field(a[r]) : a[r];
                else sm[SI(base + M * r)] = a[r];
            }
            if (j > 0) {
                __syncthreads();
                toff -= N >> (4 * (j - 1));
            }
        }
    }
#undef SI
}

// x = x*y/P pointwise (both transformed)
__global__ void k_pmul(uint64_t *x, const uint64_t *y, uint32_t P, uint64_t pinv) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    uint64_t v = g_mul(x[i], y[i]);
    x[i] = pinv ? g_mul(v, pinv) : v;
}

// Radix-r top stage, P = r*2^m. Forward: for each j < 2^m, the r-point DFT over
// a_i = x[i*2^m + j], then block t takes the twiddle w_P^(t*j); each block is then a 2^m-point
// NTT with w_P^r, so X[t + r*s] comes out of block t. Inverse: the transpose, with inverse roots.
template <int R>
__global__ void k_radix_fwd(uint64_t *x, const uint64_t *rtw, uint32_t m2, rdft W, int flags,
                            uint32_t lim) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m2) return;
    uint64_t a[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        size_t g = (size_t)i * m2 + j;
        a[i] = !(flags & F_IN) ? x[g] : g < lim ? to_field(x[g]) : 0;
    }
    dft_odd<R>(a, W);
    x[j] = a[0];
#pragma unroll
    for (int t = 1; t < R; t++) x[(size_t)t * m2 + j] = g_mul(a[t], rtw[(size_t)t * m2 + j]);
}
template <int R>
__global__ void k_radix_inv(uint64_t *x, const uint64_t *rtwi, uint32_t m2, rdft W, int flags) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m2) return;
    uint64_t b[R];
    b[0] = x[j];
#pragma unroll
    for (int t = 1; t < R; t++) b[t] = g_mul(x[(size_t)t * m2 + j], rtwi[(size_t)t * m2 + j]);
    dft_odd<R>(b, W);
#pragma unroll
    for (int i = 0; i < R; i++) x[(size_t)i * m2 + j] = (flags & F_OUT) ? from_field(b[i]) : b[i];
}

// ---- digit kernels ------------------------------------------------------------------------------

#define CHUNK 32
#define CARRY_T 32   // chunks per carry block
#define CARRY_NT 256 // threads per carry block (CARRY_T of them carry, all load and store)

__device__ __forceinline__ int64_t bal_split(int64_t v, uint32_t b, int64_t *q) {
    int64_t qq = (v + (1ll << (b - 1))) >> b;  // arithmetic shift: floor
    *q = qq;
    return v - qq * (1ll << b);  // in [-2^(b-1), 2^(b-1))
}

// Pass 1: each thread carries its own chunk of CHUNK digits (balanced) and writes the carry
// out. The block stages its digits through shared memory so the global accesses coalesce.
__device__ __forceinline__ void carry_chunks(int64_t *sm, int64_t *cout, uint32_t b) {
    uint32_t t = threadIdx.x;
    if (t < CARRY_T) {
        int64_t c = 0, *p = sm + t * (CHUNK + 1);
        for (int i = 0; i < CHUNK; i++) p[i] = bal_split(p[i] + c, b, &c);
        cout[blockIdx.x * CARRY_T + t] = c;
    }
}
__global__ void k_carry1(uint64_t *x, int64_t *cout, uint32_t b) {
    __shared__ int64_t sm[CARRY_T * (CHUNK + 1)];
    uint32_t t = threadIdx.x;
    size_t base = (size_t)blockIdx.x * CARRY_T * CHUNK;
    for (uint32_t e = t; e < CARRY_T * CHUNK; e += CARRY_NT)
        sm[(e / CHUNK) * (CHUNK + 1) + e % CHUNK] = (int64_t)x[base + e];
    __syncthreads();
    carry_chunks(sm, cout, b);
    __syncthreads();
    for (uint32_t e = t; e < CARRY_T * CHUNK; e += CARRY_NT)
        x[base + e] = (uint64_t)sm[(e / CHUNK) * (CHUNK + 1) + e % CHUNK];
}

// Fold 2: digits [M, M+TOPD) hold t; replace t*2^(M*b) by q + rr*2^n, with t*2^d = q*k + rr.
// One warp: lanes load the top digits together, lane 0 divides, and each lane adds one
// balanced b-bit piece of q (at digit lane) or of rr*2^(n mod b) (at digit n/b + lane - 16).
#define TOPD 6
template <typename T>
__device__ void fold2_warp(T *r, uint32_t lim, uint32_t M, uint32_t b, uint32_t d,
                           uint64_t n, int64_t k, int *err) {
    uint32_t lane = threadIdx.x & 31;
    int64_t v = (lane < TOPD + 8 && M + lane < lim) ? (int64_t)r[M + lane] : 0;
    if (lane >= TOPD && v) atomicOr(err, 2);  // the bound analysis is wrong
    __syncwarp();
    if (lane < TOPD && M + lane < lim) r[M + lane] = 0;
    s128 t = s128_of(0);
    for (int i = TOPD - 1; i >= 0; i--) t = s128_add(s128_shl(t, b), s128_of(__shfl_sync(~0u, v, i)));
    const s128 top = {0, 1ll << 26}, bottom = {0, -(1ll << 26)};  // +-2^90
    if (s128_lt(top, t) || s128_lt(t, bottom)) atomicOr(err, 4);
    s128 q = s128_of(0);
    s128 w2 = s128_of(0);
    if (lane == 0) {
        // floor(tv / k): |tv| < 2^118 and k < 2^30 (ctx.c), so three 64-bit divisions of 32-bit
        // steps do it
        s128 tv = s128_shl(t, d);
        bool neg = tv.hi < 0;
        s128 av = neg ? s128_neg(tv) : tv;
        uint64_t uk = (uint64_t)k, h = (uint64_t)av.hi, l = av.lo;
        uint64_t q2 = h / uk, rm = h % uk;
        uint64_t x1 = (rm << 32) | (l >> 32), q1 = x1 / uk;
        rm = x1 % uk;
        uint64_t x0 = (rm << 32) | (l & 0xffffffffu), q0 = x0 / uk;
        rm = x0 % uk;
        s128 qa = {(q1 << 32) | q0, (int64_t)q2};
        q = neg ? s128_neg(qa) : qa;
        int64_t rr = neg ? -(int64_t)rm : (int64_t)rm;
        if (rr < 0) {
            rr += k;
            q = s128_add(q, s128_of(-1));
        }
        w2 = s128_shl(s128_of(rr), n % b);  // past 64 bits with three primes: k < 2^30, b <= 37
    }
    int64_t qh = __shfl_sync(~0u, q.hi, 0), ql = __shfl_sync(~0u, (int64_t)q.lo, 0);
    int64_t wh = __shfl_sync(~0u, w2.hi, 0), wl = __shfl_sync(~0u, (int64_t)w2.lo, 0);
    __syncwarp();  // the zeroing above lands before the adds below
    uint32_t K = 120 / b, i = lane & 15;  // pieces per value, within 128 bits with the bias
    if (i >= K) return;
    s128 val = lane < 16 ? s128{(uint64_t)ql, qh} : s128{(uint64_t)wl, wh};
    s128 bias = s128_of(0);  // 2^(b-1) in each of the K digits, so every piece comes out balanced
    for (uint32_t j = 0; j < K; j++) bias = s128_add(bias, s128_shl(s128_of(1), b * j + b - 1));
    s128 u = s128_add(val, bias);
    s128 above = s128_sar(u, b * K);
    if (i == 0 && (u.hi < 0 || above.lo || above.hi)) atomicOr(err, 8);
    int64_t piece = (int64_t)(s128_sar(u, b * i).lo & ((1ull << b) - 1)) - (1ll << (b - 1));
    uint32_t at = lane < 16 ? i : (uint32_t)(n / b) + i;
    if (piece && at < lim) r[at] = (T)((int64_t)r[at] + piece);
}

// Pass 2 (carry-ins, k_carry1's chunks) then fold 2, done by whichever block finishes last;
// *done counts finished blocks and is reset by that block.
__global__ void k_carry2_fold2(uint64_t *x, const int64_t *cout, uint32_t P, uint32_t M,
                               uint32_t b, uint32_t d, uint64_t n, int64_t k, int *err,
                               unsigned *done) {
    uint32_t nch = P / CHUNK, t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == nch - 1 && cout[t] != 0) atomicOr(err, 1);  // value overflowed P digits
    if (t > 0 && t < nch) {
        int64_t c = cout[t - 1];
        uint64_t *p = x + (size_t)t * CHUNK;
        int i = 0;
        for (; i < 4 && (c > 2 || c < -2); i++)
            p[i] = (uint64_t)bal_split((int64_t)p[i] + c, b, &c);
        p[i] = (uint64_t)((int64_t)p[i] + c);
    }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x < 32) {
        __threadfence();
        fold2_warp(x, P, M, b, d, n, k, err);
        if (threadIdx.x == 0) *done = 0;
    }
}

// x*m and x +- y digit by digit into o (64 bits, uncarried; o may be x when T is 64-bit), zero
// from Ly to Lw so the carry that follows sees clean digits
template <typename T>
__global__ void k_scale(const T *x, uint64_t *o, uint32_t Ly, uint32_t Lw, int64_t m) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Lw) o[i] = i < Ly ? (uint64_t)((int64_t)x[i] * m) : 0;
}
template <typename T>
__global__ void k_addsub(const T *x, const T *y, uint64_t *o, uint32_t Ly, uint32_t Lw, int sub) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Lw)
        o[i] = i >= Ly ? 0 : (uint64_t)(sub ? (int64_t)x[i] - (int64_t)y[i] : (int64_t)x[i] + (int64_t)y[i]);
}
// carried 64-bit digits back to two-prime digits
__global__ void k_narrow(const uint64_t *o, tdig_t *x, uint32_t Lw) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Lw) x[i] = (tdig_t)(int64_t)o[i];
}

#include "cuda_tp.cuh"

// The product's whole reduction in one kernel: read the product coefficients z (from the two
// residues, TPIN, or as centred int64), apply fold 1 to them uncarried (it is linear:
// r = k*Lo + 2^d*H coefficient by coefficient), carry, then fold 2.
// k*z takes more than 64 bits, so each z is cut into np balanced b-bit pieces first (red_pieces);
// piece i of z_j lands on digit j + i. With k < 2^30 (ctx.c) a digit's sum is below
// np*2^(b-1)*(2^30 + 2^d) + np, so it fits in int64.
// A block covers RED_T digits, RED_D consecutive ones per thread. Each thread carries its own
// digits; its outgoing carry does not depend on its incoming one (that is added to its first
// digits, as in k_carry2_fold2), so the block's last thread publishes the block's carry at once,
// and only thread 0 waits, for its predecessor block's (decoupled look-back).
// ctr[0] hands out the block order, so the block waited on has already started; ctr[1] finds the
// last block to finish, which does fold 2. Neither is ever reset: launch g's blocks draw
// g*nb to g*nb + nb - 1 from each, and flags[i] == g + 1 marks block i's carry ready. So no
// argument changes from one launch to the next.
#define RED_T (CARRY_T * CHUNK)  // digits per block (Lw is a multiple)
#define RED_N CARRY_NT
#define RED_D (RED_T / RED_N)  // digits per thread
#define RED_H 8                // digits below the block whose pieces reach into it (np - 1 <= 5)
#define RS(e) ((e) + ((e) >> 3))  // shared index, one pad word per 8: RED_D-strided reads
                                  // conflict 2-way, not 4-way
static_assert(RED_D == 4, "k_reduce stores a thread's RED_D digits as 16-byte vectors");

// The NP balanced pieces of z: z = p0 + y*2^b with p0 the balanced low digit, then y's pieces,
// bias = 2^(b-1) in each of y's NP - 2 low digits; the top piece takes what is left (NP*b >= the
// bits of z, so it is within 2^(b-1) + 1 too).
template <int NP>
__device__ __forceinline__ void red_pieces(int64_t z, uint32_t b, int64_t bias, int64_t *p) {
    const int64_t half = 1ll << (b - 1), mask = (1ll << b) - 1;
    p[0] = (int64_t)(((uint64_t)z + half) & mask) - half;
    int64_t y = ((z - p[0]) >> b) + bias;
#pragma unroll
    for (int i = 1; i < NP - 1; i++) p[i] = ((y >> ((i - 1) * b)) & mask) - half;
    p[NP - 1] = y >> ((NP - 2) * b);
}

// 5 blocks an SM: 240 on a 5070, one wave to n = 5M. sm_75 has at most 1024 threads an SM, so
// 5 blocks of 256 cannot fit; ptxas dropped the hint there with a warning, so it gets none.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define RED_BOUNDS __launch_bounds__(RED_N)
#else
#define RED_BOUNDS __launch_bounds__(RED_N, 5)
#endif
template <bool TPIN, int NP>
__global__ void RED_BOUNDS
    k_reduce(const uint32_t *w, const uint64_t *zc, uint32_t P, uint32_t M, uint32_t d, int64_t k,
             uint32_t b, void *rv, uint32_t lim, uint64_t n, uint32_t inv, uint32_t invs,
             int64_t *bcar, unsigned *flags, unsigned long long *ctr, int *err) {
    static_assert(NP - 1 <= RED_H, "pieces reach past the digits loaded below the block");
    __shared__ int64_t zl[RS(RED_H + RED_T)], zh[RS(RED_H + RED_T)], wc[RED_N / 32];
    __shared__ unsigned long long tk;
    __shared__ bool last;
    const uint32_t t = threadIdx.x, lane = t & 31, nb = gridDim.x;
    if (t == 0) tk = atomicAdd(&ctr[0], 1ull);
    __syncthreads();
    const uint32_t blk = (uint32_t)(tk % nb);
    const unsigned gen = (unsigned)(tk / nb) + 1;
    const size_t base = (size_t)blk * RED_T;

    // z_lo = z_j (j < M) and z_hi = z_(j+M) (j + M < P) for the block's digits, at shared
    // e = RED_H + digit, and in a last round the RED_H digits below the block: every load is
    // issued before the first CRT needs one
    uint32_t a[RED_D + 1][4];
    bool lo_on[RED_D + 1], hi_on[RED_D + 1];
#pragma unroll
    for (int q = 0; q <= RED_D; q++) {
        bool on = q < RED_D || (t < RED_H && blk > 0);
        size_t j = base + (q < RED_D ? t + q * RED_N : t) - (q < RED_D ? 0 : RED_H);
        lo_on[q] = on && j < M;
        hi_on[q] = on && j + M < P;
        if (TPIN) {
            a[q][0] = lo_on[q] ? w[j] : 0;
            a[q][1] = lo_on[q] ? w[P + j] : 0;
            a[q][2] = hi_on[q] ? w[j + M] : 0;
            a[q][3] = hi_on[q] ? w[P + j + M] : 0;
        }
    }
#pragma unroll
    for (int q = 0; q <= RED_D; q++) {
        if (q == RED_D && t >= RED_H) break;
        size_t j = base + (q < RED_D ? t + q * RED_N : t) - (q < RED_D ? 0 : RED_H);
        int64_t lo, hi;
        if (TPIN) {
            lo = lo_on[q] ? tp_crt(a[q][0], a[q][1], inv, invs) : 0;
            hi = hi_on[q] ? tp_crt(a[q][2], a[q][3], inv, invs) : 0;
        } else {
            lo = lo_on[q] ? (int64_t)zc[j] : 0;
            hi = hi_on[q] ? (int64_t)zc[j + M] : 0;
        }
        uint32_t e = q < RED_D ? RED_H + t + q * RED_N : t;
        zl[RS(e)] = lo;
        zh[RS(e)] = hi;
    }
    __syncthreads();

    // This thread's RED_D digits from the z at them and the NP - 1 below, each cut into pieces
    // once; u[RED_D..] are the digits above, which only the block's top thread keeps (the check
    // at lim). Then carried.
    constexpr int W = RED_D + NP - 1;
    const int64_t half = 1ll << (b - 1), B = 1ll << b, D2 = 1ll << d;
    int64_t bias = 0;
#pragma unroll
    for (int i = 0; i < NP - 2; i++) bias += 1ll << (i * b + b - 1);
    const uint32_t m0 = RED_H + t * RED_D - (NP - 1);
    int64_t u[W];
#pragma unroll
    for (int i = 0; i < W; i++) u[i] = 0;
#pragma unroll
    for (int v = 0; v < W; v++) {
        int64_t pl[NP], ph[NP];
        red_pieces<NP>(zl[RS(m0 + v)], b, bias, pl);
        red_pieces<NP>(zh[RS(m0 + v)], b, bias, ph);
#pragma unroll
        for (int i = 0; i < NP; i++) {
            int o = v - (NP - 1) + i;
            if (o >= 0) u[o] += k * pl[i] + D2 * ph[i];
        }
    }
    int64_t c = 0;
#pragma unroll
    for (int q = 0; q < RED_D; q++) {
        int64_t x = u[q] + c;
        c = (x + half) >> b;
        u[q] = x - c * B;
    }
    int64_t cin = __shfl_up_sync(~0u, c, 1);
    if (lane == 31) wc[t >> 5] = c;
    if (t == RED_N - 1) {
        bcar[blk] = c;
        __threadfence();
        atomicExch(&flags[blk], gen);
        if (base + RED_T >= lim) {  // the digits above lim, from the top pieces, must come to 0
            int64_t nz = 0;
#pragma unroll
            for (int q = RED_D; q < W; q++) {
                int64_t x = u[q] + c;
                c = (x + half) >> b;
                nz |= x - c * B;
            }
            if (nz || c) atomicOr(err, 1);  // overflowed lim digits
        }
    }
    __syncthreads();
    if (lane) {
        c = cin;
    } else if (t) {
        c = wc[(t >> 5) - 1];
    } else if (blk == 0) {
        c = 0;
    } else {
        while (*(volatile unsigned *)&flags[blk - 1] != gen) {
        }
        __threadfence();
        c = *(volatile int64_t *)&bcar[blk - 1];
    }
    // carry-in: split into the first digits until small, then add
#pragma unroll
    for (int q = 0; q < RED_D; q++) {
        if (q < RED_D - 1 && (c > 2 || c < -2)) {
            int64_t x = u[q] + c;
            c = (x + half) >> b;
            u[q] = x - c * B;
        } else {
            if (c > 2 || c < -2) atomicOr(err, 16);
            u[q] += c;
            c = 0;
        }
    }
    if (TPIN) {  // two primes: tdig_t digits
        *(int4 *)((tdig_t *)rv + base + t * RED_D) =
            make_int4((int)u[0], (int)u[1], (int)u[2], (int)u[3]);
    } else {
        ulonglong2 *o = (ulonglong2 *)((uint64_t *)rv + base + t * RED_D);
        o[0] = make_ulonglong2((uint64_t)u[0], (uint64_t)u[1]);
        o[1] = make_ulonglong2((uint64_t)u[2], (uint64_t)u[3]);
    }
    // The block's last digits are written: count it in ctr[1]; the grid's last block does fold 2.
    // (Letting each warp finish on its own, counted in shared memory, was slower: 8.4 against
    // 5.6 us at n = 1.93M on the 5070.)
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(&ctr[1], 1ull) % nb == nb - 1;
    __syncthreads();
    if (last && t < 32) {
        __threadfence();
        if (TPIN) fold2_warp((tdig_t *)rv, lim, M, b, d, n, k, err);
        else fold2_warp((uint64_t *)rv, lim, M, b, d, n, k, err);
    }
}

#include "cuda_tp3.cuh"

// ---- backend state ------------------------------------------------------------------------------

typedef struct cuda_state {
    uint32_t b, M, d, Ly, P, nch;
    uint32_t Lw, nchw;  // digits at or above Lw are ignored (Ly and fold 2's reach, rounded up)
    uint32_t radix, logm;  // P = radix * 2^logm, radix 1, 3 or 5
    uint64_t pinv;
    uint64_t ppinv;  // 1/P for the pointwise square or product: 0 when the top group's cwi has it
    uint64_t *r, *t2, *stw, *sitw;  // scratch, operand scratch, stacked twiddles (2^logm points)
    uint64_t *rtw, *rtwi;           // radix stage twiddles w_P^(t*j), t < radix, j < 2^logm
    rdft rw, rwi;
    int64_t *cout, *cout2;
    int *err;
    unsigned *done;              // k_carry2_fold2's block counter
    unsigned long long *rctr;    // k_reduce's block order and finished-block counters
    unsigned *flags;             // k_reduce's carry-ready marks
    int64_t *bcar;               // k_reduce's block carries
    int np;                      // k_reduce's pieces per coefficient
    // stage groups above the fused low group, lowest first
    uint32_t G0, ngr, glo[8], gG[8], glogC[8];
    int low16;              // k_ntt for the low group (else k_group)
    uint64_t *ltf, *lti;    // its level twiddles
    int up16;               // k_ntt for the (single) top group
    uint64_t *utf, *uti, *ucw, *ucwi;  // its level and column twiddles
    uint32_t nt;
    uint64_t *hbuf;  // P host digits
    cudaStream_t s;  // every operation of this context, so contexts on other threads overlap
    // Throttle (pace): the host would otherwise run ahead until the launch queue is full and then
    // spin in the driver, a whole core per test. Every PACE operations it records an event and
    // sleeps on the one from PACE operations before, keeping PACE to 2*PACE queued.
    cudaEvent_t pace_ev[2];
    uint32_t pace_n, pace_i;
    // Each squaring one CUDA Graph launch (cuda_square), by default on Windows and WSL2
    // (graph_default). One graph for each (input, output) pair of digit buffers, since a squaring
    // swaps x->g and r.
    int graph;
    struct {
        const void *in, *out;
        uint32_t n;  // squarings in the graph
        cudaGraphExec_t g;
    } sqg[8];
    uint32_t nsqg;
    uint64_t *gin, *gout;  // the buffers cuda_square_n's graphs run on
    // cuda_pow: the transforms of y^0..y^7, the number 1, the exponent, and the power's graph
    uint32_t *ptab;
    uint64_t *pone, *pexp;
    cudaGraphExec_t pgraph;
    uint32_t graph_n;  // squarings a graph in kite_square_n (KITE_CUDA_GRAPH_N, see graph_default)
    // two-prime NTT (cuda_tp.cuh), the default where the length allows
    int tp;  // 1 two primes, 3 three primes, 0 Goldilocks
    int tfuse;  // the radix (3 or 5) fused into the top group's kernel (k_tp), or 0
    uint32_t *wk, *wk2;                    // planar residues: the transform, a multiplier's
    uint2 *tlt, *tlti, *tut, *tuti;        // level twiddles, low and top group (Shoup pairs)
    uint32_t tl_lo, tl_up;                 // their entries per prime
    tp_pow2<3> tcw, tcwi, trt, trti;          // roots of the column and radix twiddles
    struct tp_tw_shared *twc;              // the shared copy they are from (NULL: none)
    uint32_t crt_inv, crt_invs;            // p0^-1 mod p1 and its Shoup companion
    // KITE_CUDA_PROF=1: time the phases of each squaring (synchronous, for tuning only)
    int prof;
    cudaEvent_t ev[8];
    double prof_us[8];
    uint64_t prof_n;
    // Reuse (state_reuse): digit buffers this context's numbers have given back, and what the state
    // was set up for, kept 0 for one that is not to be reused
    void *spare[16];
    int nspare;
    int keyed, key_dev, key_field;
    uint64_t key_k, key_n;
    uint32_t key_drop;
    struct cuda_state *next;
} cuda_state;

// bytes per digit in x->g: tdig_t for two primes, 64-bit for Goldilocks
static size_t dig_bytes(const cuda_state *st) { return st->tp == 1 ? sizeof(tdig_t) : 8; }
static uint32_t tp_nq(const cuda_state *st) { return st->tp == 3 ? 3 : 2; }  // primes in use

static const char *prof_names[] = {"radix fwd", "groups fwd", "low fused", "groups inv",
                                   "radix inv", "carry+fold", "", ""};
static void prof_mark(cuda_state *st, int i) {
    if (st->prof) cudaEventRecord(st->ev[i], st->s);
}

#define ST(ctx) ((cuda_state *)(ctx)->bk)

static int ilog2(uint64_t v) {
    int r = -1;
    while (v) {
        v >>= 1;
        r++;
    }
    return r;
}

static uint32_t env_u32(const char *name, uint32_t def) {
    const char *s = getenv(name);
    return s && *s ? (uint32_t)atoi(s) : def;
}

// ---- buffer pool --------------------------------------------------------------------------------

// Allocating, freeing and creating things on the GPU waits for other tests' work, and a test did
// about 280 of those calls: on a rented RTX 5090 with 17 tests at once at n = 600k they were half of
// every test (docs/results/prps-2026-12-28.md). So what a context is done with is kept for the next
// one: first its whole state (state_reuse), for the contexts one test opens in turn, then its buffers
// and stream here, for later tests. A buffer comes back only once the work that used it is done.
typedef struct pool_buf {
    void *p;
    size_t size;
    int dev, host;
    struct pool_buf *next;
} pool_buf;
typedef struct pool_stream {
    cudaStream_t s;
    cudaEvent_t ev[2];
    int dev;
    struct pool_stream *next;
} pool_stream;
// With launch graphs, a call that allocates or creates can wait a long time while other threads keep
// launching: one cudaMalloc took 26 s beside 15 busy tests (RTX 5070). So a thread about to make one
// says so, and threads launching graphs hold off until it is done (pace). They have up to 64 graphs
// queued, so the GPU stays busy.
static std::atomic<int> driver_waiting;
struct driver_turn {
    driver_turn() { driver_waiting++; }
    ~driver_turn() { driver_waiting--; }
};
static void driver_yield(void) {  // at most about 20 ms, so a slow call cannot stop the others
    for (int i = 0; i < 20 && driver_waiting.load(); i++) plat_sleep_ms(1);
}
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pool_buf *pool_live, *pool_idle;  // handed out, and waiting for a taker
static pool_stream *pool_streams;
static size_t pool_bytes;  // device bytes in pool_idle

static int this_dev(void) {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}
// Rounded up by at most a quarter, so sizes that differ a little with n match. Digit buffers, 1, 3 or
// 5 times a power of 2, stay exact.
static size_t pool_size(size_t bytes) {
    if (bytes <= 512) return 512;
    size_t step = (size_t)1 << (ilog2(bytes - 1) - 2);
    return (bytes + step - 1) / step * step;
}
// The most device memory kept idle in the pool, and again in states: an eighth of the card
static size_t pool_limit(void) {
    static size_t limit[64];  // by GPU; asking the driver each time is another call that can wait
    int dev = this_dev();
    size_t avail, total;
    if (dev < 64 && limit[dev]) return limit[dev];
    if (cudaMemGetInfo(&avail, &total) != cudaSuccess) return 0;
    if (dev < 64) limit[dev] = total / 8;
    return total / 8;
}
static void pool_trim(size_t keep) {  // frees idle device buffers until at most keep bytes are left
    int dev = this_dev();
    for (;;) {
        pthread_mutex_lock(&pool_lock);
        pool_buf **pp = &pool_idle, *e = NULL;
        while (*pp && ((*pp)->host || (*pp)->dev != dev)) pp = &(*pp)->next;
        if (pool_bytes > keep && (e = *pp)) {
            *pp = e->next;
            pool_bytes -= e->size;
        }
        pthread_mutex_unlock(&pool_lock);
        if (!e) return;
        driver_turn turn;
        cudaFree(e->p);
        free(e);
    }
}
static int states_drop(void);
static cudaError_t pool_get(void **p, size_t bytes, int host) {
    int dev = this_dev();
    size_t size = pool_size(bytes);
    *p = NULL;
    pthread_mutex_lock(&pool_lock);
    pool_buf **pp = &pool_idle, *e;
    while (*pp && !((*pp)->size == size && (*pp)->dev == dev && (*pp)->host == host)) pp = &(*pp)->next;
    if ((e = *pp)) {
        *pp = e->next;
        if (!host) pool_bytes -= size;
        e->next = pool_live;
        pool_live = e;
        *p = e->p;
    }
    pthread_mutex_unlock(&pool_lock);
    if (e) return cudaSuccess;
    driver_turn turn;
    cudaError_t rc = host ? cudaMallocHost(p, size) : cudaMalloc(p, size);
    while (rc == cudaErrorMemoryAllocation && !host) {  // full: give back what is only being kept
        int more = states_drop();
        pool_trim(0);
        rc = cudaMalloc(p, size);
        if (!more) break;
    }
    if (rc != cudaSuccess) return rc;
    e = (pool_buf *)malloc(sizeof *e);
    if (!e) abort();
    e->p = *p, e->size = size, e->dev = dev, e->host = host;
    pthread_mutex_lock(&pool_lock);
    e->next = pool_live;
    pool_live = e;
    pthread_mutex_unlock(&pool_lock);
    return cudaSuccess;
}
template <class T> static cudaError_t gpu_alloc(T **p, size_t bytes) { return pool_get((void **)p, bytes, 0); }
// Give a buffer back. No queued work may still use it.
static void pool_put(void *p) {
    if (!p) return;
    pthread_mutex_lock(&pool_lock);
    pool_buf **pp = &pool_live, *e;
    while (*pp && (*pp)->p != p) pp = &(*pp)->next;
    if ((e = *pp)) {
        *pp = e->next;
        e->next = pool_idle;
        pool_idle = e;
        if (!e->host) pool_bytes += e->size;
    }
    pthread_mutex_unlock(&pool_lock);
    if (!e) abort();  // not one of ours
}
static void stream_get(cuda_state *st) {
    int dev = this_dev();
    pthread_mutex_lock(&pool_lock);
    pool_stream **pp = &pool_streams, *e;
    while (*pp && (*pp)->dev != dev) pp = &(*pp)->next;
    if ((e = *pp)) *pp = e->next;
    pthread_mutex_unlock(&pool_lock);
    if (e) {
        st->s = e->s, st->pace_ev[0] = e->ev[0], st->pace_ev[1] = e->ev[1];
        free(e);
        return;
    }
    driver_turn turn;
    CK(cudaStreamCreateWithFlags(&st->s, cudaStreamNonBlocking));
    for (int i = 0; i < 2; i++)
        CK(cudaEventCreateWithFlags(&st->pace_ev[i], cudaEventBlockingSync | cudaEventDisableTiming));
}
static void stream_put(cuda_state *st) {
    pool_stream *e = (pool_stream *)malloc(sizeof *e);
    if (!e) abort();
    e->s = st->s, e->ev[0] = st->pace_ev[0], e->ev[1] = st->pace_ev[1], e->dev = this_dev();
    pthread_mutex_lock(&pool_lock);
    e->next = pool_streams;
    pool_streams = e;
    pthread_mutex_unlock(&pool_lock);
    st->s = NULL;
}

static void launch_up(const cuda_state *st, uint64_t *x, int mode, int flags, int prepare = 0);
static uint32_t graph_default(void);
static int graph_mode(const cuda_state *st);

// Setup's copies go on the context's own stream, never the legacy one, and setup waits on that
// stream alone: a device-wide wait would hold the new test until every other test's queued work
// had run, and would fail another thread's graph capture (cuda-todo 7.4). Returns once the copy
// is done, so the host buffer can be freed and a context sharing the tables sees them whole.
static void h2d(cudaStream_t s, void *d, const void *h, size_t bytes) {
    CK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
}

// ---- k_ntt tables -------------------------------------------------------------------------------

static uint32_t bitrev(uint32_t v, int bits) {
    uint32_t r = 0;
    for (int i = 0; i < bits; i++) r |= ((v >> i) & 1) << (bits - 1 - i);
    return r;
}
// the frequency that slot rho of an L-point k_ntt column holds
static uint32_t ntt_freq(uint32_t rho, uint32_t L) {
    if (L <= 16) return bitrev(rho, ilog2(L));
    uint32_t M = L / 16;
    return bitrev(rho / M, 4) + 16 * ntt_freq(rho % M, M);
}
// k_ntt's level twiddles for a 2^G point column with root w (w^(2^G/16) = 2^12)
static void ntt_level_tables(cudaStream_t s, uint64_t w, uint32_t G, uint64_t **tf, uint64_t **ti) {
    uint32_t N = 1u << G, NL = G % 4 ? G / 4 : G / 4 - 1;
    size_t tot = 0;
    for (uint32_t j = 0; j < NL; j++) tot += N >> (4 * j);
    if (!tot) tot = 1;
    uint64_t *hf = (uint64_t *)calloc(tot, 8), *hi = (uint64_t *)calloc(tot, 8);
    size_t off = 0;
    for (uint32_t j = 0; j < NL; j++) {
        uint32_t L = N >> (4 * j), M = L / 16;
        uint64_t wL = h_pow(w, N / L), wLi = h_pow(wL, P_MOD - 2);
        for (uint32_t m = 0; m < M; m++)
            for (uint32_t i = 0; i < 16; i++) {
                hf[off + i * M + m] = h_pow(wL, (uint64_t)m * bitrev(i, 4));
                hi[off + i * M + m] = h_pow(wLi, (uint64_t)m * bitrev(i, 4));
            }
        off += L;
    }
    CK(gpu_alloc(tf, tot * 8));
    CK(gpu_alloc(ti, tot * 8));
    h2d(s, *tf, hf, tot * 8);
    h2d(s, *ti, hi, tot * 8);
    free(hf);
    free(hi);
}

// ---- two-prime setup ----------------------------------------------------------------------------

static uint32_t m_mul(uint32_t a, uint32_t b, uint32_t p) { return (uint32_t)((uint64_t)a * b % p); }
static uint32_t m_pow(uint32_t a, uint64_t e, uint32_t p) {
    uint32_t r = 1;
    for (; e; e >>= 1, a = m_mul(a, a, p))
        if (e & 1) r = m_mul(r, a, p);
    return r;
}
static uint32_t m_inv(uint32_t a, uint32_t p) { return m_pow(a, p - 2, p); }
static uint2 m_shoup(uint32_t w, uint32_t p) {
    return make_uint2(w, (uint32_t)(((uint64_t)w << 32) / p));
}
// a root of order TP_ORD = 15*2^21 (p - 1 = 225*2^22 or 465*2^21): g^((p-1)/TP_ORD), g a generator
static uint32_t tp_root(uint32_t p) {
    const uint32_t f[4] = {2, 3, 5, 7};
    for (uint32_t g = 2;; g++) {
        int ok = 1;
        for (int i = 0; i < 4; i++)
            if ((p - 1) % f[i] == 0 && m_pow(g, (p - 1) / f[i], p) == 1) ok = 0;
        if (ok) return m_pow(g, (p - 1) / TP_ORD, p);
    }
}
// k_tp level twiddles for a 2^G point column, roots wN[q] per prime, tl entries per prime
static void tp_level_tables(cudaStream_t s, const uint32_t *wN, uint32_t G, uint2 **tf, uint2 **ti,
                            uint32_t *tl) {
    const uint32_t ps[3] = {TP_P0, TP_P1, TP_P2};
    uint32_t N = 1u << G, NL = G % 4 ? G / 4 : G / 4 - 1;
    size_t tot = 0;
    for (uint32_t j = 0; j < NL; j++) tot += N >> (4 * j);
    if (!tot) tot = 1;
    *tl = (uint32_t)tot;
    uint2 *hf = (uint2 *)calloc(3 * tot, sizeof(uint2)), *hi = (uint2 *)calloc(3 * tot, sizeof(uint2));
    for (int q = 0; q < 3; q++) {
        uint32_t p = ps[q];
        size_t off = (size_t)q * tot;
        for (uint32_t j = 0; j < NL; j++) {
            uint32_t L = N >> (4 * j), M = L / 16;
            uint32_t wL = m_pow(wN[q], N / L, p), wLi = m_inv(wL, p);
            for (uint32_t m = 0; m < M; m++)
                for (uint32_t i = 0; i < 16; i++) {
                    hf[off + i * M + m] = m_shoup(m_pow(wL, (uint64_t)m * bitrev(i, 4), p), p);
                    hi[off + i * M + m] = m_shoup(m_pow(wLi, (uint64_t)m * bitrev(i, 4), p), p);
                }
            off += L;
        }
    }
    CK(gpu_alloc(tf, 3 * tot * sizeof(uint2)));
    CK(gpu_alloc(ti, 3 * tot * sizeof(uint2)));
    h2d(s, *tf, hf, 3 * tot * sizeof(uint2));
    h2d(s, *ti, hi, 3 * tot * sizeof(uint2));
    free(hf);
    free(hi);
}

// tp_pow2: base[q]^col for col < 2^k, and base[q]^(2^k*row) for row < nhi
static void tp_root_tables(cudaStream_t s, const uint32_t *base, const uint32_t *scale, uint32_t k,
                           uint32_t nhi, tp_pow2<3> *T) {
    const uint32_t ps[3] = {TP_P0, TP_P1, TP_P2};
    memset(T, 0, sizeof *T);
    uint32_t n = 1u << k, *h = (uint32_t *)malloc((size_t)3 * (n + nhi) * 4), *d;
    for (int q = 0; q < 3; q++) {
        uint32_t p = ps[q], R = (uint32_t)((1ull << 32) % p), v = R, step = m_pow(base[q], n, p);
        for (uint32_t i = 0; i < n; i++, v = m_mul(v, base[q], p)) h[q * n + i] = v;
        v = R;
        for (uint32_t i = 0; i < nhi; i++, v = m_mul(v, step, p)) h[3 * n + q * nhi + i] = v;
        T->one[q] = m_mul(scale[q], R, p);
    }
    CK(gpu_alloc(&d, (size_t)3 * (n + nhi) * 4));
    h2d(s, d, h, (size_t)3 * (n + nhi) * 4);
    free(h);
    T->rl = d;
    T->k = k;
    T->nhi = nhi;
}
// The roots the column and radix twiddles are built from, shared by every context in the process
// with the same transform on the same GPU (read-only). Reference-counted: the last context to go
// frees them.
struct tp_tw_shared {
    int dev;
    uint32_t radix, logm, G0;
    tp_pow2<3> t[4];  // tcw, tcwi, trt, trti
    int refs;
    struct tp_tw_shared *next;
};
static pthread_mutex_t tp_tw_lock = PTHREAD_MUTEX_INITIALIZER;
static struct tp_tw_shared *tp_tw_list;
static pthread_mutex_t tp_const_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t tp_const_devs;  // a bit for each GPU whose c_tp_* are uploaded

static void tp_tw_free(tp_pow2<3> *t) {
    for (int i = 0; i < 4; i++) pool_put((void *)t[i].rl);
}
static void tp_tw_release(cuda_state *st) {
    struct tp_tw_shared *e = st->twc;
    if (!e) return;
    pthread_mutex_lock(&tp_tw_lock);
    if (--e->refs == 0) {
        struct tp_tw_shared **pp = &tp_tw_list;
        while (*pp != e) pp = &(*pp)->next;
        *pp = e->next;
        tp_tw_free(e->t);
        free(e);
    }
    pthread_mutex_unlock(&tp_tw_lock);
    st->twc = NULL;
}

// Roots and tables for the two-prime transform; G0 already set (low group 2^G0, top 2^(m-G0)).
static void tp_setup(cuda_state *st) {
    const uint32_t ps[3] = {TP_P0, TP_P1, TP_P2};
    uint32_t r = st->radix, P = st->P, Pm = 1u << st->logm, S = 1u << st->G0;
    uint32_t Gu = st->logm - st->G0, Q = 1u << Gu;
    uint32_t hp[3], hpn[3], hw[3][2][8], hws[3][2][8], wlow[3], wtop[3];
    tp_rdft hr[2][2] = {};
    uint32_t bw[4][3], bs[2][3] = {{1, 1, 1}, {1, 1, 1}};  // bases w, w^-1, wP, wP^-1; scales
    for (int q = 0; q < 3; q++) {
        uint32_t p = ps[q], wf = tp_root(p);
        uint32_t wP = m_pow(wf, TP_ORD / P, p), wPi = m_inv(wP, p);
        uint32_t w = m_pow(wP, r, p), wi = m_inv(w, p);
        uint32_t w16 = m_pow(wf, TP_ORD / 16, p), w16i = m_inv(w16, p);
        hp[q] = p;
        uint32_t x = p;  // p^-1 mod 2^32 by Newton
        for (int i = 0; i < 5; i++) x *= 2 - p * x;
        hpn[q] = 0u - x;
        for (int e = 0; e < 8; e++) {
            uint2 a = m_shoup(m_pow(w16, e, p), p), b = m_shoup(m_pow(w16i, e, p), p);
            hw[q][0][e] = a.x;
            hws[q][0][e] = a.y;
            hw[q][1][e] = b.x;
            hws[q][1][e] = b.y;
        }
        wlow[q] = m_pow(w, Pm / S, p);
        wtop[q] = m_pow(w, S, p);
        // column twiddles w^(col*f); the inverse ones also carry 1/P and the 2^32 the
        // Montgomery square drops
        uint32_t scale = m_mul((uint32_t)((1ull << 32) % p), m_inv(P % p, p), p);
        bw[0][q] = w;
        bw[1][q] = wi;
        bw[2][q] = wP;
        bw[3][q] = wPi;
        bs[1][q] = scale;
        for (int i = 0; i < 2; i++) {
            uint32_t R = i ? 5 : 3, wr = m_pow(wf, TP_ORD / R, p), inv2 = (p + 1) / 2;
            for (int dir = 0; dir < 2; dir++) {
                uint32_t rt = dir ? m_inv(wr, p) : wr;
                tp_rdft *W = &hr[i][dir];
                for (uint32_t e = 0; e < R; e++) {
                    uint32_t a = m_pow(rt, e, p), b = m_pow(rt, (R - e) % R, p);
                    uint2 c = m_shoup(m_mul((a + b) % p, inv2, p), p);
                    uint2 d = m_shoup(m_mul((a + p - b) % p, inv2, p), p);
                    W->c[q][e] = c.x;
                    W->cs[q][e] = c.y;
                    W->e[q][e] = d.x;
                    W->es[q][e] = d.y;
                }
            }
        }
    }
    // c_tp_* depend only on the two primes, so they are uploaded once per GPU, not by every test
    // while other tests' kernels read them
    int dev = 0;
    cudaGetDevice(&dev);  // this context's GPU, which on a mixed machine need not be device 0
    pthread_mutex_lock(&tp_const_lock);
    if (dev >= 64 || !(tp_const_devs >> dev & 1)) {
        CK(cudaMemcpyToSymbolAsync(c_tp_p, hp, sizeof hp, 0, cudaMemcpyHostToDevice, st->s));
        CK(cudaMemcpyToSymbolAsync(c_tp_pn, hpn, sizeof hpn, 0, cudaMemcpyHostToDevice, st->s));
        CK(cudaMemcpyToSymbolAsync(c_tp_w, hw, sizeof hw, 0, cudaMemcpyHostToDevice, st->s));
        CK(cudaMemcpyToSymbolAsync(c_tp_ws, hws, sizeof hws, 0, cudaMemcpyHostToDevice, st->s));
        CK(cudaMemcpyToSymbolAsync(c_tp_rdft, hr, sizeof hr, 0, cudaMemcpyHostToDevice, st->s));
        CK(cudaStreamSynchronize(st->s));
        if (dev < 64) tp_const_devs |= 1ull << dev;
    }
    pthread_mutex_unlock(&tp_const_lock);
    tp_level_tables(st->s, wlow, st->G0, &st->tlt, &st->tlti, &st->tl_lo);
    tp_level_tables(st->s, wtop, Gu, &st->tut, &st->tuti, &st->tl_up);
    pthread_mutex_lock(&tp_tw_lock);  // held while building, so a second test waits and shares
    struct tp_tw_shared *e = tp_tw_list;
    while (e && !(e->dev == dev && e->radix == r && e->logm == st->logm && e->G0 == st->G0)) e = e->next;
    if (!e) {
        e = (struct tp_tw_shared *)calloc(1, sizeof *e);
        e->dev = dev, e->radix = r, e->logm = st->logm, e->G0 = st->G0;
        tp_root_tables(st->s, bw[0], bs[0], st->G0, 1, &e->t[0]);
        tp_root_tables(st->s, bw[1], bs[1], st->G0, 1, &e->t[1]);
        if (r > 1) {
            tp_root_tables(st->s, bw[2], bs[0], st->G0, Q, &e->t[2]);
            tp_root_tables(st->s, bw[3], bs[0], st->G0, Q, &e->t[3]);
        }
        e->next = tp_tw_list;
        tp_tw_list = e;
    }
    e->refs++;
    st->twc = e;
    st->tcw = e->t[0], st->tcwi = e->t[1], st->trt = e->t[2], st->trti = e->t[3];
    pthread_mutex_unlock(&tp_tw_lock);
    uint2 ci = m_shoup(m_inv(TP_P0 % TP_P1, TP_P1), TP_P1);
    st->crt_inv = ci.x;
    st->crt_invs = ci.y;
    CK(gpu_alloc(&st->wk, (size_t)tp_nq(st) * P * 4));
    CK(gpu_alloc(&st->wk2, (size_t)tp_nq(st) * P * 4));
    // Fuse the radix stage into the top group where its R slices of shared memory fit in 48 KB
    // (KITE_CUDA_FUSE=0 turns it off): saves two passes over the data a squaring.
    uint32_t C = Gu == 9 ? 16 : 32;
    // The limit counts LPAD's pad words, though the 32-column top group no longer has them
    // (tp_si): without them radix 3 would also fuse at Gu = 7 (n around 7M), and that measured
    // 3.3% slower at the best tests at once on the RTX 5070 than the radix stage on its own.
    st->tfuse = r > 1 && Gu >= 4 && (size_t)r * Q * C * 17 / 16 * 4 <= 48 * 1024 &&
                        env_u32("KITE_CUDA_FUSE", 1)
                    ? (int)r
                    : 0;
}

// Goldilocks transform setup: groups, roots and twiddle tables.
static int gold_setup(cuda_state *st) {
    // Low (fused) group of 2^G0 points: 2048 measured best or within 3% from n = 1M to 8M
    // with k_ntt (RTX 5070).
    uint32_t g0max = env_u32("KITE_CUDA_G0", 11);
    uint32_t gmax = env_u32("KITE_CUDA_GMAX", 10);
    st->G0 = st->logm < g0max ? st->logm : g0max;
    for (uint32_t lo = st->G0; lo < st->logm;) {
        uint32_t left = st->logm - lo, ng = (left + gmax - 1) / gmax, G = (left + ng - 1) / ng;
        uint32_t logC = env_u32("KITE_CUDA_LOGC", 4);
        if (logC > lo) logC = lo;
        if (logC + G > 13) logC = G >= 13 ? 0 : 13 - G;  // tile R*C*8 <= 64 KB
        st->glo[st->ngr] = lo;
        st->gG[st->ngr] = G;
        st->glogC[st->ngr] = logC;
        st->ngr++;
        lo += G;
    }
    if ((8u << st->G0) > 65536) return -1;
    st->low16 = st->G0 >= 8 && st->G0 <= 12 && env_u32("KITE_CUDA_LOW16", 1);
    if (st->low16) {
        // the low group's own root: w^(N/16) = 2^12, g^e for the odd e that gives it
        uint32_t N = 1u << st->G0;
        uint64_t g = h_pow(7, (P_MOD - 1) / N), w = 0;
        for (uint64_t e = 1; e < 16 && !w; e += 2)
            if (h_pow(g, e * (N / 16)) == (1ull << 12)) w = h_pow(g, e);
        ntt_level_tables(st->s, w, st->G0, &st->ltf, &st->lti);
    }
    uint32_t Gu = st->logm - st->G0;
    st->up16 = st->low16 && st->ngr == 1 && Gu >= 4 && Gu <= 9 && env_u32("KITE_CUDA_UP16", 1);
    CK(cudaFuncSetAttribute(k_group, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    // twiddles: wP is a primitive P-th root (7 generates the multiplicative group), w = wP^radix
    // a primitive 2^m-th root; stacked entry 2^l + j = w^(j * 2^(m-1-l))
    size_t P = st->P, Pm = (size_t)1 << st->logm;
    // Any primitive P-th root gives a valid transform. Take one whose power-of-2 part has
    // w^(2^m/16) = 2^12, which k_ntt's top group needs: gP^e for e prime to P.
    uint64_t gP = h_pow(7, (P_MOD - 1) / P), wP = gP;
    for (uint64_t e = 1; e < 16 * st->radix; e += 2) {
        if (e % st->radix == 0 && st->radix > 1) continue;
        uint64_t c = h_pow(gP, e);
        if (h_pow(h_pow(c, st->radix), Pm / 16) == (1ull << 12)) {
            wP = c;
            break;
        }
    }
    uint64_t wPi = h_pow(wP, P_MOD - 2);
    uint64_t w = h_pow(wP, st->radix), wi = h_pow(w, P_MOD - 2);
    uint64_t *pw = (uint64_t *)malloc(Pm / 2 * 8), *pwi = (uint64_t *)malloc(Pm / 2 * 8);
    uint64_t *hs = (uint64_t *)malloc(Pm * 8), *his = (uint64_t *)malloc(Pm * 8);
    pw[0] = pwi[0] = 1;
    for (size_t i = 1; i < Pm / 2; i++) {
        pw[i] = h_mul(pw[i - 1], w);
        pwi[i] = h_mul(pwi[i - 1], wi);
    }
    hs[0] = his[0] = 0;
    for (uint32_t l = 0; l < st->logm; l++)
        for (uint32_t j = 0; j < (1u << l); j++) {
            hs[(1u << l) + j] = pw[(size_t)j << (st->logm - 1 - l)];
            his[(1u << l) + j] = pwi[(size_t)j << (st->logm - 1 - l)];
        }
    CK(gpu_alloc(&st->stw, Pm * 8));
    CK(gpu_alloc(&st->sitw, Pm * 8));
    h2d(st->s, st->stw, hs, Pm * 8);
    h2d(st->s, st->sitw, his, Pm * 8);
    free(pw);
    free(pwi);
    free(hs);
    free(his);
    if (st->up16) {
        // top group: column DFTs with root w^S, then cw[col + S*rho] = w^(col*freq(rho))
        uint32_t Sc = 1u << st->G0, Q = 1u << Gu;
        ntt_level_tables(st->s, h_pow(w, Sc), Gu, &st->utf, &st->uti);
        uint64_t *hc = (uint64_t *)malloc(Pm * 8), *hci = (uint64_t *)malloc(Pm * 8);
        for (uint32_t rho = 0; rho < Q; rho++) {
            uint32_t f = ntt_freq(rho, Q);
            uint64_t bse = h_pow(w, f), bsi = h_pow(wi, f), v = 1, vi = 1;
            for (uint32_t col = 0; col < Sc; col++) {
                hc[col + (size_t)Sc * rho] = v;
                hci[col + (size_t)Sc * rho] = h_mul(vi, st->pinv);  // with 1/P folded in
                v = h_mul(v, bse);
                vi = h_mul(vi, bsi);
            }
        }
        CK(gpu_alloc(&st->ucw, Pm * 8));
        CK(gpu_alloc(&st->ucwi, Pm * 8));
        h2d(st->s, st->ucw, hc, Pm * 8);
        h2d(st->s, st->ucwi, hci, Pm * 8);
        free(hc);
        free(hci);
    }
    if (st->radix > 1) {
        uint32_t r = st->radix;
        uint64_t wr = h_pow(wP, Pm), wri = h_pow(wr, P_MOD - 2);  // primitive r-th roots
        uint64_t inv2 = (P_MOD + 1) / 2;
        for (uint32_t e = 0; e < r; e++) {
            st->rw.w[e] = h_pow(wr, e);
            st->rwi.w[e] = h_pow(wri, e);
        }
        for (uint32_t e = 0; e < r; e++) {
            rdft *W[2] = {&st->rw, &st->rwi};
            for (int f = 0; f < 2; f++) {
                uint64_t a = W[f]->w[e], b = W[f]->w[(r - e) % r];
                W[f]->c[e] = h_mul(h_add(a, b), inv2);
                W[f]->e[e] = h_mul(h_sub(a, b), inv2);
            }
        }
        uint64_t *ht = (uint64_t *)malloc(P * 8), *hti = (uint64_t *)malloc(P * 8);
        for (uint32_t t = 0; t < r; t++) {
            uint64_t step = h_pow(wP, t), stepi = h_pow(wPi, t), v = 1, vi = 1;
            for (size_t j = 0; j < Pm; j++) {
                ht[t * Pm + j] = v;
                hti[t * Pm + j] = vi;
                v = h_mul(v, step);
                vi = h_mul(vi, stepi);
            }
        }
        CK(gpu_alloc(&st->rtw, P * 8));
        CK(gpu_alloc(&st->rtwi, P * 8));
        h2d(st->s, st->rtw, ht, P * 8);
        h2d(st->s, st->rtwi, hti, P * 8);
        free(ht);
        free(hti);
    }
    st->ppinv = st->up16 ? 0 : st->pinv;
    if (st->up16) launch_up(st, NULL, 0, 0, 1);  // allow its shared memory size
    return 0;
}

// k_reduce's pieces for a centred coefficient's bits with its sign: |z| < p0*p1/2 < 2^59, or
// 2^63; b >= 12, so 3 to 6
static int red_pieces_for(int tp, uint32_t b) {
    if (tp == 3) return 4;  // k_reduce3
    int np = (int)(((tp ? 60 : 64) + b - 1) / b);
    return np < 3 ? 3 : np;
}

// The digits and product length for digit size b: M digits, Ly product coefficients that can be
// nonzero, and the share of the field's limit the worst coefficient can reach (below 1 is exact).
// Carried digits satisfy |digit| <= B = 2^(b-1) + 2; fold 2 can leave up to 16 digits at most 3B.
// A coefficient is a sum of at most Ly products, so it is bounded by Ly*B^2 + 2*16*3B*B, and
// centring the result needs it below half the modulus (p/2 for Goldilocks, p0*p1/2 for two
// primes; 0.999 for floating-point slack).
static double size_use(int tp, uint64_t n, int kbits, uint32_t b, uint32_t *M, uint32_t *Ly) {
    double lim = 0.999 * (tp ? (double)TP_P0 * TP_P1 / 2 : (double)P_MOD / 2);
    if (tp == 3) lim *= TP_P2;
    *M = (uint32_t)((n + b - 1) / b);
    *Ly = *M + 4 + (kbits + b - 1) / b;
    double B = ldexp(1.0, (int)b - 1) + 2;
    return (*Ly + 96.0) * B * B / lim;
}

// The transform length for Ly coefficients: P = r*2^m >= 2*Ly - 1, the smallest over r in
// {1, 3, 5} (KITE_CUDA_RADIX forces one); 2^m >= 4096 because k_carry1 blocks cover
// CARRY_T * CHUNK digits.
static uint64_t transform_len(uint32_t Ly, uint32_t *radix, uint32_t *logm) {
    uint32_t force_r = env_u32("KITE_CUDA_RADIX", 0);
    uint64_t need = 2 * (uint64_t)Ly - 1, bestP = 0;
    for (uint32_t r = 1; r <= 5; r += 2) {
        if (force_r && r != force_r) continue;
        uint32_t m = 12;
        while ((uint64_t)r << m < need) m++;
        if (!bestP || ((uint64_t)r << m) < bestP) {
            bestP = (uint64_t)r << m;
            *radix = r;
            *logm = m;
        }
    }
    return bestP;
}

// The largest share of the limit choose_size uses when a smaller digit size keeps the length.
// 7777*2^n-1 on two primes at b = 22 failed its Gerbicz checks from n = 2,280,593, at 0.9928 of
// the limit (kite 0.1.33, RTX 5070), every redo repeating the same wrong squaring; everything up
// to 0.9927 had passed. b = 21 there has the same transform length and pieces, at 0.26. The cause
// was cuda_set_value loading unsigned digits (fixed in 0.1.36); the margin stays. Percent;
// KITE_CUDA_HEADROOM=100 is 0.1.33 and before, which the headroom_cuda test runs.
static double size_headroom(void) { return env_u32("KITE_CUDA_HEADROOM", 90) / 100.0; }

// Digit size and transform length for field tp (two primes, else Goldilocks). The length is the
// shortest the largest exact b allows. Then, among the b that keep that length and k_reduce's
// piece count, the largest at or below size_headroom() of the limit, if any: the transform costs
// the same, M grows a few percent (b 22 to 21 at 2^18: 0.5% slower), and the coefficients keep
// a margin. Two primes need at most 2^21 points per radix part; past that st->tp comes back 0.
// drop takes that many bits off the digit size after the choice: a different representation,
// for a run that checks another (kite_opts.variant), and further inside the bound.
static void choose_size(const kite_ctx *ctx, cuda_state *st, int tp, uint32_t drop) {
    uint64_t n = ctx->n;
    int kbits = ilog2(ctx->k) + 1;
    st->tp = tp;
    for (;;) {
        uint32_t M = 0, Ly = 0;
        for (uint32_t b = st->tp == 3 ? 37 : 28; b >= 12; b--) {
            if (size_use(st->tp, n, kbits, b, &M, &Ly) < 1 || b == 12) {
                st->b = b;
                st->M = M;
                st->Ly = Ly;
                break;
            }
        }
        uint64_t P = transform_len(st->Ly, &st->radix, &st->logm);
        if (st->tp && st->logm > 21) {
            st->tp = 0;
            continue;
        }
        if (st->tp == 3 && st->b < 32 + drop) {  // k_reduce3's 4 pieces must cover 128 bits
            st->tp = 1;
            continue;
        }
        int np = red_pieces_for(st->tp, st->b);
        for (uint32_t b = st->b; b >= 12; b--) {
            uint32_t r, m;
            double use = size_use(st->tp, n, kbits, b, &M, &Ly);
            if (transform_len(Ly, &r, &m) != P || red_pieces_for(st->tp, b) != np) break;
            if (use <= size_headroom()) {
                st->b = b;
                st->M = M;
                st->Ly = Ly;
                break;
            }
        }
        if (drop) {
            st->b = st->b > 12 + drop ? st->b - drop : 12;
            size_use(st->tp, n, kbits, st->b, &st->M, &st->Ly);
            transform_len(st->Ly, &st->radix, &st->logm);
            if (st->tp && st->logm > 21) {
                st->tp = 0;
                continue;
            }
        }
        st->d = st->M * st->b - (uint32_t)n;
        break;
    }
}

// The counters, marks and digits a new context starts from
static void state_clear(cuda_state *st) {
    CK(cudaMemsetAsync(st->done, 0, sizeof(unsigned), st->s));
    CK(cudaMemsetAsync(st->rctr, 0, 2 * sizeof(unsigned long long), st->s));
    CK(cudaMemsetAsync(st->flags, 0, (size_t)(st->nchw / CARRY_T) * sizeof(unsigned), st->s));
    CK(cudaMemsetAsync(st->r, 0, (size_t)st->P * 8, st->s));
    CK(cudaMemsetAsync(st->err, 0, sizeof(int), st->s));
}
static void graph_setup(cuda_state *st) {
    st->graph = graph_mode(st);
    st->graph_n = env_u32("KITE_CUDA_GRAPH_N", st->graph ? 32 : 1);
    if (st->graph_n < 1) st->graph_n = 1;
}

// Set st up for field tp (choose_size may fall back to Goldilocks), drop bits off the digit size.
static int setup(kite_ctx *ctx, cuda_state *st, int tp, uint32_t drop) {
    choose_size(ctx, st, tp, drop);
    if (st->logm > 26) return -1;
    st->P = st->radix << st->logm;
    st->nch = st->P / CHUNK;
    {
        uint32_t blk = CARRY_T * CHUNK, top = st->M + TOPD + 8;  // fold 2 reads up to top
        uint32_t need = st->Ly > top ? st->Ly : top;
        st->Lw = (need + blk - 1) / blk * blk;
        if (st->Lw > st->P) st->Lw = st->P;
        st->nchw = st->Lw / CHUNK;
    }
    st->np = red_pieces_for(st->tp, st->b);
    st->pinv = h_pow(st->P, P_MOD - 2);
    st->nt = env_u32("KITE_CUDA_T", 256);
    st->prof = (int)env_u32("KITE_CUDA_PROF", 0);
    if (st->prof)
        for (int i = 0; i < 7; i++) cudaEventCreate(&st->ev[i]);

    stream_get(st);  // first: setup's copies use it
    graph_setup(st);
    if (st->tp) {
        // low group 2^G0, top group the rest: 2048, or 4096 from 2^20 points per part (RTX 5070:
        // 10% faster there, within 5% either way below), and at 3 or 5 times 2^18 (5070, best
        // tests at once: +7% at n = 8M, +5% at 12M). At 2^19 4096 is 5 to 9% slower.
        int g12 = st->logm >= 20 || (st->logm == 18 && st->radix > 1);
        uint32_t G0 = env_u32("KITE_CUDA_G0", g12 ? 12 : 11);
        if (G0 > st->logm - 4) G0 = st->logm - 4;
        if (st->logm - G0 > 9) G0 = st->logm - 9;
        st->G0 = G0;
        tp_setup(st);
    } else if (gold_setup(st)) {
        return -1;
    }
    size_t P = st->P;
    CK(gpu_alloc(&st->r, P * 8));
    CK(gpu_alloc(&st->t2, P * 8));
    CK(gpu_alloc(&st->cout, (size_t)st->nch * 8));
    CK(gpu_alloc(&st->cout2, (size_t)st->nch * 8));
    CK(gpu_alloc(&st->done, sizeof(unsigned)));
    CK(gpu_alloc(&st->rctr, 2 * sizeof(unsigned long long)));
    CK(gpu_alloc(&st->flags, (size_t)(st->nchw / CARRY_T) * sizeof(unsigned)));
    CK(gpu_alloc(&st->bcar, (size_t)(st->nchw / CARRY_T) * 8));
    CK(gpu_alloc(&st->err, sizeof(int)));
    state_clear(st);
    CK(pool_get((void **)&st->hbuf, P * 8, 1));
    CK(cudaStreamSynchronize(st->s));
    return 0;
}

static void release(cuda_state *st);
static int state_reuse(kite_ctx *ctx, int field, uint32_t drop);
static void cuda_square(kite_ctx *ctx, kite_num *x);

// Microseconds per squaring of ctx's current state (on zeros: the work does not depend on them).
// Microseconds per squaring over iters squarings, after warm untimed ones.
static double time_squarings_n(kite_ctx *ctx, int warm, int iters) {
    cuda_state *st = ST(ctx);
    kite_num x;
    memset(&x, 0, sizeof x);
    CK(gpu_alloc(&x.g, (size_t)st->P * 8));
    CK(cudaMemsetAsync(x.g, 0, (size_t)st->P * 8, st->s));
    for (int i = 0; i < warm; i++) cuda_square(ctx, &x);  // also lets the clocks come up
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, st->s);
    for (int i = 0; i < iters; i++) cuda_square(ctx, &x);
    cudaEventRecord(b, st->s);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    pool_put(x.g);
    CK(cudaMemsetAsync(st->err, 0, sizeof(int), st->s));
    return ms * 1000 / iters;
}
static double time_squarings(kite_ctx *ctx) { return time_squarings_n(ctx, 30, 100); }

// Field choice cache: one line per GPU and pair of lengths, "<key> <tp|gold> <us> <us>".
// tp3 too, with a third time, where three primes were timed. Where two primes and three were then
// timed with several tests at once, a later line decides: "<key> <tp|tp3> <rate> <rate> tests-at-once".
// $KITE_CUDA_CACHE, else ~/.kite/cuda_field.txt.
static int cache_path(char *path, size_t len) {
    const char *e = getenv("KITE_CUDA_CACHE"), *home = plat_home();
    if (e && *e) return snprintf(path, len, "%s", e) > 0;
    if (!home) return 0;
    snprintf(path, len, "%s/.kite", home);
    plat_mkdir(path);
    return snprintf(path, len, "%s/.kite/cuda_field.txt", home) > 0;
}
static int field_of(const char *s) { return !strcmp(s, "tp3") ? 3 : !strcmp(s, "tp"); }
// 1 two primes, 3 three, 0 Goldilocks, -1 absent. *settled: the choice was made by timing several
// tests at once (field_settle), not one.
static int cache_lookup(const char *key, int *settled) {
    char path[512], line[512], k[400], v[16];
    *settled = 0;
    if (!cache_path(path, sizeof path)) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int r = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "%399s %15s", k, v) == 2 && !strcmp(k, key)) {
            r = field_of(v);
            *settled = strstr(line, " tests-at-once") != NULL;
        }
    fclose(f);
    return r;
}
static void cache_store(const char *key, int tp, double us_tp, double us_gold, double us_tp3) {
    char path[512];
    if (!cache_path(path, sizeof path)) return;
    FILE *f = fopen(path, "a");  // one short line per append, so concurrent writers interleave whole lines
    if (!f) return;
    fprintf(f, "%s %s %.2f %.2f %.2f\n", key, tp == 3 ? "tp3" : tp ? "tp" : "gold", us_tp, us_gold, us_tp3);
    fclose(f);
}

extern "C" const char *kite_cuda_device_name(void);
static const char *device_name(void) {
    const char *s = kite_cuda_device_name();
    return s ? s : "unknown";
}

// Whether three primes are worth timing against two: only where they take at most 0.92 of
// the residues. On an RTX 5070 they gained 18 to 31% at 0.75 of them and 6% at 0.90, and lost 5
// to 7% at 0.94.
static int three_worth(const cuda_state *two, const cuda_state *three) {
    return three->tp == 3 && 3.0 * ((uint64_t)three->radix << three->logm) <
                                 0.92 * 2.0 * ((uint64_t)two->radix << two->logm);
}

// Set while kite_cuda_best_tests times one field against another: 1 or 3 makes every new context
// use it; -1 otherwise.
static int field_force = -1;
// Set while kite_cuda_best_tests measures a size again: a field already settled has its rival back.
static bool measuring_again = false;

// The field kite_ctx_new uses for ctx's k and n: 1 two primes, 3 three, 0 Goldilocks, or -1 when it has
// yet to be measured on this GPU, key being what to cache the choice under. KITE_CUDA_FIELD=tp,
// tp3 or gold forces one. *rival: the field several tests at once have yet to be timed against it
// in, or -1. No GPU time.
static int field_choice(const kite_ctx *ctx, char *key, size_t len, int *rival) {
    *rival = -1;
    if (field_force >= 0) return field_force;
    const char *fe = getenv("KITE_CUDA_FIELD");
    if (fe && (!strcmp(fe, "gold") || !strcmp(fe, "tp") || !strcmp(fe, "tp3"))) return field_of(fe);
    cuda_state ts, gs, t3;  // the candidates' sizes, for the cache key
    memset(&ts, 0, sizeof ts);
    memset(&gs, 0, sizeof gs);
    choose_size(ctx, &ts, 1, 0);
    if (!ts.tp) return 0;  // too long for two primes
    memset(&t3, 0, sizeof t3);
    choose_size(ctx, &gs, 0, 0);
    choose_size(ctx, &t3, 3, 0);
    int w3 = three_worth(&ts, &t3);
    // kite's version in the key, so a release with different kernels measures again
    snprintf(key, len, "kite-%s|%s|tp:%u*2^%u|gold:%u*2^%u|tp3:%u*2^%u", KITE_VERSION, device_name(),
             ts.radix, ts.logm, gs.radix, gs.logm, w3 ? t3.radix : 0, w3 ? t3.logm : 0);
    for (char *c = key; *c; c++)
        if (*c == ' ') *c = '_';
    int settled, f = cache_lookup(key, &settled);
    if (w3 && f > 0 && (!settled || measuring_again)) *rival = f == 3 ? 1 : 3;
    return f;
}

// Field: both are timed once per GPU and pair of transform lengths, which differ because two
// primes allow about 2 fewer bits per digit: which wins depends on the size and the card (RTX
// 5070: two primes at 1M, 2M, 3.5M, 4.5M, 10M, Goldilocks at 3M, 6M, 8M). The timing is only
// right on a GPU with nothing else running, which kite-prst's host sees to (kite_gpu_tests_known).
#define FIELD_WARM_SECS 1.0
#define FIELD_SECS 0.5
static int cuda_init(kite_ctx *ctx) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return -1;
    ctx->num_doubles = 1;
    cuda_state *a = (cuda_state *)calloc(1, sizeof *a);
    if (!a) return -1;
    ctx->bk = a;
    char key[400];
    int rival, choice = field_choice(ctx, key, sizeof key, &rival);
    if (ctx->variant) {
        // A run checking another (kite_opts.variant): odd variants take the other field where
        // both fit, and every two steps a bit off the digit size, so variant v and v + 1 never
        // share their arithmetic. Where only Goldilocks fits, each variant is its own digit size.
        // Untimed: when the usual field is not yet measured, it is taken as two primes, which
        // setup tries first. The cost is a slower transform for the length of the check.
        cuda_state ts;
        memset(&ts, 0, sizeof ts);
        choose_size(ctx, &ts, 1, 0);
        uint32_t v = ctx->variant;
        if (!ts.tp) return state_reuse(ctx, 0, v);
        int usual = choice >= 0 ? choice : 1;
        return state_reuse(ctx, (v & 1) ? !usual : usual, v >> 1);
    }
    if (choice >= 0) return state_reuse(ctx, choice, 0);
    if (setup(ctx, a, 1, 0)) return -1;
    double us = time_squarings(ctx);  // a first reading, to size the timings
    // The candidates: two primes, Goldilocks, and three primes where they are worth timing
    cuda_state *cand[3] = {a, NULL, NULL}, t3;
    int nc = 1, field[3] = {1, 0, 3};
    memset(&t3, 0, sizeof t3);
    choose_size(ctx, &t3, 3, 0);
    for (int f = 1; f < (three_worth(a, &t3) ? 3 : 2); f++) {
        cuda_state *b = (cuda_state *)calloc(1, sizeof *b);
        if (!b) return -1;
        ctx->bk = b;
        if (setup(ctx, b, field[f], 0)) {
            release(b);
            free(b);
            continue;
        }
        field[nc] = field[f];
        cand[nc++] = b;
    }
    ctx->bk = a;
    if (nc == 1) return 0;
    // Warm the card for FIELD_WARM_SECS, then time each field twice for about FIELD_SECS, in
    // order and back again, keeping the faster of each. Up to 0.1.23 each had 100 squarings after
    // 30 untimed, about 5 ms at n = 2M on a cold card.
    int iters = (int)(FIELD_SECS * 1e6 / (us > 1 ? us : 1));
    if (iters < 100) iters = 100;
    time_squarings_n(ctx, 0, (int)(FIELD_WARM_SECS / FIELD_SECS * iters));
    double t[3], by[4] = {0, 0, 0, 0};  // by: indexed by field
    for (int i = 0; i < 2 * nc; i++) {
        int c = i < nc ? i : 2 * nc - 1 - i;
        ctx->bk = cand[c];
        double v = time_squarings_n(ctx, 10, iters);
        t[c] = i < nc || v < t[c] ? v : t[c];
        by[field[c]] = t[c];
    }
    int win = 0;
    for (int c = 1; c < nc; c++)
        if (t[c] < t[win]) win = c;
    cache_store(key, field[win], by[1], by[0], by[3]);
    cuda_state *keep = cand[win];
    for (int c = 0; c < nc; c++)
        if (c != win) {
            release(cand[c]);
            free(cand[c]);
        }
    ctx->bk = keep;
    return 0;
}

static void kbench(kite_ctx *ctx);
static void release(cuda_state *st) {
    if (st->prof && st->prof_n) {
        double tot = 0;
        fprintf(stderr, "kite cuda: P = %u*2^%u, b = %u, %llu squarings\n", st->radix, st->logm,
                st->b, (unsigned long long)st->prof_n);
        for (int i = 0; i < 6; i++) {
            fprintf(stderr, "  %-12s %7.1f us\n", prof_names[i], st->prof_us[i] / st->prof_n);
            tot += st->prof_us[i];
        }
        fprintf(stderr, "  %-12s %7.1f us\n", "total", tot / st->prof_n);
    }
    if (st->s) CK(cudaStreamSynchronize(st->s));  // nothing below may still be in use
    for (int i = 0; i < st->nspare; i++) pool_put(st->spare[i]);
    pool_put(st->gin);
    pool_put(st->gout);
    pool_put(st->ptab);
    pool_put(st->pone);
    pool_put(st->pexp);
    pool_put(st->r);
    pool_put(st->t2);
    pool_put(st->stw);
    pool_put(st->sitw);
    pool_put(st->rtw);
    pool_put(st->rtwi);
    pool_put(st->cout);
    pool_put(st->cout2);
    pool_put(st->ltf);
    pool_put(st->lti);
    pool_put(st->utf);
    pool_put(st->uti);
    pool_put(st->ucw);
    pool_put(st->ucwi);
    pool_put(st->wk);
    pool_put(st->wk2);
    pool_put(st->tlt);
    pool_put(st->tlti);
    pool_put(st->tut);
    pool_put(st->tuti);
    if (st->tp) tp_tw_release(st);
    pool_put(st->done);
    pool_put(st->rctr);
    pool_put(st->flags);
    pool_put(st->bcar);
    pool_put(st->err);
    if (st->nsqg || st->pgraph) {
        driver_turn turn;
        if (st->pgraph) cudaGraphExecDestroy(st->pgraph);
        for (uint32_t i = 0; i < st->nsqg; i++) cudaGraphExecDestroy(st->sqg[i].g);
    }
    pool_put(st->hbuf);
    if (st->s) stream_put(st);
    pool_trim(pool_limit());
}

// States of closed contexts, newest first. A test opens three contexts in turn with the same
// arithmetic (probe, test, proof compression), and its launch graphs only fit its own k and n.
static cuda_state *states;
static size_t state_bytes(const cuda_state *st) {  // near enough, for the limit
    return (size_t)st->P * (8 * (4 + st->nspare) + (st->tp ? 8 * tp_nq(st) : 0) +
                           (st->ptab ? (4 << POW_W) * tp_nq(st) : 0));
}
// Takes the oldest state whose turn it is out of the list: the last one past keep bytes, or NULL
static cuda_state *states_oldest(size_t keep) {
    int dev = this_dev();
    size_t sum = 0;
    cuda_state **last = NULL, *e = NULL;
    pthread_mutex_lock(&pool_lock);
    for (cuda_state **pp = &states; *pp; pp = &(*pp)->next)
        if ((*pp)->key_dev == dev) sum += state_bytes(*pp), last = pp;
    if (last && sum > keep) {
        e = *last;
        *last = e->next;
    }
    pthread_mutex_unlock(&pool_lock);
    return e;
}
static int states_drop(void) {  // for a full card: all of them, 1 if there were any
    cuda_state *e;
    int any = 0;
    for (; (e = states_oldest(0)); any = 1) {
        release(e);
        free(e);
    }
    return any;
}
static void state_keep(cuda_state *st) {
    CK(cudaStreamSynchronize(st->s));
    pthread_mutex_lock(&pool_lock);
    st->next = states;
    states = st;
    pthread_mutex_unlock(&pool_lock);
    size_t keep = pool_limit();
    for (cuda_state *e; (e = states_oldest(keep));) {
        release(e);
        free(e);
    }
}
// ctx's state for this field and digit size: one kept from a closed context, else a new one
static int state_reuse(kite_ctx *ctx, int field, uint32_t drop) {
    cuda_state *st = ST(ctx), *e;
    int dev = this_dev();
    pthread_mutex_lock(&pool_lock);
    cuda_state **pp = &states;
    while (*pp && !((*pp)->key_k == ctx->k && (*pp)->key_n == ctx->n && (*pp)->key_dev == dev &&
                    (*pp)->key_field == field && (*pp)->key_drop == drop))
        pp = &(*pp)->next;
    if ((e = *pp)) *pp = e->next;
    pthread_mutex_unlock(&pool_lock);
    if (!e) {
        if (setup(ctx, st, field, drop)) return -1;
        st->keyed = 1, st->key_k = ctx->k, st->key_n = ctx->n;
        st->key_dev = dev, st->key_field = field, st->key_drop = drop;
        return 0;
    }
    free(st);
    ctx->bk = st = e;
    st->next = NULL;
    st->pace_n = st->pace_i = 0;
    graph_setup(st);  // the sweep of tests at once changes it
    state_clear(st);
    return 0;
}
static void cuda_free(kite_ctx *ctx) {
    cuda_state *st = ST(ctx);
    if (!st) return;
    if (env_u32("KITE_CUDA_KBENCH", 0)) kbench(ctx);
    if (st->keyed && !st->prof && !ctx->suspect) {
        state_keep(st);
    } else {
        release(st);
        free(st);
    }
    ctx->bk = NULL;
}

static int cuda_num_init(kite_ctx *ctx, kite_num *x) {
    cuda_state *st = ST(ctx);
    if (st->nspare) x->g = (uint64_t *)st->spare[--st->nspare];  // last used on this same stream
    else if (gpu_alloc(&x->g, (size_t)st->P * 8) != cudaSuccess) return -1;
    CK(cudaMemsetAsync(x->g, 0, (size_t)st->P * 8, st->s));
    return 0;
}
static void cuda_num_release(kite_ctx *ctx, kite_num *x) {
    cuda_state *st = ST(ctx);
    if (x->g && st->nspare < (int)(sizeof st->spare / sizeof st->spare[0])) {
        st->spare[st->nspare++] = x->g;
    } else if (x->g) {
        CK(cudaStreamSynchronize(st->s));
        pool_put(x->g);
    }
    x->g = NULL;
}
static void cuda_copy(kite_ctx *ctx, kite_num *dst, const kite_num *src) {
    if (dst != src)
        CK(cudaMemcpyAsync(dst->g, src->g, (size_t)ST(ctx)->Lw * dig_bytes(ST(ctx)), cudaMemcpyDeviceToDevice,
                           ST(ctx)->s));
}

// ---- transforms ---------------------------------------------------------------------------------

static void launch_group(const cuda_state *st, uint64_t *x, uint32_t q, int mode, int flags) {
    uint32_t tile = 1u << (st->gG[q] + st->glogC[q]);
    k_group<<<st->P / tile, st->nt, tile * 8, st->s>>>(x, st->stw, st->sitw, st->glo[q], st->gG[q],
                                                  st->glogC[q], mode, flags, 0, st->Lw);
}
static void launch_low(const cuda_state *st, uint64_t *x, int mode, int flags) {
    if (st->low16) {
        uint32_t G = st->G0, nb = st->P >> G, nt = 1u << (G - 4);
        size_t sh = ((1u << G) + (1u << (G - 4))) * 8;
#define L1(g)                                                                                    \
    k_ntt<g, 1><<<nb, nt, sh, st->s>>>(x, st->ltf, st->lti, NULL, NULL, 0, mode, flags, st->ppinv, st->Lw)
        switch (G) {
        case 8: L1(8); break;
        case 9: L1(9); break;
        case 10: L1(10); break;
        case 11: L1(11); break;
        default: L1(12); break;
        }
#undef L1
        return;
    }
    k_group<<<st->P >> st->G0, st->nt, 8u << st->G0, st->s>>>(x, st->stw, st->sitw, 0, st->G0, 0, mode,
                                                         flags, st->pinv, st->Lw);
}

// The first kernel of a forward transform reads signed digits (F_IN), the last kernel of an
// inverse writes centred signed values (F_OUT).
static void radix_fwd(const cuda_state *st, uint64_t *x) {
    uint32_t m2 = 1u << st->logm, g = (m2 + 255) / 256;
    if (st->radix == 3) k_radix_fwd<3><<<g, 256, 0, st->s>>>(x, st->rtw, m2, st->rw, F_IN, st->Lw);
    else k_radix_fwd<5><<<g, 256, 0, st->s>>>(x, st->rtw, m2, st->rw, F_IN, st->Lw);
}
static void radix_inv(const cuda_state *st, uint64_t *x) {
    uint32_t m2 = 1u << st->logm, g = (m2 + 255) / 256;
    if (st->radix == 3) k_radix_inv<3><<<g, 256, 0, st->s>>>(x, st->rtwi, m2, st->rwi, F_OUT);
    else k_radix_inv<5><<<g, 256, 0, st->s>>>(x, st->rtwi, m2, st->rwi, F_OUT);
}

// the top group with k_ntt (up16): 16 columns per block, 8 for 512-point columns
template <int G>
static void up_launch(const cuda_state *st, uint64_t *x, int mode, int flags, int prepare) {
    constexpr int C = G <= 8 ? 16 : 8, N = 1 << G;
    uint32_t S = 1u << st->G0;
    size_t sh = (size_t)(N * C + N * C / 16) * 8;
    if (prepare) {
        CK(cudaFuncSetAttribute(k_ntt<G, C>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh));
        return;
    }
    k_ntt<G, C><<<st->radix * (S / C), (N / 16) * C, sh, st->s>>>(x, st->utf, st->uti, st->ucw,
                                                             st->ucwi, S, mode, flags, 0, st->Lw);
}
static void launch_up(const cuda_state *st, uint64_t *x, int mode, int flags, int prepare) {
    switch (st->logm - st->G0) {
    case 4: up_launch<4>(st, x, mode, flags, prepare); break;
    case 5: up_launch<5>(st, x, mode, flags, prepare); break;
    case 6: up_launch<6>(st, x, mode, flags, prepare); break;
    case 7: up_launch<7>(st, x, mode, flags, prepare); break;
    case 8: up_launch<8>(st, x, mode, flags, prepare); break;
    default: up_launch<9>(st, x, mode, flags, prepare); break;
    }
}

// Power-of-2 part of the forward transform: strided groups, top first. in: flag for its first
// kernel. The low group runs separately (alone, or fused with the square).
static void fwd_groups(const cuda_state *st, uint64_t *x, int in) {
    if (st->up16) return launch_up(st, x, 0, in);
    for (int q = (int)st->ngr - 1; q >= 0; q--) launch_group(st, x, q, 0, q == (int)st->ngr - 1 ? in : 0);
}
static void inv_groups(const cuda_state *st, uint64_t *x, int out) {
    if (st->up16) return launch_up(st, x, 1, out);
    for (uint32_t q = 0; q < st->ngr; q++) launch_group(st, x, q, 1, q + 1 == st->ngr ? out : 0);
}

// signed digits -> transform; transform -> centred signed coefficients
static void forward(const cuda_state *st, uint64_t *x) {
    int in = F_IN;
    if (st->radix > 1) {
        radix_fwd(st, x);
        in = 0;
    }
    fwd_groups(st, x, in);
    launch_low(st, x, 0, st->ngr ? 0 : in);
}
static void inverse(const cuda_state *st, uint64_t *x) {
    int out = st->radix > 1 ? 0 : F_OUT;
    launch_low(st, x, 1, st->ngr ? 0 : out);
    inv_groups(st, x, out);
    if (st->radix > 1) radix_inv(st, x);
}

// Full carry of buf's digits, then fold 2.
static void carry_fold2(kite_ctx *ctx, uint64_t *buf) {
    const cuda_state *st = ST(ctx);
    k_carry1<<<st->nchw / CARRY_T, CARRY_NT, 0, st->s>>>(buf, st->cout, st->b);
    k_carry2_fold2<<<(st->nchw + 255) / 256, 256, 0, st->s>>>(buf, st->cout, st->Lw, st->M, st->b, st->d,
                                                   ctx->n, (int64_t)ctx->k, st->err, st->done);
}

#define PACE 32
static void pace(cuda_state *st) {
    if (st->graph) driver_yield();  // without graphs too little is queued to wait on
    if (++st->pace_n % PACE) return;
    CK(cudaEventRecord(st->pace_ev[st->pace_i], st->s));
    st->pace_i ^= 1;
    if (st->pace_n > PACE) CK(cudaEventSynchronize(st->pace_ev[st->pace_i]));  // sleeps
}

template <int NP>
static void launch_reduce(kite_ctx *ctx, cuda_state *st, uint64_t *z, uint32_t nb) {
    if (st->tp == 3)
        k_reduce3<<<nb, RED_N, 0, st->s>>>(st->wk, st->P, st->M, st->d, (int64_t)ctx->k, st->b, st->r,
                                           st->Lw, ctx->n, st->bcar, st->flags, st->rctr, st->err);
    else if (st->tp)
        k_reduce<true, NP><<<nb, RED_N, 0, st->s>>>(
            st->wk, NULL, st->P, st->M, st->d, (int64_t)ctx->k, st->b, st->r, st->Lw, ctx->n,
            st->crt_inv, st->crt_invs, st->bcar, st->flags, st->rctr, st->err);
    else
        k_reduce<false, NP><<<nb, RED_N, 0, st->s>>>(NULL, z, st->P, st->M, st->d,
                                                     (int64_t)ctx->k, st->b, st->r, st->Lw, ctx->n,
                                                     0, 0, st->bcar, st->flags, st->rctr, st->err);
}

// The product is in st->wk (two primes, residues) or x->g (Goldilocks, centred coefficients):
// one k_reduce writes the reduced digits to st->r, which then becomes x->g.
static void reduce_product(kite_ctx *ctx, kite_num *x) {
    cuda_state *st = ST(ctx);
    uint64_t *z = (uint64_t *)x->g;
    uint32_t nb = st->nchw / CARRY_T;
    switch (st->np) {
    case 3: launch_reduce<3>(ctx, st, z, nb); break;
    case 4: launch_reduce<4>(ctx, st, z, nb); break;
    case 5: launch_reduce<5>(ctx, st, z, nb); break;
    default: launch_reduce<6>(ctx, st, z, nb); break;
    }
    x->g = st->r;  // swap the result in; the old buffer becomes scratch
    st->r = z;
}

// ---- two-prime transform -------------------------------------------------------------------------

// the roots without the third prime's scale, so two-prime launches carry no more than they need
static tp_pow2<2> tp_two(const tp_pow2<3> &T) { return {T.rl, T.k, T.nhi, {T.one[0], T.one[1]}}; }

// R > 1: the top group with the radix-R stage fused in (k_tp), one block for each C columns of
// all R slices
template <int G, int C, int R = 1>
static void tp_go(const cuda_state *st, uint32_t *w, const void *dig, int mode) {
    constexpr int N = 1 << G;
    uint32_t S = 1u << st->G0;
    size_t sh = (size_t)R * tp_words<C>(N * C) * 4;
    dim3 grid(C > 1 ? (R > 1 ? 1 : st->radix) * (S / C) : st->P / N, tp_nq(st));
    const uint2 *tf = C > 1 ? st->tut : st->tlt, *ti = C > 1 ? st->tuti : st->tlti;
    uint32_t tl = C > 1 ? st->tl_up : st->tl_lo;
    if (st->tp == 3)
        k_tp<G, C, R, 3, int64_t><<<grid, (N / 16) * C * R, sh, st->s>>>(
            w, (const int64_t *)dig, st->P, tf, ti, tl, st->tcw, st->tcwi, S, mode, st->Lw, st->trt,
            st->trti);
    else
        k_tp<G, C, R, 2, tdig_t><<<grid, (N / 16) * C * R, sh, st->s>>>(
            w, (const tdig_t *)dig, st->P, tf, ti, tl, tp_two(st->tcw), tp_two(st->tcwi), S, mode,
            st->Lw, tp_two(st->trt), tp_two(st->trti));
}
// the top group, with the radix stage fused in where st->tfuse says so
template <int G, int C>
static void tp_go_top(const cuda_state *st, uint32_t *w, const void *dig, int mode) {
    if constexpr ((1 << G) * C * 5 * 17 / 16 * 4 <= 48 * 1024) {
        if (st->tfuse == 5) return tp_go<G, C, 5>(st, w, dig, mode);
    }
    if constexpr ((1 << G) * C * 3 * 17 / 16 * 4 <= 48 * 1024) {
        if (st->tfuse == 3) return tp_go<G, C, 3>(st, w, dig, mode);
    }
    tp_go<G, C>(st, w, dig, mode);
}
static void tp_low(const cuda_state *st, uint32_t *w, int mode) {
    switch (st->G0) {
    case 8: tp_go<8, 1>(st, w, NULL, mode); break;
    case 9: tp_go<9, 1>(st, w, NULL, mode); break;
    case 10: tp_go<10, 1>(st, w, NULL, mode); break;
    case 11: tp_go<11, 1>(st, w, NULL, mode); break;
    default: tp_go<12, 1>(st, w, NULL, mode); break;
    }
}
// top group: 32 columns per block (128-byte rows), 16 for 512-point columns
static void tp_top(const cuda_state *st, uint32_t *w, const void *dig, int mode) {
    switch (st->logm - st->G0) {
    case 4: tp_go_top<4, 32>(st, w, dig, mode); break;
    case 5: tp_go_top<5, 32>(st, w, dig, mode); break;
    case 6: tp_go_top<6, 32>(st, w, dig, mode); break;
    case 7: tp_go_top<7, 32>(st, w, dig, mode); break;
    case 8: tp_go_top<8, 32>(st, w, dig, mode); break;
    default: tp_go_top<9, 16>(st, w, dig, mode); break;
    }
}
static void tp_radix_fwd(const cuda_state *st, uint32_t *w, const void *dig) {
    uint32_t m2 = 1u << st->logm;
    dim3 g((m2 + 255) / 256, tp_nq(st));
#define RF(R, NQ, D, rt) \
    k_tp_radix_fwd<R, NQ><<<g, 256, 0, st->s>>>(w, (const D *)dig, st->P, m2, rt, st->Lw)
    if (st->tp == 3) {
        if (st->radix == 3) RF(3, 3, int64_t, st->trt);
        else RF(5, 3, int64_t, st->trt);
    } else if (st->radix == 3) RF(3, 2, tdig_t, tp_two(st->trt));
    else RF(5, 2, tdig_t, tp_two(st->trt));
#undef RF
}
static void tp_radix_inv(const cuda_state *st, uint32_t *w) {
    uint32_t m2 = 1u << st->logm;
    dim3 g((m2 + 255) / 256, tp_nq(st));
#define RI(R, NQ, rt) k_tp_radix_inv<R, NQ><<<g, 256, 0, st->s>>>(w, st->P, m2, rt)
    if (st->tp == 3) {
        if (st->radix == 3) RI(3, 3, st->trti);
        else RI(5, 3, st->trti);
    } else if (st->radix == 3) RI(3, 2, tp_two(st->trti));
    else RI(5, 2, tp_two(st->trti));
#undef RI
}
// digits -> residues in w, all but the low group (which the caller runs, alone or fused)
static void tp_forward_top(const cuda_state *st, uint32_t *w, const void *dig) {
    if (st->radix > 1 && !st->tfuse) {
        tp_radix_fwd(st, w, dig);
        dig = NULL;
    }
    tp_top(st, w, dig, 0);
}
static void tp_inverse_top(const cuda_state *st, uint32_t *w) {
    tp_top(st, w, NULL, 1);
    if (st->radix > 1 && !st->tfuse) tp_radix_inv(st, w);
}
static void tp_square(kite_ctx *ctx, kite_num *x) {
    cuda_state *st = ST(ctx);
    tp_forward_top(st, st->wk, (const tdig_t *)x->g);
    tp_low(st, st->wk, 2);
    tp_inverse_top(st, st->wk);
    reduce_product(ctx, x);
}
static void tp_mul(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    cuda_state *st = ST(ctx);
    tp_forward_top(st, st->wk2, (const tdig_t *)y->g);
    tp_low(st, st->wk2, 0);
    tp_forward_top(st, st->wk, (const tdig_t *)x->g);
    tp_low(st, st->wk, 0);
    if (st->tp == 3) k_tp_pmul<3><<<dim3((st->P + 255) / 256, 3), 256, 0, st->s>>>(st->wk, st->wk2, st->P);
    else k_tp_pmul<2><<<dim3((st->P + 255) / 256, 2), 256, 0, st->s>>>(st->wk, st->wk2, st->P);
    tp_low(st, st->wk, 1);
    tp_inverse_top(st, st->wk);
    reduce_product(ctx, x);
}

// Squarings as CUDA Graphs (square_graph) by default where kernel launches go through the Windows
// display driver: a Windows build, or Linux under WSL2, which reaches the GPU through /dev/dxg.
// RTX 4060 Laptop, kite-prst -gpu-tests at the count picked, graphs off to on: native Windows
// 20.4k to 60.7k squarings a second at n = 1M, 17.3k to 30.8k at 1.93M; WSL2 42.7k to 68.1k and
// 27.0k to 34.2k (3C-714, 2026-12-17). Native Linux keeps them off: 0.7 to 5% slower on the RTX
// 5070. KITE_CUDA_GRAPH=0 or 1 overrides. This is only the default: kite_cuda_best_tests times
// both ways per GPU and transform, and graph_mode uses what it chose.
// Where graphs are on by default, each graph holds 32 squarings (KITE_CUDA_GRAPH_N overrides):
// 4060 Laptop, native Windows, n = 1M, 59.8k to 72.8k squarings a second at the count picked;
// level at 1.93M and on WSL2 (3C-714, 2026-12-18). Elsewhere 1; on the 5070 32 is level with 1.
static uint32_t graph_default(void) {
#ifdef _WIN32
    return 1;
#else
    return access("/dev/dxg", F_OK) == 0;
#endif
}

// Set while kite_cuda_best_tests times one mode against the other: 0 or 1 makes every new context
// use it; -1 otherwise.
static int graph_force = -1;
static int graph_lookup(const cuda_state *st);

// Whether st squares through graphs: KITE_CUDA_GRAPH=0 or 1 if set, else what the tests-at-once
// measurement chose for this GPU and transform (kite_cuda_best_tests), else graph_default.
static int graph_mode(const cuda_state *st) {
    const char *e = getenv("KITE_CUDA_GRAPH");
    if (e && *e) return atoi(e) != 0;
    if (graph_force >= 0) return graph_force;
    int g = graph_lookup(st);
    return g >= 0 ? g : (int)graph_default();
}

// One squaring's kernels on st->s, swapping x->g and st->r.
static void square_launch(kite_ctx *ctx, kite_num *x) {
    cuda_state *st = ST(ctx);
    if (st->tp) return tp_square(ctx, x);
    uint64_t *z = (uint64_t *)x->g;
    int in = F_IN, out = F_OUT;
    prof_mark(st, 0);
    if (st->radix > 1) {
        radix_fwd(st, z);
        in = out = 0;
    }
    prof_mark(st, 1);
    fwd_groups(st, z, in);
    prof_mark(st, 2);
    launch_low(st, z, 2, st->ngr ? 0 : in | out);
    prof_mark(st, 3);
    inv_groups(st, z, out);
    prof_mark(st, 4);
    if (st->radix > 1) radix_inv(st, z);
    prof_mark(st, 5);
    reduce_product(ctx, x);
    prof_mark(st, 6);
    if (st->prof) {
        cudaEventSynchronize(st->ev[6]);
        for (int i = 0; i < 6; i++) {
            float ms;
            cudaEventElapsedTime(&ms, st->ev[i], st->ev[i + 1]);
            st->prof_us[i] += ms * 1000;
        }
        st->prof_n++;
    }
}

// A squaring as one graph launch instead of its 4 to 7 kernel launches (see graph_default). Each
// launch costs the host about 1.2 us on native Linux (RTX 5070, cuda-todo 1.2) but 4 to 6 us under
// WSL2, where launches go through the Windows display driver: 3C-714's RTX 4060 Laptop ran 2.5x
// the tests an hour with graphs at n = 1M. Every kernel argument is fixed for the context except
// the two digit buffers, so a graph is captured for each (x->g, r) pair the first time it comes up,
// and replayed after. The capture is thread-local, so another thread's setup or cudaFree does not
// invalidate it.
// n squarings in one graph; each swaps x->g and r, so an odd n leaves them swapped.
static void square_graph(kite_ctx *ctx, kite_num *x, uint32_t n) {
    cuda_state *st = ST(ctx);
    const void *in = x->g, *out = st->r;
    for (uint32_t i = 0; i < st->nsqg; i++)
        if (st->sqg[i].in == in && st->sqg[i].out == out && st->sqg[i].n == n) {
            CK(cudaGraphLaunch(st->sqg[i].g, st->s));
            if (n & 1) {
                x->g = st->r;
                st->r = (uint64_t *)in;
            }
            return;
        }
    if (st->nsqg + (n == 1) >= sizeof st->sqg / sizeof st->sqg[0]) {  // one place is kept for n > 1
        for (uint32_t j = 0; j < n; j++) square_launch(ctx, x);
        return;
    }
    cudaGraph_t g;
    cudaGraphExec_t e;
    CK(cudaStreamBeginCapture(st->s, cudaStreamCaptureModeThreadLocal));
    for (uint32_t j = 0; j < n; j++) square_launch(ctx, x);  // recorded, not run; swaps as the graph will
    CK(cudaStreamEndCapture(st->s, &g));
    {
        driver_turn turn;
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
    }
    st->sqg[st->nsqg].in = in;
    st->sqg[st->nsqg].out = out;
    st->sqg[st->nsqg].n = n;
    st->sqg[st->nsqg++].g = e;
    CK(cudaGraphLaunch(e, st->s));
}

static void cuda_square(kite_ctx *ctx, kite_num *x) {
    cuda_state *st = ST(ctx);
    if (st->graph && !st->prof) square_graph(ctx, x, 1);
    else square_launch(ctx, x);
    pace(st);
}

// count squarings, graph_n to a graph where graphs are on (KITE_CUDA_GRAPH_N), the rest singly.
// The graphs run on a pair of buffers of their own, the digits copied in before and out after. A
// graph fits one pair of buffers, and a test's multiplications keep moving its numbers between
// buffers: with a graph for each pair, real tests filled sqg and went back to launching every kernel,
// a quarter of the speed on a rented RTX 5090 (193k squarings a second against 746k).
static void cuda_square_n(kite_ctx *ctx, kite_num *x, uint64_t count) {
    cuda_state *st = ST(ctx);
    uint32_t B = st->graph && !st->prof ? st->graph_n & ~1u : 0;  // even: the digits end where they began
    if (B && count >= B) {
        size_t bytes = (size_t)st->Lw * dig_bytes(st);
        if (!st->gin) CK(gpu_alloc(&st->gin, (size_t)st->P * 8));
        if (!st->gout) CK(gpu_alloc(&st->gout, (size_t)st->P * 8));
        kite_num t;
        memset(&t, 0, sizeof t);
        t.g = st->gin;
        uint64_t *own = st->r;
        st->r = st->gout;
        CK(cudaMemcpyAsync(t.g, x->g, bytes, cudaMemcpyDeviceToDevice, st->s));
        for (; count >= B; count -= B) {
            square_graph(ctx, &t, B);
            pace(st);
        }
        CK(cudaMemcpyAsync(x->g, t.g, bytes, cudaMemcpyDeviceToDevice, st->s));
        st->r = own;
    }
    for (; count; count--) cuda_square(ctx, x);
}

static void cuda_mul(kite_ctx *ctx, kite_num *x, const kite_num *y) {
    cuda_state *st = ST(ctx);
    if (x == y) {
        cuda_square(ctx, x);
        return;
    }
    if (st->tp) {
        tp_mul(ctx, x, y);
        return pace(st);
    }
    CK(cudaMemcpyAsync(st->t2, y->g, (size_t)st->P * 8, cudaMemcpyDeviceToDevice, st->s));
    forward(st, st->t2);
    forward(st, (uint64_t *)x->g);
    k_pmul<<<(st->P + 255) / 256, 256, 0, st->s>>>((uint64_t *)x->g, st->t2, st->P, st->ppinv);
    inverse(st, (uint64_t *)x->g);
    reduce_product(ctx, x);
    pace(st);
}

// ---- powers -------------------------------------------------------------------------------------

static void tp_transform(const cuda_state *st, uint32_t *w, const kite_num *x) {
    tp_forward_top(st, w, (const tdig_t *)x->g);
    tp_low(st, w, 0);
}
static void tp_finish_mul(kite_ctx *ctx, kite_num *x) {  // x from the product of transforms in wk
    cuda_state *st = ST(ctx);
    tp_low(st, st->wk, 1);
    tp_inverse_top(st, st->wk);
    reduce_product(ctx, x);
}
// t = t^pexp, the same launches whatever the exponent: a table of t^0..t^7, then three squarings
// and a product for every three bits
static void pow_launch(kite_ctx *ctx, kite_num *t) {
    cuda_state *st = ST(ctx);
    size_t entry = (size_t)tp_nq(st) * st->P;
    dim3 grid((st->P + 255) / 256, tp_nq(st));
    tp_transform(st, st->ptab + entry, t);
    for (int i = 2; i < 1 << POW_W; i++) {
        tp_transform(st, st->wk, t);
        if (st->tp == 3) k_tp_pmul<3><<<grid, 256, 0, st->s>>>(st->wk, st->ptab + entry, st->P);
        else k_tp_pmul<2><<<grid, 256, 0, st->s>>>(st->wk, st->ptab + entry, st->P);
        tp_finish_mul(ctx, t);
        tp_transform(st, st->ptab + i * entry, t);
    }
    CK(cudaMemcpyAsync(t->g, st->pone, (size_t)st->Lw * dig_bytes(st), cudaMemcpyDeviceToDevice, st->s));
    for (int shift = POW_BITS - POW_W; shift >= 0; shift -= POW_W) {
        if (shift < POW_BITS - POW_W)
            for (int i = 0; i < POW_W; i++) tp_square(ctx, t);
        tp_transform(st, st->wk, t);
        if (st->tp == 3) k_tp_pmul_pick<3><<<grid, 256, 0, st->s>>>(st->wk, st->ptab, st->pexp, shift, st->P);
        else k_tp_pmul_pick<2><<<grid, 256, 0, st->s>>>(st->wk, st->ptab, st->pexp, shift, st->P);
        tp_finish_mul(ctx, t);
    }
}
static int pow_setup(kite_ctx *ctx) {
    cuda_state *st = ST(ctx);
    size_t entry = (size_t)tp_nq(st) * st->P;
    if (!st->gin && gpu_alloc(&st->gin, (size_t)st->P * 8) != cudaSuccess) return -1;
    if (!st->gout && gpu_alloc(&st->gout, (size_t)st->P * 8) != cudaSuccess) return -1;
    if (!st->pexp && gpu_alloc(&st->pexp, 16) != cudaSuccess) return -1;
    if (!st->pone && gpu_alloc(&st->pone, (size_t)st->P * 8) != cudaSuccess) return -1;
    if (gpu_alloc(&st->ptab, (entry * 4) << POW_W) != cudaSuccess) return -1;
    kite_num one;
    memset(&one, 0, sizeof one);
    one.g = st->pone;
    CK(cudaMemsetAsync(st->pone, 0, (size_t)st->P * 8, st->s));
    kite_set_u64(ctx, &one, 1);
    st->pone = (uint64_t *)one.g;
    tp_transform(st, st->ptab, &one);
    return 0;
}
// x = y^(hi*2^64 + lo), as one graph where graphs are on. A proof takes about 500 powers, some 50,000
// operations: launched one kernel at a time they wait behind the graphs of the other tests, and took
// 8 to 14 s of a 24 to 29 s test at n = 600k on RTX 5090s. The table saves about a seventh of the work.
static int cuda_pow(kite_ctx *ctx, kite_num *x, const kite_num *y, uint64_t hi, uint64_t lo) {
    cuda_state *st = ST(ctx);
    if (!st->tp || st->prof || hi >> (POW_BITS - 64)) return -1;
    if (!st->ptab && pow_setup(ctx)) return -1;
    size_t bytes = (size_t)st->Lw * dig_bytes(st);
    kite_num t;
    memset(&t, 0, sizeof t);
    t.g = st->gin;
    uint64_t *own = st->r;
    st->r = st->gout;
    CK(cudaMemcpyAsync(t.g, y->g, bytes, cudaMemcpyDeviceToDevice, st->s));
    k_pow_exponent<<<1, 1, 0, st->s>>>(st->pexp, hi, lo);
    if (!st->graph) {
        pow_launch(ctx, &t);
    } else {
        if (!st->pgraph) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st->s, cudaStreamCaptureModeThreadLocal));
            pow_launch(ctx, &t);
            CK(cudaStreamEndCapture(st->s, &g));
            driver_turn turn;
            CK(cudaGraphInstantiate(&st->pgraph, g, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(st->pgraph, st->s));
        t.g = st->gout;  // where an odd number of products leaves it
    }
    CK(cudaMemcpyAsync(x->g, t.g, bytes, cudaMemcpyDeviceToDevice, st->s));
    st->r = own;
    // a power is about 90 squarings: without graphs, wait as often as they would
    for (int i = 0; i < (st->graph ? 1 : PACE); i++) pace(st);
    return 0;
}

// digit-wise ops end with a carry and fold 2 (no product, so no fold 1)
static void cuda_mul_small(kite_ctx *ctx, kite_num *x, int64_t m) {
    cuda_state *st = ST(ctx);
    uint32_t g = (st->Lw + 255) / 256;
    if (st->tp != 1) {
        k_scale<<<g, 256, 0, st->s>>>((uint64_t *)x->g, (uint64_t *)x->g, st->Ly, st->Lw, m);
        return carry_fold2(ctx, (uint64_t *)x->g);
    }
    k_scale<<<g, 256, 0, st->s>>>((const tdig_t *)x->g, st->t2, st->Ly, st->Lw, m);
    carry_fold2(ctx, st->t2);
    k_narrow<<<g, 256, 0, st->s>>>(st->t2, (tdig_t *)x->g, st->Lw);
}
static void addsub(kite_ctx *ctx, kite_num *x, const kite_num *y, int sub) {
    cuda_state *st = ST(ctx);
    uint32_t g = (st->Lw + 255) / 256;
    if (st->tp != 1) {
        k_addsub<<<g, 256, 0, st->s>>>((const uint64_t *)x->g, (const uint64_t *)y->g, (uint64_t *)x->g,
                                       st->Ly, st->Lw, sub);
        return carry_fold2(ctx, (uint64_t *)x->g);
    }
    k_addsub<<<g, 256, 0, st->s>>>((const tdig_t *)x->g, (const tdig_t *)y->g, st->t2, st->Ly, st->Lw, sub);
    carry_fold2(ctx, st->t2);
    k_narrow<<<g, 256, 0, st->s>>>(st->t2, (tdig_t *)x->g, st->Lw);
}
static void cuda_add(kite_ctx *ctx, kite_num *x, const kite_num *y) { addsub(ctx, x, y, 0); }
static void cuda_sub(kite_ctx *ctx, kite_num *x, const kite_num *y) { addsub(ctx, x, y, 1); }

// KITE_CUDA_KBENCH=1: time each kernel alone, 200 launches back to back (tuning only)
static void kbench(kite_ctx *ctx) {
    cuda_state *st = ST(ctx);
    uint64_t *x;
    CK(gpu_alloc(&x, (size_t)st->P * 8));
    CK(cudaMemsetAsync(x, 0, (size_t)st->P * 8, st->s));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
#define KB(name, call)                                                                          \
    do {                                                                                     \
        for (int i_ = 0; i_ < 20; i_++) call;                                               \
        cudaEventRecord(a, st->s);                                                           \
        for (int i_ = 0; i_ < 200; i_++) call;                                              \
        cudaEventRecord(b, st->s);                                                           \
        cudaEventSynchronize(b);                                                             \
        float ms_;                                                                           \
        cudaEventElapsedTime(&ms_, a, b);                                                    \
        fprintf(stderr, "  %-14s %7.2f us\n", name, ms_ * 1000 / 200);                       \
    } while (0)
    fprintf(stderr, "kite cuda kernels: %s, P = %u*2^%u, b = %u, G0 = %u, groups %u\n",
            st->tp == 3 ? "three primes" : st->tp ? "two primes" : "Goldilocks", st->radix, st->logm, st->b, st->G0, st->ngr);
    if (st->tp) {
        CK(cudaMemsetAsync(st->wk, 0, (size_t)tp_nq(st) * st->P * 4, st->s));
        if (st->radix > 1 && !st->tfuse) KB("radix fwd", tp_radix_fwd(st, st->wk, (const tdig_t *)x));
        KB(st->tfuse ? "radix+top fwd" : "top fwd",
           tp_top(st, st->wk, st->radix > 1 && !st->tfuse ? NULL : (const tdig_t *)x, 0));
        KB("low fused", tp_low(st, st->wk, 2));
        KB(st->tfuse ? "top+radix inv" : "top inv", tp_top(st, st->wk, NULL, 1));
        if (st->radix > 1 && !st->tfuse) KB("radix inv", tp_radix_inv(st, st->wk));
    } else {
        if (st->radix > 1) KB("radix fwd", radix_fwd(st, x));
        KB("groups fwd", fwd_groups(st, x, 0));
        KB("low fused", launch_low(st, x, 2, 0));
        KB("groups inv", inv_groups(st, x, 0));
        if (st->radix > 1) KB("radix inv", radix_inv(st, x));
    }
    {
        kite_num t;
        memset(&t, 0, sizeof t);
        t.g = x;
        CK(cudaMemsetAsync(x, 0, (size_t)st->P * 8, st->s));
        KB("reduce", reduce_product(ctx, &t));
        x = (uint64_t *)t.g;
    }
    kite_num t;
    memset(&t, 0, sizeof t);
    t.g = x;
    CK(cudaMemsetAsync(x, 0, (size_t)st->P * 8, st->s));
    KB("square", cuda_square(ctx, &t));
    pool_put(t.g);
    CK(cudaMemsetAsync(st->err, 0, sizeof(int), st->s));
#undef KB
}

// ---- host conversions ---------------------------------------------------------------------------

static void check_err(cuda_state *st) {
    int e = 0;
    CK(cudaMemcpyAsync(&e, st->err, sizeof e, cudaMemcpyDeviceToHost, st->s));
    CK(cudaStreamSynchronize(st->s));
    if (e) {
        fprintf(stderr, "kite cuda: internal bound check failed (flags %d); values may be wrong\n", e);
        CK(cudaMemsetAsync(st->err, 0, sizeof(int), st->s));
    }
}

// sum of the positive (sign > 0) or negated negative digits, digit i at bit i*b, into a (na
// limbs): one pass with a 128-bit window, as the digits come in bit order
static void digit_part(const uint64_t *dig, uint32_t Ly, uint32_t b, int sign, uint64_t *a,
                       size_t na) {
    uint64_t lo = 0, hi = 0;  // the window, lo first
    uint64_t base = 0;        // bit position of lo's bit 0
    size_t li = 0;
    for (uint32_t i = 0; i < Ly; i++) {
        uint64_t pos = (uint64_t)i * b;
        while (pos - base >= 64 && li < na) {
            a[li++] = lo;
            lo = hi;
            hi = 0;
            base += 64;
        }
        int64_t d = (int64_t)dig[i];
        if (sign < 0) d = -d;
        if (d > 0) {  // add d * 2^s, s < 64 (na is sized for the value)
            uint32_t s = (uint32_t)(pos - base);
            uint64_t dl = (uint64_t)d << s, dh = s ? (uint64_t)d >> (64 - s) : 0;
            lo += dl;
            hi += dh + (lo < dl);
        }
    }
    while (li < na) {
        a[li++] = lo;
        lo = hi;
        hi = 0;
    }
}

// GPU digits -> V in [0, N) (ctx->nlimbs limbs)
static void cuda_get_value(kite_ctx *ctx, const kite_num *x, uint64_t *v) {
    cuda_state *st = ST(ctx);
    CK(cudaMemcpyAsync(st->hbuf, x->g, (size_t)st->Ly * dig_bytes(st), cudaMemcpyDeviceToHost, st->s));
    check_err(st);  // synchronises the stream
    if (st->tp == 1)  // widen in place, from the top down so nothing is overwritten before it is read
        for (uint32_t i = st->Ly; i-- > 0;) st->hbuf[i] = (uint64_t)(int64_t)((const tdig_t *)st->hbuf)[i];
    size_t na = ((size_t)st->Ly * st->b + 64) / 64 + 2;
    uint64_t *p = (uint64_t *)calloc(na, 8), *m = (uint64_t *)calloc(na, 8);
    digit_part(st->hbuf, st->Ly, st->b, 1, p, na);
    digit_part(st->hbuf, st->Ly, st->b, -1, m, na);
    kite_reduce_mod_N(ctx, p, na);
    kite_reduce_mod_N(ctx, m, na);
    if (kite_limbs_cmp(p, m, ctx->nlimbs) < 0) {
        uint64_t c = 0;  // p += N
        for (size_t i = 0; i < ctx->nlimbs; i++) {
            uint64_t s = p[i] + ctx->Nlimbs[i];
            uint64_t c2 = s < p[i];
            p[i] = s + c;
            c = c2 + (p[i] < s);
        }
    }
    kite_limbs_sub(p, m, ctx->nlimbs);
    memcpy(v, p, ctx->nlimbs * 8);
    free(p);
    free(m);
}

// V in [0, N) -> balanced b-bit GPU digits. size_use's bound assumes |digit| <= 2^(b-1) + 2;
// unsigned digits in [0, 2^b) average 2^(b-1), so the first product after a load averaged that
// bound itself and wrapped near it (7777*2^2281113-1 on two primes, kite 0.1.31 to 0.1.33).
// V < N < 2^(Ly*b - b), so the top digit takes the last carry.
static void cuda_set_value(kite_ctx *ctx, kite_num *x, const uint64_t *v) {
    cuda_state *st = ST(ctx);
    memset(st->hbuf, 0, (size_t)st->P * 8);
    const int64_t half = (int64_t)1 << (st->b - 1);
    int64_t carry = 0;
    for (uint32_t i = 0; i < st->Ly; i++) {
        int64_t d = (int64_t)kite_limbs_get_bits(v, ctx->nlimbs, (uint64_t)i * st->b, st->b) + carry;
        carry = d >= half;
        st->hbuf[i] = (uint64_t)(carry ? d - 2 * half : d);
    }
    if (st->tp == 1)  // narrow in place, from the bottom up (b <= 28, so the digits fit)
        for (uint32_t i = 0; i < st->P; i++) ((tdig_t *)st->hbuf)[i] = (tdig_t)st->hbuf[i];
    CK(cudaMemcpyAsync(x->g, st->hbuf, (size_t)st->P * dig_bytes(st), cudaMemcpyHostToDevice, st->s));
    CK(cudaStreamSynchronize(st->s));  // hbuf is reused
}

// through V, in ctx's digit layout (the generic path; kite_get_limbs/set_limbs use the above)
static void cuda_to_digits(kite_ctx *ctx, const kite_num *x, int64_t *dig) {
    uint64_t *v = (uint64_t *)calloc(ctx->nlimbs, 8);
    cuda_get_value(ctx, x, v);
    kite_value_to_digits(ctx, v, dig);
    free(v);
}
static void cuda_from_digits(kite_ctx *ctx, kite_num *x, const int64_t *dig) {
    uint64_t *v = (uint64_t *)calloc(ctx->nlimbs, 8);
    kite_digits_to_value(ctx, dig, v);
    cuda_set_value(ctx, x, v);
    free(v);
}

extern "C" uint32_t kite_cuda_transform_len(const kite_ctx *ctx) { return ST(ctx)->P; }
// Goldilocks (tp 0) is one prime
extern "C" uint32_t kite_cuda_transform_primes(const kite_ctx *ctx) {
    return ST(ctx)->tp ? tp_nq(ST(ctx)) : 1;
}

// ---- tests per GPU ----------------------------------------------------------------------------

extern "C" const char *kite_cuda_device_name(void) {
    static char name[256];
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, [] {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) snprintf(name, sizeof name, "%s", prop.name);
    });
    return name[0] ? name : NULL;
}

// Whether this build has GPU code for compute capability major.minor (tools/build-linux-cuda.sh
// builds sm_75, 80, 86, 89, 90, 100 and 120, plus PTX for 120). A cubin runs on its own major
// version at the same or a later minor; the PTX compiles for 12.0 and anything newer. A local
// build (CMAKE_CUDA_ARCHITECTURES native) covers less, but runs where it was built.
static int has_code_for(int major, int minor) {
    return (major == 7 && minor >= 5) || major == 8 || major == 9 || major == 10 || major >= 12;
}

extern "C" int kite_cuda_devices(kite_gpu_device *out, int max, const char **why) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) {
        if (why) *why = cudaGetErrorString(e);
        return -1;
    }
    for (int i = 0; i < n && i < max; i++) {
        cudaDeviceProp p;
        kite_gpu_device *d = &out[i];
        memset(d, 0, sizeof *d);
        d->index = i;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        snprintf(d->name, sizeof d->name, "%.127s", p.name);  // a display name: cut to fit
        const unsigned char *u = (const unsigned char *)p.uuid.bytes;
        snprintf(d->uuid, sizeof d->uuid,
                 "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1],
                 u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        d->memory = p.totalGlobalMem;
        d->cc_major = p.major;
        d->cc_minor = p.minor;
        d->compatible = has_code_for(p.major, p.minor);
    }
    return n;
}

extern "C" int kite_cuda_driver_version(void) {
    int v = 0;
    return cudaDriverGetVersion(&v) == cudaSuccess ? v : 0;
}

typedef struct {
    kite_ctx *ctx;
    uint64_t iters;
    pthread_barrier_t *start;
} conc_arg;
static void *conc_run(void *a) {
    conc_arg *c = (conc_arg *)a;
    kite_num *x = kite_num_new(c->ctx);
    kite_set_u64(c->ctx, x, 3);
    pthread_barrier_wait(c->start);
    kite_square_n(c->ctx, x, c->iters);  // as the PRP loop squares, so graph batches count
    uint64_t *l = (uint64_t *)malloc(kite_limbs(c->ctx) * 8);
    kite_get_limbs(c->ctx, x, l);  // waits for the stream
    free(l);
    kite_num_free(c->ctx, x);
    return NULL;
}

#define TESTS_MAX 32  // the most tests at once kite measures (the client's -gpu-tests allows 32 too)

// Every test is a stream in one process, and CUDA gives a process 8 hardware queues unless
// CUDA_DEVICE_MAX_CONNECTIONS asks for up to 32, so a ninth test shared one and the total fell (RTX
// 4070 SUPER to 5090 at n = 600k). With 32, whole tests at 600k on an RTX 5070 are 22% faster (16 at
// once against 8). CUDA reads it when its driver starts, so it is set before main; a value already
// in the environment stays.
static const bool queues_set = [] {
    if (!getenv("CUDA_DEVICE_MAX_CONNECTIONS")) plat_setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32");
    return true;
}();

// Squarings per second with c tests of (k, n) at once, each on its own context and thread; 0
// if c contexts do not fit on the GPU.
static double conc_rate(uint64_t k, uint64_t n, int c, uint64_t iters) {
    kite_opts o;
    memset(&o, 0, sizeof o);
    o.backend = KITE_BACKEND_CUDA;
    kite_ctx *ctxs[TESTS_MAX];
    conc_arg args[TESTS_MAX];
    pthread_t th[TESTS_MAX];
    pthread_barrier_t start;
    pthread_barrier_init(&start, NULL, (unsigned)c + 1);
    int made = 0;
    for (; made < c; made++)
        if (!(ctxs[made] = kite_ctx_new(k, n, -1, &o))) break;
    double rate = 0;
    if (made == c) {
        for (int i = 0; i < c; i++) {
            args[i].ctx = ctxs[i];  // no compound literal: MSVC compiles this file's host code as C++
            args[i].iters = iters;
            args[i].start = &start;
            pthread_create(&th[i], NULL, conc_run, &args[i]);
        }
        struct timespec t0, t1;
        pthread_barrier_wait(&start);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < c; i++) pthread_join(th[i], NULL);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        rate = (double)c * iters / secs;
    }
    for (int i = 0; i < made; i++) kite_ctx_free(ctxs[i]);
    pthread_barrier_destroy(&start);
    return rate;
}

// Tests-at-once cache: one line per kite version, GPU and transform, "<key> <best> <rate 1..>",
// the rates with graphs or without as chosen (graph_lookup reads that choice's own line).
// $KITE_CUDA_TESTS_CACHE, else ~/.kite/cuda_tests.txt.
static int tests_path(char *path, size_t len) {
    const char *e = getenv("KITE_CUDA_TESTS_CACHE"), *home = plat_home();
    if (e && *e) return snprintf(path, len, "%s", e) > 0;
    if (!home) return 0;
    snprintf(path, len, "%s/.kite", home);
    plat_mkdir(path);
    return snprintf(path, len, "%s/.kite/cuda_tests.txt", home) > 0;
}
static void tests_key(const cuda_state *st, char *key, size_t len) {
    snprintf(key, len, "kite-%s|%s|%s:%u*2^%u", KITE_VERSION, device_name(), st->tp == 3 ? "tp3" : st->tp ? "tp" : "gold",
             st->radix, st->logm);
    for (char *c = key; *c; c++)
        if (*c == ' ') *c = '_';
}
// The graph choice, a line of its own in the same file: "<tests key>|graphs <on|off> <rate off>
// <rate on>", the best squarings a second of each. 1 on, 0 off, -1 absent.
static int graph_lookup_key(const char *tests) {
    char key[420], path[512], line[1024], kk[420], v[8];
    snprintf(key, sizeof key, "%s|graphs", tests);
    FILE *f = tests_path(path, sizeof path) ? fopen(path, "r") : NULL;
    if (!f) return -1;
    int r = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "%419s %7s", kk, v) == 2 && !strcmp(kk, key)) r = !strcmp(v, "on");
    fclose(f);
    return r;
}
static int graph_lookup(const cuda_state *st) {
    char key[400];
    tests_key(st, key, sizeof key);
    return graph_lookup_key(key);
}
static int tests_lookup(const char *key) {  // 0 when absent
    char path[512], line[1024], kk[400];
    int best = 0, v;
    FILE *f = tests_path(path, sizeof path) ? fopen(path, "r") : NULL;
    if (!f) return 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "%399s %d", kk, &v) == 2 && !strcmp(kk, key)) best = v;
    fclose(f);
    return best;
}

// The best rate on the line tests_lookup reads, 0 when there is none.
static double tests_top(const char *key) {
    char path[512], line[1024], kk[400];
    double top = 0;
    FILE *f = tests_path(path, sizeof path) ? fopen(path, "r") : NULL;
    if (!f) return 0;
    while (fgets(line, sizeof line, f)) {
        int at = 0, used;
        double r;
        if (sscanf(line, "%399s %*d%n", kk, &at) != 1 || !at || strcmp(kk, key)) continue;
        top = 0;
        for (const char *p = line + at; sscanf(p, "%lf%n", &r, &used) == 1; p += used)
            if (r > top) top = r;
    }
    fclose(f);
    return top;
}

// A caller may ask for each transform to be measured a second time (kite_gpu_tests_again),
// RECHECK_SECS or more after the first, and the better sweep stays. The first is easily spoiled:
// with something else on an RTX 5070 for 5 s of it, kite picks 6 or 7 tests at n = 600k, not 17 or
// 18, and does a third less. Up to 0.1.50 that answer stood until the next kite version: an RTX 4070
// SUPER stayed at 4 where two more like it took 9 and 13 (2026-12-30). Only when asked, because the
// tests running have to finish first: a benchmark must not have that in its timed part.
// A line of its own in the same file: "<tests key>|measured <times> <unix time>". No line: nothing
// to measure again. KITE_CUDA_RECHECK is another number of seconds, 0 for never.
#define RECHECK_SECS 3600
static int measured_lookup(const char *key, long long *at) {
    char path[512], line[1024], kk[420], want[420];
    int times = 0, t;
    long long a;
    snprintf(want, sizeof want, "%s|measured", key);
    FILE *f = tests_path(path, sizeof path) ? fopen(path, "r") : NULL;
    if (!f) return 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "%419s %d %lld", kk, &t, &a) == 3 && !strcmp(kk, want)) times = t, *at = a;
    fclose(f);
    return times;
}
static void measured_store(const char *key) {
    char path[512];
    long long at;
    int times = measured_lookup(key, &at);
    FILE *f = tests_path(path, sizeof path) ? fopen(path, "a") : NULL;
    if (!f) return;
    fprintf(f, "%s|measured %d %lld\n", key, times + 1, (long long)time(NULL));
    fclose(f);
}
static bool recheck_due(const char *key) {
    const char *e = getenv("KITE_CUDA_RECHECK");
    long long secs = e && *e ? atoll(e) : RECHECK_SECS, at;
    return secs > 0 && measured_lookup(key, &at) == 1 && (long long)time(NULL) - at >= secs;
}

// What kite_cuda_best_tests returns for this size when all of its measurements, the field
// (cuda_init), graphs or not and the tests at once, are cached; 0 when any still has to be
// measured, or with again set, measured a second time (recheck_due). No GPU time.
extern "C" int kite_cuda_known_tests(uint64_t k, uint64_t n, int again) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 0;
    kite_ctx c;
    memset(&c, 0, sizeof c);
    c.k = k;
    c.n = n;
    char key[400];
    int rival, field = field_choice(&c, key, sizeof key, &rival);
    if (field < 0 || rival >= 0) return 0;
    cuda_state st;
    memset(&st, 0, sizeof st);
    choose_size(&c, &st, field, 0);
    tests_key(&st, key, sizeof key);
    const char *e = getenv("KITE_CUDA_GRAPH");
    if (!(e && *e) && graph_lookup(&st) < 0) return 0;
    return again && recheck_due(key) ? 0 : tests_lookup(key);
}

// The fewest concurrent tests within 1% (COUNT_MARGIN) of the most squarings per second, 1 to
// TESTS_MAX, measured for each kite version, GPU and transform. Up to 0.1.48 it was within 3%: on
// an RTX 5070 the change is worth 1 to 2% from n = 600k to 5.5M (17 tests for 16, 5 for 4 at 1.9M, 3
// for 2 at 5.5M) and nothing at 1.29M, and each test takes longer (2026-12-29). Other work on
// the GPU makes every count above one look better than it is, so kite-prst's host lets the
// tests running finish before it asks for a size not measured yet.
//
// The card is warmed up first (TESTS_WARM_SECS at two tests), then each count runs about
// TESTS_SECS twice, 1 to 6 and back down, keeping the better rate of each. Up to 0.1.22 each
// count ran once for 0.4 s with no warm-up: on orca's 5070 at n = 4.67M that measured 2 tests
// 18% ahead of one under 0.1.21 and level with one under 0.1.22, the second run made while 24
// CPU tests were starting. A cold card or a busy CPU in one short run decided the answer.
//
// Counts are tried upwards until two in a row beat the best rate so far by less than 1% (or do not
// fit on the GPU), then the same counts again downwards. If the better rates of the two passes no
// longer end in two such counts, something slowed the first pass there, and it goes on up. Up to
// 0.1.23 the counts stopped at 6, which the 5070 already wanted at its smallest transform (7% faster
// than 5, still rising), and which leaves a 5090 or a data-centre card half empty.
#define TESTS_WARM_SECS 2.0
#define TESTS_SECS 1.0
#define GRAPH_MARGIN 1.02
#define COUNT_MARGIN 0.99

// One sweep of the counts as above, with whatever graph_force says: fills rate[1..*last] and
// returns the best rate.
static double tests_sweep(uint64_t k, uint64_t n, uint64_t iters, double *rate, int *last) {
    double top;
    int flat = 0;  // counts in a row, up to the last, that added under 1%
    bool fits = true;
    *last = 0;
    do {
        int from = *last + 1;
        top = 0;
        for (int c = 1; c < from; c++)
            if (rate[c] > top) top = rate[c];
        while (fits && *last < TESTS_MAX && flat < 2) {
            int c = ++*last;
            rate[c] = conc_rate(k, n, c, iters / (uint64_t)c + 50);
            flat = rate[c] < 1.01 * top ? flat + 1 : 0;
            if (rate[c] > top) top = rate[c];
            fits = rate[c] > 0;
        }
        for (int c = *last; c >= from; c--) {
            double r = conc_rate(k, n, c, iters / (uint64_t)c + 50);
            if (r > rate[c]) rate[c] = r;
        }
        top = 0;
        flat = 0;
        for (int c = 1; c <= *last; c++) {
            flat = rate[c] < 1.01 * top ? flat + 1 : 0;
            if (rate[c] > top) top = rate[c];
        }
    } while (fits && *last < TESTS_MAX && flat < 2);
    return top;
}

// Sweeps the counts for one transform, with graphs and without (mode -1) or one way only (0, 1),
// and caches the count picked, *best. Returns the best rate; *used is the way it ran. Where an
// earlier sweep of this transform did better, that one stays, and is what this returns.
static double tests_measure(uint64_t k, uint64_t n, const char *key, uint64_t iters, int mode,
                            int fixed, int *best, int *used) {
    int first = mode >= 0 ? mode : (int)graph_default();
    double rate[2][TESTS_MAX + 1] = {{0}}, top[2] = {0, 0};
    int last[2] = {0, 0};
    for (int m = 0; m < (mode >= 0 ? 1 : 2); m++) {
        int g = m ? !first : first;
        graph_force = g;
        top[g] = tests_sweep(k, n, iters, rate[g], &last[g]);
    }
    graph_force = -1;
    // Graphs replace a stream launch per kernel with one graph launch per GRAPH_N squarings, which
    // pays where the host cannot launch kernels as fast as the card runs them. Not a rule of the
    // platform alone: on a rented RTX 5090 (native Linux, 2026-12-20) graphs were +29% at the
    // count picked at n = 1M, +14% at 1.93M, level from 4.67M and 2% down at 8M; on the RTX 5070
    // 0.7 to 5% slower. The other mode must win by GRAPH_MARGIN, so noise keeps the default.
    int g = first;
    if (mode < 0 && top[!first] > GRAPH_MARGIN * top[first]) g = !first;
    *best = 1;
    while (*best < last[g] && rate[g][*best] < COUNT_MARGIN * top[g]) ++*best;
    *used = g;
    measured_store(key);
    double was = tests_top(key);
    int was_graphs = fixed ? g : graph_lookup_key(key);
    if (was > 0 && was >= top[g] && was_graphs >= 0) {
        *best = tests_lookup(key);
        *used = was_graphs;
        return was;
    }
    char path[512];
    FILE *f;
    if (tests_path(path, sizeof path) && (f = fopen(path, "a"))) {
        // the graph line first: kite_cuda_known_tests counts a size as known only with both
        if (!fixed) fprintf(f, "%s|graphs %s %.0f %.0f\n", key, g ? "on" : "off", top[0], top[1]);
        fprintf(f, "%s %d", key, *best);
        for (int c = 1; c <= last[g]; c++) fprintf(f, " %.0f", rate[g][c]);
        fprintf(f, "\n");
        fclose(f);
    }
    return top[g];
}

// Two primes or three where cuda_init timed both: one test alone does not fill a large card, so
// its timing can tie or point the wrong way (RTX 5090 at n = 4.4M, 2026-12-27: 28.7 us each for one
// test, three primes 17% ahead with several). So the rival's counts are swept too, launched the way
// that suited the first, and the better rate decides.
extern "C" int kite_cuda_best_tests(uint64_t k, uint64_t n, int again) {
    int best = kite_cuda_known_tests(k, n, again);
    if (best > 0) return best;
    kite_opts o;
    memset(&o, 0, sizeof o);
    o.backend = KITE_BACKEND_CUDA;
    kite_ctx *ctx = kite_ctx_new(k, n, -1, &o);  // measures the field, one test at a time, if it has to
    if (!ctx) return 1;
    char key[400], fkey[400], path[512];
    tests_key(ST(ctx), key, sizeof key);
    // Marked before it starts, so that the host of another GPU of this model doesn't do it as well
    measuring_again = again && recheck_due(key);
    if (measuring_again) measured_store(key);
    int rival, field = field_choice(ctx, fkey, sizeof fkey, &rival);
    best = rival >= 0 || measuring_again ? 0 : tests_lookup(key);
    measuring_again = false;
    double us = best > 0 ? 0 : time_squarings(ctx);
    cuda_state rs;
    memset(&rs, 0, sizeof rs);
    if (rival >= 0) choose_size(ctx, &rs, rival, 0);
    kite_ctx_free(ctx);
    if (best > 0) return best;
    uint64_t iters = (uint64_t)(TESTS_SECS * 1e6 / (us > 1 ? us : 1));  // per count, as one test alone
    if (iters < 500) iters = 500;
    conc_rate(k, n, 2, (uint64_t)(TESTS_WARM_SECS / TESTS_SECS * (double)iters) / 2);
    // Both ways of launching, unless KITE_CUDA_GRAPH fixes one: the platform's default first.
    const char *ge = getenv("KITE_CUDA_GRAPH");
    int fixed = ge && *ge, g;
    double top = tests_measure(k, n, key, iters, fixed ? atoi(ge) != 0 : -1, fixed, &best, &g);
    if (rival < 0) return best;
    char rkey[400];
    int rbest, rg;
    tests_key(&rs, rkey, sizeof rkey);
    field_force = rival;
    double rtop = tests_measure(k, n, rkey, iters, g, fixed, &rbest, &rg);
    field_force = -1;
    int win = rtop > top ? rival : field;
    FILE *f = cache_path(path, sizeof path) ? fopen(path, "a") : NULL;
    if (f) {
        fprintf(f, "%s %s %.0f %.0f tests-at-once\n", fkey, win == 3 ? "tp3" : "tp",
                field == 3 ? rtop : top, field == 3 ? top : rtop);
        fclose(f);
    }
    return win == rival ? rbest : best;
}

extern "C" const kite_backend_ops kite_cuda_ops = {
    "cuda",           cuda_init,      cuda_free,     cuda_to_digits, cuda_from_digits,
    cuda_square,      cuda_mul,       cuda_mul_small, cuda_num_init, cuda_num_release,
    cuda_copy,        cuda_add,       cuda_sub,      cuda_get_value, cuda_set_value,
    1,  // exact: the NTT has no round-off
    cuda_square_n,
    cuda_pow,
};
