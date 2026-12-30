// Two-prime NTT (TP) device code for the CUDA backend, included by cuda.cu after its digit
// kernels.
//
// The GPU multiplies 32x32 -> 64 bits natively, so arithmetic modulo two primes below 2^30 is
// several times cheaper per butterfly than Goldilocks (measured 4.5x on an RTX 5070). The
// convolution runs modulo p0 = 225*2^22 + 1 and p1 = 465*2^21 + 1, primes below 2^30 with
// 15*2^21 dividing p - 1 (so lengths r*2^m, r in {1, 3, 5}, m <= 21), and the coefficients come
// back by CRT, exact while |coefficient| < p0*p1/2 (about 2^58.7). These two give the largest
// such product, so each digit size reaches the highest n (TODO 7.9: 10.7% above the earlier
// 105*2^23 + 1 in place of 465*2^21 + 1).
//
// Layout: one P-entry uint32 array per prime ("planar"), prime q at offset q*P. Every transform
// kernel takes its prime from blockIdx.y. The first forward kernel reads the int64 digits
// directly; k_reduce does the CRT as it reads the product.
//
// Arithmetic (Harvey, "Faster arithmetic for number-theoretic transforms", 2014): values are
// kept in [0, 2p). A twiddle w is stored with w' = floor(w*2^32/p) and a*w mod p comes out in
// [0, 2p) from two multiplications (Shoup). The pointwise square is a Montgomery product, which
// leaves a factor 2^-32 that the inverse column twiddles cancel along with 1/P.
//
// The transform structure is k_ntt's (see there): a radix-r stage, a top group of strided
// 2^Gu-point columns ending with a column twiddle, a low group of contiguous 2^G0-point blocks
// with the square fused in, levels of 16 points per thread. All roots derive from one fixed root
// of order TP_ORD = 15*2^21 per prime, so every 16-point DFT uses the same w16 powers, held in constant
// memory.

#define TP_P0 943718401u  // 225*2^22 + 1; tp_crt needs p0 < p1
#define TP_P1 975175681u  // 465*2^21 + 1
#define TP_P2 880803841u  // 420*2^21 + 1: the third prime, for digits of 30 bits and up (st->tp == 3)
#define TP_ORD (15u << 21)  // order of the root every transform root derives from

__constant__ uint32_t c_tp_p[3], c_tp_pn[3];             // primes, -p^-1 mod 2^32
__constant__ uint32_t c_tp_w[3][2][8], c_tp_ws[3][2][8];  // [prime][fwd, inv][e]: w16^(+-e)

// Shared-memory index for 32-bit residues. C = 32: a warp is one row of 32 consecutive words, so
// the plain index has no bank conflicts and needs no pad words, where LPAD's (sized for 8-byte
// Goldilocks words) put c = 0 and c = 31 on one bank, and costs fewer instructions than LPAD or
// 0.1.25's swizzle (TODO 7.2). C = 16 and the low group keep LPAD.
template <int C>
__device__ __forceinline__ int tp_si(int i) { return C == 32 ? i : LPAD(i); }
template <int C>
__host__ __device__ constexpr int tp_words(int n) { return C == 32 ? n : n + n / 16; }

// x mod 2p into [0, 2p) for x < 4p, and a - b for a, b < 2p: the unsigned minimum picks the value
// that did not wrap, one instruction fewer than a compare and select
__device__ __forceinline__ uint32_t tp_r2(uint32_t x, uint32_t p2) { return min(x, x - p2); }
__device__ __forceinline__ uint32_t tp_sub(uint32_t a, uint32_t b, uint32_t p2) {
    return min(a - b, a - b + p2);
}
// The prime: an immediate where the caller passes a literal q (the top group), else a register
__device__ __forceinline__ uint32_t tp_p(int q) { return q ? TP_P1 : TP_P0; }
// The prime's index where three are in use: a type of its own, so that two-prime kernels, whose
// index is an int, choose between two
struct tp_q3 {
    int v;
    __device__ __forceinline__ operator int() const { return v; }
};
__device__ __forceinline__ uint32_t tp_p(tp_q3 q) {
    return q.v == 0 ? TP_P0 : q.v == 1 ? TP_P1 : TP_P2;
}
template <int NQ>
struct tp_index {
    typedef int type;
};
template <>
struct tp_index<3> {
    typedef tp_q3 type;
};
// a*w mod p in [0, 2p) for any a < 2^32, with ws = floor(w*2^32/p)
__device__ __forceinline__ uint32_t tp_shoup(uint32_t a, uint32_t w, uint32_t ws, uint32_t p) {
    return a * w - __umulhi(a, ws) * p;
}
// a*b*2^-32 mod p in [0, 2p), for a, b < 2p
__device__ __forceinline__ uint32_t tp_mont(uint32_t a, uint32_t b, uint32_t p, uint32_t pn) {
    uint64_t t = (uint64_t)a * b;
    uint32_t m = (uint32_t)t * pn;
    return (uint32_t)((t + (uint64_t)m * p) >> 32);
}

// L-point DFT (L <= 16) with root w16^(16/L): natural order in, bit-reversed out. LAZY leaves all
// outputs but a[0] in [0, 4p), for a caller that multiplies them by tp_shoup next (any 32 bits)
template <int L, bool LAZY = false, typename Q>
__device__ __forceinline__ void tp_dif(uint32_t *a, Q q) {
    const uint32_t p = tp_p(q), p2 = 2 * p;
#pragma unroll
    for (int h = L / 2; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < L; i++)
            if (!(i & h)) {
                const int e = (16 / (2 * h)) * (i & (h - 1));
                uint32_t u = a[i], v = a[i + h];
                if (LAZY && h == 1) {
                    a[i] = i ? u + v : tp_r2(u + v, p2);
                    a[i + h] = u - v + p2;
                    continue;
                }
                a[i] = tp_r2(u + v, p2);
                a[i + h] = e ? tp_shoup(u - v + p2, c_tp_w[q][0][e], c_tp_ws[q][0][e], p)
                             : tp_sub(u, v, p2);
            }
}
// its inverse times L: bit-reversed in (all but a[0] below 2p, a[0] below 4p), natural out. A butterfly
// brings its inputs below 2p and leaves its outputs below 4p (Harvey's lazy form), so a value that a
// tp_shoup multiplies next is never reduced for nothing: 128 additions and minimums for 16 points, not
// 192. FINAL: outputs below 2p, for a caller that does not multiply them by tp_shoup next.
template <int L, bool FINAL, typename Q>
__device__ __forceinline__ void tp_dit(uint32_t *a, Q q) {
    const uint32_t p = tp_p(q), p2 = 2 * p;
#pragma unroll
    for (int h = 1; h < L; h <<= 1)
#pragma unroll
        for (int i = 0; i < L; i++)
            if (!(i & h)) {
                const int e = (16 / (2 * h)) * (i & (h - 1));
                uint32_t u = a[i], v = a[i + h];
                if (h > 1 || i == 0) u = tp_r2(u, p2);
                if (e) v = tp_shoup(v, c_tp_w[q][1][e], c_tp_ws[q][1][e], p);
                else if (h > 1) v = tp_r2(v, p2);
                if (FINAL && 2 * h == L) {
                    a[i] = tp_r2(u + v, p2);
                    a[i + h] = tp_sub(u, v, p2);
                } else {
                    a[i] = u + v;
                    a[i + h] = u - v + p2;
                }
            }
}

// Twiddles for the column and radix stages, computed from one 32-bit root a column and prime:
// rl[q*2^k + col] = w^col*2^32 for col < 2^k = S and, after all three primes' of those, for the radix
// stage w^(S*row)*2^32 for its nhi rows. The kernels build the powers they need by Montgomery
// products. one: the scale, times 2^32. Kept small, as every launch carries four: on an RTX 4090
// at n = 600k, 96 bytes more a launch cost 4% of the best tests-at-once rate (cuda-todo 9.1).
template <int NQ>
struct tp_pow2 {
    const uint32_t *rl;
    uint32_t k, nhi, one[NQ];
};

// Column twiddles, for thread row tt of a 2^G-point column: a[i] takes w^(col*f) with
// f = bitrev_G(16*tt + i) = bitrev4(i)*2^(G-4) + bitrev_(G-4)(tt), so all 16 are one base power
// times powers of w^(col*2^(G-4)). About 2.5 products a point in place of an 8-byte table read.
template <int G, int NQ, typename Q>
__device__ __forceinline__ void tp_col_roots(uint32_t *a, const tp_pow2<NQ> &T, Q q, size_t col,
                                             int tt) {
    const uint32_t p = tp_p(q), pn = c_tp_pn[q];
    uint32_t v = T.rl[((size_t)q << T.k) + col], c[16];
    c[0] = T.one[q];
#pragma unroll
    for (int b = 0; b < G - 4; b++) {
        if (tt >> (G - 5 - b) & 1) c[0] = tp_mont(c[0], v, p, pn);
        v = tp_mont(v, v, p, pn);
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
        for (int i = 0; i < h; i++) c[i + h] = tp_mont(c[i], v, p, pn);
        if (h < 8) v = tp_mont(v, v, p, pn);
    }
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const int f = (i & 1) << 3 | (i & 2) << 1 | (i & 4) >> 1 | (i & 8) >> 3;
        a[i] = tp_mont(a[i], c[f], p, pn);
    }
}
// Radix-stage twiddles w_P^(s*j) on a[s], 0 < s < R (a[0] takes 1)
template <int R, int NQ, typename Q>
__device__ __forceinline__ void tp_radix_tw(uint32_t *a, const tp_pow2<NQ> &T, Q q, size_t j) {
    const uint32_t p = tp_p(q), pn = c_tp_pn[q];
    const uint32_t *rh = T.rl + ((size_t)3 << T.k);
    const uint32_t w = tp_mont(T.rl[((size_t)q << T.k) + (j & (((size_t)1 << T.k) - 1))],
                               rh[(size_t)q * T.nhi + (j >> T.k)], p, pn);
    uint32_t ws = w;
#pragma unroll
    for (int s = 1; s < R; s++) {
        a[s] = tp_mont(a[s], ws, p, pn);
        if (s < R - 1) ws = tp_mont(ws, w, p, pn);
    }
}

// signed digit (|d| < p) as a residue in [0, p)
__device__ __forceinline__ uint32_t tp_from_digit(tdig_t v, uint32_t p) {
    int64_t d = (int64_t)v;
    return (uint32_t)(d < 0 ? d + p : d);
}
__device__ __forceinline__ uint32_t tp_from_digit(tdig_t v, int q) { return tp_from_digit(v, tp_p(q)); }
// The same for three primes' digits, |d| < 2^37, in [0, 2p): d + 256p = 256*h + l, h < 2^31
__device__ __forceinline__ uint32_t tp_from_digit(int64_t d, tp_q3 q) {
    const uint32_t p = tp_p(q);
    const uint32_t ws = q.v == 0   ? (uint32_t)((1ull << 40) / TP_P0)
                        : q.v == 1 ? (uint32_t)((1ull << 40) / TP_P1)
                                   : (uint32_t)((1ull << 40) / TP_P2);
    const uint64_t u = (uint64_t)(d + ((int64_t)p << 8));
    return tp_r2(tp_shoup((uint32_t)(u >> 8), 256, ws, p) + ((uint32_t)u & 255), 2 * p);
}

// tp_cols<G, C, STAGED>: the column (or block) transforms of one k_tp block on one slice. smt is
// its shared memory, t the thread's index among the block's threads for this slice. STAGED (a top group with the radix stage fused, see k_tp): the forward
// transform reads its input from smt, where k_tp left the radix stage's output, and the inverse
// leaves its output in smt for k_tp's inverse radix stage; else both use xb (and db) in global.
template <int G, int C, bool STAGED, typename D, int NQ, typename Q>
__device__ __forceinline__ void tp_cols(uint32_t *smt, uint32_t *xb, const D *db,
                                        size_t base0, size_t col, size_t st, const uint2 *tf,
                                        const uint2 *ti, const tp_pow2<NQ> &cw, const tp_pow2<NQ> &cwi,
                                        int mode, uint32_t lim, Q q, int t) {
    constexpr int N = 1 << G, REM = G % 4, RL = REM ? 1 << REM : 16;
    constexpr int NL = REM ? G / 4 : G / 4 - 1;
    constexpr bool UP = C > 1;
    const int c = t % C, tt = t / C;
    const uint32_t p = tp_p(q), pn = c_tp_pn[q];
#define TSI(rho) tp_si<C>((rho) * C + c)
#define TLOAD(rho)                                                                              \
    (STAGED ? smt[TSI(rho)]                                                                     \
     : db   ? (base0 + st * (rho) < lim ? tp_from_digit(db[st * (rho)], q) : 0u)                \
            : xb[st * (rho)])
    uint32_t a[16];
    if (mode != 1) {
        int toff = 0;
#pragma unroll
        for (int j = 0; j < NL; j++) {
            const int L = N >> (4 * j), M = L / 16, m = tt % M, base = (tt / M) * L + m;
#pragma unroll
            for (int r = 0; r < 16; r++)
                a[r] = j == 0 ? TLOAD(base + M * r) : smt[TSI(base + M * r)];
            tp_dif<16, true>(a, q);
#pragma unroll
            for (int i = 1; i < 16; i++) {
                uint2 tw = tf[toff + i * M + m];
                a[i] = tp_shoup(a[i], tw.x, tw.y, p);
            }
#pragma unroll
            for (int i = 0; i < 16; i++) smt[TSI(base + M * i)] = a[i];
            __syncthreads();
            toff += L;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            a[i] = NL == 0 ? TLOAD(16 * tt + i) : smt[TSI(16 * tt + i)];
#pragma unroll
        for (int r = 0; r < 16; r += RL) tp_dif<RL>(a + r, q);
        if (UP) {
            tp_col_roots<G>(a, cw, q, col, tt);
#pragma unroll
            for (int i = 0; i < 16; i++) xb[st * (16 * tt + i)] = a[i];
            return;
        }
        if (mode == 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) smt[TSI(16 * tt + i)] = a[i];
            __syncthreads();
            for (int e = t; e < N; e += N / 16) xb[e] = smt[LPAD(e)];
            return;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = tp_mont(a[i], a[i], p, pn);
    } else if (UP) {
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = xb[st * (16 * tt + i)];
        tp_col_roots<G>(a, cwi, q, col, tt);
    } else {
        for (int e = t; e < N; e += N / 16) smt[LPAD(e)] = xb[e];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = smt[TSI(16 * tt + i)];
    }
#pragma unroll
    for (int r = 0; r < 16; r += RL) tp_dit<RL, NL == 0>(a + r, q);
    if constexpr (NL == 0) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
            if (STAGED) smt[TSI(16 * tt + i)] = a[i];
            else xb[st * (16 * tt + i)] = a[i];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; i++) smt[TSI(16 * tt + i)] = a[i];
        __syncthreads();
        int toff = 0;
#pragma unroll
        for (int j = 0; j < NL - 1; j++) toff += N >> (4 * j);
#pragma unroll
        for (int j = NL - 1; j >= 0; j--) {
            const int L = N >> (4 * j), M = L / 16, m = tt % M, base = (tt / M) * L + m;
#pragma unroll
            for (int i = 0; i < 16; i++) a[i] = smt[TSI(base + M * i)];
#pragma unroll
            for (int i = 1; i < 16; i++) {
                uint2 tw = ti[toff + i * M + m];
                a[i] = tp_shoup(a[i], tw.x, tw.y, p);
            }
            if (j == 0) tp_dit<16, true>(a, q);
            else tp_dit<16, false>(a, q);
#pragma unroll
            for (int r = 0; r < 16; r++) {
                if (j == 0 && !STAGED) xb[st * (base + M * r)] = a[r];
                else smt[TSI(base + M * r)] = a[r];
            }
            if (j > 0) {
                __syncthreads();
                toff -= N >> (4 * (j - 1));
            }
        }
    }
#undef TSI
#undef TLOAD
}

// Radix-r stage constants per prime: c[e] = (wr^e + wr^-e)/2, e[e] = (wr^e - wr^-e)/2, with
// their Shoup companions (see dft_odd).
typedef struct {
    uint32_t c[3][RMAX], cs[3][RMAX], e[3][RMAX], es[3][RMAX];
} tp_rdft;
__constant__ tp_rdft c_tp_rdft[2][2];  // [radix 3, 5][fwd, inv]

template <int R, typename Q>
__device__ __forceinline__ void tp_dft_odd(uint32_t *a, int inv, Q q) {
    const tp_rdft &W = c_tp_rdft[R == 5][inv];
    constexpr int H = (R - 1) / 2;
    const uint32_t p = tp_p(q), p2 = 2 * p;
    uint32_t s[H], d[H], o[R];
    o[0] = a[0];
#pragma unroll
    for (int i = 1; i <= H; i++) {
        s[i - 1] = tp_r2(a[i] + a[R - i], p2);
        d[i - 1] = a[i] - a[R - i] + p2;
        o[0] = tp_r2(o[0] + s[i - 1], p2);
    }
#pragma unroll
    for (int k = 1; k <= H; k++) {
        uint32_t A = a[0], B = 0;
#pragma unroll
        for (int i = 1; i <= H; i++) {
            int e = (i * k) % R;
            A = tp_r2(A + tp_shoup(s[i - 1], W.c[q][e], W.cs[q][e], p), p2);
            B = tp_r2(B + tp_shoup(d[i - 1], W.e[q][e], W.es[q][e], p), p2);
        }
        o[k] = tp_r2(A + B, p2);
        o[R - k] = tp_sub(A, B, p2);
    }
#pragma unroll
    for (int i = 0; i < R; i++) a[i] = o[i];
}

// k_tp<G, C, R>: k_ntt's kernel on 32-bit residues, one launch of the top group (C > 1, columns) or the low group (C = 1, blocks).
// w: planar transform data. dig: int64 digits read by a forward kernel that starts the transform
// (else NULL); entries at or above lim read as 0. tf/ti: level twiddles, tl entries per prime.
// cw/cwi: the roots of the top group's column twiddles (tp_col_roots). rt/rti: the radix stage's.
//
// R > 1 (top group only) fuses the radix-R stage in, saving a pass over the data each way: a
// block takes its C columns in all R slices (stride m2 = S*2^G), with a group of threads for each
// slice so the slices run side by side. Forward, it reads them, does
// the radix DFTs and twiddles (k_tp_radix_fwd's arithmetic) into shared memory, one region per
// slice, and runs each slice's columns from there. Inverse, each slice's columns end in shared
// memory, and the inverse radix stage (k_tp_radix_inv's) writes the result.
template <int G, int C, int R, typename D, int NQ, typename Q>
__device__ __forceinline__ void
    tp_body(uint32_t *smt, uint32_t *w, const D *dig, uint32_t P, const uint2 *tf,
            const uint2 *ti, uint32_t tl, const tp_pow2<NQ> &cw, const tp_pow2<NQ> &cwi,
            uint32_t S, int mode, uint32_t lim, const tp_pow2<NQ> &rt, const tp_pow2<NQ> &rti,
            const Q q) {
    constexpr int N = 1 << G, SHW = tp_words<C>(N * C);  // shared words per slice
    constexpr int T1 = (N / 16) * C;                      // threads per slice
    constexpr bool UP = C > 1;
    static_assert(R == 1 || UP, "the radix stage fuses into the top group only");
    const int sl = threadIdx.x / T1, t = threadIdx.x % T1, c = t % C, tt = t / C;
    const size_t st = UP ? S : 1, col = UP ? (size_t)(blockIdx.x % (S / C)) * C + c : 0;
    const size_t base0 = UP ? (size_t)(blockIdx.x / (S / C)) * ((size_t)S << G) + col
                            : (size_t)blockIdx.x * N;
    uint32_t *x = w + (size_t)q * P, *xb = x + base0;
    tf += (size_t)q * tl;
    ti += (size_t)q * tl;
    if constexpr (R == 1) {
        (void)sl, (void)tt, (void)SHW;  // the radix stage's; nvcc warns of them per instantiation
        tp_cols<G, C, false, D>(smt, xb, dig ? dig + base0 : NULL, base0, col, st, tf, ti, cw, cwi, mode,
                             lim, q, t);
    } else {
        const size_t m2 = (size_t)S << G;  // base0 = col: the grid covers one slice
        if (mode != 1) {
            for (int i = sl; i < 16; i += R) {
                const int row = 16 * tt + i;
                const size_t j = base0 + st * row;
                uint32_t a[R];
#pragma unroll
                for (int s = 0; s < R; s++) {
                    const size_t g = s * m2 + j;
                    a[s] = dig ? (g < lim ? tp_from_digit(dig[g], q) : 0u) : x[g];
                }
                tp_dft_odd<R>(a, 0, q);
                tp_radix_tw<R>(a, rt, q, j);
#pragma unroll
                for (int s = 0; s < R; s++) smt[s * SHW + tp_si<C>(row * C + c)] = a[s];
            }
            __syncthreads();
        }
        tp_cols<G, C, true, D>(smt + sl * SHW, xb + sl * m2, NULL, base0 + sl * m2, col, st, tf, ti, cw,
                            cwi, mode, lim, q, t);
        if (mode == 1) {
            __syncthreads();
            for (int i = sl; i < 16; i += R) {
                const int row = 16 * tt + i;
                const size_t j = base0 + st * row;
                uint32_t b[R];
#pragma unroll
                for (int s = 0; s < R; s++) b[s] = smt[s * SHW + tp_si<C>(row * C + c)];
                tp_radix_tw<R>(b, rti, q, j);
                tp_dft_odd<R>(b, 1, q);
#pragma unroll
                for (int s = 0; s < R; s++) x[s * m2 + j] = b[s];
            }
        }
    }
}

// D: the digits' type, int64_t with three primes
template <int G, int C, int R, int NQ, typename D>
__global__ void __launch_bounds__((1 << (G - 4)) * C * R)
    k_tp(uint32_t *w, const D *dig, uint32_t P, const uint2 *tf, const uint2 *ti,
         uint32_t tl, tp_pow2<NQ> cw, tp_pow2<NQ> cwi, uint32_t S, int mode, uint32_t lim,
         tp_pow2<NQ> rt, tp_pow2<NQ> rti) {
    extern __shared__ uint32_t smt[];
    typedef typename tp_index<NQ>::type Q;
    // The top group's computed twiddles need the prime as a constant, so it carries a copy of the code
    // for each prime. The low group runs one copy with the prime in a register: two copies cost an
    // RTX 4090 12% of its best tests-at-once rate at n = 600k (cuda-todo 9.1).
    if constexpr (C == 1)
        tp_body<G, C, R>(smt, w, dig, P, tf, ti, tl, cw, cwi, S, mode, lim, rt, rti, Q{(int)blockIdx.y});
    else if (blockIdx.y == 0)
        tp_body<G, C, R>(smt, w, dig, P, tf, ti, tl, cw, cwi, S, mode, lim, rt, rti, Q{0});
    else if (NQ == 2 || blockIdx.y == 1)
        tp_body<G, C, R>(smt, w, dig, P, tf, ti, tl, cw, cwi, S, mode, lim, rt, rti, Q{1});
    else
        tp_body<G, C, R>(smt, w, dig, P, tf, ti, tl, cw, cwi, S, mode, lim, rt, rti, Q{2});
}

// radix stage, forward: R values at stride m2 -> DFT -> twiddle w_P^(t*j) (rt: powers of w_P).
// dig as for k_tp.
template <int R, int NQ, typename D>
__global__ void k_tp_radix_fwd(uint32_t *w, const D *dig, uint32_t P, uint32_t m2,
                               tp_pow2<NQ> rt, uint32_t lim) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const typename tp_index<NQ>::type q = {(int)blockIdx.y};
    if (j >= m2) return;
    uint32_t *x = w + (size_t)q * P;
    uint32_t a[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        size_t g = (size_t)i * m2 + j;
        a[i] = dig ? (g < lim ? tp_from_digit(dig[g], q) : 0u) : x[g];
    }
    tp_dft_odd<R>(a, 0, q);
    tp_radix_tw<R>(a, rt, q, j);
#pragma unroll
    for (int t = 0; t < R; t++) x[(size_t)t * m2 + j] = a[t];
}
template <int R, int NQ>
__global__ void k_tp_radix_inv(uint32_t *w, uint32_t P, uint32_t m2, tp_pow2<NQ> rti) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const typename tp_index<NQ>::type q = {(int)blockIdx.y};
    if (j >= m2) return;
    uint32_t *x = w + (size_t)q * P;
    uint32_t b[R];
#pragma unroll
    for (int t = 0; t < R; t++) b[t] = x[(size_t)t * m2 + j];
    tp_radix_tw<R>(b, rti, q, j);
    tp_dft_odd<R>(b, 1, q);
#pragma unroll
    for (int i = 0; i < R; i++) x[(size_t)i * m2 + j] = b[i];
}

// x = x*y*2^-32 pointwise, both primes (the inverse column twiddles carry the 2^32)
template <int NQ>
__global__ void k_tp_pmul(uint32_t *x, const uint32_t *y, uint32_t P) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const typename tp_index<NQ>::type q = {(int)blockIdx.y};
    if (i >= P) return;
    size_t o = (size_t)q * P + i;
    x[o] = tp_mont(x[o], y[o], tp_p(q), c_tp_pn[q]);
}

// The same with y one of a table of 2^POW_W transforms: the one the POW_W exponent bits from
// shift pick. The choice is made here on the GPU, so one launch graph serves every exponent.
#define POW_W 3
#define POW_BITS 66  // the longest exponent: a proof's 64-bit challenge, doubled at an odd level
template <int NQ>
__global__ void k_tp_pmul_pick(uint32_t *x, const uint32_t *tab, const uint64_t *e, uint32_t shift, uint32_t P) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const typename tp_index<NQ>::type q = {(int)blockIdx.y};
    if (i >= P) return;
    uint64_t v = shift ? e[0] >> shift | e[1] << (64 - shift) : e[0];
    size_t o = (size_t)q * P + i;
    x[o] = tp_mont(x[o], tab[(size_t)(v & ((1 << POW_W) - 1)) * NQ * P + o], tp_p(q), c_tp_pn[q]);
}
__global__ void k_pow_exponent(uint64_t *e, uint64_t hi, uint64_t lo) {
    e[0] = lo;
    e[1] = hi;
}

// The signed coefficient from its two residues (p0 < p1, so r0 < p1 and
// v = r0 + p0*((r1 - r0)/p0 mod p1) is in [0, p0*p1)), centred.
__device__ __forceinline__ int64_t tp_crt(uint32_t r0, uint32_t r1, uint32_t inv, uint32_t invs) {
    const uint64_t M = (uint64_t)TP_P0 * TP_P1;
    r0 = r0 >= TP_P0 ? r0 - TP_P0 : r0;
    r1 = r1 >= TP_P1 ? r1 - TP_P1 : r1;
    uint32_t h = tp_shoup(r1 - r0 + TP_P1, inv, invs, TP_P1);
    h = h >= TP_P1 ? h - TP_P1 : h;
    uint64_t v = r0 + (uint64_t)TP_P0 * h;
    return v > M / 2 ? (int64_t)(v - M) : (int64_t)v;
}
