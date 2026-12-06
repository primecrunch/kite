// Two-prime NTT (TP) device code for the CUDA backend, included by cuda.cu after its digit
// kernels.
//
// The GPU multiplies 32x32 -> 64 bits natively, so arithmetic modulo two primes below 2^30 is
// several times cheaper per butterfly than Goldilocks (measured 4.5x on an RTX 5070). The
// convolution runs modulo p0 = 105*2^23 + 1 and p1 = 225*2^22 + 1, the only primes below 2^30
// with 15*2^22 dividing p - 1 (so lengths r*2^m, r in {1, 3, 5}), and the coefficients come back
// by CRT, exact while |coefficient| < p0*p1/2 (about 2^58.6).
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
// of order 15*2^22 per prime, so every 16-point DFT uses the same w16 powers, held in constant
// memory.

#define TP_P0 880803841u  // 105*2^23 + 1
#define TP_P1 943718401u  // 225*2^22 + 1

__constant__ uint32_t c_tp_p[2], c_tp_pn[2];             // primes, -p^-1 mod 2^32
__constant__ uint32_t c_tp_w[2][2][8], c_tp_ws[2][2][8];  // [prime][fwd, inv][e]: w16^(+-e)

// Shared-memory index for 32-bit residues (32 banks of 4 bytes), with no pad words. LPAD's one
// pad word per 16 suits 8-byte Goldilocks words; on 4-byte words it puts c = 0 and c = 31 of a
// row on one bank, two wavefronts for every access in the top group.
// C = 32: a warp is one row of 32 columns, 32 consecutive words, so the plain index has no
// conflicts. (The swizzle there cost 4% of throughput at n = 1.93M with 4 tests at once on the
// RTX 5070 for no gain: the top group is not limited by shared memory.)
// C = 16 and the low group (C = 1): TP_SWZ, a bijection on each 512-word run that XORs bits 5 to
// 8 into bits 0 to 4, gives one wavefront per warp on every pattern of tp_cols and k_tp for
// G0 = 11 or 12 and Gu = 9; G0 = 9 or 10 (n below about 200k) keeps one 2-way level.
#define TP_SWZ(i) ((i) ^ (((i) >> 5) & 15) ^ ((((i) >> 7) & 3) << 3))
template <int C>
__device__ __forceinline__ int tp_si(int i) { return C == 32 ? i : TP_SWZ(i); }

__device__ __forceinline__ uint32_t tp_r2(uint32_t x, uint32_t p2) { return x >= p2 ? x - p2 : x; }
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

// L-point DFT (L <= 16) with root w16^(16/L): natural order in, bit-reversed out
template <int L>
__device__ __forceinline__ void tp_dif(uint32_t *a, int q) {
    const uint32_t p = c_tp_p[q], p2 = 2 * p;
#pragma unroll
    for (int h = L / 2; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < L; i++)
            if (!(i & h)) {
                const int e = (16 / (2 * h)) * (i & (h - 1));
                uint32_t u = a[i], v = a[i + h], d = u - v + p2;
                a[i] = tp_r2(u + v, p2);
                a[i + h] = e ? tp_shoup(d, c_tp_w[q][0][e], c_tp_ws[q][0][e], p) : tp_r2(d, p2);
            }
}
// its inverse times L: bit-reversed in, natural out
template <int L>
__device__ __forceinline__ void tp_dit(uint32_t *a, int q) {
    const uint32_t p = c_tp_p[q], p2 = 2 * p;
#pragma unroll
    for (int h = 1; h < L; h <<= 1)
#pragma unroll
        for (int i = 0; i < L; i++)
            if (!(i & h)) {
                const int e = (16 / (2 * h)) * (i & (h - 1));
                uint32_t u = a[i], v = a[i + h];
                if (e) v = tp_shoup(v, c_tp_w[q][1][e], c_tp_ws[q][1][e], p);
                a[i] = tp_r2(u + v, p2);
                a[i + h] = tp_r2(u - v + p2, p2);
            }
}

// Twiddles w^e for the column and radix stages. Either one table in the data's layout (full,
// nfull entries per prime, read at the element's own index, so a warp reads a contiguous run),
// or, where those tables would crowd the data out of L2 (8 bytes per point and prime: at
// n = 10M they alone pass 32 MB), two small ones by exponent: w^e = lo[e mod 2^k] * hi[e >> k]
// (nlo, nhi entries per prime). Shoup pairs throughout.
typedef struct {
    const uint2 *full, *lo, *hi;
    uint32_t nfull, k, nlo, nhi;
} tp_pow2;
__device__ __forceinline__ uint32_t tp_twe(uint32_t a, const tp_pow2 &T, int q, size_t idx,
                                           uint32_t e, uint32_t p) {
    if (T.full) {
        uint2 x = T.full[(size_t)q * T.nfull + idx];
        return tp_shoup(a, x.x, x.y, p);
    }
    uint2 x = T.lo[q * T.nlo + (e & ((1u << T.k) - 1))], y = T.hi[q * T.nhi + (e >> T.k)];
    return tp_shoup(tp_shoup(a, x.x, x.y, p), y.x, y.y, p);
}

// signed digit (|d| < p) as a residue in [0, p)
__device__ __forceinline__ uint32_t tp_from_digit(uint64_t v, uint32_t p) {
    int64_t d = (int64_t)v;
    return (uint32_t)(d < 0 ? d + p : d);
}

// tp_cols<G, C, STAGED>: the column (or block) transforms of one k_tp block on one slice. smt is
// its shared memory, t the thread's index among the block's threads for this slice. STAGED (a top group with the radix stage fused, see k_tp): the forward
// transform reads its input from smt, where k_tp left the radix stage's output, and the inverse
// leaves its output in smt for k_tp's inverse radix stage; else both use xb (and db) in global.
template <int G, int C, bool STAGED>
__device__ __forceinline__ void tp_cols(uint32_t *smt, uint32_t *xb, const uint64_t *db,
                                        size_t base0, size_t col, size_t st, const uint2 *tf,
                                        const uint2 *ti, const tp_pow2 &cw, const tp_pow2 &cwi,
                                        const uint32_t *freq, int mode, uint32_t lim, int q,
                                        int t) {
    constexpr int N = 1 << G, REM = G % 4, RL = REM ? 1 << REM : 16;
    constexpr int NL = REM ? G / 4 : G / 4 - 1;
    constexpr bool UP = C > 1;
    const int c = t % C, tt = t / C;
    const uint32_t p = c_tp_p[q], pn = c_tp_pn[q];
#define TSI(rho) tp_si<C>((rho) * C + c)
#define TLOAD(rho)                                                                              \
    (STAGED ? smt[TSI(rho)]                                                                     \
     : db   ? (base0 + st * (rho) < lim ? tp_from_digit(db[st * (rho)], p) : 0u)                \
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
            tp_dif<16>(a, q);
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
#pragma unroll
            for (int i = 0; i < 16; i++)
                xb[st * (16 * tt + i)] = tp_twe(a[i], cw, q, col + st * (16 * tt + i),
                                                (uint32_t)col * freq[16 * tt + i], p);
            return;
        }
        if (mode == 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) smt[TSI(16 * tt + i)] = a[i];
            __syncthreads();
            for (int e = t; e < N; e += N / 16) xb[e] = smt[TP_SWZ(e)];
            return;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = tp_mont(a[i], a[i], p, pn);
    } else if (UP) {
#pragma unroll
        for (int i = 0; i < 16; i++)
            a[i] = tp_twe(xb[st * (16 * tt + i)], cwi, q, col + st * (16 * tt + i),
                          (uint32_t)col * freq[16 * tt + i], p);
    } else {
        for (int e = t; e < N; e += N / 16) smt[TP_SWZ(e)] = xb[e];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = smt[TSI(16 * tt + i)];
    }
#pragma unroll
    for (int r = 0; r < 16; r += RL) tp_dit<RL>(a + r, q);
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
            tp_dit<16>(a, q);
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
    uint32_t c[2][RMAX], cs[2][RMAX], e[2][RMAX], es[2][RMAX];
} tp_rdft;

template <int R>
__device__ __forceinline__ void tp_dft_odd(uint32_t *a, const tp_rdft &W, int q) {
    constexpr int H = (R - 1) / 2;
    const uint32_t p = c_tp_p[q], p2 = 2 * p;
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
        o[R - k] = tp_r2(A - B + p2, p2);
    }
#pragma unroll
    for (int i = 0; i < R; i++) a[i] = o[i];
}

// k_tp<G, C, R>: k_ntt's kernel on 32-bit residues, one launch of the top group (C > 1, columns) or the low group (C = 1, blocks).
// w: planar transform data. dig: int64 digits read by a forward kernel that starts the transform
// (else NULL); entries at or above lim read as 0. tf/ti: level twiddles, tl entries per prime.
// cw/cwi: the top group's column twiddles w^(+-col*freq[rho]), freq: the frequency each of its
// rows ends up holding.
//
// R > 1 (top group only) fuses the radix-R stage in, saving a pass over the data each way: a
// block takes its C columns in all R slices (stride m2 = S*2^G), with a group of threads for each
// slice so the slices run side by side. Forward, it reads them, does
// the radix DFTs and twiddles (k_tp_radix_fwd's arithmetic) into shared memory, one region per
// slice, and runs each slice's columns from there. Inverse, each slice's columns end in shared
// memory, and the inverse radix stage (k_tp_radix_inv's) writes the result.
template <int G, int C, int R>
__global__ void __launch_bounds__((1 << (G - 4)) * C * R)
    k_tp(uint32_t *w, const uint64_t *dig, uint32_t P, const uint2 *tf, const uint2 *ti,
         uint32_t tl, tp_pow2 cw, tp_pow2 cwi, const uint32_t *freq, uint32_t S, int mode,
         uint32_t lim, tp_pow2 rt, tp_pow2 rti, tp_rdft W, tp_rdft Wi) {
    constexpr int N = 1 << G, SHW = N * C;  // shared words per slice
    constexpr int T1 = (N / 16) * C;        // threads per slice
    constexpr bool UP = C > 1;
    static_assert(R == 1 || UP, "the radix stage fuses into the top group only");
    extern __shared__ uint32_t smt[];
    const int q = blockIdx.y, sl = threadIdx.x / T1, t = threadIdx.x % T1, c = t % C, tt = t / C;
    const size_t st = UP ? S : 1, col = UP ? (size_t)(blockIdx.x % (S / C)) * C + c : 0;
    const size_t base0 = UP ? (size_t)(blockIdx.x / (S / C)) * ((size_t)S << G) + col
                            : (size_t)blockIdx.x * N;
    uint32_t *x = w + (size_t)q * P, *xb = x + base0;
    tf += (size_t)q * tl;
    ti += (size_t)q * tl;
    if constexpr (R == 1) {
        tp_cols<G, C, false>(smt, xb, dig ? dig + base0 : NULL, base0, col, st, tf, ti, cw, cwi,
                             freq, mode, lim, q, t);
    } else {
        const uint32_t p = c_tp_p[q];
        const size_t m2 = (size_t)S << G;  // base0 = col: the grid covers one slice
        if (mode != 1) {
            for (int i = sl; i < 16; i += R) {
                const int row = 16 * tt + i;
                const size_t j = base0 + st * row;
                uint32_t a[R];
#pragma unroll
                for (int s = 0; s < R; s++) {
                    const size_t g = s * m2 + j;
                    a[s] = dig ? (g < lim ? tp_from_digit(dig[g], p) : 0u) : x[g];
                }
                tp_dft_odd<R>(a, W, q);
                smt[tp_si<C>(row * C + c)] = a[0];
#pragma unroll
                for (int s = 1; s < R; s++)
                    smt[s * SHW + tp_si<C>(row * C + c)] =
                        tp_twe(a[s], rt, q, s * m2 + j, (uint32_t)(s * j), p);
            }
            __syncthreads();
        }
        tp_cols<G, C, true>(smt + sl * SHW, xb + sl * m2, NULL, base0 + sl * m2, col, st, tf, ti,
                            cw, cwi, freq, mode, lim, q, t);
        if (mode == 1) {
            __syncthreads();
            for (int i = sl; i < 16; i += R) {
                const int row = 16 * tt + i;
                const size_t j = base0 + st * row;
                uint32_t b[R];
                b[0] = smt[tp_si<C>(row * C + c)];
#pragma unroll
                for (int s = 1; s < R; s++)
                    b[s] = tp_twe(smt[s * SHW + tp_si<C>(row * C + c)], rti, q, s * m2 + j,
                                  (uint32_t)(s * j), p);
                tp_dft_odd<R>(b, Wi, q);
#pragma unroll
                for (int s = 0; s < R; s++) x[s * m2 + j] = b[s];
            }
        }
    }
}

// radix stage, forward: R values at stride m2 -> DFT -> twiddle w_P^(t*j) (rt: powers of w_P).
// dig as for k_tp.
template <int R>
__global__ void k_tp_radix_fwd(uint32_t *w, const uint64_t *dig, uint32_t P, uint32_t m2,
                               tp_pow2 rt, tp_rdft W, uint32_t lim) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = blockIdx.y;
    if (j >= m2) return;
    const uint32_t p = c_tp_p[q];
    uint32_t *x = w + (size_t)q * P;
    uint32_t a[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        size_t g = (size_t)i * m2 + j;
        a[i] = dig ? (g < lim ? tp_from_digit(dig[g], p) : 0u) : x[g];
    }
    tp_dft_odd<R>(a, W, q);
    x[j] = a[0];
#pragma unroll
    for (int t = 1; t < R; t++) x[(size_t)t * m2 + j] = tp_twe(a[t], rt, q, (size_t)t * m2 + j, t * j, p);
}
template <int R>
__global__ void k_tp_radix_inv(uint32_t *w, uint32_t P, uint32_t m2, tp_pow2 rti, tp_rdft W) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = blockIdx.y;
    if (j >= m2) return;
    const uint32_t p = c_tp_p[q];
    uint32_t *x = w + (size_t)q * P;
    uint32_t b[R];
    b[0] = x[j];
#pragma unroll
    for (int t = 1; t < R; t++)
        b[t] = tp_twe(x[(size_t)t * m2 + j], rti, q, (size_t)t * m2 + j, t * j, p);
    tp_dft_odd<R>(b, W, q);
#pragma unroll
    for (int i = 0; i < R; i++) x[(size_t)i * m2 + j] = b[i];
}

// x = x*y*2^-32 pointwise, both primes (the inverse column twiddles carry the 2^32)
__global__ void k_tp_pmul(uint32_t *x, const uint32_t *y, uint32_t P) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = blockIdx.y;
    if (i >= P) return;
    size_t o = (size_t)q * P + i;
    x[o] = tp_mont(x[o], y[o], c_tp_p[q], c_tp_pn[q]);
}

// The signed coefficient at j from its two residues (p0 < p1, so r0 < p1 and
// v = r0 + p0*((r1 - r0)/p0 mod p1) is in [0, p0*p1)), centred.
__device__ __forceinline__ int64_t tp_crt(const uint32_t *w, uint32_t P, size_t j, uint32_t inv,
                                          uint32_t invs) {
    const uint64_t M = (uint64_t)TP_P0 * TP_P1;
    uint32_t r0 = w[j], r1 = w[P + j];
    r0 = r0 >= TP_P0 ? r0 - TP_P0 : r0;
    r1 = r1 >= TP_P1 ? r1 - TP_P1 : r1;
    uint32_t h = tp_shoup(r1 - r0 + TP_P1, inv, invs, TP_P1);
    h = h >= TP_P1 ? h - TP_P1 : h;
    uint64_t v = r0 + (uint64_t)TP_P0 * h;
    return v > M / 2 ? (int64_t)(v - M) : (int64_t)v;
}
