// Three-prime CRT and reduction, included by cuda.cu after k_reduce (prototype).

// ---- three primes -------------------------------------------------------------------------------

__host__ __device__ constexpr uint32_t c3_pow(uint64_t a, uint32_t e, uint32_t p) {
    uint64_t r = 1;
    for (a %= p; e; e >>= 1, a = a * a % p)
        if (e & 1) r = r * a % p;
    return (uint32_t)r;
}
__host__ __device__ constexpr uint32_t c3_shoup(uint32_t w, uint32_t p) { return (uint32_t)(((uint64_t)w << 32) / p); }
// The signed coefficient from three residues in [0, 2p), centred: |z| < p0*p1*p2/2 = 2^88.4.
// v = r0 + p0*h1 + p0*p1*h2 with h1 = (r1 - r0)/p0 mod p1 and h2 = ((r2 - r0)/p0 - h1)/p1 mod p2.
__device__ __forceinline__ __int128 tp_crt3(uint32_t r0, uint32_t r1, uint32_t r2) {
    constexpr uint32_t i01 = c3_pow(TP_P0, TP_P1 - 2, TP_P1), i01s = c3_shoup(i01, TP_P1);
    constexpr uint32_t i02 = c3_pow(TP_P0, TP_P2 - 2, TP_P2), i02s = c3_shoup(i02, TP_P2);
    constexpr uint32_t i12 = c3_pow(TP_P1, TP_P2 - 2, TP_P2), i12s = c3_shoup(i12, TP_P2);
    constexpr uint64_t M01 = (uint64_t)TP_P0 * TP_P1;
    constexpr unsigned __int128 M = (unsigned __int128)M01 * TP_P2;
    r0 = min(r0, r0 - TP_P0);
    r1 = min(r1, r1 - TP_P1);
    r2 = min(r2, r2 - TP_P2);
    uint32_t h1 = tp_shoup(r1 - r0 + TP_P1, i01, i01s, TP_P1);
    h1 = min(h1, h1 - TP_P1);
    uint32_t h2 = tp_shoup(r2 - r0 + 2 * TP_P2, i02, i02s, TP_P2);  // r0 < 2*p2
    h2 = tp_shoup(h2 - h1 + 2 * TP_P2, i12, i12s, TP_P2);
    h2 = min(h2, h2 - TP_P2);
    const uint64_t lo = r0 + (uint64_t)TP_P0 * h1;
    const unsigned __int128 v = (unsigned __int128)M01 * h2 + lo;
    // centred by h2 alone: M/2 falls inside one value of h2, so compare the whole there
    return v > M / 2 ? (__int128)(v - M) : (__int128)v;
}
// NP balanced b-bit pieces of a 128-bit z, NP*b covering its bits (red_pieces)
template <int NP>
__device__ __forceinline__ void red_pieces3(__int128 z, uint32_t b, __int128 bias, int64_t *p) {
    const int64_t half = 1ll << (b - 1), mask = (1ll << b) - 1;
    z += bias;
#pragma unroll
    for (int i = 0; i < NP - 1; i++) {
        p[i] = ((int64_t)z & mask) - half;
        z >>= b;
    }
    p[NP - 1] = (int64_t)z;
}
// k_reduce for three primes: b is 30 to 37, digits are 64-bit and coefficients 128-bit. Fold 1's
// 2^d*H is taken by shifting H before it is cut (4 pieces), k*Lo by multiplying the 3 pieces of
// Lo, so with k*2^b < 2^60 (choose_size) a digit's sum fits in int64. See k_reduce for the rest.
__global__ void RED_BOUNDS
    k_reduce3(const uint32_t *w, uint32_t P, uint32_t M, uint32_t d, int64_t k, uint32_t b,
              uint64_t *rv, uint32_t lim, uint64_t n, int64_t *bcar, unsigned *flags,
              unsigned long long *ctr, int *err) {
    constexpr int NPL = 3, NP = 4, W = RED_D + NP - 1;
    __shared__ __int128 zl[RS(RED_H + RED_T)], zh[RS(RED_H + RED_T)];
    __shared__ int64_t wc[RED_N / 32];
    __shared__ unsigned long long tk;
    __shared__ bool last;
    const uint32_t t = threadIdx.x, lane = t & 31, nb = gridDim.x;
    if (t == 0) tk = atomicAdd(&ctr[0], 1ull);
    __syncthreads();
    const uint32_t blk = (uint32_t)(tk % nb);
    const unsigned gen = (unsigned)(tk / nb) + 1;
    const size_t base = (size_t)blk * RED_T;
    uint32_t a[RED_D + 1][6];
    bool lo_on[RED_D + 1], hi_on[RED_D + 1];
#pragma unroll
    for (int q = 0; q <= RED_D; q++) {
        bool on = q < RED_D || (t < RED_H && blk > 0);
        size_t j = base + (q < RED_D ? t + q * RED_N : t) - (q < RED_D ? 0 : RED_H);
        lo_on[q] = on && j < M;
        hi_on[q] = on && j + M < P;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            a[q][i] = lo_on[q] ? w[(size_t)i * P + j] : 0;
            a[q][3 + i] = hi_on[q] ? w[(size_t)i * P + j + M] : 0;
        }
    }
#pragma unroll
    for (int q = 0; q <= RED_D; q++) {
        if (q == RED_D && t >= RED_H) break;
        uint32_t e = q < RED_D ? RED_H + t + q * RED_N : t;
        zl[RS(e)] = lo_on[q] ? tp_crt3(a[q][0], a[q][1], a[q][2]) : (__int128)0;
        zh[RS(e)] = hi_on[q] ? tp_crt3(a[q][3], a[q][4], a[q][5]) << d : (__int128)0;
    }
    __syncthreads();
    const int64_t half = 1ll << (b - 1), B = 1ll << b;
    const __int128 bl = (__int128)half | (__int128)half << b, bh = bl | (__int128)half << 2 * b;
    const uint32_t m0 = RED_H + t * RED_D - (NP - 1);
    int64_t u[W];
#pragma unroll
    for (int i = 0; i < W; i++) u[i] = 0;
#pragma unroll
    for (int v = 0; v < W; v++) {
        int64_t pl[NPL], ph[NP];
        red_pieces3<NPL>(zl[RS(m0 + v)], b, bl, pl);
        red_pieces3<NP>(zh[RS(m0 + v)], b, bh, ph);
#pragma unroll
        for (int i = 0; i < NP; i++) {
            int o = v - (NP - 1) + i;
            if (o >= 0) u[o] += (i < NPL ? k * pl[i < NPL ? i : 0] : 0) + ph[i];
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
        if (base + RED_T >= lim) {
            int64_t nz = 0;
#pragma unroll
            for (int q = RED_D; q < W; q++) {
                int64_t x = u[q] + c;
                c = (x + half) >> b;
                nz |= x - c * B;
            }
            if (nz || c) atomicOr(err, 1);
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
    ulonglong2 *o = (ulonglong2 *)(rv + base + t * RED_D);
    o[0] = make_ulonglong2((uint64_t)u[0], (uint64_t)u[1]);
    o[1] = make_ulonglong2((uint64_t)u[2], (uint64_t)u[3]);
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(&ctr[1], 1ull) % nb == nb - 1;
    __syncthreads();
    if (last && t < 32) {
        __threadfence();
        fold2_warp(rv, lim, M, b, d, n, k, err);
    }
}
