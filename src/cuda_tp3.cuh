// Three-prime reduction, included by cuda.cu after k_reduce.
//
// With p2 = 420*2^21 + 1 beside the other two, coefficients may reach p0*p1*p2/2 = 2^88.4, so a
// digit holds 36 or 37 bits instead of 21 or 22: about 0.6 of the points, each in three residues
// instead of two. Whether that is less work depends on where n falls among the lengths r*2^m
// (cuda_init times both). Digits are 64-bit here and the reduction works in 128 bits.

__host__ __device__ constexpr uint32_t c3_pow(uint64_t a, uint32_t e, uint32_t p) {
    uint64_t r = 1;
    for (a %= p; e; e >>= 1, a = a * a % p)
        if (e & 1) r = r * a % p;
    return (uint32_t)r;
}
__host__ __device__ constexpr uint32_t c3_shoup(uint32_t w, uint32_t p) {
    return (uint32_t)(((uint64_t)w << 32) / p);
}
// The signed coefficient z from three residues in [0, 2p): z = r0 + p0*h1 + p0*p1*h2 with
// h1 = (r1 - r0)/p0 mod p1 and h2 = ((r2 - r0)/p0 - h1)/p1 mod p2, centred by taking h2 in
// (-p2/2, p2/2]. That is z centred, as size_use keeps |z| below 0.999*p0*p1*p2/2.
__device__ __forceinline__ s128 tp_crt3(uint32_t r0, uint32_t r1, uint32_t r2) {
    constexpr uint32_t i01 = c3_pow(TP_P0, TP_P1 - 2, TP_P1), i01s = c3_shoup(i01, TP_P1);
    constexpr uint32_t i02 = c3_pow(TP_P0, TP_P2 - 2, TP_P2), i02s = c3_shoup(i02, TP_P2);
    constexpr uint32_t i12 = c3_pow(TP_P1, TP_P2 - 2, TP_P2), i12s = c3_shoup(i12, TP_P2);
    constexpr uint64_t M01 = (uint64_t)TP_P0 * TP_P1;
    r0 = min(r0, r0 - TP_P0);
    r1 = min(r1, r1 - TP_P1);
    r2 = min(r2, r2 - TP_P2);
    uint32_t h1 = tp_shoup(r1 - r0 + TP_P1, i01, i01s, TP_P1);
    h1 = min(h1, h1 - TP_P1);
    uint32_t h2 = tp_shoup(r2 - r0 + 2 * TP_P2, i02, i02s, TP_P2);  // r0, h1 < 2*p2
    h2 = tp_shoup(h2 - h1 + 2 * TP_P2, i12, i12s, TP_P2);
    h2 = min(h2, h2 - TP_P2);
    const int64_t h = (int64_t)h2 - (h2 > TP_P2 / 2 ? (int64_t)TP_P2 : 0);
    const uint64_t lo = r0 + (uint64_t)TP_P0 * h1, a = M01 * (uint64_t)h, s = a + lo;
    return {s, __mul64hi((long long)M01, (long long)h) + (s < a)};
}

// k_reduce for three primes. Both halves of fold 1 go into one 128-bit value a digit,
// y_j = k*z_j + 2^d*z_(j+M) (below 2^119 + 2^125, as k < 2^30 and d < b <= 37), which is then cut
// into 4 balanced b-bit pieces, b >= 30. See k_reduce for the carry, the block order and fold 2.
__global__ void RED_BOUNDS
    k_reduce3(const uint32_t *w, uint32_t P, uint32_t M, uint32_t d, int64_t k, uint32_t b,
              uint64_t *rv, uint32_t lim, uint64_t n, int64_t *bcar, unsigned *flags,
              unsigned long long *ctr, int *err) {
    constexpr int NP = 4, W = RED_D + NP - 1;
    __shared__ uint64_t yl[RS(RED_H + RED_T)];
    __shared__ int64_t yh[RS(RED_H + RED_T)], wc[RED_N / 32];
    __shared__ unsigned long long tk;
    __shared__ bool last;
    const uint32_t t = threadIdx.x, lane = t & 31, nb = gridDim.x;
    if (t == 0) tk = atomicAdd(&ctr[0], 1ull);
    __syncthreads();
    const uint32_t blk = (uint32_t)(tk % nb);
    const unsigned gen = (unsigned)(tk / nb) + 1;
    const size_t base = (size_t)blk * RED_T;
    // y at shared e = RED_H + digit, and in a last round the RED_H digits below the block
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
        const uint32_t e = q < RED_D ? RED_H + t + q * RED_N : t;
        // residues of 0 give 0, so the digits that are off need no branch
        const s128 z = tp_crt3(a[q][0], a[q][1], a[q][2]), h = tp_crt3(a[q][3], a[q][4], a[q][5]);
        const s128 kz = {z.lo * (uint64_t)k, z.hi * k + (int64_t)__umul64hi(z.lo, (uint64_t)k)};
        // h * 2^d, d < 64 and may be 0
        const s128 hd = {h.lo << d, (int64_t)((uint64_t)h.hi << d | (h.lo >> 1) >> (63 - d))};
        const s128 y = s128_add(kz, hd);
        yl[RS(e)] = y.lo;
        yh[RS(e)] = y.hi;
    }
    __syncthreads();
    // This thread's RED_D digits: the pieces of y at them and the 3 below. u[RED_D..] are the
    // digits above, which only the block's top thread keeps (the check at lim). Then carried.
    const int64_t half = 1ll << (b - 1), B = 1ll << b, mask = B - 1;
    s128 bias = s128_of(half);  // half in each of the 3 low pieces
    bias = s128_add(bias, s128_shl(s128_of(half), b));
    bias = s128_add(bias, s128_shl(s128_of(half), 2 * b));
    const uint32_t m0 = RED_H + t * RED_D - (NP - 1);
    int64_t u[W];
#pragma unroll
    for (int i = 0; i < W; i++) u[i] = 0;
#pragma unroll
    for (int v = 0; v < W; v++) {
        s128 y = s128_add({yl[RS(m0 + v)], yh[RS(m0 + v)]}, bias);
#pragma unroll
        for (int i = 0; i < NP; i++) {
            const int o = v - (NP - 1) + i;
            if (o >= 0) u[o] += i < NP - 1 ? ((int64_t)y.lo & mask) - half : (int64_t)y.lo;
            y = {y.lo >> b | (uint64_t)y.hi << (64 - b), y.hi >> b};  // 0 < b < 64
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
    // Four pieces make a carry of at most 2 in size (the top piece may be larger only where the
    // digits above are zero), so it is added without splitting.
    if (c > 2 || c < -2) atomicOr(err, 16);
    u[0] += c;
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
