// The numbers the tests start from, the same in kite's tests and in the GMP programs that compute
// their answers.
#pragma once

#include <stddef.h>
#include <stdint.h>

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = *state += 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}

// The limbs start_value writes: as many as kite_limbs gives for the same n
#define START_LIMBS(n) (((size_t)(n) + 64 + 63) / 64)

// Random bits below 2^(n-1), so below k*2^n-1
static inline void random_value(uint64_t *l, uint64_t n, uint64_t *state) {
    for (size_t i = 0; i < START_LIMBS(n); i++) {
        uint64_t bit = 64 * (uint64_t)i;
        l[i] = splitmix64(state);
        if (bit >= n - 1) l[i] = 0;
        else if (bit + 64 > n - 1) l[i] &= (1ull << (n - 1 - bit)) - 1;
    }
}

// The same for the same k and n
static inline void start_value(uint64_t *l, uint64_t k, uint64_t n) {
    uint64_t state = k << 32 ^ n;
    random_value(l, n, &state);
}
