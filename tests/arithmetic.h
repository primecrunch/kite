// The sums tests/test_arithmetic.c does with kite and tools/make_arithmetic.c with GMP: every operation
// kite has on a number, for 40 numbers k*2^n-1, with the value after each step hashed.
#pragma once

#include <stdint.h>

#include "start_value.h"

enum { TRIALS = 40, CHECKS = 28, VALUES = 4 };

// Four values, v[0] to v[3], and what can be done to them. check hashes v[i] as the next answer.
typedef struct {
    void (*random)(int i, uint64_t *state);  // v[i] = random_value of start_value.h
    void (*set)(int i, uint64_t value);
    void (*square)(int i, int count);
    void (*mul)(int i, int j);      // v[i] *= v[j]
    void (*mul_small)(int i, int m);
    void (*add)(int i, int j);
    void (*sub)(int i, int j);
    void (*pow)(int i, int j, uint64_t hi, uint64_t lo);  // v[i] = v[j]^(hi*2^64 + lo)
    void (*check)(int i, const char *what);
} operations;

typedef struct {
    uint32_t n, length, order;  // length 0: kite picks it. order is kite_opts.plan_order
    uint64_t k, state;
} trial;

static inline int is_length(uint32_t L) {
    static const uint32_t primes[] = {2, 3, 5, 7};
    for (int i = 0; i < 4; i++)
        while (L % primes[i] == 0) L /= primes[i];
    return L == 1;
}

static inline trial trial_number(int i) {
    trial t = {.state = (uint64_t)i + 1};
    t.k = (splitmix64(&t.state) % 10000) | 1;
    if (i == 0) t.k = 1;
    if (i == 1) t.k = 9357;
    t.n = 600 + (uint32_t)(splitmix64(&t.state) % (i < TRIALS / 2 ? 3000 : 60000));
    t.order = 1 + (uint32_t)i / 2 % 4;
    if (i % 2) {  // few bits a word, so that k spans several of the top ones
        t.length = (t.n / (6 + (uint32_t)(splitmix64(&t.state) % 6)) + 63) / 64 * 64;
        while (!is_length(t.length)) t.length += 64;
    }
    return t;
}

static inline void do_trial(const operations *op, uint64_t *state) {
    enum { X, Y, TWO };
    op->random(X, state);
    op->random(Y, state);
    op->check(X, "load");
    op->square(X, 20);
    op->check(X, "square");
    op->mul(X, Y);
    op->check(X, "mul");
    op->mul_small(X, 3);
    op->check(X, "mul_small");
    op->add(X, Y);
    op->square(X, 1);
    op->check(X, "add, square");
    op->sub(X, Y);
    op->check(X, "sub");
    op->set(TWO, 2);
    op->set(X, 4);
    for (int i = 0; i < 30; i++) op->square(X, 1), op->sub(X, TWO);
    op->check(X, "LLR steps");
    // a proof's lengths of exponent, short ones, and one too long for CUDA's graph
    uint64_t a = splitmix64(state), b = splitmix64(state), c = splitmix64(state), d = splitmix64(state);
    const uint64_t e[][2] = {{0, a | 1ull << 63}, {1, b}, {0, c >> 31 | 1}, {0, 1},
                             {0, 5},              {1, 0}, {3, ~0ull},       {d | 4, a}};
    for (int i = 0; i < 8; i++) {
        op->pow(X, Y, e[i][0], e[i][1]);
        op->check(X, "pow");
        op->mul(X, Y);  // the state is left fit for the next operation
        op->check(X, "pow, mul");
    }
    op->check(Y, "pow leaves y");
    op->set(X, 3);
    op->square(X, 30);
    op->check(X, "small start");
    op->square(X, 1);
    op->mul_small(X, -7);
    op->check(X, "mul_small by -7");
    op->set(X, 1);
    op->sub(X, TWO);
    op->check(X, "N - 1");
    op->square(X, 1);
    op->check(X, "N - 1 squared");
}
