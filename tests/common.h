// What the tests in C share. Include it first: plat.h has pthreads on Windows too.
#pragma once

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "kite.h"
#include "md5.h"
#include "plat.h"

static const struct {
    const char *name;
    kite_backend id;
} BACKENDS[] = {{"auto", KITE_BACKEND_AUTO}, {"ref", KITE_BACKEND_REF},   {"neon", KITE_BACKEND_NEON},
                {"sme", KITE_BACKEND_SME},   {"c2p", KITE_BACKEND_C2P},   {"cuda", KITE_BACKEND_CUDA},
                {"gwnum", KITE_BACKEND_GWNUM}};
enum { NBACKENDS = sizeof BACKENDS / sizeof BACKENDS[0], MAX_AT_ONCE = 64 };

// 0 if name is a backend's. Whether this build and machine have it is seen when a context is made.
static inline int parse_backend(const char *name, kite_backend *id) {
    for (int i = 0; i < NBACKENDS; i++)
        if (!strcmp(name, BACKENDS[i].name)) return *id = BACKENDS[i].id, 0;
    return -1;
}

static inline const char *backend_name(kite_backend id) {
    for (int i = 0; i < NBACKENDS; i++)
        if (BACKENDS[i].id == id) return BACKENDS[i].name;
    return "?";
}

// Whether the backend may have no FFT for this number at one of the lengths a test uses. "auto" always has
// one. gwnum refuses Mersenne numbers, and on AVX-512 it has no second or third length for a tiny n with a
// large k.
static inline int may_refuse(kite_backend id, uint64_t k, uint64_t n) {
    if (id == KITE_BACKEND_AUTO) return 0;
    if (id == KITE_BACKEND_GWNUM) return k == 1 || n < 600 || (k >> 24 && n < 2500);
    return n < 1500;
}

// The exit status for a machine without the engine, which ctest shows as skipped
enum { NO_ENGINE = 77 };

static inline int no_engine(kite_backend id) {
    kite_opts o = {.backend = id};
    kite_ctx *ctx = kite_ctx_new(1203, 90001, -1, &o);
    if (!ctx) printf("this build or machine has no %s\n", backend_name(id));
    else kite_ctx_free(ctx);
    return !ctx;
}

// Threads for one of kite's tests, no more than the cores: they wait for each other without sleeping, so with
// one too many each waits for a turn. GitHub's Macs have 3 cores, and took 18 minutes over test_repeat.
static inline uint32_t use_threads(uint32_t wanted) {
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    return cores > 0 && wanted > cores ? (uint32_t)cores : wanted;
}

static inline void run_threads(int count, void *(*worker)(void *)) {
    pthread_t t[MAX_AT_ONCE];
    if (count < 1) count = 1;
    if (count > MAX_AT_ONCE) count = MAX_AT_ONCE;
    for (int i = 0; i < count; i++) pthread_create(&t[i], NULL, worker, NULL);
    for (int i = 0; i < count; i++) pthread_join(t[i], NULL);
}

// MD5 of a number as 32-bit words, lowest first, without leading zeros: how GMP's answers were hashed
static inline void md5_of_limbs(const uint64_t *l, size_t limbs, char hex[33]) {
    size_t words = 2 * limbs;
    while (words && !(uint32_t)(l[(words - 1) / 2] >> (words % 2 ? 0 : 32))) words--;
    kite_md5_hex(l, 4 * words, hex);
}
