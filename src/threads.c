// Minimal fork-join thread pool. The caller participates as worker 0; the
// other workers spin briefly on a generation counter and then sleep on a
// condition variable, so idle pools do not burn CPU.
#include "threads.h"

#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <stdatomic.h>
#include <stdlib.h>

struct kite_pool {
    int n;
    pthread_t *th;
    _Atomic uint64_t gen;
    _Atomic int remaining;
    _Atomic int quit;
    kite_pool_fn fn;
    void *arg;
    pthread_mutex_t mu;
    pthread_cond_t cv;
};

typedef struct {
    kite_pool *p;
    int id;
} worker_arg;

#if defined(__aarch64__)
static inline uint64_t ticks(void) {
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}

static inline uint64_t tick_freq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline void spin_hint(void) { __asm__ volatile("yield"); }
#else
#include <time.h>
static inline uint64_t ticks(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint64_t tick_freq(void) { return 1000000000ull; }

#if defined(__x86_64__)
static inline void spin_hint(void) { __asm__ volatile("pause"); }
#else
static inline void spin_hint(void) {}
#endif
#endif

static void *worker(void *a) {
    worker_arg *wa = a;
    kite_pool *p = wa->p;
    int id = wa->id;
    free(wa);
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    uint64_t seen = 0, spin_ticks = tick_freq() / 200;  // spin ~5 ms before sleeping
    for (;;) {
        uint64_t g, t0 = ticks();
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&p->quit, memory_order_relaxed)) return NULL;
            if (ticks() - t0 < spin_ticks) {
                spin_hint();
                continue;
            }
            pthread_mutex_lock(&p->mu);
            while (atomic_load(&p->gen) == seen && !atomic_load(&p->quit))
                pthread_cond_wait(&p->cv, &p->mu);
            pthread_mutex_unlock(&p->mu);
            t0 = ticks();
        }
        seen = g;
        p->fn(p->arg, id, p->n);
        atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_acq_rel);
    }
}

kite_pool *kite_pool_new(int n) {
    if (n < 1) n = 1;
    kite_pool *p = calloc(1, sizeof *p);
    p->n = n;
#ifdef __APPLE__
    if (n > 1) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    p->th = calloc((size_t)n, sizeof(pthread_t));
    for (int i = 1; i < n; i++) {
        worker_arg *wa = malloc(sizeof *wa);
        wa->p = p;
        wa->id = i;
        pthread_create(&p->th[i], NULL, worker, wa);
    }
    return p;
}

void kite_pool_free(kite_pool *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    atomic_store(&p->quit, 1);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n; i++) pthread_join(p->th[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
    free(p->th);
    free(p);
}

int kite_pool_size(const kite_pool *p) { return p ? p->n : 1; }

void kite_pool_run(kite_pool *p, kite_pool_fn fn, void *arg) {
    if (!p || p->n == 1) {
        fn(arg, 0, 1);
        return;
    }
    p->fn = fn;
    p->arg = arg;
    atomic_store_explicit(&p->remaining, p->n - 1, memory_order_relaxed);
    pthread_mutex_lock(&p->mu);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    fn(arg, 0, p->n);
    while (atomic_load_explicit(&p->remaining, memory_order_acquire) != 0) spin_hint();
}
