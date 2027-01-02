// Portability for the Windows build (clang-cl for the C sources, MSVC under nvcc for cuda.cu).
// On Windows: the pthread subset kite uses, on Win32 primitives (only NULL attributes are
// passed), clock_gettime, and file helpers. Elsewhere the POSIX calls themselves.
#ifndef KITE_PLAT_H
#define KITE_PLAT_H

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <errno.h>
#include <io.h>
#include <process.h>

typedef HANDLE pthread_t;
typedef SRWLOCK pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;
typedef INIT_ONCE pthread_once_t;
typedef SYNCHRONIZATION_BARRIER pthread_barrier_t;
typedef void pthread_attr_t;
typedef void pthread_mutexattr_t;
typedef void pthread_condattr_t;
typedef void pthread_barrierattr_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
#define PTHREAD_COND_INITIALIZER CONDITION_VARIABLE_INIT
#define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT

static inline int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a) {
    (void)a;
    InitializeSRWLock(m);
    return 0;
}
static inline int pthread_mutex_destroy(pthread_mutex_t *m) {
    (void)m;
    return 0;
}
static inline int pthread_mutex_lock(pthread_mutex_t *m) {
    AcquireSRWLockExclusive(m);
    return 0;
}
static inline int pthread_mutex_unlock(pthread_mutex_t *m) {
    ReleaseSRWLockExclusive(m);
    return 0;
}

static inline int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a) {
    (void)a;
    InitializeConditionVariable(c);
    return 0;
}
static inline int pthread_cond_destroy(pthread_cond_t *c) {
    (void)c;
    return 0;
}
static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) {
    return SleepConditionVariableSRW(c, m, INFINITE, 0) ? 0 : EINVAL;
}
static inline int pthread_cond_signal(pthread_cond_t *c) {
    WakeConditionVariable(c);
    return 0;
}
static inline int pthread_cond_broadcast(pthread_cond_t *c) {
    WakeAllConditionVariable(c);
    return 0;
}

#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 1
typedef int clockid_t;
static inline int clock_gettime(clockid_t id, struct timespec *ts) {
    if (id == CLOCK_REALTIME) return timespec_get(ts, TIME_UTC) ? 0 : -1;
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    ts->tv_sec = (time_t)(c.QuadPart / f.QuadPart);
    ts->tv_nsec = (long)((c.QuadPart % f.QuadPart) * 1000000000 / f.QuadPart);
    return 0;
}

// abs is a CLOCK_REALTIME time, as with POSIX
static inline int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *abs) {
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    double ms = (double)(abs->tv_sec - now.tv_sec) * 1e3 + (abs->tv_nsec - now.tv_nsec) / 1e6;
    DWORD wait = ms <= 0 ? 0 : (DWORD)(ms + 1);
    if (SleepConditionVariableSRW(c, m, wait, 0)) return 0;
    return GetLastError() == ERROR_TIMEOUT ? ETIMEDOUT : EINVAL;
}

typedef struct {
    void *(*fn)(void *);
    void *arg;
} plat_thread_start;
static inline unsigned __stdcall plat_thread_main(void *p) {
    plat_thread_start s = *(plat_thread_start *)p;
    free(p);
    s.fn(s.arg);
    return 0;
}
static inline int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    (void)a;
    plat_thread_start *s = (plat_thread_start *)malloc(sizeof *s);
    if (!s) return EAGAIN;
    s->fn = fn;
    s->arg = arg;
    uintptr_t h = _beginthreadex(NULL, 0, plat_thread_main, s, 0, NULL);
    if (!h) {
        free(s);
        return EAGAIN;
    }
    *t = (HANDLE)h;
    return 0;
}
static inline int pthread_join(pthread_t t, void **ret) {
    if (ret) *ret = NULL;  // kite never asks for a thread's return value
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
    return 0;
}
static inline int pthread_detach(pthread_t t) {
    CloseHandle(t);
    return 0;
}

static inline BOOL CALLBACK plat_once_main(PINIT_ONCE o, PVOID fn, PVOID *ctx) {
    (void)o;
    (void)ctx;
    ((void (*)(void))fn)();
    return TRUE;
}
static inline int pthread_once(pthread_once_t *o, void (*fn)(void)) {
    InitOnceExecuteOnce(o, plat_once_main, (PVOID)fn, NULL);
    return 0;
}

static inline int pthread_barrier_init(pthread_barrier_t *b, const pthread_barrierattr_t *a, unsigned n) {
    (void)a;
    return InitializeSynchronizationBarrier(b, (LONG)n, -1) ? 0 : EINVAL;
}
static inline int pthread_barrier_wait(pthread_barrier_t *b) {
    EnterSynchronizationBarrier(b, 0);
    return 0;
}
static inline int pthread_barrier_destroy(pthread_barrier_t *b) {
    DeleteSynchronizationBarrier(b);
    return 0;
}

// rename tmp over path, replacing it if it exists (rename does not on Windows)
static inline int plat_replace(const char *tmp, const char *path) {
    return MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
}
static inline int plat_fsync(FILE *f) { return _commit(_fileno(f)); }
static inline int plat_mkdir(const char *path) { return _mkdir(path); }
static inline void plat_sleep_ms(unsigned ms) { Sleep(ms); }
static inline long plat_cores(void) { return (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS); }
static inline void plat_setenv(const char *name, const char *value) { _putenv_s(name, value); }
// the user's home directory: HOME if set, else USERPROFILE
static inline const char *plat_home(void) {
    const char *h = getenv("HOME");
    return h && *h ? h : getenv("USERPROFILE");
}

#else  // POSIX

#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int plat_replace(const char *tmp, const char *path) { return rename(tmp, path); }
static inline int plat_fsync(FILE *f) { return fsync(fileno(f)); }
static inline int plat_mkdir(const char *path) { return mkdir(path, 0755); }
static inline void plat_sleep_ms(unsigned ms) { usleep(ms * 1000u); }
static inline long plat_cores(void) { return sysconf(_SC_NPROCESSORS_ONLN); }
static inline const char *plat_home(void) { return getenv("HOME"); }
static inline void plat_setenv(const char *name, const char *value) { setenv(name, value, 1); }

#endif

#endif
