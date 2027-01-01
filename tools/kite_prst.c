// kite-prst: a slice of PRST's command line (Fermat tests and proofs of k*2^n-1), on kite.
// See docs/prst-compat.md. Anything outside that slice (other forms and options) goes to PRST:
// $KITE_PRST, or `prst` next to this binary.
#ifdef __linux__
#define _GNU_SOURCE  // syncfs
#endif
#ifdef _WIN32
// Winsock has AF_UNIX stream sockets since Windows 10 1803, so host mode keeps its protocol
#include <winsock2.h>
#include <afunix.h>
#endif
#include <inttypes.h>
#include <math.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <libgen.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "internal.h"
#include "kite.h"
#include "plat.h"
#include "prstproof.h"

#ifdef _WIN32
typedef SSIZE_T ssize_t;
#define poll WSAPoll
#define getcwd _getcwd
// a SOCKET is a handle, and fits the int that holds it here
static void sock_close(int fd) { closesocket((SOCKET)fd); }
#else
static void sock_close(int fd) { close(fd); }
#endif

// a receive timeout on a socket, 0 for none (Windows takes milliseconds, POSIX a timeval)
static void sock_recv_timeout(int fd, int secs) {
#ifdef _WIN32
    DWORD ms = (DWORD)secs * 1000;
    setsockopt((SOCKET)fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms, sizeof ms);
#else
    struct timeval tv = {secs, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
}

#define PROGRESS_BLANK "                                                                      "

// ---- sessions --------------------------------------------------------------------------------
//
// A session is one test's output, files and stop flag. A plain run has one: stdio and the
// current directory. In host mode (-host, see the end of the file) several tests run at once,
// one thread each, and each session sends its output back over its client's socket and keeps
// its files in the client's directory.

#define WQ 256  // proof point writes queued (a Gerbicz round releases ~128 points at once)
typedef struct {
    char path[1200];
    int32_t iter;
    pp_giant g;
} wjob;
typedef struct {
    int fd;                   // the client's socket in host mode, else -1 (stdio)
    char dir[1100];           // prefix for every file the test writes: "" or "<cwd>/"
    volatile int abort_flag;  // stop: checkpoint and return
    int progress_pending;     // a progress reading is on screen without a line end
    int done;                 // the test has returned (host mode: ends the stop watcher)
    pthread_mutex_t send_mu;  // frames from the test and its point writer
    // proof point writer (write_point)
    pthread_mutex_t mu;
    pthread_cond_t cv;  // queue changed: a job arrived, one finished, or stop
    wjob *q;
    int head, count, busy, stop, err, started;
    int left;  // host mode: the client's connection has closed (host_client_left called)
    uint32_t fpP;
    char unsynced[1200];  // a point written since the last points_sync, "" if none (Linux)
    pthread_t th;
} sess;
static sess plain_sess = {.fd = -1,
                          .send_mu = PTHREAD_MUTEX_INITIALIZER,
                          .mu = PTHREAD_MUTEX_INITIALIZER,
                          .cv = PTHREAD_COND_INITIALIZER};
static _Thread_local sess *S = &plain_sess;

static void on_signal(int sig) {
    (void)sig;
    plain_sess.abort_flag = 1;
}

static int send_all(int fd, const void *p, size_t n) {
    const char *c = p;
    while (n) {
        ssize_t k = send(fd, c, n, 0);
        if (k <= 0) return -1;
        c += k;
        n -= (size_t)k;
    }
    return 0;
}

// Host-mode frames: a type byte ('o' stdout, 'e' stderr, 'x' exit status), a little-endian
// 32-bit length, the bytes.
static void send_frame(int fd, char type, const void *p, uint32_t n) {
    unsigned char h[5] = {(unsigned char)type, n & 255, (n >> 8) & 255, (n >> 16) & 255, n >> 24};
    if (send_all(fd, h, 5) == 0 && n) send_all(fd, p, n);
}

// stream 1 stdout, 2 stderr
static void emit(int stream, const char *p, size_t n) {
    if (S->fd < 0) {
        FILE *f = stream == 2 ? stderr : stdout;
        fwrite(p, 1, n, f);
        fflush(f);
        return;
    }
    pthread_mutex_lock(&S->send_mu);
    send_frame(S->fd, stream == 2 ? 'e' : 'o', p, (uint32_t)n);
    pthread_mutex_unlock(&S->send_mu);
}
static void vemit(int stream, const char *fmt, va_list ap) {
    char buf[4096];
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    if (n > (int)sizeof buf - 1) n = (int)sizeof buf - 1;
    if (n > 0) emit(stream, buf, (size_t)n);
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Print a full line, first clearing a progress reading the way PRST does.
static void out(const char *fmt, ...) {
    if (S->progress_pending) {
        emit(1, PROGRESS_BLANK "\r", strlen(PROGRESS_BLANK "\r"));
        S->progress_pending = 0;
    }
    va_list ap;
    va_start(ap, fmt);
    vemit(1, fmt, ap);
    va_end(ap);
}

static void errf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vemit(2, fmt, ap);
    va_end(ap);
}

static void result_save(const char *fmt, ...) {
    char path[1200];
    snprintf(path, sizeof path, "%sresult.txt", S->dir);
    FILE *f = fopen(path, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fclose(f);
}

static int self_path(char *buf, size_t len, const char *argv0);

static void hand_to_prst(char **argv) {
    const char *env = getenv("KITE_PRST");
    char path[4096];
    if (env && *env) {
        snprintf(path, sizeof path, "%s", env);
    } else {
        char self[4096];
        if (self_path(self, sizeof self, argv[0])) snprintf(self, sizeof self, "%s", argv[0]);
        char *slash = strrchr(self, '/');
#ifdef _WIN32
        char *bs = strrchr(self, '\\');
        if (!slash || (bs && bs > slash)) slash = bs;
        const char *name = "prst.exe";
#else
        const char *name = "prst";
#endif
        if (slash) slash[1] = 0;
        else self[0] = 0;
        snprintf(path, sizeof path, "%s%s", self, name);
    }
    argv[0] = path;
#ifdef _WIN32
    // Windows has no exec: execv starts a new process and ends this one, so whoever waits on
    // kite-prst would see it exit at once. Run PRST and exit with its status instead.
    intptr_t rc = _spawnv(_P_WAIT, path, (const char *const *)argv);
    if (rc >= 0) exit((int)rc);
#else
    execv(path, argv);
#endif
    fprintf(stderr, "kite-prst: cannot run PRST at %s for this test\n", path);
    exit(2);
}

typedef struct {
    char expr[128];
    uint64_t k, n;
    uint32_t a;
    int threads;
    double progress_secs;
    double write_secs;  // unverified checkpoint interval
    int fermat, fft_info, version, llr;
    int proof_op;  // 0 none, 1 save, 2 build, 3 cert
    int proof_count, proof_keep;
    const char *cert_path;
} args;

static int parse_expr(args *A, const char *s) {
    unsigned long long k, n;
    int used = 0;
    if (sscanf(s, "%llu*2^%llu-1%n", &k, &n, &used) != 2 || s[used] != 0) return -1;
    if (k == 0 || k % 2 == 0 || n < 2) return -1;
    snprintf(A->expr, sizeof A->expr, "%s", s);
    A->k = k;
    A->n = n;
    return 0;
}

// Returns 0 if handled by kite-prst, 1 to hand to PRST, -1 on a usage error.
static int parse(args *A, int argc, char **argv) {
    memset(A, 0, sizeof *A);
    A->a = 3;
    A->threads = 1;
    A->progress_secs = 10;
    A->write_secs = 60;
    int have_expr = 0;
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define NEXT (i + 1 < argc ? argv[++i] : "")
        if (!strcmp(s, "-v")) {
            A->version = 1;
        } else if (!strcmp(s, "-d") || !strcmp(s, "-q")) {
        } else if (!strcmp(s, "-t")) {
            A->threads = atoi(NEXT);
        } else if (!strcmp(s, "-cpu")) {
            (void)NEXT;  // kite picks its own kernels
        } else if (!strcmp(s, "-fermat")) {
            A->fermat = 1;
            if (i + 2 < argc && !strcmp(argv[i + 1], "a")) {
                i++;
                A->a = (uint32_t)strtoul(NEXT, NULL, 10);
            }
        } else if (!strcmp(s, "-time")) {
            // PRST's -time [write <sec>] [progress <sec>] [coarse]; write sets how often the
            // unverified checkpoint is saved
            int any = 0;
            for (;;) {
                if (i + 2 < argc && !strcmp(argv[i + 1], "write")) {
                    i++;
                    A->write_secs = atof(NEXT);
                } else if (i + 2 < argc && !strcmp(argv[i + 1], "progress")) {
                    i++;
                    A->progress_secs = atof(NEXT);
                } else if (i + 1 < argc && !strcmp(argv[i + 1], "coarse")) {
                    i++;
                } else {
                    break;
                }
                any = 1;
            }
            if (!any) return 1;
        } else if (!strcmp(s, "-fft")) {
            if (!strcmp(NEXT, "info")) A->fft_info = 1;
            else return 1;
        } else if (!strcmp(s, "-proof")) {
            const char *op = NEXT;
            if (!strcmp(op, "save") || !strcmp(op, "build")) {
                A->proof_op = op[0] == 's' ? 1 : 2;
                A->proof_count = atoi(NEXT);
                if (A->proof_count < 2 || (A->proof_count & (A->proof_count - 1))) {
                    fprintf(stderr, "proof count is not a power of 2.\n");
                    return -1;
                }
                if (i + 1 < argc && !strcmp(argv[i + 1], "keep")) {
                    A->proof_keep = 1;
                    i++;
                }
            } else if (!strcmp(op, "cert")) {
                A->proof_op = 3;
                A->cert_path = NEXT;
            } else {
                return 1;
            }
        } else if (s[0] == '-') {
            return 1;  // an option outside the supported slice
        } else if (!have_expr) {
            if (parse_expr(A, s)) return 1;
            have_expr = 1;
        } else {
            return 1;
        }
#undef NEXT
    }
    if (A->version) return 0;
    if (!have_expr) return -1;
    if (A->proof_op == 3) return 0;
    if (!A->fermat) {  // PRST's default test for k*2^n-1: Morrison (LLR)
        if (A->fft_info || A->proof_op) return 1;
        A->llr = 1;
        return 0;
    }
    if (A->a < 2) return -1;
    return 0;
}

static void fft_label(uint32_t L, char *buf, size_t len) {
    if (L % (1u << 20) == 0) snprintf(buf, len, "%uM", L >> 20);
    else if (L % 1024 == 0) snprintf(buf, len, "%uK", L >> 10);
    else snprintf(buf, len, "%u", L);
}

// edge: the FFT length kite_prp chooses (at the round-off limit, with careful redos)
// KITE_BACKEND=cuda (or ref, c2p, neon, sme) picks the arithmetic; the default is the
// platform's fastest CPU backend.
static kite_backend env_backend(void) {
    const char *s = getenv("KITE_BACKEND");
    if (!s || !*s) return KITE_BACKEND_AUTO;
    if (!strcmp(s, "cuda")) return KITE_BACKEND_CUDA;
    if (!strcmp(s, "ref")) return KITE_BACKEND_REF;
    if (!strcmp(s, "c2p")) return KITE_BACKEND_C2P;
    if (!strcmp(s, "neon")) return KITE_BACKEND_NEON;
    if (!strcmp(s, "sme")) return KITE_BACKEND_SME;
    fprintf(stderr, "kite-prst: unknown KITE_BACKEND %s\n", s);
    exit(2);
}

static kite_ctx *open_ctx(const args *A, kite_opts *o, int edge) {
    memset(o, 0, sizeof *o);
    o->backend = env_backend();
    o->threads = A->threads > 1 ? (uint32_t)A->threads : 1;
    o->edge = (uint32_t)edge;
    return kite_ctx_new(A->k, A->n, -1, o);
}

static kite_ctx *open_ctx_variant(const args *A, kite_opts *o, uint32_t variant) {
    memset(o, 0, sizeof *o);
    o->backend = env_backend();
    o->threads = A->threads > 1 ? (uint32_t)A->threads : 1;
    o->variant = variant;
    return kite_ctx_new(A->k, A->n, -1, o);
}

// For a proof step that returned PP_ROUNDOFF: frees ctx and opens the next FFT length. NULL if there
// is none.
static kite_ctx *longer_ctx(const args *A, kite_opts *o, kite_ctx *ctx) {
    o->fft_len = kite_next_fft_len(kite_fft_len(ctx) + 1);
    kite_ctx_free(ctx);
    return o->fft_len ? kite_ctx_new(A->k, A->n, -1, o) : NULL;
}

// Checks the products just saved under prefix, as the server's check will: build the certificate
// from them and verify it, both at the given variant, so on CUDA in other arithmetic than the
// compression's. 0 if the certificate verifies, 1 if not, -1 if it could not be run. Leaves the
// points and products; removes the certificate it wrote.
static int check_products(const args *A, const char *prefix, uint32_t variant) {
    kite_opts o;
    kite_ctx *ctx = open_ctx_variant(A, &o, variant);
    if (!ctx) return -1;
    uint64_t built = 0, verified = 0;
    uint32_t M = 0;
    char cert[1300];
    snprintf(cert, sizeof cert, "%s.cert", prefix);
    int rc = pp_build_cert(ctx, A->k, A->n, A->a, A->proof_count, prefix, 1, &built) ? -1
           : pp_verify_cert(ctx, A->k, A->n, cert, &verified, &M) ? -1
           : verified != built;
    remove(cert);
    if (rc) kite_ctx_distrust(ctx);
    kite_ctx_free(ctx);
    return rc;
}

static void remove_products(const char *prefix, int count) {
    for (int i = 0; (1 << i) < count; i++) {
        char path[1300];
        snprintf(path, sizeof path, "%s.prod.%d", prefix, i);
        remove(path);
        snprintf(path, sizeof path, "%s.prod.%d.md5", prefix, i);
        remove(path);
    }
}

static void remove_points(const char *prefix, int count) {
    for (int i = 1; i < count; i++) {
        char path[1300];
        snprintf(path, sizeof path, "%s.proof.%d", prefix, i);
        remove(path);
        snprintf(path, sizeof path, "%s.proof.%d.md5", prefix, i);
        remove(path);
    }
}

static void announce_fft(const args *A, kite_ctx *ctx) {
    char lab[32];
    fft_label(kite_transform_len(ctx), lab, sizeof lab);
    (void)A;
    uint32_t primes = kite_transform_primes(ctx);  // 0 on a CPU
    // The primecrunch client recognises the line by "Using ... FFT length", so an NTT is called one too
    if (primes) out("Using CUDA FFT length %s, %u prime%s.\n", lab, primes, primes == 1 ? "" : "s");
    else out("Using NEON FFT length %s.\n", lab);
}

// ---- Fermat test with optional proof points -------------------------------------------

typedef struct {
    const args *A;
    double t0, last;
    uint64_t last_iter;
    char prefix[1200];  // the session's directory and prst_<fingerprint>
    uint32_t fpP;
    uint32_t *pos;
    size_t nlimbs;
    int run;  // LLR: 0, or 1-2 while confirming a composite result
} run_state;

static void show_progress(run_state *R, uint64_t iter, double pct) {
    double t = now();
    if (t - R->last < R->A->progress_secs) return;
    double per_op = iter > R->last_iter ? (t - R->last) * 1e3 / (double)(iter - R->last_iter) : 0;
    char buf[256];
    int k = snprintf(buf, sizeof buf, "%s%s %.1f%% done, time per op: %.3f ms. \r",
                     S->progress_pending ? PROGRESS_BLANK "\r" : "", R->A->expr, pct, per_op);
    if (k > (int)sizeof buf - 1) k = (int)sizeof buf - 1;
    emit(1, buf, (size_t)k);
    S->progress_pending = 1;
    R->last = t;
    R->last_iter = iter;
}

static void progress(void *arg, uint64_t iter, uint64_t n, double maxerr) {
    (void)maxerr;
    show_progress(arg, iter, 100.0 * (double)iter / (double)n);
}

// Proof points are written by a background thread. kite_prp calls points_sync before each
// checkpoint, verified or not, which waits for the queue and makes the files durable, so a
// checkpoint never covers a point that is not on disk.
//
// On Linux the points are written without fsync and points_sync makes them durable with one
// syncfs. An fsync per file (and per .md5) is ~1000 a test, and on a cloud volume each can take a
// large part of a second: an A4000 host with 4 tests sat idle 58% of a benchmark, every test
// waiting in points_sync for a full queue at once. One syncfs costs the bytes, not the round
// trips. Elsewhere (macOS: fsync does not reach the platter, so it is cheap) each file is synced.
#ifdef __linux__
#define POINTS_SYNCFS 1
#else
#define POINTS_SYNCFS 0
#endif
static void *writer(void *arg) {
    sess *w = arg;
    S = w;  // its messages go to the session's output
    pthread_mutex_lock(&w->mu);
    for (;;) {
        while (!w->count && !w->stop) pthread_cond_wait(&w->cv, &w->mu);
        if (!w->count) break;
        wjob j = w->q[w->head];
        w->head = (w->head + 1) % WQ;
        w->count--;
        w->busy = 1;
        pthread_mutex_unlock(&w->mu);
        int rc = POINTS_SYNCFS ? pp_write_unsynced(j.path, PP_TYPE_VALUE, w->fpP, j.iter, &j.g, 1)
                               : pp_write(j.path, PP_TYPE_VALUE, w->fpP, j.iter, &j.g, 1);
        if (rc) out("Write to %s failed.\n", j.path);
        free(j.g.w);
        pthread_mutex_lock(&w->mu);
        w->busy = 0;
        if (rc) w->err = 1;
        else if (POINTS_SYNCFS) snprintf(w->unsynced, sizeof w->unsynced, "%s", j.path);
        pthread_cond_broadcast(&w->cv);
    }
    pthread_mutex_unlock(&w->mu);
    return NULL;
}

// wait until every queued point is written and durable; non-zero if any write failed
static int writer_sync(sess *w) {
    pthread_mutex_lock(&w->mu);
    while (w->count || w->busy) pthread_cond_wait(&w->cv, &w->mu);
    int err = w->err;
    char path[sizeof w->unsynced];
    snprintf(path, sizeof path, "%s", w->unsynced);
    w->unsynced[0] = 0;
    pthread_mutex_unlock(&w->mu);
#if POINTS_SYNCFS
    // syncfs flushes the whole file system the points are on, their .md5s and renames included
    if (!err && path[0]) {
        int fd = open(path, O_RDONLY);
        if (fd < 0 || syncfs(fd)) {
            out("Sync of %s failed.\n", path);
            err = 1;
        }
        if (fd >= 0) close(fd);
    }
#endif
    return err;
}
static int points_sync(void *arg) {
    (void)arg;
    return writer_sync(S);
}

static int writer_stop(sess *w) {
    if (!w->started) return 0;
    int err = writer_sync(w);
    pthread_mutex_lock(&w->mu);
    w->stop = 1;
    pthread_cond_broadcast(&w->cv);
    pthread_mutex_unlock(&w->mu);
    pthread_join(w->th, NULL);
    w->started = 0;
    free(w->q);
    w->q = NULL;
    return err;
}

static int write_point(void *arg, uint32_t index, uint64_t iter, const uint64_t *limbs) {
    run_state *R = arg;
    // a full-length value; trimmed to PRST's giant form
    size_t nl = R->nlimbs;
    wjob j;
    j.g.w = malloc(nl * 8);
    for (size_t i = 0; i < nl; i++) {
        j.g.w[2 * i] = (uint32_t)limbs[i];
        j.g.w[2 * i + 1] = (uint32_t)(limbs[i] >> 32);
    }
    j.g.len = (int32_t)(2 * nl);
    while (j.g.len > 0 && j.g.w[j.g.len - 1] == 0) j.g.len--;
    int pl = snprintf(j.path, sizeof j.path, "%s.proof.%u", R->prefix, index);
    if (pl < 0 || (size_t)pl >= sizeof j.path) {  // a cut-off name would be another file
        free(j.g.w);
        return -1;
    }
    j.iter = (int32_t)iter;
    sess *w = S;
    pthread_mutex_lock(&w->mu);
    if (!w->started) {
        w->fpP = R->fpP;
        w->stop = w->err = w->head = w->count = w->busy = 0;
        w->unsynced[0] = 0;
        w->q = malloc(WQ * sizeof *w->q);
        w->started = w->q && !pthread_create(&w->th, NULL, writer, w);
    }
    while (w->started && w->count == WQ) pthread_cond_wait(&w->cv, &w->mu);
    int err = w->err;
    if (!err && w->started) {
        w->q[(w->head + w->count) % WQ] = j;
        w->count++;
        pthread_cond_broadcast(&w->cv);
    }
    int started = w->started;
    pthread_mutex_unlock(&w->mu);
    if (!started) {  // no thread: write here
        err = pp_write(j.path, PP_TYPE_VALUE, R->fpP, j.iter, &j.g, 1);
        if (err) out("Write to %s failed.\n", j.path);
        free(j.g.w);
    } else if (err) {
        free(j.g.w);
    }
    return err;
}

// The record of a finished Fermat test kept while its proof is compressed: k, n, a, RES64,
// whether it is a PRP, and the test's time.
static int done_write(const char *path, const args *A, const kite_prp_result *res) {
    char tmp[1300];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    int ok = fprintf(f, "kite done %" PRIu64 " %" PRIu64 " %u %016" PRIX64 " %d %.1f\n", A->k, A->n,
                     A->a, res->res64, res->is_prp, res->seconds) > 0;
    ok &= fclose(f) == 0;
    if (!ok || plat_replace(tmp, path)) {
        remove(tmp);
        return -1;
    }
    return 0;
}

static int done_read(const char *path, const args *A, kite_prp_result *res) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    uint64_t k, n, r;
    unsigned a;
    int prp;
    double secs;
    int ok = fscanf(f, "kite done %" SCNu64 " %" SCNu64 " %u %" SCNx64 " %d %lf", &k, &n, &a, &r, &prp,
                    &secs) == 6 &&
             k == A->k && n == A->n && a == A->a;
    fclose(f);
    if (!ok) return -1;
    res->res64 = r;
    res->is_prp = prp;
    res->seconds = secs;
    return 0;
}

static int run_fermat(const args *A) {
    kite_opts o;
    kite_ctx *ctx = open_ctx(A, &o, 1);
    if (!ctx) {
        errf("kite-prst: cannot set up arithmetic for %s\n", A->expr);
        return 1;
    }
    uint32_t L = kite_fft_len(ctx);
    uint32_t B = (uint32_t)sqrt((double)A->n);
    if (B < 32) B = 32;
    if (B > 2000) B = 2000;
    uint32_t Mb = B / 4 > 8 ? B / 4 : 8;
    uint64_t complexity = A->n + A->n / B;
    announce_fft(A, ctx);
    out("Fermat probabilistic test of %s, a = %u, complexity = %" PRIu64 ".\n", A->expr, A->a,
        complexity);
    if (A->fft_info) {
        kite_ctx_free(ctx);
        return 0;
    }
    // a divides N: PRST reports the factor (fermat.cpp:350)
    {
        uint64_t r = 1, b = 2 % A->a;
        for (uint64_t e = A->n; e; e >>= 1, b = b * b % A->a)
            if (e & 1) r = r * b % A->a;
        if ((A->k % A->a * r + A->a - 1) % A->a == 0) {
            out("%s is not prime, divisible by %u.\n", A->expr, A->a);
            result_save("%s is not prime, divisible by %u.\n", A->expr, A->a);
            kite_ctx_free(ctx);
            return 0;
        }
    }
    out("%s Gerbicz check enabled, L2 = %u*%u.\n", A->expr, B, Mb);

    run_state R = {.A = A, .nlimbs = kite_limbs(ctx)};
    uint32_t fpN = pp_fingerprint(A->k, A->n);
    snprintf(R.prefix, sizeof R.prefix, "%sprst_%u", S->dir, fpN);
    char ckpt[1200], ckpt_u[1200];
    snprintf(ckpt, sizeof ckpt, "%skite_%u.%u.ckpt", S->dir, fpN, A->a);
    snprintf(ckpt_u, sizeof ckpt_u, "%skite_%u.%u.u.ckpt", S->dir, fpN, A->a);
    kite_prp_opts po = {0};
    po.fft = o;
    po.checkpoint = ckpt;
    po.checkpoint_secs = 300;
    po.checkpoint_unverified = ckpt_u;
    po.unverified_secs = A->write_secs;
    po.progress = progress;
    po.progress_arg = &R;
    po.abort_flag = &S->abort_flag;
    if (A->proof_op == 1) {
        if (A->n > INT32_MAX) {
            errf("kite-prst: n too large for PRST proof files\n");
            return 1;
        }
        R.fpP = pp_proof_fingerprint(A->k, A->n, A->a);
        R.pos = malloc((A->proof_count + 1) * sizeof *R.pos);
        pp_points((uint32_t)A->n, A->proof_count, R.pos);
        po.points = R.pos;
        po.npoints = (uint32_t)A->proof_count + 1;
        po.on_point = write_point;
        po.points_sync = points_sync;
        po.point_arg = &R;
        out("%s Saving %d proof points.\n", A->expr, A->proof_count);
    }
    kite_ctx_free(ctx);

    // A test that finished but was stopped while compressing its proof: print the result again
    // and finish the proof, rather than repeat the test.
    char done[1200];
    snprintf(done, sizeof done, "%skite_%u.%u.done", S->dir, fpN, A->a);
    kite_prp_result res = {0};
    int finished = A->proof_op == 1 && !done_read(done, A, &res);
    if (!finished) {
        {  // announce a resume before the test starts, as PRST does; the later of the two files
            uint64_t at = 0, u = 0;
            if (kite_prp_checkpoint_iter(ckpt, A->k, A->n, A->a, &at)) at = 0;
            if (!kite_prp_checkpoint_iter(ckpt_u, A->k, A->n, A->a, &u) && u > at) at = u;
            if (at > 0) out("%s restarting at %.1f%%.\n", A->expr, 100.0 * (double)at / (double)A->n);
        }
        R.t0 = R.last = now();
        int rc = kite_prp(A->k, A->n, A->a, &po, &res);
        if (writer_stop(S) && !rc) rc = KITE_PRP_POINT_FAILED;
        if (rc == KITE_PRP_ABORTED) {
            out("Terminating...\n");
            free(R.pos);
            return 1;
        }
        if (rc) {
            out("%s test failed (error %d).\n", A->expr, rc);
            free(R.pos);
            return 1;
        }
        if (A->proof_op == 1 && done_write(done, A, &res)) {
            out("Write to %s failed.\n", done);
            free(R.pos);
            return 1;
        }
        remove(ckpt);
        remove(ckpt_u);
        char ckpt_md5[1300];
        snprintf(ckpt_md5, sizeof ckpt_md5, "%s.md5", ckpt);
        remove(ckpt_md5);
    }
    double secs = res.seconds;
    if (res.is_prp) {
        out("%s is a probable prime. Time: %.1f s.\n", A->expr, secs);
        if (!finished) result_save("%s is a probable prime. Time: %d s.\n", A->expr, (int)secs);
    } else {
        out("%s is not prime. RES64: %016" PRIX64 ", time: %.1f s.\n", A->expr, res.res64, secs);
        if (!finished)
            result_save("%s is not prime. RES64: %016" PRIX64 ", time: %d s.\n", A->expr,
                        res.res64, (int)secs);
    }
    if (A->proof_op == 1) {
        double t = now();
        kite_ctx *c2 = open_ctx(A, &o, 0);
        uint64_t raw = 0;
        // On an exact backend (CUDA) nothing in the compression would show a wrong product: there
        // is no round-off to read. Up to 0.1.34 two primes near their bound gave wrong products
        // with the right residue, and the server's check failed (7777 and 9987 at n ~2.05-2.29M).
        // So keep the points, check the products in other arithmetic, and compress again in that
        // arithmetic if they fail.
        int check = c2 && kite_exact(c2);
        int prc = c2 ? pp_save_products(c2, A->k, A->n, A->a, A->proof_count, R.prefix,
                                        check || A->proof_keep, &S->abort_flag, &raw)
                     : -1;
        if (prc == PP_ROUNDOFF && (c2 = longer_ctx(A, &o, c2)))  // carries on from the products written
            prc = pp_save_products(c2, A->k, A->n, A->a, A->proof_count, R.prefix, check || A->proof_keep,
                                   &S->abort_flag, &raw);
        if (c2) kite_ctx_free(c2);
        if (!prc && check) {
            int bad = check_products(A, R.prefix, 1);
            if (bad) {  // a build that fails outright (a zero certificate) is a bad product too
                out("%s proof products failed their check; compressing again.\n", A->expr);
                remove_products(R.prefix, A->proof_count);
                kite_ctx *c3 = open_ctx_variant(A, &o, 1);
                prc = c3 ? pp_save_products(c3, A->k, A->n, A->a, A->proof_count, R.prefix, 1,
                                            &S->abort_flag, &raw)
                         : -1;
                if (c3) kite_ctx_free(c3);
                if (!prc) bad = check_products(A, R.prefix, 2);
            }
            if (!prc && bad) {
                out("%s proof products failed their check again.\n", A->expr);
                prc = -1;
            }
            if (!prc && !A->proof_keep) remove_points(R.prefix, A->proof_count);
        }
        free(R.pos);
        if (prc == PP_ABORTED) {
            out("Terminating...\n");
            return 1;
        }
        if (prc) return 1;
        remove(done);
        int depth = 0;
        while ((1 << depth) < A->proof_count) depth++;
        out("%s compressed %d points to %d products, time: %.1f s.\n", A->expr, A->proof_count,
            depth, now() - t);
        out("%s raw certificate RES64: %016" PRIX64 ".\n", A->expr, raw);
        result_save("%s raw certificate RES64: %016" PRIX64 ", time: %d s.\n", A->expr, raw,
                    (int)(now() - t));
    }
    return 0;
}

// ---- certificate build and check ---------------------------------------------------------

// ---- LLR (Morrison) test ----------------------------------------------------------------

// PRST's progress only goes forward, and callers such as the primecrunch client expect that.
// The first run counts 0-99%; a confirmation run holds at 99% until the result line.
#define LLR_FIRST_RUN_PCT 99.0

static double llr_pct(int run, uint64_t iter, uint64_t total) {
    return run ? LLR_FIRST_RUN_PCT : LLR_FIRST_RUN_PCT * (double)iter / (double)total;
}

static void llr_progress(void *arg, uint64_t iter, uint64_t total, double maxerr) {
    (void)maxerr;
    run_state *R = arg;
    show_progress(R, iter, llr_pct(R->run, iter, total));
}

static void llr_confirm(void *arg, int run) {
    run_state *R = arg;
    R->run = run;
    R->last_iter = 0;  // iterations count from 0 again in the new run
    errf("%s result is composite; confirming with run %d at a longer FFT length.\n", R->A->expr,
         run + 1);
}

static int run_llr(const args *A) {
    uint32_t P;
    uint64_t factor;
    if (kite_llr_choose_P(A->k, A->n, &P, &factor)) {
        errf("kite-prst: no P found for %s\n", A->expr);
        return 1;
    }
    kite_opts o;
    kite_ctx *ctx = open_ctx(A, &o, 0);
    if (!ctx) {
        errf("kite-prst: cannot set up arithmetic for %s\n", A->expr);
        return 1;
    }
    announce_fft(A, ctx);
    kite_ctx_free(ctx);
    if (factor) {  // PRST reports this before announcing the test (morrison.cpp:200)
        out("%s is not prime, divisible by %" PRIu64 ". Time: 0.0 s.\n", A->expr, factor);
        result_save("%s is not prime, divisible by %" PRIu64 ". Time: 0 s.\n", A->expr, factor);
        return 0;
    }
    out("Morrison (LLR) test of %s, P = %u, Q = -1, complexity = %" PRIu64 ".\n", A->expr, P,
        A->n);
    char ckpt[1200];
    snprintf(ckpt, sizeof ckpt, "%skite_%u.llr.ckpt", S->dir, pp_fingerprint(A->k, A->n));
    uint64_t at;
    int at_run = 0;
    if (kite_llr_checkpoint_iter(ckpt, A->k, A->n, &at, &at_run) == 0 && (at > 0 || at_run > 0))
        out("%s restarting at %.1f%%.\n", A->expr, llr_pct(at_run, at, A->n - 1));
    run_state R = {.A = A};
    R.t0 = R.last = now();
    kite_llr_opts lo = {0};
    lo.fft = o;
    lo.checkpoint = ckpt;
    lo.checkpoint_secs = 300;
    lo.progress = llr_progress;
    lo.on_confirm = llr_confirm;
    lo.progress_arg = &R;
    lo.abort_flag = &S->abort_flag;
    kite_llr_result r;
    int rc = kite_llr(A->k, A->n, &lo, &r);
    if (rc == KITE_LLR_ABORTED) {
        out("Terminating...\n");
        return 1;
    }
    if (rc) {
        out("%s LLR test failed (error %d).\n", A->expr, rc);
        return 1;
    }
    if (r.is_prime) {
        out("%s is prime! Time: %.1f s.\n", A->expr, r.seconds);
        result_save("%s is prime! Time: %d s.\n", A->expr, (int)r.seconds);
    } else {
        out("%s is not a probable prime. Have you run Fermat test first? RES64: %016" PRIX64
            ", time: %.1f s.\n",
            A->expr, r.res64, r.seconds);
        result_save("%s is not a probable prime. Have you run Fermat test first? RES64: %016" PRIX64
                    ", time: %d s.\n",
                    A->expr, r.res64, (int)r.seconds);
    }
    return 0;
}

static int run_build(const args *A) {
    kite_opts o;
    kite_ctx *ctx = open_ctx(A, &o, 0);
    if (!ctx) return 1;
    uint32_t fpN = pp_fingerprint(A->k, A->n);
    char prefix[1200];
    snprintf(prefix, sizeof prefix, "%sprst_%u", S->dir, fpN);
    double t = now();
    announce_fft(A, ctx);
    int depth = 0;
    while ((1 << depth) < A->proof_count) depth++;
    out("%s Building certificate from %d products.\n", A->expr, depth);
    uint64_t res = 0;
    int rc = pp_build_cert(ctx, A->k, A->n, A->a, A->proof_count, prefix, A->proof_keep, &res);
    if (rc == PP_ROUNDOFF && (ctx = longer_ctx(A, &o, ctx)))
        rc = pp_build_cert(ctx, A->k, A->n, A->a, A->proof_count, prefix, A->proof_keep, &res);
    if (ctx) kite_ctx_free(ctx);
    if (rc) return 1;
    out("%s certificate RES64: %016" PRIX64 ", time: %.1f s.\n", A->expr, res, now() - t);
    result_save("%s certificate RES64: %016" PRIX64 ", time: %d s.\n", A->expr, res,
                (int)(now() - t));
    return 0;
}

static int run_cert(const args *A) {
    kite_opts o;
    kite_ctx *ctx = open_ctx(A, &o, 0);
    if (!ctx) return 1;
    char path[4096];
    if (!A->cert_path || !strcmp(A->cert_path, "default"))
        snprintf(path, sizeof path, "%sprst_%u.cert", S->dir, pp_fingerprint(A->k, A->n));
    else
        snprintf(path, sizeof path, "%s%s", A->cert_path[0] == '/' ? "" : S->dir, A->cert_path);
    double t = now();
    announce_fft(A, ctx);
    uint64_t res = 0;
    uint32_t M = 0;
    int rc = pp_verify_cert(ctx, A->k, A->n, path, &res, &M);
    if (rc == PP_ROUNDOFF && (ctx = longer_ctx(A, &o, ctx)))
        rc = pp_verify_cert(ctx, A->k, A->n, path, &res, &M);
    if (ctx) kite_ctx_free(ctx);
    if (rc) return 1;
    out("Verifying certificate of %s, complexity = %u.\n", A->expr, M);
    out("%s certificate RES64: %016" PRIX64 ", time: %.1f s.\n", A->expr, res, now() - t);
    result_save("%s certificate RES64: %016" PRIX64 ", time: %d s.\n", A->expr, res,
                (int)(now() - t));
    return 0;
}

static int run_test(const args *A) {
    if (A->proof_op == 2) return run_build(A);
    if (A->proof_op == 3) return run_cert(A);
    if (A->llr) return run_llr(A);
    return run_fermat(A);
}

// ---- host mode -------------------------------------------------------------------------------
//
// A GPU runs several tests at once faster than one after another (RTX 5070: 2.5x at n = 1M with
// five, 1.6x at 3M with three), and separate processes cannot share it that way without NVIDIA's
// MPS daemon. So with
// KITE_HOST=<socket path> in its environment, kite-prst is a thin client: it sends its
// directory and arguments to a host process, relays the host's output and exit status, and
// passes SIGTERM/SIGINT on as a stop request (the test checkpoints, as it would alone). The
// first client starts the host (kite-prst -host <path>, under a lock), which runs each test in
// its own thread and exits after HOST_IDLE seconds with none. The host keeps the environment of
// the client that started it (KITE_BACKEND and the like).

#define HOST_IDLE 120
// A host whose tests are all still running with every client gone exits after HOST_ORPHAN
// seconds anyway: a test stops within seconds of its client going, so one that has not after
// minutes is stuck, and a stuck test would otherwise keep the host, and its GPU memory, for ever
// (orca, 2026-12-05: a host up 9h40m with no clients and 168 MiB on the GPU).
#define HOST_ORPHAN 300
// a client sends its request as soon as it connects; one that is silent this long is dropped
#define HOST_REQUEST_SECS 10

static volatile int host_stop = 0;

// Admission: a test starts while fewer are running than the smallest best count (kite_gpu_tests)
// among its own and those running, so mixed sizes respect the tightest. Others wait here, and so
// does every test while a size is measured (host_tests).
#define ADM_MAX 256
static pthread_mutex_t adm_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t adm_cv = PTHREAD_COND_INITIALIZER;
static int adm_limits[ADM_MAX], adm_running = 0, adm_measuring = 0;

static int adm_min(void) {
    int m = 1 << 30;
    for (int i = 0; i < adm_running; i++)
        if (adm_limits[i] < m) m = adm_limits[i];
    return m;
}
static void adm_wait(void) {  // on adm_cv, with adm_mu held; wakes each second to see stop flags
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 1;
    pthread_cond_timedwait(&adm_cv, &adm_mu, &ts);
}
// 0 once the test may start, -1 if it was stopped first
static int admit(int limit, volatile int *abort_flag) {
    pthread_mutex_lock(&adm_mu);
    while (!*abort_flag &&
           (adm_measuring || adm_running == ADM_MAX ||
            (adm_running && (adm_running >= limit || adm_running >= adm_min()))))
        adm_wait();
    int ok = !*abort_flag;
    if (ok) adm_limits[adm_running++] = limit;
    pthread_mutex_unlock(&adm_mu);
    return ok ? 0 : -1;
}

// How many tests of this size to run at once (kite_gpu_tests). A size that kite has yet to
// measure is measured with the GPU to itself: admissions stop and the tests running finish
// first, because work alongside makes every count above one look better than it is. That waits
// as long as those tests have left, once per transform length and kite version, or twice when again
// is set (kite_gpu_tests_again). 0 if the asking test is stopped first.
static int host_tests(uint64_t k, uint64_t n, int again, volatile int *abort_flag) {
    int (*known)(uint64_t, uint64_t) = again ? kite_gpu_tests_again_known : kite_gpu_tests_known;
    int t = known(k, n);
    if (t > 0) return t;
    pthread_mutex_lock(&adm_mu);
    // one measurement at a time; by its turn another may have measured this size
    while (!*abort_flag && adm_measuring) adm_wait();
    if (!*abort_flag && (t = known(k, n)) <= 0) {
        adm_measuring = 1;
        while (adm_running && !*abort_flag) adm_wait();
        if (!*abort_flag) {
            pthread_mutex_unlock(&adm_mu);
            t = again ? kite_gpu_tests_again(k, n) : kite_gpu_tests(k, n);
            pthread_mutex_lock(&adm_mu);
        }
        adm_measuring = 0;
        pthread_cond_broadcast(&adm_cv);
    }
    pthread_mutex_unlock(&adm_mu);
    return *abort_flag ? 0 : t;
}
// -gpu-tests K N, or -gpu-tests K N again
static int gpu_tests_question(int argc, char **argv) {
    return (argc == 4 || (argc == 5 && !strcmp(argv[4], "again"))) && !strcmp(argv[1], "-gpu-tests");
}
static void release_slot(int limit) {
    pthread_mutex_lock(&adm_mu);
    for (int i = 0; i < adm_running; i++)
        if (adm_limits[i] == limit) {
            adm_limits[i] = adm_limits[--adm_running];
            break;
        }
    pthread_cond_broadcast(&adm_cv);
    pthread_mutex_unlock(&adm_mu);
}

static int is_gpu(void) {
    const char *b = getenv("KITE_BACKEND");
    return b && !strcmp(b, "cuda");
}
static pthread_mutex_t host_mu = PTHREAD_MUTEX_INITIALIZER;
static int host_active = 0;   // connections being served (tests, questions)
static int host_clients = 0;  // of those, the ones whose client is still connected
static double host_idle_since = 0, host_alone_since = 0;

// a served connection's client went away; once per connection
static void host_client_left(void) {
    pthread_mutex_lock(&host_mu);
    if (--host_clients == 0) host_alone_since = now();
    pthread_mutex_unlock(&host_mu);
}

static void on_host_signal(int sig) {
    (void)sig;
    host_stop = 1;
}

static int recv_all(int fd, void *p, size_t n) {
    char *c = p;
    while (n) {
        ssize_t k = recv(fd, c, n, 0);
        if (k <= 0) return -1;
        c += k;
        n -= (size_t)k;
    }
    return 0;
}
static int recv_u32(int fd, uint32_t *v) {
    unsigned char b[4];
    if (recv_all(fd, b, 4)) return -1;
    *v = b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24;
    return 0;
}
static int send_u32(int fd, uint32_t v) {
    unsigned char b[4] = {v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24};
    return send_all(fd, b, 4);
}

// a stop request ('A') or a closed client stops the test; so does the host being stopped
static void *stop_watch(void *arg) {
    sess *w = arg;
    while (!w->done) {
        struct pollfd pf = {w->fd, POLLIN, 0};
        int r = poll(&pf, 1, 500);
        if (host_stop) w->abort_flag = 1;
        if (r > 0) {
            char c;
            ssize_t k = recv(w->fd, &c, 1, 0);
            if (k <= 0 || c == 'A') w->abort_flag = 1;
            if (k <= 0) {
                w->left = 1;
                host_client_left();
                break;
            }
        }
    }
    return NULL;
}

// One client: request = count, then count strings (length, bytes): the client's directory,
// then its arguments, a test's or -gpu-tests K N [again]'s.
static void *serve(void *arg) {
    int fd = (int)(intptr_t)arg;
    sess *w = calloc(1, sizeof *w);
    char **argv = NULL;
    uint32_t cnt = 0;
    int rc = 2;
    sock_recv_timeout(fd, HOST_REQUEST_SECS);
    if (!w || recv_u32(fd, &cnt) || cnt < 1 || cnt > 64) goto done;
    argv = calloc(cnt + 1, sizeof *argv);
    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t len;
        if (recv_u32(fd, &len) || len > 4096 || !(argv[i] = calloc(len + 1, 1)) ||
            recv_all(fd, argv[i], len))
            goto done;
    }
    sock_recv_timeout(fd, 0);  // the request is in: no timeout from here (stop_watch polls)
    w->fd = fd;
    pthread_mutex_init(&w->send_mu, NULL);
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv, NULL);
    snprintf(w->dir, sizeof w->dir, "%s/", argv[0]);
    S = w;
    pthread_t watch;
    int watching = !pthread_create(&watch, NULL, stop_watch, w);
    args A;
    char *saved = argv[0];
    argv[0] = "kite-prst";  // argv[1..] as the client had them
    if (gpu_tests_question((int)cnt, argv)) {
        int t = is_gpu() ? host_tests(strtoull(argv[2], NULL, 10), strtoull(argv[3], NULL, 10),
                                      cnt == 5, &w->abort_flag)
                         : 1;
        out("%d\n", t);
        rc = t > 0 ? 0 : 1;
    } else if (parse(&A, (int)cnt, argv) == 0 && !A.version) {
        int limit = 1 << 30;  // CPU tests: the client's own thread count already limits them
        if (is_gpu() && (A.fermat || A.llr) && !A.fft_info) limit = host_tests(A.k, A.n, 0, &w->abort_flag);
        if (limit > 0 && admit(limit, &w->abort_flag) == 0) {
            rc = run_test(&A);
            release_slot(limit);
        } else {  // stopped before it started
            out("Terminating...\n");
            rc = 1;
        }
    } else {
        errf("kite-prst host: this test is not one kite runs\n");
    }
    argv[0] = saved;
    send_frame(fd, 'x', &rc, 4);
    w->done = 1;
    if (watching) pthread_join(watch, NULL);
done:
    if (!w || !w->left) host_client_left();
    if (argv)
        for (uint32_t i = 0; i < cnt; i++) free(argv[i]);
    free(argv);
    free(w);
    sock_close(fd);
    pthread_mutex_lock(&host_mu);
    host_active--;
    host_idle_since = now();
    pthread_mutex_unlock(&host_mu);
    return NULL;
}

static int host_main(const char *path) {
#ifdef SIGPIPE
    signal(SIGPIPE, SIG_IGN);
#endif
    signal(SIGTERM, on_host_signal);
    signal(SIGINT, on_host_signal);
    struct sockaddr_un sa = {0};
    sa.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof sa.sun_path) return 2;
    strcpy(sa.sun_path, path);
    int lfd = (int)socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&sa, sizeof sa) || listen(lfd, 64)) return 2;
    // <socket>.pid: this host's process id, for a client that has to stop a stuck host and cannot
    // find it by its command line (Windows has no /proc)
    char pidpath[1100];
    snprintf(pidpath, sizeof pidpath, "%s.pid", path);
    FILE *pf = fopen(pidpath, "w");
    if (pf) {
        fprintf(pf, "%d\n", (int)getpid());
        fclose(pf);
    }
    host_idle_since = now();
    int orphaned = 0;
    for (;;) {
        pthread_mutex_lock(&host_mu);
        int active = host_active;
        double idle = now() - host_idle_since;
        orphaned = active && !host_clients && now() - host_alone_since > HOST_ORPHAN;
        pthread_mutex_unlock(&host_mu);
        if ((!active && (host_stop || idle > HOST_IDLE)) || orphaned) break;
        struct pollfd pf = {lfd, POLLIN, 0};
        if (poll(&pf, 1, 1000) <= 0 || host_stop) continue;
        int fd = (int)accept(lfd, NULL, NULL);
        if (fd < 0) continue;
        pthread_mutex_lock(&host_mu);
        host_active++;
        host_clients++;
        pthread_mutex_unlock(&host_mu);
        pthread_t th;
        if (pthread_create(&th, NULL, serve, (void *)(intptr_t)fd)) {
            sock_close(fd);
            pthread_mutex_lock(&host_mu);
            host_active--;
            pthread_mutex_unlock(&host_mu);
            host_client_left();
            continue;
        }
        pthread_detach(th);
    }
    remove(path);
    remove(pidpath);
    sock_close(lfd);
    if (orphaned) _exit(0);  // the stuck threads would hold up an ordinary exit
    return 0;
}

static int try_connect(const char *path) {
    struct sockaddr_un sa = {0};
    sa.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof sa.sun_path) return -1;
    strcpy(sa.sun_path, path);
    int fd = (int)socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr *)&sa, sizeof sa)) {
        sock_close(fd);
        return -1;
    }
    return fd;
}

static int self_path(char *buf, size_t len, const char *argv0) {
#if defined(_WIN32)
    DWORD n = GetModuleFileNameA(NULL, buf, (DWORD)len);
    if (n > 0 && n < len) return 0;
    return _fullpath(buf, argv0, len) ? 0 : -1;
#else
#ifdef __APPLE__
    uint32_t n = (uint32_t)len;
    if (_NSGetExecutablePath(buf, &n) == 0) return 0;
#else
    ssize_t n = readlink("/proc/self/exe", buf, len - 1);
    if (n > 0) {
        buf[n] = 0;
        return 0;
    }
#endif
    return realpath(argv0, buf) ? 0 : -1;
#endif
}

// The lock that lets one client start the host: held until host_unlock.
#ifdef _WIN32
typedef HANDLE host_lock;
static host_lock host_lock_take(const char *path) {
    HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    OVERLAPPED o = {0};
    LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &o);
    return h;
}
static void host_unlock(host_lock h) {
    if (h) CloseHandle(h);  // releases the lock
}
// Start "self -host path" detached: no console, outside the caller's process group (and its job,
// where the job allows), so the host outlives the client that started it.
static void host_spawn(const char *self, const char *path) {
    char cmd[8400];
    snprintf(cmd, sizeof cmd, "\"%s\" -host \"%s\"", self, path);
    STARTUPINFOA si = {0};
    PROCESS_INFORMATION pi;
    si.cb = sizeof si;
    DWORD flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
    if (!CreateProcessA(self, cmd, NULL, NULL, FALSE, flags | CREATE_BREAKAWAY_FROM_JOB, NULL, NULL,
                        &si, &pi) &&
        !CreateProcessA(self, cmd, NULL, NULL, FALSE, flags, NULL, NULL, &si, &pi))
        return;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
}
#else
typedef int host_lock;
static host_lock host_lock_take(const char *path) {
    int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd >= 0) flock(fd, LOCK_EX);
    return fd;
}
static void host_unlock(host_lock fd) {
    if (fd >= 0) close(fd);  // releases the lock
}
static void host_spawn(const char *self, const char *path) {
    pid_t pid = fork();
    if (pid == 0) {  // detach twice, so the host is no one's child
        setsid();
        if (fork() == 0) {
            int nul = open("/dev/null", O_RDWR);
            dup2(nul, 0);
            dup2(nul, 1);
            dup2(nul, 2);
            execl(self, "kite-prst", "-host", path, (char *)NULL);
        }
        _exit(0);
    }
    if (pid > 0) waitpid(pid, NULL, 0);
}
#endif

// connect to the host, starting it if there is none (under a lock, so only one starts)
static int host_connect(const char *path, const char *argv0) {
    int fd = try_connect(path);
    if (fd >= 0) return fd;
    char lock[1100], self[4096];
    snprintf(lock, sizeof lock, "%s.lock", path);
    host_lock lk = host_lock_take(lock);
    fd = try_connect(path);
    if (fd < 0 && !self_path(self, sizeof self, argv0)) {
        remove(path);  // a host that died leaves its socket behind
        host_spawn(self, path);
        for (int i = 0; i < 200 && fd < 0; i++) {
            plat_sleep_ms(50);
            fd = try_connect(path);
        }
    }
    host_unlock(lk);
    return fd;
}

static int client_fd = -1;
static volatile sig_atomic_t client_stop = 0;
static void on_client_signal(int sig) {
    (void)sig;
    if (client_fd >= 0) {
        char c = 'A';
        (void)!send(client_fd, &c, 1, 0);
    }
    client_stop = 1;
}

// After a stop request the host checkpoints the test and sends its exit status within seconds.
// A host that is stuck never does, and a thin client that waited for it could not be stopped at
// all, so it gives the host CLIENT_STOP_GRACE seconds and then exits on its own.
#define CLIENT_STOP_GRACE 30

// recv_all for the thin client: polls, so a stop request is seen even while the host is silent
// (a signal does not end a blocked recv, which glibc restarts). -2 when the host has not answered
// a stop request within CLIENT_STOP_GRACE seconds, -1 when it went away.
static int client_recv_all(int fd, void *p, size_t n) {
    static double stop_seen = 0;
    char *c = p;
    while (n) {
        struct pollfd pf = {fd, POLLIN, 0};
        int r = poll(&pf, 1, 1000);
        if (r < 0 && errno != EINTR) return -1;
        if (client_stop) {
            if (stop_seen == 0) stop_seen = now();
            else if (now() - stop_seen > CLIENT_STOP_GRACE) return -2;
        }
        if (r <= 0) continue;
        ssize_t k = recv(fd, c, n, 0);
        if (k <= 0) return -1;
        c += k;
        n -= (size_t)k;
    }
    return 0;
}

static int client_main(const char *path, int argc, char **argv) {
#ifdef SIGPIPE
    signal(SIGPIPE, SIG_IGN);
#endif
    int fd = host_connect(path, argv[0]);
    if (fd < 0) {
        fprintf(stderr, "kite-prst: cannot reach or start the kite host at %s\n", path);
        return 2;
    }
    char cwd[4096];
    if (!getcwd(cwd, sizeof cwd)) return 2;
    if (send_u32(fd, (uint32_t)argc)) return 2;
    for (int i = 0; i < argc; i++) {
        const char *s = i ? argv[i] : cwd;
        if (send_u32(fd, (uint32_t)strlen(s)) || send_all(fd, s, strlen(s))) return 2;
    }
    client_fd = fd;
    signal(SIGTERM, on_client_signal);
    signal(SIGINT, on_client_signal);
    char buf[65536];
    for (;;) {
        unsigned char h[5];
        int r = client_recv_all(fd, h, 5);
        uint32_t n = r ? 0 : h[1] | h[2] << 8 | h[3] << 16 | (uint32_t)h[4] << 24;
        if (!r && h[0] == 'x') {
            int rc = 2;
            if (n == 4) r = client_recv_all(fd, &rc, 4);
            if (!r) return rc;
        }
        while (!r && n) {
            uint32_t m = n < sizeof buf ? n : (uint32_t)sizeof buf;
            r = client_recv_all(fd, buf, m);
            if (!r) {
                FILE *o = h[0] == 'e' ? stderr : stdout;
                fwrite(buf, 1, m, o);
                fflush(o);
            }
            n -= m;
        }
        if (r == -2) {
            fprintf(stderr, "kite-prst: the kite host did not stop the test within %d s; leaving it\n",
                    CLIENT_STOP_GRACE);
            return 2;
        }
        if (r) {
            fprintf(stderr, "kite-prst: the kite host went away\n");
            return 2;
        }
    }
}

// -gpu-info: the GPUs CUDA can see, one tab-separated line each: index, UUID (for
// CUDA_VISIBLE_DEVICES), name, memory in bytes, compute capability, CUDA driver version, and
// "compatible" or "incompatible" (kite has no GPU code for it). Exit 1, with the reason on stderr,
// if CUDA cannot be used at all. -gpu-tests K N: how many tests of that size to run on the GPU at
// once (kite_gpu_tests; measured the first time, about 15 s), asked of the host when
// KITE_HOST is set, so that a size is measured with the GPU to itself (host_tests). For a client
// deciding whether and how to use its GPUs.
// -gpu-tests K N again also measures a size a second time, once, if the first was an hour or more ago
// (kite_gpu_tests_again).
static int gpu_info(void) {
    kite_gpu_device d[64];
    const char *why = "";
    int n = kite_gpu_devices(d, 64, &why);
    if (n <= 0) {
        fprintf(stderr, "kite-prst: no NVIDIA GPU can be used: %s\n", n < 0 ? why : "none found");
        return 1;
    }
    int v = kite_gpu_driver_version();
    for (int i = 0; i < n && i < 64; i++)
        printf("%d\t%s\t%s\t%" PRIu64 "\t%d.%d\t%d.%d\t%s\n", d[i].index, d[i].uuid, d[i].name,
               d[i].memory, d[i].cc_major, d[i].cc_minor, v / 1000, v % 1000 / 10,
               d[i].compatible ? "compatible" : "incompatible");
    return 0;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) return 2;
#endif
    if (argc == 3 && !strcmp(argv[1], "-host")) return host_main(argv[2]);
    if (argc == 2 && !strcmp(argv[1], "-gpu-info")) return gpu_info();
    if (gpu_tests_question(argc, argv)) {
        const char *host = getenv("KITE_HOST");
        if (host && *host) return client_main(host, argc, argv);
        uint64_t k = strtoull(argv[2], NULL, 10), n = strtoull(argv[3], NULL, 10);
        printf("%d\n", argc == 5 ? kite_gpu_tests_again(k, n) : kite_gpu_tests(k, n));
        return 0;
    }
    args A;
    int p = parse(&A, argc, argv);
    if (p == 1) hand_to_prst(argv);
    if (p < 0) {
        fprintf(stderr, "usage: %s K*2^N-1 -d -fermat a 3 [-t T] [-proof save|build C [keep]]\n"
                        "       %s K*2^N-1 -d -proof cert FILE\n       %s -v\n",
                argv[0], argv[0], argv[0]);
        return 1;
    }
    if (A.version) {
        printf("kite version %s\n", KITE_VERSION);
        return 0;
    }
    const char *host = getenv("KITE_HOST");
    if (host && *host) return client_main(host, argc, argv);
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    return run_test(&A);
}
