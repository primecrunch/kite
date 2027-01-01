// Every number in reference.csv, whose answers were computed with GMP alone (tools/make_reference.c):
//   1. a Fermat test saving 16 proof points: the residue, and the proof. Its products are made at the
//      test's FFT length, its certificate at the next, and that is verified at the first
//   2. the same test at the next FFT length, stopped half way and resumed from its checkpoint
//   3. a Fermat test with an error injected: the Gerbicz check or the sum check must catch it, and
//      the residue still be right. At the next length, as a redo for round-off at the first can wipe
//      the error out. From n = 512 it saves 512 points, as primecrunch's tests do, and the proof is
//      made as in step 1 with the two lengths exchanged
//   4. an LLR test, with an error injected in every 8th
// Usage: test_reference CSV [BACKEND [AT_ONCE [NMAX [PART/PARTS]]]]
// Writes its files in the working directory and removes them. A backend asked for by name may refuse
// n below SMALL (SMALL_GWNUM for gwnum), where its FFTs have no short enough form; those are counted
// as skipped. "auto" has to test every number.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "kite.h"
#include "plat.h"
#include "prstproof.h"

enum { MAX_POINTS = 512, SMALL = 1500, SMALL_GWNUM = 600 };

typedef struct {
    uint64_t k, n, fermat, llr, cert16, cert512;
    char verdict;  // of the LLR test: 'p'rime, 'f'actor or 'c'omposite
} row;

static row *rows;
static int nrows, next_row, fails;
static long done, caught, resumed, primes, skipped, moved, went_longer, long_proofs;
static kite_backend backend;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void count(long *what) {
    pthread_mutex_lock(&lock);
    ++*what;
    pthread_mutex_unlock(&lock);
}

static int fail(const row *r, int points, const char *what, int rc, uint64_t got, uint64_t want) {
    char of[40] = "";
    if (points) snprintf(of, sizeof of, " with %d points", points);
    pthread_mutex_lock(&lock);
    printf("FAIL %" PRIu64 "*2^%" PRIu64 "-1 %s%s: status %d, got %016" PRIX64 ", expected %016" PRIX64 "\n",
           r->k, r->n, what, of, rc, got, want);
    fails++;
    pthread_mutex_unlock(&lock);
    return 1;
}

typedef struct {
    const row *r;
    const char *prefix;
    size_t limbs;
    volatile int stop;
    uint64_t stop_at;
} job;

static int save_point(void *arg, uint32_t index, uint64_t iter, const uint64_t *limbs) {
    job *j = arg;
    char path[200];
    pp_giant g = {malloc(8 * j->limbs), (int32_t)(2 * j->limbs)};
    for (size_t i = 0; i < j->limbs; i++) {
        g.w[2 * i] = (uint32_t)limbs[i];
        g.w[2 * i + 1] = (uint32_t)(limbs[i] >> 32);
    }
    while (g.len && !g.w[g.len - 1]) g.len--;
    snprintf(path, sizeof path, "%s.proof.%u", j->prefix, index);
    int rc = pp_write_unsynced(path, PP_TYPE_VALUE, pp_proof_fingerprint(j->r->k, j->r->n, 3),
                               (int32_t)iter, &g, 1);
    pp_giant_free(&g);
    return rc;
}

static void stop_half_way(void *arg, uint64_t iter, uint64_t n, double maxerr) {
    (void)n, (void)maxerr;
    job *j = arg;
    if (iter >= j->stop_at) j->stop = 1;
}

// All there can be, as a failed step leaves the files it did not get to.
static void remove_files(const char *prefix) {
    char path[200];
    for (int i = 0; i < MAX_POINTS + 12; i++) {
        if (i <= MAX_POINTS) snprintf(path, sizeof path, "%s.proof.%d", prefix, i);
        else if (i < MAX_POINTS + 10) snprintf(path, sizeof path, "%s.prod.%d", prefix, i - MAX_POINTS - 1);
        else snprintf(path, sizeof path, "%s.%s", prefix, i == MAX_POINTS + 10 ? "cert" : "ckpt");
        remove(path);
        strcat(path, ".md5");
        remove(path);
    }
}

// Whether the backend asked for can run r at the lengths the steps use: each choice of the first, the
// next after it, and the one after that, where steps 2 and 3 compute the end of their test again.
static int big_enough(const row *r) {
    uint64_t small = backend == KITE_BACKEND_GWNUM ? SMALL_GWNUM : SMALL;
    if (backend == KITE_BACKEND_AUTO || r->n >= small) return 1;
    for (uint32_t edge = 0; edge < 2; edge++) {
        uint32_t L = 0;
        for (int i = 0; i < 3; i++) {
            kite_opts o = {.backend = backend, .edge = edge, .fft_len = i ? kite_next_fft_len(L + 1) : 0};
            kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &o);
            if (!ctx) return 0;
            L = kite_fft_len(ctx);
            kite_ctx_free(ctx);
        }
    }
    return 1;
}

// The proof from the points a test saved under prefix: products made with save, the certificate with
// build, and that verified with save again. A step at the shorter FFT can go over the round-off limit,
// at a small n or when N is a small factor times a prime, whose residues have repeating digits. Then
// the longer one is used, as kite-prst does, and main() fails if many need it. 0 if each RES64 is want.
static int proof(const row *r, const char *prefix, int points, kite_ctx *save, kite_ctx *build,
                 uint64_t want, int *used_longer) {
    kite_ctx *longer = kite_fft_len(save) > kite_fft_len(build) ? save : build;
    uint64_t got = 0;
    uint32_t M;
    char path[200];
    int rc = pp_save_products(save, r->k, r->n, 3, points, prefix, 0, NULL, &got);
    if (rc == PP_ROUNDOFF) {
        *used_longer = 1;
        rc = pp_save_products(longer, r->k, r->n, 3, points, prefix, 0, NULL, &got);
    }
    if (rc || got != want) return fail(r, points, "proof products", rc, got, want);
    got = 0;
    rc = pp_build_cert(build, r->k, r->n, 3, points, prefix, 0, &got);
    if (rc == PP_ROUNDOFF) {
        *used_longer = 1;
        rc = pp_build_cert(longer, r->k, r->n, 3, points, prefix, 0, &got);
    }
    if (rc || got != want) return fail(r, points, "certificate build", rc, got, want);
    got = 0;
    snprintf(path, sizeof path, "%s.cert", prefix);
    rc = pp_verify_cert(save, r->k, r->n, path, &got, &M);
    if (rc == PP_ROUNDOFF) {
        *used_longer = 1;
        rc = pp_verify_cert(longer, r->k, r->n, path, &got, &M);
    }
    if (rc || got != want) return fail(r, points, "certificate check", rc, got, want);
    return 0;
}

// Steps 1 to 3. 0 if all agree with the reference.
static int fermat(const row *r, const char *prefix) {
    job j = {.r = r, .prefix = prefix};
    kite_opts first = {.backend = backend}, second = {.backend = backend, .variant = 1};
    kite_prp_result res;
    uint32_t at[MAX_POINTS + 1];
    char path[200];
    int used_longer = 0;

    kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &first), *longer = NULL;
    if (!ctx) return fail(r, 0, "context", -1, 0, 0);
    j.limbs = kite_limbs(ctx);
    pp_points((uint32_t)r->n, 16, at);
    kite_prp_opts o = {.fft = first, .points = at, .npoints = 17, .on_point = save_point, .point_arg = &j};
    int rc = kite_prp(r->k, r->n, 3, &o, &res);
    // At the longest n for its length a test can have a round-off error past 0.5, which reads as less
    // than the limit. The Gerbicz check then fails twice and kite_prp moves up a length. A Gerbicz
    // error without that move is a fault.
    if (rc || res.res64 != r->fermat || res.is_prp != (r->verdict == 'p') ||
        (res.gerbicz_errors && !res.roundoff_retries)) {
        rc = fail(r, 0, res.gerbicz_errors ? "Fermat test, with Gerbicz errors" : "Fermat test", rc,
                  res.res64, r->fermat);
        goto out;
    }
    if (res.gerbicz_errors) count(&moved);
    uint32_t L = res.fft_len > kite_fft_len(ctx) ? res.fft_len : kite_fft_len(ctx);
    second.fft_len = kite_next_fft_len(L + 1);
    longer = kite_ctx_new(r->k, r->n, -1, &second);
    if (!longer || (backend != KITE_BACKEND_CUDA && kite_fft_len(longer) <= kite_fft_len(ctx))) {
        rc = fail(r, 0, "no longer FFT", 0, longer ? kite_fft_len(longer) : 0, second.fft_len);
        goto out;
    }
    if ((rc = proof(r, prefix, 16, ctx, longer, r->cert16, &used_longer))) goto out;

    snprintf(path, sizeof path, "%s.ckpt", prefix);
    j.stop_at = r->n / 2;
    o = (kite_prp_opts){.fft = second, .checkpoint = path, .gerbicz_block = 32, .gerbicz_blocks = 8,
                        .progress = stop_half_way, .progress_arg = &j, .abort_flag = &j.stop};
    rc = kite_prp(r->k, r->n, 3, &o, &res);
    int stopped = rc == KITE_PRP_ABORTED;
    if (stopped) {
        o.progress = NULL;
        o.abort_flag = NULL;
        rc = kite_prp(r->k, r->n, 3, &o, &res);
        if (!res.resumed || !res.resumed_at) rc = -100;
    }
    if (rc || res.res64 != r->fermat) {
        rc = fail(r, 0, "Fermat test at the next length", rc, res.res64, r->fermat);
        goto out;
    }

    // an iteration a Gerbicz check covers, different for each number
    o = (kite_prp_opts){.fft = second, .gerbicz_block = 32, .gerbicz_blocks = 8};
    o.inject_fault_at = 1 + (r->verdict == 'p' ? r->cert16 : r->fermat) % (r->n / 32 * 32);
    if (r->n >= MAX_POINTS) {
        pp_points((uint32_t)r->n, MAX_POINTS, at);
        o.points = at;
        o.npoints = MAX_POINTS + 1;
        o.on_point = save_point;
        o.point_arg = &j;
    }
    rc = kite_prp(r->k, r->n, 3, &o, &res);
    int seen = res.gerbicz_errors || res.sum_errors;
    if (rc || res.res64 != r->fermat || !seen) {
        rc = fail(r, 0, seen ? "Fermat test after an error" : "injected error not seen", rc, res.res64,
                  r->fermat);
        goto out;
    }
    count(&caught);
    if (stopped) count(&resumed);
    if (r->n >= MAX_POINTS) {
        if ((rc = proof(r, prefix, MAX_POINTS, longer, ctx, r->cert512, &used_longer))) goto out;
        count(&long_proofs);
    }
out:
    if (used_longer) count(&went_longer);
    kite_ctx_free(ctx);
    if (longer) kite_ctx_free(longer);
    return rc;
}

static int llr(const row *r, int fault) {
    kite_llr_opts o = {.fft = {.backend = backend}};
    kite_llr_result res = {0};
    if (fault) o.inject_fault_at = 1 + r->cert16 % (r->n - 1);
    int rc = kite_llr(r->k, r->n, &o, &res);
    char verdict = res.factor ? 'f' : res.is_prime ? 'p' : 'c';
    if (rc || verdict != r->verdict || (verdict == 'c' && res.res64 != r->llr))
        return fail(r, 0, fault ? "LLR test after an error" : "LLR test", rc, res.res64, r->llr);
    return 0;
}

static void *worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&lock);
        int i = next_row++;
        pthread_mutex_unlock(&lock);
        if (i >= nrows) return NULL;
        const row *r = &rows[i];
        char prefix[100];
        snprintf(prefix, sizeof prefix, "reference%d_%" PRIu64 "_%" PRIu64, (int)backend, r->k, r->n);
        if (!big_enough(r)) {
            count(&skipped);
            continue;
        }
        int bad = fermat(r, prefix) || llr(r, i % 8 == 0);
        remove_files(prefix);
        if (!bad) count(&done);
        if (r->verdict == 'p') count(&primes);
    }
}

static int read_rows(const char *path, uint64_t nmax, int part, int parts) {
    FILE *f = fopen(path, "r");
    char line[200], verdict[32], cert512[32];
    int cap = 0, line_no = 0;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        row r = {0};
        if (line[0] == '#') continue;
        if (sscanf(line, "%" SCNu64 ",%" SCNu64 ",%" SCNx64 ",%31[^,],%" SCNx64 ",%31s", &r.k, &r.n,
                   &r.fermat, verdict, &r.cert16, cert512) != 6 ||
            (!strcmp(cert512, "-")) != (r.n < MAX_POINTS)) {
            fclose(f);
            return -1;
        }
        r.verdict = !strcmp(verdict, "prime") ? 'p' : !strcmp(verdict, "factor") ? 'f' : 'c';
        if (r.verdict == 'c') r.llr = strtoull(verdict, 0, 16);
        r.cert512 = strtoull(cert512, 0, 16);
        if (r.n > nmax || line_no++ % parts != part - 1) continue;
        if (nrows == cap) rows = realloc(rows, (size_t)(cap = cap ? 2 * cap : 1024) * sizeof *rows);
        rows[nrows++] = r;
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    static const struct {
        const char *name;
        kite_backend id;
    } names[] = {{"auto", KITE_BACKEND_AUTO}, {"ref", KITE_BACKEND_REF},   {"neon", KITE_BACKEND_NEON},
                 {"sme", KITE_BACKEND_SME},   {"c2p", KITE_BACKEND_C2P},   {"cuda", KITE_BACKEND_CUDA},
                 {"gwnum", KITE_BACKEND_GWNUM}};
    int at_once = argc > 3 ? atoi(argv[3]) : 4, part = 1, parts = 1, known = argc < 3;
    uint64_t nmax = argc > 4 ? strtoull(argv[4], 0, 10) : UINT64_MAX;
    for (size_t i = 0; argc > 2 && i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(argv[2], names[i].name)) backend = names[i].id, known = 1;
    if (argc > 5 && (sscanf(argv[5], "%d/%d", &part, &parts) != 2 || part < 1 || part > parts)) known = 0;
    if (argc < 2 || !known || at_once < 1 || at_once > 64) {
        fprintf(stderr, "usage: %s CSV [BACKEND [AT_ONCE [NMAX [PART/PARTS]]]]\n", argv[0]);
        return 2;
    }
    if (read_rows(argv[1], nmax, part, parts)) {
        fprintf(stderr, "%s: cannot be read\n", argv[1]);
        return 2;
    }
    pthread_t t[64];
    for (int i = 0; i < at_once; i++) pthread_create(&t[i], NULL, worker, NULL);
    for (int i = 0; i < at_once; i++) pthread_join(t[i], NULL);
    printf("%ld of %ld numbers agree with GMP (%ld primes), %ld injected errors caught, %ld tests resumed, "
           "%ld proofs with 512 points",
           done, nrows - skipped, primes, caught, resumed, long_proofs);
    if (moved) printf(", %ld moved up a length after Gerbicz errors", moved);
    if (went_longer) printf(", %ld with a proof step moved up a length for round-off", went_longer);
    if (skipped) printf(", %ld skipped as too small for this backend", skipped);
    printf("\n");
    if (went_longer > 2 + nrows / 100) {
        printf("FAIL too many proofs over the round-off limit\n");
        fails++;
    }
    if (!done || done != nrows - skipped) fails++;  // nothing tested is no pass
    printf("%s\n", fails ? "FAILED" : "PASSED");
    return fails != 0;
}
