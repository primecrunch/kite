// Tests stopped or killed at set iterations and run again: each has to carry on from where it was and
// end with the residue and the proof files GMP gave (reference.csv). prst_resume.py, prst_kill.py and
// prst_proof_stop.py do it to kite-prst with real signals, at whatever iteration the clock gives.
//   stop   a Fermat test stopped five times, each time verifying and saving the block it reached
//   kill   the same five places, but left with only the files a kill there leaves
//   fault  a kill after an error that no check has seen: the check after the restart must see it
//   proof  the products made again from every number of them already on the disk
//   llr    an LLR test stopped five times, and then left with the files a kill leaves
// Usage: test_stop CSV BACKEND [THREADS [NMAX]]
#include "reference.h"

// every PARTS'th number of the file from n = NMIN, so 28 numbers in all
enum { BLOCK = 50, BLOCKS = 10, ROUND = BLOCK * BLOCKS, PROOF_POINTS = 16, STOPS = 5, NMIN = 5000, PARTS = 53 };
static const char *PREFIX = "test_stop";
static char verified[100], unverified[100];

typedef struct {
    proof_files files;
    uint64_t stop_at;
    int kill;             // keep the files there are at this moment, and no others
    volatile int stop;
    uint64_t stopped_at;
} interruption;

static int fails;
static kite_opts fft;

static int fail(const row *r, const char *what, int rc, uint64_t got, uint64_t want) {
    printf("FAIL %" PRIu64 "*2^%" PRIu64 "-1 %s: status %d, got %" PRIu64 ", expected %" PRIu64 "\n", r->k, r->n,
           what, rc, got, want);
    return fails++, 1;
}

static void copy_file(const char *from, const char *to) {
    static char buf[1 << 16];
    FILE *in = fopen(from, "rb"), *out;
    remove(to);
    if (!in) return;  // then there is none at to either
    if (!(out = fopen(to, "wb"))) exit(2);
    for (size_t got; (got = fread(buf, 1, sizeof buf, in));) fwrite(buf, 1, got, out);
    fclose(in);
    fclose(out);
}

static void keep(const char *path, int back) {
    char kept[120];
    snprintf(kept, sizeof kept, "%s.kept", path);
    if (back) copy_file(kept, path), remove(kept);
    else copy_file(path, kept);
}

static void interrupt(void *arg, uint64_t iter, uint64_t n, double maxerr) {
    (void)n, (void)maxerr;
    interruption *i = arg;
    if (!i->stop_at || i->stop || iter < i->stop_at) return;
    if (i->kill) keep(verified, 0), keep(unverified, 0);
    i->stopped_at = iter;
    i->stop = 1;
}

static int point(void *arg, uint32_t index, uint64_t iter, const uint64_t *limbs) {
    interruption *i = arg;
    return i->kill && i->stop ? 0 : save_point(&i->files, index, iter, limbs);  // no files after a kill
}

static uint64_t place(const row *r, int i) {  // a block's end, in a different part of a round each time
    static const double at[STOPS] = {0.03, 0.2, 0.45, 0.7, 0.97};
    uint64_t block = (uint64_t)(at[i] * (double)r->n / BLOCK);
    while (block % BLOCKS != (uint64_t)(2 * i + 2) % BLOCKS) block--;
    return block * BLOCK;
}

static int fermat(const row *r, int kill, uint64_t fault, const char *what) {
    uint32_t at[PROOF_POINTS + 1];
    char files[33];
    kite_prp_result res;
    uint64_t resume_at = 0;
    kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &fft);
    if (!ctx) return fail(r, "context", -1, 0, 0);
    interruption in = {.files = {r->k, r->n, PREFIX, kite_limbs(ctx)}, .kill = kill};
    kite_ctx_free(ctx);
    pp_points((uint32_t)r->n, PROOF_POINTS, at);
    remove_files(PREFIX);
    for (int i = 0; i <= STOPS; i++) {
        in.stop = 0;
        in.stop_at = i < STOPS ? place(r, i) : 0;
        if (in.stop_at && in.stop_at <= resume_at) continue;
        kite_prp_opts o = {.fft = fft, .gerbicz_block = BLOCK, .gerbicz_blocks = BLOCKS, .checkpoint = verified,
                           .checkpoint_secs = 1e-9, .points = at, .npoints = PROOF_POINTS + 1, .on_point = point,
                           .point_arg = &in, .progress = interrupt, .progress_arg = &in, .abort_flag = &in.stop};
        if (kill) o.checkpoint_unverified = unverified, o.unverified_secs = 1e-9;
        if (fault && i == 1) o.inject_fault_at = in.stop_at - 2 * BLOCK - 7;  // in the round the kill ends
        int rc = kite_prp(r->k, r->n, 3, &o, &res);
        if (rc != (in.stop_at ? KITE_PRP_ABORTED : 0)) return fail(r, what, rc, 0, 0);
        if (res.resumed_at != resume_at) return fail(r, "restart", rc, res.resumed_at, resume_at);
        if (fault && i == 2 && !res.gerbicz_errors && !res.sum_errors)
            return fail(r, "error before the kill, not seen after it", rc, 0, 1);
        if (!in.stop_at) break;
        if (in.stopped_at != in.stop_at) return fail(r, "place stopped", rc, in.stopped_at, in.stop_at);
        // A stop saves the block it reached. A kill has lost that one, which is not yet saved when
        // progress is called.
        resume_at = in.stop_at - (kill ? BLOCK : 0);
        if (kill) keep(verified, 1), keep(unverified, 1);
    }
    if (res.res64 != r->fermat) return fail(r, what, 0, res.res64, r->fermat);
    int rc = make_proof(r, PREFIX, PROOF_POINTS, fft, files);
    if (rc || strcmp(files, r->files16)) return fail(r, "proof files", rc, 0, 0);
    return 0;
}

// The products from the first one missing. The proof fermat left is whole.
static int proof(const row *r) {
    char files[33], path[200];
    uint64_t res64;
    volatile int stop = 1;
    kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &fft);
    remove_with_md5(PREFIX, "%s.prod.%d", 2);
    int rc = pp_save_products(ctx, r->k, r->n, 3, PROOF_POINTS, PREFIX, 1, &stop, &res64);
    kite_ctx_free(ctx);
    if (rc != PP_ABORTED) return fail(r, "stop while making the products", rc, 0, 0);
    for (int have = 0; have <= 4; have++) {
        for (int i = have; i < 4; i++) remove_with_md5(PREFIX, "%s.prod.%d", i);
        remove_with_md5(PREFIX, "%s.cert", 0);
        if (have % 2) {  // the next one half written
            snprintf(path, sizeof path, "%s.prod.%d", PREFIX, have);
            FILE *f = have < 4 ? fopen(path, "wb") : NULL;
            if (f) fwrite("\xd4\x3c\x2b\x9f\x04", 1, 5, f), fclose(f);
        }
        rc = make_proof(r, PREFIX, PROOF_POINTS, fft, files);
        if (rc || strcmp(files, r->files16)) return fail(r, "proof with products already made", rc, (uint64_t)have, 0);
    }
    return 0;
}

static int llr(const row *r, int kill) {
    kite_llr_result res;
    interruption in = {.kill = kill};
    uint64_t resume_at = 0;
    for (int i = 0; i <= STOPS; i++) {
        in.stop = 0;
        in.stop_at = i < STOPS ? place(r, i) : 0;
        if (in.stop_at && in.stop_at <= resume_at) continue;
        kite_llr_opts o = {.fft = fft, .checkpoint = verified, .checkpoint_secs = 1e-9, .progress = interrupt,
                           .progress_arg = &in, .abort_flag = &in.stop};
        int rc = kite_llr(r->k, r->n, &o, &res);
        if (!rc && res.factor && r->verdict == 'f') return 0;  // found before the test starts
        if (!in.stop_at && !rc) break;
        if (rc != KITE_LLR_ABORTED) return fail(r, "LLR test", rc, 0, 0);
        if (kill) keep(verified, 1);
        if (kite_llr_checkpoint_iter(verified, r->k, r->n, &resume_at, NULL)) resume_at = 0;
        if (resume_at > in.stopped_at || (!kill && resume_at != in.stopped_at))
            return fail(r, "LLR checkpoint", rc, resume_at, in.stopped_at);
    }
    if (res.resumed_at != resume_at) return fail(r, "LLR restart", 0, res.resumed_at, resume_at);
    if (res.is_prime != (r->verdict == 'p') || (r->verdict == 'c' && res.res64 != r->llr))
        return fail(r, "LLR test", 0, res.res64, r->llr);
    return 0;
}

int main(int argc, char **argv) {
    row *rows;
    uint64_t nmax = argc > 4 ? strtoull(argv[4], 0, 10) : UINT64_MAX;
    int count = argc > 2 && !parse_backend(argv[2], &fft.backend) ? read_rows(argv[1], NMIN, nmax, 1, PARTS, &rows) : 0;
    if (count < 1) {
        fprintf(stderr, "usage: %s CSV BACKEND [THREADS [NMAX]]\n", argv[0]);
        return 2;
    }
    if (no_engine(fft.backend)) return NO_ENGINE;
    if (argc > 3) fft.threads = use_threads((uint32_t)atoi(argv[3]));
    snprintf(verified, sizeof verified, "%s.ckpt", PREFIX);
    snprintf(unverified, sizeof unverified, "%s.u.ckpt", PREFIX);
    int done = 0;
    for (const row *r = rows; r < rows + count; r++) {
        int bad = fermat(r, 0, 0, "stopped") || fermat(r, 1, 0, "killed") || fermat(r, 1, 1, "killed after an error") ||
                  proof(r) || llr(r, 0) || llr(r, 1);
        remove_files(PREFIX);
        done += !bad;
    }
    free(rows);
    printf("%d of %d numbers stopped and killed at %d places each, all as GMP's\n%s\n", done, count, STOPS,
           fails ? "FAILED" : "PASSED");
    return fails != 0;
}
