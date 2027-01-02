// The same test run twice has to do the same arithmetic: the same round-off to the last bit and the same
// redos, and on 1, 2 and 4 threads (no more than the cores) the same residue and proof files, which are
// GMP's (reference.csv). A difference means kite read memory it had not set, or threads ran in an order
// they should not.
// Usage: test_repeat CSV BACKEND [NMAX]
#include "reference.h"

enum { PROOF_POINTS = 16, NMIN = 2000, PARTS = 89 };  // every PARTS'th number from n = NMIN
static const char *PREFIX = "test_repeat";

int main(int argc, char **argv) {
    const uint32_t two = use_threads(2), four = use_threads(4), THREADS[] = {1, 1, two, two, four, four};
    enum { RUNS = sizeof THREADS / sizeof THREADS[0] };
    kite_backend backend;
    row *rows;
    int fails = 0;
    uint64_t nmax = argc > 3 ? strtoull(argv[3], 0, 10) : UINT64_MAX;
    int count = argc > 2 && !parse_backend(argv[2], &backend) ? read_rows(argv[1], NMIN, nmax, 1, PARTS, &rows) : 0;
    if (count < 1) {
        fprintf(stderr, "usage: %s CSV BACKEND [NMAX]\n", argv[0]);
        return 2;
    }
    if (no_engine(backend)) return NO_ENGINE;
    for (const row *r = rows; r < rows + count; r++) {
        kite_prp_result res[RUNS];
        uint32_t at[PROOF_POINTS + 1];
        pp_points((uint32_t)r->n, PROOF_POINTS, at);
        for (int i = 0; i < RUNS; i++) {
            kite_opts fft = {.backend = backend, .threads = THREADS[i]};
            kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &fft);
            if (!ctx) return printf("FAIL no %s FFT for %" PRIu64 "*2^%" PRIu64 "-1\n", argv[2], r->k, r->n), 1;
            proof_files files = {r->k, r->n, PREFIX, kite_limbs(ctx)};
            kite_ctx_free(ctx);
            kite_prp_opts o = {.fft = fft, .points = at, .npoints = PROOF_POINTS + 1, .on_point = save_point, .point_arg = &files};
            char hash[33] = "";
            remove_files(PREFIX);
            int rc = kite_prp(r->k, r->n, 3, &o, &res[i]);
            if (!rc) rc = make_proof(r, PREFIX, PROOF_POINTS, fft, hash);
            if (rc || res[i].res64 != r->fermat || strcmp(hash, r->files16)) {
                printf("FAIL %" PRIu64 "*2^%" PRIu64 "-1 on %u threads: status %d, RES64 %016" PRIX64 ", files %s\n", r->k,
                       r->n, THREADS[i], rc, res[i].res64, hash);
                fails++;
            }
            const kite_prp_result *a = &res[i], *b = &res[i - i % 2];
            if (a->maxerr != b->maxerr || a->fft_len != b->fft_len || a->careful_ops != b->careful_ops ||
                a->roundoff_retries != b->roundoff_retries || a->gerbicz_errors != b->gerbicz_errors ||
                a->sum_errors != b->sum_errors) {
                printf("FAIL %" PRIu64 "*2^%" PRIu64 "-1 twice on %u threads: round-off %.17g and %.17g, redos %u and %u, "
                       "moves up %u and %u\n", r->k, r->n, THREADS[i], b->maxerr, a->maxerr, b->careful_ops,
                       a->careful_ops, b->roundoff_retries, a->roundoff_retries);
                fails++;
            }
        }
    }
    remove_files(PREFIX);
    free(rows);
    printf("%d numbers, each twice on 1, %u and %u threads\n%s\n", count, two, four, fails ? "FAILED" : "PASSED");
    return fails != 0;
}
