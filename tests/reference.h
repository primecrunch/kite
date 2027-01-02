// The answers in reference.csv and full_size.csv, and a test's proof files as kite-prst writes them, for
// the tests that call the library.
#pragma once

#include "common.h"
#include "internal.h"
#include "prstproof.h"

enum { MAX_POINTS = 512 };

typedef struct {
    uint64_t k, n, fermat, llr, cert16, cert512;
    char verdict;  // of the LLR test: 'p'rime, 'f'actor or 'c'omposite; '-' for none
    char files16[33], files512[33];
} row;

// The lines with n from nmin to nmax, or the part'th of every parts of them. Returns how many, or -1 if the
// file is not as expected.
static inline int read_rows(const char *path, uint64_t nmin, uint64_t nmax, int part, int parts, row **rows) {
    FILE *f = fopen(path, "r");
    char line[400], verdict[32], cert512[32];
    int cap = 0, line_no = 0, count = 0;
    *rows = NULL;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        row r = {0};
        if (line[0] == '#') continue;
        if (sscanf(line, "%" SCNu64 ",%" SCNu64 ",%" SCNx64 ",%31[^,],%" SCNx64 ",%31[^,],%32[^,],%32s",
                   &r.k, &r.n, &r.fermat, verdict, &r.cert16, cert512, r.files16, r.files512) != 8 ||
            (!strcmp(cert512, "-")) != (r.n < MAX_POINTS)) {
            fclose(f);
            return -1;
        }
        r.verdict = !strcmp(verdict, "prime") ? 'p' : !strcmp(verdict, "factor") ? 'f' : verdict[0] == '-' ? '-' : 'c';
        if (r.verdict == 'c') r.llr = strtoull(verdict, 0, 16);
        r.cert512 = strtoull(cert512, 0, 16);
        if (r.n < nmin || r.n > nmax || line_no++ % parts != part - 1) continue;
        if (count == cap) *rows = realloc(*rows, (size_t)(cap = cap ? 2 * cap : 1024) * sizeof **rows);
        (*rows)[count++] = r;
    }
    fclose(f);
    return count;
}

typedef struct {
    uint64_t k, n;
    const char *prefix;
    size_t limbs;
} proof_files;

// kite_prp's on_point, with a proof_files as its argument
static inline int save_point(void *arg, uint32_t index, uint64_t iter, const uint64_t *limbs) {
    const proof_files *p = arg;
    char path[200];
    pp_giant g = {malloc(8 * p->limbs), (int32_t)(2 * p->limbs)};
    for (size_t i = 0; i < p->limbs; i++) {
        g.w[2 * i] = (uint32_t)limbs[i];
        g.w[2 * i + 1] = (uint32_t)(limbs[i] >> 32);
    }
    while (g.len && !g.w[g.len - 1]) g.len--;
    snprintf(path, sizeof path, "%s.proof.%u", p->prefix, index);
    int rc = pp_write_unsynced(path, PP_TYPE_VALUE, pp_proof_fingerprint(p->k, p->n, 3), (int32_t)iter, &g, 1);
    pp_giant_free(&g);
    return rc;
}

static inline void file_name(char path[200], const char *prefix, int points, int i) {
    if (i <= points) snprintf(path, 200, "%s.proof.%d", prefix, i);
    else if (1 << (i - points - 1) < points) snprintf(path, 200, "%s.prod.%d", prefix, i - points - 1);
    else snprintf(path, 200, "%s.cert", prefix);
}

// MD5 of every file of a proof, one after the other, as tools/make_reference.c orders them: points,
// products, certificate. An empty string if one is missing.
static inline void hash_files(const char *prefix, int points, char hex[33]) {
    static const int CHUNK = 1 << 16;
    char path[200], *buf = malloc((size_t)CHUNK);
    kite_md5 m;
    kite_md5_init(&m);
    hex[0] = 0;
    int count = points + 2;
    while (1 << (count - points - 2) < points) count++;
    for (int i = 0; i < count; i++) {
        file_name(path, prefix, points, i);
        FILE *f = fopen(path, "rb");
        if (!f) {
            printf("%s is missing\n", path);
            free(buf);
            return;
        }
        for (size_t got; (got = fread(buf, 1, (size_t)CHUNK, f));) kite_md5_update(&m, buf, got);
        fclose(f);
    }
    free(buf);
    kite_md5_final_hex(&m, hex);
}

static inline void remove_with_md5(const char *prefix, const char *what, int i) {
    char path[200];
    for (int md5 = 0; md5 < 2; md5++) {
        snprintf(path, sizeof path, what, prefix, i);
        if (md5) strcat(path, ".md5");
        remove(path);
    }
}

// All there can be, as a failed step leaves the files it did not get to.
static inline void remove_files(const char *prefix) {
    for (int i = 0; i <= MAX_POINTS; i++) remove_with_md5(prefix, "%s.proof.%d", i);
    for (int i = 0; i < 9; i++) remove_with_md5(prefix, "%s.prod.%d", i);
    remove_with_md5(prefix, "%s.cert", 0);
    remove_with_md5(prefix, "%s.ckpt", 0);
    remove_with_md5(prefix, "%s.u.ckpt", 0);
}

// The products and the certificate from the points under prefix, and the hash of all the files. Done
// again at the next FFT length if the round-off is over the limit, as kite-prst does.
static inline int make_proof(const row *r, const char *prefix, int points, kite_opts o, char files[33]) {
    int rc = -1;
    files[0] = 0;
    for (int longer = 0; longer < 2; longer++) {
        uint64_t res64;
        kite_ctx *ctx = kite_ctx_new(r->k, r->n, -1, &o);
        if (!ctx) return -1;
        o.fft_len = kite_next_fft_len(kite_fft_len(ctx) + 1);
        rc = pp_save_products(ctx, r->k, r->n, 3, points, prefix, 1, NULL, &res64);
        if (!rc) rc = pp_build_cert(ctx, r->k, r->n, 3, points, prefix, 1, &res64);
        kite_ctx_free(ctx);
        if (rc != PP_ROUNDOFF) break;
    }
    if (!rc) hash_files(prefix, points, files);
    return rc;
}
