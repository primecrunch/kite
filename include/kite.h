// kite: fast modular squaring modulo N = k*2^n + c for PRP testing.
//
// Numbers live in an FFT-friendly weighted representation owned by a context.
// All arithmetic is modulo N.
#ifndef KITE_H
#define KITE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KITE_VERSION "0.1.51"

typedef struct kite_ctx kite_ctx;
typedef struct kite_num kite_num;

typedef enum {
    KITE_BACKEND_AUTO = 0,
    KITE_BACKEND_REF = 1,   // portable scalar C (correctness oracle)
    KITE_BACKEND_NEON = 2,  // AArch64 NEON assembly
    KITE_BACKEND_SME = 3,   // M4+ SME/SME2 assembly
    KITE_BACKEND_C2P = 4,   // two-pass layout in portable C (structure reference)
    KITE_BACKEND_CUDA = 5,  // NVIDIA GPU, integer NTT (builds with CUDA only)
    KITE_BACKEND_GWNUM = 6, // x86-64: the gwnum library's FFTs (builds with KITE_GWNUM_DIR only);
                            // k = 1 is refused, and fft_len is a minimum
} kite_backend;

typedef struct {
    kite_backend backend;
    uint32_t fft_len;      // 0 = choose automatically
    uint32_t threads;      // 0 or 1 = single threaded
    // FFT stage order: 0 = from the tuning file (default order if untuned),
    // else 1 + bits: bit 0 column radices ascending, bit 1 row radices ascending
    uint32_t plan_order;
    // NEON backend: rows R of the four-step matrix (H = L/2 = R x C), 0 = from the tuning data,
    // else choose_shape's balance of pass-1 group (R x 128 bytes) against pass-2 scratch (C x 32).
    uint32_t rows;
    // 1 = choose the FFT length at the round-off limit (kite_fit_bpw) rather than with a margin:
    // for callers that recover from a high round-off one operation at a time, as kite_prp does.
    uint32_t edge;
    // 0 = the backend's usual arithmetic. A run that checks another by doing the same work again
    // asks for variant + 1, so the two do not repeat each other's arithmetic: CUDA ignores
    // fft_len (it sizes its transform from k and n), and takes the other field or a smaller digit
    // size instead. The FFT backends ignore it; a different fft_len already differs for them.
    uint32_t variant;
} kite_opts;

// Only c = -1 (Riesel) is supported for now.
kite_ctx *kite_ctx_new(uint64_t k, uint64_t n, int32_t c, const kite_opts *o);
void kite_ctx_free(kite_ctx *ctx);
// A check of ctx's work failed: nothing it holds on the GPU is kept for a later context.
void kite_ctx_distrust(kite_ctx *ctx);
uint32_t kite_fft_len(const kite_ctx *ctx);
// The length of the transform ctx squares with: kite_fft_len on the CPU backends; on CUDA the NTT
// length, which the GPU backend chooses itself from k and n (kite_fft_len is then only the CPU
// choice, and unused).
uint32_t kite_transform_len(const kite_ctx *ctx);
// The primes the CUDA NTT works modulo, 1 to 3, each with its own transform of kite_transform_len
// points; 0 on the CPU backends.
uint32_t kite_transform_primes(const kite_ctx *ctx);
const char *kite_backend_name(const kite_ctx *ctx);
// The transform ctx uses, as PRST words it, e.g. "NEON FFT length 400K".
void kite_fft_description(const kite_ctx *ctx, char *buf, size_t len);
// 1 if the backend's arithmetic reports no round-off (CUDA): an error in it is not seen as a high
// round-off, so a result outside a Gerbicz check needs a second run at another variant.
int kite_exact(const kite_ctx *ctx);
uint32_t kite_variant(const kite_ctx *ctx);
// GPU: the number of tests of this size to run at once for the most throughput, measured the
// first time on this GPU (about 15 s) and cached in ~/.kite/cuda_tests.txt. 1 without CUDA.
// The measurements are only right with nothing else running on the GPU.
int kite_gpu_tests(uint64_t k, uint64_t n);
// GPU: what kite_gpu_tests returns when it has nothing to measure for this size, else 0. Takes
// no GPU time, so a caller can make room on the GPU before asking. 1 without CUDA.
int kite_gpu_tests_known(uint64_t k, uint64_t n);
// GPU: the same two, but a size measured only once, an hour or more ago, is measured a second time
// and the better answer kept, in case something else was using the machine the first time.
int kite_gpu_tests_again(uint64_t k, uint64_t n);
int kite_gpu_tests_again_known(uint64_t k, uint64_t n);
// GPU: a short description of the device a CUDA context runs on, e.g. "NVIDIA GeForce RTX
// 5070", or NULL for other backends.
const char *kite_gpu_name(const kite_ctx *ctx);

// GPU: the devices CUDA can see. A process uses the first; to use another, start it with
// CUDA_VISIBLE_DEVICES=<uuid> (kite-prst's host runs on one device that way).
typedef struct {
    int index;
    char uuid[48];   // "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx", what CUDA_VISIBLE_DEVICES takes
    char name[128];  // e.g. "NVIDIA GeForce RTX 5070"
    uint64_t memory;  // bytes
    int cc_major, cc_minor;  // compute capability
    int compatible;  // kite has GPU code that runs on it
} kite_gpu_device;
// Fills up to max devices and returns how many there are, or -1 with *why set when CUDA cannot
// be used (built without it, no driver, or one older than the CUDA runtime kite was built with).
int kite_gpu_devices(kite_gpu_device *out, int max, const char **why);
// The CUDA driver's version as major*1000 + minor*10 (12080 for 12.8), 0 if unknown.
int kite_gpu_driver_version(void);

kite_num *kite_num_new(kite_ctx *ctx);
void kite_num_free(kite_ctx *ctx, kite_num *x);
void kite_copy(kite_ctx *ctx, kite_num *dst, const kite_num *src);
void kite_set_u64(kite_ctx *ctx, kite_num *x, uint64_t v);

void kite_square(kite_ctx *ctx, kite_num *x);
void kite_square_n(kite_ctx *ctx, kite_num *x, uint64_t count);
void kite_mul(kite_ctx *ctx, kite_num *x, const kite_num *y);   // x = x*y
// x = y^(hi*2^64 + lo); x and y must differ, and the exponent must not be 0.
void kite_pow(kite_ctx *ctx, kite_num *x, const kite_num *y, uint64_t hi, uint64_t lo);
void kite_mul_small(kite_ctx *ctx, kite_num *x, int64_t m);   // x = x*m, |m| < 2^20
// x = x + y and x = x - y. The stored form is linear in the value, so these are element-wise;
// the result's digits are left unbalanced until the next square or mul renormalises them,
// so do not chain more than one add or sub between multiplications.
void kite_add(kite_ctx *ctx, kite_num *x, const kite_num *y);
void kite_sub(kite_ctx *ctx, kite_num *x, const kite_num *y);

// Largest |rounded - exact| seen since the last reset (0..0.5).
double kite_max_roundoff(const kite_ctx *ctx);
void kite_reset_roundoff(kite_ctx *ctx);
// Check round-off on every `every`-th squaring/multiplication (default 1).
void kite_set_roundoff_check(kite_ctx *ctx, uint32_t every);
// Sum check (NEON backend): on every 64th squaring the sum of the inverse FFT's outputs is
// compared with the square of the sum of its inputs, as gwnum does; a mismatch counts in
// kite_sum_errors and raises kite_max_roundoff past any limit. Costs ~0.2% at 1 in 64.
void kite_set_sum_check(kite_ctx *ctx, int on);
uint32_t kite_sum_errors(const kite_ctx *ctx);

// Fully reduce x into [0, N) as little-endian 64-bit limbs.
// `limbs` must hold kite_limbs(ctx) words.
size_t kite_limbs(const kite_ctx *ctx);
void kite_get_limbs(kite_ctx *ctx, const kite_num *x, uint64_t *limbs);
void kite_set_limbs(kite_ctx *ctx, kite_num *x, const uint64_t *limbs);
uint64_t kite_res64(kite_ctx *ctx, const kite_num *x);

// ---- Fermat PRP test ------------------------------------------------------

typedef struct {
    kite_opts fft;              // backend / FFT length (0 = auto) / threads
    uint32_t gerbicz_block;    // 0 = auto (~sqrt(n), at least 32)
    uint32_t gerbicz_blocks;   // blocks between checks; 0 = auto (block/4, at least 8)
    // 0 = 0.40. Above this the operation is redone carefully, x^2 as (x+r)(x-r)+r^2 for a fixed
    // random r, at the same FFT length; only if that is also over does the test go back to the
    // verified state with a larger FFT. Round-off is checked on every operation when the FFT
    // length is past kite_safe_bpw (as an fft.edge length is), else on every 4th.
    double max_roundoff;
    const char *checkpoint;    // save file path (NULL = none)
    double checkpoint_secs;    // 0 = 600
    // Unverified state, written every unverified_secs at a block boundary without a Gerbicz
    // check, so a test killed outright loses at most that long. A resume uses it if it is ahead
    // of the verified file; a failed check after it goes back to the verified state. Proof points
    // up to each save are reported with it, so they may be reported again after a failed check.
    const char *checkpoint_unverified;  // save file path (NULL = none)
    double unverified_secs;             // 0 = 60
    void (*progress)(void *arg, uint64_t iter, uint64_t n, double maxerr);
    void *progress_arg;
    // testing: corrupt the state at this iteration (0 = never); one past the last Gerbicz block
    // corrupts the first run of the tail instead
    uint64_t inject_fault_at;
    // More careful redos than this in one Gerbicz round move the test to a longer FFT at the
    // next block boundary (0 = B*M/1100 + 8: their cost passing ~2% of the round).
    uint32_t careful_per_round;
    // Proof points: ascending iteration positions (0..n) at which x_i is reported through
    // on_point, once a Gerbicz check (or the doubled tail) has verified it, or with an
    // unverified checkpoint. Points at or before a resumed checkpoint are not reported again.
    // A non-zero return stops the test with KITE_PRP_POINT_FAILED.
    const uint32_t *points;
    uint32_t npoints;
    int (*on_point)(void *arg, uint32_t index, uint64_t iter, const uint64_t *limbs);
    void *point_arg;
    // Optional: called before each checkpoint is written, verified or not, so a caller that
    // stores points in the background can make every point the checkpoint covers durable first
    // (a resumed test does not report them again). Non-zero stops the test, as for on_point.
    int (*points_sync)(void *arg);
    // When *abort_flag becomes non-zero the test writes a checkpoint at the last verified
    // state and returns KITE_PRP_ABORTED.
    volatile int *abort_flag;
} kite_prp_opts;

enum { KITE_PRP_ABORTED = -5, KITE_PRP_POINT_FAILED = -6 };

typedef struct {
    uint64_t res64;            // low 64 bits of base^(N-1) mod N
    int is_prp;
    uint32_t fft_len;          // final FFT length (on CUDA the CPU choice, unused)
    uint32_t transform_len;    // the transform it ran on: kite_transform_len
    uint32_t transform_primes; // and kite_transform_primes
    double maxerr;             // max round-off seen
    uint32_t gerbicz_errors;   // detected and recovered
    uint32_t roundoff_retries; // FFT length increases
    uint32_t careful_ops;      // operations redone carefully after a round-off over max_roundoff
    uint32_t sum_errors;       // squarings whose output sum did not match (redone carefully)
    int resumed;               // started from a checkpoint
    uint64_t resumed_at;       // iteration it resumed from
    double seconds;
} kite_prp_result;

// Fermat PRP test of k*2^n-1 to the given base. Returns 0 on success (result
// in *res), negative on failure.
int kite_prp(uint64_t k, uint64_t n, uint32_t base, const kite_prp_opts *o, kite_prp_result *res);

// ---- LLR (Morrison) test, as PRST computes it ------------------------------------

typedef struct {
    kite_opts fft;             // backend / FFT length (0 = auto) / threads
    double max_roundoff;       // 0 = 0.40
    const char *checkpoint;    // save file path (NULL = none)
    double checkpoint_secs;    // 0 = 600
    void (*progress)(void *arg, uint64_t iter, uint64_t total, double maxerr);
    void (*on_confirm)(void *arg, int run);  // a composite result is being confirmed
    void *progress_arg;
    volatile int *abort_flag;  // as for kite_prp; returns KITE_LLR_ABORTED
    // Testing hooks. A fault corrupts the value after doubling inject_fault_at (1-based, 0 =
    // never) in each run whose bit is set in inject_fault_runs (0 = run 0 only). A round-off
    // fault makes run 0's first check at or after doubling inject_roundoff_at (or the check
    // after the Lucas ladder, with inject_roundoff_ladder) fail once.
    uint64_t inject_fault_at;
    uint32_t inject_fault_runs;
    uint64_t inject_roundoff_at;
    int inject_roundoff_ladder;
} kite_llr_opts;

typedef struct {
    int is_prime;              // N is prime
    uint64_t factor;           // non-zero: a small factor found while choosing P
    uint64_t res64;            // low 64 bits of V_{k*2^(n-1)}(P, -1) when composite
    uint32_t P;
    uint32_t fft_len;          // as in kite_prp_result, with the two below
    uint32_t transform_len;
    uint32_t transform_primes;
    double maxerr;
    uint32_t roundoff_retries;
    uint32_t confirm_runs;     // extra complete runs made to confirm a composite result
    int resumed;
    uint64_t resumed_at;
    double seconds;
} kite_llr_result;

enum { KITE_LLR_ABORTED = -5 };

// LLR test of k*2^n-1 (k odd, n >= 3) with PRST's choice of P and Q = -1. 0 on success.
int kite_llr(uint64_t k, uint64_t n, const kite_llr_opts *o, kite_llr_result *res);
// P as PRST chooses it, and a factor of N found from it (0 if none).
int kite_llr_choose_P(uint64_t k, uint64_t n, uint32_t *P, uint64_t *factor);
// Iteration and run (0 = first, 1-2 = confirmation) a checkpoint resumes from; run may be NULL.
int kite_llr_checkpoint_iter(const char *path, uint64_t k, uint64_t n, uint64_t *iter, int *run);

// Iteration a checkpoint written by kite_prp for this test resumes from. 0 on success.
int kite_prp_checkpoint_iter(const char *path, uint64_t k, uint64_t n, uint32_t base,
                            uint64_t *iter);

// Testing hook: perturb a number's internal representation.
void kite_debug_corrupt(kite_ctx *ctx, kite_num *x);

#ifdef __cplusplus
}
#endif
#endif
