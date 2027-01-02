# CUDA change workflow

How a change to the CUDA backend (`src/cuda.cu`, `src/cuda_tp.cuh`) gets from an idea to a
release. Written after cuda-todo 7.2, which shipped in kite 0.1.25 and was reverted in 0.1.26:
it was timed only on orca's CUDA 13.1 builds, and the release's CUDA 12.8 build of the same source
was 4 to 6% slower (step 2). Open work is in [cuda-todo.md](cuda-todo.md).

The rule the steps serve: a change ships if it helps the best tests-at-once throughput, which is
what production and the GPU benchmark's score run. A faster single test or a cleaner profile is
not enough on its own (cuda-todo 2.2 got one test 14% faster and production 13 to 25% slower;
7.2's first version removed every bank conflict and lost 3.9% at n = 1.93M).

## 1. The machine

The only NVIDIA card to hand is the RTX 5070 (sm_120, 48 MB L2) in orca, native Linux. Edit on
the Mac (no nvcc there); build, test and measure on orca over ssh. orca is also the primecrunch
prod database host; GPU work costs it little CPU.

Before any timing, the GPU must be idle:

```sh
ssh orca 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader;
          nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader; pgrep -af "bin/crunch|kite-prst"'
```

If crunch or a `kite-prst -host` is there, ask Andy to stop crunch for the duration. Crunch's host stays for 120 s after its
last test: wait until it has gone, as both stalls of 2026-12-29 (13 and 32 s) came in the batch where it exited. Say when the
work is done so it can be restarted.

Tools on orca: CUDA 13.1 (`/usr/local/cuda/bin`), compute-sanitizer, Nsight Compute (`ncu`,
needs `sudo -E`: profiling counters are admin-only), Nsight Systems (`nsys`), GMP, prst at
`~/bin/prst` (not on the non-interactive PATH). Scratch scripts and old builds live in
`~/kite-scratch`.

## 2. Two builds side by side

Build the base (the last release, from `main`) and the branch from the same toolchain on the same
day, in separate directories, and compare those two, never against numbers from an earlier day:

```sh
rsync -a --delete --exclude .git --exclude 'build*' ./ orca:kite-base/   # on main
rsync -a --delete --exclude .git --exclude 'build*' ./ orca:kite-NAME/   # on the branch
ssh orca 'cd ~/kite-NAME && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKITE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  && cmake --build build -j 16'
```

Keep each variant tried in its own directory (`kite-swz`, `kite-swz2`, ...) so any of them can be
run again.

orca's builds use nvcc 13.1; releases are built by `tools/build-linux-cuda.sh` in Docker with
CUDA 13.0 since 0.1.27 (12.8 before), and different compilers make different code from the same
source: 7.2's swizzle was neutral under 13.1 and 4 to 6% slower under 12.8, and 13.0 runs 1 to 3%
more tests at once than 13.1 on unchanged source. Use orca's builds to explore; any variant that
might ship must also be timed as a release-toolchain build. orca has no Docker; the Mac does,
with the image cached, and `KITE_CUDA_SMS=120` builds the 5070's code only (about 80 s):

```sh
KITE_CUDA_SMS=120 tools/build-linux-cuda.sh          # on the Mac: build-linux-cuda/kite-prst
scp build-linux-cuda/kite-prst orca:kite-scratch/kite-prst-NAME-rel
```

Build the base the same way from `main` (or use the previous release's binary, step 8).

## 3. Check the claim before coding

If the change rests on a model of the hardware (bank conflicts, occupancy, L2 footprint), check
the model against the code first. For 7.2, a short Python script enumerated every shared-memory
access pattern in `tp_cols` and `k_tp` for each (G, C) the code launches and counted wavefronts
per warp under each candidate index function. It confirmed the review's C = 32 conflict and found
that its "drop the padding for C > 1" would have added one at C = 16.

Find which shapes production runs with `KITE_CUDA_KBENCH=1` (it prints P, b, G0 and the kernels,
fused or not):

```sh
KITE_CUDA_FIELD=tp KITE_CUDA_KBENCH=1 ~/kite-base/build/kite time 2393 1927265 --backend cuda --iters 2000
```

The default low group is G0 = 11 below logm 20, 12 from there.

## 4. Profile: did it do what it claimed?

`ncu` shows whether the mechanism changed, separately from whether time did:

```sh
KITE_CUDA_FIELD=tp sudo -E /usr/local/cuda/bin/ncu --kernel-name regex:k_tp --launch-skip 30 \
  --launch-count 6 --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,\
gpu__time_duration.sum ~/kite-NAME/build/kite time 2393 1927265 --backend cuda --iters 20
```

For L2 questions add `lts__t_sector_hit_rate.pct`. ncu's kernel times are taken under its own
clock and serialisation: compare them base against branch, not with kbench.

A mechanism that changes while the time does not says that resource was not the limit (7.2: the
top group's shared-memory wavefronts halved, its time stayed the same).

## 5. Measure: one test and tests at once, ABBA

kbench per-kernel times are a first look only (one 200-rep run each, noisy at the 2% level). The
measurement that decides is `kite throughput`, base and branch alternated ABBA, at the counts
kite picks on the 5070 for each size:

| n | shape | tests at once |
| --- | --- | --- |
| 1,000,000 | 3·2^15, radix fused | 7 |
| 1,927,265 | 3·2^16, radix fused | 4 |
| 3,500,000 | 3·2^17, radix fused | 3 |
| 4,666,096 | 2^19, no radix | 2 |

```sh
export KITE_CUDA_FIELD=tp
for b in base NAME NAME base; do
  ~/kite-$b/build/kite throughput 2393 1927265 --backend cuda --configs 1x1,4x1 --secs 10
done
```

Where the difference is within a couple of percent, repeat at that size with `--secs 20` and
four runs of each (ABBA BAAB), and report the means with their ranges. If the ranges overlap,
call it unchanged.

The release-toolchain builds are `kite-prst` only. Time them, and release binaries, with the host's own
tests-at-once measurement (the one the client and the GPU benchmark use), each run with fresh
caches so it measures rather than reads:

```sh
W=~/kite-scratch/gt; mkdir -p $W; export KITE_BACKEND=cuda; i=0
for b in 0.1.N NAME-rel NAME-rel 0.1.N; do   # 0.1.N: the last release i=$((i+1))
  KITE_CUDA_CACHE=$W/f$i.txt KITE_CUDA_TESTS_CACHE=$W/t$i.txt \
    ~/kite-scratch/kite-prst-$b -gpu-tests 2393 1927265 >/dev/null
  echo "$b $(tail -1 $W/t$i.txt | cut -d' ' -f2-)"   # count chosen, then squarings/s at 1, 2, ...
done
```

## 6. Correctness at production size

1. `tools/test.sh --long` on the machine with the card: each arithmetic (`tp`, `tp3`, `gold`) at every
   transform length up to n = 20M, the reference set, and full tests with proofs to n = 2.05M, all against
   GMP. `ctest -L cuda` in a build directory runs the GPU's tests alone.
2. Full tests at the sizes above with both builds, RES64 compared; base is the reference. About
   20 minutes with the two builds running side by side:
   `~/kite-$b/build/kite prp 2393 $n --backend cuda`.
3. Shapes production can reach that these sizes do not, forced with env on the branch build and
   compared with base's residue at the same n. For example at n = 3.5M: `KITE_CUDA_G0=8` (Gu = 9,
   C = 16), `KITE_CUDA_G0=10` (Gu = 7), `KITE_CUDA_G0=12` (low group 4096); `KITE_CUDA_FUSE=0`
   for the unfused path. G0 must be 8 to 12 (`tp_low` sends anything else to 12).

Rerun 1 on the final build if the code changed after an earlier run.

## 7. Record

- `docs/cuda-todo.md`: tick the item, with what was done, the tables, what was checked, and the
  card still needed for anything the 5070 cannot show.
- `journal.md`: a dated entry, including what was tried and dropped and why.

## 8. Release

kite releases are a version-bump commit on `main` and a tag; the tag starts
`.github/workflows/release-from-version-tag.yml`, which builds the macOS arm64, Linux CUDA and
Windows CUDA packages side by side, then publishes them with `SHA256SUMS`.

```sh
# include/kite.h: #define KITE_VERSION "0.1.N"
git commit -am "kite 0.1.N: ..."          # on the branch; summary lines as in earlier releases
git checkout main && git merge --ff-only BRANCH
git tag -a v0.1.N -m "kite 0.1.N"
git push origin main && git push origin v0.1.N
gh run list --limit 3                      # "Release from version tag" and the tests
gh release view v0.1.N                     # once the release workflow has finished: five assets
```

A kernel change also needs timing on an RTX 4090 at n = 600k (`vastcrunch bench`, about $0.40 an hour) before the
version bump: 0.1.45 passed on the 5070 and 5090 and was 8% slower there (cuda-todo 9.1).

Before embedding, time the release's `kite-prst` (from `kite-0.1.N-linux-amd64-cuda.tar.gz`,
checked against `SHA256SUMS`) against the previous release's with `-gpu-tests` as in step 5,
at 1M and 1.93M. The embed waits until it is at least as fast. (0.1.25 skipped this; Andy's GPU
benchmark run on the new client found the regression.)

The primecrunch client embeds kite separately: a primecrunch PR "embed kite 0.1.N" (as #1384),
then a client release. Users only get the change from that client release.

GPU changes we cannot measure on the 5070 (WSL2 launch cost, small-L2 cards, 4090/5090) go to
3C-714 on the forum (thread 120) with the release, naming what to run.
