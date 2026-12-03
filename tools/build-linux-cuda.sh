#!/bin/sh
# Release build of kite-prst for Linux x86-64 with the CUDA backend, in Docker: Ubuntu 22.04
# (glibc 2.35) and CUDA 12.8 (NVIDIA driver 570 or newer), so it runs on more systems than a build
# on a current host would. GPU code for the RTX 20 to 50 series and the data-centre parts from the
# A100 to the B200 and B300 (sm_75 to sm_120; sm_100 code runs on sm_103 too), plus PTX for later
# ones (PTX only compiles for a GPU at least as new as sm_120). The CUDA runtime and the C/C++
# runtimes are linked statically; the NVIDIA driver supplies libcuda at run time. Output:
# build-linux-cuda/kite-prst.
# Runs on an Apple Silicon Mac too (Docker emulates x86-64), just slower.
set -eu
cd "$(dirname "$0")/.."
docker run --rm --platform linux/amd64 -v "$PWD":/src -w /src nvidia/cuda:12.8.1-devel-ubuntu22.04 sh -c '
  set -e
  apt-get update -qq && apt-get install -y -qq cmake libgmp-dev python3 >/dev/null
  cmake -S . -B build-linux-cuda -DCMAKE_BUILD_TYPE=Release -DKITE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual" \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++" >/dev/null
  cmake --build build-linux-cuda -j "$(nproc)" --target kite-prst
  strip build-linux-cuda/kite-prst'
ls -l build-linux-cuda/kite-prst
