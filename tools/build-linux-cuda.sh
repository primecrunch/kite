#!/bin/sh
# Release build of kite-prst for Linux x86-64 with the CUDA and gwnum backends, in Docker: Ubuntu 22.04
# (glibc 2.35) and CUDA 13.0 (NVIDIA driver 580 or newer), so it runs on more systems than a build
# on a current host would. CUDA 13.0 rather than 12.8 (driver 570): on an RTX 5070 its code runs
# 5.6 to 10% more tests an hour at n = 1M to 4.7M, and 13.1's 1 to 3% fewer than 13.0's (kite
# 0.1.27, docs/cuda-todo.md 8.1); 13.0 also matches the driver minimum, so its PTX compiles on
# every driver the binary runs on. GPU code for the RTX 20 to 50 series and the data-centre parts
# from the A100 to the B200 and B300 (sm_75 to sm_120; sm_100 code runs on sm_103 too), plus PTX
# for later ones (PTX only compiles for a GPU at least as new as sm_120). The CUDA runtime and the
# C/C++ runtimes are linked statically; the NVIDIA driver supplies libcuda at run time. Output:
# build-linux-cuda/kite-prst. gwnum is built here too (tools/get-gwnum.sh), and kept apart from a copy built
# on the host, whose glibc may be newer.
#
# It then checks the binary, since no GPU is needed to: it asks the system for nothing beyond libc
# and libm, needs no glibc newer than Ubuntu 22.04's, carries code for every GPU listed, and gets a test
# right on gwnum.
# Used by CI and the release workflow; runs on an Apple Silicon Mac too (Docker emulates x86-64),
# just slower. KITE_CUDA_SMS="120" builds for those GPUs only: the release toolchain's code for
# one card, to time before a release (see docs/cuda-workflow.md), in a fraction of the time.
set -eu
cd "$(dirname "$0")/.."
docker run --rm --platform linux/amd64 -e SMS="${KITE_CUDA_SMS:-75 80 86 89 90 100 120}" \
  -v "$PWD":/src -w /src nvidia/cuda:13.0.2-devel-ubuntu22.04 sh -c '
  set -e
  apt-get update -qq && apt-get install -y -qq cmake curl g++ make python3 >/dev/null
  gwnum=$(KITE_GWNUM_CACHE=/src/.cache/gwnum-ubuntu22.04 tools/get-gwnum.sh)
  sms="$SMS"
  archs=$(for s in $sms; do printf "%s-real;" $s; done)120-virtual
  cmake -S . -B build-linux-cuda -DCMAKE_BUILD_TYPE=Release -DKITE_CUDA=ON -DKITE_GWNUM_DIR="$gwnum" \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="$archs" \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++" >/dev/null
  cmake --build build-linux-cuda -j "$(nproc)" --target kite-prst
  b=build-linux-cuda/kite-prst
  strip $b

  needed=$(readelf -d $b | sed -n "s/.*(NEEDED).*\[\(.*\)\]/\1/p" | tr "\n" " ")
  for lib in $needed; do
    case $lib in libc.so.6|libm.so.6|ld-linux-x86-64.so.2) ;; *) echo "needs $lib"; exit 1 ;; esac
  done
  glibc=$(objdump -T $b | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1)
  [ "$(printf "%s\nGLIBC_2.35\n" $glibc | sort -V | tail -1)" = GLIBC_2.35 ] || { echo "needs $glibc"; exit 1; }
  elf=$(/usr/local/cuda/bin/cuobjdump --list-elf $b)
  for s in $sms; do echo "$elf" | grep -q "sm_$s\." || { echo "no GPU code for sm_$s"; exit 1; }; done
  /usr/local/cuda/bin/cuobjdump --list-ptx $b | grep -q "sm_120" || { echo "no PTX"; exit 1; }
  tools/check-gwnum.sh $b
  echo "checked: needs $needed; $glibc at most; GPU code for sm_$(echo $sms | sed "s/ /, sm_/g") and PTX"'
ls -l build-linux-cuda/kite-prst
