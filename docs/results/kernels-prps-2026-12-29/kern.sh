#!/bin/bash
# kernel times of both programs for one test, and the counts two kite builds pick. Run in /root/work
cd /root/work; mkdir -p prof; export KITE_BACKEND=cuda
N=$(ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | tail -1); N=${N:-$(command -v nsys)}; echo "nsys: $N"; $N --version
nvidia-smi --query-gpu=name,power.limit,driver_version --format=csv,noheader
rm -rf prof; mkdir -p prof
for s in $1; do k=${s%:*}; n=${s#*:}
  export KITE_CUDA_CACHE=$PWD/kf.txt KITE_CUDA_TESTS_CACHE=$PWD/kt.txt
  ./kite-prst -gpu-tests $k $n | tail -1
  mkdir -p run; (cd run && PRIMESEEKER_LAYOUT_MODE=serial timeout -s INT 25 ../PRPS --tuning-cache-dir ../ptune --check "$k*2^$n-1" 3 >/dev/null 2>&1)
  for r in 1 2; do
    mkdir -p run && rm -rf run/*
    (cd run && timeout 90 $N profile -t cuda --cuda-graph-trace=node --delay 6 --duration 4 --kill sigterm -f true -o ../prof/kite-$n-$r ../kite-prst "$k*2^$n-1" -d -fermat a 3 >../prof/kite-$n-$r.log 2>&1)
    (cd run && PRIMESEEKER_LAYOUT_MODE=serial timeout 90 $N profile -t cuda --cuda-graph-trace=node --delay 6 --duration 4 --kill sigterm -f true -o ../prof/prps-$n-$r ../PRPS --tuning-cache-dir ../ptune --check "$k*2^$n-1" 3 >../prof/prps-$n-$r.log 2>&1)
    for p in kite prps; do $N export --type sqlite -f true -o prof/$p-$n-$r.sqlite prof/$p-$n-$r.nsys-rep >/dev/null 2>&1; echo "== $p $n run $r"; python3 kern.py prof/$p-$n-$r.sqlite || tail -5 prof/$p-$n-$r.log; done
  done
done
echo KERN DONE
