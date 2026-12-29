#!/bin/bash
# PRPS kernels at sizes where it starts slowly: capture 4 s after 45 s
cd /root/work; while pgrep -f count.sh >/dev/null; do sleep 3; done
N=/opt/nvidia/nsight-systems/2024.6.2/bin/nsys
for s in $1; do k=${s%:*}; n=${s#*:}; for r in 1 2; do rm -rf run/*
 (cd run && PRIMESEEKER_LAYOUT_MODE=serial timeout 120 $N profile -t cuda --cuda-graph-trace=node --duration 16 --kill sigterm -f true -o ../prof/L$n-$r ../PRPS --tuning-cache-dir ../ptune --check "$k*2^$n-1" 3 >../prof/L$n-$r.log 2>&1)
 $N export --type sqlite -f true -o prof/L$n-$r.sqlite prof/L$n-$r.nsys-rep >/dev/null 2>&1; echo "== prps $n run $r"; python3 kern.py prof/L$n-$r.sqlite || { tr '\r' '\n' <prof/L$n-$r.log | head -c 1500; }
done; done; echo LONG DONE
