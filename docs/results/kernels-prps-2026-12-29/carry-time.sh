#!/bin/bash
# best rates with the carry step cut down: base, then 1 no wait, 2 no coordination, 3 nothing; mirrored
cd /root/work; export KITE_BACKEND=cuda KITE_CUDA_FIELD=tp KITE_CUDA_GRAPH=0; i=0
nvidia-smi --query-gpu=name,power.limit,driver_version --format=csv,noheader
for s in $1; do k=${s%:*}; n=${s#*:}
  for b in base v1 v2 v3 v3 v2 v1 base; do i=$((i+1)); rm -f t$i.f t$i.t
    p=$(KITE_CUDA_CACHE=$PWD/t$i.f KITE_CUDA_TESTS_CACHE=$PWD/t$i.t ./kite-$b -gpu-tests $k $n 2>/dev/null | tail -1)
    echo "$n $b $p | $(tail -1 t$i.t | cut -d' ' -f3-)"
  done
done; echo TIME DONE
