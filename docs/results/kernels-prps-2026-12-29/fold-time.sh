#!/bin/bash
# best rates: base, T (no block order or waiting), L (no last-block count or fold 2), P (the new design); mirrored
cd ~/kite-scratch/carry; export KITE_BACKEND=cuda KITE_CUDA_FIELD=tp; i=0
nvidia-smi --query-gpu=name,power.limit,driver_version --format=csv,noheader
for s in $1; do k=${s%:*}; n=${s#*:}
  for b in base T L P P L T base; do i=$((i+1)); rm -f t$i.f t$i.t
    p=$(KITE_CUDA_CACHE=$PWD/t$i.f KITE_CUDA_TESTS_CACHE=$PWD/t$i.t ./kite-$b -gpu-tests $k $n 2>/dev/null | tail -1)
    echo "$n $b $p | $(tail -1 t$i.t | cut -d' ' -f3-)"
  done
done; echo TIME DONE
