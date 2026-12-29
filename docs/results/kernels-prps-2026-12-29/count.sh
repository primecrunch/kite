#!/bin/bash
# counts picked by 0.1.48 (3%) and the branch (1%), fresh caches each time, mirrored order
cd /root/work; export KITE_BACKEND=cuda; i=0
for s in $1; do k=${s%:*}; n=${s#*:}
  for b in old new new old; do i=$((i+1)); rm -f c$i.f c$i.t
    p=$(KITE_CUDA_CACHE=$PWD/c$i.f KITE_CUDA_TESTS_CACHE=$PWD/c$i.t ./kite-$b -gpu-tests $k $n | tail -1)
    echo "$n $b picks: $p | $(grep -v '|graphs' c$i.t | sed 's/^[^ ]* //' | tr '\n' ';')"
  done
done; echo COUNT DONE
