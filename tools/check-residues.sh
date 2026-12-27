#!/bin/bash
# check-residues.sh KITE_PRST LIST [AT_ONCE [ODD|EVEN]]: full tests of the reference numbers in LIST
# (tests/reference_residues.txt), AT_ONCE at a time (default 4), smallest n first. ODD or EVEN takes
# every other one, to split the list between two GPUs. KITE_BACKEND and KITE_CUDA_* pass through, so
# KITE_CUDA_FIELD=tp3 checks three primes. Exits 1 if any residue differs or is missing.
exe=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); at=${3:-4}; half=${4:-ALL}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
one() {
    mkdir -p "$tmp/$1.$2" && cd "$tmp/$1.$2" || exit 1
    r=$("$exe" "$1*2^$2-1" -fermat a 3 2>&1 | tr '\r' '\n' | sed -n 's/.*RES64: \([0-9A-F]*\).*/\1/p' | tail -1)
    if [ "$r" = "$3" ]; then echo "ok    $1*2^$2-1 $r"; else echo "WRONG $1*2^$2-1 got '$r', expected $3"; fi
}
export -f one; export exe tmp
grep -v '^#' "$2" | sort -n -k2 | awk -v h="$half" 'h == "ALL" || (NR % 2 == 1) == (h == "ODD")' |
    xargs -P "$at" -L 1 bash -c 'one "$1" "$2" "$3"' _ | tee "$tmp/out"
want=$(grep -v '^#' "$2" | awk -v h="$half" 'h == "ALL" || (NR % 2 == 1) == (h == "ODD")' | wc -l)
good=$(grep -c '^ok' "$tmp/out")
echo "$good of $((want)) residues match"; [ "$good" -eq "$want" ]
