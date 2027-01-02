#!/bin/bash
# The answers the tests compare with, from GMP alone. Needed again only if the numbers change or the
# proof files' format does.
#   make_reference.sh MAKE_REFERENCE reference [AT_ONCE] > tests/reference.csv      90 minutes of processor time
#   make_reference.sh MAKE_REFERENCE full [AT_ONCE] > tests/full_size.csv           several hours
#   test_fft_lengths list | make_reference.sh MAKE_REFERENCE lengths [AT_ONCE] > tests/fft_lengths.csv     an hour
# AT_ONCE jobs run together (default 4).
exe=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); what=$2; at=${3:-4}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
export exe tmp
run() { xargs -P "$at" -L 1 bash -c '"$exe" "$@" > "$tmp/$$.csv" || exit 255' _ < "$tmp/jobs" || exit 1; }
columns="# k,n,fermat,llr,cert16,cert512,files16,files512: tools/make_reference.c says what each is. tests/test_reference.c reads it."

case $what in
reference)
    # kind, number of jobs, rows a job, then k and n from and to. The seed is the job's number.
    while read -r kind jobs rows range; do
        for ((j = 0; j < jobs; j++)); do echo "$kind $((++seed)) $rows $range"; done
    done <<'R' > "$tmp/jobs"
any   1  300 3 9999 300 2000
any   12 100 3 9999 2001 20000
any   3  100 10001 1073741823 500 20000
any   15 10  3 9999 20001 100000
prime 2  125 3 9999 300 2000
prime 15 10  3 9999 2001 10000
R
    run
    echo "# Answers for k*2^n-1 computed with GMP by tools/make_reference.sh, independent of kite's FFTs."
    echo "$columns"
    cat "$tmp"/*.csv | sort -t, -k2,2n -k1,1n -u ;;
full)
    # The first two are in reference_residues.txt as well, with the residues PRST gave. On CUDA the
    # last ended with a wrong residue in 0.1.31.
    printf 'one %s\n' "9987 2054769" "9999 1000011" "9993 600002" > "$tmp/jobs"
    run
    echo "# As reference.csv, at the sizes primecrunch tests. No LLR."
    echo "$columns"
    cat "$tmp"/*.csv | sort -t, -k2,2n ;;
lengths)
    sort -t, -k1,1nr > "$tmp/jobs"
    xargs -P "$at" -n 1 bash -c 'echo "$1" | "$exe" squarings 500 > "$tmp/$$.csv" || exit 255' _ < "$tmp/jobs" || exit 1
    echo "# An FFT length, k and n of a number k*2^n-1 near the most that length can hold, and the MD5 of"
    echo "# x^(2^500) for the x of tests/start_value.h. From GMP (tools/make_reference.sh), for tests/test_fft_lengths.c."
    cat "$tmp"/*.csv | sort -t, -k1,1n -k3,3n ;;
*)
    sed -n 2,7p "$0" >&2
    exit 2 ;;
esac
