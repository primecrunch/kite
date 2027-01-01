#!/bin/bash
# make_reference.sh MAKE_REFERENCE [AT_ONCE] > tests/reference.csv: the reference answers, from GMP.
# About 70 minutes of processor time; AT_ONCE jobs run together (default 4).
exe=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); at=${2:-4}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
export exe tmp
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
xargs -P "$at" -L 1 bash -c '"$exe" "$@" > "$tmp/$2.csv" || exit 255' _ < "$tmp/jobs" || exit 1
echo "# Answers for k*2^n-1 computed with GMP by tools/make_reference.sh, independent of kite's FFTs."
echo "# k,n,fermat,llr,cert16,cert512: tools/make_reference.c says what each is. tests/test_reference.c reads it."
cat "$tmp"/*.csv | sort -t, -k2,2n -k1,1n -u
