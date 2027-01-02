#!/bin/sh
# Fails unless a kite-prst has gwnum in it and gets a test right on it. The Linux release build runs this on
# what it made, and tools/build-windows-cuda.ps1 does the same.
# Usage: tools/check-gwnum.sh KITE_PRST
set -eu
kp=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
dir=$(mktemp -d); trap 'rm -rf "$dir"' EXIT
cd "$dir"
out=$(KITE_BACKEND=gwnum "$kp" "1203*2^90001-1" -d -fermat a 3 2>&1) || true
case $out in
*"RES64: 4BE9F1953E350085"*) echo "checked: $1 has gwnum" ;;
*) echo "$1 did not get a test right on gwnum: $out"; exit 1 ;;
esac
