#!/bin/sh
# Fails if a kite-prst can run on gwnum. Releases leave gwnum out: it is in a build only when CMake is given
# KITE_GWNUM_DIR, and its licence is not kite's. The release builds run this on what they made.
# Usage: tools/check-no-gwnum.sh KITE_PRST
set -eu
kp=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
dir=$(mktemp -d); trap 'rm -rf "$dir"' EXIT
cd "$dir"
run() { "$kp" "1203*2^2003-1" -d -fermat a 3 2>&1 | grep -c 'RES64: [0-9A-F]' || true; }
[ "$(run)" = 1 ] || { echo "$1 cannot run a test at all"; exit 1; }
[ "$(KITE_BACKEND=gwnum run)" = 0 ] || { echo "$1 has gwnum in it"; exit 1; }
echo "checked: no gwnum in $1"
