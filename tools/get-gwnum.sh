#!/bin/bash
# Downloads the source of a version of gwnum from mersenne.org, builds its library for this x86-64
# machine and prints the folder to give CMake as KITE_GWNUM_DIR. Each version is downloaded once, and
# kept in .cache/gwnum, which git ignores, or in KITE_GWNUM_CACHE.
#   tools/get-gwnum.sh              the version in tools/gwnum-version.txt, whose SHA-256 is there too
#   tools/get-gwnum.sh 31.07b02     another one, which is not checked against anything
# Needs curl, python3, make, and a C and a C++ compiler. gwnum has its own licence (gwnum's
# license.txt, in the same folder): see THIRD-PARTY-NOTICES.md.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
read -r pinned sha < "$root/tools/gwnum-version.txt"
version=${1:-$pinned}
[ "$version" = "$pinned" ] || { sha=; echo "gwnum $version: no SHA-256 to check it against" >&2; }
[[ $version =~ ^([0-9]+)\.([0-9]+)b([0-9]+)$ ]] || { echo "a version looks like 31.06b01, not $version" >&2; exit 2; }
major=${BASH_REMATCH[1]} minor=${BASH_REMATCH[2]} build=${BASH_REMATCH[3]}
case $(uname -s) in
Linux) os=linux64; [ "$(uname -m)" = x86_64 ] || { echo "gwnum is for x86-64" >&2; exit 2; } ;;
Darwin) os=mac64 ;;  # on Apple Silicon too, for an Intel build to run under Rosetta
*) echo "gwnum is not set up for $(uname -s) here" >&2; exit 2 ;;
esac

cache=${KITE_GWNUM_CACHE:-$root/.cache/gwnum}
dir=$cache/$version-$os
[ -f "$dir/$os/gwnum.a" ] && { echo "$dir"; exit 0; }
mkdir -p "$cache"
work=$(mktemp -d "$cache/build.XXXXXX")
trap 'rm -rf "${work:?}"' EXIT
url=https://www.mersenne.org/download/software/v$major/$major.$minor/p95v$major${minor}b$build.source.zip
echo "gwnum $version: downloading $url" >&2
curl -fsSL --retry 3 -o "$work/source.zip" "$url"
got=$(python3 -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$work/source.zip")
if [ -n "$sha" ] && [ "$got" != "$sha" ]; then
    echo "gwnum $version: SHA-256 is $got, but tools/gwnum-version.txt has $sha" >&2
    exit 1
fi
python3 -I -m zipfile -e "$work/source.zip" "$work/source"

# The assembly comes assembled. Its makefile compiles the C and C++ files and adds them to the library.
cd "$work/source/gwnum"
echo "gwnum $version: building" >&2
if [ $os = linux64 ]; then
    make -f make64 gwnum.a > "$work/log" 2>&1 || { tail -20 "$work/log" >&2; exit 1; }
else
    make -f makemac gwnum.a CC='gcc -arch x86_64' CPP='g++ -arch x86_64' > "$work/log" 2>&1 ||
        { tail -20 "$work/log" >&2; exit 1; }
    # Apple's linkers of 2025 crash on the symbol tables in the assembled files, and skip members of a
    # library that do not start on 8 bytes. ld -r writes each file anew, and libtool lines them up.
    mkdir members
    (
        set -e
        cd members
        ar x ../gwnum.a
        for o in *.o; do
            ld -r -arch x86_64 -platform_version macos 11.0 11.0 "$o" -o "$o.new"
            mv "$o.new" "$o"
        done
        libtool -static -o ../gwnum.a ./*.o
    ) >> "$work/log" 2>&1 || { tail -20 "$work/log" >&2; exit 1; }
fi
mkdir -p "$work/out/$os"
cp ./*.h ../license.txt "$work/out/"
cp gwnum.a "$work/out/$os/"
if [ $os = linux64 ]; then
    # the assembly keeps its data in a section of its own, which has to start on 32 bytes
    echo 'SECTIONS { .data : { . = ALIGN(32); *(_GWDATA) } }' > "$work/out/$os/gwnum.ld"
fi
[ -d "$dir" ] || mv "$work/out" "$dir"
echo "$dir"
