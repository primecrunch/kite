#!/bin/bash
# Builds kite and runs its tests with every engine the machine supports: NEON and SME on Apple Silicon,
# gwnum on x86-64, CUDA with an NVIDIA card, and the portable C everywhere.
#   tools/test.sh [--long]              on this machine
#   tools/test.sh [--long] NAME...      on other machines, one after the other: each has its settings in
#                                       tests/machines/NAME.sh (tests/machines/example.sh says what they are)
# --long adds all of reference.csv and the tests of full size. The last lines say which engines were
# tested. Exits 0 if every test passed and each engine in the machine's must_run was tested.
#
# On another machine the tests are not stopped by a dropped connection. Ctrl-C here stops them, and the
# machine's post_run is still done. The machine runs this same script, as: test.sh --there STEP NAME
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=build-test/test.log RESULT=build-test/result PID=build-test/pid

# ---- on the machine under test ----
host='' dir=kite-tests path='' cmake_args='' must_run=''
pre_run() { :; }
post_run() { :; }

cores() { getconf _NPROCESSORS_ONLN; }

build() {
    local args=()
    read -ra args <<< "$cmake_args"
    if [ "$(uname -m)" = x86_64 ] && [[ $cmake_args != *KITE_GWNUM_DIR* ]]; then
        local gwnum
        gwnum=$(tools/get-gwnum.sh) || return 1
        args+=("-DKITE_GWNUM_DIR=$gwnum")
    fi
    mkdir -p build-test
    # ${args[@]+...}: an empty array is an error to bash 3.2 with set -u
    nice cmake -S . -B build-test ${args[@]+"${args[@]}"} > build-test/build.log 2>&1 &&
        nice cmake --build build-test -j "$(cores)" >> build-test/build.log 2>&1 && return
    tail -30 build-test/build.log
    echo "the build failed: build-test/build.log has all of it"
    return 1
}

# One line an engine, from what ctest printed. Its tests have names ending in _ENGINE.
engines() {
    local engine lines why missing=0
    echo
    for engine in neon sme gwnum cuda c2p; do
        lines=$(grep -E "^ *[0-9]+/[0-9]+ Test +#[0-9]+: [a-z_]+_$engine(_tp3?|_gold)? \.*" build-test/ctest.log)
        why=
        if [ -z "$lines" ]; then
            case $engine in
            neon | sme) why="this is not Apple Silicon" ;;
            gwnum) why="this is not x86-64" ;;
            cuda) why="no CUDA compiler"; command -v nvidia-smi > /dev/null || why="no NVIDIA card" ;;
            *) why="none of its tests ran" ;;
            esac
        elif ! grep -qv 'Skipped' <<< "$lines"; then
            why="this machine does not have it"
        fi
        if [ -z "$why" ]; then
            echo "$engine: tested, $(grep -c ' Passed ' <<< "$lines") of $(wc -l <<< "$lines" | tr -d ' ') passed"
        else
            echo "$engine: not tested, $why"
            case " $must_run " in *" $engine "*) echo "FAILED: $engine has to be tested here"; missing=1 ;; esac
        fi
    done
    return $missing
}

run_tests() {  # [--long]
    local only=(-LE long) status
    [ "${1:-}" = --long ] && only=()
    # shellcheck disable=SC2046
    unset $(compgen -e | grep '^KITE_') 2> /dev/null
    set -m  # a process group of its own for ctest, so that it can be stopped with its tests
    nice ctest --test-dir build-test ${only[@]+"${only[@]}"} -j "$(cores)" --output-on-failure > >(tee build-test/ctest.log) 2>&1 &
    tests=$!
    set +m
    wait "$tests"
    status=$?
    tests=
    sleep 1  # for tee
    engines || status=1
    return $status
}

finish() {
    local status=$?
    trap - EXIT
    trap '' INT TERM HUP
    if [ -n "${tests:-}" ]; then
        echo "stopping the tests"
        kill -TERM -- "-$tests" 2> /dev/null
        sleep 1
        kill -KILL -- "-$tests" 2> /dev/null
    fi
    post_run || { echo "FAILED: post_run"; status=1; }
    if [ $status = 0 ]; then echo "PASSED on $(hostname)"; else echo "FAILED on $(hostname)"; fi
    echo $status > "$RESULT"
    exit $status
}

test_here() {  # [--long]
    tests=
    trap finish EXIT
    trap 'exit 130' INT TERM HUP
    pre_run || { echo "pre_run failed: no tests"; exit 1; }
    run_tests "${1:-}"
    exit
}

there() {  # STEP NAME [--long]
    # shellcheck disable=SC1090
    source "tests/machines/$2.sh"
    PATH=${path:+$path:}$PATH
    case $1 in
    build) build ;;
    start)
        if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2> /dev/null; then
            echo "tests are already running here (process $(cat "$PID"))"
            return 1
        fi
        rm -f "$RESULT"
        nohup tools/test.sh --there run "$2" "${3:-}" > "$LOG" 2>&1 < /dev/null &
        echo $! > "$PID" ;;
    run) test_here "${3:-}" ;;
    follow)
        # from line $3, until the run has ended and all of it is printed. Returns 0 or 1, and nothing
        # else, so that the other end can tell a failed test from a lost connection.
        local line=$3 ended=
        while :; do
            kill -0 "$(cat "$PID")" 2> /dev/null || ended=1
            tail -n "+$line" "$LOG"
            line=$(($(wc -l < "$LOG") + 1))
            [ -n "$ended" ] && break
            sleep 2
        done
        [ -f "$RESULT" ] || { echo "FAILED: the tests ended without a result"; return 1; }
        [ "$(cat "$RESULT")" = 0 ] ;;
    stop) kill -TERM "$(cat "$PID")" ;;
    esac
}

# ---- from here, for another machine ----
on_machine() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 "$host" "cd '$dir' && tools/test.sh --there $*"; }

remote() {  # NAME [--long]
    local name=$1 file=tests/machines/$1.sh status=255 seen out
    [ -f "$file" ] || { echo "there is no $file: copy tests/machines/example.sh"; return 2; }
    host='' dir=kite-tests
    # shellcheck disable=SC1090
    source "$file"
    [ -n "$host" ] || { echo "$file has no host"; return 2; }
    echo "== $name: copying and building"
    # the files git knows and the new ones it does not ignore, as they are now
    { git ls-files -co --exclude-standard; echo "$file"; } | while read -r f; do [ -f "$f" ] && echo "$f"; done |
        COPYFILE_DISABLE=1 tar --no-xattrs -cf - -T - | ssh -o ConnectTimeout=10 "$host" "mkdir -p '$dir' && tar -xf - -C '$dir'" || return 1
    on_machine build "$name" || return 1
    echo "== $name: testing"
    on_machine start "$name" "${2:-}" || return 1
    trap 'echo "stopping the tests on $name"; on_machine stop "$name"' INT
    out=$(mktemp)
    while [ "$status" -gt 1 ]; do  # the connection was lost, or Ctrl-C ended it: the run goes on there
        seen=$(wc -l < "$out")
        on_machine follow "$name" $((seen + 1)) | tee -a "$out"
        status=${PIPESTATUS[0]}
        [ "$status" -gt 1 ] && sleep 2
    done
    trap - INT
    rm -f "$out"
    return "$status"
}

[ "${1:-}" = --there ] && { shift; there "$@"; exit; }
long=
[ "${1:-}" = --long ] && { long=--long; shift; }
case ${1:-} in -*) sed -n 2,13p "$0"; exit 2 ;; esac
if [ $# = 0 ]; then
    build || exit 1
    test_here $long
fi
failed=
for name in "$@"; do remote "$name" $long || failed="$failed $name"; done
[ -z "$failed" ] || { echo "FAILED on:$failed"; exit 1; }
