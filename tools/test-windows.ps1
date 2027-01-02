# Builds kite for Windows x86-64 without CUDA and runs its tests on gwnum and the portable C, as
# tools/test.sh does elsewhere: tools/test-windows.ps1 [-Long]. Needs Visual Studio 2022 (C++ tools and its
# clang-cl component), CMake, Python 3 and Git (the test scripts run in its bash).
param([switch]$Long)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
. tools/windows-env.ps1

$targets = "kite", "kite-prst", "test_llr", "test_arithmetic", "test_fft_lengths", "test_reference", "test_stop", "test_repeat"
cmake -S . -B build-test -G Ninja -DCMAKE_BUILD_TYPE=Release -DKITE_CUDA=OFF `
    -DCMAKE_C_COMPILER=clang-cl "-DCMAKE_LINKER=$link" "-DKITE_GWNUM_DIR=$($gwnum -replace '\\', '/')"
if ($LASTEXITCODE) { throw "cmake configure failed" }
cmake --build build-test --target $targets
if ($LASTEXITCODE) { throw "build failed" }
$only = if ($Long) { @() } else { "-LE", "long" }
ctest --test-dir build-test @only -j $env:NUMBER_OF_PROCESSORS --output-on-failure
exit $LASTEXITCODE
