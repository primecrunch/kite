# Release build of kite-prst for Windows x86-64 with the CUDA backend, the counterpart of
# build-linux-cuda.sh: CUDA 13.0 (NVIDIA driver 580 or newer), GPU code for sm_75 to sm_120 plus
# PTX for later GPUs, the CUDA runtime and the C runtime linked statically. The C sources build
# with clang-cl (they use __int128, which MSVC lacks); cuda.cu with nvcc, whose host compiler on
# Windows can only be MSVC. Output: build-windows-cuda/kite-prst.exe.
#
# Run on a Windows x86-64 machine with Visual Studio 2022 (C++ tools and its clang-cl component;
# CUDA 13.0 rejects Visual Studio 2026)
# and CMake. Installs the CUDA compiler and runtime parts of the 13.0.2 toolkit if CUDA_PATH has
# no nvcc. Then checks the binary, which needs no GPU: it asks for no C/C++ runtime or CUDA DLL,
# and carries code for every GPU listed. KITE_CUDA_SMS="120" builds for those GPUs only.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$sms = if ($env:KITE_CUDA_SMS) { $env:KITE_CUDA_SMS -split ' ' } else { @(75, 80, 86, 89, 90, 100, 120) }

if (-not $env:CUDA_PATH -or -not (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) {
    $v = "13.0.2"
    $exe = Join-Path ([IO.Path]::GetTempPath()) "cuda_${v}_windows_network.exe"
    Invoke-WebRequest "https://developer.download.nvidia.com/compute/cuda/$v/network_installers/cuda_${v}_windows_network.exe" -OutFile $exe
    $p = Start-Process -Wait -PassThru -FilePath $exe -ArgumentList "-s", "nvcc_13.0", "crt_13.0", "nvvm_13.0", "cudart_13.0", "cuobjdump_13.0"
    if ($p.ExitCode -ne 0) { throw "CUDA installer exited with $($p.ExitCode)" }
    $env:CUDA_PATH = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
}
$nvcc = "$env:CUDA_PATH\bin\nvcc.exe"
& $nvcc --version

# MSVC's environment (nvcc's host compiler, the linker, the Windows SDK), from vcvars64 of a
# Visual Studio CUDA 13.0 supports: 2019 or 2022 (versions 16 and 17), not 2026
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * `
    -version "[16.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "no Visual Studio 2019 or 2022 with the C++ tools" }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] }
}

$archs = (($sms | ForEach-Object { "$_-real" }) + "120-virtual") -join ';'
cmake -S . -B build-windows-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DKITE_CUDA=ON `
    -DCMAKE_C_COMPILER=clang-cl "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCMAKE_CUDA_ARCHITECTURES=$archs"
if ($LASTEXITCODE) { throw "cmake configure failed" }
cmake --build build-windows-cuda --target kite-prst
if ($LASTEXITCODE) { throw "build failed" }
$b = "build-windows-cuda\kite-prst.exe"

# Only system DLLs: no Visual C++ runtime (vcruntime, msvcp, ucrtbase) and no CUDA runtime DLL;
# the driver's nvcuda.dll is loaded at run time by the static CUDA runtime
$dlls = dumpbin /nologo /dependents $b | Where-Object { $_ -match '^\s+\S+\.dll\s*$' } | ForEach-Object { $_.Trim() }
foreach ($d in $dlls) {
    if ($d -match '^(vcruntime|msvcp|ucrtbase|api-ms-win-crt|cudart)') { throw "needs $d" }
}
$elf = & "$env:CUDA_PATH\bin\cuobjdump.exe" --list-elf $b | Out-String
foreach ($s in $sms) { if ($elf -notmatch "sm_$s\.") { throw "no GPU code for sm_$s" } }
$ptx = & "$env:CUDA_PATH\bin\cuobjdump.exe" --list-ptx $b | Out-String
if ($ptx -notmatch 'sm_120') { throw "no PTX" }
# as tools/check-no-gwnum.sh: a test runs, and not on gwnum, which releases leave out
function Test-Backend($name) {
    $env:KITE_BACKEND = $name
    $out = & $b "1203*2^2003-1" -d -fermat a 3 2>&1 | Out-String
    Remove-Item env:KITE_BACKEND -ErrorAction SilentlyContinue
    return $out -match 'RES64: [0-9A-F]'
}
if (-not (Test-Backend "")) { throw "cannot run a test at all" }
if (Test-Backend "gwnum") { throw "gwnum is in it" }
$global:LASTEXITCODE = 0
Write-Output "checked: needs $($dlls -join ' '); GPU code for sm_$($sms -join ', sm_') and PTX"
Get-Item $b | Select-Object Name, Length
