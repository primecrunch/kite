# Release build of kite-prst for Windows x86-64 with the CUDA and gwnum backends, the counterpart of
# build-linux-cuda.sh: CUDA 13.0 (NVIDIA driver 580 or newer), GPU code for sm_75 to sm_120 plus
# PTX for later GPUs, the CUDA runtime and the C runtime linked statically. The C sources build
# with clang-cl (they use __int128, which MSVC lacks); cuda.cu with nvcc, whose host compiler on
# Windows can only be MSVC. Output: build-windows-cuda/kite-prst.exe.
#
# Run on a Windows x86-64 machine with Visual Studio 2022 (C++ tools and its clang-cl component;
# CUDA 13.0 rejects Visual Studio 2026)
# and CMake. Installs the CUDA compiler and runtime parts of the 13.0.2 toolkit if CUDA_PATH has
# no nvcc. gwnum's library for Windows comes ready built in its source zip, from mersenne.org. Then
# checks the binary, which needs no GPU: it asks for no C/C++ runtime or CUDA DLL, carries code for
# every GPU listed, and gets a test right on gwnum. KITE_CUDA_SMS="120" builds for those GPUs only.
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

# gwnum, the version and SHA-256 in tools/gwnum-version.txt, laid out as tools/get-gwnum.sh does
$version, $sha = (Get-Content tools/gwnum-version.txt -TotalCount 1) -split ' '
if ($version -notmatch '^(\d+)\.(\d+)b(\d+)$') { throw "gwnum-version.txt: $version" }
$major, $minor, $build = $matches[1..3]
$gwnum = "$PWD\.cache\gwnum\$version-win64"
if (-not (Test-Path "$gwnum\win64\gwnum64.lib")) {
    $zip = Join-Path ([IO.Path]::GetTempPath()) "gwnum-$version.zip"
    $source = Join-Path ([IO.Path]::GetTempPath()) "gwnum-$version"
    Invoke-WebRequest "https://www.mersenne.org/download/software/v$major/$major.$minor/p95v$major${minor}b$build.source.zip" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha) { throw "gwnum ${version}: not the SHA-256 in gwnum-version.txt" }
    Expand-Archive $zip $source -Force
    New-Item -ItemType Directory -Force "$gwnum\win64" | Out-Null
    Copy-Item "$source\gwnum\*.h" $gwnum
    Copy-Item "$source\gwnum\gwnum64.lib" "$gwnum\win64"
}

$archs = (($sms | ForEach-Object { "$_-real" }) + "120-virtual") -join ';'
# Microsoft's linker, as for Prime95: clang-cl's lld-link refuses a symbol in gwnum's hg_blend.obj
$link = "$($env:VCToolsInstallDir)bin\Hostx64\x64\link.exe" -replace '\\', '/'
if (-not (Test-Path $link)) { throw "no $link" }
cmake -S . -B build-windows-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DKITE_CUDA=ON "-DKITE_GWNUM_DIR=$($gwnum -replace '\\', '/')" `
    -DCMAKE_C_COMPILER=clang-cl "-DCMAKE_LINKER=$link" "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCMAKE_CUDA_ARCHITECTURES=$archs"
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
# as tools/check-gwnum.sh: a test on gwnum, which a build without it refuses
$env:KITE_BACKEND = "gwnum"
$out = & $b "1203*2^90001-1" -d -fermat a 3 2>&1 | Out-String
Remove-Item env:KITE_BACKEND
if ($out -notmatch 'RES64: 4BE9F1953E350085') { throw "did not get a test right on gwnum: $out" }
$global:LASTEXITCODE = 0
Write-Output "checked: needs $($dlls -join ' '); GPU code for sm_$($sms -join ', sm_') and PTX"
Get-Item $b | Select-Object Name, Length
