# What the Windows builds share (build-windows-cuda.ps1, test-windows.ps1), which run it with ". ": Visual
# Studio's environment, gwnum's folder in $gwnum and the linker in $link. Run from the repository's root.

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

# Microsoft's linker, as for Prime95: clang-cl's lld-link refuses a symbol in gwnum's hg_blend.obj
$link = "$($env:VCToolsInstallDir)bin\Hostx64\x64\link.exe" -replace '\\', '/'
if (-not (Test-Path $link)) { throw "no $link" }
