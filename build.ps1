# One-command build + self-check on Windows (uses VS 2022's bundled CMake+Ninja).
# Usage: powershell -ExecutionPolicy Bypass -File build.ps1
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio with C++ tools not found" }
cmd /c "`"$vs\Common7\Tools\VsDevCmd.bat`" -arch=amd64 >nul && cmake -S `"$PSScriptRoot`" -B `"$PSScriptRoot\build`" -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build `"$PSScriptRoot\build`" && `"$PSScriptRoot\build\pricer.exe`" --check"
if ($LASTEXITCODE -ne 0) { throw "build or self-check failed" }
Write-Host ">> built build\pricer.exe - run it bare for the benchmark table"
