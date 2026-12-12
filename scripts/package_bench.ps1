param(
    [string]$ExePath = "build\release\bmn_bench.exe",
    [string]$OutZip = "dist\bmn_bench_kit.zip"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
function Resolve-RepoPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return Join-Path $RepoRoot $p
}

$ExeFull = Resolve-RepoPath $ExePath
$ZipFull = Resolve-RepoPath $OutZip
$DistDir = Split-Path -Parent $ZipFull
$StageDir = Join-Path $DistDir "_stage_bmn_bench_kit"

if (-not (Test-Path $ExeFull)) {
    throw "Missing $ExeFull — build Release bmn_bench first: scripts\build_win.ps1 -Config Release -Target bmn_bench"
}

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null
New-Item -ItemType Directory -Path $DistDir -Force | Out-Null

Copy-Item -Path $ExeFull -Destination (Join-Path $StageDir "bmn_bench.exe") -Force

$batContent = @'
@echo off
setlocal
cd /d "%~dp0"
echo ==========================================================
echo   BMN Quick GPU/CPU Benchmark (~1 min)
echo ==========================================================
echo.
if not exist "bmn_bench.exe" (
    echo [Oops] bmn_bench.exe is missing - unzip the whole folder first!
    pause
    exit /b 1
)
bmn_bench.exe
set "EC=%ERRORLEVEL%"
echo.
if exist "bmn_bench_report.txt" (
    echo All done! Send me "bmn_bench_report.txt" (no personal info in it).
) else (
    echo Something went wrong - no report file was created (code %EC%).
)
echo.
pause
exit /b %EC%
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "run_bench.bat"), $batContent, [System.Text.Encoding]::ASCII)

$readmeContent = @'
Hey! Thanks for testing this out, takes ~1 min total.

Quick how-to:
1. Unzip the whole folder somewhere (don't run it from inside the zip).
2. Close any games first (and plug in your charger if you're on a laptop).
3. Double-click "run_bench.bat" and wait about a minute.
   (If Windows SmartScreen pops up, click "More info" -> "Run anyway".)
4. Send me the "bmn_bench_report.txt" file it creates in this folder, or
   submit it for a tailored config at:
   https://github.com/cybernnal/Beggar-My-Neighbour/issues/new/choose

Quick reassurance:
- Nothing gets installed, no admin rights, no registry or leftover files -
  just delete the folder when you're done.
- 100% safe for your GPU: it only runs a short ~40s compute test (lighter
  than a game, ~13 MB VRAM), never touches clocks/voltages/fans, and stops
  automatically if your GPU gets warm (80C soft pause / 83-84C hard stop).
- Zero personal info in the report (no username, PC name, paths, IP, or IDs).
  You can open bmn_bench_report.txt in Notepad and check before sending.

Needs: Windows 10/11 64-bit + NVIDIA RTX GPU with a recent driver (R580+).
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "README_FRIEND.txt"), $readmeContent, [System.Text.Encoding]::ASCII)

if (Test-Path $ZipFull) { Remove-Item -Force $ZipFull }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipFull -CompressionLevel Optimal -Force
Remove-Item -Recurse -Force $StageDir

$zipItem = Get-Item $ZipFull
$hash = (Get-FileHash -Path $ZipFull -Algorithm SHA256).Hash
Write-Host ("[PACKAGE] Created {0} ({1:N0} bytes, SHA256={2})" -f $zipItem.FullName, $zipItem.Length, $hash)
