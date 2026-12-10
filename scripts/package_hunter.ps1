param(
    [string]$ExePath = "build\release\bmn_hunter.exe",
    [string]$OutZip = "dist\bmn_hunter_kit.zip",
    [string]$WorkerId = "W00",
    [int]$TCut = 260,
    [int]$Threads = 0,
    [int]$UseSmt = 0,
    [int]$Calibrated = 0,
    [int]$QuietMode = 0,
    [double]$MaxHours = 0.0,
    [int]$SoftTempC = 80,
    [int]$HardTempC = 84
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
function Resolve-RepoPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return Join-Path $RepoRoot $p
}

$ExeFull  = Resolve-RepoPath $ExePath
$ZipFull  = Resolve-RepoPath $OutZip
$DistDir  = Split-Path -Parent $ZipFull
$StageDir = Join-Path $DistDir ("_stage_hunter_" + $WorkerId)

if (-not (Test-Path $ExeFull)) {
    throw "Missing $ExeFull -- build Release bmn_hunter first: scripts\build_win.ps1 -Config Release -Target bmn_hunter"
}

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null
New-Item -ItemType Directory -Path $DistDir -Force | Out-Null

Copy-Item -Path $ExeFull -Destination (Join-Path $StageDir "bmn_hunter.exe") -Force

$cfgContent = @"
# BMN Portable Hunter Configuration
worker_id=$WorkerId
calibrated=$Calibrated
t_cut=$TCut
threads=$Threads
use_smt=$UseSmt
quiet_mode=$QuietMode
max_hours=$MaxHours
soft_temp_c=$SoftTempC
hard_temp_c=$HardTempC
"@
[System.IO.File]::WriteAllText((Join-Path $StageDir "hunter_config.txt"), $cfgContent, [System.Text.Encoding]::ASCII)

$startBat = @'
@echo off
setlocal
cd /d "%~dp0"
echo ======================================================================
echo   BMN World-Record Hunter (Zero-Install, Auto-Resume, 0-Risk Guards)
echo   Press Ctrl+C anytime to checkpoint cleanly and stop.
echo ======================================================================
echo.
if not exist "bmn_hunter.exe" (
    echo [ERROR] bmn_hunter.exe not found. Please unzip the whole folder first!
    pause
    exit /b 1
)
bmn_hunter.exe %*
set "EC=%ERRORLEVEL%"
echo.
echo [DONE] Exit code %EC%. Progress saved in hunter_ckpt.txt / hunter_summary.txt.
pause
exit /b %EC%
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "start_hunter.bat"), $startBat, [System.Text.Encoding]::ASCII)

$quietBat = @'
@echo off
setlocal
cd /d "%~dp0"
echo ======================================================================
echo   BMN World-Record Hunter - QUIET / BEDROOM MODE (72C soft / 78C hard)
echo   Press Ctrl+C anytime to checkpoint cleanly and stop.
echo ======================================================================
echo.
if not exist "bmn_hunter.exe" (
    echo [ERROR] bmn_hunter.exe not found. Please unzip the whole folder first!
    pause
    exit /b 1
)
bmn_hunter.exe --quiet %*
set "EC=%ERRORLEVEL%"
echo.
echo [DONE] Exit code %EC%. Progress saved in hunter_ckpt.txt / hunter_summary.txt.
pause
exit /b %EC%
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "start_quiet.bat"), $quietBat, [System.Text.Encoding]::ASCII)

$readmeContent = @'
Beggar-My-Neighbour (BMN) World-Record Hunter - Friend Kit
==========================================================

Hey! Thanks for lending your PC to hunt a new Beggar-My-Neighbour world record
(current record: 1,164 tricks / 8,344 cards).

SUPER EASY 1-CLICK START:
  1. Extract ALL files from this zip into any normal folder.
  2. Double-click "start_hunter.bat" (or "start_quiet.bat" for quieter fans).
  3. On the very first run it does a quick ~25s calibration for your exact PC,
     then starts hunting automatically.
  4. Press Ctrl+C (or close the window) whenever you want your PC back --
     it saves a checkpoint and resumes right where it left off next time!

SAFETY & PRIVACY (100% ZERO-RISK):
  - Never overclocks, never changes fan curves or power limits (read-only NVML).
  - Auto-throttles if GPU gets warm and stops cleanly if it ever hits thermal
    limits or if a laptop is unplugged from AC power.
  - Zero installer, zero registry edits, zero personal info (no username,
    computer name, paths, or serial numbers in any output file).
  - Keeps Windows awake while hunting (your monitor can still sleep normally).

WHAT TO SEND BACK WHEN YOU'RE DONE:
  - "hunter_summary.txt" (quick copy-paste stats for Discord)
  - "hunter_peaks.txt" (your top 750+ trick discoveries)
  - "WORLD_RECORD_CANDIDATE.txt" (if your PC hits 1,000+ or breaks the record!)

OPTIONAL CLI FLAGS (pass to start_hunter.bat):
  --hours N        Run for N hours then exit cleanly (default: unlimited)
  --quiet          Bedroom mode (72C soft / 78C hard + 150ms cooldown)
  --recalibrate    Re-run the 25s hardware calibration
  --worker-id W02  Tag your PC's worker ID for the fleet leaderboard
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "README_FRIEND.txt"), $readmeContent, [System.Text.Encoding]::ASCII)

if (Test-Path $ZipFull) { Remove-Item -Force $ZipFull }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipFull -CompressionLevel Optimal -Force
Remove-Item -Recurse -Force $StageDir

$zipItem = Get-Item $ZipFull
$hash = (Get-FileHash -Path $ZipFull -Algorithm SHA256).Hash
Write-Host ("[PACKAGE] Created {0} ({1:N0} bytes, Worker={2}, Calibrated={3}, SHA256={4})" -f $zipItem.FullName, $zipItem.Length, $WorkerId, $Calibrated, $hash)
