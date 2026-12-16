param(
    [string]$ExePath = "build\release\bmn_hunter.exe",
    [string]$OutZip = "dist\bmn_hunter_kit.zip",
    [string]$WorkerId = "AUTO",
    [int]$TCut = 260,
    [int]$Threads = 0,
    [int]$UseSmt = 0,
    [int]$Calibrated = 0,
    [int]$QuietMode = 0,
    [double]$MaxHours = 0.0,
    [int]$SoftTempC = 80,
    [int]$HardTempC = 84,
    [int]$Quantum = 4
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
quantum=$Quantum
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
echo [DONE] Exit code %EC%. Progress saved in hunter_ckpt.txt and reports\hunter_summary.txt.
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
echo [DONE] Exit code %EC%. Progress saved in hunter_ckpt.txt and reports\hunter_summary.txt.
pause
exit /b %EC%
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "start_quiet.bat"), $quietBat, [System.Text.Encoding]::ASCII)

$readmeContent = @'
Hey! Thanks for helping hunt a new Beggar-My-Neighbour world record
(current record: 1,164 tricks / 8,344 cards).

Quick how-to:
1. Unzip the whole folder somewhere (don't run it from inside the zip).
2. Double-click "start_hunter.bat" (or "start_quiet.bat" for quieter fans).
   (If Windows SmartScreen pops up, click "More info" -> "Run anyway".)
   If not pre-tuned for your PC yet, it runs a 25s calibration once first,
   then starts hunting automatically.
3. Press Ctrl+C or just close the window whenever you want your PC back -
   it saves a checkpoint and picks up right where it left off next time.

What to send me when you stop (even if no new record!):
- Just right-click the "reports" folder -> Send to -> Compressed (zipped)
  folder, and send "reports.zip"!
- It contains all sharable zero-PII files:
  - hunter_summary.txt (your total hours, games checked, temps, best find)
  - hunter_stats.txt   (full game-length & win-rate stats for fleet pool)
  - hunter_peaks.txt   (every verified 900+ trick deal & session best found)
  - bmn_bench_report.txt (once after your very first calibration run)
  - WORLD_RECORD_CANDIDATE.txt (ONLY if it appears - 1,000+ or new record!)
  - INFINITE_CYCLE_FOUND.txt (ONLY if it appears - rare infinite cycle!)
Submit results, request tailored configs, or claim Hall of Fame credit at:
  https://github.com/cybernnal/Beggar-My-Neighbour/issues/new/choose

Keep these in your folder (no need to send - used to resume next time):
- hunter_ckpt.txt, hunter_state.bin, hunter_config.txt

Quick reassurance:
- Zero install, no admin rights, no registry edits, no personal info in any
  output file (open them in Notepad to check before sending).
- 100% safe & read-only to your GPU (~13 MB VRAM, lighter than a game):
  never touches clocks/voltages/fans, stops automatically if warm or if a
  laptop gets unplugged. Keeps Windows awake while hunting (monitor still sleeps).

Optional flags (if running from terminal):
  --hours N        Stop cleanly after N hours
  --quiet          Quiet/bedroom mode (72C soft / 78C hard)
  --quantum N      GPU refill burst quantum (2, 4, 6, or 8)
  --recalibrate    Re-run the 25s hardware calibration
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "README_FRIEND.txt"), $readmeContent, [System.Text.Encoding]::ASCII)

if (Test-Path $ZipFull) { Remove-Item -Force $ZipFull }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipFull -CompressionLevel Optimal -Force
Remove-Item -Recurse -Force $StageDir

$zipItem = Get-Item $ZipFull
$hash = (Get-FileHash -Path $ZipFull -Algorithm SHA256).Hash
Write-Host ("[PACKAGE] Created {0} ({1:N0} bytes, Worker={2}, Calibrated={3}, SHA256={4})" -f $zipItem.FullName, $zipItem.Length, $WorkerId, $Calibrated, $hash)
