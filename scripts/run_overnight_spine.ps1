param(
    [double]$Hours = 8.0,
    [int]$TCut = 260,
    [int]$MinLogTricks = 900,
    [string]$OutPeaks = "logs\spine_peaks.txt",
    [string]$Ckpt = "checkpoints\spine_ckpt.txt",
    [string]$RecordsLog = "logs\verified_records.log",
    [string]$OvernightLog = "logs\spine_overnight.log",
    [int]$MaxRestarts = 20,
    [int]$CooldownSec = 10,
    [switch]$StopOnRecord,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot     = Split-Path -Parent $PSScriptRoot
$HunterExe    = Join-Path $RepoRoot "build\release\bmn_spine_hunter.exe"
$PreflightExe = Join-Path $RepoRoot "build\release\bmn_preflight.exe"

function Resolve-RepoPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return Join-Path $RepoRoot $p
}

$OutPeaksPath = Resolve-RepoPath $OutPeaks
$CkptPath     = Resolve-RepoPath $Ckpt
$RecordsPath  = Resolve-RepoPath $RecordsLog
$LogPath      = Resolve-RepoPath $OvernightLog

foreach ($d in @((Split-Path -Parent $OutPeaksPath), (Split-Path -Parent $CkptPath),
                 (Split-Path -Parent $RecordsPath), (Split-Path -Parent $LogPath))) {
    if ($d -and -not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

function Write-RunLog([string]$msg) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $msg"
    Write-Host $line
    if (-not $DryRun) {
        Add-Content -Path $LogPath -Value $line -Encoding UTF8
    }
}

function Test-AcAndDiskGuard {
    $drive = Get-PSDrive -Name C -ErrorAction SilentlyContinue
    if ($null -eq $drive) {
        Write-RunLog "[GUARD FAIL] Unable to query C: free disk space."
        return $false
    }
    $freeGB = [math]::Round($drive.Free / 1e9, 2)
    if ($drive.Free -lt 28000000000) {
        Write-RunLog "[GUARD FAIL] C: free disk ${freeGB} GB < 28 GB hard abort floor."
        return $false
    }
    Add-Type -AssemblyName System.Windows.Forms -ErrorAction SilentlyContinue
    $ps = [System.Windows.Forms.SystemInformation]::PowerStatus
    if ($ps.PowerLineStatus -ne [System.Windows.Forms.PowerLineStatus]::Online) {
        Write-RunLog "[GUARD FAIL] AC power offline (PowerLineStatus=$($ps.PowerLineStatus))."
        return $false
    }
    Write-RunLog "[GUARD OK] AC=Online, C: free=${freeGB} GB (>= 28 GB)."
    return $true
}

function Test-RecordFound([string]$recordsPath) {
    if (-not (Test-Path $recordsPath)) { return $false }
    foreach ($ln in (Get-Content -Path $recordsPath)) {
        if ($ln -match 'tricks=(\d+)' -and [int]$Matches[1] -gt 1164) { return $true }
        if ($ln -match 'turns=(\d+)' -and [int]$Matches[1] -gt 8344) { return $true }
    }
    return $false
}

function Get-TopPeakLine([string]$peaksPath) {
    if (-not (Test-Path $peaksPath)) { return "none" }
    foreach ($ln in (Get-Content -Path $peaksPath)) {
        $t = $ln.Trim()
        if ($t.Length -eq 0 -or $t.StartsWith("#")) { continue }
        return $t
    }
    return "empty"
}

$totalBudgetSec = if ($Hours -gt 0.0) { [int][math]::Ceiling($Hours * 3600.0) } else { 0 }
Write-RunLog ("START overnight spine hunt: Hours=$Hours (budgetSec=$totalBudgetSec) TCut=$TCut " +
              "MinLogTricks=$MinLogTricks StopOnRecord=$StopOnRecord MaxRestarts=$MaxRestarts DryRun=$DryRun")

if (-not (Test-AcAndDiskGuard)) { exit 1 }

if ($DryRun) {
    $sampleArgs = @(
        "--budget-sec", "$totalBudgetSec",
        "--t-cut", "$TCut",
        "--min-log-tricks", "$MinLogTricks",
        "--out-peaks", $OutPeaksPath,
        "--ckpt", $CkptPath,
        "--log", $RecordsPath
    )
    Write-RunLog "[DRYRUN] Preflight: $PreflightExe"
    Write-RunLog ("[DRYRUN] Hunter: $HunterExe " + ($sampleArgs -join " "))
    Write-RunLog "[DRYRUN] PASS (0 GPU commands executed)."
    exit 0
}

if (-not (Test-Path $PreflightExe)) { throw "Missing $PreflightExe (build Release first)" }
if (-not (Test-Path $HunterExe)) { throw "Missing $HunterExe (build Release first)" }

Write-RunLog "Running GPU/NVML preflight ($PreflightExe)..."
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $PreflightExe 2>&1 | ForEach-Object { $_.ToString() } | ForEach-Object { Write-Host $_ }
    $preflightExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}
if ($preflightExit -ne 0) {
    Write-RunLog "[ABORT] bmn_preflight failed (exit=$preflightExit)."
    exit $preflightExit
}

$startWall = Get-Date
$attempt = 0

while ($attempt -le $MaxRestarts) {
    if (-not (Test-AcAndDiskGuard)) {
        Write-RunLog "[ABORT] AC/Disk pre-check failed before attempt $attempt."
        exit 1
    }

    $remSec = 0
    if ($totalBudgetSec -gt 0) {
        $elapsed = [int][math]::Floor(((Get-Date) - $startWall).TotalSeconds)
        $remSec = $totalBudgetSec - $elapsed
        if ($remSec -le 0) {
            Write-RunLog "Time budget reached ($totalBudgetSec s). Clean exit."
            break
        }
    }

    $hunterArgs = @(
        "--budget-sec", "$remSec",
        "--t-cut", "$TCut",
        "--min-log-tricks", "$MinLogTricks",
        "--out-peaks", $OutPeaksPath,
        "--ckpt", $CkptPath,
        "--log", $RecordsPath
    )

    Write-RunLog ("LAUNCH attempt=$($attempt + 1) remSec=$remSec cmd: $HunterExe " + ($hunterArgs -join " "))
    $attemptLog = Join-Path (Split-Path -Parent $LogPath) ("spine_run_a{0}.log" -f ($attempt + 1))

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $HunterExe @hunterArgs 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $attemptLog
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }

    $topNow = Get-TopPeakLine $OutPeaksPath
    Write-RunLog "EXIT attempt=$($attempt + 1) code=$exitCode | TOP: $topNow"

    if ($StopOnRecord -and (Test-RecordFound $RecordsPath)) {
        Write-RunLog "RECORD HIT (> 1,164 tricks) verified in $RecordsPath! Stopping per -StopOnRecord."
        break
    }

    if ($exitCode -eq 0) {
        if ($totalBudgetSec -eq 0) { break }
        $elapsed = [int][math]::Floor(((Get-Date) - $startWall).TotalSeconds)
        if ($elapsed -ge $totalBudgetSec) { break }
    }

    # Do not restart on hard thermal/AC/disk/VRAM safety aborts.
    $fatalHit = $false
    if (Test-Path $attemptLog) {
        $tail = (Get-Content -Path $attemptLog -Tail 30) -join "`n"
        if ($tail -match 'HARD_ABORT|AC power offline|below 28 GB|below 700 MiB|thermal') {
            $fatalHit = $true
        }
    }
    if ($fatalHit) {
        Write-RunLog "[STOP] Safety/thermal hard abort detected in $attemptLog; not restarting."
        exit $exitCode
    }

    ++$attempt
    if ($attempt -gt $MaxRestarts) {
        Write-RunLog "[STOP] MaxRestarts ($MaxRestarts) exhausted."
        exit $exitCode
    }
    Write-RunLog "Non-thermal hiccup (exit=$exitCode); cooling down ${CooldownSec}s before restart..."
    Start-Sleep -Seconds $CooldownSec
}

Write-RunLog ("FINISH overnight spine hunt | Final TOP: " + (Get-TopPeakLine $OutPeaksPath))
