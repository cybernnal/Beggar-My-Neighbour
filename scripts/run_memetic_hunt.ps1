param(
    [int]$Gens = 10,
    [int]$SaSec = 45,
    [int]$MinTricks = 480,
    [int]$SeedPct = 65,
    [int]$MinLogTricks = 950,
    [double]$TMin = 0.15,
    [double]$TMax = 10.0,
    [int]$StaleLimit = 2,
    [int]$Threads = 6,
    [int]$BeamWidth = 16384,
    [int]$MaxDepth = 160,
    [int]$FwdWindow = 48,
    [int]$MaxRounds = 24,
    [int]$NearProbes = 16,
    [int]$NearMargin = 80,
    [uint64]$BaseSeed = 202607010000,
    [string]$BoostedPeaks = "logs\boosted_peaks.txt",
    [string]$CurSaPeaks = "logs\sa_peaks_cur.txt",
    [string]$RecordsLog = "logs\verified_records.log",
    [string]$HuntLog = "logs\memetic_hunt.log",
    [switch]$StopOnRecord,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot   = Split-Path -Parent $PSScriptRoot
$SaExe      = Join-Path $RepoRoot "build\release\bmn_sa_hunter.exe"
$BoosterExe = Join-Path $RepoRoot "build\release\bmn_peak_booster.exe"

function Resolve-RepoPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return Join-Path $RepoRoot $p
}

$BoostedPath = Resolve-RepoPath $BoostedPeaks
$CurSaPath   = Resolve-RepoPath $CurSaPeaks
$RecordsPath = Resolve-RepoPath $RecordsLog
$HuntLogPath = Resolve-RepoPath $HuntLog

$LogDir = Split-Path -Parent $HuntLogPath
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Write-HuntLog([string]$msg) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $msg"
    Write-Host $line
    if (-not $DryRun) {
        Add-Content -Path $HuntLogPath -Value $line -Encoding UTF8
    }
}

function Get-TopPeakSummary([string]$path) {
    if (-not (Test-Path $path)) { return "none" }
    foreach ($ln in (Get-Content -Path $path)) {
        $t = $ln.Trim()
        if ($t.Length -eq 0 -or $t.StartsWith("#")) { continue }
        $parts = $t -split '\s+'
        if ($parts.Length -ge 4) {
            return ("tricks={0} turns={1} P1={2} P2={3}" -f $parts[2], $parts[3], $parts[0], $parts[1])
        }
        return $t
    }
    return "empty"
}

function Test-RecordFound([string]$recordsPath) {
    if (-not (Test-Path $recordsPath)) { return $false }
    foreach ($ln in (Get-Content -Path $recordsPath)) {
        if ($ln -match 'tricks=(\d+)') {
            if ([int]$Matches[1] -gt 1164) { return $true }
        }
    }
    return $false
}

if (-not $DryRun) {
    if (-not (Test-Path $SaExe)) { throw "Missing $SaExe (build Release first)" }
    if (-not (Test-Path $BoosterExe)) { throw "Missing $BoosterExe (build Release first)" }
}

Write-HuntLog ("START memetic hunt: Gens=$Gens SaSec=$SaSec MinTricks=$MinTricks SeedPct=$SeedPct " +
               "MinLogTricks=$MinLogTricks T=[$TMin,$TMax] StopOnRecord=$StopOnRecord DryRun=$DryRun")

for ($g = 1; $g -le $Gens; $g++) {
    $genSeed = $BaseSeed + [uint64]$g
    $hasBoosted = Test-Path $BoostedPath

    $saArgs = @(
        "--seed-pct", "$SeedPct",
        "--budget-sec", "$SaSec",
        "--min-tricks", "$MinTricks",
        "--t-min", "$TMin",
        "--t-max", "$TMax",
        "--stale-limit", "$StaleLimit",
        "--seed", "$genSeed",
        "--out", $CurSaPath
    )
    if ($hasBoosted) {
        $saArgs = @("--seed-file", $BoostedPath) + $saArgs
    }

    $boostArgs = @(
        "--file", $CurSaPath,
        "--out-peaks", $BoostedPath,
        "--beam-width", "$BeamWidth",
        "--max-depth", "$MaxDepth",
        "--fwd-window", "$FwdWindow",
        "--max-rounds", "$MaxRounds",
        "--near-probes", "$NearProbes",
        "--near-margin", "$NearMargin",
        "--min-log-tricks", "$MinLogTricks",
        "--threads", "$Threads",
        "--log", $RecordsPath
    )
    if ($hasBoosted) {
        $boostArgs = @("--prev-boosted", $BoostedPath) + $boostArgs
    }

    if ($DryRun) {
        Write-HuntLog ("GEN $g/$Gens [DRYRUN] SA: $SaExe " + ($saArgs -join " "))
        Write-HuntLog ("GEN $g/$Gens [DRYRUN] BOOST: $BoosterExe " + ($boostArgs -join " "))
        continue
    }

    if (Test-Path $CurSaPath) {
        Remove-Item -Force $CurSaPath
    }

    $t0 = Get-Date
    Write-HuntLog "GEN $g/$Gens SA start (seed=$genSeed, budget=${SaSec}s)"
    $saOut = & $SaExe @saArgs 2>&1
    $saExit = $LASTEXITCODE
    $saLog = Join-Path $LogDir ("sa_memetic_g{0}.log" -f $g)
    $saOut | Out-File -FilePath $saLog -Encoding UTF8
    if ($saExit -ne 0) {
        Write-HuntLog "GEN $g/$Gens SA FAILED (exit=$saExit, log=$saLog)"
        exit $saExit
    }
    $saSummary = ($saOut | Where-Object { $_ -match '^\[SA\] (Done|Summary|Final)' } | Select-Object -Last 1)

    Write-HuntLog "GEN $g/$Gens BOOST start (threads=$Threads)"
    $bOut = & $BoosterExe @boostArgs 2>&1
    $bExit = $LASTEXITCODE
    $bLog = Join-Path $LogDir ("boost_memetic_g{0}.log" -f $g)
    $bOut | Out-File -FilePath $bLog -Encoding UTF8
    if ($bExit -ne 0) {
        Write-HuntLog "GEN $g/$Gens BOOST FAILED (exit=$bExit, log=$bLog)"
        exit $bExit
    }
    $bSummary = ($bOut | Where-Object { $_ -match 'sims=|prev_jump=|Done' } | Select-Object -Last 1)

    $elapsed = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2)
    $topNow = Get-TopPeakSummary $BoostedPath
    Write-HuntLog ("GEN $g/$Gens DONE (${elapsed}s) | TOP: $topNow | SA: $saSummary | BOOST: $bSummary")

    if ($StopOnRecord -and (Test-RecordFound $RecordsPath)) {
        Write-HuntLog "RECORD HIT (> 1,164 tricks) detected in $RecordsPath! Stopping immediately."
        break
    }
}

Write-HuntLog ("FINISH memetic hunt | Final TOP: " + (Get-TopPeakSummary $BoostedPath))
