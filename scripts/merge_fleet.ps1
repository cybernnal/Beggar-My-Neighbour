param(
    [string]$RootDir = "dist\fleet_reports",
    [string]$VerifyExe = "build\release\bmn_final_verify.exe",
    [int]$TopN = 20
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
function Resolve-RepoPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return Join-Path $RepoRoot $p
}

$RootFull   = Resolve-RepoPath $RootDir
$VerifyFull = Resolve-RepoPath $VerifyExe

if (-not (Test-Path $RootFull)) {
    Write-Host "[FLEET] Directory not found: $RootFull (create it and drop friends' hunter_summary.txt / hunter_peaks.txt inside)."
    exit 0
}

$summaries = Get-ChildItem -Path $RootFull -Recurse -Filter "hunter_summary.txt" -File -ErrorAction SilentlyContinue
$peakFiles = Get-ChildItem -Path $RootFull -Recurse -Filter "hunter_peaks.txt" -File -ErrorAction SilentlyContinue

$workerMap = @{}
foreach ($sf in $summaries) {
    $txt = Get-Content -Path $sf.FullName -Raw
    $wid = if ($txt -match 'worker_id=([^\s,|]+)') { $Matches[1] } else { $sf.Directory.Name }
    $hrs = if ($txt -match '(?:hours|total_hours)=([0-9.eE+-]+)') { [double]$Matches[1] } else { 0.0 }
    $raw = if ($txt -match '(?:raw_evals|total_raw)=([0-9.eE+-]+)') { [double]$Matches[1] } else { 0.0 }
    $eff = if ($txt -match '(?:eff_evals|total_eff)=([0-9.eE+-]+)') { [double]$Matches[1] } else { 0.0 }
    $gpu = if ($txt -match 'gpu=([^\r\n|]+)') { $Matches[1].Trim() } else { "unknown" }
    $best = if ($txt -match 'best=([0-9]+/[0-9]+)') { $Matches[1] } else { "-" }

    if (-not $workerMap.ContainsKey($wid) -or $raw -gt $workerMap[$wid].Raw) {
        $workerMap[$wid] = [pscustomobject]@{
            Worker = $wid; GPU = $gpu; Hours = $hrs; Raw = $raw; Eff = $eff; Best = $best
        }
    }
}

$workers = @($workerMap.Values)
$totalHours = 0.0
$totalRaw   = 0.0
$totalEff   = 0.0
foreach ($w in $workers) {
    $totalHours += $w.Hours
    $totalRaw   += $w.Raw
    $totalEff   += $w.Eff
}

$dealMap = @{}
foreach ($pf in $peakFiles) {
    $fallbackWid = $pf.Directory.Name
    foreach ($ln in (Get-Content -Path $pf.FullName)) {
        $t = $ln.Trim()
        if ($t.Length -eq 0 -or $t.StartsWith("#")) { continue }
        $p1 = ""; $p2 = ""; $tr = 0; $tn = 0; $wid = $fallbackWid
        if ($t -match 'P1=([\-JQKA]{26})\s+P2=([\-JQKA]{26})') {
            $p1 = $Matches[1]; $p2 = $Matches[2]
            if ($t -match 'tricks=(\d+)') { $tr = [int]$Matches[1] }
            if ($t -match 'turns=(\d+)')  { $tn = [int]$Matches[1] }
            if ($t -match 'worker(?:_id)?=([^\s,|]+)') { $wid = $Matches[1] }
        } else {
            $parts = $t -split '\s+'
            if ($parts.Length -ge 4 -and $parts[0] -match '^[\-JQKA]{26}$' -and $parts[1] -match '^[\-JQKA]{26}$') {
                $p1 = $parts[0]; $p2 = $parts[1]; $tr = [int]$parts[2]; $tn = [int]$parts[3]
            }
        }
        if ($p1 -and $p2) {
            $key = "$p1|$p2"
            if (-not $dealMap.ContainsKey($key) -or $tr -gt $dealMap[$key].Tricks) {
                $dealMap[$key] = [pscustomobject]@{
                    Tricks = $tr; Turns = $tn; Worker = $wid; P1 = $p1; P2 = $p2; Verified = "N/A"
                }
            }
        }
    }
}

$topDeals = @($dealMap.Values | Sort-Object -Property @{Expression="Tricks";Descending=$true}, @{Expression="Turns";Descending=$true} | Select-Object -First $TopN)

if ((Test-Path $VerifyFull) -and $topDeals.Count -gt 0) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($d in $topDeals) {
            $vOut = & $VerifyFull --p1 $d.P1 --p2 $d.P2 2>&1 | ForEach-Object { $_.ToString() }
            $vTxt = $vOut -join " "
            if ($LASTEXITCODE -eq 0 -and $vTxt -match 'engine_match=EXACT' -and $vTxt -match "tricks=$($d.Tricks)\b" -and $vTxt -match "turns=$($d.Turns)\b") {
                $d.Verified = "EXACT"
            } else {
                $d.Verified = "MISMATCH"
            }
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

$nesslerPct = if ($totalEff -gt 0.0) { ($totalEff / 3.5e15) * 100.0 } else { 0.0 }
Write-Host "======================================================================"
Write-Host "  BMN FLEET LEADERBOARD ($RootDir)"
Write-Host ("  Workers={0} | Total Hours={1:F2}h | Raw={2:E3} | Eff={3:E3} ({4:F2}% Nessler-eq)" -f $workers.Count, $totalHours, $totalRaw, $totalEff, $nesslerPct)
Write-Host "======================================================================"
if ($workers.Count -gt 0) {
    $workers | Sort-Object -Property Eff -Descending | Format-Table -AutoSize Worker, @{L="Hours";E={"{0:F2}" -f $_.Hours}}, @{L="Raw";E={"{0:E2}" -f $_.Raw}}, @{L="Eff";E={"{0:E2}" -f $_.Eff}}, Best, GPU
}
Write-Host ("--- TOP {0} UNIQUE VERIFIED DEALS (of {1} total) ---" -f $topDeals.Count, $dealMap.Count)
$rank = 1
foreach ($d in $topDeals) {
    Write-Host ("#{0,2}  {1,4}/{2,-5} [{3,-8}] [{4}] P1={5} P2={6}" -f $rank, $d.Tricks, $d.Turns, $d.Verified, $d.Worker, $d.P1, $d.P2)
    ++$rank
}
