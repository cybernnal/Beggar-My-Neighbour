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
    Write-Host "[FLEET] Directory not found: $RootFull (create it and drop friends' reports/ folders or hunter_summary.txt / hunter_stats.txt / hunter_peaks.txt inside)."
    exit 0
}

function Get-FallbackWorkerId($fi) {
    if ($fi.Directory.Name -ieq "reports" -and $fi.Directory.Parent) { return $fi.Directory.Parent.Name }
    return $fi.Directory.Name
}

$summaries = Get-ChildItem -Path $RootFull -Recurse -Filter "hunter_summary.txt" -File -ErrorAction SilentlyContinue
$statFiles = Get-ChildItem -Path $RootFull -Recurse -Filter "hunter_stats.txt" -File -ErrorAction SilentlyContinue
$peakFiles = Get-ChildItem -Path $RootFull -Recurse -Filter "hunter_peaks.txt" -File -ErrorAction SilentlyContinue

$workerMap = @{}
foreach ($sf in $summaries) {
    $txt = Get-Content -Path $sf.FullName -Raw
    $wid = if ($txt -match 'worker_id=([^\s,|]+)') { $Matches[1] } else { Get-FallbackWorkerId $sf }
    $hrs = if ($txt -match '(?:hours|total_hours)=([0-9.eE+-]+)') { [double]$Matches[1] } else { 0.0 }
    $raw = if ($txt -match '(?:raw_evals|total_raw)=([0-9.eE+-]+)') { [double]$Matches[1] } else { 0.0 }
    $eff = if ($txt -match '(?:eff_evals|total_eff)=([0-9.eE+-]+)') { [double]$Matches[1] } else { 0.0 }
    $gpu = if ($txt -match 'gpu=([^\r\n|]+)') { $Matches[1].Trim() } else { "unknown" }
    $best = if ($txt -match 'best=([0-9]+/[0-9]+)') { $Matches[1] } else { "-" }
    if (-not $workerMap.ContainsKey($wid) -or $raw -gt $workerMap[$wid].Raw) {
        $workerMap[$wid] = [pscustomobject]@{ Worker=$wid; GPU=$gpu; Hours=$hrs; Raw=$raw; Eff=$eff; Best=$best }
    }
}

$workers = @($workerMap.Values)
$totalHours = 0.0; $totalRaw = 0.0; $totalEff = 0.0
foreach ($w in $workers) { $totalHours += $w.Hours; $totalRaw += $w.Raw; $totalEff += $w.Eff }

# Load & deduplicate hunter_stats.txt per worker_id (keeping max gpu_finite_games).
$statsMap = @{}
foreach ($stf in $statFiles) {
    $kv = @{}
    foreach ($ln in (Get-Content -Path $stf.FullName)) {
        if ($ln -match '^\s*([A-Za-z0-9_]+)\s*=\s*([^\s#]+)') { $kv[$Matches[1]] = $Matches[2] }
    }
    $wid = if ($kv.ContainsKey("worker_id")) { $kv["worker_id"] } else { Get-FallbackWorkerId $stf }
    $fg = if ($kv.ContainsKey("gpu_finite_games")) { [double]$kv["gpu_finite_games"] } else { 0.0 }
    if (-not $statsMap.ContainsKey($wid) -or $fg -gt $statsMap[$wid].fg) {
        $statsMap[$wid] = @{ fg = $fg; kv = $kv }
    }
}

function Get-KvNum($kv, [string]$k) { if ($kv.ContainsKey($k)) { return [double]$kv[$k] } return 0.0 }

$pFin = 0.0; $pSlow = 0.0; $pTr = 0.0; $pTn = 0.0; $pP1 = 0.0
$pHist = New-Object double[] 52
$rtEvals = 0.0
$rtHist = New-Object double[] 41
$sDeals = 0.0; $sSumDt = 0.0; $sMaxDt = 0.0; $sDt100 = 0.0; $sTailP1 = 0.0
$milestones = @(300, 400, 500, 600, 700, 800, 900, 1000)
$sGe = @{}
foreach ($m in $milestones) { $sGe[$m] = 0.0 }

foreach ($entry in $statsMap.Values) {
    $kv = $entry.kv
    $pFin  += Get-KvNum $kv "gpu_finite_games"
    $pSlow += Get-KvNum $kv "gpu_slow_deals"
    $pTr   += Get-KvNum $kv "gpu_sum_tricks"
    $pTn   += Get-KvNum $kv "gpu_sum_turns"
    $pP1   += Get-KvNum $kv "gpu_p1_wins"
    for ($b = 0; $b -lt 52; ++$b) { $pHist[$b] += Get-KvNum $kv ("gpu_hist_$b") }
    $rtEvals += Get-KvNum $kv "raw_tail_evals"
    for ($b = 0; $b -lt 41; ++$b) { $rtHist[$b] += Get-KvNum $kv ("raw_tail_" + (500 + 10 * $b)) }
    $sDeals  += Get-KvNum $kv "s8_deals"
    $sSumDt  += Get-KvNum $kv "s8_sum_dt"
    $sMaxDt   = [math]::Max($sMaxDt, (Get-KvNum $kv "s8_max_dt"))
    $sDt100  += Get-KvNum $kv "s8_dt_ge_100"
    $sTailP1 += Get-KvNum $kv "s8_tail_p1_wins"
    foreach ($m in $milestones) { $sGe[$m] += Get-KvNum $kv ("s8_ge_$m") }
}

$dealMap = @{}
foreach ($pf in $peakFiles) {
    $fallbackWid = Get-FallbackWorkerId $pf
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
                $dealMap[$key] = [pscustomobject]@{ Tricks=$tr; Turns=$tn; Worker=$wid; P1=$p1; P2=$p2; Verified="N/A" }
            }
        }
    }
}

$topDeals = @($dealMap.Values | Sort-Object -Property @{Expression="Tricks";Descending=$true}, @{Expression="Turns";Descending=$true} | Select-Object -First $TopN)
if ((Test-Path $VerifyFull) -and $topDeals.Count -gt 0) {
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try {
        foreach ($d in $topDeals) {
            $vOut = & $VerifyFull --p1 $d.P1 --p2 $d.P2 2>&1 | ForEach-Object { $_.ToString() }
            $vTxt = $vOut -join " "
            if ($LASTEXITCODE -eq 0 -and $vTxt -match 'engine_match=EXACT' -and $vTxt -match "tricks=$($d.Tricks)\b" -and $vTxt -match "turns=$($d.Turns)\b") {
                $d.Verified = "EXACT"
            } else { $d.Verified = "MISMATCH" }
        }
    } finally { $ErrorActionPreference = $prevEap }
}

$nesslerPct = if ($totalEff -gt 0.0) { ($totalEff / 3.5e15) * 100.0 } else { 0.0 }
Write-Host "======================================================================"
Write-Host "  BMN FLEET LEADERBOARD ($RootDir)"
Write-Host ("  Workers={0} | Total Hours={1:F2}h | Raw={2:E3} | Eff={3:E3} ({4:F2}% Nessler-eq)" -f $workers.Count, $totalHours, $totalRaw, $totalEff, $nesslerPct)
Write-Host "======================================================================"
if ($workers.Count -gt 0) {
    $workers | Sort-Object -Property Eff -Descending | Format-Table -AutoSize Worker, @{L="Hours";E={"{0:F2}" -f $_.Hours}}, @{L="Raw";E={"{0:E2}" -f $_.Raw}}, @{L="Eff";E={"{0:E2}" -f $_.Eff}}, Best, GPU
}

if ($pFin -gt 0.0 -or $rtEvals -gt 0.0) {
    function Get-OlsLambda($hist, [int]$nBins, [int]$kMin, [int]$kMax, [double]$baseT) {
        $sx = 0.0; $sy = 0.0; $sxx = 0.0; $sxy = 0.0; $nPts = 0
        for ($k = $kMin; $k -le $kMax; ++$k) {
            $surv = 0.0; for ($b = $k; $b -lt $nBins; ++$b) { $surv += $hist[$b] }
            if ($surv -ge 10.0) {
                $x = $baseT + 10.0 * $k; $y = [math]::Log($surv)
                $sx += $x; $sy += $y; $sxx += $x * $x; $sxy += $x * $y; ++$nPts
            }
        }
        if ($nPts -ge 2) {
            $den = ($nPts * $sxx) - ($sx * $sx)
            if ([math]::Abs($den) -gt 1e-12) { return ("{0:F6}" -f (-((($nPts * $sxy) - ($sx * $sy)) / $den))) }
        }
        return "N/A"
    }
    Write-Host ("--- FLEET OPEN-SCIENCE STATS ({0} worker stat files, {1:E3} finite games, {2:N0} slow>=2048) ---" -f $statsMap.Count, $pFin, $pSlow)
    if ($pFin -gt 0.0) {
        $meanTr = $pTr / $pFin; $meanTn = $pTn / $pFin
        $tnPerTr = if ($pTr -gt 0.0) { $pTn / $pTr } else { 0.0 }
        $p1Pct = ($pP1 / $pFin) * 100.0
        $lamStr = Get-OlsLambda $pHist 52 20 30 0.0
        $tailLamStr = Get-OlsLambda $pHist 52 32 50 0.0
        Write-Host ("  Full-Deck GPU : mean_tricks={0:F4} | mean_turns={1:F4} | turns/trick={2:F4} | P1_win={3:F4}% | lambda_gpu={4} | tail_lambda_gpu={5}" -f $meanTr, $meanTn, $tnPerTr, $p1Pct, $lamStr, $tailLamStr)
    }
    if ($rtEvals -gt 0.0) {
        $deepLamStr = Get-OlsLambda $rtHist 41 0 39 500.0
        $rtGe = @{}
        foreach ($thr in @(500, 600, 700, 800, 900)) {
            $s = 0.0; for ($b = [int](($thr - 500) / 10); $b -lt 41; ++$b) { $s += $rtHist[$b] }; $rtGe[$thr] = $s
        }
        Write-Host ("  Deep Tail 500+: raw_tail_evals={0:E3} | 500+={1:N0} | 600+={2:N0} | 700+={3:N0} | 800+={4:N0} | 900+={5:N0} | deep_tail_lambda_gpu={6}" -f $rtEvals, $rtGe[500], $rtGe[600], $rtGe[700], $rtGe[800], $rtGe[900], $deepLamStr)
    }
    if ($sDeals -gt 0.0) {
        $meanDt = $sSumDt / $sDeals; $tailP1Pct = ($sTailP1 / $sDeals) * 100.0
        Write-Host ("  S_8 Tail Spine: s8_deals={0:N0} | mean_dt=+{1:F2} | max_dt=+{2:N0} | dt>=100={3:N0} | tail_P1_win={4:F3}%" -f $sDeals, $meanDt, $sMaxDt, $sDt100, $tailP1Pct)
        Write-Host ("  Milestones    : 500+={0:N0} | 600+={1:N0} | 700+={2:N0} | 800+={3:N0} | 900+={4:N0} | 1000+={5:N0}" -f $sGe[500], $sGe[600], $sGe[700], $sGe[800], $sGe[900], $sGe[1000])
    }
}

Write-Host ("--- TOP {0} UNIQUE VERIFIED DEALS (of {1} total) ---" -f $topDeals.Count, $dealMap.Count)
$rank = 1
foreach ($d in $topDeals) {
    Write-Host ("#{0,2}  {1,4}/{2,-5} [{3,-8}] [{4}] P1={5} P2={6}" -f $rank, $d.Tricks, $d.Turns, $d.Verified, $d.Worker, $d.P1, $d.P2)
    ++$rank
}
