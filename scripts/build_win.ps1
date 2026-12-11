param(
    [ValidateSet("Release", "Debug", "RelWithDebInfo")]
    [string]$Config = "Release",
    [string]$Target = "",
    [ValidateSet("40", "48")]
    [string]$Step2MaxRReg = "40",
    [switch]$Research,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot ("build\" + $Config.ToLower())
$Vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
$CudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin"

if (-not (Test-Path $Vcvars)) {
    throw "vcvars64.bat not found at $Vcvars"
}
if (-not (Test-Path $CudaBin)) {
    throw "CUDA 13.5 bin not found at $CudaBin"
}

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

# Import VS 2022 x64 toolchain environment into this PowerShell session
$envDump = cmd /c "`"$Vcvars`" >nul 2>&1 && set"
foreach ($line in $envDump) {
    $eq = $line.IndexOf('=')
    if ($eq -gt 0) {
        $name = $line.Substring(0, $eq)
        $val = $line.Substring($eq + 1)
        [System.Environment]::SetEnvironmentVariable($name, $val, "Process")
    }
}
$env:PATH = "$CudaBin;$env:PATH"

$researchFlag = if ($Research) { "ON" } else { "OFF" }
$cmakeArgs = @(
    "-S", $RepoRoot,
    "-B", $BuildDir,
    "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=$Config",
    "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
    "-DBMN_BUILD_RESEARCH=$researchFlag",
    "-DBMN_STEP2_MAXRREG=$Step2MaxRReg",
    "-DCMAKE_CUDA_COMPILER=$CudaBin\nvcc.exe"
)

Write-Host "[BMN] Configuring ($Config, Research=$researchFlag, Step2MaxRReg=$Step2MaxRReg)..."
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

$buildArgs = @("--build", $BuildDir, "-v")
if ($Target -ne "") {
    $buildArgs += @("--target", $Target)
}

Write-Host "[BMN] Building ($Config)..."
$buildOutput = & cmake @buildArgs 2>&1
$buildExit = $LASTEXITCODE
$buildOutput | ForEach-Object { Write-Host $_ }
if ($buildExit -ne 0) { throw "Build failed ($buildExit)" }

# Verify zero ptxas local memory / stack frame / register spills across all compiled CUDA kernels
$spillPattern = '(?<!\d)[1-9]\d*\s+bytes\s+(?:stack frame|spill stores|spill loads|lmem)\b'
$spillLines = $buildOutput | Where-Object { $_ -match $spillPattern }
if ($spillLines) {
    Write-Error ("[BMN] FAIL: CUDA local memory / register spill detected:`n" + ($spillLines -join "`n"))
    exit 1
}

Write-Host "[BMN] Build succeeded ($Config) with 0 lmem/register spills."
