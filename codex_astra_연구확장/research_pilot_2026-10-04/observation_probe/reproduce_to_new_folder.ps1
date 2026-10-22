param(
    [string]$TargetPilotName = ('research_pilot_2026-10-04_repro_' + (Get-Date -Format 'yyyyMMdd_HHmmssfff')),
    [string]$Interpreter = (Join-Path $env:USERPROFILE 'anaconda3\envs\uav\python.exe'),
    [ValidateRange(1, 1000)][int]$Episodes = 12,
    [ValidateRange(1, 16)][int]$Workers = 4,
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'

# Keeping the copied scripts at the same directory depth preserves their ROOT calculation.
$sourceFolder = [System.IO.Path]::GetFullPath($PSScriptRoot)
$pilotFolder = Split-Path -Parent $sourceFolder
$researchFolder = Split-Path -Parent $pilotFolder
$workspaceFolder = [System.IO.Path]::GetFullPath((Split-Path -Parent $researchFolder))
if ($TargetPilotName -notmatch '^[A-Za-z0-9_-]+$') {
    throw 'TargetPilotName must contain only letters, digits, underscores, or hyphens.'
}
$targetPilot = [System.IO.Path]::GetFullPath((Join-Path $researchFolder $TargetPilotName))
$targetObservation = [System.IO.Path]::GetFullPath((Join-Path $targetPilot 'observation_probe'))
$workspacePrefix = $workspaceFolder.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
$researchPrefix = [System.IO.Path]::GetFullPath($researchFolder).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
foreach ($candidate in @($targetPilot, $targetObservation)) {
    if (-not $candidate.StartsWith($workspacePrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not $candidate.StartsWith($researchPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Target is outside the intended workspace/research directory: $candidate"
    }
}
if (Test-Path -LiteralPath $targetPilot) {
    throw "Refusing to reuse an existing destination: $targetPilot"
}
if (-not (Test-Path -LiteralPath $Interpreter -PathType Leaf)) {
    throw "Python interpreter not found: $Interpreter"
}
$sourceFiles = @('run_probe.py', 'verify_probe.py')
foreach ($fileName in $sourceFiles) {
    if (-not (Test-Path -LiteralPath (Join-Path $sourceFolder $fileName) -PathType Leaf)) {
        throw "Missing source script: $fileName"
    }
}

# The destination must be new; no existing source or result file is deleted or moved.
New-Item -ItemType Directory -Path $targetPilot | Out-Null
if (Test-Path -LiteralPath $targetObservation) {
    throw "Refusing to reuse an existing observation directory: $targetObservation"
}
New-Item -ItemType Directory -Path $targetObservation | Out-Null
foreach ($fileName in $sourceFiles) {
    $sourcePath = Join-Path $sourceFolder $fileName
    $destinationPath = Join-Path $targetObservation $fileName
    if (Test-Path -LiteralPath $destinationPath) {
        throw "Refusing to overwrite: $destinationPath"
    }
    Copy-Item -LiteralPath $sourcePath -Destination $destinationPath
    if ((Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash -ne
        (Get-FileHash -LiteralPath $destinationPath -Algorithm SHA256).Hash) {
        throw "Copied script hash mismatch: $destinationPath"
    }
}
Write-Host "New reproduction destination: $targetObservation"
if ($PrepareOnly) {
    Write-Host 'Scripts copied and hashes checked; no evaluation executed.'
    return
}

& $Interpreter -B -X utf8 (Join-Path $targetObservation 'run_probe.py') --episodes $Episodes --workers $Workers
if ($LASTEXITCODE -ne 0) {
    throw "Probe failed with exit code $LASTEXITCODE; partial outputs remain in $targetObservation"
}
& $Interpreter -B -X utf8 (Join-Path $targetObservation 'verify_probe.py')
if ($LASTEXITCODE -ne 0) {
    throw "Verification failed with exit code $LASTEXITCODE; outputs remain in $targetObservation"
}
Write-Host "Reproduction and verification completed: $targetObservation"
