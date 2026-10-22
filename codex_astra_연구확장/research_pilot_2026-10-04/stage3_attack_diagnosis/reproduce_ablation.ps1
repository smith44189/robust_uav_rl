param(
    [ValidatePattern('^[a-zA-Z0-9_-]+$')]
    [string]$TargetFolderName = 'stage3_attack_diagnosis_repro_01',
    [string]$Python = 'C:\Users\user\anaconda3\envs\uav\python.exe'
)
$ErrorActionPreference = 'Stop'
$targetDirectory = Join-Path (Split-Path $PSScriptRoot -Parent) $TargetFolderName
if (Test-Path -LiteralPath $targetDirectory) { throw "Output already exists: $targetDirectory" }
$null = New-Item -ItemType Directory -Path $targetDirectory
foreach ($filename in @('controlled_target_ablation.py','controlled_rddpg_asym.py','run_diagnosis.py','ablation_investment_gate.json','analyze_ablation.py','finalize_ablation_metadata.py')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $filename) -Destination (Join-Path $targetDirectory $filename)
}
$protocolDirectory = Join-Path $targetDirectory 'run_01'
$null = New-Item -ItemType Directory -Path $protocolDirectory
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'run_01\protocol.json') -Destination (Join-Path $protocolDirectory 'protocol.json')
$env:PYTHONUTF8 = '1'
& $Python (Join-Path $targetDirectory 'controlled_target_ablation.py') --phase engineering
if ($LASTEXITCODE -ne 0) { throw 'Engineering checks failed.' }
& $Python (Join-Path $targetDirectory 'controlled_target_ablation.py') --phase run
if ($LASTEXITCODE -ne 0) { throw 'Controlled training failed.' }
& $Python (Join-Path $targetDirectory 'finalize_ablation_metadata.py') --run (Join-Path $targetDirectory 'ablation_run_01')
if ($LASTEXITCODE -ne 0) { throw 'Completion metadata finalization failed.' }
& $Python (Join-Path $targetDirectory 'analyze_ablation.py') --input (Join-Path $targetDirectory 'ablation_run_01') --output (Join-Path $targetDirectory 'ablation_analysis_01')
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
