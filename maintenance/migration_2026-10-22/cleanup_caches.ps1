param([ValidateSet('Plan','Apply')][string]$Mode = 'Plan')
$ErrorActionPreference = 'Stop'
$scriptFolder = $PSScriptRoot
if (-not $scriptFolder) { $scriptFolder = 'C:\Minsuk\robust_uav_rl\maintenance\migration_2026-10-22' }
$projectRoot = (Resolve-Path -LiteralPath (Split-Path -Parent (Split-Path -Parent $scriptFolder))).Path.TrimEnd('\')
if ($projectRoot -ne 'C:\Minsuk\robust_uav_rl') { throw 'Unexpected project root; review this script before using it elsewhere.' }
$allowedLeaves = @('__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.ipynb_checkpoints')
$records = @(Import-Csv -LiteralPath (Join-Path $scriptFolder 'cleanup_candidates.csv') -Encoding UTF8)
$targets = @()
foreach ($record in $records) {
    $absolute = [IO.Path]::GetFullPath((Join-Path $projectRoot $record.path))
    if (-not $absolute.StartsWith($projectRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Outside project: $absolute" }
    if ((Split-Path -Leaf $absolute) -notin $allowedLeaves) { throw "Not a cache: $absolute" }
    if ($absolute -match '(?i)\\\.git(?:\\|$)') { throw "Git internals must not be deleted: $absolute" }
    if (-not (Test-Path -LiteralPath $absolute)) { continue }
    $item = Get-Item -LiteralPath $absolute -Force
    if (-not $item.PSIsContainer) { throw "Not a directory: $absolute" }
    $ancestor = $item
    while ($ancestor.FullName -ne $projectRoot) {
        if (($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Link/junction requires review: $($ancestor.FullName)" }
        $ancestor = $ancestor.Parent
        if ($null -eq $ancestor) { throw 'Cannot establish project containment.' }
    }
    $contents = @(Get-ChildItem -LiteralPath $absolute -Recurse -Force -File)
    $bytes = ($contents | Measure-Object -Property Length -Sum).Sum
    $targets += [pscustomobject]@{path=$absolute; files=$contents.Count; bytes=[long]$bytes}
}
$plan = [pscustomobject]@{date='2026-10-22'; root=$projectRoot; mode=$Mode; target_count=$targets.Count; files=($targets | Measure-Object -Property files -Sum).Sum; bytes=($targets | Measure-Object -Property bytes -Sum).Sum; targets=$targets}
$plan | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $scriptFolder 'cache_cleanup_plan.json') -Encoding UTF8
Write-Output ($plan | Select-Object date,root,mode,target_count,files,bytes | ConvertTo-Json)
if ($Mode -eq 'Apply') {
    foreach ($target in $targets) {
        # Only validated absolute cache paths from the plan are passed to native PowerShell.
        Remove-Item -LiteralPath $target.path -Recurse -Force
        if (Test-Path -LiteralPath $target.path) { throw "Deletion incomplete: $($target.path)" }
    }
    $plan | Add-Member -NotePropertyName status -NotePropertyValue 'completed'
    $plan | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $scriptFolder 'cache_cleanup_result.json') -Encoding UTF8
    Write-Output 'Completed: only cache directories were removed; research data and Git history were preserved.'
}
