# Run the three normalized-v2.5 training groups sequentially on one device.
[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string]$RunName = 'full',
    [ValidateSet('A', 'B', 'C')]
    [string]$StartAt = 'A',
    [string]$HistoryPath = 'runs/fma-artist-moe/pilot-history-s42/artist-features.parquet',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.venv/Scripts/python.exe'
    $trainer = 'scripts/fma_artist_moe_train.py'
    $prefix = "runs/fma-artist-moe/$RunName"
    $groups = @(
        @{ Id = 'A'; Output = "$prefix-sources-s42"; Options = @('--schedules', 'D0', 'D1', 'D2', '--heads', 'single') }
        @{ Id = 'B'; Output = "$prefix-heads-s42"; Options = @('--schedules', 'D1', '--heads', 'aux', 'moe') }
        @{ Id = 'C'; Output = "$prefix-artist-s42"; Options = @('--schedules', 'D1', '--heads', 'single', 'moe',
            '--history', $HistoryPath, '--history-mode', 'counts') }
    ) | Where-Object { $_.Id -ge $StartAt }

    # Check all three destinations and C's history before starting a long run.
    foreach ($file in @($python, $trainer, 'configs/fma-artist-moe/training.toml', $HistoryPath)) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            throw "Missing file '$file'. See docs/fma-artist-moe/run-guide.md."
        }
    }
    foreach ($group in $groups) {
        if (-not $DryRun -and (Test-Path -LiteralPath $group.Output)) {
            throw "Output '$($group.Output)' already exists. Use a new -RunName."
        }
    }

    foreach ($group in $groups) {
        $arguments = @('-B', '-X', 'utf8', '-u', $trainer) + $group.Options + @('--output', $group.Output)
        Write-Host "[$($group.Id)] $python $($arguments -join ' ')"
        if ($DryRun) { continue }
        & $python @arguments
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Warning "Experiment $($group.Id) failed (exit $code). Stopping the batch."
            exit $code
        }
        Write-Host "[$($group.Id)] $($group.Output)/metrics.csv"
    }
} finally {
    Pop-Location
}
