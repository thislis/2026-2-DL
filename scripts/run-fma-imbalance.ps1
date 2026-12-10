# Run both CNN+FT tasks (8 conditions each) and forward options such as --prepare-only.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $python -PathType Leaf) {
        & $python -X utf8 -u scripts/fma_imbalance_study.py @args
    } else {
        $uv = Join-Path $root '.tools/Scripts/uv.exe'
        if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
            $uv = (Get-Command uv -CommandType Application -ErrorAction Stop).Source
        }
        & $uv run --locked --extra fma --python 3.11 python -X utf8 -u scripts/fma_imbalance_study.py @args
    }
    $studyExit = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $studyExit
