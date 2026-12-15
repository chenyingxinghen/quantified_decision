param([Parameter(Mandatory)][int]$AfterProcess, [Parameter(Mandatory)][string]$PythonExe)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$prior = Get-Process -Id $AfterProcess -ErrorAction SilentlyContinue
if ($prior) {
    Write-Output "Waiting for P0 process $AfterProcess before starting H, V, K5, K20, K100, M"
    $prior.WaitForExit()
}
Write-Output 'Starting independent 2014/2018 experiments'
& $PythonExe -X utf8 -B -u scripts/experiments/train_r10_head.py
exit $LASTEXITCODE
