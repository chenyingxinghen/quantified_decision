param([Parameter(Mandatory)][string]$PythonExe)
$ErrorActionPreference = 'Stop'
$python = (Resolve-Path -LiteralPath $PythonExe).Path
Push-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
try {
    # The trainer verifies sealed folds and resumes incomplete folds from their checkpoints.
    foreach ($script in @('scripts/experiments/train_r10_boundary_supervision.py',
                          'scripts/eval/audit_r10_boundary_exposure.py',
                          'scripts/eval/audit_r10_boundary_energy.py',
                          'scripts/eval/audit_r10_boundary_supervision.py')) {
        if ($script -eq 'scripts/eval/audit_r10_boundary_energy.py' -and
            (Test-Path -LiteralPath 'data/experiments/dual_alpha/input_value_v1/r10_boundary_energy_audit_v1/complete.json')) {
            continue
        }
        & $python -X utf8 -B -u $script
        if ($LASTEXITCODE -ne 0) { throw "$script failed with exit code $LASTEXITCODE" }
    }
} finally {
    Pop-Location
}
