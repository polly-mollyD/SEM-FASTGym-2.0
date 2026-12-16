param(
    [string]$Python = '.\.venv\Scripts\python.exe',
    [string]$Run = 'outputs/direction_22_23_20261216',
    [string]$Prior = 'outputs/direction_21_20261216_v2',
    [ValidateRange(1,32)][int]$Workers = 8,
    [switch]$ReportOnly
)
# Launch at the repository root or the root of the local replay bundle.
$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = '.;src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
function Invoke-DirectionPython {
    & $Python -u @args
    if ($LASTEXITCODE -ne 0) { throw "Direction experiment failed ($LASTEXITCODE) in $args" }
}
$pkg = 'sem_research.feature_research'
if (!$ReportOnly) {
    Invoke-DirectionPython -m "$pkg.ablation" --prior $Prior --run $Run --workers $Workers
    Invoke-DirectionPython -m "$pkg.permute_direction" $Run --workers $Workers
    Invoke-DirectionPython -m "$pkg.direction_controls" $Run --workers $Workers
    Invoke-DirectionPython -m "$pkg.ablation_mtry" $Run --workers $Workers
}
Invoke-DirectionPython scripts/correlation_direction.py $Run
Invoke-DirectionPython -m "$pkg.ablation_scores" $Run --scope groups
Invoke-DirectionPython -m "$pkg.ablation_report" $Run --scope groups
if ($ReportOnly) {
    Invoke-DirectionPython -m "$pkg.ablation_null" $Run --report-only
} else {
    Invoke-DirectionPython -m "$pkg.ablation_null" $Run --workers $Workers
}
Invoke-DirectionPython -m "$pkg.panel_selection" $Run --workers $Workers
Invoke-DirectionPython -m "$pkg.ablation_scores" $Run
Invoke-DirectionPython -m "$pkg.ablation_report" $Run
Invoke-DirectionPython -m "$pkg.ablation_mtry" $Run --report-only
Invoke-DirectionPython scripts/direction_evidence.py $Run
Invoke-DirectionPython scripts/check_ablation.py $Run
Invoke-DirectionPython scripts/build_ablation_map.py $Run
Invoke-DirectionPython scripts/plot_ablation.py $Run
Invoke-DirectionPython scripts/ablation_handoff.py $Run
if (Get-Command node -ErrorAction SilentlyContinue) {
    & node scripts/check_ablation_map.cjs $Run
    if ($LASTEXITCODE -ne 0) { throw "Dashboard check failed" }
}
Invoke-DirectionPython -m pytest -q -p no:cacheprovider tests/test_direction_ablation.py tests/test_direction.py tests/test_features.py tests/test_sensitivity.py
