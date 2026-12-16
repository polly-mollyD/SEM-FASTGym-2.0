param(
    [string]$Python='.\.venv\Scripts\python.exe',
    [string]$Run='outputs/controller_24_20261216',
    [ValidateSet('Report','Replay','Refit','FromImages')][string]$Mode='Report',
    [ValidateRange(1,16)][int]$Workers=6
)
$ErrorActionPreference='Stop'
$env:PYTHONPATH='.;src'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
function Invoke-ControllerModule {
    param([string]$Name)
    & $Python -u -m "sem_research.controller24.$Name" --run $Run @args
    if ($LASTEXITCODE -ne 0) {throw "Controller24 module failed $Name"}
}
$Source='outputs/controller_24_20261216'
if ($Mode -ne 'Report') {
    if (Test-Path -LiteralPath $Run) {throw 'Use a new -Run folder to avoid reusing any policy outputs.'}
    if ($Mode -eq 'FromImages') {
        Invoke-ControllerModule bank --workers $Workers
    } else {
        New-Item -ItemType Directory -Path $Run | Out-Null
        foreach ($name in 'bank','bank_hashes.json','manifest.json','schema.json','perturbed') {
            Copy-Item -LiteralPath "$Source/$name" -Destination $Run -Recurse
        }
    }
    if ($Mode -eq 'Replay') {
        foreach ($name in 'models','model_hashes.json','fit.json') {
            Copy-Item -LiteralPath "$Source/$name" -Destination $Run -Recurse
        }
    } else {
        Invoke-ControllerModule fit --workers $Workers
    }
    Invoke-ControllerModule runner --workers $Workers
    if ($Mode -eq 'FromImages') {
        Invoke-ControllerModule parity --workers $Workers
    } else {
        Copy-Item -LiteralPath "$Source/tables/simulator_parity.csv" -Destination "$Run/tables"
    }
    Copy-Item -LiteralPath "$Source/README.md" -Destination $Run
    Copy-Item -LiteralPath "$Source/design.md" -Destination $Run
}
Invoke-ControllerModule scores --workers $Workers
Invoke-ControllerModule diagnostics
Invoke-ControllerModule report
Invoke-ControllerModule plots
& $Python -m pytest -q -p no:cacheprovider tests/test_controller24.py
if ($LASTEXITCODE -ne 0) {throw 'Unit tests failed'}
if (Get-Command node -ErrorAction SilentlyContinue) {
    & node scripts/check_controller24.cjs $Run
    if ($LASTEXITCODE -ne 0) {throw 'Dashboard logic failed'}
}
