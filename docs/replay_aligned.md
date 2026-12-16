# Polar v2 | Reproduce the corrected results

The report, figures, updated feature database and all replay inputs are under outputs/controller_24_aligned_20261216. Start with README.md and agent_handoff.json there. The two other output directories contain compact legacy references for paired comparison only. The package excludes the micrographs. Verify SHA256SUMS.txt before regenerating outputs.

Use a short extraction path, Python 3.12.14 and the supplied pinned versions. Run from the extracted archive root in a working copy. These commands recompute the final estimates from the saved model inputs and trajectories.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
$py='.\.venv\Scripts\python.exe'
$env:PYTHONPATH='.;src'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$run='outputs/controller_24_aligned_20261216'
& $py -m pytest -q -p no:cacheprovider tests
foreach ($m in 'scores','diagnostics','compare','screen','report','plots') {
    & $py -m "sem_research.controller24.$m" --run $run
    if ($LASTEXITCODE -ne 0) { throw $m }
}
```

To refit the models and regenerate episodes in a new directory, insert this block before the foreach loop. It reuses stored measurements without needing image files. The simulator parity table is carried forward from the original live check.

```powershell
$from=$run
$run='outputs/refit_polar_v2'
if (Test-Path $run) { throw 'Use an unused output name' }
New-Item -ItemType Directory -Path "$run/tables" -Force | Out-Null
foreach ($item in 'manifest.json','schema.json','bank','bank_hashes.json','database','inputs','perturbed','README.md','design.md') {
    Copy-Item -LiteralPath "$from/$item" -Destination $run -Recurse
}
Copy-Item "$from/tables/simulator_parity.csv" "$run/tables"
foreach ($m in 'fit','runner') {
    & $py -m "sem_research.controller24.$m" --run $run --workers 8
    if ($LASTEXITCODE -ne 0) { throw $m }
}
```

The measured cache includes all recorded positions, two Z probe faces and the additional Fourier requests made by the tested policies. New paths, another seed or numerical differences may require the original data. To rebuild starting from images, use the full research workspace with the original 2.4 bank and 2.3 arrays, and the original dataset under external/SEM-FASTGym/data/sem_fastgym_v1. Run the modules aligned, database, margin, fit, runner, parity, scores, diagnostics, compare, screen, report, plots in order with a new run path. Copy the dated design and research note separately. Use the same environment variables as above.

Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0. Derived measurements, scores and plots. See LICENSE.
