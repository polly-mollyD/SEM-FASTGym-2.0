> Scripts named here (HTML, packaging, runner and check scripts) are not on `main`; they are on branch `features-research`. See [experiments_2x.md](experiments_2x.md).

# SEM-FASTGym 2.4 | Reproduction kit

Extract to a short path. The original measurements, simulations and summaries are under outputs/controller_24_20261216. Open index.html there for the interactive comparison and README.md for the research note. The archive includes the generated tables, figures, models, trajectories, finite feature inputs and a complete cache for the evaluated perturbation paths. Use SHA256SUMS.txt before regenerating outputs. Every member except that manifest is covered.

Run from the extracted root with PowerShell. The original environment used 64-bit Python 3.12.14, NumPy 2.5.5 and scikit-learn 1.10.0. Optional Node.js checks the offline dashboard. The scripts use the provided relative paths.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\scripts\run_controller24.ps1 -Mode Report
.\scripts\run_controller24.ps1 -Mode Replay -Run outputs/check24 -Workers 6
.\scripts\run_controller24.ps1 -Mode Refit -Run outputs/refit24 -Workers 6
```

- Report checks all saved trajectories, recomputes estimates, figures and the agent summary. It writes over the generated tables in the working copy. Keep the original ZIP unchanged.
- Replay uses the fitted forests and regenerates trajectories from stored measurements in a new directory. No raw image access is needed. The live simulator parity table is carried forward as a record of the original run.
- Refit starts from the frozen 2.3 arrays, verifies their hashes against the 2.1 checksums and retrains the estimators. Preserve the environment and numerical settings. The perturbation cache is deliberately limited to the exact paths exercised here. A changed policy can require fresh images.
- FromImages requires the original SEM-FASTGym v1.0 data in external/SEM-FASTGym/data/sem_fastgym_v1. It reconstructs the margin and perturbations, uses the frozen feature database for the recorded grid, and reruns the live simulator comparison. It requires a new output directory. Raw PNGs are excluded from this kit.

The official seed schedule and merged sessions are recorded in design.md and manifest.json. Each relative output path is resolved from the run directory unless it names a script, data dependency or previous study. The research note and design refer to the dated run. New analyses should use their own report.

Zhang et al., SEM-FASTGym v1.0, DOI 10.5281/zenodo.25042491, CC BY 4.0. Derived measurements, simulated frames, model predictions, figures and analyses. See LICENSE for software.
