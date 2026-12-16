"""Build the separate v2 results package and portable replay."""
from pathlib import Path
from package_direction import archive
from sem_research.controller24.aligned import NEW
from sem_research.controller24.bank import dump, RUN, PRIOR

p=NEW
shared=[p/k for k in ('README.md','design.md','index.html','agent_handoff.json','manifest.json',
                       'schema.json','audit_counts.json','fit.json','bank_hashes.json','model_hashes.json')]
for name in ['figures','tables']:
    shared.extend(f for f in (p/name).iterdir() if f.is_file())
reading=[(f.relative_to(p).as_posix(),f) for f in shared]+[('LICENSE',Path('LICENSE'))]
small=archive(p/'SEM_2_4_Polar_v2_results.zip',reading)
print(small,flush=True)
files=list(shared)
for name in ('bank','models','perturbed','clean','stress','extra','inner','inputs','database'):
    files.extend(f for f in (p/name).iterdir() if f.is_file() and '.part' not in f.name)
for src in ('src/sem_research','baselines','sem_fastgym'):
    files.extend(Path(src).rglob('*.py'))
files.extend(Path('sem_fastgym/data').glob('*.json'))
files.extend(Path(f) for f in ('src/sem_research/controller24/dashboard.html','LICENSE','requirements.lock',
    'configs/folds_cv5.json','configs/features.yaml','scripts/check_controller24.cjs','sem_agent/__init__.py',
    'sem_agent/features.py','tests/test_controller24.py','tests/test_polar_alignment.py','tests/test_features.py',
    'docs/controller_24_aligned.md','docs/controller_24_design.md'))
files.extend([RUN/'tables/by_volume.csv',RUN/'tables/starts.csv',PRIOR/'catalog.json',PRIOR/'splits.npy',PRIOR/'tables/counts.npz'])
items=[(f.as_posix(),f) for f in files]+[('README.md',Path('docs/replay_aligned.md'))]
big=archive(p/'SEM_2_4_Polar_v2_replay.zip',items)
print(big,flush=True)
dump(p/'releases.json',[small,big])
