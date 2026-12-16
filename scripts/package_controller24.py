"""Write hash-verified reading and replay archives from the dated run."""
from pathlib import Path
import json
from package_direction import archive
from sem_research.controller24.bank import RUN, PRIOR, DB, load, dump


def package():
    root=RUN
    shared=[root/k for k in ('README.md','design.md','index.html','agent_handoff.json','manifest.json',
                       'schema.json','audit_counts.json','fit.json','bank_hashes.json','model_hashes.json')]
    for name in ['figures','tables']:
        shared.extend(f for f in (root/name).iterdir() if f.is_file())
    reading=[(f.relative_to(root).as_posix(),f) for f in shared]+[('LICENSE',Path('LICENSE'))]
    small=archive(root/'SEM_2_4_results.zip',reading)
    print(small,flush=True)
    full=list(shared)
    for name in ('bank','models','perturbed','clean','stress','extra','inner'):
        full.extend(f for f in (root/name).iterdir() if f.is_file() and '.part' not in f.name)
    prior=Path(load(PRIOR/'config.json')['previous'])
    full.extend([prior/'checksums.json',PRIOR/'config.json',PRIOR/'tables'/'panels.json',PRIOR/'schema.json'])
    full.extend(PRIOR/(k+'.npy') for k in ('q0','q1','delta','vol','pos'))
    full.extend(DB/k for k in ('features.sqlite','schema.json','run.json'))
    for src in ('src/sem_research','baselines','sem_fastgym'):
        full.extend(Path(src).rglob('*.py'))
    full.extend(Path('sem_fastgym/data').glob('*.json'))
    full.extend(Path(f) for f in ('src/sem_research/controller24/dashboard.html','LICENSE','requirements.lock',
                     'configs/folds_cv5.json','configs/features.yaml','scripts/run_controller24.ps1','scripts/check_controller24.cjs',
                     'tests/test_controller24.py','docs/controller_24.md','docs/controller_24_design.md'))
    items=[(f.as_posix(),f) for f in full]+[('README.md',Path('docs/controller_24_replay.md'))]
    assert all(f.is_file() for _,f in items)
    big=archive(root/'SEM_2_4_replay.zip',items)
    print(big,flush=True)
    dump(root/'releases.json',[small,big])


if __name__=='__main__':package()
