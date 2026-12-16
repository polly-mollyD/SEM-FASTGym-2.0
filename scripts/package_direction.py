"""Create local, hash-verified reading and replay archives without raw micrographs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile


def digest(path):
    with path.open('rb') as f:
        from hashlib import file_digest
        return file_digest(f,'sha256').hexdigest()


def archive(path,items):
    files=sorted(set(items))
    paths=[k for k,_ in files]
    assert len(set(paths))==len(files)
    assert all(not Path(k).is_absolute() and '..' not in Path(k).parts for k in paths)
    manifest={k:digest(f) for k,f in files}
    sums=''.join(f'{v}  {k}\n' for k,v in manifest.items()).encode()
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as zipout:
        for name,f in files:
            assert f.suffix not in ('.exe','.dll','.pyc','.zip')
            zipout.write(f,name)
        zipout.writestr('SHA256SUMS.txt',sums)
    with zipfile.ZipFile(path,'r') as z:
        assert len(z.namelist())==len(files)+1
        for k,v in manifest.items():
            assert sha256(z.read(k)).hexdigest()==v
    return dict(filename=path.name,bytes=path.stat().st_size,sha256=digest(path),files=len(files)+1)


def code():
    files=[Path('LICENSE'),Path('requirements.lock'),Path('configs/folds_cv5.json'),Path('configs/features.yaml')]
    files+=list(Path('src/sem_research').rglob('*.py'))
    files+=list(Path('sem_fastgym').rglob('*.py'))+list(Path('sem_fastgym/data').glob('*.json'))
    files+=[Path('scripts')/f for f in ['ablation_map.html','ablation_handoff.py','check_ablation_map.cjs','build_ablation_map.py','check_ablation.py',
        'correlation_direction.py','direction_evidence.py','plot_ablation.py','run_direction_22_23.ps1']]
    files+=[Path('tests')/f for f in ['test_direction.py','test_direction_ablation.py','test_features.py','test_sensitivity.py']]
    return files


def release(root):
    cfg=json.loads((root/'config.json').read_text())
    prior=Path(cfg['previous'])
    db=Path(cfg['input']['database'])
    shared=[]
    for subdir in ['tables','selection','figures','correlations']:
        for f in (root/subdir).iterdir():
            if f.suffix in ('.csv','.png','.pdf','.json','.npz','.npy'):
                shared.append(f)
    shared+=[root/n for n in ('index.html','config.json','catalog.json','schema.json',
                             'README.md','agent_handoff.json','quickstart.md')]
    for f in shared+code():
        assert f.is_file(),f
    # Reading package contains every aggregate table but no per-frame features.
    report_items=[(f.relative_to(root).as_posix(),f) for f in shared]+[('LICENSE',Path('LICENSE'))]
    report=archive(root/'SEM_2_2_2_3_results.zip',report_items)
    print('Reading bundle',report,flush=True)
    full=shared+code()
    full+=[root/(k+'.npy') for k in ['vol','pos','splits','q0','q1','delta','start_id','probe_id']]
    full+=[prior/(k+'.npy') for k in ['vol','pos','splits','q0','q1','delta','start_id','probe_id','confusion']]
    full+=[prior/'checksums.json']
    full+=[prior/n for n in json.loads((prior/'checksums.json').read_text())]
    full+=[db/n for n in ['features.sqlite','schema.json','run.json']]
    for name in ['jobs','controls','permutations','nested','mtry','null']:
        full.extend((root/name).glob('*.npz'))
    full.extend(root.glob('*.log'))
    full.extend([Path('docs/direction_22_23.md'),Path('scripts/package_direction.py')])
    full_items=[(f.as_posix(),f) for f in full]+[('README.md',root/'quickstart.md')]
    replay=archive(root/'SEM_2_2_2_3_replay.zip',full_items)
    print('Replay bundle',replay,flush=True)
    (root/'releases.json').write_text(json.dumps([report,replay],indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    release(cli.parse_args().run)
