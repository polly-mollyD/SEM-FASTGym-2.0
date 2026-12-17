"""Data preparation and fixed protocol for Paper fold 1..4. Run from SEM-FASTGym."""
import csv, json, os, sys, time, subprocess, hashlib, uuid, datetime
from pathlib import Path
from contextlib import contextmanager
KIT=Path(__file__).resolve().parent
REPO=Path.cwd()
sys.path.insert(0,str(REPO))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCH_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['PYTHONUTF8']='1'
TABLES=KIT/'tables'
REAL=TABLES/'real'
OOB=TABLES/'oob'/'raw'
SYN=TABLES/'synthetic'
PAPER=KIT/'cv5_fold0_paper.json'
PLAN=Path('configs/folds_cv5.json')
DATA=Path('data/sem_fastgym_v1')
FOLDS=(1,2,3,4)
MODES=('base','check','combined','reserve')
TARGET=1_300_000
WEIGHTS=Path('checkpoints')/f'ckpt_{TARGET}_steps.zip'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def stamp():return datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:6]
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    for _ in range(10):
        try: return t.replace(p)
        except PermissionError: time.sleep(.15)
    t.replace(p)
@contextmanager
def lock(folder):
    import msvcrt
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'busy.lock').open('a+b') as f:
        f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise RuntimeError(f'Another process is using {folder}') from None
        try: yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def fold(i):
    return next(f for f in read(PLAN)['folds'] if f['fold']==i)
def check():
    require(__debug__,'Use Python without -O')
    require(Path('scripts/train_agent.py').exists(),'Start in SEM-FASTGym root')
    for path,sig in [(PAPER,'d201f98ecbf5b1bf59021b97689defea3366816bc7c884a5d2563a4a839b6c7f'),
        (KIT/'reserve.py','fcbb1e90b543724a2a67e0cc9691fb5938ccc7fe77fae1ee7acbde7d061f792c'),
        (KIT/'hybrids.py','5a636c193d4a03dfade0ec7a2cf06a4653e3e45dc715014b4734cdc3f656bfce'),
        (PLAN,'dcc1b97e620bc51023a3e0ec1c3636212b3c54cf49799862b6a857c0c0ee45d8'),
        (DATA/'volumes.csv','f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0')]:
        require(sha(path)==sig,'Missing or changed input: '+str(path))
    with (DATA/'volumes.csv').open(encoding='utf-8-sig') as f:
        ids={r['volume_id']:int(r['n_images']) for r in csv.DictReader(f)}
    require(len(ids)==40,'Expected 40 volumes')
    held=set()
    for i in range(5):
        e=fold(i); t=set(e['train']); v=set(e['val'])
        require(len(t)==32 and len(v)==8 and not (v&t or held&v) and t|v==set(ids),f'Invalid fold {i}')
        held|=v
    require(held==set(ids) and read(PAPER)['val_grids']==fold(0)['val'],'Unexpected holdouts')
    for v,n in ids.items():
        require(len(list((DATA/v).glob('img_Z*_X*_Y*.png')))==n,'Incomplete dataset: '+v)
    return ids

def augmentation(i):
    from sem_fastgym.feature_aug import measure_log_response
    measures=[measure_log_response(REAL,fold(i)['train'],channel=c) for c in range(2)]
    return {key:[float(m[key]) for m in measures] for key in ('contrast_sd','noise_sd')}

def config(i,seed,attempt):
    from sem_fastgym.agent.config import RunConfig
    data=read(PAPER)
    data.update(fold=i,seed=seed,spatial_aug=augmentation(i),val_grids=fold(i)['val'],
        total_timesteps=TARGET,feature_tables_path=str(REAL),oob_tables_path=str(OOB),
        synthetic_tables_path=str(SYN/f'fold{i}'),output_dir=str(attempt),run_name='train',
        notes=f'Paper fold {i} seed {seed}, periodic checkpoint at 1300000, Reserve val17')
    cfg=RunConfig.from_dict(data)
    require(cfg.observation_dim==47 and cfg.n_envs==1 and TARGET%cfg.checkpoint_interval==0,'Unexpected Paper schema')
    return cfg

def audit_real():
    import numpy as np
    from scripts.train_agent import _build_factory
    from sem_fastgym.agent.config import RunConfig
    params=RunConfig.load(PAPER).with_overrides(feature_tables_path=str(REAL))
    ref=read(KIT/'deploy_meta.json')['normalizer']
    norm=_build_factory(params).normalizer
    for field in ('mean','std'):
        np.testing.assert_allclose(getattr(norm,field),ref[field],rtol=1e-6,atol=1e-8)
    for k,v in augmentation(0).items(): np.testing.assert_allclose(v,read(PAPER)['spatial_aug'][k],rtol=1e-6,atol=1e-8)
    print('Fold 0 check: train-only mean/std and augmentation match the release.',flush=True)

def build(script,*args):
    print(script,flush=True)
    cmd=[sys.executable,'-B','-u',str(Path('scripts')/script),*map(str,args)]
    if script!='build_oob_tables.py':
        subprocess.run(cmd,check=True)
        return
    before=time.monotonic()
    with subprocess.Popen(cmd) as proc:
        try:
            while True:
                try:
                    rc=proc.wait(timeout=30)
                    if rc:raise subprocess.CalledProcessError(rc,cmd)
                    break
                except subprocess.TimeoutExpired:
                    print(time.strftime('%H:%M:%S'),f"Preparing beam tables: {len(list(OOB.glob('vol_*.npz')))}/40, {int(time.monotonic()-before)} s elapsed",flush=True)
        except KeyboardInterrupt:
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.terminate()
            raise
def synthetic():
    from sem_fastgym.interpolation import INTERPOLATION_WEIGHTS
    expected=496*len(INTERPOLATION_WEIGHTS)
    for i in FOLDS:
        d=SYN/f'fold{i}'
        if not (d/'manifest.json').exists() or len(list(d.glob('*.npz')))!=expected:
            build('precompute_interpolation_tables.py','--feature-tables',REAL,'--output-dir',SYN,'--folds',i)
        m=read(d/'manifest.json')
        tr=set(fold(i)['train']); val=set(fold(i)['val'])
        require(m['fold']==i and set(m['train_parents'])==tr and set(m['held_out_ids'])==val,'Wrong fold manifest')
        require(len(m['synthetic_grids'])==expected and all(
            {r['parent_a'],r['parent_b']}<=tr and (d/r['filename']).is_file() for r in m['synthetic_grids']),
            f'Invalid synthetic data fold {i}')
        print(f'fold {i}: {expected} train-only synthetic tables OK',flush=True)

def prepare(jobs):
    import numpy as np
    with lock(TABLES):
        ids=check()
        for folder in (REAL,OOB):
            for v in ids:
                p=folder/f'{v}.npz'
                if p.exists():
                    try:
                        with np.load(p) as data:
                            a=data['features']
                            require(a.ndim==4 and a.shape[-1]==2 and np.isfinite(a).all() and (a>0).all(),'Invalid table')
                    except Exception:
                        p.rename(p.with_suffix('.incomplete_'+stamp()))
        if any(not (REAL/f'{v}.npz').exists() for v in ids):
            build('build_feature_tables.py','--out',REAL,'--workers',jobs)
        audit_real()
        synthetic()
        missing=[v for v in ids if not (OOB/f'{v}.npz').exists()]
        if missing:
            print(f'Preparing beam tables: {len(ids)-len(missing)}/40 cached. First volume can take several minutes.',flush=True)
            build('build_oob_tables.py','--out',OOB.parent,'--fit-cache',TABLES/'fit','--margin',3,'--workers',jobs)
        for v in ids:
            with np.load(REAL/f'{v}.npz') as raw,np.load(OOB/f'{v}.npz') as beam:
                require(int(beam['margin'])==3,'Unexpected padding')
                np.testing.assert_allclose(beam['features'][3:-3,3:-3,3:-3],raw['features'],rtol=1e-5,atol=1e-6)
        print('40/40 real and beam tables verified. Environment margin stays at 2.',flush=True)
