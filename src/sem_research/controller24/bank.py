"""Build the simulation lookup from recorded measurements and the repository renderer."""
import argparse, csv, json, sqlite3, time
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sem_research.features import FeatureExtractor
from sem_fastgym.simulator import SEMSimulator
from sem_fastgym.features import steer_lmin

DATA=Path("external/SEM-FASTGym/data/sem_fastgym_v1")
PRIOR=Path("outputs/direction_22_23_20261216")
DB=Path("outputs/database_20261215T232756Z_3165ab5a")
RUN=Path("outputs/controller_24_20261216")
PANELS=['b0','U01_b0','U01_b0_moments','full']


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path,d):
    path.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf-8")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(path,rows):
    it=iter(rows)
    first=next(it)
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(first))
        out.writeheader()
        out.writerow(first)
        out.writerows(it)


def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def prepare(root):
    root.mkdir(exist_ok=True,parents=True)
    (root/'bank').mkdir(exist_ok=True)
    cfg=load(PRIOR/'config.json')
    assert sha(DB/'features.sqlite')==cfg['input']['database_hash']
    assert sha(Path('configs/folds_cv5.json'))==cfg['input']['folds_hash']
    schema=load(DB/'schema.json')
    assert schema==load(PRIOR/'schema.json')
    meta=read(DATA/'volumes.csv')
    settings={}
    for i,r in enumerate(meta,1):
        assert r['volume_id']==f'vol_{i:02}'
        settings.setdefault('|'.join(r[k] for k in ['grid_size','step_dz_dac','magnification_x']),[]).append(i)
    assert len(settings)==21
    folds=dict(zip(['official','session'],cfg['input']['groups']))
    folds['setting']=list(settings.values())
    panels=load(PRIOR/'tables/panels.json')['panels']
    indices={k:[panels['full'].index(n) for n in panels[k]] for k in PANELS}
    assert [len(x) for x in indices.values()]==[8,9,11,66]
    manifest=dict(panels=indices,folds=folds,setting_labels=list(settings),meta=meta,
                  database_sha256=sha(DB/'features.sqlite'),folds_sha256=cfg['input']['folds_hash'],
                  renderer_sha256=sha(Path('sem_fastgym/oob_synth.py')),
                  fits_sha256=sha(Path('sem_fastgym/data/oob_beam_fits_v1.json')))
    for name,obj in [('manifest',manifest),('schema',schema)]:
        path=root/(name+'.json')
        if path.exists():assert load(path)==obj
        else: dump(path,obj)


def one(root,v):
    import cv2
    cv2.setNumThreads(1)
    vid=f'vol_{v:02}'
    sim=SEMSimulator(DATA,volume_ids=[vid],open_world_margin=2)
    synth=sim._get_synth(vid)
    gi=synth.images
    ext=FeatureExtractor.from_schema((root/'schema.json').read_text())
    db=sqlite3.connect((DB/'features.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    arr=db.execute('SELECT i.iz,i.ix,i.iy,f.* FROM frame_index i JOIN features f USING(frame_id) WHERE i.volume=? ORDER BY i.iz,i.ix,i.iy',(vid,)).fetchall()
    db.close()
    h=gi.half[0]
    assert len(arr)==(2*h+1)**3 and [tuple(r[:3]) for r in arr]==gi.offsets()
    m=h+2
    x=np.empty((2*m+1,)*3+(66,),dtype=np.float32)
    x[2:-2,2:-2,2:-2]=np.array([r[4:] for r in arr],np.float32).reshape((2*h+1,)*3+(66,))
    for p in (gi.offsets()[0],(0,0,0),gi.offsets()[-1]):
        np.testing.assert_array_equal(ext.extract(gi.image(p)).values,x[tuple(q+m for q in p)])
        assert np.float32(steer_lmin(gi.image(p)))==x[tuple(q+m for q in p)][0]
    invalid=[]
    for i in np.ndindex(x.shape[:3]):
        p=tuple(q-m for q in i)
        if max(map(abs,p))<=h:continue
        obs=ext.extract(synth.frame(p)[0])
        if not obs.valid.all():
            invalid.append([*p,np.flatnonzero(~obs.valid).tolist()])
            assert obs.valid[0] and (obs.values[~obs.valid]==0).all()
        x[i]=obs.values
    assert np.isfinite(x).all()
    path=root/'bank'/(vid+'.npy')
    dump(path.with_suffix('.invalid.json'),invalid)
    tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,x)
    tmp.replace(path)
    return vid,h,sha(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=12)
    a=parser.parse_args()
    root=a.run
    prepare(root)
    order=sorted(range(1,41),key=lambda v:-int(load(root/'manifest.json')['meta'][v-1]['grid_size']))
    order.remove(1)
    order.insert(0,1)
    t=time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        futures=[pool.submit(one,root,v) for v in order if not (root/'bank'/f'vol_{v:02}.npy').exists()]
        with (root/'bank.log').open('a') as f:
            for n,j in enumerate(as_completed(futures),1):
                line=f'{n}/{len(futures)} {j.result()} {time.perf_counter()-t:.1f}s'
                print(line,file=f,flush=True)
                print(line,flush=True)
    for p in (root/'bank').glob('vol_*.npy'):
        if not p.with_suffix('.invalid.json').exists():
            dump(p.with_suffix('.invalid.json'),[])
    dump(root/'bank_hashes.json',{p.name:sha(p) for p in sorted((root/'bank').glob('vol_*.npy'))})


if __name__=='__main__':main()
