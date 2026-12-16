"""Regenerate the Fourier inputs only. Preserve the dated baseline, coordinates and folds."""
import json, argparse, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import numpy as np
from .bank import DATA,RUN,PRIOR,DB,load,write,dump,sha,SEMSimulator,FeatureExtractor
from sem_research.features import FeatureConfig
from sem_agent.features import Frame,Polar

NEW=Path('outputs/controller_24_aligned_20261216')


def init_run(root):
    root.mkdir(exist_ok=True,parents=True)
    for d in ['bank','real','tables','inputs']:(root/d).mkdir(exist_ok=True)
    ext=FeatureExtractor(FeatureConfig.load('configs/features.yaml'))
    old=load(RUN/'schema.json')
    schema=json.loads(ext.schema.serialize())
    assert old['scalars']==schema['scalars']
    assert schema['config']['bands']==[.02,.06,.12,.24,.45]
    assert schema['version']==2 and schema['config']['noise_multiplier']==0
    man=load(RUN/'manifest.json')
    assert man['renderer_sha256']==sha(Path('sem_fastgym/oob_synth.py'))
    assert man['fits_sha256']==sha(Path('sem_fastgym/data/oob_beam_fits_v1.json'))
    man.update(parent_run=RUN.as_posix(),input_schema=ext.digest,polar_source=sha(Path('sem_agent/features.py')))
    for name,obj in [('schema',schema),('manifest',man)]:
        path=root/(name+'.json')
        if path.exists():assert load(path)==obj
        else:dump(path,obj)


def extractors(root):
    import cv2
    cv2.setNumThreads(1)
    ext=FeatureExtractor.from_schema((root/'schema.json').read_text())
    cfg=ext.schema.config
    fourier=FeatureExtractor(replace(cfg,groups=cfg.groups[-6:]))
    assert fourier.feature_names()==ext.feature_names()[18:]
    return ext,fourier


def real(root,v):
    vid=f'vol_{v:02}'
    original=RUN/'bank'/(vid+'.npy')
    assert sha(original)==load(RUN/'bank_hashes.json')[original.name]
    src=np.load(original)[2:-2,2:-2,2:-2]
    gi=SEMSimulator(DATA,volume_ids=[vid])._get_grid_images(vid)
    ext,ft=extractors(root)
    out=src.copy().reshape(-1,66)
    ref=Polar()
    n=0
    for j,p in enumerate(gi.offsets()):
        im=gi.image(p)
        obs=ft.extract(im)
        assert obs.valid.all(),(vid,p)
        out[j,18:]=obs.values
        if j%37==0 or p==(0,0,0) or j==len(out)-1:
            val,ok=ref.compute(Frame(im))
            assert ok.all()
            np.testing.assert_array_equal(out[j,30:62],val.astype('f4'))
            np.testing.assert_array_equal(ext.extract(im).values,out[j])
            n+=1
    assert np.array_equal(src.reshape(-1,66)[:,:18],out[:,:18])
    path=root/'real'/(vid+'.npz')
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,x=out.reshape(src.shape),checks=n)
    tmp.replace(path)
    return vid,n


def build_arrays(root):
    from sem_research.feature_research.direction import changes
    inputs=root/'inputs'
    vol,xyz=[np.load(PRIOR/(k+'.npy')) for k in ('vol','pos')]
    q0=np.empty((len(vol),66))
    q1=np.empty_like(q0)
    checks=0
    for v in range(1,41):
        with np.load(root/'real'/f'vol_{v:02}.npz') as c:
            x=c['x']
            checks+=int(c['checks'])
        take=vol==v
        p=xyz[take]+len(x)//2
        q0[take]=x[tuple(p.T)]
        q1[take]=x[tuple((p+[1,0,0]).T)]
    log=np.array([s['transform']=='log_ratio' for s in load(root/'schema.json')['scalars']])
    delta=changes(q0,q1,log,1e-12)
    out=dict(vol=vol,pos=xyz,q0=q0.T.copy(),q1=q1.T.copy(),delta=delta.T.copy())
    for k,x in out.items():
        np.testing.assert_array_equal(x[:18],np.load(PRIOR/(k+'.npy'))[:18])
        np.save(inputs/(k+'.npy'),x)
    dump(inputs/'checksums.json',{p.name:sha(p) for p in inputs.glob('*.npy')})
    print('Real frames ready, exact Polar and full feature checks',checks,flush=True)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--run',type=Path,default=NEW)
    a.add_argument('--workers',type=int,default=12)
    opt=a.parse_args()
    root=opt.run
    init_run(root)
    t=time.perf_counter()
    with ProcessPoolExecutor(opt.workers) as pool:
        futures=[pool.submit(real,root,v) for v in range(1,41) if not (root/'real'/f'vol_{v:02}.npz').exists()]
        with (root/'real.log').open('a') as log:
            for i,f in enumerate(as_completed(futures),1):
                line=f'{i}/{len(futures)} {f.result()} {time.perf_counter()-t:.1f}s'
                print(line,file=log,flush=True)
                if i%10==0:print(line,flush=True)
    build_arrays(root)


if __name__=='__main__':main()
