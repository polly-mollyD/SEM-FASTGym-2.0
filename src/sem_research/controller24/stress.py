"""Image-space robustness tests with paired perturbations and measurement replay."""
from functools import lru_cache
import math
import numpy as np
from .bank import FeatureExtractor, SEMSimulator, DATA, PANELS, steer_lmin, read, RUN
from .runner import SCENARIOS, model, group, trace
from .fit import design
from .control import Trial, Clean, NEIGHBORS, add


def sigma(image):
    import cv2
    kernel=np.array([[1,-2,1],[-2,4,-2],[1,-2,1]],np.float32)
    response=cv2.filter2D(image,cv2.CV_32F,kernel)[1:-1,1:-1]
    return float(np.abs(response).mean(dtype=np.float64)*math.sqrt(math.pi/2)/6)


class Observations(Clean):
    def __init__(self,x,root,v,sparse=None):
        super().__init__(x)
        self.sparse=sparse
        self.x=x
        self.v=v
        self.ext=FeatureExtractor.from_schema((root/'schema.json').read_text())
        self.path=root/'perturbed'/f'{v}.npz'
        self.path.parent.mkdir(exist_ok=True)
        self.values={}
        self.sigs={}
        self.bad={}
        self.locked=self.path.exists()
        if not self.locked and sparse is not None and (RUN/'perturbed'/self.path.name).exists():
            # Only the scalar U01 and the image noise scale are invariant under the change.
            with np.load(RUN/'perturbed'/self.path.name) as a:
                old=a['values']
                old[:,1:]=np.nan
                self.values={tuple(k):r for k,r in zip(a['keys'].tolist(),old)}
                self.sigs=dict(zip(map(tuple,a['positions'].tolist()),a['sigma']))
                self.bad=dict.fromkeys(self.values,-1)
        if self.locked:
            with np.load(self.path) as a:
                self.values={tuple(k):r for k,r in zip(a['keys'].tolist(),a['values'])}
                self.sigs=dict(zip(map(tuple,a['positions'].tolist()),a['sigma']))
                self.bad=dict(zip(map(tuple,a['keys'].tolist()),a['bad']))
        if not self.locked or not self.path.with_suffix('.complete').exists():
            self.locked=False
            import cv2
            cv2.setNumThreads(1)
            vid=f'vol_{v:02}'
            synth=SEMSimulator(DATA,volume_ids=[vid])._get_synth(vid)
            self.image=lru_cache(360)(lambda p:synth.frame(p)[0])

    def save(self):
        if self.locked:return
        tmp=self.path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,keys=np.array(list(self.values),dtype='i2'),
            values=np.array(list(self.values.values()),dtype='f4'),positions=np.array(list(self.sigs),dtype='i2'),
            sigma=np.array(list(self.sigs.values())),bad=np.array([self.bad[k] for k in self.values],dtype='i2'))
        tmp.replace(self.path)

    def reset(self,s,model,jitter):
        self.jitter=jitter
        self.scenario=s
        self.factor={'noise1':1,'noise2':2,'jitter':0,'noise2_jitter':2}[s]
        self.model=model
        self.visits={}
        self.frames=[]
        self.substitutions=self.invalid=self.extra=0

    def observe(self,p,t,kind):
        if 'jitter' in self.scenario:
            alt=add(p,self.jitter[t-1])
            if max(map(abs,alt))<=self.m:
                self.substitutions+=int(p!=alt)
                p=alt
        self.extra+=int(max(map(abs,p))>self.h)
        j=self.visits.get(p,0)
        self.visits[p]=j+1
        key=(*p,j,self.factor)
        if self.model is not None and kind in ('start','correction','positive','negative'):
            self.frames.append(key)
        return float(self.get(key,False)[0])

    def get(self,key,full):
        z,x,y,j,factor=key
        if not factor:
            idx=(z+self.m,x+self.m,y+self.m)
            return self.sparse.at(idx) if full and self.sparse is not None else self.x[idx]
        p=(z,x,y)
        row=self.values.get(key)
        if row is not None and (not full or np.isfinite(row[-1])):
            if full:self.invalid+=int(self.bad[key]>0)
            return row
        assert not self.locked,key
        image=self.image(p)
        if p not in self.sigs:self.sigs[p]=sigma(image)
        rng=np.random.default_rng([24017,self.v,z+16,x+16,y+16,j])
        noise=rng.standard_normal(image.shape,dtype=np.float32)
        pixels=np.clip(np.rint(image+noise*np.float32(self.sigs[p]*factor)),0,255).astype('u1')
        if full:
            rec=self.ext.extract(pixels)
            assert rec.valid[0] and (row is None or rec.values[0]==row[0])
            self.bad[key]=int((~rec.valid).sum())
            self.invalid+=int(self.bad[key]>0)
            row=rec.values
        else:
            row=np.full(66,np.nan,dtype='f4')
            row[0]=steer_lmin(pixels)
            self.bad[key]=-1
        self.values[key]=row
        return row

    def estimate(self,p):
        center,plus,minus=[self.get(k,True) for k in self.frames[-3:]]
        z=design(center,plus,minus,self.model.ids,self.model.log)
        return self.model.predict(z[None,:])[0]


def stress_rows(root,v,x,man,samples,extra=False,sparse=None):
    env=Observations(x,root,v,sparse)
    settings={(r['protocol'],int(r['outer']),int(r['n'])):(int(r['cap']),int(r['threshold']))
              for r in read(root/'tables'/'choices.csv')} if extra else {}
    models=[] if extra else [('common',-1,m,None) for m in ['ascent','ctf']]
    for p in ['official','session']:
        for j in range(len(PANELS)):
            tr=model(root,man,p,v,j)
            for mode in (['tuned','warm','probe'] if extra else ['fixed']):
                models.append((p,group(man,p,v),mode,tr))
    for i,start in enumerate(samples['stress16']):
        gen=np.random.default_rng([8819,v,i])
        jitter=[NEIGHBORS[1][gen.integers(6)] if gen.random()<.1 else (0,0,0) for _ in range(50)]
        for s in SCENARIOS[1:]:
            for p,f,mode,tr in models:
                env.reset(s,tr,jitter)
                n=len(tr.ids) if tr else 0
                c,t=settings[p,f,n] if mode=='tuned' else ((8,1) if mode=='probe' else ((3,3) if tr else (0,0)))
                r=Trial(env,start).run(mode,c,t)
                row=trace(r,v,p,f,mode,n,s,c,t)
                row.update(jitter_events=env.substitutions,invalid_observations=env.invalid,synthetic_observed=env.extra)
                yield row
    env.save()
    if extra:env.path.with_suffix('.complete').write_text('v1')
