"""Use unchanged U/T measurements. Evaluate expensive Fourier data only on requested frames."""
import argparse,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .aligned import NEW,extractors
from .bank import DATA,RUN,load,dump,sha,SEMSimulator
from .fit import design
from .control import lookup


def fill(root,v):
    vid=f'vol_{v:02}'
    original=RUN/'bank'/(vid+'.npy')
    assert load(RUN/'bank_hashes.json')[original.name]==sha(original)
    x=np.load(original)
    x[...,18:]=np.nan
    with np.load(root/'real'/(vid+'.npz')) as z:
        np.testing.assert_array_equal(x[2:-2,2:-2,2:-2,:18],z['x'][...,:18])
        x[2:-2,2:-2,2:-2]=z['x']
    obs=Sparse(x,root,v)
    for i in [1,len(x)-2]:
        for j in range(2,len(x)-2):
            for k in range(2,len(x)-2):obs.at((i,j,k))
    path=root/'bank'/(vid+'.npy')
    dump(path.with_suffix('.invalid.json'),[])
    tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,x)
    tmp.replace(path)
    return vid


class Sparse:
    def __init__(self,x,root,v):
        self.x=x
        self.v=v
        self.root=root
        self.renderer=None
        self.calls=0

    def at(self,index):
        row=self.x[index]
        if np.isnan(row[-1]):
            if self.renderer is None:
                vid=f'vol_{self.v:02}'
                self.ext,self.ft=extractors(self.root)
                self.renderer=SEMSimulator(DATA,volume_ids=[vid])._get_synth(vid)
            p=tuple(int(i)-len(self.x)//2 for i in index)
            im=self.renderer.frame(p)[0]
            r=self.ft.extract(im)
            assert r.valid.all()
            row[18:]=r.values
            if self.calls==0:np.testing.assert_array_equal(row,self.ext.extract(im).values)
            self.calls+=1
        return row

    def save(self,stage):
        if not self.calls:return
        folder=self.root/'supplement'/stage
        folder.mkdir(exist_ok=True,parents=True)
        mask=np.isfinite(self.x[...,18])
        mask[2:-2,2:-2,2:-2]=False
        mask[1,2:-2,2:-2]=False
        mask[-2,2:-2,2:-2]=False
        np.savez(folder/f'{self.v}.npz',indices=np.argwhere(mask),values=self.x[mask][:,18:])


class Lazy:
    def __init__(self,sparse,model,plus=False):
        self.sparse=sparse
        self.model=model
        self.plus=plus
        # The complete recorded centers have both Z neighbors, including the two prefilled faces.
        self.cache=lookup(sparse.x[1:-1,2:-2,2:-2],model,plus)
        self.extra={}

    def __getitem__(self,idx):
        if all(2<=i<len(self.sparse.x)-2 for i in idx):
            return self.cache[idx[0]-1,idx[1]-2,idx[2]-2]
        if idx not in self.extra:
            i,j,k=idx
            at=self.sparse.at
            tr=self.model
            features=design(at(idx),at((i+1,j,k)),None if self.plus else at((i-1,j,k)),tr.ids,tr.log)
            self.extra[idx]=tr.predict(features[None])[0]
        return self.extra[idx]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=NEW)
    parser.add_argument('--workers',type=int,default=10)
    a=parser.parse_args()
    root=a.run
    order=sorted(range(1,41),key=lambda v:-int(load(root/'manifest.json')['meta'][v-1]['grid_size']))
    start=time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        futures=[pool.submit(fill,root,v) for v in order if not (root/'bank'/f'vol_{v:02}.npy').exists()]
        with (root/'margin.log').open('a') as log:
            for i,f in enumerate(as_completed(futures),1):
                line=f'{i}/{len(futures)} {f.result()} {time.perf_counter()-start:.1f}s'
                print(line,file=log,flush=True)
                if i%10==0:print(line,flush=True)
    dump(root/'bank_hashes.json',{p.name:sha(p) for p in (root/'bank').glob('*.npy')})


if __name__=='__main__':main()
