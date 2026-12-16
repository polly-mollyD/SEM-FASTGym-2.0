"""Independent optimizer and live-renderer parity checks on preselected starts."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import numpy as np
from sem_fastgym.simulator import SEMSimulator,EpisodeDone
from sem_fastgym.benchmark import _sample_starts
from baselines.methods import hill_climb
from .bank import DATA,RUN,FeatureExtractor,steer_lmin,load,write
from .control import Trial,Clean,lookup,policy,add,ZERO,MODES
from .runner import starts,model,SETS
from .fit import design


class Live:
    def __init__(self,sim,ext,model):
        self.sim=sim
        self.ext=ext
        self.model=model
        self.moves=0
        self.calls=0
        self.path=[]
        self.frames=[]
        self.current=ZERO
        self.last=0

    def acquire(self,pos,kind):
        pixels=self.sim.image if kind=='start' else self.sim.acquire(*pos)
        self.calls+=1
        self.current=pos
        self.path.append(pos)
        if kind in ('start','positive','negative','correction'):
            self.frames.append(self.ext.extract(pixels).values)
        self.last=float(np.float32(steer_lmin(pixels)))
        return self.last

    def estimate(self,p):
        tr=self.model
        x=design(*self.frames[-3:],tr.ids,tr.log)
        return tr.predict(x[None])[0]

    def stop(self):self.sim.stop()


def check_volume(root,v):
    import cv2
    cv2.setNumThreads(1)
    vid=f'vol_{v:02}'
    man=load(root/'manifest.json')
    x=np.load(root/'bank'/(vid+'.npy'))
    sim=SEMSimulator(DATA,volume_ids=[vid],max_steps=50,open_world_margin=2)
    ss=starts(man)[v]
    pos=ss['s0'][v%32]
    ext=FeatureExtractor.from_schema((root/'schema.json').read_text())
    out=[]
    env=Clean(x)
    for mode in ('ctf','ascent','fixed'):
        sim.reset(volume_id=vid,start=pos)
        tr=model(root,man,'official',v,(v-1)%4) if mode=='fixed' else None
        adapter=Live(sim,ext,tr)
        if tr:
            if 'input_schema' in man:
                from .margin import Lazy,Sparse
                env.pred=Lazy(Sparse(x,root,v),tr)
            else:env.pred=lookup(x,tr)
        expected=Trial(env,pos).run(mode)
        try:
            if mode=='fixed':
                policy(adapter,'fixed')
            else:
                class Measurements:
                    pos=ZERO
                    def value(self,name,p):
                        return adapter.acquire(p,'start' if adapter.calls==0 else 'search')
                    def move(self,p):
                        self.pos=p
                        return p
                chosen=hill_climb(Measurements(),dict(measure='variance',steps=MODES[mode]),None)
                if chosen!=sim.rel_pos:adapter.acquire(chosen,'return')
                sim.stop()
        except EpisodeDone:pass
        result=sim.result
        assert result is not None
        assert result.outcome==expected.done and result.steps==expected.calls
        assert tuple(result.final_offset)==expected.track[-1]
        assert [add(pos,d) for d in adapter.path]==expected.track[:len(adapter.path)]
        assert len(adapter.path)==expected.calls-int(expected.done=='left_area')
        out.append(dict(volume=v,mode=mode,n=len(tr.ids) if tr else 0,start=str(pos),steps=result.steps,
                        synthetic=expected.outside,outcome=result.outcome,final_distance=result.final_distance,matched=1))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args()
    man=load(a.run/'manifest.json')
    ss=starts(man)
    sim=SEMSimulator(DATA,max_steps=50,open_world_margin=2)
    for k,(seed,n) in SETS.items():
        rng=np.random.default_rng(seed)
        for v in range(1,41):
            offsets=sim.start_offsets(f'vol_{v:02}')
            assert offsets==ss[v]['all']
            assert _sample_starts(offsets,n,rng)==ss[v][k]
    del sim
    with ProcessPoolExecutor(a.workers) as pool:
        out=[r for rows in pool.map(check_volume,repeat(a.run),range(1,41)) for r in rows]
    write(a.run/'tables'/'simulator_parity.csv',out)
    print('Live simulator checks',len(out),'steps',sum(r['steps'] for r in out))


if __name__=='__main__':main()
