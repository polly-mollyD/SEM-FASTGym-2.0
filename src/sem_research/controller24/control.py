"""Policy logic uses only episode-relative actions and charged observations."""
import numpy as np
from .fit import design
ZERO=(0,0,0)
NEIGHBORS={s:tuple(tuple(sign*s if j==i else 0 for j in range(3)) for i in range(3) for sign in (-1,1)) for s in (1,2)}
MODES={'ascent':(1,), 'ctf':(2,1)}


def add(p,d):
    return p[0]+d[0],p[1]+d[1],p[2]+d[2]


def dist(p):
    return abs(p[0])+abs(p[1])+abs(p[2])


def search(io,center,score,steps):
    for s in steps:
        while True:
            winner,val=center,score
            for d in NEIGHBORS[s]:
                where=add(center,d)
                obs=io.acquire(where,'search')
                if obs>val:
                    winner,val=where,obs
            if winner==center:break
            center,score=winner,val
    if io.current!=center:io.acquire(center,'return')
    io.stop()


def policy(io,mode,cap=3,threshold=3):
    center=ZERO
    value=io.acquire(center,'start')
    if mode=='stay':
        io.stop()
        return
    if mode in MODES:
        search(io,center,value,MODES[mode])
        return
    if mode=='probe':
        cap,threshold=8,1
    for _ in range(cap):
        io.acquire(add(center,(1,0,0)),'positive')
        if mode!='plus':io.acquire(add(center,(-1,0,0)),'negative')
        correction=io.estimate(center)
        step=tuple(int(a>=.5)-int(a<=-.5) for a in map(float,correction))
        if dist(correction)<=threshold or step==ZERO:
            value=io.acquire(center,'handover')
            break
        center=add(center,step)
        if io.current!=center:
            value=io.acquire(center,'correction')
        else:
            value=io.last
        io.moves+=1
    if mode=='probe':
        io.stop()
        return
    io.tail_at=io.calls
    search(io,center,value,MODES['ctf' if mode=='warm' else 'ascent'])


class Done(Exception):pass


class Clean:
    """Feature table indexed by the evaluator. The policy never sees absolute positions."""
    def __init__(self,x):
        self.m=len(x)//2
        self.h=self.m-2
        self.u=x[...,0]
        self.pred=None

    def observe(self,p,t,kind):
        m=self.m
        return float(self.u[p[0]+m,p[1]+m,p[2]+m])

    def estimate(self,p):
        m=self.m
        return self.pred[p[0]+m,p[1]+m,p[2]+m]


def lookup(x,model,plus=False):
    """Compile the measured feature function for all valid requests including probes in the margin."""
    m=len(x)
    out=np.full((*x.shape[:3],3),np.nan)
    sl=slice(0,-1) if plus else slice(1,-1)
    args=(x[sl],x[1:] if plus else x[2:],None if plus else x[:-2])
    z=design(*args,model.ids,model.log)
    out[sl]=model.predict(z.reshape(-1,z.shape[-1])).reshape(z.shape[:-1]+(3,))
    return out


class Trial:
    def __init__(self,env,start,limit=50):
        self.env=env
        self.origin=start
        self.limit=limit
        self.current=ZERO
        self.last=0.
        self.calls=self.moves=self.outside=self.probes=self.returns=self.tail_at=0
        self.done=None
        self.track=[]
        self.kinds=[]
        self.best=[]
        self.best_value=-float('inf')
        self.high=start
        self.events=[]

    def acquire(self,pos,kind):
        if self.calls>=self.limit:
            self.done='truncated'
            raise Done
        self.calls+=1
        self.current=pos
        p=add(self.origin,pos)
        self.track.append(p)
        self.kinds.append(kind)
        size=max(abs(p[0]),abs(p[1]),abs(p[2]))
        if size>self.env.m:
            self.best.append(self.high)
            self.done='left_area'
            raise Done
        self.outside+=int(size>self.env.h)
        self.probes+=int(kind in ('positive','negative'))
        self.returns+=int(kind in ('return','handover'))
        self.last=self.env.observe(p,self.calls,kind)
        if self.last>self.best_value:
            self.best_value,self.high=self.last,p
        self.best.append(self.high)
        return self.last

    def estimate(self,center):
        p=add(self.origin,center)
        c=self.env.estimate(p)
        self.events.append((self.calls,p,tuple(c)))
        return c

    def stop(self):
        self.done='success' if self.track[-1]==ZERO else 'wrong_stop'

    def run(self,mode,cap=3,threshold=3):
        try:policy(self,mode,cap,threshold)
        except Done:pass
        assert self.done is not None
        return self

    def physical(self,b):
        return self.track[min(b,self.calls)-1]

    def reserve(self,b):
        # If still active at b-1 spend the last acquisition on the highest observed U01.
        # An already terminated trial is immutable, including termination at b-1.
        return self.track[-1] if self.calls<b else self.best[b-2]

    def row(self):
        end=self.track[-1]
        h=self.env.h
        return dict(z=self.origin[0],x=self.origin[1],y=self.origin[2],initial=dist(self.origin),
                    near=int(max(map(abs,self.origin))<=2),face=int(max(map(abs,self.origin))==h),
                    d20=dist(self.physical(20)),d50=dist(end),
                    best20=dist(self.best[min(20,self.calls)-1]),best50=dist(self.high),
                    paid20=dist(self.reserve(20)),paid50=dist(self.reserve(50)),
                    exact=int(self.done=='success'),landed=int(end==ZERO),status=self.done,
                    steps=self.calls,acquisitions=self.calls-int(self.done=='left_area'),
                    moves=self.moves,probe_frames=self.probes,returns=self.returns,
                    synthetic=self.outside,tail_at=self.tail_at,end_z=end[0],end_x=end[1],end_y=end[2])
