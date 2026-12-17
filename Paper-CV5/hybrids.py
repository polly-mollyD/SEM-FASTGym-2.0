"""Frozen fold-0 STOP rules, extracted from Plain47-next/verify_stop.py."""
import math
from sem_agent.actions import Action, STOP

def score(values):
    return sum(math.log(max(1.e-8,float(v))) for v in values)

class Confirm:
    """Pair a frozen PPO with one local search at STOP. No hidden location or labels."""
    def __init__(self, base, combined=False):
        self.base = base
        self.combined = combined
        self.probes = []

    def run(self,ep):
        obs=self.base.observer
        obs.reset()
        seen={}
        while not ep.done:
            ob=obs.acquire(ep.image,ep.position)
            values=obs.memory.records[-1].features.values
            seen[tuple(ep.position)]=score(values)
            action=self.base.policy.predict(ob)
            if self.combined:
                # Only legal 1- or 2-unit axis moves. Reserve enough budget to return.
                pos=tuple(ep.position)
                best=max(seen,key=seen.get)
                def cost(x): return sum((abs(a-b)+1)//2 for a,b in zip(x,best))
                free=ep.max_steps-ep.acquisitions
                proposed=tuple(x+u for x,u in zip(pos,action.delta))
                if action.stop or cost(proposed)+1>free:
                    assert cost(pos)<=free
                    self.probes.append(dict(original_frames=ep.acquisitions,changed=best!=pos,forced=not action.stop))
                    for j in range(3):
                        while ep.position[j]!=best[j]:
                            d=max(-2,min(2,best[j]-ep.position[j]))
                            ep.apply(Action(*(d if a==j else 0 for a in range(3))))
                            assert not ep.done
                else:
                    ep.apply(action,values)
                    continue
            elif not action.stop:
                ep.apply(action,values)
                continue
            # At most 6 out-and-back moves plus a last move to the winner.
            pos=tuple(ep.position)
            neighbors=[Action(*(s if j==i else 0 for j in range(3))) for i in range(3) for s in (-1,1)]
            def dest(a):return tuple(v+d for v,d in zip(pos,a.delta))
            missing=[m for m in neighbors if dest(m) not in seen]
            free=ep.max_steps-ep.acquisitions
            if self.combined:
                probe=self.probes[-1]
                probe.update(missing=len(missing),checked=False)
            else:
                probe=dict(original_frames=ep.acquisitions,missing=len(missing),checked=False,changed=False)
                self.probes.append(probe)
            if free>=2*len(missing)+1:
                probe['checked']=True
                for m in missing:
                    ep.apply(m)
                    if ep.done:return
                    seen[tuple(ep.position)]=score(obs.extractor.extract(ep.image).values)
                    ep.apply(Action(*(-d for d in m.delta)))
                    if ep.done:return
                    assert tuple(ep.position)==pos
                win=max(neighbors,key=lambda a:seen[dest(a)])
                if seen[dest(win)]>seen[pos]:
                    ep.apply(win)
                    probe['changed']=True
                    if ep.done:return
            ep.apply(STOP)
