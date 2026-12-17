"""Experimental rule fixed after inspecting the 512 primary cases. No per-volume conditions."""
from sem_agent.actions import Action, STOP
from hybrids import score

class Reserve:
    """Check at a voluntary STOP. Return to the best measured frame only on budget pressure."""
    def __init__(self, base):
        self.base = base

    def run(self, ep):
        obs = self.base.observer
        obs.reset()
        seen = {}
        while not ep.done:
            ob = obs.acquire(ep.image, ep.position)
            values = obs.memory.records[-1].features.values
            pos = tuple(ep.position)
            seen[pos] = score(values)
            action = self.base.policy.predict(ob)
            if action.stop:
                break
            best = max(seen, key=seen.get)
            nxt = tuple(x+d for x,d in zip(pos,action.delta))
            need = sum((abs(x-y)+1)//2 for x,y in zip(nxt,best))
            if 1+need <= ep.max_steps-ep.acquisitions:
                ep.apply(action,values)
                continue
            for j in range(3):
                while ep.position[j]!=best[j]:
                    d = max(-2,min(2,best[j]-ep.position[j]))
                    ep.apply(Action(*(d if i==j else 0 for i in range(3))))
                    if ep.done:
                        return
            break
        if ep.done:
            return
        pos=tuple(ep.position)
        neighbors=[Action(*(s if j==i else 0 for j in range(3))) for i in range(3) for s in (-1,1)]
        def dest(a):
            return tuple(x+d for x,d in zip(pos,a.delta))
        missing=[a for a in neighbors if dest(a) not in seen]
        if ep.max_steps-ep.acquisitions >= 2*len(missing)+1:
            for a in missing:
                ep.apply(a)
                if ep.done:
                    return
                seen[tuple(ep.position)]=score(obs.extractor.extract(ep.image).values)
                ep.apply(Action(*(-d for d in a.delta)))
                if ep.done:
                    return
            win=max(neighbors,key=lambda a:seen[dest(a)])
            if seen[dest(win)]>seen[pos]:
                ep.apply(win)
                if ep.done:
                    return
        ep.apply(STOP)
