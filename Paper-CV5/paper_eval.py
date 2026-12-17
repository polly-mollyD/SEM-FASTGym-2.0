"""Frozen controllers in the official raw-frame simulator. Direct SB3 checkpoint inference."""
from setup_paper import *
from types import SimpleNamespace as NS
import numpy as np
import cv2
from scripts import afas_rl_v2 as afas
from scripts.export_deployment_bundle import build_meta
from sem_fastgym import evaluate_controller
from sem_fastgym.agent import algorithms,artifacts
from sem_agent.actions import ActionTable
from sem_agent.controllers import Episode
from hybrids import Confirm
from reserve import Reserve
cv2.setNumThreads(1)

class Actor(afas.RLPolicy):
    """Use native PPO weights, reusing the release's pixel processing and observation builder."""
    def __init__(self,meta,model):
        self.meta=meta
        self.model=model
        self.stop_action=int(meta['stop_action'])
        self.moves={int(k):(v[0],int(v[1])) for k,v in meta['moves'].items()}
        self.image_hw=tuple(meta['expected_image_shape'])
        self.polar=dict(meta['polar'])
        self.polar['band_edges']=tuple(self.polar['band_edges'])
    def act(self,obs):
        return int(self.model.predict(obs,deterministic=True)[0].item())

class Paper:
    """Expose the release's observation builder and a deterministic PPO policy to Confirm."""
    def __init__(self,actor):
        self.actor=actor
        self.table=ActionTable(mode='axis',limit=2)
        require(self.actor.stop_action==0 and set(self.actor.moves)==set(range(1,13)), 'Expected full13')
        for idx,(axis,n) in self.actor.moves.items():
            require(self.table.decode(idx).delta==tuple(n if a==axis else 0 for a in 'ZXY'),'Action mismatch')
        self.observer=self.policy=self.extractor=self.memory=self
        self.cache={}
    def reset(self):
        self.builder=afas.ObservationBuilder(self.actor.meta)
        self.prev=(0,0,0)
        self.records=[]
    def extract(self,image):
        roi=afas.prepare_roi(image,self.actor.image_hw)
        # Cache only identical pixels. Every motion still goes through Episode.apply.
        key=hashlib.sha256(roi).digest()
        if key not in self.cache:
            self.cache[key]=tuple(float(x) for x in self.actor.features(roi))
        return NS(values=self.cache[key])
    def acquire(self,image,position):
        f=self.extract(image)
        self.records.append(NS(features=f))
        delta=tuple(a-b for a,b in zip(position,self.prev))
        self.prev=tuple(position)
        return self.builder.build(f.values,step_delta=delta)
    def predict(self,obs):
        return self.table.decode(self.actor.act(obs))
    def run(self,ep):
        self.reset()
        while not ep.done:
            action=self.predict(self.acquire(ep.image,ep.position))
            ep.apply(action,self.records[-1].features.values)


def restore(run,path,steps):
    import torch
    torch.set_num_threads(1)
    loaded=artifacts.load_run(run)
    meta=build_meta(loaded,NS(model='checkpoint',model_id=path.stem,z_step_dac=40,stig_step_dac=60))
    model=algorithms.load_model('ppo',str(path),device='cpu')
    require(model.num_timesteps==steps and model.observation_space.shape==(47,) and model.action_space.n==13,'Wrong checkpoint')
    require(model.seed==loaded.config.seed,'Training seed mismatch')
    require(meta['feature_names']==['steer_lmin_s2','polar_total'] and meta['expected_image_shape']==[388,388],'Bad features')
    return Paper(Actor(meta,model)),loaded

def validate_weights(attempt,i,seed):
    run=attempt/'train'
    path=run/WEIGHTS
    base,loaded=restore(run,path,TARGET)
    cfg=config(i,seed,attempt)
    require(loaded.config.to_dict()==cfg.to_dict(),'Wrong training config')
    require(loaded.split_info['train']==fold(i)['train'] and loaded.split_info['val']==fold(i)['val']
            and not loaded.split_info['test'],'Wrong train/validation split')
    from scripts.train_agent import _build_factory
    norm=_build_factory(cfg).normalizer
    np.testing.assert_allclose(loaded.normalizer.mean,norm.mean,rtol=1e-10)
    np.testing.assert_allclose(loaded.normalizer.std,norm.std,rtol=1e-10)
    return base

def evaluate(base,vols,out,n=64):
    controllers=dict(base=base,check=Confirm(base),combined=Confirm(base,combined=True),reserve=Reserve(base))
    scenarios=None
    for name,ctrl in controllers.items():
        paths=[]
        start=time.perf_counter()
        def drive(sim):
            ep=Episode(sim,trace=True)
            count=len(getattr(ctrl,'probes',[]))
            ctrl.run(ep)
            probes=getattr(ctrl,'probes',[])
            require(ep.done and 1<=ep.acquisitions<=50 and len(ep.trace)==ep.acquisitions,'Invalid frame count')
            paths.append(dict(frames=ep.acquisitions,positions=[x['position'] for x in ep.trace],
                probe=probes[-1] if len(probes)>count else None))
            return sim.result
        result=evaluate_controller(drive,DATA,volumes=vols,max_steps=50,open_world_margin=2,
                                   max_starts_per_volume=n,seed=17,save_csv=out/f'{name}.csv')
        rows=result['episodes']
        starts=[[e['volume_id'],list(e['start_offset'])] for e in rows]
        require(len(rows)==len(paths)==n*len(vols),'Incomplete eval')
        require(scenarios is None or starts==scenarios,'Unmatched scenarios')
        if scenarios is None:
            save(out/'scenarios.json',starts)
            scenarios=starts
        # The controller has already finished. Only now attach the hidden coordinates for diagnostics.
        for e,p in zip(rows,paths):
            e['acquisitions']=p['frames']
            distances=[sum(abs(a+b) for a,b in zip(e['start_offset'],x)) for x in p['positions']]
            e['min_distance']=min(distances)
            if e['success']: require(distances[-1]==0,'Wrong successful STOP')
        result['wall_seconds']=time.perf_counter()-start
        save(out/f'{name}_paths.json',paths)
        save(out/f'{name}.json',result)
        print(name,sum(e['success'] for e in rows),len(rows),flush=True)
