"""Windows. From project root: .venv/Scripts/python.exe -B -u <path>/run_cv.py run --seed 0 --jobs 4"""
import argparse,zipfile
from setup_paper import *
from summary import audit, report

def source_id():
    files=[*Path('sem_fastgym').rglob('*.py'),*Path('sem_agent').glob('*.py'),
           *[Path('scripts')/f for f in ('train_agent.py','afas_rl_v2.py','export_deployment_bundle.py',
                'build_feature_tables.py','build_oob_tables.py','precompute_interpolation_tables.py')]]
    return dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       code_sha256=hashlib.sha256(''.join(sha(f) for f in sorted(files)).encode()).hexdigest(),
       dataset_manifest_sha256=sha(DATA/'volumes.csv'),split_sha256=sha(PLAN),paper_sha256=sha(PAPER),
       reserve_sha256=sha(KIT/'reserve.py'),hybrids_sha256=sha(KIT/'hybrids.py'),python=sys.version)

def counters(path):
    with zipfile.ZipFile(path) as z:
        data=json.loads(z.read('data'))
    return dict(actual_timesteps=data['num_timesteps'],n_updates=data['_n_updates'])

def train(attempt,i,seed):
    import torch
    from scripts import train_agent
    torch.set_num_threads(1)
    attempt.mkdir()
    cfg=config(i,seed,attempt)
    cfg.save(attempt/'config.json')
    t=dict(run_id=str(uuid.uuid4()),owner=os.environ.get('USERNAME','NirmPC'),fold=i,seed=seed,
        hypothesis='Frozen Paper + Reserve reaches >=461/512 per fold on held-out val17 at the periodic 1.3M checkpoint.',
        started=now(),status='Training',target_timesteps=TARGET,actual_timesteps=0,primary=None,
        provenance=source_id(),config=cfg.to_dict())
    save(attempt/'tracker.json',t)
    before=time.perf_counter()
    try:
        rc=train_agent.main(['--config',str(attempt/'config.json'),'--keep-checkpoints','--verbose','1'])
        require(rc==0,'Training failed')
        run=attempt/'train'
        t.update(counters(run/'model.zip'))
        require(t['actual_timesteps']==((TARGET+1023)//1024)*1024,'Incomplete training')
        require(counters(run/WEIGHTS)['actual_timesteps']==TARGET,'Checkpoint mismatch')
        t.update(status='Completed',model_sha256=sha(run/WEIGHTS))
    except BaseException as e:
        t.update(status='Cancelled' if isinstance(e,KeyboardInterrupt) else 'Failed',error=str(e)[:500],
                 actual_timesteps=None,last_logged_step=last_step(attempt))
        raise
    finally:
        t.update(finished=now(),training_seconds=time.perf_counter()-before)
        save(attempt/'tracker.json',t)

def last_step(attempt):
    p=attempt/'train/train_episodes.csv'
    if not p.exists():return 0
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-2048))
        for line in reversed(f.read().splitlines()):
            n=line.partition(b',')[0]
            if n.isdigit() and int(n)<=TARGET+1024:return int(n)
    return 0

def previous(folder):
    for p in sorted(folder.glob('attempt_*/tracker.json'),reverse=True):
        if read(p)['status']=='Completed':return p.parent
    return None

def worker(root,i,seed):
    folder=root/f'fold{i}'
    with lock(folder):
        if (folder/'done.json').exists():return
        from paper_eval import validate_weights,evaluate
        check()
        attempt=previous(folder)
        if attempt is None:
            attempt=folder/('attempt_'+stamp())
            train(attempt,i,seed)
        t=read(attempt/'tracker.json')
        require(t['provenance']==source_id(),'Source differs from training')
        require(t['model_sha256']==sha(attempt/'train'/WEIGHTS),'Checkpoint has changed')
        dest=attempt/('validation_'+stamp())
        dest.mkdir()
        source=dict(fold=i,seed=seed,run_id=t['run_id'],model_sha256=t['model_sha256'],transitions=TARGET,
          reserve_sha256=sha(KIT/'reserve.py'),hybrids_sha256=sha(KIT/'hybrids.py'),adapter_sha256=sha(KIT/'paper_eval.py'),
          protocol=dict(split='val',seed=17,deterministic=True,starts_per_volume=64,max_steps=50,open_world_margin=2),
          checkpoint=str(WEIGHTS),backend='Stable-Baselines3 CPU deterministic, release ObservationBuilder')
        save(dest/'source.json',source)
        base=validate_weights(attempt,i,seed)
        evaluate(base,fold(i)['val'],dest)
        audit(dest,i,seed)
        save(folder/'done.json',dict(validation=dest.relative_to(folder).as_posix(),**source))

def status(root):
    print(time.strftime('%H:%M:%S'),f"beam tables {len(list(OOB.glob('vol_*.npz')))}/40",end=' | ')
    states=[]
    for i in FOLDS:
        folder=root/f'fold{i}'
        tracks=sorted(folder.glob('attempt_*/tracker.json'))
        state='pending'
        try:
            if (folder/'done.json').exists():state='done'
            elif tracks:
                p=tracks[-1];t=read(p)
                state=t['status']
                if state=='Training':
                    n=last_step(p.parent)
                    state=f'{n:,} ({100*n/TARGET:.1f}%)'
                if state=='Completed':
                    vs=sorted(p.parent.glob('validation_*'))
                    m=sum((vs[-1]/f'{name}.json').exists() for name in MODES) if vs else 0
                    state=f'eval {m}/4'
            if not (folder/'done.json').exists():
                failures=sorted(folder.glob('failed_*'))
                logs=sorted(folder.glob('console_*.log'))
                if failures and logs and read(failures[-1])['log']==logs[-1].name:state='failed (see log)'
        except (ValueError,OSError):state='updating'
        states.append(f'f{i} {state}')
    print(' | '.join(states),flush=True)

def launch(root,seed,jobs,prep_jobs):
    with lock(root):
        todo=[i for i in FOLDS if not (root/f'fold{i}/done.json').exists()]
        if todo:
            from paper_eval import Actor
            prepare(prep_jobs)
        active={};errors=[]
        try:
            while todo or active:
                while todo and len(active)<jobs:
                    i=todo.pop(0)
                    d=root/f'fold{i}';d.mkdir(exist_ok=True)
                    log=d/('console_'+stamp()+'.log')
                    print(f'Fold {i} -> {log}',flush=True)
                    with log.open('xb') as f:
                        proc=subprocess.Popen([sys.executable,'-B','-u',str(KIT/'run_cv.py'),'worker',
                            '--seed',str(seed),'--fold',str(i)],stdout=f,stderr=subprocess.STDOUT)
                    active[i]=(proc,log)
                status(root)
                for _ in range(30):
                    if any(p.poll() is not None for p,_ in active.values()):break
                    time.sleep(1)
                for i,(p,log) in list(active.items()):
                    if p.poll() is None:continue
                    del active[i]
                    if p.returncode!=0 or not (root/f'fold{i}/done.json').is_file():
                        errors.append(i)
                        save(log.parent/('failed_'+stamp()+'.json'),dict(code=p.returncode,log=log.name))
                        print('FAIL',i,log,flush=True)
                        print(log.read_text(encoding='utf-8',errors='replace')[-1000:],flush=True)
        except BaseException:
            for proc,_ in active.values():
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.terminate();proc.wait()
            raise
        report(root,seed)
        if errors:raise SystemExit(f'Failed folds {errors}, see console logs.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','prepare','status','report','worker','check'])
    parser.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--jobs',type=int,choices=[1,2,3,4],default=4)
    parser.add_argument('--prep-jobs',type=int,choices=range(1,13),default=8)
    parser.add_argument('--fold',type=int,choices=FOLDS)
    args=parser.parse_args()
    root=Path('outputs')/f'paper_cv5_s{args.seed}'
    require(Path('scripts/train_agent.py').exists(),'Start in SEM-FASTGym root')
    if args.action=='run':launch(root,args.seed,args.jobs,args.prep_jobs)
    elif args.action=='prepare':prepare(args.prep_jobs)
    elif args.action=='worker':
        require(args.fold in FOLDS,'Missing fold')
        worker(root,args.fold,args.seed)
    elif args.action=='status':status(root)
    elif args.action=='report':report(root,args.seed)
    elif args.action=='check':
        check()
        from paper_eval import Actor
        audit_real()
        for i in FOLDS:
            cfg=config(i,args.seed,root/f'fold{i}/example')
            print('Fold',i,cfg.val_grids,'seed',cfg.seed)
        status(root)
        print('Configuration checks passed. run will prepare any missing tables before training.')

if __name__=='__main__':main()
