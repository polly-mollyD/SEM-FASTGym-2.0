"""Matched volume-level accuracy, contribution estimates and uncertainty."""
import argparse
import csv
from itertools import permutations
from pathlib import Path
import numpy as np
from .ablation_scores import A,M,P,R,STRATA,CONTROL,group_ids,save,read_json
from .direction_controls import plan


def resampler(cfg):
    return np.random.default_rng(cfg['bootstrap_seed']).multinomial(
        40,np.full(40,1/40),size=cfg['bootstrap'])/40


def intervals(x,w):
    # x is panel x volume. Simultaneous band uses max |bootstrap deviation| in pp.
    mu=x.mean(-1)
    draws=w@x.T
    low,high=np.quantile(draws,[.025,.975],axis=0)
    width=np.quantile(np.max(abs(draws-mu),axis=1),.95)
    return np.stack((mu,low,high,mu-width,mu+width),axis=1)


def attach(rows,key,values,w,sim=False):
    for r,stats in zip(rows,intervals(values,w),strict=True):
        suffixes=['','_lo','_hi','_sim_lo','_sim_hi'] if sim else ['','_lo','_hi']
        r.update({key+s:stats[j] for j,s in enumerate(suffixes)})


def shapley(lookup):
    """Three disjoint families U, T and F. Empty set uses training-majority predictions."""
    out={g:np.zeros(40) for g in 'UTF'}
    for order in permutations('UTF'):
        old=''
        for g in order:
            new=''.join(k for k in 'UTF' if k in old+g)
            out[g]+=(lookup[new]-lookup[old])/6.
            old=new
    np.testing.assert_allclose(sum(out.values()),lookup['UTF']-lookup[''],atol=1e-10)
    return out


class Results:
    def __init__(self,root,scope='all'):
        self.dest=root/('tables' if scope=='all' else 'groups')
        self.cfg=read_json(root/'config.json')
        self.ct=read_json(root/'catalog.json')
        self.w=resampler(self.cfg)
        with np.load(self.dest/'counts.npz') as data:
            self.keys=list(data['panels'])
            self.hits=data['hits']
            self.ns=data['totals']
            self.tp=data['tp']
            self.pos=data['positive']
            self.prior=data['prior']
            self.shuf=data['shuffled_hits']
        self.rates=100.*self.hits/self.ns[None,:,None,None,None,:,:]
        self.acc=self.rates[...,0]
        self.null=self.prior[:,:,:,:,67,0]
        self.u01=self.prior[:,:,:,:,0,0]
        self.full=self.acc[:,:,:,:,self.keys.index('full')]
        # One identical test sample for all panels.
        n=self.ns[None,:,None,None,None,:,0]
        positive=self.pos[None,:,None,None,None,:]
        self.bal=50*(self.tp/positive+(self.hits[...,0]-self.tp)/(n-positive))
        self.sg=scope
        if scope=='all':
            with np.load(self.dest/'diagnostics.npz') as d:
                self.perm=100.*d['permuted']/self.ns[None,:,None,None,None,None,:,0]
                self.controls={k:100.*d[k]/self.ns[None,:,None,None,:,0] for k in CONTROL}

    def standard(self):
        for p,a,r,m in np.ndindex(2,3,4,2):
            yield (p,a,r,m),dict(protocol=P[p],axis=A[a],arm=R[r],model=M[m])

    def panel_tables(self):
        ct=self.ct
        groups=list(ct['groups'])
        result=[]
        macro=[]
        shap=[]
        shapvol=[]
        for ix,meta in self.standard():
            p,a,r,m=ix
            x=self.acc[ix]
            folds=group_ids(self.cfg,p)
            rows=[dict(**meta,panel=k,group_number=ct['main'].index(k)+1 if k in ct['main'] else 0,
                       scalars=len(ct['sets'][k]),starts=self.ns[a,:,0].sum()) for k in groups]
            scores=x[:len(groups)]
            attach(rows,'accuracy',scores,self.w)
            attach(rows,'gain_vs_single',scores-self.acc[p,a,0,m,:len(groups)],self.w)
            attach(rows,'vs_full',scores-self.full[ix],self.w,True)
            attach(rows,'vs_u01_21',scores-self.u01[ix],self.w,True)
            attach(rows,'vs_u01_same',scores-x[self.keys.index('U01')],self.w)
            attach(rows,'vs_majority',scores-self.null[ix],self.w)
            attach(rows,'balanced',self.bal[ix][:len(groups)],self.w)
            for i,row in enumerate(rows):
                v=scores[i]
                row.update(shuffled=np.mean(100.*self.shuf[ix][i]/self.ns[a,:,0]),
                           majority=self.null[ix].mean(),u01_21=self.u01[ix].mean(),
                           v25_31=v[24:31].mean(),worst_volume=v.min(),
                           worst_id=f'vol_{v.argmin()+1:02}',sd=v.std(ddof=1),
                           vs_full_positive_folds=sum((v[t]-self.full[ix][t]).mean()>0 for t in folds),
                           vs_u01_positive_folds=sum((v[t]-self.u01[ix][t]).mean()>0 for t in folds))
                for j,label in enumerate(STRATA[1:],1):
                    row[label]=np.mean(self.rates[ix][i,:,j])
            result.extend(rows)
            lookup={k:x[self.keys.index(k)] for k in ['U','T','F','UT','UF','TF']}
            lookup.update({'':self.null[ix],'UTF':self.full[ix]})
            phi=shapley(lookup)
            shp=[dict(**meta,family=g,full_minus_majority=(self.full[ix]-self.null[ix]).mean()) for g in phi]
            attach(shp,'contribution',np.array(list(phi.values())),self.w)
            shap.extend(shp)
            for v in range(40):
                shapvol.append(dict(**meta,volume=f'vol_{v+1:02}',**{g:phi[g][v] for g in phi},
                                    full=self.full[ix][v],majority=self.null[ix][v]))
            if a==0:
                v=self.acc[p,:,r,m,:len(groups)].mean(0)
                data=[dict(protocol=P[p],arm=R[r],model=M[m],panel=g,
                           scalars=len(ct['groups'][g])) for g in groups]
                attach(data,'axis_macro',v,self.w)
                attach(data,'vs_full',v-self.full[p,:,r,m].mean(0),self.w,True)
                macro.extend(data)
        save(self.dest/'groups.csv',result)
        save(self.dest/'axis_macro.csv',macro)
        save(self.dest/'shapley_UTF.csv',shap)
        save(self.dest/'shapley_by_volume.csv',shapvol)

    def detailed(self):
        with (self.dest/'by_volume.csv').open('w',newline='') as vfile, (self.dest/'by_fold.csv').open('w',newline='') as ffile:
            vout,fout=csv.writer(vfile),csv.writer(ffile)
            common=['protocol','axis','arm','model','panel','fold']
            vout.writerow(common+['volume','starts','positive','tp','correct','accuracy','balanced',
                                  'vs_full','vs_u01_21','majority','near','far','face','interior','shuffled'])
            fout.writerow(common+['volumes','starts','accuracy','balanced','vs_full','vs_u01_21','majority'])
            for ix,meta in self.standard():
                p,a,r,m=ix
                for f,group in enumerate(group_ids(self.cfg,p)):
                    for j,k in enumerate(self.keys):
                        header=[*meta.values(),k,f]
                        x=self.acc[ix][j]
                        diff=x-self.full[ix]
                        u=x-self.u01[ix]
                        fout.writerow(header+[len(group),self.ns[a,group,0].sum(),x[group].mean(),
                                              self.bal[ix][j,group].mean(),diff[group].mean(),
                                              u[group].mean(),self.null[ix][group].mean()])
                        for i in group:
                            hits=self.shuf[ix][j,i]
                            vout.writerow(header+[f'vol_{i+1:02}',self.ns[a,i,0],self.pos[a,i],self.tp[ix][j,i],
                                                  self.hits[ix][j,i,0],x[i],self.bal[ix][j,i],diff[i],u[i],
                                                  self.null[ix][i],*self.rates[ix][j,i,1:],
                                                  '' if hits<0 else hits*100/self.ns[a,i,0]])

    def controls_table(self):
        out=[]
        for kind,mat in self.controls.items():
            for p,a,r in np.ndindex(2,3,4):
                if kind!='legacy' and r!=1:
                    continue
                names=plan(self.ct,kind)[0]
                x=mat[p,a,r]
                rows=[dict(protocol=P[p],axis=A[a],arm=R[r],model='ExtraTrees',setting=kind,panel=k)
                      for k in names]
                attach(rows,'accuracy',x,self.w)
                attach(rows,'vs_u01_same',x-x[names.index('U01')],self.w)
                attach(rows,'vs_default',x-self.acc[p,a,r,0,[self.keys.index(k) for k in names]],self.w)
                for i,row in enumerate(rows):
                    row['v25_31']=x[i,24:31].mean()
                out.extend(rows)
        save(self.dest/'tree_controls.csv',out)

    def contributions(self):
        ct=self.ct
        names=ct['names']
        remove=list(ct['remove'])
        idx=[self.keys.index('minus_'+k) for k in remove]
        add=[self.keys.index('plus_'+k) for k in names[1:]]
        legacy=plan(ct,'legacy')[0]
        score=[]
        gain=[]
        for ix,meta in self.standard():
            p,a,r,m=ix
            folds=group_ids(self.cfg,p)
            x=self.acc[ix]
            full=self.full[ix]
            drop=full-x[idx]
            shuffled=full-self.perm[ix]
            perm=shuffled.mean(axis=1)
            rows=[dict(**meta,feature=k,kind='scalar' if k in names else 'group',
                       removed_count=len(ct['remove'][k]),full=full.mean(),
                       without=x[idx[i]].mean(),standalone=self.prior[ix][i,0].mean() if i<66
                       else x[self.keys.index(k)].mean()) for i,k in enumerate(remove)]
            attach(rows,'drop',drop,self.w,True)
            attach(rows,'permutation',perm,self.w,True)
            attach(rows,'balanced_drop',self.bal[ix][self.keys.index('full')]-self.bal[ix][idx],self.w)
            for i,row in enumerate(rows):
                row.update(perm_repeat_sd=shuffled[i].mean(-1).std(ddof=1),
                           drop_positive_folds=sum(drop[i,t].mean()>0 for t in folds),
                           perm_positive_folds=sum(perm[i,t].mean()>0 for t in folds),
                           drop_v25_31=drop[i,24:31].mean(),perm_v25_31=perm[i,24:31].mean(),
                           drop_min_fold=min(drop[i,t].mean() for t in folds),
                           drop_max_fold=max(drop[i,t].mean() for t in folds))
            score.extend(rows)
            base=self.u01[ix]
            aug=(self.controls['legacy'][p,a,r,[legacy.index('plus_'+k) for k in names[1:]]]
                 if m==0 else x[add])
            rows=[dict(**meta,feature=k,u01=base.mean(),together=aug[i].mean(),
                       standalone=self.prior[ix][i+1,0].mean(),
                       u01_default=x[0].mean(),together_default=x[add[i]].mean())
                  for i,k in enumerate(names[1:])]
            attach(rows,'add_gain',aug-base,self.w,True)
            attach(rows,'add_default',x[add]-x[0],self.w,True)
            for i,row in enumerate(rows):
                row.update(positive_folds=sum((aug[i,t]-base[t]).mean()>0 for t in folds),
                           v25_31=(aug[i,24:31]-base[24:31]).mean())
            gain.extend(rows)
        save(self.dest/'importance.csv',score)
        save(self.dest/'add_to_U01.csv',gain)

    def breakdown(self):
        keys=list(self.ct['remove'])
        minus=[self.keys.index('minus_'+k) for k in keys]
        with (self.dest/'importance_by_volume.csv').open('w',newline='') as file:
            table=csv.writer(file)
            table.writerow(['protocol','axis','arm','model','feature','volume','drop','permutation',
                            'perm_0','perm_1','perm_2','perm_3','perm_4'])
            for ix,meta in self.standard():
                delta=self.full[ix]-self.perm[ix]
                drop=self.full[ix]-self.acc[ix][minus]
                for i,k in enumerate(keys):
                    for j in range(40):
                        table.writerow([*meta.values(),k,f'vol_{j+1:02}',drop[i,j],
                                        delta[i,:,j].mean(),*delta[i,:,j]])

    def report(self):
        self.panel_tables()
        if self.sg=='all':
            self.controls_table()
            self.contributions()
            self.breakdown()
        self.detailed()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--scope',choices=['groups','all'],default='all')
    args=cli.parse_args()
    Results(args.run,args.scope).report()
