"""Full common targets only. Native EPA columns always refer to the entire prediction stream."""
from reproduction.omsia_stats import (np,D,W,C,FIELDS,FORMAL,read,table,scores,errors,load)
import sys


def strata(a):
    b={'all':a['full']}
    for key,edges in [('position',[.25,.5,1]),('velocity',[.5,1,2]),('distance',[10,20,30]),
                      ('history',range(1,5)),('length',range(1,5)),('length8',range(1,9)),
                      ('queue',range(1,4)),('visibility',range(1,5))]:
        x=a[key]
        for i,lo in enumerate([0]+list(edges)):
            b[key+'_'+str(lo)]=(np.digitize(x,edges)==i)&np.isfinite(x)
        if np.isnan(x).any(): b[key+'_NA']=np.isnan(x)
    b.update(low_score=a['confidence']<.4,fast=a['speed']>=5,slow=a['speed']<1,turn=a['angle']>=30,
             acceleration=a['acceleration']>=2,deceleration=a['acceleration']<=-2,
             missing=a['missing'],unstable=a['unstable'],dense=a['dense']>=3,
             support4=a['support'],id4=a['complete_id']&a['causal'])
    return b


def groups(a):
    err={k:errors(load(a,k),a)[0] for k in FORMAL}
    rows=[]
    for c in C:
        for key,b in strata(a).items():
            m=b&a['full']&(a['cls']==c)
            n=int(m.sum())
            counts={k:len(np.unique(a[k][m])) for k in ('identity','scene','log')}
            for k in FORMAL:
                r=dict(cls=c,group=key,n=n,**counts,sparse=n<100 or counts['log']<5,model=k)
                if n:
                    y=err[k][m]
                    for j,f in enumerate(FIELDS):
                        r[f]=y[:,j].mean()
                        refs=['A0']+([q+k[-1] for q in ('R','C000_','PV110_')] if '_' in k else [])
                        for ref in refs:
                            r[f+'_minus_'+('R' if ref.startswith('R') else ref.split('_')[0])]=(y[:,j]-err[ref][m,j]).mean()
                rows.append(r)
    table('complex_scene_results.csv',rows)


def interventions(a):
    meta=read(W/'intervene.json')
    assert len(meta['names'])==72 and meta['max_replay_error_m']<2e-5
    out=[]
    noise=[]
    for c in C:
        m=a['full']&(a['cls']==c)
        sub={k:a[k][m] for k in ('index','mask','gt')}
        def record(name):
            y=load(sub,name)
            err,k=errors(y,sub)
            z=scores(name)
            return y,err,k,z[c]['epa'],np.mean([z[q]['epa'] for q in C])
        for s in '01':
            refs={k:record(k+'_'+s) for k in ['P100','V010','H001','PVH111']}
            _,re,_,rp,rm=record('R'+s)
            for name in ['H001_'+s]+[n for n in meta['names'] if n.endswith('_'+s)]:
                op=name.split('_')[1] if name.startswith('test_') else 'clean'
                parent=next((v for t,v in [('PVH','PVH111'),('P','P100'),('V','V010')] if op.startswith(t)),'H001')
                y0,e0,k0,p0,u0=refs[parent]
                y,e,k,p,u=record(name)
                d=np.linalg.norm(y-y0,axis=-1)
                r=dict(cls=c,seed=s,op=op,parent=parent,n=len(y),trajectory_m=d.mean(),endpoint_m=d[:,:,-1].mean(),
                       best_fde_switch=(k!=k0).mean(),EPA=p,dEPA=p-p0,EPA_macro=u,dmacro=u-u0,
                       EPA_minus_R=p-rp,macro_minus_R=u-rm,MR_fixed=int((e[:,2]<e0[:,2]).sum()),
                       MR_lost=int((e[:,2]>e0[:,2]).sum()))
                for j,f in enumerate(FIELDS):
                    r.update({f:e[:,j].mean(),'d'+f:(e-e0)[:,j].mean(),f+'_minus_R':(e-re)[:,j].mean()})
                out.append(r)
                if parent=='H001':
                    noise.append(dict(**r,kind=op.rstrip('0123456789'),sigma_m=int(op.lstrip('abcdefghijklmnopqrstuvwxyz'))/100
                        if op.startswith(('iid','drift','bias')) else (0 if op=='clean' else None)))
    table('motion_state_interventions.csv',out)
    table('history_noise_sensitivity.csv',noise)


if __name__=='__main__':
    a=dict(np.load(W/'cohort.npz'))
    if '--tests' not in sys.argv: groups(a)
    if '--groups' not in sys.argv: interventions(a)
