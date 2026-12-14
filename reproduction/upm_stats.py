"""All comparisons use one GT cohort and log-level resampling."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2,spearmanr
from reproduction.eb_pnp_v2_stats import write_csv,scene_interval
from reproduction.gdc_geometry import read
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS,planning_horizons

W=Path('/home/ee615/upm_pnp_v1')
D=Path('docs/research/upm_pnp_v1')
C=('car','pedestrian')
FIELDS=['minADE','minFDE','MR']
FORMAL=['A0','R0','R1']+[k+i for i in '01' for k in 'DFU']
TESTS=['mean','fixed','shuffle','diag','half','double']
ARMS=FORMAL+[k+i for i in '01' for k in TESTS]


def write(name,x):
    (D/name).write_text(json.dumps(x,allow_nan=False,indent=2)+'\n')


def pairs():
    for s in '01':
        for k in ['A0','R','D','F']+TESTS:
            yield 'U'+s,k if k=='A0' else k+s


def calibration(a,err):
    prior=read(D/'prior.json')
    scale=np.array(prior['scale'])
    rows=[]
    quant=[]
    for u in ('U0','U1'):
        residual=a[u+'err']-a[u+'mu']*scale
        for c in C:
            idx=(a['cls']==c)&np.isfinite(residual).all(-1)
            e=residual[idx]
            for kind in ('learned','fixed'):
                L=(a[u+'L'][idx] if kind=='learned' else np.linalg.cholesky(np.array(prior['cov'])[a[u+'cls'][idx]]))
                L=L*scale[None,:,None]
                cov=L@L.transpose(0,2,1)
                z=np.linalg.solve(L,e[...,None])[...,0]
                maha=(z*z).sum(1)
                nll=.5*(maha+4*np.log(2*np.pi))+np.log(np.diagonal(L,axis1=1,axis2=2)).sum(1)
                sd=np.diagonal(cov,axis1=1,axis2=2)**.5
                eig=np.linalg.eigvalsh(cov)
                corr=cov/sd[:,:,None]/sd[:,None,:]
                variance=((sd/scale)**2).sum(1)
                row=dict(arm=u,cls=c,kind=kind,targets=len(e),logs=len(set(a['log'][idx])),
                    NLL=nll.mean(),maha2=maha.mean(),maha_mean=np.sqrt(maha).mean(),
                    eigen_min=eig.min(),eigen_max=eig.max(),condition_p95=np.percentile(eig[:,-1]/eig[:,0],95),
                    mean_position_error=np.linalg.norm(e[:,:2],axis=1).mean(),
                    mean_velocity_error=np.linalg.norm(e[:,2:],axis=1).mean(),
                    rho=spearmanr(variance,((e/scale)**2).sum(1))[0] if np.ptp(variance)>0 else None)
                for j,k in enumerate(('position','velocity')):
                    v=slice(2*j,2*j+2)
                    sd2=(sd[:,v]**2).sum(1)
                    row[k+'_rho']=spearmanr(sd2,(e[:,v]**2).sum(1))[0] if np.ptp(sd2)>0 else None
                for j in range(4):
                    row[f'z{j}_mean']=z[:,j].mean()
                    row[f'z{j}_sd']=z[:,j].std()
                    for p in [5,50,95]: row[f'sd{j}_p{p}']=np.percentile(sd[:,j],p)
                    for k in range(j): row[f'corr{j}{k}']=corr[:,j,k].mean()
                dev=[]
                for p in (50,80,90,95):
                    v=(maha<=chi2.ppf(p/100,4)).mean()
                    row['coverage'+str(p)]=v
                    dev.append(abs(v-p/100))
                row['coverage_mae']=np.mean(dev)
                rows.append(row)
                if kind=='learned':
                    for i,ix in enumerate(np.array_split(variance.argsort(),4)):
                        ids=np.flatnonzero(idx)[ix]
                        quant.append(dict(arm=u,cls=c,quartile=i+1,targets=len(ids),logs=len(set(a['log'][ids])),
                              low=variance[ix].min(),high=variance[ix].max(),**dict(zip(FIELDS,err[u][ids].mean(0)))))
    write_csv(D/'uncertainty_calibration.csv',rows)
    write_csv(D/'uncertainty_quantiles.csv',quant)


def buckets(a,err,historical=False):
    rows=[]
    for c in C:
        for key,edges in dict(A0_minFDE=[1,1.5,2,2.5,4],position=[.25,.5,1,2],velocity=[.5,1,2],
                confidence=[.4,.6,.8],distance=[10,20,30,40],visibility=[1,3],history=[1,2,3],
                speed=[1,5,10],angle=[10,30,60]).items():
            x=err['A0'][:,1] if key=='A0_minFDE' else a[key]
            masks=[(str(lo)+'..'+str(hi),(x>=lo)&(x<hi)) for lo,hi in zip([0]+edges,edges+[np.inf])]
            masks+= [('unknown',~np.isfinite(x))]
            if key in ('position','velocity','distance','speed','angle'):
                val=dict(position=.5,velocity=1,distance=30,speed=5,angle=30)[key]
                masks.append(('>='+str(val),x>=val))
            if key=='history': masks.append(('<2',x<2))
            for label,mask in masks:
                ids=mask&(a['cls']==c)
                row=dict(cls=c,variable=key,bin=label,n=int(ids.sum()),logs=len(set(a['log'][ids])))
                if ids.any():
                    for name in (list(err) if historical else FORMAL):
                        for j,k in enumerate(FIELDS): row[name+'_'+k]=err[name][ids,j].mean()
                    for s in ('' if historical else '01'):
                        for ref in ['D'+s,'F'+s,'R'+s,'A0']:
                            for j,k in enumerate(FIELDS):
                                row['U'+s+'-'+ref+'_'+k]=(err['U'+s][ids,j]-err[ref][ids,j]).mean()
                rows.append(row)
    write_csv(D/('historical_strata.csv' if historical else 'complex_scene_results.csv'),rows)


def epa_boot(counts):
    logs=sorted(counts['A0']['car']['by_log'])
    assert len(logs)==18
    draws=np.random.default_rng(0).integers(18,size=(5000,18))
    ratio={}
    for k,v in counts.items():
        ratio[k]={}
        for c in C:
            parts=v[c]['by_log']
            mat=np.array([[parts[l]['hit']-.5*parts[l]['fp'],parts[l]['gt']] for l in logs])
            assert mat[:,0].sum()/mat[:,1].sum()==v[c]['epa']
            sampled=mat[draws].sum(1)
            ratio[k][c]=sampled[:,0]/sampled[:,1]
        ratio[k]['macro']=(ratio[k]['car']+ratio[k]['pedestrian'])/2
    def est(x,c):
        return counts[x][c]['epa'] if c!='macro' else sum(counts[x][i]['epa'] for i in C)/2
    return {u+'-'+r:{c:dict(delta=est(u,c)-est(r,c),ci95=np.quantile(ratio[u][c]-ratio[r][c],[.025,.975]).tolist())
                     for c in (*C,'macro')} for u,r in pairs()}


def mechanisms(a,counts,err,best):
    rows=[]
    for s in '01':
        u='U'+s
        for name in [u]+[k+s for k in TESTS]:
            for c in C:
                idx=a['cls']==c
                y=a[name][idx].astype(float)
                shift=np.linalg.norm(y-a[u][idx],axis=-1)
                end=y[:,:,-1]
                d=np.linalg.norm(end[:,:,None]-end[:,None],axis=-1)
                keep=np.ones((len(d),6),bool)
                for j in range(1,6):
                    keep[:,j]=((d[:,j,:j]>=1)|~keep[:,:j]).all(1)
                ii,jj=np.triu_indices(6,1)
                native=counts[name][c]
                v=native['events']
                rows.append(dict(arm=name,cls=c,n=len(y),logs=len(set(a['log'][idx])),
                    shift=shift.mean(),end_shift=shift[:,:,-1].mean(),changed=float((shift.max((1,2))>1e-4).mean()),
                    separation=d[:,ii,jj].mean(),p95_separation=np.percentile(d[:,ii,jj].mean(1),95),
                    modes=keep.sum(1).mean(),single=(keep.sum(1)==1).mean(),
                    switch=(best[name][idx]!=best[u][idx]).mean(),**dict(zip(FIELDS,err[name][idx].mean(0))),
                    EPA=native['epa'],new_hits=v.get('01',0) if name!=u else 0,
                    new_misses=v.get('10',0) if name!=u else 0))
    write_csv(D/'mechanism_intervention.csv',rows)


def main(only_pairs=False):
    counts={k:read(W/f'current_{k}.epa.json') for k in ARMS}
    write('native_counts.json',counts)
    epa=epa_boot(counts)
    rows=[]
    for name in ([] if only_pairs else FORMAL):
        raw=read(W/name/'metrics.json')['metrics']
        assert all(raw[k]==v for k,v in counts[name]['metrics'].items())
        row=dict(model=name,**{k:raw[v] for k,v in METRIC_KEYS.items()})
        row['EPA_macro']=(row['car_EPA']+row['pedestrian_EPA'])/2
        row.update(planning_horizons(W/name/'score.log',raw))
        rows.append(row)
    if rows: write_csv(D/'metrics_full_val.csv',rows)
    with np.load(W/'cohort.npz') as f: a=dict(f)
    err={}
    best={}
    for k in ARMS:
        d=np.linalg.norm(a[k]-a['gt'][:,None],axis=-1)
        assert d.shape[1:]==(6,12) and np.isfinite(d).all()
        best[k]=d[:,:,-1].argmin(1)
        err[k]=np.stack((d.mean(2).min(1),d[:,:,-1].min(1),d.max(2).min(1)>2),1)
    calibration(a,err)
    mechanisms(a,counts,err,best)
    buckets(a,err)
    result={}
    for c in C:
        idx=a['cls']==c
        part={'absolute':{k:dict(zip(FIELDS,x[idx].mean(0).tolist())) for k,x in err.items()}}
        for u,r in pairs():
            metrics={}
            for k,d in zip(FIELDS,(err[u][idx]-err[r][idx]).T):
                v=scene_interval(zip(a['log'][idx],d),draws=5000,seed=0)
                v['logs']=v.pop('scenes')
                metrics[k]=dict(**v,improve=float((d<0).mean()),worse=float((d>0).mean()),tie=float((d==0).mean()),
                    median=float(np.median(d)),p90=float(np.percentile(d,90)),p95=float(np.percentile(d,95)))
            part[u+'-'+r]=metrics
        result[c]=part
    write('paired_forecast_results.json',dict(epa=epa,common=result))
    print({k:v['macro']['delta'] for k,v in epa.items()})


if __name__=='__main__': main("--pairs" in sys.argv)
