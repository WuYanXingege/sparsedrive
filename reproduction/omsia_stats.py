"""Paired log weights reused for every arm, interaction, attribution and leave-one-out."""
import csv,sys,json,itertools
from pathlib import Path
import numpy as np

D=Path('docs/research/oracle_motion_state_v1')
W=Path('/home/ee615/oracle_motion_state_v1')
ARMS=('C000','H001','V010','VH011','P100','PH101','PV110','PVH111')
EXTRA=('assoc','loc','dynamic')
C=('car','pedestrian')
FIELDS=('minADE','minFDE','MR')
PAIR=[(5,0),(3,0),(4,0),(2,0),(1,0),(6,0),(7,0),(5,4),(3,2),(7,6),(7,5),(7,3)]
FORMAL=['A0','R0','R1']+[k+'_'+s for s in '01' for k in ARMS]


def read(p): return json.loads(p.read_text())
def write(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    with (D/p).open('w') as fd:
        w=csv.DictWriter(fd,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def scores(name): return read(W/(name+'.score.json'))


def errors(y,a):
    mask=a['mask']
    length=mask.sum(1)
    last=11-mask[:,::-1].argmax(1)
    dist=np.linalg.norm(y-a['gt'][:,None],axis=-1)*mask[:,None]
    f=dist[np.arange(len(y)),:,last]
    err=np.stack([dist.mean(2).min(1)*12/length.clip(min=1),f.min(1),dist.max(2).min(1)>2],1)
    err[length==0]=np.nan
    return err,f.argmin(1)


def load(a,k):
    return np.load(W/(k+'.npy'),mmap_mode='r')[a['index']]


def summary(values,logs):
    point=values[0]
    draw=values[1:5001]
    loo=values[5001:5019]
    zero=values[5019:]
    extreme=np.nanargmax(abs(loo-point))
    return dict(delta=float(point),lo=float(np.nanpercentile(draw,2.5)),hi=float(np.nanpercentile(draw,97.5)),
        logs=int(np.isfinite(zero).sum()),positive=int((zero>0).sum()),negative=int((zero<0).sum()),
        loo_min=float(np.nanmin(loo)),loo_max=float(np.nanmax(loo)),most_influential=logs[extreme],
        max_loo_change=float(abs(loo[extreme]-point)))


def matrices(a,models,err):
    logs,ix=np.unique(a['log'],return_inverse=True)
    assert len(logs)==18
    draws=np.random.default_rng(0).multinomial(18,[1/18]*18,size=5000)
    w=np.vstack([np.ones(18),draws,1-np.eye(18),np.eye(18)])
    vals={}
    for k in models:
        z=scores(k)
        v={}
        for c in C:
            parts=z[c]['by_log']
            den=w@np.array([parts[l]['gt'] for l in logs])
            v[c+'_EPA']=(w@np.array([parts[l]['hit']-.5*parts[l]['fp'] for l in logs]))/den
            assert abs(v[c+'_EPA'][0]-z[c]['epa'])<1e-12
            for role,mask in supports(a,c).items():
                cnt=w@np.bincount(ix[mask],minlength=18)
                for j,f in enumerate(FIELDS):
                    total=w@np.bincount(ix[mask],weights=err[k][mask,j],minlength=18)
                    v[role+'_'+c+'_'+f]=np.divide(total,cnt,out=np.full(len(w),np.nan),where=cnt>0)
        v['EPA_macro']=(v['car_EPA']+v['pedestrian_EPA'])/2
        vals[k]=v
    return vals,logs


def supports(a,c):
    match=a['cls']==c
    full=match&a['full']
    valid=match&a['mask'].any(1)
    return dict(full=full,partial=valid&~full,all_valid=valid,support4=full&a['support'],
                same_mask=full&a['aligned']&a['causal'],id4=full&a['complete_id']&a['causal'])


def report(extra=False):
    a=dict(np.load(W/'cohort.npz'))
    models=FORMAL+([k+'_'+s for s in '01' for k in EXTRA] if extra else [])
    err={k:errors(load(a,k),a)[0] for k in models}
    vals,logs=matrices(a,models,err)
    rows=[]
    counts=[]
    for k in models:
        z=scores(k)
        row=dict(model=k,**z['metrics'],EPA_macro=vals[k]['EPA_macro'][0])
        row.update({n:float(x[0]) for n,x in vals[k].items() if n.startswith('full_')})
        rows.append(row)
        for c in C:
            for l,v in z[c]['by_log'].items():
                counts.append(dict(model=k,cls=c,log=l,**v))
    table('metrics_full_val.csv',rows)
    table('native_log_counts.csv',counts)
    write(D/'bottleneck.json',{k:{c:{n:v for n,v in scores(k)[c].items() if n!='by_log'} for c in C} for k in models})
    effects=[]
    shap=[]
    paired={}
    for s in '01':
        names=[k+'_'+s for k in ARMS]
        comparisons=[(names[j],names[i]) for j,i in PAIR]+[(k,r) for k in names for r in ('R'+s,'A0')]
        if extra:
            comparisons.extend((k+'_'+s,ref+'_'+s) for k,ref in [('assoc','C000'),('loc','C000'),('H001','loc'),
                ('H001','assoc'),('dynamic','PV110'),('dynamic','PVH111'),('loc','assoc')])
        for left,right in comparisons:
            key=left+'-'+right
            paired[key]={}
            for metric,y in vals[left].items():
                r=summary(y-vals[right][metric],logs)
                r.update(left=float(y[0]),right=float(vals[right][metric][0]))
                if metric not in ('car_EPA','pedestrian_EPA','EPA_macro'):
                    group,c,f=metric.rsplit('_',2)
                    mask=supports(a,c)[group]
                    d=err[left][mask,FIELDS.index(f)]-err[right][mask,FIELDS.index(f)]
                    r.update(n=len(d),median=float(np.median(d)),improved=float((d<0).mean()),worse=float((d>0).mean()))
                paired[key][metric]=r
                effects.append(dict(seed=s,contrast=key,metric=metric,**r))
        for metric in vals[names[0]]:
            if not metric.startswith('full_') and 'EPA' not in metric: continue
            sign=1 if 'EPA' in metric else -1
            value=[sign*vals[k][metric] for k in names]
            phi={p:np.zeros_like(value[0]) for p in 'PVH'}
            for perm in itertools.permutations([('P',4),('V',2),('H',1)]):
                subset=0
                for key,bit in perm:
                    phi[key]+=(value[subset|bit]-value[subset])/6
                    subset|=bit
            np.testing.assert_allclose(sum(phi.values()),value[7]-value[0],atol=1e-12)
            for bits in (6,5,3,7):
                label='I_'+''.join(k for k,i in zip('PVH',(4,2,1)) if bits&i)
                phi[label]=sum((-1)**((bits^i).bit_count())*value[i] for i in range(8) if i&bits==i)
            for key,x in phi.items():
                shap.append(dict(seed=s,metric=metric,factor=key,**summary(x,logs)))
    table('factorial_effects.csv',effects)
    table('shapley_contributions.csv',shap)
    write(D/'paired_forecast_results.json',paired)
    decision={}
    for j,i,threshold in [(1,0,.002),(7,6,.001),(4,0,.002),(2,0,.002),(6,0,.002),(7,0,.005),(7,-1,.003)]:
        tag=ARMS[j]+'-'+(ARMS[i] if i>=0 else 'R')
        obs=[paired[ARMS[j]+'_'+s+'-'+(ARMS[i]+'_'+s if i>=0 else 'R'+s)] for s in '01']
        macro=[r['EPA_macro']['delta'] for r in obs]
        gate=.02 if (j,i) in [(1,0),(7,6)] else .03
        good=[c for c in C if all(x['full_'+c+'_minFDE']['hi']<0 for x in obs)
              and np.mean([x['full_'+c+'_minFDE']['delta'] for x in obs])<=-gate]
        decision[tag]=dict(deltas=macro,mean=float(np.mean(macro)),epa=bool(min(macro)>0 and np.mean(macro)>=threshold),fde=good)
    decision['trigger']=any(decision[k]['epa'] or bool(decision[k]['fde']) for k in ('H001-C000','PVH111-PV110'))
    write(D/'screen.json',decision)
    print(decision,flush=True)


if __name__=='__main__': report('--extra' in sys.argv)
