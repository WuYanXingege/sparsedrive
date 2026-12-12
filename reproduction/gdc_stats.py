"""Fixed-weight counterfactuals and independent direct paired contrasts."""
import numpy as np
from reproduction.gdc_geometry import WORK,CLASSES,errors,summary,interval


def load(name,split):
    with np.load(WORK/f'{name}_{split}.npz') as f:
        return dict(f)


def absolute(a):
    return (a['center']+a['dp'])[:,None,None]+a['motion']+a['dd']-a['gt'][:,None]


def subset(a,idx):
    return {k:v[idx] for k,v in a.items() if k!='eligible'}


def mean_norm(x):
    return np.linalg.norm(x,axis=-1).mean()


def origin(a):
    dp=a['dp']
    target=-a['center']
    norm=lambda x:np.linalg.norm(x,axis=-1)
    scale=norm(dp)*norm(target)
    sel=scale>1e-12
    cosine=(dp[sel]*target[sel]).sum(-1)/scale[sel]
    def metrics(e):
        return dict(coordinate_mae_m=np.abs(e).mean(),coordinate_rmse_m=np.sqrt((e**2).mean()),
            mean_l2_m=mean_norm(e),axis_mae_m=np.abs(e).mean(0).tolist())
    return dict(zero=metrics(-target),corrected=metrics(dp-target),
        mean_dp_l2_m=mean_norm(dp),mean_cosine=cosine.mean() if len(cosine) else None,
        cosine_defined_count=int(sel.sum()),positive_dot_fraction=(cosine>0).mean() if len(cosine) else None,
        xy_pearson=[float(np.corrcoef(x,y)[0,1]) if np.std(x)*np.std(y)>0 else None
                    for x,y in zip(dp.T,target.T)],
        delta_l2_m=interval(a['log'],norm(dp-target)-norm(target)))


def mechanism(a,c):
    a=subset(a,a['cls']==c)
    motion=a['motion']-a['gt'][:,None]
    mode=np.linalg.norm(motion,axis=-1).mean(-1).argmin(1)
    sel=(np.arange(len(mode)),mode)
    b=motion[sel]
    d=(motion+a['dd'])[sel]
    center=a['center'][:,None,None]
    dp=a['dp'][:,None,None]
    interventions=dict(both_off=motion+center,origin_off=motion+center+a['dd'],
                       motion_off=motion+center+dp,both_on=absolute(a))
    def fixed(x):
        r=np.linalg.norm(x,axis=-1)
        return np.stack([r.mean(1),r[:,-1]],axis=1)
    def delta(x):
        return {k:interval(a['log'],col) for k,col in zip(('ADE','FDE'),x.T)}
    full=errors(absolute(a))
    sensitivity={}
    for mag in (.25,.5,1.):
        sensitivity[str(mag)]={}
        for name,offset in zip(('+x','-x','+y','-y'),((1,0),(-1,0),(0,1),(0,-1))):
            diff=errors(absolute(a)+np.array(offset)*mag)-full
            sensitivity[str(mag)][name]=dict(delta_minADE_m=diff[:,0].mean(),delta_minFDE_m=diff[:,1].mean())
    return dict(targets=len(mode),origin=origin(a),
        same_base_relative_ADE_mode=dict(before_ADE_FDE_m=fixed(b).mean(0).tolist(),
            after_ADE_FDE_m=fixed(d).mean(0).tolist(),delta=delta(fixed(d)-fixed(b))),
        components={k:dict(**summary(v),minus_both_on=delta(errors(v)-full)) for k,v in interventions.items()},
        reference_origin_sensitivity=sensitivity)


def pair(a,b,c):
    ia={key:i for i,key in enumerate(a['key']) if a['cls'][i]==c}
    ib={key:i for i,key in enumerate(b['key']) if b['cls'][i]==c}
    keys=sorted(ia.keys()&ib.keys())
    eligible=int(a['eligible'][CLASSES.index(c)])
    assert np.array_equal(a['eligible'],b['eligible']) and keys
    u=subset(a,[ia[k] for k in keys])
    v=subset(b,[ib[k] for k in keys])
    for k in ('key','cls','log','scene','gt'):
        assert np.array_equal(u[k],v[k])
    def values(x):
        return np.column_stack([errors(absolute(x)),np.linalg.norm(x['center'],axis=-1),
                               np.linalg.norm(x['center']+x['dp'],axis=-1)])
    left,right=values(u),values(v)
    names=['minADE_m','minFDE_m','det_center_m','forecast_origin_m']
    return dict(eligible=eligible,matched_left=len(ia),matched_right=len(ib),common=len(keys),
        left_only=len(ia)-len(keys),right_only=len(ib)-len(keys),common_over_eligible=len(keys)/eligible,
        common_over_union=len(keys)/len(ia.keys()|ib.keys()),logs=len(set(u['log'])),scenes=len(set(u['scene'])),
        left=dict(zip(names,left.mean(0))),right=dict(zip(names,right.mean(0))),
        difference={k:interval(u['log'],col) for k,col in zip(names,(left-right).T)})


def analyze(arm,seed,split):
    name=f'{arm}{seed}'
    a=load(name,split)
    refs=['A0']+([f'R{seed}'] if arm=='G' else [])
    result={}
    for ref in refs:
        b=load(ref,split)
        result[f'{name}-{ref}']={c:pair(a,b,c) for c in CLASSES}
    return dict(pairs=result,mechanism={c:mechanism(a,c) for c in CLASSES})
