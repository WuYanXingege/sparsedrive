"""Matched full-future rows on a single shared decoding stream."""
import numpy as np
from reproduction.gdc_geometry import CLASSES, interval

ARMS=('A0','R','C','O','O_pseudo')
PAIRS=('O-C','O-R','O-A0','C-R','C-A0','R-A0','O_pseudo-O','O_pseudo-R')
METRICS=('minADE_m','minFDE_m','MR')


def distribution(x):
    if not len(x):
        return None
    return dict(n=len(x),mean=float(x.mean()),p10_p50_p90_p99=np.quantile(x,[.1,.5,.9,.99]).tolist())


def errors(traj,truth):
    dist=np.linalg.norm(traj-truth[:,None],axis=-1)
    return np.stack([dist.mean(-1).min(1),dist[:,:,-1].min(1),dist.max(-1).min(1)>2],axis=1)


def summarize(inference):
    with np.load(inference['matched']['path'],allow_pickle=False) as saved:
        a=dict(saved)
    valid=a['mask']
    counts=valid.sum(-1)
    assert len(set(a['key']))==len(counts)
    assert np.isfinite(a['dt']).all() and (a['dt'][valid]>0).all() and (a['dt'][~valid]==0).all()
    for k in ARMS:
        assert a[k].shape==(len(counts),6,12,2) and np.isfinite(a[k]).all()
        if k!='A0':
            assert np.array_equal(a[k][counts==0],a['R'][counts==0])
    err={k:errors(a[k],a['gt']) for k in ARMS}
    shifts={}
    for name in ('C-R','O-R','O-C','O_pseudo-O'):
        left,right=name.split('-')
        shifts[name]=np.linalg.norm(a[left].astype(float)-a[right],axis=-1).mean((1,2))
    result={}
    for cls in CLASSES:
        chosen=a['cls']==cls
        n=int(chosen.sum())
        denom=inference['eligible'][cls]
        def group(idx):
            if not idx.any():
                return dict(targets=0,status='no observations')
            logs=a['log'][idx]
            rows={k:dict(zip(METRICS,v[idx].mean(0).tolist())) for k,v in err.items()}
            pairs={}
            for name in PAIRS:
                l,r=name.split('-')
                pairs[name]={k:interval(logs,v) for k,v in zip(METRICS,(err[l][idx]-err[r][idx]).T)}
            return dict(targets=int(idx.sum()),fraction_of_matches=float(idx.sum()/n),
                scenes=len(set(a['scene'][idx])),logs=len(set(logs)),absolute=rows,differences=pairs,
                mean_shift_m={k:float(v[idx].mean()) for k,v in shifts.items()})
        mask=valid[chosen]
        dt=a['dt'][chosen][mask]
        state=a['state'][chosen].astype(float)
        mode=a['mode'][chosen].astype(float)
        residual=np.linalg.norm(state[mask],axis=-1)
        def mode_summary(x):
            dist=np.linalg.norm(x,axis=-1).transpose(0,2,1)[mask]
            return dict(pooled=distribution(dist.ravel()),closest=distribution(dist.min(1)),
                        mean_by_mode=dist.mean(0).tolist())
        hist=dict(dt_seconds=distribution(dt),position_gap_m=distribution(dt*residual),
                  speed_gap_mps=distribution(residual),
                  observation_vs_R_mode_mps=mode_summary(mode),
                  constant_velocity_vs_R_mode_mps=mode_summary(mode-state[:,None]))
        bins={}
        for j in range(4):
            idx=chosen & (counts==j)
            bins[str(j)]=dict(targets=int(idx.sum()),fraction=float(idx.sum()/n),
                absolute={k:dict(zip(METRICS,v[idx].mean(0).tolist())) for k,v in err.items()} if idx.any() else None)
        result[cls]=dict(eligible=denom,common=n,coverage=n/denom,slots=bins,
            history_evidence=hist,all=group(chosen),with_history=group(chosen & (counts>0)),
            without_history=group(chosen & (counts==0)))
    return result
