"""Join native postfilter results back to every raw query, without storing a second copy of trajectories."""
from collections import Counter
from reproduction.fgd_eval import W,D,ALL,read,restore,AUDIT,np
from reproduction.fgd_audit import get,table


def audit():
    records=read(AUDIT)['chunks']
    tokens=[]
    ids=[]
    original=[]
    labels=[]
    selection=[]
    summary=[]
    for block in records:
        for (t,b,rel,prob),a in zip(restore(block,'base'),restore(block,'audit'),strict=True):
            tokens.append(t)
            ids.append(a['ids'])
            original.append((a['top'],a['s'][a['top']],b['cls_scores'].numpy()))
            labels.append(a['c'])
            selection.append(a['ix'])
            assert np.all((a['lag']==0)==(a['source']==-1))
            assert np.all(a['dt'][a['lag']>0]>0)
            assert np.allclose(a['pts']['F'][:,:3],a['pts']['I'][:,:3])
    ids=np.stack(ids)
    selected=np.stack(selection)
    labels=np.stack(labels)
    assert ids.shape==(6019,900) and len(set(tokens))==6019
    np.save(W/'frame_tokens.npy',tokens)
    for k in ALL:
        out=get(k+'.filtered.pkl')
        if k in ('A0','R0','R1'): data=original
        else:
            data=[]
            for block in records:
                for v in restore(block,k):
                    data.append(tuple(v[key].numpy() for key in ['index','scores_3d','cls_scores']))
        status=np.zeros(ids.shape,dtype=np.uint8)
        for i,(q,s,old) in enumerate(data):
            status[i,q]=1
            status[i,q[s>=.2]]=2
            kept=[p.row for p in out[tokens[i]]]
            ok=np.isin(ids[i],kept)
            assert int(ok.sum())==len(kept) and np.all(status[i,ok]==2)
            status[i,ok]=3
        np.save(W/(k+'.status.npy'),status)
        picked=np.take_along_axis(status,selected,1)
        for name,values in [('all',status),('review',picked)]:
            bins=np.bincount(values.flatten(),minlength=4)
            summary.append(dict(model=k,group=name,outside_top=int(bins[0]),below_threshold=int(bins[1]),
                                filtered=int(bins[2]),survived=int(bins[3])))
        print(k,flush=True)
    table('query_stages',summary)


if __name__=='__main__': audit()
