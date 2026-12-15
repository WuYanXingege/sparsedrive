"""Diagnostic only, after policy lock. Independent matching and filtering attribution."""
from reproduction.facs_match import *
def run():
    meta,chosen,acts=get(W/'policy.pkl')
    totals=defaultdict(Counter);splits=read(D/'split_manifest.json')
    j=0
    for split in ['train','val']:
        for sc,block in blocks(split):
            for a,(t,pr,ys) in zip(block,get(W/(split+'_labels')/(sc['scene']+'.pkl')),strict=True):
                assert a['t']==t
                s=a['scores_3d']
                for b,y in enumerate(ys):
                    d=y['delta'];h=d[:,1];fp=d[:,2];u=h-.5*fp
                    ok=np.where(fp<=0,u,-np.inf)
                    ix=ok.argmax() if len(ok) and ok.max()>0 else -1
                    policies={'A0':-1,'oracle':ix}
                    if split=='val':
                        assert meta[j][0]==t
                        for name,v in chosen.items():
                            if len(name)==2:policies[name]=v[j]-meta[j][3] if v[j]>=0 else -1
                        j+=1
                    sel=s[list(y['near'])]>=.2
                    full=y['future']==12
                    near=y['dist']<2
                    cache={}
                    for name,idx in policies.items():
                        if idx not in cache:
                            after=sel.copy();r=Counter(frames=1,full=full.sum(),actions=len(d),GT=y['ng'])
                            if idx>=0:
                                i,k=y['act'][idx]
                                ii,kk=i in y['near'],k in y['near']
                                after=swap(s,(i,k))[list(y['near'])]>=.2
                                key='pass' if ii and kk else 'drop' if kk else 'grow' if ii else 'neither'
                                r.update({key:1,key+'_H':h[idx],key+'_FP':fp[idx],key+'_gain':u[idx]})
                                assert int(ii)-int(kk)==d[idx,0]+fp[idx]
                            for title,mask in [('end',y['end']<2),('path',(y['path']<=2)&full)]:
                                r[title]=cover((near&mask)[after])
                            cache[idx]=r
                        totals[sc['role'],C[b],name].update(cache[idx])
    table('filter',[dict(role=k,cls=c,model=name,**r) for (k,c,name),r in totals.items()])
if __name__=='__main__':run()
