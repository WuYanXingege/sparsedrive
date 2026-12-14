"""Frozen probes, factual replay check and paired interventions after formal inference."""
import sys,time,hashlib
from collections import Counter
import numpy as np
import torch
from reproduction.omsia_eval import W,D,ARMS,EXTRA,probe,blocks,tensors,inputs,increment,save,sha256,AUDIT,read

NOISE=[f'{kind}{cm}' for kind in ['iid','drift','bias'] for cm in [5,10,20,50,100]]
TESTS=['Pback','Vback','Vofficial','Hback','Hoff','Hshuffle','H1','H2','H3','H8',
       'Hallgt','Halldet','PVHbackP','PVHbackV','PVHbackH','PVHbackAll','PVHoff',
       'drop25','drop50','gap','swap']+NOISE


def base(k):
    if k.startswith('PVH'): return 'PVH111'
    if k.startswith('P'): return 'P100'
    if k.startswith('V'): return 'V010'
    return 'H001'


def changes(t,b,src,idx,official):
    p,v,h=src['p'][idx],src['v'][idx],src['H'][:,idx]
    pg,vg=src['pos'][idx],src['vel'][idx]
    d=h[0,:,:4]
    g=h[1,:,:4]
    ok=src['rows'][idx]>=0
    labels=b['labels_3d'].numpy()[idx]
    ids=src['target'][idx]
    rng=[np.random.default_rng(int(hashlib.sha256(f'OMSIA|{t}|{int(x)}'.encode()).hexdigest()[:16],16)) for x in ids]
    n=len(idx)
    if not n: return
    yield 'Pback',p,v,d
    yield 'Vback',p,v,d
    yield 'Vofficial',p,np.where(np.isfinite(official).all(1)[:,None],official,v),d
    yield 'Hback',p,v,d
    yield 'PVHbackP',p,vg,g
    yield 'PVHbackV',pg,v,g
    yield 'PVHbackH',pg,vg,d
    yield 'PVHbackAll',p,v,d
    yield 'PVHoff',pg,vg,np.where(ok[:,None,None],0,g)
    yield 'Hoff',p,v,np.where(ok[:,None,None],0,g)
    for k in [1,2,3]:
        z=g.copy()
        for i in np.flatnonzero(ok):
            z[i,np.flatnonzero(z[i,:,2]>0)[k:]]=0
        yield 'H'+str(k),p,v,z
    # Unmatched false positives retain their original four detector steps.
    z=h[1].copy()
    z[~ok,4:]=0
    yield 'H8',p,v,z
    support=((g[:,:,2]>0)&(d[:,:,2]>0))[:,:,None]
    yield 'Hallgt',p,v,g*support
    yield 'Halldet',p,v,d*support
    key=np.stack([labels,np.floor(np.linalg.norm(v,axis=1)/3),np.floor(np.linalg.norm(p,axis=1)/10)],1)
    perm=np.arange(n)
    other=perm.copy()
    for i in np.flatnonzero(ok):
        group=np.flatnonzero((key==key[i]).all(1)&ok)
        perm[i]=group[(list(group).index(i)+1)%len(group)]
        group=np.flatnonzero((labels==labels[i])&ok)
        other[i]=group[(list(group).index(i)+1)%len(group)]
    yield 'Hshuffle',p,v,g[perm]
    z=g.copy()
    for i in np.flatnonzero(ok):
        both=np.flatnonzero((g[i,:,2]>0)&(g[other[i],:,2]>0))
        if len(both): z[i,both[0]]=g[other[i],both[0]]
    yield 'swap',p,v,z
    eps=np.stack([r.normal(size=(4,2)) for r in rng])
    uni=np.stack([r.uniform(size=4) for r in rng])
    for pct in (25,50): yield 'drop'+str(pct),p,v,np.where((ok[:,None]&(uni<pct/100))[:,:,None],0,g)
    z=g.copy()
    z[ok,:2]=0
    yield 'gap',p,v,z
    drift=eps.copy()
    for j in range(1,4): drift[:,j]=.8*drift[:,j-1]+.6*eps[:,j]
    # The constant shift is common to the target's valid history within this sample.
    for kind,noise in [('iid',eps),('drift',drift),('bias',eps[:,:1])]:
        for cm in [5,10,20,50,100]:
            z=g.copy()
            z[:,:,:2]+=noise*(cm/100)*(ok[:,None]&(g[:,:,2]>0))[:,:,None]
            yield kind+str(cm),p,v,z


@torch.no_grad()
def run(extra):
    start=time.monotonic()
    stem='extra' if extra else 'intervene'
    keys=EXTRA if extra else TESTS
    factual=sorted(set(base(k) for k in TESTS))
    models={(k,s):probe(k,s) for k in (list(EXTRA) if extra else factual) for s in '01'}
    suffix=lambda k,s:(k if extra else 'test_'+k)+'_'+s
    paths={suffix(k,s):[] for k in keys for s in '01'}
    expected={} if extra else {(k,s):np.load(W/f'{k}_{s}.npy',mmap_mode='r') for k in factual for s in '01'}
    a=np.load(W/'cohort.npz')
    off=np.full((read(AUDIT)['counts']['kept'],2),np.nan,np.float32)
    off[a['index']]=a['offv']
    pos=0
    maxerr=0.
    altered=Counter()
    for block in blocks():
        for t,b,x,feat in block:
            idx=x['keep']
            n=len(idx)
            if not n: continue
            # Recreate the original row shape to keep GEMM algorithm and rounding fixed.
            q=torch.as_tensor(idx,device='cuda')
            ff=[]
            for v in feat:
                buf=torch.zeros((len(x['p']),*v.shape[1:]),device='cuda')
                buf[q]=torch.as_tensor(v,device='cuda')
                ff.append(buf)
            src=tensors(x,'cuda')
            def decode(k,s,args):
                y=models[k,s](ff,*args)
                return (increment(y,ff[0]).cumsum(-2)+ff[0][:,None,None,:2])[q]
            for (k,s),v in expected.items():
                err=np.max(np.abs(decode(k,s,inputs(src,k)).cpu().numpy()-v[pos:pos+n]))
                maxerr=max(maxerr,float(err))
                assert err<2e-5,(k,s,t,err)
            if extra:
                for k in keys:
                    for s in '01': paths[suffix(k,s)].append(decode(k,s,inputs(src,k)).cpu().numpy())
            else:
                for k,p,v,h in changes(t,b,x,idx,off[pos:pos+n]):
                    arm=base(k)
                    z=[]
                    for value in (p,v,h):
                        buf=torch.zeros((len(x['p']),*value.shape[1:]),device='cuda')
                        buf[q]=torch.as_tensor(value,device='cuda',dtype=torch.float32)
                        z.append(buf)
                    for s in '01': paths[suffix(k,s)].append(decode(arm,s,z).cpu().numpy())
                    if k in ('Hshuffle','swap'): altered[k]+=int(np.any(h!=x['H'][1,idx,:4],axis=(1,2)).sum())
            pos+=n
        print(pos,maxerr,flush=True)
    receipts={}
    for k,values in paths.items():
        y=np.concatenate(values)
        assert len(y)==pos and np.isfinite(y).all()
        p=W/(k+'.npy')
        np.save(p,y)
        receipts[k]=dict(bytes=p.stat().st_size,sha256=sha256(p))
    save(W/(stem+'.json'),dict(names=list(paths),receipts=receipts,altered=altered,rows=pos,
        max_replay_error_m=None if extra else maxerr,seconds=time.monotonic()-start))


if __name__=='__main__': run('--extra' in sys.argv)
