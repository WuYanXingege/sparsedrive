"""Deployable features. No label dependency."""
from reproduction.facs import *
T=np.array([0,1,3,5,11])
def node(y,p,box):
    rel=y-box[:,None,None,:2]
    ang=box[:,6,None,None]
    c,s=np.cos(ang),np.sin(ang)
    x,v=rel[...,0],rel[...,1]
    u=np.stack([x*c+v*s,v*c-x*s],-1)
    m=(u*p[:,:,None,None]).sum(1)
    std=np.sqrt(((u-m[:,None])**2*p[:,:,None,None]).sum(1))
    return np.c_[m.reshape(len(y),48//2),std.reshape(len(y),24),np.sort(p),-(p*np.log(p+1e-9)).sum(1)]
def edge(y,p,box,i,j):
    a,b=y[i,:,None],y[j,None]
    w=p[i,:,None,None]*p[j,None,:,None]
    delta=a-b
    d2=(delta**2).sum(-1)
    avg=lambda x:(x*w).sum((1,2))
    o=avg(np.exp(-d2/2))
    r=np.linalg.norm(box[i,:2]-box[j,:2],axis=-1)[:,None]
    u=a-box[i,None,None,None,:2];v=b-box[j,None,None,None,:2]
    norm=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    mask=(np.linalg.norm(u,axis=-1)>.1)&(np.linalg.norm(v,axis=-1)>.1)
    direction=avg(mask*(u*v).sum(-1)/np.maximum(norm,1e-6))
    return np.c_[o,o-np.exp(-r*r/2),avg(np.sqrt(d2))-r,direction,avg(mask),o.mean(1),avg((d2<4).all(3)[...,None])]
def inputs(a,act,perm=None):
    s,c=a['scores_3d'],a['labels_3d']
    m=cls(c)
    box=a['boxes_3d']
    d=np.linalg.norm(box[:,None,:2]-box[None,:,:2],axis=-1)
    keep=s>=.2
    valid=(m[:,None]==m[None])&keep[None]
    valid[np.diag_indices(len(d))]=False
    neigh=np.argsort(np.where(valid,d,np.inf),kind='stable')[:,:9]
    src=act[:,:,None]
    nbr=neigh[act]
    ok=valid[src,nbr]&(nbr!=src[:,1:,:])
    ii,jj,kk=np.nonzero(ok)
    idx=(ok.cumsum(-1)-1)[ii,jj,kk]
    use=idx<8
    pairs=np.stack([act[ii,jj],nbr[ii,jj,kk]],1)[use]
    edges,rev=np.unique(pairs,axis=0,return_inverse=True)
    index=np.full((*act.shape,8),-1,int)
    index[ii[use],jj[use],idx[use]]=rev.reshape(-1)
    h=np.unique(np.r_[act.ravel(),edges.ravel()])
    i,j=edges.T
    assert np.all(np.isin(h,a['rows']))
    x=box[h]
    X=np.c_[a['feat'][np.searchsorted(a['rows'],h)],x[:,:6],np.sin(x[:,6]),np.cos(x[:,6]),x[:,7:9],
            np.eye(10)[c[h]],np.linalg.norm(x[:,:2],axis=1),a['p'][h],a['q'][h],s[h]]
    diff=box[i]-box[j]
    E=np.c_[diff[:,:6],diff[:,7:9],np.sin(diff[:,6]),np.cos(diff[:,6]),d[i,j],s[i]-s[j],s[j],a['p'][i]-a['p'][j],
            a['q'][i]-a['q'][j],c[i]==c[j],m[i]]
    pen=np.where(valid,np.exp(-d**2/2)*s[None],0)
    def rules(v):
        z=pen[v].copy()
        if len(v):z[np.arange(len(v)),act[:,1]]=0
        return np.c_[a['p'][v],s[v]-.6*z.max(1),s[v]-.35*(z>.12).any(1)]
    base=rules(act[:,0])-rules(act[:,1])
    counts=(keep[None]&(m[act][:,:,None]==m[None])).sum(-1)-1
    out=dict(X=X,E=E,N=np.searchsorted(h,act),I=index,K=np.minimum(8,counts),base=base,trunc=(counts>8).sum())
    y=a['trajs_3d'][h];p=a['trajs_score'][h]
    if perm is not None:y,p=y[:,perm],p[:,perm]
    # Canonical joint mode order also fixes floating-point reduction order.
    key=np.ascontiguousarray(np.concatenate([p[...,None],y.reshape(len(h),6,24)],2)).view('V100').reshape(-1,6)
    order=np.argsort(key,axis=1)
    y=y[np.arange(len(h))[:,None],order];p=p[np.arange(len(h))[:,None],order]
    p=p/p.sum(1,keepdims=True).clip(min=1e-12)
    assert np.allclose(p.sum(1),1)
    i,j=np.searchsorted(h,edges).T
    cv=x[:,None,None,:2]+x[:,None,None,7:9]*(T+1)[None,None,:,None]*.5
    one=np.ones((len(x),1))
    out.update(Z=node(y,p,x),J=edge(y[:,:,T],p,x,i,j),L=edge(cv,one,x,i,j),
               M=edge((y[:,:,T]*p[:,:,None,None]).sum(1,keepdims=True),one,x,i,j))
    if 'R0' in a:
        seed=int(hashlib.sha256(('FACS|'+a['t']).encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        groups=defaultdict(list)
        for k,l in enumerate(h):
            groups[c[l],int(np.linalg.norm(x[k,:2])//15),int(np.linalg.norm(x[k,7:9])//4)].append(k)
        move=np.arange(len(x))
        for g in groups.values():
            rng.shuffle(g)
            move[g]=np.roll(g,1)
        ys=y[move]-x[move,None,None,:2]+x[:,None,None,:2]
        ys[move==np.arange(len(x))]=y[move==np.arange(len(x))]
        out.update(S=edge(ys[:,:,T],p[move],x,i,j),B=node(ys,p[move],x),moved=(move!=np.arange(len(x))).sum())
    return out

def build(split):
    out=W/(split+'_inputs');out.mkdir(exist_ok=True)
    ctr=Counter()
    for sc,block in blocks(split):
        rows=[]
        for a in block:
            act=np.vstack([actions(a,b) for b in range(2)])
            if not len(act):
                rows.append(None);continue
            z=inputs(a,act)
            if split=='val':
                alt=inputs(a,act,[4,2,0,5,1,3])
                for k in z:assert np.array_equal(z[k],alt[k]),k
                ctr['mode_checks']+=1
            ctr.update(nodes=len(z['X']),edges=len(z['E']),actions=len(act),trunc=z.pop('trunc'),moved=z.pop('moved',0))
            rows.append(dict(t=a['t'],act=act,**{k:v.astype('f') if v.dtype.kind=='f' else v for k,v in z.items()}))
        put(out/(sc['scene']+'.pkl'),rows)
        print(sc['scene'],ctr)
    save(D/(split+'_features.json'),ctr)
if __name__=='__main__':build(sys.argv[1])
