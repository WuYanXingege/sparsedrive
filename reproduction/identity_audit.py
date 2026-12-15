"""CPU-only read-only adapter and sealed counterfactuals."""
from reproduction.facs_match import match,counts,changed,swap,restore,cover,test
from reproduction.facs import W as OLD,D as PRE,C,get,sha,read,blocks,actions,cls
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np, csv,json,hashlib,time,sys,pickle,random,copy,shutil
W=OLD.parent/'facs_identity_audit_v1'
D=PRE.parent/W.name
def dump(name,x):
    p=W/name
    with p.with_suffix('.tmp').open('wb') as f:pickle.dump(x,f,protocol=5)
    p.with_suffix('.tmp').replace(p)
def save(name,x):
    (D/(name+'.json')).write_text(json.dumps(x,indent=2,default=lambda v:v.tolist(),allow_nan=False)+'\n')
def table(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def rows(name,d=D):return list(csv.DictReader(open(d/(name+'.csv'))))
def scenes():
    for sc,block in blocks('val'):
        assert shutil.disk_usage('.').free>8*2**30
        yield sc,zip(block,get(OLD/'val_labels'/(sc['scene']+'.pkl')),strict=True)
def tag(i,j,V):
    return ('neither','drop','grow','pass')[2*int(i in V)+int(j in V)]
def union(N,A):return set().union(*(N[i] for i in A))
def veto(N,A,i,j):return N[j]<=N[i]|union(N,A)
def relation(x,y):
    if not x or not y:return 'empty'
    if not x&y:return 'distinct'
    return 'shared' if len(x)==len(y)==1 else 'ambiguous'
def graph(d,r=2):
    return {i:set(np.flatnonzero(ds<r)) for i,ds in d.items()}
def rewire(N,key):
    rng=random.Random(key)
    e=[(i,g) for i in N for g in sorted(N[i])]
    init=set(e);edges=set(e)
    def legal(a,b):
        i,g=a;j,h=b
        return (i,h) not in edges and (j,g) not in edges
    possible=any(legal(a,b) for a in e for b in e)
    if possible:
        for _ in range(100):
            x,y=rng.sample(range(len(e)),2)
            if legal(e[x],e[y]):
                i,g=e[x];j,h=e[y];edges.remove(e[x]);edges.remove(e[y])
                e[x]=(i,h);e[y]=(j,g);edges.update((e[x],e[y]))
    assert Counter(g for i,g in init)==Counter(g for i,g in edges)
    out={i:set() for i in N}
    for i,g in e:out[i].add(g)
    assert all(len(out[i])==len(N[i]) for i in N)
    return out,(possible,len(init),len(init-edges))
def choose(pred,idx,l,m):
    if not len(idx):return -1
    v=pred[idx,0]-(.5+l)*pred[idx,1]
    k=v.argmax()
    return int(idx[k]) if v[k]>m else -1
def capacity(N,S,ng):
    M=np.zeros((len(S),ng),bool)
    for j,i in enumerate(S):M[j,list(N[i])]=True
    return cover(M)
def policies(A,B,ren=False):
    t,b,s,c,xy,V,window,ix,pred,lock=A
    S={i for i in V if s[i]>=.2}
    valid=ix[[i in V and j in V for i,j in window]] if len(ix) else ix
    out={};density={};audit={}
    for key in list(pred):
        a=choose(pred[key],ix,*lock[key]);z=a if a in valid else -1
        if key=='raw':out['raw']=z;continue
        arm,k=key
        suf=arm if arm!='J' else ''
        out[suf+'B1'+k]=a;out[suf+'B2'+k]=z
        out[suf+'B3'+k]=choose(pred[key],valid,*lock[key])
        if arm=='J':
            out['B4'+k]=z;out['P7'+k]=z if b==0 else -1
            if z>=0:
                i,j=window[z-ix[0]];K=list(S-{j})
                deg=lambda h:np.sum(np.linalg.norm(xy[K]-xy[h],axis=1)<2)
                density[k]=(int(np.linalg.norm(xy[j])//15),min(2,int(deg(j))))
                out['P2'+k]=z if deg(j) and not deg(i) else -1
            else:out['P2'+k]=-1
    if B is None:return out
    ids,gtxy,classes,pXY=B
    if ren:ids=[('opaque',len(ids)-i) for i in range(len(ids))]
    assert len(set(ids))==len(ids)
    # Canonicalize identities by first occurrence, independent of their spelling.
    rank={v:i for i,v in enumerate(ids)}
    d={i:np.linalg.norm(gtxy-pXY[i],axis=1) for i in sorted(V)}
    N={i:{rank[ids[g]] for g in np.flatnonzero(v<2)} for i,v in d.items()}
    alt,rew=rewire(N,'0'+t+str(b))
    nearest={i:{int(d[i].argmin())} if N[i] else set() for i in V}
    unknown={i for i in V if N[i] and len(ids)>1 and np.diff(np.sort(d[i])[:2])[0]<.25}
    orig={i:{g for g in N[i] if classes[g]==c[i]} for i in V}
    for k in '012':
        for arm in ['L','Q','']:
            z=out[arm+'B2'+k]
            if z>=0:
                i,j=window[z-ix[0]];K=S-{j}
                keep=veto(N,K,i,j)
            else:keep=False
            out[arm+'P4'+k]=z if keep else -1
            if arm:continue
            cond=dict.fromkeys(['P3','P5','P45','P6','near','conservative','one','original','broken','ordered'],False)
            if z>=0:
                cap=capacity(N,K|{i},len(ids))>=capacity(N,S,len(ids))
                cond.update(P3=not N[j] or bool(N[i]),P5=cap,P45=cap and keep,
                    P6=len(N[j])==1 and any(N[j]==N[h] for h in K) and len(N[i])==1 and not N[i]&union(N,K),
                    near=veto(nearest,K,i,j),conservative=bool((S|{i})&unknown) or veto(nearest,K,i,j),
                    one=veto(graph(d,1),K,i,j),original=veto(orig,K,i,j),broken=veto(alt,K,i,j),ordered=keep)
                audit[k]=(len(N[i]),len(N[j]),relation(N[i],N[j]),bool((S|{i})&unknown))
            for key,ok in cond.items():out[key+k]=z if ok else -1
    return out,density,audit,rew,N
def seal():
    from nuscenes.eval.detection.utils import category_to_detection_name
    rec=read(PRE/'experiment_manifest.json')['artifacts']
    checked={}
    for name,v in rec.items():
        if name.startswith(('val/','val_inputs/','val_labels/')) or name in ('policy.pkl','predictions.pkl','norm.pt','J0.pt','J1.pt','J2.pt'):
            assert sha(OLD/name)==v['sha256'],name
            checked[name]=v['sha256']
    meta,ch,act=get(OLD/'policy.pkl');pred=get(OLD/'predictions.pkl')
    keys=[a+k for a in 'JLQ' for k in '012']+['raw']
    pred={k:pred[k] for k in keys};lock=read(PRE/'lock.json')['policies']
    gt,cfg,tokens=get(OLD/'val_labels/gt.pkl')
    root=OLD.parent/'pnp_full_validation_v1/nuscenes/v1.0-trainval'
    cat={r['token']:r['name'] for r in read(root/'category.json')}
    ins={r['token']:category_to_detection_name(cat[r['category_token']]) for r in read(root/'instance.json')}
    names='car truck construction_vehicle bus trailer barrier motorcycle bicycle pedestrian traffic_cone'.split()
    ann={r['token']:(r['sample_token'],r['instance_token'],r['translation']) for r in read(root/'sample_annotation.json')}
    result=[];identity={};traces=[];logs=set();off=0;ctr=Counter()
    for sc,seq in scenes():
        logs.add(sc['log']);ctr['scenes']+=1
        for a,(t,p,ys) in seq:
            assert t==a['t'] and len(set(a['instance_ids']))==len(set(a['top']))==300
            assert np.array_equal(a['p']*a['q'],a['scores_3d'])
            assert np.array_equal(a['classes'][a['top']],a['labels_3d'])
            for v in p:
                assert v.detection_score==a['scores_3d'][v.row] and np.array_equal(v.traj,a['trajs_3d'][v.row])
            for b,y in enumerate(ys):
                q=len(result);window=actions(a,b);n=len(window)
                assert tuple(meta[q][:5])==(t,sc['log'],b,off,n)
                assert np.array_equal(window,act[off:off+n]) and np.array_equal(window,y['act'])
                V={v.row:np.array(v.translation[:2]) for v in p if v.detection_name==C[b]}
                assert set(V)==set(y['near'])
                gg=[g for g in gt[t] if g.detection_name==C[b]]
                assert [g.uid for g in gg]==y['uid']
                ids=[];classes=[]
                for g in gg:
                    u,h,x=ann[g.uid];assert t==u and np.array_equal(g.translation,x)
                    ids.append(h);classes.append(names.index(ins[h]));identity[g.uid]=h
                A=(t,b,a['scores_3d'],a['labels_3d'],a['boxes_3d'][:,:2],set(V),window,np.arange(off,off+n),pred,lock)
                B=(ids,np.array([g.translation[:2] for g in gg]).reshape(-1,2),classes,V)
                z,d,au,r,N=policies(A,B)
                assert all(z[k]==v for k,v in policies(A,None).items())
                # Erase all evaluation fields and replay from current projections only.
                y.clear()
                for g in gg:g.traj=None
                assert z==policies(A,B)[0]==policies(A,B,True)[0]
                for k in keys:
                    v=ch[k][q]
                    assert v==-1 or off<=v<off+n
                    assert v==choose(pred[k],np.arange(off,off+n),*lock[k])
                    if v>=0:
                        i,j=act[v];traces.append([t,b,k,int(v),a['top'][[i,j]].tolist(),a['instance_ids'][[i,j]].tolist()])
                result.append((z,d,au,r,N));off+=n
            ctr['frames']+=1
        print(sc['scene'],off)
    assert (ctr['scenes'],ctr['frames'],len(logs),off)==(150,6019,18,263827)
    dump('sealed.pkl',result);dump('mapping.pkl',(identity,traces))
    save('seal',dict(**ctr,logs=len(logs),actions=off,checked=len(checked),identities=len(identity),digest=sha(W/'sealed.pkl'),
         mapping=sha(W/'mapping.pkl'),no_future=True,renamed=True,no_gt_deployment=True))

def sealed():
    m=read(D/'seal.json')
    assert sha(W/'sealed.pkl')==m['digest'] and sha(W/'mapping.pkl')==m['mapping']
    return get(W/'sealed.pkl')
def native_check():
    from projects.mmdet3d_plugin.datasets.evaluation.motion import motion_utils as mu
    from nuscenes.eval.common.data_classes import EvalBoxes
    from reproduction.facs_match import native
    frozen=sealed();meta,_,act=get(OLD/'policy.pkl')
    gt,cfg,tokens=get(OLD/'val_labels/gt.pkl')
    pool={};lookup={};all_scores={}
    for sc,seq in scenes():
        for a,(t,p,ys) in seq:
            lookup[t]=len(pool)*2;all_scores[t]=a["scores_3d"]
            pool[t]=[v for v in p if v.detection_name in C]
    original=mu.MotionMetricData.__init__
    def observe(self,*args,**kwargs):
        f=sys._getframe(1)
        if f.f_code is mu.accumulate.__code__:
            x=f.f_locals
            observed[x['class_name']]=[int(x[k]) for k in ('traj_matched','N_fp','npos')]
        return original(self,*args,**kwargs)
    mu.MotionMetricData.__init__=observe
    path=D/'native.json'
    done=read(path) if path.exists() else {}
    try:
        for k in ['A0']+[a+i for a in ['B1','B2','P4'] for i in '012']:
            if k in done:continue
            start=time.time();pred=EvalBoxes();observed={};sig=hashlib.sha256()
            for t in tokens:
                boxes=[];j=lookup[t]
                swaps={}
                for b in range(2):
                    ix=frozen[j+b][0].get(k,-1)
                    if ix>=0:
                        u,v=act[ix]
                        scores={p.row:p.detection_score for p in pool[t]}
                        if u in scores:swaps[u]=scores.get(v)
                        if v in scores:swaps[v]=0
                        if u in scores and v not in scores:swaps[u]=all_scores[t][v]
                for p in pool[t]:
                    s=swaps.get(p.row,p.detection_score)
                    if s<.2:continue
                    if p.row in swaps:p=copy.copy(p);p.detection_score=float(s)
                    boxes.append(p);sig.update(f'{t}:{p.row}:{s!r}'.encode())
                pred.add_boxes(t,boxes)
            metrics=native(gt,pred,cfg)
            assert len(observed)==2
            done[k]=dict(counts=observed,metrics=metrics,sha=sig.hexdigest(),seconds=time.time()-start)
            save('native',done);print(k,observed)
    finally:mu.MotionMetricData.__init__=original
def units():
    test()
    N=graph({0:np.array([.1,2.5]),1:np.array([.3,3]),2:np.array([2.1,.5]),3:np.array([1,1]),4:np.array([3,4])})
    assert veto(N,{1},2,0) and not veto(N,{2},4,0) and not N[4]
    assert [relation(N[0],N[i]) for i in range(1,5)]==['shared','distinct','ambiguous','empty']
    assert capacity(N,{0,1,2,3},2)==2
    assert tag(0,4,N)=='pass' and tag(4,5,N)=='grow' and tag(5,4,N)=='drop'
    assert not len(actions(dict(scores_3d=np.zeros(300),labels_3d=np.zeros(300)),0))
    f=np.ones((2,6,12));f[0,:,2]=3
    e=np.array([[f[0,:,2].min(),np.inf],[f[1,:,2].min(),np.inf]])
    assert match({0:[0,1],1:[0]},e,[.4,.3])[1]=={0:1}
    assert match({0:[0,1],1:[0]},e,[.4,.4])[0]=={0:1,1:0}
    assert choose(np.array([[.1,0],[.1,0]]),np.arange(2),0,.1)==-1
    print('tests passed')
GROUP=['all','far','near','dense','sparse','low','strict']
def masks(y):
    return [np.ones(y['ng'],bool),y['far'],~y['far'],y['crowd'],~y['crowd'],y['low'],y['strict']]
def role(m,N,i):
    return 'out' if i not in N else 'TP' if i in m[0].values() else 'duplicate' if N[i] else 'other'
def explain(F,end,idx):
    if not any(idx in F[h] for h in F):return 'none'
    return 'blocked' if any(idx in F[h] and end[h,idx]<2 for h in F) else 'endpoint'
def distort(a,y,g,R):
    end=restore(y,'end');path=restore(y,'path');ade=restore(y,'ade')
    if R:
        for i,ns in y['near'].items():
            for j in ns:
                if len(g[j].traj):
                    d=np.linalg.norm(a[R][i,:,:len(g[j].traj)]-g[j].traj,axis=-1)
                    end[i,j]=d[:,-1].min();path[i,j]=d.max(1).min();ade[i,j]=d.mean(1).min()
    return end,path,ade
def evaluate_one(a,b,y,N,S,pair,ordered,mat,ref):
    end,path,ade=mat;s=a['scores_3d'];c=a['labels_3d'];valid=list(N)
    z=s if pair is None else swap(s,pair,c if ordered else None)
    T={j for j in N if z[j]>=.2}
    K=(cls(c)==b)&(z>=.2)
    m=match(y['near'],end,z)
    if ref is None:ref=m
    add,lost,moved,ac,lc,mc=changed(ref,m)
    assert len(T)==len(m[0])+m[2]
    v=Counter(H=len(m[1]),FP=m[2],TP=len(m[0]),duplicate=m[3],other=m[2]-m[3],accepted=int(pair is not None),
        K=K.sum(),effective=len(T),new=len(add),lost=len(lost),rematched=len(moved),center_lost=len(lc),center_added=len(ac),
        center_changed=len(mc),no_future=(y['future']==0).sum(),full=(y['future']==12).sum(),
        path=cover((path[sorted(T)]<=2)&(y['future']==12)),capacity=capacity(N,T,y['ng']))
    errors=[(ref[0][g],m[0][g],g) for g in ref[0].keys()&m[0].keys() if y['future'][g]]
    v.update(shared=len(errors),ade_before=sum(ade[i,g] for i,j,g in errors),ade_after=sum(ade[j,g] for i,j,g in errors))
    why={}
    for group,idx,side in [('new',add,S),('lost',lost,T)]:
        for g in idx:
            why[g]=explain({j:N[j] for j in side},end,g)
    for label,mask in zip(GROUP,masks(y)):
        v[label+'_GT']=mask.sum();v[label+'_frames']=int(mask.any());v[label+'_swaps']=int(mask.any() and pair is not None)
        v[label+'_base']=sum(mask[g] for g in ref[1]);v[label+'_H']=sum(mask[g] for g in m[1])
        for name,idx in [('new',add),('lost',lost)]:
            v[label+'_'+name]=sum(mask[g] for g in idx)
            for k in ('none','endpoint','blocked'):v[label+'_'+name+'_'+k]=sum(mask[g] and why[g]==k for g in idx)
    details={}
    if pair is not None:
        i,j=pair
        assert c[i]==c[j] and s[i]<.2<=s[j]
        q=c==c[i]
        assert np.array_equal(np.sort(s[q]),np.sort(z[q]))
        if tag(i,j,N)=='pass':
            assert len(S)==len(T) and len(m[0])-len(ref[0])==ref[2]-m[2]
            assert Counter(c[h] for h in S)==Counter(c[h] for h in T)
        def chain(k):
            old={h:g for g,h in ref[k].items()};new={h:g for g,h in m[k].items()}
            return [h for h in S&T if old.get(h)!=new.get(h)]
        details=dict(pair=pair,status=tag(i,j,N),donor=role(ref,N,j),challenger=role(m,N,i),
          donor_hit=j in ref[1].values(),challenger_hit=i in m[1].values(),center_chain=chain(0),hit_chain=chain(1),
          new_other=any(role(m,N,h)=='other' and h not in S for h in T),changes=[add,lost,moved,ac,lc,mc],why=why)
    return v,m,details
def evidence(a,y,g,N,S,T,i,j):
    dist=np.linalg.norm(y['xy']-y['xy'][g],axis=1)
    hs=[h for h in range(len(dist)) if h!=g and dist[h]<2]
    E2=[r for r in S if g in N[r]]==[j] and g not in union(N,T)
    K=S&T
    candidates={k for k in K if any(h in N[k] for h in hs) and not N[j]&N[k]}
    xy=a['boxes_3d'][:,:2]
    top=np.flatnonzero((a['scores_3d']>=.2)&(a['labels_3d']==8))
    neigh=sorted((k for k in top if k!=j),key=lambda k:(np.linalg.norm(xy[k]-xy[j]),k))[:8]
    def both(A,h):
        return any(g in N[u] and h in N[v] and u!=v for u in A for v in A)
    def cap(A,exclude=False):
        return capacity({k:N[k]-{g} for k in A} if exclude else N,A,len(dist))
    c0,c1=cap(S),cap(T)
    damaged=any(both(S,h) and not both(T,h) for h in hs)
    subset=[h for h in neigh if h in candidates]
    return dict(E1=1,E2=int(E2),E3=int(E2 and bool(candidates)),E3_edge=int(E2 and bool(subset)),
        cap_loss=int(c0>c1),mandatory_before=int(cap(S,True)<c0),mandatory_after=int(cap(T,True)<c1),
        pair_loss=int(damaged),pair_E2=int(damaged and E2),pair_E3=int(damaged and E2 and bool(candidates)),
        cap_E2=int(c0>c1 and E2),cap_E3=int(c0>c1 and E2 and bool(candidates))),[neigh.index(k) for k in subset] if E2 else []
def replay():
    units()
    frozen=sealed();identity,_=get(W/'mapping.pkl');meta,ch,act=get(OLD/'policy.pkl')
    gt=get(OLD/'val_labels/gt.pkl')[0]
    j=0;cross=Counter();audit=defaultdict(Counter);filt=defaultdict(Counter);tot=defaultdict(Counter)
    inst=defaultdict(set);ex={};edges=[];random_data=[];budget=Counter()
    for sc,seq in scenes():
        ledger=[];truth={}
        for a,(t,p,ys) in seq:
            for b,y in enumerate(ys):
                z,d,au,r,N=frozen[j];c=C[b];log=sc['log'];off=meta[j][3]
                assert {h:set(v) for h,v in y['near'].items()}==N
                S={h for h in N if a['scores_3d'][h]>=.2}
                gg=[g for g in gt[t] if g.detection_name==c]
                for g,u in enumerate(y['uid']):
                    truth[t,u]=(identity[u],b,y['future'][g],y['far'][g],y['crowd'][g],y['low'][g])
                    for l,m in zip(GROUP,masks(y)):
                        if m[g]:inst[c,l].add(identity[u])
                mats={R:distort(a,y,gg,R) for R in ('','R0','R1')}
                cache={}
                for R,mat in mats.items():
                    cache[R,-1,False]=evaluate_one(a,b,y,N,S,None,False,mat,None)
                base=cache['',-1,False][0]
                assert np.array_equal(counts(cache['',-1,False][1]),y['count'])
                z=dict(z,A0=-1,P8=-1)
                best=0
                for h,(i,k) in enumerate(y['act']):
                    if i not in N or k not in N:continue
                    m=match(y['near'],mats[''][0],swap(a['scores_3d'],(i,k)))
                    diff=counts(m)-y['count']
                    assert np.array_equal(diff,y['delta'][h]) and diff[0]==-diff[2]
                    budget['pass_actions']+=1
                    if diff[2]<=0 and diff[1]-.5*diff[2]>best:
                        best=diff[1]-.5*diff[2];z['P8']=off+h
                for seed in '01':
                    for name,key in [('R','A0'),('JR','B1'+seed),('RB','B2'+seed),('RP','P4'+seed)]:z[name+seed]=z[key]
                for key,num in z.items():
                    R='R'+key[-1] if key.startswith(('R','JR')) else ''
                    ordered=key.startswith(('B4','ordered')) and num>=0
                    mark=R,num,ordered
                    if mark not in cache:
                        cache[mark]=evaluate_one(a,b,y,N,S,tuple(act[num]),ordered,mats[R],cache[R,-1,False][1])
                    v,m,ev=cache[mark];baseR=cache[R,-1,False][0]
                    if num>=0 and not R and not ordered:
                        assert np.array_equal(counts(m)-y['count'],y['delta'][num-off])
                    if not key.startswith(('B1','LB1','QB1','JR')):
                        assert v['effective']==base['effective'] and v['TP']+v['FP']==base['effective']
                        budget['strict_checks']+=1
                    assert v['K']==base['K']
                    tot[key,log,c].update(v)
                    if num<0:continue
                    i,k=act[num];detail=dict(t=t,cls=c,policy=key,index=num,ids=[int(a['instance_ids'][h]) for h in (i,k)],**ev)
                    detail['uid']=y['uid'];ledger.append(detail)
                    cross[key,c,ev['donor'],ev['challenger'],ev['donor_hit'],ev['challenger_hit'],bool(v['all_new_none']),
                          ev['new_other'],bool(v['lost']),bool(ev['center_chain']),bool(ev['hit_chain'])]+=1
                    if key.startswith(('B1','LB1','QB1')):
                        delta={q:v[q]-base[q] for q in ['H','FP','TP','duplicate','other','effective']}
                        filt[key,c,ev['status']].update(count=1,**delta)
                    if not key.startswith('B2'):continue
                    seed=key[-1];T=(S-{k})|{i};keep=z['P4'+seed]>=0
                    stat=audit[seed,c]
                    stat.update(n=1,possible=r[0],edges=r[1],modified=r[2],modified_frame=int(r[2]>0),
                        changed=int((z['broken'+seed]>=0)!=keep),unknown=int(au[seed][3]),kept=int(keep),
                        avoided=int(not keep)*v['lost'],forgone=int(not keep)*v['new'])
                    for prefix,h in [('in',i),('out',k)]:
                        stat[prefix+('_empty' if not N[h] else '_singleton' if len(N[h])==1 else '_ambiguous')]+=1
                    stat[au[seed][2]]+=1
                    if b:
                        for g in ev['changes'][1]:
                            if y['crowd'][g]:
                                evidence_counts,slots=evidence(a,y,g,N,S,T,i,k)
                                stat.update(evidence_counts)
                                if slots:edges.append((t,seed,num,slots))
                    random_data.append((seed,log,c,d[seed],keep,{q:v[q]-base[q] for q in v}))
                    for name,ok in [('recovery',not b and v['far_new_none']),('loss',b and v['dense_lost_none']),
                                    ('ambiguous',b and len(N[k])>1),('counter',not keep and v['new']>v['lost'])]:
                        if ok and name not in ex:ex[name]=(t,key,i,k,S,N,y['xy'],a['boxes_3d'][:,:2],v['new'],v['lost'])
                j+=1
        dump(sc['scene']+'.pkl',(ledger,truth))
        print(sc['scene'],j)
    dump('total.pkl',(tot,inst));dump('random.pkl',random_data);dump('examples.pkl',ex);dump('edges.pkl',edges)
    save('checks',budget)
    table('identity_support',[dict(seed=k,cls=c,**v) for (k,c),v in audit.items()])
    table('action_cross_table',[dict(zip('policy cls donor challenger donor_hit challenger_hit recovered_missing new_other lost center_chain hit_chain'.split(),k),n=n) for k,n in cross.items()])
    table('filter',[dict(policy=k,cls=c,status=l,**v,epa=(v['H']-.5*v['FP'])/(72286 if c=='car' else 23500)) for (k,c,l),v in filt.items()])

def random_controls(tot,data):
    rnd=np.random.default_rng(0);summary=[];per=[];distribution=[]
    for arm in ['random','strat']:
        for k in '012':
            for c in C:
                sim=np.zeros((200,3));n=fixed=0;var=np.zeros(200)
                for log in sorted({l for _,l,_ in tot}):
                    records=[r for r in data if r[:3]==(k,log,c)]
                    groups=defaultdict(list)
                    for j,row in enumerate(records):groups[row[3] if arm=='strat' else None].append(j)
                    mask=np.zeros((200,len(records)),bool)
                    for ids in groups.values():
                        m=sum(records[i][4] for i in ids)
                        n+=len(ids)
                        if not m or m==len(ids):fixed+=len(ids)
                        for row in mask:row[rnd.permutation(ids)[:m]]=True
                    base=tot['A0',log,c];r=base.copy()
                    for i,v in enumerate(mask.mean(0)):r.update({a:b*v for a,b in records[i][-1].items()})
                    assert np.all(mask.sum(1)==tot['P4'+k,log,c]['accepted'])
                    tot[arm+k,log,c]=r
                    mat=np.array([[a[-1][q] for q in ('H','FP','path')] for a in records],float).reshape(-1,3)
                    sim+=mask@mat
                    per.append(dict(policy=arm,seed=k,cls=c,log=log,n=len(records),unique=len(np.unique(mask,axis=0)),**{q:r[q] for q in ['accepted','H','FP','path','all_GT','dense_H','far_H']}))
                    var+=mask@rnd.normal(size=len(records))
                den=sum(tot['A0',log,c]['all_GT'] for log in set(l for _,l,_ in tot))
                v=(sim[:,0]-.5*sim[:,1])/den
                for i,x in enumerate(v):distribution.append(dict(policy=arm,seed=k,cls=c,draw=i,dEPA=x,dH=sim[i,0],dFP=sim[i,1],dPath=sim[i,2]))
                summary.append(dict(policy=arm,seed=k,cls=c,n=n,fixed=fixed/n,unique=len(np.unique(var)),mean=v.mean(),lo=np.quantile(v,.025),hi=np.quantile(v,.975)))
    table('negative_controls',summary);table('random_by_log',per);table('random_distribution',distribution)
def stats():
    tot,inst=get(W/'total.pkl')
    random_controls(tot,get(W/'random.pkl'))
    logs=sorted({l for _,l,_ in tot});keys=sorted({k for k,_,_ in tot})
    assert len(logs)==18
    rng=np.random.default_rng(0)
    weights=np.vstack([np.ones(18),1-np.eye(18),[np.bincount(i,minlength=18) for i in rng.integers(18,size=(5000,18))]])
    point={};boot={};trans=[];bud=[];aggregate={};controls=[]
    def rate(n,d):return np.divide(n,d,out=np.full_like(n,np.nan,dtype=float),where=d!=0)
    for k in ['A0']+[v for v in keys if v!='A0']:
        for c in C:
            records=[tot[k,l,c] for l in logs]
            r=Counter()
            for v in records:r.update(v)
            aggregate[k,c]=r
            base=aggregate['A0',c]
            assert r['K']==base['K'] and abs(r['TP']+r['FP']-r['effective']) < (1e-8 if k.startswith(('random','strat')) else 1e-12),(k,c,r['TP']+r['FP']-r['effective'])
            assert r['H']-r['all_base']==r['new']-r['lost'] or abs(r['H']-r['all_base']-r['new']+r['lost'])<1e-6
            f=lambda a:np.array([v[a] for v in records])
            weighted=lambda a:weights@f(a)
            h=weighted('H');fp=weighted('FP');gt=weighted('all_GT')
            boot[k,c]=(h-.5*fp)/gt
            boot[k,c+'_path']=rate(weighted('path'),weighted('full'))
            for l in GROUP:
                gt0=r[l+'_GT']
                boot[k,c+'_'+l]=1000*rate(weighted(l+'_H'),weighted(l+'_GT'))
                counts0={q:r[l+'_'+q] for q in ['GT','frames','swaps','base','H','new','lost','new_none','new_endpoint','new_blocked','lost_none','lost_endpoint','lost_blocked']}
                for sign in ['new','lost']:assert abs(sum(counts0[sign+'_'+w] for w in ['none','endpoint','blocked'])-counts0[sign])<1e-6
                trans.append(dict(policy=k,cls=c,group=l,logs=int((f(l+'_GT')>0).sum()),instances=len(inst[c,l]),
                    net=counts0['new']-counts0['lost'],retention=1-counts0['lost']/max(1,counts0['base']),
                    added_per_k=1000*counts0['new']/gt0,lost_per_k=1000*counts0['lost']/gt0,**counts0))
            boot[k,c+'_gap']=boot[k,c+('_far' if c=='car' else '_dense')]-boot[k,c+('_near' if c=='car' else '_sparse')]
            dH=r['H']-base['H'];df=r['FP']-base['FP']
            ref=aggregate.get(('B2'+k[-1],c),r)
            bud.append(dict(policy=k,cls=c,GT=r['all_GT'],EPA=boot[k,c][0],coverage=boot[k,c+'_path'][0],
                dH=dH,dFP=df,H_contrib=dH/r['all_GT'],FP_contrib=-.5*df/r['all_GT'],accept_frames=r['accepted']/6019,
                veto_rate=1-r['accepted']/ref['accepted'] if k.startswith(('P','ordered','random','strat','broken','near','one','original','conservative')) and len(k)>2 and ref['accepted'] else '',
                commonADE_before=r['ade_before']/r['shared'],commonADE_after=r['ade_after']/r['shared'],
                **{q:r[q] for q in ['accepted','K','effective','TP','FP','duplicate','other','H','new','lost','rematched','center_added','center_lost','center_changed','no_future','full','path','capacity','shared']}))
        for suffix in ('','_path'):boot[k,'macro'+suffix]=(boot[k,'car'+suffix]+boot[k,'pedestrian'+suffix])/2
    table('budget_by_class',bud);table('gt_transition',trans)
    out=[];loo=[]
    def series(a,i):return a if a in ['A0','P8','raw'] else a+str(i)
    comparisons=[('P4',s) for s in ['B2','A0','P2','P3','P7','random','strat','broken']]+[(s,'A0') for s in
        ['B1','B2','B3','B4','P2','P3','P5','P45','P6','P7','random','strat','P8','LB2','QB2','raw','original','near','one','conservative','broken']]+[(s,'B2') for s in ['near','conservative','one','original','P2','P3','P5','broken']]+[('ordered','B4'),('LP4','LB2'),('QP4','QB2'),('RP','RB'),('JR','R')]
    for x,y in comparisons:
        for metric in ['macro','car','pedestrian','macro_path','car_path','pedestrian_path','car_far','pedestrian_dense','car_gap','pedestrian_gap']:
            v=np.array([boot[series(x,i),metric]-boot[series(y,i),metric] for i in range(2 if x in ('RP','JR') else 3)])
            for i,a in enumerate([*v,v.mean(0)]):
                label=str(i) if i<len(v) else 'mean'
                lo,hi=np.nanquantile(a[19:],[.025,.975])
                out.append(dict(pair=x+'-'+y,metric=metric,seed=label,delta=a[0],lo=lo,hi=hi,invalid=np.isnan(a[19:]).sum(),seed_min=v[:,0].min(),seed_max=v[:,0].max(),loo_min=np.nanmin(a[1:19]),loo_max=np.nanmax(a[1:19])))
                if label=='mean':loo.extend(dict(pair=x+'-'+y,metric=metric,exclude=l,delta=z) for l,z in zip(logs,a[1:19]))
    table('paired_ci',out);table('leave_one_log_out',loo)
    summaries=[]
    for key in ['A0','B1','B2','B3','B4','P2','P3','P4','P5','P45','P6','P7','strat','random','near','conservative','original','broken','one','ordered','P8','raw','LB1','LB2','LB3','LP4','QB1','QB2','QB3','QP4','R','JR','RB','RP']:
        for i in range(2 if key in ('R','JR','RB','RP') else 1 if key in ('A0','P8','raw') else 3):
            k=series(key,i)
            summaries.append(dict(policy=k,**{m:boot[k,m][0] for m in ('car','pedestrian','macro','car_path','pedestrian_path','macro_path')},
               **{c+'_delta_'+q:aggregate[k,c][q]-aggregate['A0',c][q] for c in C for q in ['H','FP','effective','far_H','dense_H','path','duplicate','other']}))
    table('oracle_policy',summaries)
    table('ambiguity',[r for r in summaries if r['policy'].startswith(('P4','conservative','near','one','original','broken','B2'))])
    checks={}
    for k,v in read(D/'native.json').items():
        for c in C:
            r=aggregate[k,c]
            assert v['counts'][c]==[r['H'],r['FP'],r['all_GT']]
            checks[k+'_'+c]=abs(v['metrics'][c+'_EPA']-boot[k,c][0])
    prior={r['model']:r for r in rows('metrics',PRE)}
    for key,prefix in [('B1','J'),('QB1','Q'),('LB1','L'),('R','R'),('JR','JR')]:
        for i in ('01' if key in ('R','JR') else '012'):
            for c in C:
                r=aggregate[key+i,c];old=prior[prefix+i]
                for q in ('H','FP','duplicate','other','effective','K','unique_path'):
                    assert r[q if q!='unique_path' else 'path']==int(old[c+'_'+q]),(key,i,c,q)
    for k in '012':
        for c in C:
            for q in ['H','FP','effective']:
                parts={v['status']:int(v[q]) for v in rows('filter') if v['policy']=='B1'+k and v['cls']==c}
                assert sum(parts.values())==aggregate['B1'+k,c][q]-aggregate['A0',c][q]
                assert parts['pass']==aggregate['B2'+k,c][q]-aggregate['A0',c][q]
    assert len(checks)==20 and max(checks.values())<=1e-8
    save('parity',dict(errors=checks,integer_equal=True,old_anchors=True,filter_partition=True,**read(D/'checks.json')))
    print('parity OK')
def edge_check():
    import torch
    from reproduction.facs_learn import Head,view
    norm=torch.load(OLD/'norm.pt',map_location='cpu',weights_only=True)
    tasks=get(W/'edges.pkl')
    meta,ch,act=get(OLD/'policy.pkl')
    pred=get(OLD/'predictions.pkl')
    out=[]
    for sc in read(PRE/'split_manifest.json'):
        if sc['role']!='val':continue
        for x in get(OLD/'val_inputs'/(sc['scene']+'.pkl')):
            if not x:continue
            for t,k,q,slots in tasks:
                if x['t']!=t:continue
                row=next(j for j,m in enumerate(meta) if m[0]==t and m[2]==1)
                idx=np.arange(meta[row][3],meta[row][3]+meta[row][4])
                pos=q-meta[row-1][3]
                assert np.array_equal(x['act'][pos],act[q])
                v={a:torch.from_numpy(x[a]) for a in ['N','I','X','E','J','Z']}
                for key in 'XEJZ':
                    mu,std=norm[key];v[key]=((v[key]-mu)/std).clamp(-10,10)
                model=Head().eval().requires_grad_(False)
                model.load_state_dict(torch.load(OLD/('J'+k+'.pt'),weights_only=True,map_location='cpu'))
                xx,e=view(v,'J')
                full=model(xx,e,v,slice(None)).numpy()
                start=meta[row-1][3]
                assert np.allclose(full,pred['J'+k][start:start+len(full)],atol=1e-5)
                valid=np.flatnonzero(x['I'][pos,1]>=0).tolist()
                for tag0,sel in [('target',slots),('random',random.Random('0'+t+k).sample(valid,len(slots)))]:
                    modified=v['I'].clone();modified[pos,1,sel]=-1
                    alt=model(xx,e,dict(v,I=modified),slice(None)).numpy()
                    pi=pred['J'+k][idx].copy()
                    pi[q-idx[0]]+=alt[pos]-full[pos]
                    decision=choose(pi,np.arange(len(pi)),0,.1)
                    out.append(dict(seed=k,case=tag0,slots=str(sel),neighbors=len(valid),old=q,
                        new=-1 if decision<0 else idx[decision],before=full[pos,0]-.5*full[pos,1],after=alt[pos,0]-.5*alt[pos,1]))
    table('edge_mask',out)
def detail():
    frozen=sealed()
    aggregate=defaultdict(Counter);tests=0;index=0
    for sc,seq in scenes():
        ledger,truth=get(W/(sc['scene']+'.pkl'))
        by=defaultdict(list)
        for rec in ledger:
            if rec['policy'].startswith(('B1','B2','P4')):by[rec['t'],rec['cls']].append(rec)
        for a,(t,p,ys) in seq:
            for b,y in enumerate(ys):
                base=y['count']
                for rec in by[t,C[b]]:
                    i,j=rec['pair'];u=rec['index']
                    label='duplicate' if rec['donor']=='duplicate' else 'other'
                    e=aggregate[rec['policy'],C[b],label]
                    m=match(y['near'],restore(y,'end'),swap(a['scores_3d'],(i,j)))
                    dt=counts(m)-base
                    assert np.array_equal(dt,y['delta'][np.flatnonzero((y['act']==[i,j]).all(1))[0]])
                    add,lost=rec['changes'][:2]
                    e.update(actions=1,H=dt[1],FP=dt[2],duplicate=dt[3],other=dt[4],far_add=sum(y['far'][g] for g in add),
                        far_lost=sum(y['far'][g] for g in lost),far_missing=sum(y['far'][g] and rec['why'][g]=='none' for g in add),
                        dense_add=sum(y['crowd'][g] for g in add),dense_lost=sum(y['crowd'][g] for g in lost),
                        capacity_down=int(capacity(y['near'],{r for r in y['near'] if a['scores_3d'][r]>=.2},y['ng'])>
                           capacity(y['near'],{r for r in y['near'] if swap(a['scores_3d'],(i,j))[r]>=.2},y['ng'])))
                    tests+=1
                index+=1
    table('donor',[dict(policy=k,cls=c,donor=l,**v) for (k,c,l),v in aggregate.items()])
    print('checked',tests)
    edge_check()
def supplementary():
    data=get(W/'random.pkl');tot,inst=get(W/'total.pkl')
    reports=[];sources=defaultdict(Counter);cases=defaultdict(set)
    frozen=sealed()
    meta,_,_=get(OLD/'policy.pkl')
    q={(t,C[b]):i for i,(t,l,b,*_) in enumerate(meta)}
    detail=defaultdict(Counter)
    for sc in read(PRE/'split_manifest.json'):
        if sc['role']!='val':continue
        events,truth=get(W/(sc['scene']+'.pkl'))
        for ev in events:
            pol=ev['policy']
            if not pol.startswith(('B1','B2','P4','P3','P6')):continue
            t=ev['t'];c=ev['cls'];u=ev['uid'];k=pol[-1];i,j=ev['pair']
            z,_,_,_,N=frozen[q[t,c]]
            r=detail[pol,c]
            r.update(actions=1,valid=int(i in N and j in N),ambiguous=int(i in N and j in N and (len(N[i])>1 or len(N[j])>1)),changed=int(bool(ev['hit_chain'])))
            for sign,gs in zip(['new','lost'],ev['changes']):
                for g in gs:
                    key=t,u[g];identity,b,f,far,dense,low=truth[key]
                    cases[pol,c,sign].add(identity)
                    if (b and dense) or (not b and far):
                        sources[pol,c,ev['status'],sign].update(n=1,**{ev['why'][g]:1})
    for (p,c),r in detail.items():
        reports.append(dict(policy=p,cls=c,**r,ambiguous_rate=r['ambiguous']/max(1,r['valid']),
                            unique_instances_new=len(cases[p,c,'new']),unique_instances_lost=len(cases[p,c,'lost'])))
    table('instances',reports)
    table('sources',[dict(policy=p,cls=c,status=v,sign=w,**r) for (p,c,v,w),r in sources.items()])
    # Validate randomized selection delta aggregation against an explicit locked subset.
    for k in '012':
        for c in C:
            for l in set(x[1] for x in data):
                delta=Counter()
                for seed,log,b,_,keep,row in data:
                    if (k,c,l)==(seed,b,log) and keep:delta.update(row)
                for key in ['H','FP','path','dense_H','far_H','capacity']:
                    assert tot['A0',l,c][key]+delta[key]==tot['P4'+k,l,c][key]
    checks=read(D/'parity.json');checks['fast_vs_full_P4']=True;save('parity',checks)
def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    def finish(f,file):
        f.tight_layout();f.savefig(D/(file+'.png'),dpi=145,bbox_inches='tight');plt.close(f)
    v=rows('budget_by_class')
    f,axes=plt.subplots(1,3,figsize=(10,3.3))
    for ax,col in zip(axes,['dH','dFP','EPA']):
        for j,c in enumerate(C):
            subset=[r for r in v if r['cls']==c]
            base=float(next(r[col] for r in subset if r['policy']=='A0'))
            x=np.arange(3)
            y=[np.mean([float(r[col])-base for r in subset if r['policy'].startswith(k)]) for k in ('B1','B2','B3')]
            ax.bar(x+(j-.5)*.36,y,.36,label=c,color=['#21786a','#bd5c35'][j])
            ax.axhline(0,c='black',lw=.5);ax.set_title(col+' vs A0');ax.set_xticks(x,['B1','B2','B3'])
    axes[0].legend();finish(f,'budget')
    f,axes=plt.subplots(1,2,figsize=(9,3.3))
    for ax,c,g,sign in zip(axes,C,['far','dense'],['new','lost']):
        subset=[r for r in rows('gt_transition') if r['cls']==c and r['group']==g and r['policy'].startswith('B2')]
        bottom=np.zeros(3)
        for suffix,color in zip(['none','endpoint','blocked'],['#207867','#d99142','#536996']):
            vals=[int(r[sign+'_'+suffix]) for r in subset]
            bars=ax.bar(range(3),vals,bottom=bottom,color=color,label=suffix);bottom+=vals
        ax.set_xticks(range(3),['seed 0','seed 1','seed 2']);ax.set_title(g+' '+c+' | '+sign)
    axes[1].legend(loc='center left',bbox_to_anchor=(1,.5));finish(f,'sources')
    f,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,c in zip(axes,C):
        names=['B2','P2','P3','P4','P5','P7','random','strat','broken']
        for j,name in enumerate(names):
            r=next(v for v in rows('paired_ci') if v['metric']==c and v['pair']==name+'-A0' and v['seed']=='mean')
            ax.plot([float(r['lo']),float(r['hi'])],[j,j],color='#506d90',lw=2)
            ax.scatter(float(r['delta']),j,color='#bf592e',zorder=3)
        ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.axvline(0,c='black',lw=.7);ax.set_title(c+' EPA vs A0 | 95% paired CI')
    finish(f,'policies')
    f,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,(title,(t,k,i,j,S,N,gt,xy,add,lost)) in zip(axes.flat,get(W/'examples.pkl').items()):
        keep=sorted(S-{j})
        for r in [*keep,i,j]:
            for g in N[r]:ax.plot(*np.stack([xy[r],gt[g]]).T,color='#617494',lw=1.3)
        for label,p,col,m in [('GT',gt,'black','x'),('retained',xy[keep],'#7594b4','.'),('donor',xy[[j]],'#bc502f','s'),('challenger',xy[[i]],'#008372','^')]:
            ax.scatter(*p.T,marker=m,color=col,label=label,s=47)
        u,v=xy[[i,j]].mean(0);r=max(abs(xy[i]-xy[j]))/2+4
        ax.set(xlim=(u-r,u+r),ylim=(v-r,v+r),aspect='equal')
        ax.set_title(f'{title} | {t[:8]} · {k} · +{add}/−{lost}')
    axes[0,1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1))
    finish(f,'examples')
def report():
    supplementary();figures()
def finalize():
    import psutil
    tot,inst=get(W/'total.pkl')
    summaries=[]
    for a in ['A0','B1','B2','B3','B4','P2','P3','P4','P5','P45','P6','P7','strat','random','near','conservative','original','broken','one','ordered','P8','raw','LB1','LB2','LB3','LP4','QB1','QB2','QB3','QP4','R','JR','RB','RP']:
        group=[r for r in rows('oracle_policy') if r['policy']==a or r['policy'][:-1]==a]
        out={m:np.mean([float(r[m]) for r in group]) for m in group[0] if m!='policy'}
        for c in C:
            v=[r for r in rows('budget_by_class') if r['cls']==c and r['policy'] in [u['policy'] for u in group]]
            for m in ['GT','TP','H','FP','duplicate','other','new','lost','K','effective','accepted','accept_frames','path','full']:
                out[c+'_mean_'+m]=np.mean([float(r[m]) for r in v])
        summaries.append(dict(policy=a,**out))
    table('summary',summaries)
    table('log_counts',[dict(policy=a,log=l,cls=c,**{k:v[k] for k in ['H','FP','all_GT','full','path','dense_H','dense_GT','far_H','far_GT','accepted','duplicate','other']}) for (a,l,c),v in tot.items()])
    v=rows('identity_support')
    table('evidence',[dict(seed=r['seed'],event=q,count=r[q],rate=float(r[q])/float(r['E1'])) for r in v if r['cls']=='pedestrian' for q in list(r)[list(r).index('E1'):]])
    manifest=dict(base=read(D/'config.json')['base'],protocol='ed072da9788a1724d33d551eef39e40b8ca528d4',source_manifest_sha=sha(PRE/'experiment_manifest.json'),
        code_sha=sha(Path(__file__)),cache=str(OLD),local=str(W),seal=read(D/'seal.json'),training=0,backbone_forwards=0,
        aliases=dict(B0='A0',P0='A0',P1='B2'),files={p.name:sha(p) for p in W.glob('*.pkl')})
    save('manifest',manifest)
    times={};rss=[]
    for p in W.glob('*.log'):
        lines=p.read_text().splitlines()
        times[p.stem]=[l.split('): ')[-1] for l in lines if 'Elapsed' in l]
        rss.extend(int(l.split()[-1]) for l in lines if 'Maximum resident' in l)
    save('resource_summary',dict(system_ram=psutil.virtual_memory().total,work_free=shutil.disk_usage('.').free,home_free=shutil.disk_usage(W).free,
        max_single_job_rss_KiB=max(rss),elapsed_per_attempt=times,asset_bytes=sum(p.stat().st_size for p in W.iterdir()),
        execution='CPU',threads=1,training=0,backbone=0))
    assert read(D/'parity.json')['integer_equal']
    for k,c,g in [('car',438,392),('pedestrian',-215,-205)]:
        a=[r for r in rows('oracle_policy') if r['policy'].startswith('B1')]
        assert sum(int(r[k+'_delta_H']) for r in a)==c
        assert sum(int(r[k+'_delta_'+('far_H' if k=='car' else 'dense_H')]) for r in a)==g
    print('verified')


if __name__=='__main__':
    commands={f.__name__:f for f in (units,seal,native_check,replay,stats,detail,report,finalize)}
    for stage in sys.argv[1:] or ['units']:
        commands[stage]()
