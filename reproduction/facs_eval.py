"""Score swaps only on private motion rows. Cache equivalent frame decisions."""
from reproduction.facs_match import *
import copy
def rerank(a,b,kind):
    s,c=a['scores_3d'],a['labels_3d']
    z=s.copy()
    for l in np.unique(c[cls(c)==b]):
        ix=np.flatnonzero((c==l)&((s>=.2) if kind=='order' else True))
        z[ix[np.argsort(-a['p'][ix],kind='stable')]]=np.sort(s[ix])[::-1]
    return z

def report(a,y,b,z,ref,alt=None):
    n=y['ng'];s=a['scores_3d']
    loc=list(y['near'])
    d=restore(y,'dist');end=restore(y,'end');ade=restore(y,'ade');path=restore(y,'path')
    if alt:
        gg,arr=alt
        for i,j in zip(*np.where(d<2)):
            if y['future'][j]:
                dist=np.linalg.norm(arr[i,:,:y['future'][j]]-gg[j].traj,axis=2)
                end[i,j]=dist[:,-1].min();ade[i,j]=dist.mean(1).min();path[i,j]=dist.max(1).min()
    m=match(y['near'],end,z)
    ct,hit,fp,dup=m
    old,prev=y['base'][:2]
    add,lost,move,ac,lc,mc=changed(y['base'],m)
    sel=np.flatnonzero((z>=.2)&(cls(a['labels_3d'])==b))
    full=y['future']==12
    use=d[sel]<2
    r=Counter(GT=n,TP=len(ct),H=len(hit),FP=fp,duplicate=dup,other=fp-dup,K=len(sel),effective=len(ct)+fp,
          added=len(add),lost=len(lost),kept=len(prev)-len(lost),rematch=len(move),center_add=len(ac),center_lost=len(lc),
          strong_lost=sum(s[prev[g]]>=.4 for g in lost),no_center_add=sum(not y['seen'][g] for g in add),
          near_miss_add=sum(y['seen'][g] for g in add),center_failed_add=sum(g in old for g in add),
          no_future=(y['future']==0).sum(),partial=((y['future']>0)&~full).sum(),full=full.sum(),
          empty_tp=sum(y['future'][g]==0 for g in ct),partial_tp=sum(0<y['future'][g]<12 for g in ct),
          full_hit=sum(full[g] for g in hit),unique_path=cover(use&(path[sel]<=2)&full),
          unique_end=cover(use&(end[sel]<2)),strict_gt=y['strict'].sum(),strict_hit=sum(y['strict'][g] for g in hit))
    for t in (1,2,4):r['end'+str(t)]=cover(use&(end[sel]<t)&full)
    for key,mask in [('far',y['far']),('low',y['low']),('crowd',y['crowd']),('missing',(y['future']>0)&~y['seen'])]:
        r[key+'_gt']=mask.sum();r[key+'_hit']=sum(mask[g] for g in hit)
        r[key+'_lost']=sum(mask[g] for g in lost);r[key+'_added']=sum(mask[g] for g in add)
    r['dup_removed']=sum(i not in ct.values() and z[i]<.2<=s[i] and i not in old.values() and bool(y['near'][i]) for i in loc)
    r['merge_proxy']=sum(any(g!=h and np.linalg.norm(y['xy'][g]-y['xy'][h])<2 and d[ct[h],g]<2 for h in ct) for g in lc)
    for name,A,B in [('shared',ct.keys()&old.keys(),None),('recovered',ac,None),('dropped',lc,None),
                     ('hit_gain',add,hit),('hit_loss',lost,prev)]:
        for g in A:
            if not y['future'][g]:continue
            r[name]+=1
            for prefix,M,pool in [('old',prev if B is not None else old,ref),('new',hit if B is not None else ct,(ade,end,path))]:
                if g in M:
                    for label,mat in zip(('ADE','FDE','MR'),pool):
                        v=mat[M[g],g]
                        r[name+'_'+prefix+'_'+label]+=float(v>2 if label=='MR' else v)
    return r

def run():
    meta,chosen,acts=get(W/'policy.pkl')
    lock=read(D/'lock.json')
    main=['A0','R0','R1','order']+list(lock['policies'])
    names=main+[k for k in chosen if k not in main and (not k.endswith('_fixed') or k[:-6] in main)]
    for arm in ('Q','J'):
        for i in range(3):names.append(arm+str(i)+'_set')
    for i in range(2):names.append('JR'+str(i))
    gt,cfg,tokens=get(W/'val_labels/gt.pkl')
    stats=defaultdict(Counter);edits=defaultdict(dict);examples={};checks=0
    j=0;pool={};trajectories={}
    for sc,block in blocks('val'):
        for a,(t,pr,ys) in zip(block,get(W/'val_labels'/(sc['scene']+'.pkl')),strict=True):
            assert a['t']==t
            pool[t]=[p for p in pr if p.detection_name in C]
            trajectories[t]={p.row:(a['R0'][p.row].copy(),a['R1'][p.row].copy()) for p in pool[t]}
            s=a['scores_3d'];c=a['labels_3d']
            for b,y in enumerate(ys):
                assert meta[j][0]==t and meta[j][2]==b
                ref=[restore(y,k) for k in ('ade','end','path')]
                cache={}
                for name in names:
                    key=name[:2] if name.endswith('_set') else name
                    if key.startswith('JR'):key='J'+key[-1]
                    ix=chosen[key][j] if key in chosen else -1
                    R=int(name[-1]) if name.startswith(('R','JR')) else -1
                    cid=(ix,name if name in ('wide','order') else ('set' if ix>=0 and name.endswith('_set') else ''),R)
                    if cid not in cache:
                        z=s
                        if name in ('wide','order'):z=rerank(a,b,name)
                        if ix>=0:
                            pair=acts[ix]
                            assert np.array_equal(y['act'][ix-meta[j][3]],pair)
                            z=swap(s,pair,c if name.endswith('_set') else None)
                        diff=np.flatnonzero(z!=s)
                        for l in np.unique(c[diff]):assert np.array_equal(np.sort(z[c==l]),np.sort(s[c==l]))
                        alt=([g for g in gt[t] if g.detection_name==C[b]],a['R'+str(R)]) if R>=0 else None
                        r=report(a,y,b,z,ref,alt)
                        if R<0 and ix>=0 and not name.endswith('_set'):
                            assert np.array_equal([r['TP'],r['H'],r['FP'],r['duplicate'],r['other']],y['count']+y['delta'][ix-meta[j][3]])
                        cache[cid]=r,{int(i):float(z[i]) for i in diff}
                    r,change=cache[cid]
                    if change:edits[name].setdefault(t,{}).update(change)
                    stats[name,sc['log'],C[b]].update(r)
                    checks+=1
                    if name in ('J0','J1','J2') and ix>=0:
                        case='gain' if r['added']>r['lost'] else 'loss' if r['added']<r['lost'] else 'flat'
                        if (C[b],case) not in examples:
                            pair=acts[ix]
                            examples[C[b],case]=dict(token=t,scene=sc['scene'],model=name,pair=pair.tolist(),score=s[pair].tolist(),
                                gt=y['xy'],boxes=a['boxes_3d'][pair,:2],trajs=a['trajs_3d'][pair],add=r['added'],loss=r['lost'])
                j+=1
        print(sc['scene'],j)
    assert j==len(meta)
    for seed in '01':assert edits['JR'+seed]==edits['J'+seed]
    put(W/'stats.pkl',stats);put(W/'examples.pkl',examples)
    put(W/'native.pkl',(pool,trajectories,dict(edits),main,names))
    save(D/'budget.json',dict(frame_class_checks=checks,violations=0))
    table('logs',[dict(model=k,log=l,cls=c,**v) for (k,l,c),v in stats.items()])

def score():
    from nuscenes.eval.common.data_classes import EvalBoxes
    pool,trajectories,edits,main,names=get(W/'native.pkl')
    gt,cfg,tokens=get(W/'val_labels/gt.pkl')
    stats=get(W/'stats.pkl')
    archive=W/'scores.json'
    done=read(archive) if archive.exists() else {}
    for name in main+[k for k in names if k.endswith('_set') or k.startswith('JR') or k in ('dedup_fixed','raw_fixed','linear_fixed')]:
        start=time.time()
        changes=edits.get(name,{})
        R=int(name[-1]) if name.startswith(('R','JR')) else -1
        key=hashlib.sha256(pickle.dumps((changes,R))).hexdigest()
        if name in done and done[name]["key"]==key:continue
        alias=next((k for k,r in done.items() if r['key']==key),None)
        if alias:metrics=done[alias]['metrics']
        else:
            pred=EvalBoxes()
            for t in tokens:
                boxes=[]
                for p in pool[t]:
                    s=changes.get(t,{}).get(p.row,p.detection_score)
                    if s<.2:continue
                    if R>=0 or s!=p.detection_score:
                        p=copy.copy(p);p.detection_score=s
                        if R>=0:p.traj=trajectories[t][p.row][R]
                    boxes.append(p)
                pred.add_boxes(t,boxes)
            metrics=native(gt,pred,cfg)
            del pred
        for c in C:
            total=Counter()
            for (k,l,b),v in stats.items():
                if k==name and b==c:total.update(v)
            assert metrics[c+'_EPA']==(total['H']-.5*total['FP'])/total['GT']
        done[name]=dict(metrics=metrics,key=key,alias=alias,seconds=time.time()-start)
        save(archive,done);print(name,metrics['car_EPA'],metrics['pedestrian_EPA'],done[name]['seconds'])
    save(D/'native.json',{k:v for k,v in done.items() if k in names})
if __name__=='__main__':(score if 'score' in sys.argv else run)()
