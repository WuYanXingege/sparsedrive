"""Offline native GT token events and exact paired coverage counts."""
import csv,json,pickle
from collections import Counter,defaultdict
from scipy.optimize import linear_sum_assignment
from reproduction.fgd_eval import W,D,read,save,details,ALL,MAIN,TESTS,np
from reproduction.omsia_stats import C
from projects.mmdet3d_plugin.datasets.evaluation.motion.motion_utils import prediction_metrics,traj_fde
from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import get_T_global
from nuscenes.eval.common.utils import center_distance


def table(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def get(file):
    with open(W/file,'rb') as f: return pickle.load(f)


def tokens(gt):
    root=W.parent/'pnp_full_validation_v1/nuscenes/v1.0-trainval'
    annotations={(v['sample_token'],tuple(v['translation']),tuple(v['size']),tuple(v['rotation'])):
                 (v['token'],v['instance_token'],int(v['visibility_token'])) for v in read(root/'sample_annotation.json')}
    samples={v['token']:v for v in read(root/'sample.json')}
    prev={}
    for t in gt.sample_tokens:
        prev[t]=[]
        q=t
        for _ in range(4):
            q=samples[q]['prev']
            if not q: break
            assert samples[q]['scene_token']==samples[t]['scene_token']
            prev[t].append(q)
        for g in gt[t]:
            g.uid,g.track,g.vis=annotations[t,tuple(g.translation),tuple(g.size),tuple(g.rotation)]
    return prev


def assign(gt,pred,c,curve=False):
    events={}
    counts=Counter()
    rank=[]
    for t in gt.sample_tokens:
        g=[v for v in gt[t] if v.detection_name==c]
        p=[v for v in pred[t] if v.detection_name==c]
        taken=set()
        used=set()
        for v in g:
            events[v.uid]=dict(future=len(v.traj),seen=False,center=-1,hit=-1,score=0.)
        for j in sorted(range(len(p)),key=lambda j:(p[j].detection_score,j),reverse=True):
            b=p[j]
            candidates=sorted((center_distance(v,b),i) for i,v in enumerate(g))
            near=[i for d,i in candidates if d<2]
            for i in near: events[g[i].uid]['seen']=True
            u=next((i for i in near if i not in taken),None)
            v=next((i for i in near if i not in used),None)
            if u is not None:
                taken.add(u)
                e=events[g[u].uid]
                e.update(center=b.row,score=b.detection_score)
                if e['future']:
                    e['err']=np.array(prediction_metrics(g[u],b),float)
            else:
                counts['fp']+=1
                counts['duplicate']+=int(bool(near))
            yes=v is not None and traj_fde(g[v],b,12)<2
            if yes:
                used.add(v)
                events[g[v].uid]['hit']=b.row
            if curve: rank.append([b.detection_score,int(u is not None),int(yes)])
        counts.update(gt=len(g),hit=len(used),output=len(p))
    if curve:
        rank=np.array(sorted(rank,key=lambda x:-x[0]))
        np.save(W/(c+'.rank.npy'),rank)
    return events,counts


def motion():
    gt=get('ground.pkl')
    tokens(gt)
    for name in ALL+['curve']:
        if (W/(name+'.events.pkl')).exists(): continue
        pred=get(name+'.filtered.pkl')
        z=read(W/(name+'.motion.json'))
        result={}
        for c in C:
            e,n=assign(gt,pred,c,name=='curve')
            assert all(n[k]==v for k,v in z[c]['totals'].items())
            result[c]=(e,n)
        with open(W/(name+'.events.tmp'),'wb') as f: pickle.dump(result,f,protocol=5)
        (W/(name+'.events.tmp')).replace(W/(name+'.events.pkl'))
        print(name,flush=True)


def maximum(mask):
    if not mask.size: return 0
    i,j=linear_sum_assignment(~mask)
    return int(mask[i,j].sum())


def candidate():
    gt=get('ground.pkl')
    prev=tokens(gt)
    ref=get('A0.events.pkl')
    seen={t:{g.track for g in gt[t] if g.detection_name in C and ref[g.detection_name][0][g.uid]['seen']} for t in gt.sample_tokens}
    infos=pickle.load(open(W.parent/'pnp_full_validation_v1/infos/nuscenes_infos_val.pkl','rb'))['infos']
    transform={v['token']:get_T_global(v) for v in infos}
    rows=[]
    meta={}
    stats=defaultdict(Counter)
    geom=defaultdict(Counter)
    sample_counts=Counter()
    stages=Counter()
    for t,b,a,rel,prob in details():
        T=transform[t]
        xyz=a['a'][:,:3]@T[:2,:3].T+T[:2,3]
        top=np.zeros(len(xyz),bool)
        top[a['top']]=True
        score=top&(a['s']>=.2)
        budget=np.zeros_like(top)
        budget[a['ix']]=True
        h=np.zeros_like(top)
        h[a['ix']]=a['lag']>0
        usable=np.zeros_like(top)
        usable[a['ix']]=a['valid']['I'].any(1)
        stages.update(raw=len(top),top=int(top.sum()),motion=int(score.sum()),review=int(budget.sum()),
                      history=int(h.sum()),legacy_mask_disagreements=int(((b['cls_scores'].numpy()>=.2)!=(a['p'][a['top']]>=.2)).sum()),
                      no_id=int((a['ids']<0).sum()),selected_motion=int((score&budget).sum()))
        for lag,dt,n,mean,mx,collapse in a['sep']:
            stats[lag].update(n=n,dt=dt*n,pair=mean,max=mx,collapse=collapse)
        for k,v in a['stats'].items():
            key={'mean':'M','shuffle':'S','rotate':'T','center':'F','score':'F'}.get(k[:-1],k[0])
            for label,mask in [('all',a['lag']>=0),('history',a['lag']>0)]:
                z=geom[k,label]
                z.update(n=int(mask.sum()),valid=v[mask,0].sum(),radius=v[mask,1].sum(),duplicate=v[mask,2].sum(),
                         shift=v[mask,3].sum(),dlogit=v[mask,4].sum(),abs_ds=abs(a['delta'][k][mask,0]).sum(),
                         ds=a['delta'][k][mask,0].sum(),no_view=int((v[mask,0]==0).sum()),
                         delta_points=np.linalg.norm(a['pts'][key][mask]-a['pts']['F'][mask],axis=-1).mean(1).sum(),
                         valid_diff=np.abs(a['valid'][key][mask].sum(1)-a['valid']['F'][mask].sum(1)).sum(),
                         diff_score_F=abs(a['delta'][k][mask,0]-a['delta']['F'+k[-1]][mask,0]).sum(),
                         diff_center_F=np.linalg.norm(a['delta'][k][mask,1:]-a['delta']['F'+k[-1]][mask,1:],axis=1).sum())
        for c,labels in zip(C,([0,1,2,3,4,6,7],[8])):
            gs=[g for g in gt[t] if g.detection_name==c]
            if not gs: continue
            d=np.linalg.norm(np.array([v.translation[:2] for v in gs])[:,None]-xyz[None],axis=-1)
            same=np.isin(a['c'],labels)
            near=(d<2)&same
            diff=(d<2)&~same
            mid=(d>=2)&(d<4)&same
            bins=defaultdict(list)
            for i,g in enumerate(gs):
                past=any(g.track in seen[q] for q in prev[t])
                future=len(g.traj)>0
                far=g.ego_dist>=30
                low=g.vis<=2
                meta[g.uid]=(t,past,far,low,bool((near[i]&h).any()),g.vis)
                if ref[c][0][g.uid]['seen']: continue
                stage='outside_top300'
                if (near[i]&top).any(): stage='below_score'
                if (near[i]&score).any(): stage='postfilter'
                reason=stage if near[i].any() else 'other_class' if diff[i].any() else 'same_2_4' if mid[i].any() else 'other'
                for key in ('all','future' if future else 'empty','far' if far else 'near','low' if low else 'high',
                            'past' if past else 'no_past','visibility_'+str(g.vis)):
                    bins[key].append((i,reason))
            for key,items in bins.items():
                ii=[i for i,_ in items]
                f=near[ii]
                cnt=Counter(r for _,r in items)
                rows.append(dict(cls=c,group=key,n=len(ii),same=int(f.any(1).sum()),other_overlap=int(diff[ii].any(1).sum()),
                     ring_overlap=int(mid[ii].any(1).sum()),selected=int((f&budget).any(1).sum()),
                     history=int((f&h).any(1).sum()),max_raw=maximum(f),max_budget=maximum(f&budget),
                     max_projectable=maximum(f&usable),**cnt))
    counts=defaultdict(Counter)
    for r in rows: counts[r.pop('cls'),r.pop('group')].update(r)
    cols=sorted(set().union(*counts.values()))
    table('candidate_attrition',[dict(cls=c,group=k,**{f:v[f] for f in cols}) for (c,k),v in counts.items()])
    for (c,k),v in counts.items():
        assert sum(v[f] for f in ['outside_top300','below_score','postfilter','other_class','same_2_4','other'])==v['n']
    table('separation',[dict(lag=k,**{f:v[f]/v['n'] for f in ['dt','pair','max','collapse']},n=v['n']) for k,v in stats.items()])
    table('geometry',[dict(model=k,group=l,**{f:float(q/v['n']) if f!='n' else q for f,q in v.items()}) for (k,l),v in geom.items()])
    save(D/'stages.json',stages)
    with open(W/'meta.pkl','wb') as f: pickle.dump(meta,f,protocol=5)


if __name__=='__main__':
    import sys
    if 'motion' in sys.argv: motion()
    if 'candidate' in sys.argv: candidate()
