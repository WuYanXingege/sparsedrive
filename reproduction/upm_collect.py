"""Read decoded outputs once. GT metadata is used only here, after inference."""
from reproduction.upm_eval import W,D,ROOT,ARMS,FORMAL,dataset,AUDIT,read,load,np,save
from reproduction.eb_pnp_mechanisms import match
from reproduction.full_eval import stream
from reproduction.upm_epa import C
import pickle,sys


def native_bins():
    # A0 greedy candidate frozen before changing endpoint, including center rejects.
    from nuscenes.eval.common.utils import center_distance
    from collections import Counter
    gt,pred,_,logs=pickle.load(open(W/'filtered.pkl','rb'))
    counts=Counter()
    for t,b,variants in stream():
        for c in C:
            targets=[x for x in gt[t] if x.detection_name==c]
            ps=[x for x in pred[t] if x.detection_name==c]
            used=set()
            for j in sorted(range(len(ps)),key=lambda j:(ps[j].detection_score,j),reverse=True):
                p=ps[j]
                d,i=min(((center_distance(p,g),i) for i,g in enumerate(targets) if i not in used),default=(np.inf,None))
                if i is None:
                    counts[c,'none','none','none','count']+=1
                    counts[c,'none','none','none','log_'+logs[t]]+=1
                    continue
                g=targets[i]
                n=min(len(g.traj),12)
                center=int(np.searchsorted([.25,.5,1,2],d,'right'))
                if not n:
                    counts[c,center,'none','empty','count']+=1
                    counts[c,center,'none','empty','log_'+logs[t]]+=1
                    continue
                def end(x):
                    return np.linalg.norm(x['trajs_3d'][p.row,:,n-1].numpy()-g.traj[n-1],axis=1).min()
                e=end(b)
                if d<2 and e<2: used.add(i)
                key=c,center,int(np.searchsorted([1,1.5,2,2.5,4],e,'right')),'full' if n==12 else 'partial'
                counts[key+('count',)]+=1
                for k,x in variants.items():
                    y=end(x)
                    counts[key+(k+'_sum_delta',)]+=float(y-e)
                    counts[key+(k+'_gain',)]+=int(d<2 and y<2<=e)
                    counts[key+(k+'_loss',)]+=int(d<2 and e<2<=y)
                counts[key+('log_'+logs[t],)]+=1
    from reproduction.eb_pnp_v2_stats import write_csv
    out=[]
    for key in sorted(set(k[:4] for k in counts),key=str):
        x={k[4]:v for k,v in counts.items() if k[:4]==key and not k[4].startswith('log_')}
        x.update(cls=key[0],center=key[1],fde=key[2],future=key[3],
                 logs=sum(k[:4]==key and k[4].startswith('log_') for k in counts))
        out.append(x)
    write_csv(D/'native_bins.csv',out)


def collect(historical=False):
    _,ds,m=dataset()
    raw=ROOT/'nuscenes/v1.0-trainval'
    ids={v['token']:i for i,v in enumerate(read(raw/'instance.json'))}
    vis={(a['sample_token'],ids[a['instance_token']]):int(a['visibility_token'] or 0)
         for a in read(raw/'sample_annotation.json')}
    log={r['token']:r['log_token'] for r in m['splits']['val']['scenes']}
    lookup={r['token']:i for i,r in enumerate(ds.data_infos)}
    from collections import defaultdict,Counter
    rows=defaultdict(list)
    eligible=Counter()
    old=iter(stream())
    import itertools
    from reproduction.full_eval import AUDIT as OLD
    changed=Counter()
    for entry in read(OLD if historical else AUDIT)['chunks']:
        if historical:
            block=list(itertools.islice(old,100))
            parts={'A0':[(t,b,{'history':(b['period'].numpy()-1).clip(0,3)}) for t,b,_ in block]}
            parts.update({k:[(t,v[k]) for t,b,v in block] for k in ('R0','R1')})
        else:
            parts={arm:load(entry,arm) for arm in ARMS}
        for j,(token,b,aux) in enumerate(parts['A0']):
            if not historical:
                ot,ob,ov=next(old)
                assert token==ot and all(x[j][0]==token for x in parts.values())
                for arm,v in dict(A0=ob,**ov).items():
                    for k in ('trajs_3d','final_planning','planning_score'):
                        changed[arm+'_'+k]+=int(not np.array_equal(v[k].numpy(),parts[arm][j][1][k].numpy()))
            i=lookup[token]
            info=ds.data_infos[i]
            a=ds.get_ann_info(i)
            labels=b['labels_3d'].numpy()
            scores=b['scores_3d'].numpy()
            box=b['boxes_3d'].numpy()
            valid=a['gt_agent_fut_masks'].astype(bool).all(1)
            for c in C:
                eligible[c]+=int((valid & (a['gt_labels_3d']==ds.CLASSES.index(c))).sum())
            for q,g,d in match(box[:,:2],labels,scores,a):
                c=ds.CLASSES[int(labels[q])]
                if not valid[g] or c not in C: continue
                iid=int(a['instance_inds'][g])
                gt=a['gt_bboxes_3d'][g]
                vel=info['gt_velocity'][list(info['instance_inds']).index(iid)]
                delta=np.r_[gt[:2]-box[q,:2],vel-box[q,7:9]]
                truth=a['gt_agent_fut_trajs'][g].astype(float).cumsum(0)+gt[:2]
                first=truth[2]-gt[:2]
                last=truth[-1]-truth[-4]
                angle=np.nan
                if min(np.linalg.norm(first),np.linalg.norm(last))>=.5:
                    angle=np.degrees(np.arccos(np.clip(first@last/(np.linalg.norm(first)*np.linalg.norm(last)),-1,1)))
                fields=dict(key=token+':'+str(g),cls=c,log=log[info['scene_token']],gt=truth,
                    position=d,velocity=np.linalg.norm(delta[2:]),speed=np.linalg.norm(vel),
                    confidence=scores[q],distance=np.linalg.norm(box[q,:2]),visibility=vis[token,iid],
                    history=aux['history'][q],angle=angle)
                for k,v in fields.items(): rows[k].append(v)
                for u in ([] if historical else ('U0','U1')):
                    post=aux[u]
                    assert post['cls'][q]==labels[q]
                    rows[u+'err'].append((delta.reshape(2,2)@post['rot'][q]).reshape(-1))
                    for k in ('mu','L','cls'): rows[u+k].append(post[k][q])
                for k,x in parts.items():
                    rows[k].append(x[j][1]['trajs_3d'][q].numpy().copy())
        print(len(rows['key']),flush=True)
    assert len(set(rows['key']))==len(rows['key'])
    if historical:
        from reproduction.upm_stats import buckets
        from reproduction.ome_stats import errors
        x={k:np.asarray(v) for k,v in rows.items()}
        err={k:errors(x[k],x['gt']) for k in parts}
        assert Counter(rows['cls'])=={'car':17131,'pedestrian':6562}
        buckets(x,err,True)
        transitions={}
        for c in C:
            mask=x['cls']==c
            assert np.all(np.isin(x['history'][mask],[0,1,2,3]))
            for k in ('R0','R1'):
                before=err['A0'][mask,2]
                after=err[k][mask,2]
                transitions[c+k]=dict(new_miss=int((after>before).sum()),rescued=int((after<before).sum()),
                    new_miss_with_good_endpoint=int(((after>before)&(err[k][mask,1]<=2)).sum()))
        save(D/'historical_mr.json',transitions)
        return
    save(D/'cohort.json',dict(eligible=eligible,common=Counter(rows['cls']),changed_frames_vs_historical=changed))
    np.savez(W/'cohort.npz',**{k:np.asarray(v) for k,v in rows.items()})


if __name__=='__main__':
    if sys.argv[1]=='bins': native_bins()
    else: collect(sys.argv[1]=='history')
