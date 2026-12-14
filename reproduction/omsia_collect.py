"""Post-inference labels and motion-state availability. No label enters native detection."""
from collections import defaultdict,Counter
from reproduction.omsia_eval import blocks,ROOT,W,D,read,dataset,np,save,AUDIT
from reproduction.eb_pnp_v2_stats import write_csv


def collect():
    _,ds,m=dataset()
    raw=ROOT/'nuscenes/v1.0-trainval'
    idx={r['token']:i for i,r in enumerate(read(raw/'instance.json'))}
    visibility={(r['sample_token'],idx[r['instance_token']]):int(r['visibility_token'] or 0)
                for r in read(raw/'sample_annotation.json')}
    lookup={x['token']:i for i,x in enumerate(ds.data_infos)}
    logs={s['token']:s['log_token'] for s in m['splits']['val']['scenes']}
    rows=defaultdict(list)
    counts={c:Counter() for c in ds.CLASSES}
    details=[]
    offset=0
    for block in blocks():
        for t,b,x,_ in block:
            i=lookup[t]
            info=ds.data_infos[i]
            ann=ds.get_ann_info(i)
            ids=list(info['instance_inds'])
            labels=b['labels_3d'].numpy()
            score=b['scores_3d'].numpy()
            scene=info['scene_token']
            keep=x['keep']
            for k,c in enumerate(ds.CLASSES):
                counts[c]['decoded']+=int((labels==k).sum())
                counts[c]['score_pass']+=int((labels[keep]==k).sum())
                counts[c]['valid_gt']+=int((ann['gt_labels_3d']==k).sum())
            assert (x['rows'][keep]>=0).sum()==(x['rows']>=0).sum()
            for jj,j in enumerate(keep):
                g=x['rows'][j]
                if g<0: continue
                c=ds.CLASSES[int(labels[j])]
                iid=x['target'][j]
                assert iid==ann['instance_inds'][g] and labels[j]==ann['gt_labels_3d'][g]
                h=x['H'][:,j]
                md,mg,ma,ml=h[:,:,2]>0
                cv=x['causal'][j]
                off=info['gt_velocity'][ids.index(iid)]
                ov=np.isfinite(off).all()
                p=x['pos'][j]
                v=x['vel'][j]
                dv=x['v'][j]
                dp=x['p'][j]
                e=np.linalg.norm
                ctr=counts[c]
                future=ann['gt_agent_fut_masks'][g].astype(bool)
                gt=ann['gt_agent_fut_trajs'][g].astype(float).cumsum(0)+p
                valid=future.all()
                support=bool(cv and md[:4].all() and mg[:4].all())
                ctr.update(matched=1,position=1,causal=int(cv),official=int(ov),full=int(valid),
                           partial=int(0<future.sum()<12),no_future=int(not future.any()),
                           support=int(support),full_support=int(valid and support))
                for n in [1,2,3,4,8]:
                    for source,mask in [('gt',mg),('det',md),('assoc',ma),('loc',ml)]:
                        ctr[source+str(n)]+=int(mask[:n].all())
                first=gt[2]-p
                last=gt[-1]-gt[-4]
                angle=np.nan
                if valid and min(e(first),e(last))>=.5:
                    angle=np.degrees(np.arccos(np.clip(first@last/e(first)/e(last),-1,1)))
                acc=(e(last)-e(first))/1.5 if valid else np.nan
                neighborhood=(e(ann['gt_bboxes_3d'][:,:2]-p,axis=1)<=5).sum()-1
                same=x['correct'][j,:4]
                overlap=md[:4]&mg[:4]
                he=e(h[0,:4,:2]-h[1,:4,:2],axis=1)
                err=lambda mask:np.where(mask,he,np.nan)
                for lag in range(4):
                    if overlap[lag]:
                        details.append((c,lag+1,float(he[lag]),int(same[lag]),int(x['mismatch'][j,lag])))
                rec=dict(index=offset+jj,cls=c,scene=scene,log=logs[scene],token=t,gtrow=g,identity=iid,
                    position=e(p-dp),velocity=e(v-dv) if cv else np.nan,official=e(off-dv) if ov else np.nan,
                    discrepancy=e(v-off) if cv and ov else np.nan,causal=cv,speed=e(v) if cv else np.nan,
                    distance=e(dp),confidence=score[j],history=int(md[:4].sum()),length=int(mg[:4].sum()),
                    length8=int(mg.sum()),queue=x['queue_length'][j],visibility=visibility[t,iid],angle=angle,
                    acceleration=acc,dense=neighborhood,missing=(mg[:4]&~ma[:4]).any(),
                    unstable=x['mismatch'][j,:4].any() or (ma[:4]&~md[:4]).any(),
                    aligned=(md[:4]==mg[:4]).all(),support=support,complete_id=same.all(),
                    full=valid,mask=future,gt=gt,center=p,pred=dp,v=v,detv=dv,offv=off,h=h,history_error=err(overlap))
                for k,val in rec.items(): rows[k].append(val)
            offset+=len(keep)
    a={k:np.asarray(v) for k,v in rows.items()}
    assert len(set(a['index']))==len(a['cls'])==read(AUDIT)['counts']['matches']
    assert offset==read(AUDIT)['counts']['kept']
    np.savez(W/'cohort.npz',**a)
    out=[]
    for c,r in counts.items():
        row=dict(cls=c,**r)
        for key in ['velocity','official','discrepancy']:
            xx=a[key][a['cls']==c]
            row[key+'_mean']=np.nanmean(xx) if np.isfinite(xx).any() else None
            row[key+'_n']=int(np.isfinite(xx).sum())
        for key in ('matched','causal','gt4','det4','full_support'):
            row[key+'_rate']=r[key]/max(1,r['score_pass' if key=='matched' else 'matched'])
        out.append(row)
    write_csv(D/'oracle_coverage.csv',out)
    out=[]
    for c in ['car','pedestrian']:
        for lag in range(5):
            for status in ('all','correct','mismatch'):
                vals=[e for name,j,e,ok,bad in details if name==c and (not lag or lag==j) and
                      (status=='all' or (ok if status=='correct' else bad))]
                out.append(dict(cls=c,lag=lag,status=status,n=len(vals),**(dict(mean=np.mean(vals),
                    median=np.median(vals),p90=np.percentile(vals,90),p95=np.percentile(vals,95)) if vals else {})))
    write_csv(D/'history_errors.csv',out)
    print(len(a['index']),offset)


if __name__=='__main__': collect()
