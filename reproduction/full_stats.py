"""Offline paired measurements on a single decoded match per frame."""
from collections import Counter
from reproduction.full_eval import ARMS, ROOT, DOC, AUDIT, dataset, stream, read, save, np, sys
from reproduction.gdc_geometry import interval, CLASSES
from reproduction.ome_stats import errors
from reproduction.eb_pnp_mechanisms import match
from reproduction.eb_pnp_v2_stats import write_csv
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS, planning_horizons

FIELDS=('minADE','minFDE','MR')


def paired():
    _,ds,m=dataset()
    scenes={r['token']:r for r in m['splits']['val']['scenes']}
    indices={r['token']:i for i,r in enumerate(ds.data_infos)}
    eligible=Counter()
    rows=[]
    seen=set()
    for token,b,other in stream():
        assert token not in seen
        seen.add(token)
        i=indices[token]
        scene=ds.data_infos[i]['scene_token']
        r=scenes[scene]
        a=ds.get_ann_info(i)
        valid=a['gt_agent_fut_masks'].astype(bool).all(1)
        for c in CLASSES:
            n=int((valid & (a['gt_labels_3d']==ds.CLASSES.index(c))).sum())
            eligible['full',c]+=n
            eligible[r['group'],c]+=n
        labels=b['labels_3d'].numpy()
        matches=match(b['boxes_3d'].numpy()[:,:2],labels,b['scores_3d'].numpy(),a)
        for q,g,_ in matches:
            c=ds.CLASSES[int(labels[q])]
            if not valid[g] or c not in CLASSES: continue
            truth=a['gt_agent_fut_trajs'][g].astype(float).cumsum(0)+a['gt_bboxes_3d'][g,:2]
            pred=np.stack([x['trajs_3d'][q].numpy() for x in (b,other['R0'],other['R1'])])
            assert pred.shape==(3,6,12,2)
            e=errors(pred,truth[None])
            assert np.isfinite(e).all()
            rows.append((f'{token}:{g}',scene,r['log_token'],r['group'],c,e))
    assert len(seen)==6019 and len({r[0] for r in rows})==len(rows)
    key,scene,log,role,cls,err=map(np.asarray,zip(*rows))
    np.savez_compressed(ROOT/'paired.npz',key=key,scene=scene,log=log,role=role,cls=cls,
                        arms=ARMS,metrics=FIELDS,errors=err)
    groups={}
    for group in m['summary']:
        groups[group]={}
        for c in CLASSES:
            mask=(cls==c) & ((role==group) if group!='full' else True)
            logs=log[mask]
            scores=err[mask]
            total=eligible[group,c]
            row=dict(valid_gt=total,common=len(scores),coverage=len(scores)/total,
                     logs=len(set(logs)),scenes=len(set(scene[mask])),absolute={},delta={})
            for j,name in enumerate(ARMS):
                row['absolute'][name]=dict(zip(FIELDS,scores[:,j].mean(0).tolist()))
                if j==0: continue
                delta={}
                for k,field in enumerate(FIELDS):
                    d=scores[:,j,k]-scores[:,0,k]
                    delta[field]=dict(**interval(logs,d),better=float((d<0).mean()),
                                      worse=float((d>0).mean()),tie=float((d==0).mean()))
                row['delta'][name+'-A0']=delta
            groups[group][c]=row
    for c in CLASSES:
        for k in ('valid_gt','common'):
            assert groups['full'][c][k]==sum(v[c][k] for g,v in groups.items() if g!='full')
    save(DOC/'paired_forecast_results.json',groups.pop('full'))
    save(DOC/'subgroup_results.json',groups)


def native():
    rows=[]
    for name in ARMS:
        item=read(ROOT/name/'metrics.json')
        assert item['shared_sha256']==read(AUDIT)['shared_fields_sha256'][name]
        raw=item['metrics']
        row={k:raw[v] for k,v in METRIC_KEYS.items()}
        assert np.isfinite(list(row.values())).all()
        row['EPA_macro']=(row['car_EPA']+row['pedestrian_EPA'])/2
        row.update(planning_horizons(ROOT/name/'score.log',raw))
        rows.append(dict(model=name,**row))
    write_csv(DOC/'metrics_full_val.csv',rows)
    for k in [*list(METRIC_KEYS)[:10],'map_mAP']:
        assert len({r[k] for r in rows})==1,k


if __name__=='__main__':
    {'paired':paired,'native':native}[sys.argv[1]]()
