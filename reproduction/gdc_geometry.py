"""Offline geometry and direct, decoded common-GT cohorts. No model calls."""
from pathlib import Path
import json
import numpy as np
from reproduction.eb_pnp_v2_stats import write_json, scene_interval

WORK=Path('work_dirs/gdc_pnp_v1')
DOC=Path('docs/research/gdc_pnp_v1')
A0='a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'
REF={'S1':Path('work_dirs/pnp_state_protocol_v1/A0_SCENE/inference'),
     'H1':Path('work_dirs/pnp_recording_holdout_v1/A0_H1/inference')}
CLASSES=('car','pedestrian')


def read(path):
    return json.loads(Path(path).read_text())


def cohort(split,path,extra=False):
    from mmcv import Config
    from mmdet.datasets import build_dataset
    import projects.mmdet3d_plugin
    from reproduction.predictions import load_local_predictions
    from reproduction.eb_pnp_mechanisms import match
    from reproduction.checkpoints import sha256
    ref=REF[split]
    provenance=read(ref/'subset_provenance.json')
    cfg=Config.fromfile(str(ref/'resolved_config.py')).data.test
    cfg.pop('work_dir',None)
    cfg.pop('samples_per_gpu',None)
    assert sha256(cfg.ann_file)==provenance['infos_sha256']
    assert provenance['checkpoint_sha256']==A0
    if not extra:
        assert sha256(path)==provenance['predictions_sha256']
    ds=build_dataset(cfg)
    scenes={s['token']:s['log_token'] for s in read(Path(cfg.data_root)/'v1.0-trainval/scene.json')}
    preds=load_local_predictions(path)
    order=read(ref/'actual_sample_order.json')['tokens']
    assert len(preds)==len(ds) and order==[x['token'] for x in ds.data_infos]
    fields={k:[] for k in ('key','cls','log','scene','center','motion','gt','dp','dd')}
    eligible=dict.fromkeys(CLASSES,0)
    for i,item in enumerate(preds):
        ann=ds.get_ann_info(i)
        valid=ann['gt_agent_fut_masks'].astype(bool).all(1)
        for c in CLASSES:
            eligible[c]+=int((valid & (ann['gt_labels_3d']==ds.CLASSES.index(c))).sum())
        det=item['img_bbox']
        xy=det['boxes_3d'].numpy()[:,:2].astype(float)
        labels=det['labels_3d'].numpy()
        for q,g,_ in match(xy.astype('f'),labels,det['scores_3d'].numpy(),ann):
            c=ds.CLASSES[int(labels[q])]
            if c not in CLASSES or not valid[g]:
                continue
            scene=ds.data_infos[i]['scene_token']
            traj=det['trajs_3d'][q].numpy().astype(float)
            assert traj.shape==(6,12,2)
            dp=det['gdc_dp'][q].numpy().astype(float) if extra else np.zeros(2)
            dd=det['gdc_dd'][q].numpy().astype(float) if extra else np.zeros_like(traj)
            gt=ann['gt_agent_fut_trajs'][g].astype(float).cumsum(0)
            center=xy[q]-ann['gt_bboxes_3d'][g,:2]
            motion=traj-xy[q]-dp-dd
            if extra:
                np.testing.assert_allclose(motion,det['gdc_base'][q].numpy(),atol=4e-5,rtol=2e-6)
            for k,v in zip(fields,(order[i]+':'+str(g),c,scenes[scene],scene,center,motion,gt,dp,dd)):
                fields[k].append(v)
    out={k:np.asarray(v) for k,v in fields.items()}
    assert len(set(out['key']))==len(out['key'])
    out['eligible']=np.array(list(eligible.values()))
    return out


def errors(e):
    dist=np.linalg.norm(e,axis=-1)
    return np.stack([dist.mean(-1).min(1),dist[:,:,-1].min(1)],axis=1)


def summary(e):
    ade,fde=errors(e).mean(0)
    return dict(minADE_m=ade,minFDE_m=fde)


def interval(logs,values):
    result=scene_interval(zip(logs,values),draws=2000,seed=0)
    result['logs']=result.pop('scenes')
    return result


def oracle(a,c):
    idx=a['cls']==c
    center=a['center'][idx,None,None,:]
    motion=a['motion'][idx]-a['gt'][idx,None]
    absolute=motion+center
    cross=2*(center*motion).sum(-1)
    sq=lambda x:(x*x).sum(-1)
    residual=np.max(np.abs(sq(absolute)-sq(center)-sq(motion)-cross))
    assert residual<1e-8
    before,after=errors(absolute),errors(motion)
    out=dict(targets=len(before),center_mean_l2_m=np.linalg.norm(center,axis=-1).mean(),
        base=summary(absolute),offline_gt_origin=summary(motion),
        fixed_modes=dict(center_sq_m2=sq(center).mean(),motion_sq_m2=sq(motion).mean(),
            absolute_sq_m2=sq(absolute).mean(),cross_m2=cross.mean(),negative_cross_fraction=(cross<0).mean(),
            maximum_identity_residual_m2=residual,
            per_mode_cross_m2=cross.mean((0,2)).tolist()),
        by_step_all_modes_delta_l2_m=(np.linalg.norm(motion,axis=-1)-np.linalg.norm(absolute,axis=-1)).mean((0,1)).tolist())
    for j,name in enumerate(('minADE','minFDE')):
        diff=after[:,j]-before[:,j]
        out[name]=dict(delta_m=interval(a['log'][idx],diff),improved=(diff<0).mean(),
                       worse=(diff>0).mean(),tie=(diff==0).mean())
    return out


if __name__=='__main__':
    report=dict(scope='Offline GT origin substitution only. Not deployable or an upper bound.',
        fixed_modes='Same query, mode and step for every identity, then equal average across modes, steps and targets. Minima reselected independently.',
        step_seconds=np.arange(.5,6.1,.5).tolist())
    for split,ref in REF.items():
        a=cohort(split,ref/'predictions.pkl')
        np.savez_compressed(WORK/f'A0_{split}.npz',**a)
        report[split]={c:oracle(a,c) for c in CLASSES}
        print(split,report[split],flush=True)
    write_json(DOC/'geometric_error_analysis.json',report)
