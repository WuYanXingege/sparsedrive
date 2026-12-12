"""Serial native scoring with one temporary decoded prediction and durable compact rows."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from reproduction.gdc_geometry import REF,A0,WORK,read,write_json,cohort
from reproduction.gdc_stats import analyze
from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.checkpoints import sha256
from reproduction.predictions import load_local_predictions
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS,planning_horizons


def compare_detection(split,path):
    ref=load_local_predictions(REF[split]/'predictions.pkl')
    cur=load_local_predictions(path)
    assert len(cur)==len(ref)
    fields=('boxes_3d','labels_3d','scores_3d','instance_ids','trajs_score')
    identical={k:0 for k in fields}
    distances=[]
    scores=[]
    same_id=[]
    n1=n2=0
    for left,right in zip(cur,ref):
        a,b=left['img_bbox'],right['img_bbox']
        for k in fields:
            identical[k]+=int(np.array_equal(a[k].numpy(),b[k].numpy()))
        ia=np.flatnonzero(a['scores_3d'].numpy()>=.2)
        ib=np.flatnonzero(b['scores_3d'].numpy()>=.2)
        n1+=len(ia)
        n2+=len(ib)
        dist=cdist(a['boxes_3d'].numpy()[ia,:2],b['boxes_3d'].numpy()[ib,:2])
        mask=(dist<=2)&(a['labels_3d'].numpy()[ia,None]==b['labels_3d'].numpy()[None,ib])
        i,j=linear_sum_assignment(np.where(mask,dist,1e6))
        valid=mask[i,j]
        i,j=i[valid],j[valid]
        distances.extend(dist[i,j])
        scores.extend(abs(a['scores_3d'].numpy()[ia[i]]-b['scores_3d'].numpy()[ib[j]]))
        same_id.extend(a['instance_ids'].numpy()[ia[i]]==b['instance_ids'].numpy()[ib[j]])
    return dict(frames=len(cur),bit_equal_frames_by_field=identical,above_threshold=[n1,n2],
        diagnostic_assignment='score>=.2, same class, Hungarian within 2 m between decoded outputs',
        pairs=len(distances),xy_distance_m_quantiles_50_95_99=np.quantile(distances,[.5,.95,.99]).tolist(),
        mean_abs_score_change=float(np.mean(scores)),same_integer_id_fraction=float(np.mean(same_id)))


def evaluate(arm,seed,split):
    name=f'{arm}{seed}'
    root=WORK/f'{name}_{split}'
    root.mkdir(exist_ok=True)
    receipt=root/'complete.json'
    if receipt.exists():
        return
    ck=read(WORK/f'seed{seed}/complete.json')['checkpoints'][arm]
    assert sha256(ck['path'])==ck['sha256']
    scratch_file=root/'scratch.json'
    if not scratch_file.exists():
        scratch=Path(tempfile.mkdtemp(prefix='gdc-pnp-v1-',dir='/tmp'))
        write_json(scratch_file,dict(path=str(scratch)))
    scratch=Path(read(scratch_file)['path'])
    assert scratch.parent==Path('/tmp') and scratch.name.startswith('gdc-pnp-v1-')
    assert scratch.is_dir() and not scratch.is_symlink()
    assert shutil.disk_usage('.').free>8*2**30+80*2**20 and shutil.disk_usage(scratch).free>900*2**20
    base=read(REF[split]/'subset_provenance.json')
    assert base['checkpoint_sha256']==A0
    assets=Path('../reproduction_assets')/('trainval06_eb_pnp_s1' if split=='S1' else 'pnp_recording_holdout_v1')
    cmd=[sys.executable,'scripts/eval_nuscenes_keyframe_subset.py',base['config'],'ckpt/sparsedrive_stage2.pth',
        '--manifest',base['manifest'],'--dataset-root',str(assets/'nuscenes'),
        '--val-infos',str(assets/'infos/nuscenes_infos_val.pkl'),'--seed','0','--strict-checkpoint',
        '--trusted-checkpoint-sha256',A0]
    if split=='S1':
        cmd+=['--stage','S1']
    pred=scratch/'inference/predictions.pkl'
    for stage in ('inference','evaluation'):
        target=scratch/stage
        success=root/f'{stage}.json'
        if success.exists():
            continue
        if target.exists():
            raise RuntimeError(f'Inspect interrupted {target} before resuming')
        env=dict(os.environ)
        command=cmd+['--work-dir',str(target)]
        if stage=='inference':
            env.update(SPARSEDRIVE_GDC_ADAPTER=str(Path(ck['path']).resolve()),SPARSEDRIVE_GDC_SHA256=ck['sha256'],
                SPARSEDRIVE_EVAL_TOKEN_TRACE=str(target/'actual_sample_order.json'))
            command+=['--inference-only']
        else:
            env['CUDA_VISIBLE_DEVICES']=''
            command+=['--predictions',str(pred)]
        start=time.time()
        with (root/f'{stage}.log').open('w') as console:
            code=subprocess.call(command,env=env,stdout=console,stderr=subprocess.STDOUT)
        meta=dict(command=command,started=start,elapsed_s=time.time()-start,code=code,adapter=ck)
        if code:
            write_json(root/f'{stage}.failure.json',meta)
            raise RuntimeError(f'Failed {target}')
        write_json(success,meta)
        print(name,split,stage,'complete',flush=True)
    inf=scratch/'inference'
    score=scratch/'evaluation'
    trace=read(inf/'actual_sample_order.json')
    assert trace==read(REF[split]/'actual_sample_order.json')
    audit=read(inf/'scene_audit.json')
    assert audit['sequence_sha256']==trace['sequence_sha256'] and audit['scene_count']==19
    assert audit['policy']=='scene_reset' and audit['switches']==18
    metrics=read(score/'metrics.json')
    assert metrics['infos_sha256']==base['infos_sha256']
    assert metrics['predictions_sha256']==sha256(pred)==read(inf/'subset_provenance.json')['predictions_sha256']
    raw=metrics['metrics']
    row={k:raw[v] for k,v in METRIC_KEYS.items()}
    row.update(planning_horizons(score/'eval.log',raw))
    row['EPA_macro']=(row['car_EPA']+row['pedestrian_EPA'])/2
    assert np.isfinite([float(v) for v in row.values()]).all()
    compact=WORK/f'{name}_{split}.npz'
    np.savez_compressed(compact,**cohort(split,pred,True))
    stats=analyze(arm,seed,split)
    write_json(root/'stats.json',stats)
    agreement=compare_detection(split,pred)
    retained=[]
    temporary=[]
    for stage in ('inference','evaluation'):
        dest=root/stage
        dest.mkdir(exist_ok=True)
        for f in (scratch/stage).iterdir():
            if not f.is_file():
                continue
            if f.name in ('predictions.pkl','results_nusc.json','submission_vector.json'):
                temporary.append(artifact(f))
            else:
                shutil.copyfile(f,dest/f.name)
                retained.append(artifact(dest/f.name))
    record=dict(model=name,split=split,adapter=ck,metrics=row,detection_agreement=agreement,
        inference=read(root/'inference.json'),evaluation=read(root/'evaluation.json'),
        timing=read(inf/'inference_timing.json'),order=trace['sequence_sha256'],
        stats=artifact(root/'stats.json'),compact=artifact(compact),retained=retained,
        temporary_rebuildable=temporary,scratch_bytes=sum(f.stat().st_size for f in scratch.rglob('*') if f.is_file()))
    write_json(root/'verified.json',record)
    for item in temporary:
        f=Path(item['path'])
        assert f.resolve().parent.parent==scratch and not f.is_symlink() and sha256(f)==item['sha256']
        f.unlink()
    record['temporary_removed']=True
    write_json(receipt,record)
    print('Verified and compacted',name,split,flush=True)


if __name__=='__main__':
    while not (WORK/'seed1/complete.json').exists():
        time.sleep(20)
    for seed in (0,1):
        assert read(WORK/f'seed{seed}/complete.json')['microsteps']==20160
        for arm in ('R','G'):
            for split in REF:
                evaluate(arm,seed,split)
    print('8 native runs complete',flush=True)
