"""Four streams. Each emits four full native scorer inputs. Never replay a completed stream."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from reproduction.ome import A0, WORK, read, write_json
from reproduction.gdc_geometry import REF
from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS, planning_horizons
from reproduction.ome_stats import summarize

ARMS=('A0','R','C','O')


def launch(command,root,name,cpu):
    env=dict(os.environ,PYTHONHASHSEED='0',OPENCV_FOR_THREADS_NUM='1')
    if cpu:
        env['CUDA_VISIBLE_DEVICES']=''
    start=time.time()
    with (root/f'{name}.log').open('a') as f:
        code=subprocess.call(command,env=env,stdout=f,stderr=subprocess.STDOUT)
    receipt=dict(command=command,start=start,wall_s=time.time()-start,code=code)
    if code:
        write_json(root/f'{name}.failure.json',receipt)
        raise RuntimeError(f'Failed {root}/{name}')
    write_json(root/f'{name}.process.json',receipt)
    print(root.name,name,'complete',flush=True)


def score(root,scratch,split,k,run):
    success=root/f'{k}.json'
    if success.exists():
        return read(success)
    pred=scratch/k/'predictions.pkl'
    assert artifact(pred)==run['predictions'][k]
    base=read(REF[split]/'subset_provenance.json')
    info=read(pred.parent/'subset_provenance.json')
    assert info['arm']==k and info['ome_stream']==root.name and info['shared_digest']==run['shared_fields_sha256'][k]
    paths=Path('../reproduction_assets')/('trainval06_eb_pnp_s1' if split=='S1' else 'pnp_recording_holdout_v1')
    dest=scratch/f'score_{k}'
    cmd=[sys.executable,'scripts/eval_nuscenes_keyframe_subset.py',base['config'],'ckpt/sparsedrive_stage2.pth',
        '--manifest',base['manifest'],'--dataset-root',str(paths/'nuscenes'),
        '--val-infos',str(paths/'infos/nuscenes_infos_val.pkl'),'--seed','0','--strict-checkpoint',
        '--trusted-checkpoint-sha256',A0,'--work-dir',str(dest),'--predictions',str(pred)]
    if split=='S1':
        cmd+=['--stage','S1']
    if not (root/f'{k}.process.json').exists():
        if dest.exists():
            raise RuntimeError(f'Inspect interrupted scoring in {dest}')
        launch(cmd,root,k,True)
    metrics=read(dest/'metrics.json')
    assert metrics['predictions_sha256']==run['predictions'][k]['sha256']
    assert metrics['infos_sha256']==run['infos'] and metrics['sample_count']==run['frames']
    raw=metrics['metrics']
    row={name:raw[field] for name,field in METRIC_KEYS.items()}
    row['EPA_macro']=(row['car_EPA']+row['pedestrian_EPA'])/2
    row.update(planning_horizons(dest/'eval.log',raw))
    keep=root/k
    keep.mkdir(exist_ok=True)
    shutil.copyfile(pred.parent/'subset_provenance.json',keep/'input.json')
    large=[]
    for f in dest.iterdir():
        if not f.is_file():
            continue
        if f.name in ('results_nusc.json','submission_vector.json'):
            large.append(artifact(f))
        elif f.stat().st_size<10*2**20:
            shutil.copyfile(f,keep/f.name)
        else:
            raise RuntimeError(f'Unregistered scorer artifact {f}')
    receipt=dict(metrics=row,temporary=large,retained=[artifact(p) for p in sorted(keep.iterdir())],
                 process=read(root/f'{k}.process.json'))
    write_json(success,receipt)
    return receipt


def stream(seed,split):
    root=WORK/f'seed{seed}_{split}'
    root.mkdir(exist_ok=True)
    if (root/'complete.json').exists():
        return
    scratch_file=root/'scratch.json'
    if not scratch_file.exists():
        folder=tempfile.mkdtemp(prefix='ome-pnp-v1-',dir='/tmp')
        write_json(scratch_file,dict(path=folder,free_bytes=shutil.disk_usage(folder).free))
    scratch=Path(read(scratch_file)['path'])
    assert scratch.parent==Path('/tmp') and scratch.name.startswith('ome-pnp-v1-')
    assert scratch.is_dir() and not scratch.is_symlink()
    assert shutil.disk_usage('.').free>8*2**30+96*2**20
    if not (root/'inference.json').exists():
        assert shutil.disk_usage(scratch).free>3*2**30
        if (root/'inference.log').exists() or any(scratch.iterdir()):
            raise RuntimeError('Inspect previous inference before resuming')
        launch([sys.executable,'-u','-m','reproduction.ome_infer',str(seed),split],root,'inference',False)
    inf=read(root/'inference.json')
    assert artifact(inf['matched']['path'])==inf['matched']
    stats=summarize(inf)
    write_json(root/'statistics.json',stats)
    results={k:score(root,scratch,split,k,inf) for k in ARMS}
    frozen=[k for k in METRIC_KEYS if not k.startswith(('car_','pedestrian_','planning_','obj_'))]
    for key in frozen:
        values=[results[k]['metrics'][key] for k in ARMS]
        if len(set(values))!=1:
            raise RuntimeError(f'Frozen task mismatch {key}: {values}')
    files=list(inf['predictions'].values())+[f for k in ARMS for f in results[k]['temporary']]
    report=dict(inference=inf,process=read(root/'inference.process.json'),results=results,
        frozen_equal=frozen,compact=artifact(root/'statistics.json'),temporary=files,
        observed_scratch_bytes=sum(f.stat().st_size for f in scratch.rglob('*') if f.is_file()))
    write_json(root/'verified.json',report)
    for entry in files:
        f=Path(entry['path'])
        assert f.resolve().parent.parent==scratch and not f.is_symlink()
        assert f.name in ('predictions.pkl','results_nusc.json','submission_vector.json')
        if f.exists():
            assert artifact(f)==entry
            f.unlink()
    report['temporary_removed']=True
    write_json(root/'complete.json',report)
    print('Verified shared stream',root.name,flush=True)


if __name__=='__main__':
    while not (WORK/'seed1/complete.json').exists():
        time.sleep(15)
    for seed in (0,1):
        assert read(WORK/f'seed{seed}/complete.json')['attempts']==420
        for split in REF:
            stream(seed,split)
    print('4 streams and 16 scores complete',flush=True)
