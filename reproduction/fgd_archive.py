"""Final receipt. Keep raw row ledgers, candidate archives and network parameters local."""
import hashlib,json,shutil,subprocess,psutil
from pathlib import Path
from reproduction.fgd_results import MAIN,ALL,read,write,table,aliases,W,D
from reproduction.omsia_archive import asset,lines
import numpy as np


def main():
    audit=read(D/'forward.json')
    assert audit['before']==audit['after'] and audit['frames']==6019 and audit['scenes']==150
    heads=[]
    training={}
    for s in '01':
        root=W/('seed'+s)
        z=read(root/'complete.json')
        assert len(set(z['initial'].values()))==1 and z['base_parameters_buffers_before']==z['base_parameters_buffers_after']
        log,trace=sorted(root.glob('*.jsonl'))
        batches=lines(trace)
        assert [r[0] for r in batches]==list(range(1,20161)) and len(set(r[1] for r in batches))==4034
        assert z['forwards']==20160 and not z['sampler_skip']
        for k,ck in z['checkpoints'].items():
            assert asset(ck['path'])==ck
            q=[r for r in lines(log) if r['arm']==k]
            assert len(q)==420 and all(r['success'] and r['updates']==i and r['step']==48*i for i,r in enumerate(q,1))
            heads.append(dict(seed=s,arm=k,updates=len(q),skips=0,weak_positive=sum(v[6] for v in batches),
                              history=sum(v[7] for v in batches),first50=np.mean([v['loss'] for v in q[:50]]),
                              last50=np.mean([v['loss'] for v in q[-50:]]),peak_grad=max(v['grad_norm'] for v in q)))
        training[s]={k:z[k] for k in ('seconds','peak_allocated_mib','peak_reserved_mib','updates','initial',
                         'adapter_parameters','reset_events','cache_calls','checkpoints','microsteps','forwards')}
    table('training',heads)
    for rec in audit['chunks']:
        for x in rec.values():
            assert asset(x['path'])==x
    native={}
    duration={}
    for kind in ['det','track','plan','map']:
        native[kind]=aliases(kind)
        duration[kind]=sum(read(W/(kind+'_'+src)/'result.json')['seconds'] for src in set(native[kind].values()))
    duration['motion_including_curve']=sum(read(W/(k+'.motion.json'))['seconds'] for k in ALL+['curve'])
    base=D.parent/'pnp_full_validation_v1'
    files=[base/'dataset_manifest.json',base/'resolved_config.py',D.parent/'pnp_expanded_training_v1/dataset_manifest.json',
           Path('projects/configs/pnp_expanded_training/train.py'),D/'protocol.md',D/'engineering_report.json',D/'forward.json']
    files.extend(sorted(Path('reproduction').glob('fgd*.py')))
    for pat in ['*.log','*.json','*.pkl','*.npy','seed*/*.jsonl','seed*/complete.json','*/result.json','resources.jsonl']:
        files.extend(sorted(W.glob(pat)))
    write('experiment_manifest',dict(branch='research/forecast-guided-detection-v1',
          start='37074e465bafbbb8e55dcff1c660f71fd583a2ed',preregistered='8c1d78d2b24ba80ff8482c5d055824341205c1cd',
          frozen_models=read(base/'frozen_models.json'),training=training,aliases=native,
          files=list(map(asset,files)),formal=MAIN,frozen_interventions=ALL[len(MAIN):],
          candidate_hashes='forward.json',complete_streams=1,failed_attempts=['string passed to path hash before first frame',
              'empty history source before first saved block, now skipped'],new_architectures_after_screen=0))
    p=lines(W/'resources.jsonl')
    work=shutil.disk_usage('.').free
    used=int(subprocess.check_output(['du','-sB1',str(W)]).split()[0])
    assert min(work,min(x['work'] for x in p))>8*2**30 and used<45*2**30
    write('resource_report',dict(hardware='RTX 5070 Ti 16 GB, i9-10900K, driver 570.133.07',
        system_ram=psutil.virtual_memory().total,system_used_peak=psutil.virtual_memory().total-min(x['ram'] for x in p),
        gpu_system_peak_mib=max(int(x['gpu'].split(',')[0]) for x in p),
        torch_train_allocated_mib=max(z['peak_allocated_mib'] for z in training.values()),
        torch_inference_mib=audit['peak_mib'],samples=len(p),sample_period_s=30,
        home_start=110311854080,work_start=9523535872,work_min_sample=min(x['work'] for x in p),
        home_min_sample=min(x['home'] for x in p),work_free=work,home_free=shutil.disk_usage(W).free,
        experiment_bytes=used,network_data_and_weights=0,training_seconds=sum(z['seconds'] for z in training.values()),
        evaluation_forward_seconds=audit['seconds'],scoring_seconds_by_job=duration,
        limits='sampled total machine, not process RSS. Jobs overlap. Shared setup and independent diagnostics excluded.'))


if __name__=='__main__': main()
