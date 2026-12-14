"""Verify receipts and write compact provenance without serializing any model or raw box."""
import hashlib,subprocess,psutil,shutil,sys
from importlib.metadata import version
from reproduction.omsia_stats import Path,D,W,json,np,ARMS,FORMAL,read,write,table,scores,C


def asset(p):
    p=Path(p)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def lines(p):
    return [json.loads(row) for row in p.read_text().splitlines()]


def train():
    records=[]
    rows=[]
    for s in '01':
        root=W/('seed'+s)
        z=read(root/'complete.json')
        assert z['base_parameters_buffers_after']==z['base_parameters_buffers_before']
        assert len(set(z['initial'].values()))==1 and set(z['updates'].values())=={420}
        assert z['microsteps']==z['forwards']==20160 and not z['sampler_skip']
        logs=sorted(root.glob('*.jsonl'))
        assert len(logs)==2
        losses,trace=map(lines,logs)
        assert [v[0] for v in trace]==list(range(1,20161))
        assert len(set(v[1] for v in trace))==4034
        assert len(losses)==420*8
        for k in ARMS:
            ck=z['checkpoints'][k]
            assert asset(ck['path'])==ck
            a=[v for v in losses if v['arm']==k]
            assert [v['updates'] for v in a]==list(range(1,421))
            assert all(v['success'] and v['step']==48*v['updates'] for v in a)
            h=np.array([v['absolute_huber'] for v in a])
            g=z['gradients'][k]
            norm=lambda prefix:np.linalg.norm([x for name,x in g.items() if name.startswith(prefix)])
            assert min(norm('state'),norm('history'))>0 and np.isfinite(h).all()
            rows.append(dict(seed=s,arm=k,updates=len(a),first50=h[:50].mean(),last50=h[-50:].mean(),
                             state_grad=norm('state'),history_grad=norm('history'),peak_grad=max(v['grad_norm'] for v in a)))
        summary={k:z[k] for k in ('seed','microsteps','forwards','updates','initial','adapter_parameters','reset_events',
                                   'seconds','peak_allocated_mib','peak_reserved_mib','checkpoints','cache_calls','sampler_skip')}
        records.append(dict(**summary,amp_skips=0,unique_tokens=4034,logs=list(map(asset,logs+[root/'complete.json']))))
    table('optimization.csv',rows)
    return records


def main():
    rec=train()
    if '--training' in sys.argv: return
    val=read(D/'shared_forward_audit.json')
    assert len(set(val['shared_fields_sha256'].values()))==1 and val['before']==val['after']
    assert len(val['calls'])==8 and set(val['calls'].values())=={6019} and val['scenes']==150
    assert all(asset(p['path'])==p for p in val['chunks'])
    tests=read(W/'intervene.json')
    assert tests['max_replay_error_m']<2e-5 and len(tests['names'])==72
    receipts={}
    for k in FORMAL+tests['names']:
        path=W/(k+'.npy')
        obj=asset(path)
        result=scores(k)
        assert obj['sha256']==result['prediction']==(val['outputs'] if k in FORMAL else tests['receipts'])[k]['sha256']
        for c in C:
            t=result[c]['totals']
            assert (t['hit']-.5*t['fp'])/t['gt']==result['metrics'][c+'_EPA']
        receipts[k]=dict(prediction=obj,score=asset(W/(k+'.score.json')),seconds=result['seconds'])
    base=D.parent/'pnp_full_validation_v1'
    models=read(base/'frozen_models.json')
    for ck in models.values(): assert asset(ck['path'])==ck
    data=[Path('projects/configs/pnp_expanded_training/train.py'),base/'resolved_config.py',
          D.parent/'pnp_expanded_training_v1/dataset_manifest.json',base/'dataset_manifest.json',
          Path('../reproduction_assets/pnp_expanded_training_v1/infos/nuscenes_infos_train.pkl'),
          W.parent/'pnp_full_validation_v1/infos/nuscenes_infos_val.pkl']
    assert not read(D/'screen.json')['trigger']
    write(D/'experiment_manifest.json',dict(start='f4ee2f35497253b0ca0a708e078ef76e495b70fc',
        preregistration='c71216e55390d5bb2bc4147980ec751040336d85',branch='research/oracle-motion-state-v1',
        environment=dict(python=sys.version.split()[0],packages={k:version(k) for k in ['numpy','torch','scipy','matplotlib','nuscenes-devkit']}),
        code=[asset(p) for p in sorted(Path('reproduction').glob('omsia*.py'))],assets=list(map(asset,data)),
        frozen=models,formal_train=rec,extra_train=0,full_validation_streams=1,official_val_role='development',
        evidence=[asset(p) for p in [D/'protocol.md',D/'shared_forward_audit.json',D/'engineering_report.json',
            W/'cohort.npz',W/'compact.pkl',W/'filtered.pkl',W/'scene_audit.json',W/'intervene.json',*sorted(W.glob('*.log'))]],
        predictions_and_scores=receipts,formal_models=FORMAL,interventions=tests['names'],decision='DETECTION_COVERAGE_PRIORITY'))
    samples=lines(W/'resources.jsonl')
    used=int(subprocess.check_output(['du','-sB1',str(W)]).split()[0])
    work=shutil.disk_usage('.').free
    assert min(work,min(x['work'] for x in samples))>=8*2**30 and used<=55*2**30
    write(D/'resource_summary.json',dict(hardware='RTX 5070 Ti 16GB, driver 570.133.07',samples=len(samples),
        dataset_weight_download_bytes=0,training_seconds=sum(x['seconds'] for x in rec),
        train_microsteps_per_arm=20160,effective_updates_per_arm=420,amp_skips=0,heads=16,train_shared_forwards=40320,
        head_microsteps=322560,head_updates=6720,engineering_separate_microsteps=96,
        inference_seconds=val['elapsed_s'],intervention_replay_seconds=tests['seconds'],
        formal_scoring_seconds=sum(receipts[k]['seconds'] for k in FORMAL),
        intervention_scoring_seconds=sum(receipts[k]['seconds'] for k in tests['names']),
        scoring_scope='per-model timers exclude imports, common preprocessing, independent transition audit and duplicate reference checks',
        gpu_sample_peak_mib=max(int(x['gpu'].split(',')[0]) for x in samples),
        torch_training_allocated_peak_mib=max(x['peak_allocated_mib'] for x in rec),
        torch_validation_allocated_peak_mib=val['peak_mib'],system_ram_bytes=psutil.virtual_memory().total,
        system_used_ram_sample_peak_bytes=psutil.virtual_memory().total-min(x['ram'] for x in samples),
        monitoring='30 s system samples during jobs, not process RSS or continuous extrema',home_start=120694915072,
        home_free=shutil.disk_usage(W).free,home_sample_min=min(x['home'] for x in samples),run_directory_bytes=used,
        work_start=9529683968,work_free=work,work_sample_min=min(x['work'] for x in samples)))


if __name__=='__main__': main()
