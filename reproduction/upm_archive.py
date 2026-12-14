"""Offline validation of final receipts and frozen decision predicates."""
import hashlib,subprocess,shutil,csv,json
from reproduction.upm_stats import read,write,W,D,FORMAL,C,np,Path
from importlib.metadata import version
import torch


def spec(p):
    p=Path(p)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def lines(p):
    return [json.loads(row) for row in p.read_text().splitlines()]


def main():
    prior='84817c467a9aad3a8756b2d87bb195fcb08ebd88'
    base='6bf11eb7ba747cc15316192c0da9afc9c251465f'
    assert subprocess.check_output(['git','rev-parse',prior+'^'],text=True).strip()==base
    subprocess.check_call(['git','diff','--exit-code',prior,'--','reproduction/upm.py',
                           'reproduction/upm_train.py',str(D/'protocol.md'),str(D/'prior.json')])
    meta=D.parent/'pnp_full_validation_v1'
    hist=read(meta/'dataset_manifest.json')
    models=read(meta/'frozen_models.json')
    assert all(spec(v['path'])==v for v in models.values())
    assert spec(hist['infos'])['sha256']==hist['infos_sha256']
    audit=read(D/'shared_forward_audit.json')
    assert hist['inference_order_sha256']==audit['inference_order']
    assert audit['before']==audit['after'] and len(set(audit['shared_fields_sha256'].values()))==1
    train={}
    for seed in '01':
        path=W/('seed'+seed)
        z=read(path/'complete.json')
        assert len(set(z['initial'].values()))==1 and z['base_parameters_buffers_before']==z['base_parameters_buffers_after']
        assert z['microsteps']==z['forwards']==20160 and set(z['updates'].values())=={420}
        losses=lines(next(path.glob('loss-*.jsonl')))
        trace=lines(next(path.glob('trace-*.jsonl')))
        assert len(trace)==20160 and len(losses)==1260
        z['unique_tokens']=len({x[1] for x in trace})
        z['loss_summary']={}
        for arm in 'DFU':
            ck=z['checkpoints'][arm]
            assert spec(ck['path'])==ck
            t=torch.load(ck['path'],map_location='cpu',weights_only=False)
            assert t['scheduler']['successful']==420 and t['seed']==int(seed) and t['arm']==arm and t['micro']==20160
            assert t['a0']==models['A0']['sha256']
            x=[r for r in losses if r['arm']==arm]
            assert all(r['updates']==j and r['step']==48*j and r['success'] for j,r in enumerate(x,1))
            assert all(r['lr']==losses[j*3]['lr'] for j,r in enumerate(x))
            loss=np.array([r['trajectory_state_energy'] for r in x])
            assert np.isfinite(loss).all()
            gradient=z['gradients'][arm]
            count=sum(t['adapter'][k].numel() for k,v in gradient.items() if v>1e-7)
            z['loss_summary'][arm]=dict(first20=loss[:20].mean(0).tolist(),last20=loss[-20:].mean(0).tolist(),
               max_grad=max(r['grad_norm'] for r in x),active_parameters=count,
               nonzero_elements=sum(z['active'][arm]['20160'].values()))
        train[seed]=z
    assert train['0']['initial']!=train['1']['initial']
    write('training_audit.json',train)
    raw={k:read(W/k/'metrics.json') for k in FORMAL}
    frozen={k:v for k,v in raw['A0']['metrics'].items() if k.startswith('img_bbox_NuScenes/') or
            k in ('ped_crossing','divider','boundary','mAP_normal')}
    for k,r in raw.items():
        assert r['shared_sha256']==audit['shared_fields_sha256'][k]
        assert all(r['metrics'][x]==v for x,v in frozen.items())
    pairs=read(D/'paired_forecast_results.json')
    thresholds={'A0':.005,'R':.002,'D':.002,'F':.001}
    passed={}
    for ref,lim in thresholds.items():
        v=[pairs['epa']['U'+s+'-'+(ref if ref=='A0' else ref+s)] for s in '01']
        delta=[x['macro']['delta'] for x in v]
        passed[ref]=min(delta)>0 and sum(delta)/2>=lim and (ref!='A0' or min(x[c]['delta'] for x in v for c in C)>=-.003)
    common=pairs['common']
    cap=all(common[c]['U'+s+'-R'+s][k]['mean']<=v for c in C for s in '01'
            for k,v in dict(minADE=.005,minFDE=.010,MR=.002).items())
    support=any(all(common[c]['U'+s+'-R'+s][k]['ci95_high']<0 for s in '01') for c in C for k in ['minFDE','MR'])
    cal={(r['arm'],r['cls'],r['kind']):r for r in csv.DictReader(open(D/'uncertainty_calibration.csv'))}
    calibration=all(float(cal[u,c,'learned'][k])<float(cal[u,c,'fixed'][k])
                    for u in ('U0','U1') for c in C for k in ('NLL','coverage_mae'))
    shuffle=all(pairs['epa']['U'+s+'-shuffle'+s]['macro']['delta']>0 for s in '01')
    coverage=any(all(common[c]['U'+s+'-mean'+s]['MR']['mean']<0 for s in '01') for c in C)
    changed=all(float(x['changed'])>0 for x in csv.DictReader(open(D/'mechanism_intervention.csv')) if x['arm'].startswith('mean'))
    partial=all(common[c]['U'+s+'-A0'][k]['ci95_high']<0 for s in '01' for c in C for k in ('minADE','minFDE'))
    assert not any(passed.values()) and not any([cap,support,calibration,shuffle,coverage]) and changed and partial
    checks=dict(epa=passed,quality_cap=cap,quality_support=support,calibration=calibration,shuffle=shuffle,
                coverage_vs_mean=coverage,changes_output=changed,frozen=True,paired_distance_vs_A0=partial)
    paths=list(W.glob('*.log'))+[W/x for x in ('cohort.npz','scene_audit.json','resources.jsonl','filtered.pkl','current_filtered.pkl')]
    for arm in FORMAL: paths.extend([W/arm/'metrics.json',W/arm/'score.log'])
    for seed in '01':
        for pat in ('*.jsonl','*.json','*.pth'): paths.extend((W/('seed'+seed)).glob(pat))
    paths.extend([meta/'resolved_config.py',meta/'dataset_manifest.json',D/'protocol.md',D/'prior.json'])
    paths.extend((W/'A0').glob('*.json'))
    write('experiment_manifest.json',dict(base=base,preregistration=prior,branch='research/upm-pnp-v1',
        decision='UPM_PARTIAL_EVIDENCE',checks=checks,models=models,training=6,training_sources='training_audit.json',
        validation=hist['summary'],T2_sha256=spec('../reproduction_assets/pnp_expanded_training_v1/infos/nuscenes_infos_train.pkl')['sha256'],
        frozen_fields=len(frozen),shared_prediction_index='shared_forward_audit.json',formal_motion_planning=9,
        native_detection_tracking_map=1,interventions=12,validation_streams=1,artifacts=[spec(p) for p in sorted(set(paths))]))
    samples=lines(W/'resources.jsonl')
    resources=dict(home_allocated=int(subprocess.check_output(['du','-sB1',W]).split()[0]),
        free_work=shutil.disk_usage('.').free,free_home=shutil.disk_usage(W).free,
        min_sampled_work=min(x['work'] for x in samples),min_sampled_home=min(x['home'] for x in samples),
        min_available_ram=min(x['ram'] for x in samples),sample_count=len(samples),
        device_MiB_max_sampled=max(int(x['gpu'].split(',')[0]) for x in samples),
        utilization_percent_max_sampled=max(int(x['gpu'].split(',')[1]) for x in samples),
        torch_peak_training_MiB=max(x['peak_allocated_mib'] for x in train.values()),
        torch_peak_eval_MiB=audit['peak_mib'],inference_seconds=audit['elapsed_s'],
        training_seconds=[x['seconds'] for x in train.values()],native_eval_seconds={k:r['seconds'] for k,r in raw.items()},
        adapter_ms_per_frame={k:v/6019 for k,v in audit['adapter_ms'].items()},
        chunks_bytes=sum(v['bytes'] for e in audit['chunks'] for v in e.values()),new_dataset_download_bytes=0,
        package_versions={k:version(k) for k in ['torch','numpy','scipy','nuscenes-devkit','mmdet']})
    assert resources['min_sampled_work']>8*2**30 and resources['home_allocated']<60*2**30
    write('resource_summary.json',resources)
    print(checks,resources)


if __name__=='__main__': main()
