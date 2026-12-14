"""Check preregistered criteria and produce local evidence receipts without any model calls."""
import csv, hashlib
import subprocess
from reproduction.full_data import AS, DOC, ROOT, BUDGET, read, save, f, shutil, Path, GiB

PREREG='7fddaa6e68c11094d544b3c090a8ee82b6e32dfa'
BASE='7526f4d267b79e0bdaab364a156eea84532e2b33'


def artifact(path):
    return dict(path=str(path),bytes=path.stat().st_size,sha256=f.sha(path))


def main():
    assert subprocess.check_output(['git','rev-parse',PREREG+'^'],text=True).strip()==BASE
    m=read(DOC/'dataset_manifest.json')
    a=read(DOC/'shared_forward_audit.json')
    d=read(DOC/'download_manifest.json')
    local=next(x for x in d["archives"] if x["source"]=="local_validated_archive")
    digest=hashlib.md5()
    parts=0
    with (AS/"trainval_interface"/local["archive"]).open("rb") as fd:
        while block:=fd.read(8388608):
            digest.update(hashlib.md5(block).digest())
            parts+=1
    etag=f"{digest.hexdigest()}-{parts}"
    assert etag==local["etag"].strip(chr(34))
    assert all(x["full_stream_multipart_etag_verified"] for x in d["archives"] if x!=local)
    assert m['inference_order_sha256']==a['inference_order']==read(ROOT/'scene_audit.json')['sequence_sha256']
    assert a['before']==a['after'] and len(set(a['shared_fields_sha256'].values()))==1
    for k in a['chunks']: assert k==artifact(Path(k['path']))
    for k in read(DOC/'frozen_models.json').values(): assert k==artifact(Path(k['path']))
    pair=read(DOC/'paired_forecast_results.json')
    arms=['A0','R0','R1']
    raw={name:read(ROOT/name/'metrics.json') for name in arms}
    rows=list(csv.DictReader((DOC/'metrics_full_val.csv').open()))
    assert [x['model'] for x in rows]==arms
    frozen={k:v for k,v in raw['A0']['metrics'].items()
            if k.startswith('img_bbox_NuScenes/') or k in ('mAP_normal','ped_crossing','divider','boundary')}
    for name,item in raw.items():
        assert a['shared_fields_sha256'][name]==item['shared_sha256']
        assert all(item['metrics'][k]==v for k,v in frozen.items())
    delta={x['model']:{k:float(x[k])-float(rows[0][k]) for k in
          ('EPA_macro','car_EPA','pedestrian_EPA','planning_L2','obj_col','obj_box_col')} for x in rows[1:]}
    avg=sum(x['EPA_macro'] for x in delta.values())/2
    tests=dict(positive_both=all(x['EPA_macro']>0 for x in delta.values()),mean_at_least_003=avg>=.003,
        class_floor=all(x[k]>=-.005 for x in delta.values() for k in ('car_EPA','pedestrian_EPA')),
        common_direction=all(p[k]['mean']<0 for c in pair.values() for p in c['delta'].values()
                             for k in ('minADE','minFDE')),frozen_equal=True,planning_reported=True)
    decision='SUPPORTED' if all(tests.values()) else 'NOT_ESTABLISHED'
    files=[p for p in ROOT.iterdir() if p.is_file()]
    for arm in arms: files.extend(p for p in (ROOT/arm).iterdir() if p.is_file())
    files.extend(p for p in DOC.iterdir() if p.suffix in ('.csv','.py','.json') and
                 p.name not in ('experiment_manifest.json','resource_report.json'))
    files.extend((ROOT/'nuscenes/v1.0-trainval').glob('*.json'))
    files.extend([Path(m['infos']),DOC/'protocol.md'])
    save(DOC/'experiment_manifest.json',dict(local_06_etag_rechecked_at_archive=etag,base=BASE,preregistration=PREREG,training=0,
         successful_native_streams=1,failed_streams=0,native_scores=3,scoring_workers_map=4,
         branch='research/pnp-full-validation-v1',models=read(DOC/'frozen_models.json'),
         data=m['summary'],shared_chunk_inventory='shared_forward_audit.json',equal_frozen_metrics=len(frozen),
         delta=delta,mean_delta_macro=avg,conditions=tests,decision=f'FROZEN_REFINEMENT_BENEFIT_{decision}_ON_FULL_VAL',
         artifacts=[artifact(p) for p in sorted(files)]))
    used=int(subprocess.check_output(['du','-sB1',ROOT]).split()[0])
    free={k:shutil.disk_usage(path).free for k,path in [('work','.'),('home',ROOT),('tmp','/tmp')]}
    assert used<59*GiB and free['work']>=8*GiB
    save(DOC/'resource_report.json',dict(initial_and_caps_bytes=BUDGET,available_bytes=free,
         HTTP_response_body_bytes=d['http_response_body_bytes'],new_sensors_bytes=d['new_sensor_bytes'],
         new_can_bytes=d['new_can_bytes'],allocated_home_tree_bytes=used,
         peak_disk_bytes=None,measurement='Allocated blocks at archive time. Transient peaks not continuously sampled.',
         inference_seconds=a['elapsed_s'],gpu='RTX 5070 Ti',peak_torch_allocated_MiB=a['peak_mib'],
         converter_seconds=m['converter']['seconds'],prediction_bytes=sum(x['bytes'] for x in a['chunks']),
         native_evaluate_seconds={k:v['seconds'] for k,v in raw.items()}))
    print(decision,avg,delta,tests,len(frozen),used,free)


if __name__=='__main__':
    main()
