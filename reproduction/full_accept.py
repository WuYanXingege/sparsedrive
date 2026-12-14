"""Revalidate S2, inputs, transfer ledger and frozen weights before any GPU call."""
from reproduction.full_data import *
import numpy as np
from collections import Counter
from mmcv import Config
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from reproduction.gdc_geometry import REF,A0

INFO=ROOT/'infos/nuscenes_infos_val.pkl'
CFG=DOC/'resolved_config.py'
MODELS=DOC/'frozen_models.json'


def weights():
    gdc=read(DOC.parent/'gdc_pnp_v1/experiment_manifest.json')
    models={'A0':gdc['official'],**{'R'+i:gdc['training'][i]['checkpoints']['R'] for i in '01'}}
    assert models['A0']['sha256']==A0
    for spec in models.values():
        assert f.sha(Path(spec['path']))==spec['sha256']
    return models


def download():
    ledger=f.entries(RUN/'network.jsonl')
    reserve={x['id']:x['reserve'] for x in ledger if 'reserve' in x}
    bodies=[r for r in ledger if 'received' in r]
    total=sum(x['received'] for x in bodies)
    closed={r["id"] for r in bodies}
    pending=sum(n for i,n in reserve.items() if i not in closed)
    assert total+pending<45*GiB
    rows=f.entries(RUN/'members.jsonl')
    sel=read(ROOT/'selection.json')
    files=ROOT/'required_sensor_files.txt'
    assert f.sha(files)==sel['required_sensor_files_sha256']
    whitelist=set(files.read_text().splitlines())
    assert len(rows)==len(whitelist)==42133 and set(x['path'] for x in rows)==whitelist
    can=read(RUN/'can.json')
    assert len(can)==300
    for rel,r in can.items():
        assert f.sha(RAW/rel)==r['sha256']
        f.inspect_can(RAW/rel,rel.split('_')[-1].split('.')[0])
    for r in rows:
        assert f.sha(RAW/r['path'])==r['sha256']
    receipts=[read(p) for p in sorted(RUN.glob('*.tgz.json'))]
    for r in receipts:
        if r["source"]=="local_validated_archive":
            import hashlib
            md5=hashlib.md5()
            with (AS/"trainval_interface"/r["archive"]).open("rb") as src:
                for block in iter(lambda:src.read(2**20),b""): md5.update(block)
            r["computed_md5"]=md5.hexdigest()
            r["official_md5_verified"]=r["computed_md5"]==r["official_md5"]
    assert all(r['gzip_eof_crc_verified'] for r in receipts)
    assert set(r['archive'] for r in rows)-{'local'}<={r['archive'] for r in receipts}
    save(DOC/'download_manifest.json',dict(objects=read(RUN/'object_plan.json'),archives=receipts,
        source_md5_catalog='previously cached official catalog from T2',budget=BUDGET,
        http_response_body_bytes=total,reserved_unclosed_bytes=pending,requests=len(bodies),
        failures=[r for r in bodies if r['error']],requests_ledger_sha256=f.sha(RUN/'network.jsonl'),
        sensors_by_source=Counter(r['archive'] for r in rows),can_files=len(can),
        linked_can=sum(bool(r.get('locally_referenced')) for r in can.values()),
        new_can_bytes=sum(r['bytes'] for r in can.values() if not r.get('locally_referenced')),
        new_sensor_bytes=sum(r['bytes'] for r in rows if r['archive']!='local'),
        reused_sensor_bytes=sum(r['bytes'] for r in rows if r['archive']=='local'),
        local_ledger=str(RUN),sensor_sha256_ledger=f.sha(RUN/'members.jsonl'),can_sha256_ledger=f.sha(RUN/'can.json')))


def accept():
    m=read(ROOT/'selection.json')
    rows=m['splits']['val']['scenes']
    assert set(r['name'] for r in rows)==set(s.splits.val)
    assert len(rows)==150
    assert not pickle.load(open(INFO.parent/'nuscenes_infos_train.pkl','rb'))['infos']
    cfg=Config.fromfile(str(REF['H1']/'resolved_config.py'))
    cfg.data.test.pop('samples_per_gpu',None)
    cfg.model.pretrained=cfg.model.train_cfg=None
    for part in (cfg.data.test,cfg.data.test.eval_config):
        part.ann_file=str(INFO)
        part.data_root=str(RAW)+'/'
        part.load_interval=1
    assert cfg.model.head.variant=='A' and cfg.use_deformable_func and cfg.temporal_boundary_policy=='scene_reset'
    cfg.work_dir=cfg.data.test.work_dir=str(ROOT)
    cfg.dump(str(CFG))
    ds=build_dataset(cfg.data.test)
    seq=[r['token'] for r in ds.data_infos]
    order=[t for r in rows for t in r['sample_tokens']]
    assert len(seq)==len(set(seq))==6019 and set(seq)==set(order)
    assert seq==[t for r in sorted(rows,key=lambda x:x['start']) for t in r['sample_tokens']]
    tokens={r['token']:r for r in read(RAW/h.VERSION/'sample.json')}
    assert set(seq)==set(tokens)
    valid=0
    for i,x in enumerate(ds.data_infos):
        t= tokens[x['token']]
        assert x['scene_token']==t['scene_token'] and x['timestamp']==t['timestamp']
        a=ds.get_ann_info(i)
        assert a['gt_agent_fut_trajs'].shape[1:]==(12,2)
        assert a['gt_ego_fut_trajs'].shape==(6,2)
        assert len(a['fut_boxes'])==int(a['gt_ego_fut_masks'].sum())
        assert np.isfinite(x['ego_status']).all() and np.any(x['ego_status'])
        valid+=int(a['gt_ego_fut_masks'].all())
    m.update(scope='S2_FULL_OFFICIAL_VAL',status='ACCEPTED',metadata=read(ROOT/'metadata_receipt.json'),
             converter=read(ROOT/'converter_receipt.json'),infos=str(INFO),infos_sha256=f.sha(INFO),
             planning_complete=valid,config_sha256=f.sha(CFG),inference_order_sha256=h.order_hash(order),
             native_timestamp_order_sha256=h.order_hash(seq),raw_root=str(RAW))
    save(DOC/'dataset_manifest.json',m,False)
    save(MODELS,weights())
    print(m['summary'],valid,weights())


if __name__=='__main__':
    if sys.argv[1]=='download': download()
    else: accept()
