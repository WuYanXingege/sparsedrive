"""Official validation only. Reuse H1 streaming and table builder, no gap filter."""
from pathlib import Path
import sys,json,shutil,pickle
from collections import defaultdict
from reproduction import h1_fetch as f,h1_data as h,h1_select as s

ROOT=Path('/home/ee615/pnp_full_validation_v1')
RAW=ROOT/'nuscenes'
RUN=ROOT/'acquisition'
DOC=Path('docs/research/pnp_full_validation_v1')
AS=s.DATA
read=h.read
save=h.write
GiB=2**30
BUDGET=dict(start_work=9531826176,start_home=158135414784,start_tmp=5208600576,
            http_cap=45*GiB,new_disk_cap=60*GiB,work_floor=8*GiB)
sources=[AS/x for x in ['trainval06_eb_pnp_s1/nuscenes','pnp_recording_holdout_v1/nuscenes',
             'nuscenes-mini','trainval_interface/nuscenes-trainval-subset','pnp_expanded_training_v1/nuscenes']]


def select():
    t=read(AS/'pnp_expanded_training_v1/selection.json')
    meta=h.original_metadata(t)
    scenes=read(meta/'scene.json')
    used,logs,groups=s.exclusion_sets(scenes,meta)
    by={x['token']:x for x in scenes}
    tlogs=set()
    for role,rows in [('H1',read(s.OUTPUT/'selection.json')['splits']['val']['scenes']),
                      ('T2',t['splits']['train']['scenes'])]:
        groups[role]=[]
        for r in rows:
            assert by[r['token']]['log_token']==r['log_token']
            if role=='T2':
                assert r['name'] in s.splits.train
                tlogs.add(r['log_token'])
            groups[role].append(dict(scene_token=r['token'],log_token=r['log_token'],name=r['name']))
            used.add(r['token'])
            logs.add(r['log_token'])
    assert len(tlogs)==49
    val=sorted([r for r in scenes if r['name'] in s.splits.val],key=lambda r:r['name'])
    assert len(val)==150 and set(s.splits.val)=={r['name'] for r in val}
    samples=defaultdict(list)
    for r in read(meta/'sample.json'): samples[r['scene_token']].append(r)
    loc={r['token']:r['location'] for r in read(meta/'log.json')}
    tokens=[]
    for r in val:
        seq=sorted(samples[r['token']],key=lambda z:z['timestamp'])
        ids=[a['token'] for a in seq]
        assert len(ids)==r['nbr_samples']==len(set(a['timestamp'] for a in seq))
        assert [a['prev'] for a in seq]==['']+ids[:-1] and [a['next'] for a in seq]==ids[1:]+['']
        assert (ids[0],ids[-1])==(r['first_sample_token'],r['last_sample_token'])
        group='D_seen' if r['token'] in used else 'D_new_scene' if r['log_token'] in logs else 'D_new_log'
        r.update(group=group,location=loc[r['log_token']],sample_tokens=ids,start=seq[0]['timestamp'],end=seq[-1]['timestamp'])
        tokens+=ids
    token_set=set(tokens)
    assert len(tokens)==len(token_set)==6019
    summary={}
    for g in ('full','D_seen','D_new_scene','D_new_log'):
        rows=[r for r in val if g=='full' or r['group']==g]
        logset={r['log_token'] for r in rows}
        summary[g]=dict(scenes=len(rows),frames=sum(r['nbr_samples'] for r in rows),
                      logs=len(logset),t2_intersection=sorted(tlogs&logset))
    print(summary,flush=True)
    paths=defaultdict(dict)
    for r in h.read_rows(meta/'sample_data.json'):
        if r['sample_token'] in token_set and r['is_key_frame']:
            p=Path(r['filename'])
            if p.parts[1] in h.CHANNELS:
                assert len(p.parts)==3 and p.parts[0]=='samples' and p.parts[1] not in paths[r['sample_token']]
                paths[r['sample_token']][p.parts[1]]=str(p)
    assert all(set(paths[i])==h.CHANNELS for i in tokens)
    files=sorted({p for v in paths.values() for p in v.values()})
    assert len(files)==42133
    target=ROOT/'required_sensor_files.txt'
    target.write_text('\n'.join(files)+'\n')
    manifest=dict(metadata_root=str(meta),metadata_table_sha256=t['metadata_table_sha256'],history=groups,
                  summary=summary,required_sensor_files_sha256=f.sha(target),required_sensor_file_count=len(files),
                  splits={'val':dict(scenes=val)},order='scene name then increasing timestamp',budget=BUDGET)
    save(ROOT/'selection.json',manifest)
    save(DOC/'dataset_manifest.json',manifest,False)


def order(sel,scenes,samples,logs):
    by={r['token']:r for r in samples}
    seq=[by[t] for r in sel['splits']['val']['scenes'] for t in r['sample_tokens']]
    return seq,None


def setup():
    f.ROOT=h.H1=ROOT
    f.DATA=h.RAW=RAW
    h.INFOS=ROOT/'infos'
    h.validate_selection=order
    f.RUN=RUN
    f.NET=RUN/'network.jsonl'
    f.MEMBERS=RUN/'members.jsonl'
    f.PLAN=RUN/'object_plan.json'
    f.budgets=lambda:dict(body=45*GiB-64*2**20,network=45*GiB,floor=BUDGET['start_home']-59*GiB)
    f.sampled_host_bytes=lambda live:None
    assert shutil.disk_usage('.').free>8*GiB
    (RUN/'transport.txt').write_text('direct_cf\n')


def fetch():
    sel=read(ROOT/'selection.json')
    assert f.sha(ROOT/'required_sensor_files.txt')==sel['required_sensor_files_sha256']
    wanted=set((ROOT/'required_sensor_files.txt').read_text().splitlines())
    known=f.entries(f.MEMBERS)
    for r in known:
        assert f.sha(RAW/r['path'])==r['sha256']
        wanted.remove(r['path'])
    for rel in sorted(wanted.copy()):
        src=next((p/rel for p in sources if (p/rel).is_file()),None)
        if src is None: continue
        dest=RAW/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        f.sensor_format(src,rel)
        if not dest.exists(): dest.symlink_to(src.resolve())
        assert dest.resolve()==src.resolve()
        f.append(f.MEMBERS,dict(path=rel,archive='local',source=str(src),bytes=src.stat().st_size,sha256=f.sha(src)))
        wanted.remove(rel)
    print('Remaining sensors',len(wanted),flush=True)
    plan=f.plan() if not f.PLAN.exists() else read(f.PLAN)
    assert all('etag' in r for r in plan)
    old=Path('work_dirs/pnp_expanded_training_v1/acquisition/official_catalog.json')
    if old.exists(): shutil.copyfile(old,RUN/old.name)
    meter=f.Meter(range_bytes=4*2**20)
    names=[r['name'] for r in sel['splits']['val']['scenes']]
    # Existing H1 CAN messages are also reusable. Supply them via the verified receipt.
    prior=read(RUN/'can.json') if (RUN/'can.json').exists() else {}
    for scene in names:
        for kind in f.CAN_FIELDS:
            rel=f'can_bus/{scene}_{kind}.json'
            src=sources[1]/rel
            if src.exists():
                dest=RAW/rel
                dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.exists(): dest.symlink_to(src.resolve())
                assert dest.resolve()==src.resolve()
                f.inspect_can(src,kind)
                prior[rel]=dict(source=str(src),bytes=src.stat().st_size,sha256=f.sha(src),locally_referenced=True)
    save(RUN/'can.json',prior)
    f.acquire_can(meter,plan[-1],names)
    for obj in sorted(plan[:-1],key=lambda r:r['name']!=f.ARCHIVES[5]):
        recheck={r['path']:r for r in known if r['archive']==obj['name']}
        if wanted or recheck: f.scan(meter,obj,wanted,32,recheck)
    assert not wanted
    print('All required members verified')


if __name__=='__main__':
    setup()
    stage=sys.argv[1]
    if stage=='select': select()
    if stage=='fetch': fetch()
    if stage=='tables': h.build_metadata(read(ROOT/'selection.json'))
    if stage=='convert':
        h.INFOS.mkdir(exist_ok=True)
        h.convert()
