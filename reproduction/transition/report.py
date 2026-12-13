"""Offline export from completed receipts only. No model imports."""
from pathlib import Path
import csv
import json
import runpy
import sys
import shutil

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import BASE, WORK, LOCAL, SCRATCH, SHA, REV, CFG, CLONE, save, digest

DOC=BASE/'docs/research/pnp_platform_transition_v1'
OME=DOC.parent/'ome_pnp_v1'
TOOLS=runpy.run_path(str(BASE/'reproduction/pnp_diagnosis_metrics.py'))


def read(p):
    return json.loads(p.read_text())


def asset(p):
    return dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p))


def check_config(split,mode):
    """Allow only dataset class spelling, output root and extra metadata identifier."""
    def fields(path):
        cfg=runpy.run_path(str(path))
        data=cfg['data']['test']
        data.pop('work_dir')
        for part in (data,data['eval_config']):
            part['type']=part['type'].removesuffix('_roboAD')
        collect=data['pipeline'][-1]['meta_keys']
        if 'scene_token' in collect:
            collect.remove('scene_token')
        return data, {k:cfg[k] for k in ('input_shape','class_names','map_class_names',
                     'fut_mode','fut_ts','ego_fut_mode','ego_fut_ts','img_norm_cfg')},cfg['eval_mode']
    data,params,_=fields(WORK/split/'resolved_config.py')
    checked=[]
    for seed in (0,1):
        root=BASE/f'work_dirs/ome_pnp_v1/seed{seed}_{split}'
        path=root/'resolved_config.py'
        assert fields(path)==(data,params,mode)
        assert read(root/'actual_sample_order.json')['tokens']==read(WORK/split/'data.json')['tokens']
        checked.append(asset(path))
    return checked


def check_assets():
    history=read(OME/'experiment_manifest.json')
    t2=read(BASE/history['t2']['path'])
    preserved=[]
    for ref in [history['official'],*(history['training'][s]['frozen_r'] for s in ('0','1')),
                history['t2'],dict(path=t2['train_infos'],sha256=t2['train_infos_sha256'])]:
        current=asset(BASE/ref['path'])
        assert current['sha256']==ref['sha256']
        preserved.append(current)
    return preserved


def export():
    hf=read(WORK/'hf.json')
    ck=asset(LOCAL/'iter_29300.pth')
    assert ck['sha256']==SHA==hf['siblings'][1]['lfs']['sha256']
    old=read(BASE/'work_dirs/ome_pnp_v1/github_receipt.json')
    dec='projects/mmdet3d_plugin/models/detection3d/decoder.py'
    assert digest(BASE/dec)==digest(CLONE/'open_loop'/dec)
    m=dict(base=old['remote_sha'],branch='research/pnp-platform-transition-v1',
           training_runs=0,new_scenes=0,successful_full_inferences=2,complete_scene_checks=1,
           upstream='https://github.com/adept-thu/MomAD',revision=REV,
           config=asset(CLONE/'open_loop'/CFG),hf=hf,checkpoint=ck,
           diagnosis=read(WORK/'diagnosis.json'),decoded=read(WORK/'decoded.json'),compatibility=read(WORK/'prepare.json'),formula_audit=read(WORK/'formula_audit.json'),
           identical_detection_decoder_sha256=digest(BASE/dec),
           scripts=[asset(i) for i in sorted(Path(__file__).parent.glob('*.py'))],runs={},
           preserved_assets_matched=check_assets(),
           historical_sources=[asset(OME/f'metrics_{s}.csv') for s in ('s1','h1')])
    disks=[BASE,SCRATCH,LOCAL]
    initial=[9534025728,5155540992,167049555968]
    minimum=list(initial)
    r=dict(cpu_ram_gib_approx=31,gpu='NVIDIA GeForce RTX 5070 Ti',gpu_total_mib=16303,
           gpu_free_initial_mib=15161,driver='570.133.07',weights_get=dict(status=200,
           seconds=364.301207,bytes=ck['bytes']),new_nuscenes_bytes=0,
           disk_order=[str(d) for d in disks],initial_free_bytes=initial,work_floor_gib=8,
           sampling='df every 2s during suite + initial/final. GPU allocator maxima and per-frame device samples',
           runs={})
    out=[]
    for split,n in [('scene',41),('S1',765),('H1',761)]:
        folder=WORK/split
        a=read(folder/'inference.json')
        d=read(folder/'data.json')
        assert a['frames']==n==len(d['tokens']) and a['weights_before']==a['weights_after']
        assert a['prediction']==asset(Path(a['prediction']['path']))
        events=[]
        for f in sorted(folder.glob('*-*.json')):
            e=read(f)
            e['log']=asset(Path(e['log']))
            events.append(e)
            minimum=[min(x,y) for x,y in zip(minimum,e['min_free_bytes'])]
        assert sum(e['code']==0 and e['command'][-1]=='infer' for e in events)==1
        m['runs'][split]=dict(config=asset(folder/'resolved_config.py'),load=read(folder/'load.json'),
            data=asset(folder/'data.json'),blocks=d['blocks'],infos=asset(Path(d['infos'])),
            raw=d['raw'],inference=a,attempts=events)
        r['runs'][split]={k:v for k,v in a.items() if k.endswith(('_s','_mib')) or k in ('ms_per_frame','frames')}
        if split=='scene':
            continue
        score=read(folder/'metrics.json')
        assert score['prediction_sha256']==a['prediction']['sha256']
        m['runs'][split].update(score=asset(folder/'metrics.json'),mode=score['eval_mode'],
            native_metrics=score['metrics'],undefined_metrics=score['undefined'],
            matched_configs_and_order=check_config(split,score['eval_mode']))
        r['runs'][split]['scoring_s']=score['seconds']
        log,=[e['log']['path'] for e in events if e['command'][-1]=='score' and e['code']==0]
        raw=score['metrics']
        with (OME/f'metrics_{split.lower()}.csv').open() as f:
            for row in csv.DictReader(f):
                if row['model'] in ('A0','R'):
                    out.append(dict(row,source='OME archive',frames=n))
        row=dict(split=split,stream_seed=0,model='MomAD',source='this run',frames=n)
        row.update({k:raw[v] for k,v in TOOLS['METRIC_KEYS'].items()})
        assert all(row[k] is not None for k in TOOLS['METRIC_KEYS'])
        row.update(TOOLS['planning_horizons'](Path(log),raw))
        row.update(EPA_macro=(row['car_EPA']+row['pedestrian_EPA'])/2,Consist_native_only=raw['Consist'],
                   **r['runs'][split])
        out.append(row)
        print(split,row)
    assert len(out)==10
    with (DOC/'baseline_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in out for k in row)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    save(DOC/'experiment_manifest.json',m)
    r['free_bytes_at_export']=[shutil.disk_usage(p).free for p in disks]
    r['min_observed_free_bytes']=[min(x,y) for x,y in zip(minimum,r['free_bytes_at_export'])]
    assert r['min_observed_free_bytes'][0]>=8*2**30
    save(DOC/'resource_report.json',r)


if __name__=='__main__':
    export()
