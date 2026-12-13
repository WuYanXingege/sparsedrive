"""Offline reporting only, preserving the native scorer's definitions."""
from pathlib import Path
import hashlib,json,csv,pickle,shutil
import numpy as np
from reproduction.ome_stats import errors,METRICS
from reproduction.gdc_geometry import interval,read
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS,planning_horizons
from reproduction.eb_pnp_v2_stats import write_json,write_csv

ROOT=Path('/home/ee615/vcm_pnp_v1')
DOC=Path('docs/research/vcm_pnp_v1')
WORK=Path('work_dirs/vcm_pnp_v1')
OME=Path('docs/research/ome_pnp_v1')


def asset(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return dict(path=str(p),size=p.stat().st_size,sha256=h.hexdigest())


def official(s,seed):
    a=np.load(f'work_dirs/ome_pnp_v1/seed{seed}_{s}/matched.npz')
    e=errors(a['A0'],a['gt'])
    return {k:dict(err=z,groups=[c],scene=sc,log=l) for k,z,c,sc,l in zip(a['key'],e,a['cls'],a['scene'],a['log'])}


def groups(gt):
    out={}
    for key,row in gt.items():
        for c in row['groups']:
            out.setdefault(c,[]).append(row)
    result={}
    for c,rows in out.items():
        m=[r for r in rows if r['matched']]
        result[c]=dict(gt=len(rows),logs=len({r['log'] for r in rows}),matched=len(m),
            matched_logs=len({r['log'] for r in m}),selected=sum(r['selected'] for r in m),
            evidence=sum(r['evidence'] for r in m),unselected_gt_fraction=1-sum(r['selected'] for r in m)/len(rows),
            evidence_fraction_matched=sum(r['evidence'] for r in m)/len(m) if m else None)
    return result


def pair(left,right):
    result={}
    for c in ('car','pedestrian'):
        x,y=[{k for k,r in g.items() if c in r['groups'] and 'err' in r} for g in (left,right)]
        shared=sorted(x&y)
        logs=[left[k]['log'] for k in shared]
        assert logs==[right[k]['log'] for k in shared]
        a,b=[np.array([g[k]['err'] for k in shared]).reshape(-1,3) for g in (left,right)]
        result[c]=dict(left=len(x),right=len(y),common=len(shared),only_left=len(x-y),only_right=len(y-x),
            logs=len(set(logs)),scenes=len({left[k]['scene'] for k in shared}),
            means=[dict(zip(METRICS,v.mean(0).tolist())) for v in (a,b)] if shared else None,
            delta={k:interval(logs,z) for k,z in zip(METRICS,(a-b).T)})
    return result


def run():
    train={}
    resources={}
    evaluations={}
    mechanisms={}
    pairs={}
    deltas={}
    for seed in '01':
        for arm in 'AIJ':
            name=arm+seed
            p=ROOT/name
            summary=read(p/'complete.json')
            ck=asset(p/'state.pth')
            assert summary['restored'] and ck['sha256']==summary['sha256']
            trace=asset(p/'trace-0.txt')
            meta=Path('../reproduction_assets/pnp_expanded_training_v1/nuscenes/v1.0-trainval')
            logs={s['token']:s['log_token'] for s in read(meta/'scene.json')}
            scenes={line.split()[2] for line in (p/'trace-0.txt').read_text().splitlines()}
            train[name]=dict(state=ck,trace=trace,complete=asset(p/'complete.json'),log=asset(ROOT/(name+'.log')),
                whitelist=asset(p/'whitelist.json'),scenes=len(scenes),logs=len({logs[s] for s in scenes}),
                sampler=summary['sampler'],changed=len(summary['changed']),buffers=summary['buffers'],
                digest=summary['digest'],skips=420-summary['updates'])
            assert trace['sha256']==train['A'+seed]['trace']['sha256']
            assert train[name]['sampler']==train['A'+seed]['sampler']
            resources[name]=dict({k:summary[k] for k in ('step','updates','elapsed','peak_mib','groups','frozen','residual')},
                fps=20160/summary['elapsed'])
    for s in ('S1','H1'):
        rows=[]
        for seed in '01':
            old=next(row for row in csv.DictReader((OME/f'metrics_{s.lower()}.csv').open()) if row['stream_seed']==seed and row['model']=='A0')
            rows.append(dict(model='official_A0',seed=seed,**{k:float(old[k]) for k in [*METRIC_KEYS,'EPA_macro']}))
            gt={'official_A0':official(s,seed)}
            for variant in ['A','I','J']+(['Jcf'] if s=='H1' else []):
                name=variant[0]+seed+variant[1:]+'_'+s
                p=ROOT/name
                raw=read(p/'metrics.json')
                m=raw['metrics']
                row=dict(model=variant,seed=seed,**{k:m[v] for k,v in METRIC_KEYS.items()})
                row['EPA_macro']=(row['car_EPA']+row['pedestrian_EPA'])/2
                row.update(planning_horizons(p/'score.log',m))
                rows.append(row)
                evaluations[name]=dict(read(p/'inference.json'),artifacts=[asset(p/f) for f in
                    ('pred.pkl','infer.log','score.log','scene.json','metrics.json','gt.pkl')])
                assert evaluations[name]['artifacts'][0]['sha256']==evaluations[name]['sha256']
                resources[name]=dict(seconds=evaluations[name]['seconds'],peak_mib=evaluations[name]['peak'],scoring_s=raw['seconds'])
                with (p/'gt.pkl').open('rb') as f: gt[variant]=pickle.load(f)
                mechanisms[name]=dict(strata=groups(gt[variant]),statistics=read(p/'mechanism.json') if variant!='A' else None)
            sub={r['model']:r for r in rows if r['seed']==seed}
            for ref in gt:
                if ref=='J': continue
                key=f'{s}_{seed}_J-{ref}'
                pairs[key]=pair(gt['J'],gt[ref])
                deltas[key]={k:sub['J'][k]-sub[ref][k] for k in [*METRIC_KEYS,'EPA_macro']}
        write_csv(DOC/f'metrics_{s.lower()}.csv',rows)
    write_json(DOC/'experiment_manifest.json',dict(preregister='a93bc1f85a1dc088573649a8c45a1d325695c4aa',
        official_sha256='a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad',
        base='82273a0313dd1949f1f364b7d984e9f7aa1557a5',training=train,evaluations=evaluations,
        incident='A_seed0 S1 offline CPU-only deserialization failed before scoring. Same prediction reused with CUDA available.'))
    write_json(DOC/'resource_report.json',dict(runs=resources,free_bytes=[shutil.disk_usage(x).free for x in ('.',ROOT)],
        initial_work_gib_approx=8.88,device='RTX 5070 Ti 16GB',new_nuscenes_bytes=0))
    write_json(DOC/'paired_forecast_results.json',pairs)
    write_json(DOC/'coupling_mechanism_results.json',mechanisms)
    write_json(DOC/'counterfactual_results.json',dict(full_stream_J_minus_independent={k:v for k,v in deltas.items() if k.endswith('cf')},
        local_absolute={k:v['statistics'] for k,v in mechanisms.items() if k.startswith('J') and 'cf' not in k}))
    write_json(DOC/'deltas.json',deltas)


if __name__=='__main__':
    run()
