"""Verify training, shared streams and scorer receipts and publish the small research archive."""
import json
import math
import shutil
from pathlib import Path
import numpy as np
from reproduction.ome import WORK, DOC, BASE, A0, read, write_json
from reproduction.ome_stats import summarize, METRICS
from reproduction.eb_pnp_v2_stats import write_csv
from reproduction.gdc_geometry import REF, CLASSES
from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS
from reproduction.pnp_diagnosis_report import table

ARMS=('A0','R','C','O')
PAIRS=('O-C','O-R','O-A0','C-R','C-A0','R-A0')


def estimate(x):
    if x['ci95_low'] is None:
        return f"{x['mean']:+.6f} [区间不可估计]"
    return f"{x['mean']:+.6f} [{x['ci95_low']:+.6f}, {x['ci95_high']:+.6f}]"


def train(seed):
    root=WORK/f'seed{seed}'
    run=read(root/'complete.json')
    assert (run['seed'],run['microsteps'],run['attempts'],run['adapter_parameters'])==(seed,20160,420,122520)
    assert not run['smoke'] and run['initial']['C']==run['initial']['O']
    assert run['base_parameters_buffers_before']==run['base_parameters_buffers_after']
    assert run['r_before']==run['r_after']
    assert run['queue_reads']==run['forwards']==20160 and set(run['cache_calls'].values())=={20160}
    assert sum(run['slot_counts'])==20160*900
    for f in [run['frozen_r'],*run['checkpoints'].values()]:
        assert artifact(f['path'])==f
    trace=[json.loads(x) for p in sorted(root.glob('trace-*.jsonl')) for x in p.read_text().splitlines()]
    assert [r[0] for r in trace]==list(range(1,20161))
    assert all(r[4]['rotate_3d']==0 for r in trace)
    run['trace_summary']=dict(samples=len(set(r[1] for r in trace)),groups=len(set(r[2] for r in trace)),
        flipped=sum(r[4]['flip'] for r in trace),matches=sum(r[-1] for r in trace))
    assert run['trace_summary']['samples']==4034
    loss=[json.loads(x) for p in sorted(root.glob('loss-*.jsonl')) for x in p.read_text().splitlines()]
    run['optimizer_checks']={}
    for arm in 'CO':
        rows=[r for r in loss if r['arm']==arm]
        assert [r['step'] for r in rows]==list(range(48,20161,48))
        assert min(run['first_output_gradients'][arm])>0
        u=0
        for r in rows:
            lr=.0003*(.001+.999*(1+math.cos(math.pi*u/420))/2)*min(1,1/3+2*u/108)
            assert math.isclose(r['lr'],lr,rel_tol=1e-12) and np.isfinite(r['loss_abs'])
            u+=int(r['success'])
            assert u==r['updates']
        assert u==run['updates'][arm]
        run['optimizer_checks'][arm]=dict(skipped=420-u,mean_loss=float(np.mean([r['loss_abs'] for r in rows])),
            first_peak_last_lr=[rows[0]['lr'],max(r['lr'] for r in rows),rows[-1]['lr']])
    assert loss[0]['loss_abs']==loss[1]['loss_abs']
    run['sources']=[artifact(f) for f in sorted(root.iterdir()) if f.is_file()]+[artifact(WORK/f'train{seed}.log')]
    return run


def verify(seed,split):
    root=WORK/f'seed{seed}_{split}'
    r=read(root/'complete.json')
    inf=r['inference']
    assert inf==read(root/'inference.json') and (inf['seed'],inf['split'])==(seed,split)
    assert inf['frames']==inf['queue_reads']==dict(S1=765,H1=761)[split]
    assert read(root/'scene_audit.json')==read(REF[split]/'scene_audit.json')
    assert read(root/'actual_sample_order.json')==read(REF[split]/'actual_sample_order.json')
    assert len(set(inf['shared_fields_sha256'].values()))==1 and set(inf['calls'].values())=={inf['frames']}
    assert inf['equal_frozen_hashes_before_after']['A0']==read(WORK/f'seed{seed}/complete.json')['base_parameters_buffers_before']
    assert all(not Path(f['path']).exists() for f in r['temporary']) and r['temporary_removed']
    for f in [inf['matched'],r['compact']]+[f for a in r['results'].values() for f in a['retained']]:
        assert artifact(f['path'])==f
    for key in r['frozen_equal']:
        assert len({v['metrics'][key] for v in r['results'].values()})==1
    for arm in ARMS:
        score=read(root/arm/'metrics.json')
        assert score['predictions_sha256']==inf['predictions'][arm]['sha256']
        assert score['infos_sha256']==inf['infos'] and score['checkpoint_sha256']==A0
        for k,v in METRIC_KEYS.items():
            assert score['metrics'][v]==r['results'][arm]['metrics'][k]
    assert set(r['results'])==set(ARMS)
    stats=read(root/'statistics.json')
    assert stats==summarize(inf)
    r['files']=[artifact(p) for p in sorted(root.iterdir()) if p.is_file() and p.name!='matched.npz']
    return r,stats


def render():
    training={str(seed):train(seed) for seed in (0,1)}
    history={'scope':'Same decoded detections and GT rows, complete future only. Position in m, speed in m/s. O_pseudo uses fixed O on C inputs.'}
    paired={'protocol':'Left minus right on identical GT rows. 2000 log-cluster resamples, target weighted, seed 0, 95% percentile interval. MR is min over modes of max step error > 2 m.'}
    audit={}
    deltas={}
    streams={}
    resources={}
    report=['# 同流直接比较',
        '每个种子的 A0 供同一次前向的各变体共用。所有差值按未舍入数值计算。表中碰撞及 MR 为比例。误差和碰撞越小越好。']
    for split in REF:
        csv=[]
        deltas[split]={}
        for seed in (0,1):
            key=f'seed{seed}_{split}'
            r,stats=verify(seed,split)
            streams[key]=r
            inf=r['inference']
            audit[key]={k:inf[k] for k in ('order','infos','frames','calls','queue_reads','scenes','shared_fields_sha256',
                'allowed_differences','planning_changes_vs_A0','decoded_history_counts','equal_frozen_hashes_before_after')}
            audit[key].update(exact_native_metrics=r['frozen_equal'],same_order_and_scene_audit_as_reference=True)
            resources[key]=dict(profiling_s=inf['seconds'],mean_ms_per_shared_frame=1000*inf['seconds']/inf['frames'],
                peak_allocated_mib=inf['peak_mib'],peak_reserved_mib=inf['reserved_mib'],inference_process_s=r['process']['wall_s'],
                score_process_s={k:v['process']['wall_s'] for k,v in r['results'].items()},
                four_prediction_bytes=sum(f['bytes'] for f in inf['predictions'].values()),
                observed_scratch_bytes=r['observed_scratch_bytes'])
            scores={k:r['results'][k]['metrics'] for k in ARMS}
            for k in ARMS:
                csv.append(dict(split=split,stream_seed=seed,model=k,**scores[k]))
            delta={}
            for pair in PAIRS:
                a,b=pair.split('-')
                delta[pair]={k:float(scores[a][k])-float(scores[b][k]) for k in scores[a]}
            deltas[split][str(seed)]=delta
            history[key]={}
            paired[key]={}
            report.append(f'## {split} · seed {seed}')
            report.append(table(['指标',*ARMS,*PAIRS],[[metric,*[f'{scores[k][metric]:.6f}' for k in ARMS],
                *[f'{delta[k][metric]:+.6f}' for k in PAIRS]] for metric in [*METRIC_KEYS,'EPA_macro']]))
            comparisons=[]
            evidence=[]
            for c in CLASSES:
                t=stats[c]
                common={k:t[k] for k in ('eligible','common','coverage')}
                history[key][c]=dict(**common,slots=t['slots'],evidence=t['history_evidence'],
                                      shifts={k:t[k].get('mean_shift_m') for k in ('all','with_history','without_history')})
                paired[key][c]=dict(**common,**{k:t[k] for k in ('all','with_history','without_history')})
                for name in ('O-C','O-R','O-A0','C-R','O_pseudo-O'):
                    x=t['all']
                    comparisons.append([c,name,x['targets'],f"{t['coverage']:.2%}",x['logs'],
                        *[estimate(x['differences'][name][k]) for k in METRICS]])
                h=t['history_evidence']
                valid=t['with_history']
                evidence.append([c,*[t['slots'][str(i)]['targets'] for i in range(4)],
                    f"{valid['fraction_of_matches']:.2%}",f"{h['position_gap_m']['mean']:.4f}",
                    f"{h['speed_gap_mps']['mean']:.4f}",
                    *[estimate(valid['differences'][k]['minADE_m']) for k in ('O-C','O-R','O_pseudo-O')]])
            report.append(table(['类','配对','共同','覆盖率','录制','ΔminADE m','ΔminFDE m','ΔMR'],comparisons))
            report.append(table(['类','0 槽','1 槽','2 槽','3 槽','有历史比例','位置差 m','速度差 m/s',
                                 '有历史 ΔADE O−C','有历史 ΔADE O−R','有历史 ΔADE 伪历史−O'],evidence))
            report.append('位置差和速度差按有效槽平均。误差表中的区间为目标加权、按录制成簇的 95% 配对区间。O_pseudo 使用 O 权重与 C 输入，正误差差值表示去掉真实几何后变差。')
        write_csv(DOC/f'metrics_{split.lower()}.csv',csv)
    (DOC/'seed_comparison.md').write_text('\n\n'.join(report)+'\n')
    h=list(deltas['H1'].values())
    oc=[d['O-C']['EPA_macro'] for d in h]
    gates=dict(OC_both_positive=min(oc)>0,OC_mean_at_least_003=float(np.mean(oc))>=.003,
        OR_both_positive=min(d['O-R']['EPA_macro'] for d in h)>0,
        no_class_drop_below_minus_005=min(d[p][c+'_EPA'] for d in h for c in CLASSES for p in ('O-C','O-R'))>=-.005)
    write_json(DOC/'history_evidence_results.json',history)
    write_json(DOC/'paired_forecast_results.json',paired)
    write_json(DOC/'shared_forward_audit.json',audit)
    write_json(DOC/'metric_deltas.json',deltas)
    resource=dict(gpu='NVIDIA GeForce RTX 5070 Ti 16GB',new_data_bytes=0,streams=resources,
        training={k:{name:r[name] for name in ('seconds','peak_allocated_mib','peak_reserved_mib')} for k,r in training.items()},
        volume=read(WORK/'volume.json'),end_free_bytes=shutil.disk_usage('.').free,
        permanent_work_bytes=sum(f.stat().st_size for f in WORK.rglob('*') if f.is_file()),
        scratch='Separate /tmp volume. Initial free 5131022336 bytes, guard 3 GiB. Four prior-size predictions projected at ~1.1 GiB per stream. Observed directory size after the last score excludes transient files.')
    write_json(DOC/'resource_report.json',resource)
    official=artifact('ckpt/sparsedrive_stage2.pth')
    assert official['sha256']==A0
    write_json(DOC/'experiment_manifest.json',dict(base=BASE,branch='research/ome-pnp-v1',official=official,
        training_commit='3fff3d07557e94787077bdc0656f637fee323489',training=training,
        inference_initial_commit='ce83974a08f6f5897a84fb2848f0c5037f593b6a',
        gdc_reference=artifact('docs/research/gdc_pnp_v1/experiment_manifest.json'),
        t2=artifact('docs/research/pnp_expanded_training_v1/dataset_manifest.json'),
        config=artifact('projects/configs/pnp_expanded_training/train.py'),
        role_H1='previously evaluated holdout',formal_adapters=4,smoke_streams=1,
        shared_native_streams=len(streams),native_scores=sum(len(x['results']) for x in streams.values()),
        streams=streams,gates=gates,OC_mean=float(np.mean(oc)),
        decision='REVIEW_MECHANISMS_AND_S1' if all(gates.values()) else 'OBSERVATION_MOTION_EVIDENCE_NOT_ESTABLISHED',
        failures=[read(p) for p in sorted(WORK.glob('*/*.failure.json'))],
        code=[artifact(p) for p in sorted(Path('reproduction').glob('ome*.py'))],
        evidence=[artifact(p) for p in sorted(DOC.iterdir()) if p.suffix in ('.json','.csv') and p.name!='experiment_manifest.json']))
    print(gates,oc)


if __name__=='__main__':
    render()
