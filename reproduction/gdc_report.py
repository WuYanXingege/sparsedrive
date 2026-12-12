"""Compile verified GDC run receipts. Does not load the detector or regenerate predictions."""
import ast
import json
import hashlib
import math
import shutil
from pathlib import Path
import numpy as np
from reproduction.gdc_geometry import WORK,DOC,A0,REF,CLASSES,read,write_json
from reproduction.eb_pnp_v2_stats import write_csv
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS,planning_horizons
from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.pnp_diagnosis_report import table,estimate
from reproduction.gdc_stats import analyze,load,absolute,errors

ARMS=('R0','G0','R1','G1')
BASE='8a1e030da78a89bb8ae4b59f91073ad19b26b658'


def config_digest(folder):
    tree=ast.parse((folder/'resolved_config.py').read_text())
    for node in ast.walk(tree):
        assignment=(isinstance(node,ast.Assign) and len(node.targets)==1 and
                    getattr(node.targets[0],'id',None)=='work_dir')
        if assignment or isinstance(node,ast.keyword) and node.arg=='work_dir':
            assert isinstance(node.value,ast.Constant)
            node.value=ast.Constant('<work_dir>')
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def collect_training(seed):
    root=WORK/f'seed{seed}'
    run=read(root/'complete.json')
    assert run['seed']==seed and run['smoke'] is False
    assert run['microsteps']==20160 and run['attempts']==420
    assert run['base_parameters_buffers_before']==run['base_parameters_buffers_after']
    assert run['initial']['R']==run['initial']['G']
    assert run['adapter_parameters']==140186
    assert run['forwards']==run['microsteps']-run['session_start_step']
    assert set(run['cache_calls'].values())=={run['forwards']}
    for entry in run['checkpoints'].values():
        assert artifact(entry['path'])==entry
    files=lambda kind:sorted(root.glob(kind+'-*.jsonl'))
    trace={row[0]:row for f in files('trace') for row in map(json.loads,f.read_text().splitlines())}
    losses={(r['arm'],r['step']):r for f in files('loss') for r in map(json.loads,f.read_text().splitlines())}
    assert sorted(trace)==list(range(1,20161))
    assert all(r[4]['rotate_3d']==0 for r in trace.values())
    run['observed']=dict(unique_samples=len({r[1] for r in trace.values()}),
        groups=len({r[2] for r in trace.values()}),flipped_frames=sum(r[4]['flip'] for r in trace.values()),
        range_rotate_deg=[min(r[4]['rotate'] for r in trace.values()),max(r[4]['rotate'] for r in trace.values())],
        matched_observations=sum(r[-1] for r in trace.values()))
    run['optimizer_audit']={}
    for arm in 'RG':
        rows=[losses[arm,i] for i in range(48,20161,48)]
        assert sum(r['success'] for r in rows)==run['updates'][arm]
        assert np.isfinite([r['loss_abs_origin_relative'] for r in rows]).all()
        assert min(run['first_gradients_origin_motion'][arm])>0
        u=0
        for r in rows:
            expected=.0003*(.001+.999*(1+math.cos(math.pi*u/420))/2)*min(1,1/3+2*u/108)
            assert math.isclose(r['lr'],expected,rel_tol=1e-12)
            u+=int(r['success'])
            assert r['updates']==u
        run['optimizer_audit'][arm]=dict(attempts=len(rows),skips=len(rows)-u,
            lr_first_peak_last=[rows[0]['lr'],max(r['lr'] for r in rows),rows[-1]['lr']],
            mean_abs_origin_relative=np.mean([r['loss_abs_origin_relative'] for r in rows],axis=0).tolist(),
            checkpoints=[artifact(p) for p in sorted(root.glob(arm+'-*.pth'))])
    assert losses['R',48]['loss_abs_origin_relative']==losses['G',48]['loss_abs_origin_relative']
    run['sources']=[artifact(f) for f in files('trace')+files('loss')+[root/'complete.json',WORK/f'train{seed}.log']]
    return run


def frozen_output_diagnostic(split,key,paired):
    """Keep the original pair and distinguish run-to-run drift from additive corrections."""
    a,b=[load(name,split) for name in key.split('-')]
    ids,i,j=np.intersect1d(a['key'],b['key'],assume_unique=True,return_indices=True)
    assert np.array_equal(a['cls'][i],b['cls'][j]) and np.array_equal(a['gt'][i],b['gt'][j])
    def uncorrected(x):
        return errors(x['center'][:,None,None]+x['motion']-x['gt'][:,None])
    left,right=uncorrected(a)[i],uncorrected(b)[j]
    left_change=errors(absolute(a))[i]-left
    right_change=errors(absolute(b))[j]-right
    out={}
    for c in CLASSES:
        idx=a['cls'][i]==c
        assert int(idx.sum())==paired[c]['common']
        rows={k:d[idx].mean(0).tolist() for k,d in dict(
            uncorrected_difference=left-right,left_correction=left_change,
            right_correction=right_change,net_correction=left_change-right_change).items()}
        np.testing.assert_allclose(np.add(rows['uncorrected_difference'],rows['net_correction']),
            [paired[c]['difference'][m]['mean'] for m in ('minADE_m','minFDE_m')],atol=1e-10)
        out[c]=rows
    return out


def collect_split(split):
    ref=REF[split]
    old=ref.parent/'evaluation'
    prov=read(old/'metrics.json')
    assert prov['checkpoint_sha256']==A0 and prov['predictions_sha256']==artifact(ref/'predictions.pkl')['sha256']
    native=prov['metrics']
    base={k:native[v] for k,v in METRIC_KEYS.items()}
    base.update(planning_horizons(old/'eval.log',native))
    base['EPA_macro']=(base['car_EPA']+base['pedestrian_EPA'])/2
    runs={}
    pairs={}
    mechanism={}
    metrics={'A0':base}
    times={'A0':read(ref/'inference_timing.json')}
    for name in ARMS:
        path=WORK/f'{name}_{split}'
        run=read(path/'complete.json')
        assert run['temporary_removed'] and run['split']==split and run['model']==name
        assert run['order']==read(ref/'actual_sample_order.json')['sequence_sha256']
        assert read(path/'inference/scene_audit.json')==read(ref/'scene_audit.json')
        assert config_digest(path/'inference')==config_digest(ref)
        run['same_scene_audit_as_A0']=True
        run['config_ast_sha256_excluding_work_dir']=config_digest(ref)
        assert run['adapter']==read(WORK/f'seed{name[1]}/complete.json')['checkpoints'][name[0]]
        for item in [run['compact'],run['stats'],*run['retained']]:
            assert artifact(item['path'])==item
        assert all(not Path(item['path']).exists() for item in run['temporary_rebuildable'])
        s=read(path/'stats.json')
        assert s==analyze(name[0],int(name[1]),split)
        run['reloaded_corrections']={}
        with np.load(run['compact']['path'],allow_pickle=False) as saved:
            for key,shape in [('dp',(2,)),('dd',(6,12,2))]:
                values=saved[key]
                assert values.shape==(len(saved['key']),*shape)
                assert np.isfinite(values).all() and np.any(values)
                run['reloaded_corrections'][key]=dict(shape=list(values.shape),dtype=str(values.dtype),
                    sha256=hashlib.sha256(values.tobytes()).hexdigest())
        pairs.update(s['pairs'])
        mechanism[name]=s['mechanism']
        metrics[name]=run['metrics']
        assert set(metrics[name])==set(base)
        times[name]=run['timing']
        assert times[name]['frames']==times['A0']['frames']==dict(S1=765,H1=761)[split]
        runs[name]=run
    rows=[]
    for k,v in metrics.items():
        rows.append(dict(model=k,split=split,**v,adapter_parameters=0 if k=='A0' else 140186,
                         mean_ms_per_frame=times[k]['mean_ms_per_frame']))
    write_csv(DOC/f'metrics_{split.lower()}.csv',rows)
    return runs,pairs,mechanism,metrics,times


def render():
    training={str(i):collect_training(i) for i in range(2)}
    runs,pairs,mech,scores,times={},{},{},{},{}
    deltas={}
    for split in REF:
        runs[split],pairs[split],mech[split],scores[split],times[split]=collect_split(split)
        deltas[split]={}
        for key in pairs[split]:
            a,b=key.split('-')
            deltas[split][key]={k:float(scores[split][a][k])-float(scores[split][b][k])
                                for k in scores[split][a]}
    write_json(DOC/'paired_forecast_results.json',dict(
        protocol='Same sample and GT row, independent same-class one-to-one matches score >=0.2 and XY <=2 m, full 12-step mask. Separate 6-mode minima. Left minus right. Origin is forecast-only.',
        bootstrap='2000 paired recording-log resamples, target-weighted, seed 0, percentile 95%. S1 has 3 logs. H1 is a previously evaluated holdout.',**pairs))
    write_json(DOC/'mechanism_results.json',dict(
        convention='Coordinate MAE/RMSE pool both axes. Direction cosine excludes zero vectors. Dynamic errors fix native minimum relative ADE mode. Intervention minima are reselected. Sensitivity adds a fixed translation to the output only.',
        units='m, except cosine, correlations and proportions',**mech))
    write_json(DOC/'metric_deltas.json',deltas)
    write_json(DOC/'frozen_output_diagnostic.json',dict(
        scope='Post-run numerical drift check only, not a decision rule. Each vector is [minADE, minFDE] in m on the original pair intersection. Uncorrected difference plus net correction equals the direct paired difference. No counterfactual native EPA is inferred.',
        **{s:{k:frozen_output_diagnostic(s,k,p) for k,p in ps.items()} for s,ps in pairs.items()}))
    h=deltas['H1']
    gr=[h[f'G{i}-R{i}']['EPA_macro'] for i in range(2)]
    ga=[h[f'G{i}-A0']['EPA_macro'] for i in range(2)]
    criteria=dict(H1_G_R_both_positive=min(gr)>0,H1_G_R_mean=float(np.mean(gr)),
        H1_G_R_mean_at_least_005=bool(np.mean(gr)>=.005),
        H1_G_R_no_class_below_minus_005=min(h[f'G{i}-R{i}'][c+'_EPA'] for i in range(2) for c in CLASSES)>=-.005,
        H1_G_A0_both_positive=min(ga)>0)
    sections=['# 两个种子的直接比较',
        '下表为左侧模型减右侧模型。EPA_macro 为车辆与行人原生 EPA 的均值。各行先用未舍入数值计算。']
    for split in REF:
        sections.append('## '+split)
        keys=['car_EPA','pedestrian_EPA','EPA_macro','NDS','det_mAP','AMOTA','map_mAP','planning_L2','obj_col','obj_box_col']
        sections.append(table(['差值',*keys],[[k,*[f'{v[key]:+.6f}' for key in keys]] for k,v in deltas[split].items()]))
        rows=[]
        for name,pc in pairs[split].items():
            for c,r in pc.items():
                rows.append([name,c,r['matched_left'],r['matched_right'],r['common'],f"{r['common_over_eligible']:.2%}",
                             r['logs'],*[estimate(r['difference'][key]) for key in ('minADE_m','minFDE_m','forecast_origin_m')]])
        sections.append(table(['配对','类','左匹配','右匹配','共同','共同/有效','录制','ΔminADE m','ΔminFDE m','Δ参考原点 m'],rows))
        sections.append('区间为配对录制级 95% bootstrap。完整分母、两侧绝对误差与当前检测中心误差见 [共同 GT](paired_forecast_results.json)。')
        rows=[]
        for name,cs in mech[split].items():
            for c,r in cs.items():
                o=r['origin']
                rel=r['same_base_relative_ADE_mode']
                ab=r['components']
                rows.append([name,c,*[f'{v:.5f}' for v in (o['zero']['mean_l2_m'],o['corrected']['mean_l2_m'],
                    o['mean_cosine'],*o['xy_pearson'],rel['delta']['ADE']['mean'],
                    ab['origin_off']['minus_both_on']['ADE']['mean'],ab['motion_off']['minus_both_on']['ADE']['mean'])]])
        sections.append(table(['模型','类','零补偿 m','修正后 m','方向余弦','X 相关','Y 相关','固定相对模式 ΔADE m',
            '关定位 ΔminADE m','关动态 ΔminADE m'],rows))
        sections.append('关定位和关动态为同一权重的输出干预，差值相对两项全开。正值表示关闭后误差增大。')
    (DOC/'seed_comparison.md').write_text('\n\n'.join(sections)+'\n')
    system=['# 原生系统指标与成对差值',
        '每列来自完整子集原生评分。误差、漏失率、碰撞、IDS 和耗时越小越好。碰撞和 MR 使用原生比例，分时域碰撞显示值在 CSV 中以百分数表示。末三列从同一个种子的原始值计算。']
    for split in REF:
        for seed in '01':
            system.append('## '+split+' · seed '+seed)
            rows=[]
            for key in [*METRIC_KEYS,'EPA_macro','mean_ms_per_frame']:
                source=times if key=='mean_ms_per_frame' else scores
                a,r,g=[float(source[split][k][key]) for k in ('A0','R'+seed,'G'+seed)]
                rows.append([key,*[f'{v:.6f}' for v in (a,r,g)],*[f'{v:+.6f}' for v in (g-r,g-a,r-a)]])
            system.append(table(['指标','A0','R','G','G−R','G−A0','R−A0'],rows))
    (DOC/'system_comparison.md').write_text('\n\n'.join(system)+'\n')
    resource=dict(training={k:{key:r[key] for key in ('seconds','peak_allocated_mib','peak_reserved_mib','forwards')}
                            for k,r in training.items()},inference=times,download_bytes=0,work_volume=read(WORK/'volume.json'),
        free_bytes=shutil.disk_usage('.').free,
        temporary_disk='/tmp on separate filesystem for prediction and native scoring. Native rank gather uses a short-lived .dist_test part on the work volume before serializing the prediction.',
        max_observed_scoring_directory_bytes=max(r['scratch_bytes'] for s in runs.values() for r in s.values()),
        permanent_work_bytes=sum(f.stat().st_size for f in WORK.rglob('*') if f.is_file()))
    resource['device']='single NVIDIA GeForce RTX 5070 Ti, 16 GB'
    resource['stages']={s:{k:dict(inference_wall_s=v['inference']['elapsed_s'],
        scoring_wall_s=v['evaluation']['elapsed_s'],
        delta_ms_per_frame_vs_historical_A0=v['timing']['mean_ms_per_frame']-times[s]['A0']['mean_ms_per_frame'])
        for k,v in rs.items()} for s,rs in runs.items()}
    write_json(DOC/'resource_report.json',resource)
    write_json(DOC/'experiment_manifest.json',dict(base=BASE,branch='research/gdc-pnp-v1',
        training_freeze='c8935682c671b68d61ca22412b61836902d20573',criteria=criteria,
        decision=('GDC_HYPOTHESIS_NOT_ESTABLISHED' if not all(
            v for k,v in criteria.items() if isinstance(v,bool)) else 'REVIEW_MECHANISMS_AND_S1'),
        official=artifact('ckpt/sparsedrive_stage2.pth'),training=training,runs=runs,
        evaluation_implementation='ae02c7bb9ebd909d0468603c5a2d5f8b2c17faf9',
        previous_holdout_used_for_development=True,
        failures=[read(p) for p in sorted(WORK.glob('*/*.failure.json'))],
        formal_adapters=4,paired_training_streams=2,smoke_streams=1,successful_complete_inferences=8,
        t2=artifact('docs/research/pnp_expanded_training_v1/dataset_manifest.json'),
        config=artifact('projects/configs/pnp_expanded_training/train.py'),
        references={s:[artifact(p) for p in (ref/'predictions.pkl',ref/'actual_sample_order.json',
            ref/'subset_provenance.json',ref.parent/'evaluation/metrics.json',WORK/f'A0_{s}.npz')] for s,ref in REF.items()},
        implementation=[artifact(p) for p in sorted(Path('reproduction').glob('gdc*.py'))]+[
            artifact('tools/test.py'),artifact('projects/mmdet3d_plugin/models/motion/decoder.py')]))
    print(criteria)


if __name__=='__main__':
    render()
