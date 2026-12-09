"""Verify six fixed-budget S1 runs and archive their native and paired outcomes."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean

from mmcv import Config

import projects.mmdet3d_plugin  # register dataset types for CPU replay
from reproduction.checkpoints import sha256
from reproduction.collect_eb_pnp_study import AMP, TIMING, TIMING_FIELDS
from reproduction.collect_eb_pnp_v2 import INIT_SHA
from reproduction.eb_pnp_v2_stats import write_csv, write_json
from reproduction.joint_pnp_forecast import paired_forecasts
from reproduction.summarize_metrics import validated_subset


DATA = Path('docs/research/eb_pnp_v1/dataset_manifest.json')
ROOT = Path('docs/research/pnp_joint_refinement_v1')
STUDY = Path('work_dirs/pnp_joint_refinement_v1')
SCOPE = 'DEVELOPMENT_SUBSET_RESULTS'
SEEDS = (0, 1)
STEMS = {'A': 'a_long', 'J_uni': 'uni_long', 'J_bi': 'bi_long'}
PAIRS = (('J_bi', 'J_uni'), ('J_uni', 'A'), ('J_bi', 'A'))
STEPS = 18432
ACCUM = 48
UPDATES = STEPS // ACCUM
NS = 'img_bbox_NuScenes/'
METRICS = {'EPA_macro': None, 'NDS': NS+'NDS', '检测 mAP': NS+'mAP',
           **{k: NS+k for k in ('mATE', 'mASE', 'mAOE', 'mAVE', 'mAAE')},
           'AMOTA': NS+'amota', 'AMOTP': NS+'amotp', 'IDS': NS+'ids',
           '车辆 EPA': 'car_EPA', '行人 EPA': 'pedestrian_EPA',
           '车辆 minADE': 'car_min_ade_err', '车辆 minFDE': 'car_min_fde_err', '车辆 MR': 'car_miss_rate_err',
           '行人 minADE': 'pedestrian_min_ade_err', '行人 minFDE': 'pedestrian_min_fde_err', '行人 MR': 'pedestrian_miss_rate_err',
           '地图 mAP': 'mAP_normal', '规划 L2': 'L2'}
SOURCE_PATHS = ('projects/mmdet3d_plugin', 'projects/configs', 'tools/train.py', 'tools/test.py',
                'scripts/eval_nuscenes_keyframe_subset.py', 'reproduction/run_pnp_joint_refinement.sh')


def read(path):
    return json.loads(path.read_text())


def artifact(path):
    return dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_hash(commit):
    tree = subprocess.check_output(['git', 'ls-tree', '-r', commit, '--', *SOURCE_PATHS])
    require(tree, f'Empty source tree at {commit}')
    return hashlib.sha256(tree).hexdigest()


def sample_trace(path, selection):
    expected = {t: s['token'] for s in selection['scenes'] for t in s['sample_tokens']}
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    # In a resume, training notes describe the restart and the latest observation
    # replaces pre-crash work beyond the saved checkpoint on each replayed step.
    events = {r['microstep']: r for r in raw}
    require(sorted(events) == list(range(1, STEPS+1)), f'Incomplete microstep trace {path}')
    rows = [events[i] for i in sorted(events)]
    require(all(expected.get(r['sample_token']) == r['scene_token'] for r in rows), f'Unexpected S1 frame in {path}')
    tokens = [r['sample_token'] for r in rows]
    return dict(**artifact(path), sequence_sha256=hashlib.sha256('\n'.join(tokens).encode()).hexdigest(),
                frames=len(set(tokens)), scenes=len({r['scene_token'] for r in rows}),
                samples=len(tokens), replaced_records=len(raw)-len(rows))


def training_log(run):
    # The trainer's own file continues across a console/tee disconnect.
    logs = sorted(p for p in run.glob('*.log') if re.fullmatch(r'[0-9]{8}_[0-9]{6}\.log', p.name))
    require(logs, f'No native MMCV training logs in {run}')
    attempts, resumes, benchmarks = {}, [], []
    for log in logs:
        message = log.read_text()
        resumes.extend(re.findall(r'Resumed from [^\n]+', message))
        for step, attempt, updates, seen, lr, scale, skip in AMP.findall(message):
            attempts[int(step)] = dict(attempt=int(attempt), updates=int(updates), seen=int(seen),
                                       lr=json.loads(lr), scale=float(scale), skipped=int(skip))
        for values in TIMING.findall(message):
            benchmarks.append(dict(zip(TIMING_FIELDS, (*map(int, values[:2]), *map(float, values[2:])))))
    require(sorted(attempts) == list(range(ACCUM, STEPS+1, ACCUM)), f'Missing optimizer windows {run}')
    ordered = [attempts[step] for step in sorted(attempts)]
    skips = 0
    for i, row in enumerate(ordered, 1):
        skips += row['skipped']
        require(row['attempt'] == i and row['updates'] == i-skips and row['seen'] == i*ACCUM,
                f'Inconsistent optimizer state at update {i} in {run}')
    require(benchmarks, f'Missing runtime benchmark {run}')
    return logs, ordered, skips, resumes, benchmarks[-1]


def collect_run(study, seed, model, split):
    stem = STEMS[model]
    root = study / f'seed{seed}' / stem
    cfg_file = root / f'{stem}.py'
    cfg = Config.fromfile(str(cfg_file))
    require((cfg.model.head.variant, cfg.single_gpu_stage2.stage2_sha256, cfg.optimizer_config.cumulative_iters,
             cfg.data.samples_per_gpu, cfg.runner.max_iters, cfg.lr_config.warmup_iters,
             cfg.lr_config.policy, cfg.checkpoint_config.interval) ==
            (model, INIT_SHA, ACCUM, 1, STEPS, 32, 'UpdateCosineAnnealing', 4608),
            f'Wrong model, initialization, or schedule in {cfg_file}')
    require(sha256(cfg.data.train.ann_file) == split['train']['infos_sha256'], f'Wrong train infos {root}')
    init = read(root/'initialization.json')
    require(init['sha256'] == INIT_SHA and init['loaded_native_tensors'] and not init['unexpected']
            and all(k.startswith('head.joint_refinement.') for k in init['allowed_missing'])
            and bool(init['allowed_missing']) == (model != 'A'), f'Wrong initialization record {root}')
    audit_file = root/'parameter_audit.json'
    audit = read(audit_file)
    native_logs, attempts, skips, resumes, train_timing = training_log(root)
    require(audit['successful_updates'] == attempts[-1]['updates'] and audit['micro_iters'] == STEPS,
            f'Final parameter audit and log disagree in {root}')
    trace = sample_trace(root/'sample_trace.jsonl', split['train'])
    source_files = sorted(root.glob('source-*.txt'))
    console_logs = sorted(root.glob('train-*.log'))
    commits = sorted({p.read_text().strip() for p in source_files})
    launches = {p.stem.removeprefix('source-') for p in source_files}
    require(commits and launches == {p.stem.removeprefix('train-') for p in console_logs},
            f'Missing source or console launch records in {root}')
    ckpt = artifact(root/f'iter_{STEPS}.pth')
    inf, ev = root/'inference', root/'evaluation'
    predictions = artifact(inf/'predictions.pkl')
    raw_file = ev/'metrics.json'
    raw, provenance = read(raw_file), read(inf/'subset_provenance.json')
    for v in (raw, provenance):
        require(v['seed'] == seed and v['scope'] == SCOPE and v['sample_count'] == 765 and v['scene_count'] == 19
                and v['infos_sha256'] == split['val']['infos_sha256'] and v['checkpoint_sha256'] == ckpt['sha256']
                and v['predictions_sha256'] == predictions['sha256'], f'Prediction/score provenance mismatch {root}')
    metrics, count, scenes = validated_subset(ev, DATA, 'S1', raw)
    order = list(read(ev/'results_nusc.json')['results'])
    test_cfg = Config.fromfile(str(inf/'resolved_config.py'))
    require(test_cfg.model.head.variant == model and sha256(test_cfg.data.test.ann_file) == split['val']['infos_sha256'],
            f'Wrong validation config {inf}')
    test_data = test_cfg.data.test.copy()
    test_data.pop('work_dir', None)
    inference = read(inf/'inference_timing.json')
    require(inference['frames'] == count and inference['elapsed_s'] > 0 and inference['mean_ms_per_frame'] > 0,
            f'Wrong inference timing cohort {root}')
    wall = root/'inference_wall_seconds.txt'
    resource = dict(train=train_timing, inference=inference, inference_command_wall_s=float(wall.read_text().strip()),
                    total_trainable_parameters=audit['total_trainable_parameters'], new_trainable_parameters=audit['new_trainable_parameters'])
    metric_row = {k: float(metrics[field]) for k, field in METRICS.items() if field is not None}
    metric_row['EPA_macro'] = (metric_row['车辆 EPA']+metric_row['行人 EPA']) / 2
    require(all(math.isfinite(v) for v in metric_row.values()), f'Nonfinite native metrics {raw_file}')
    run = dict(model=model, seed=seed, scope=SCOPE, scenes=scenes, frames=count,
               microsteps=STEPS, effective_updates=audit['successful_updates'], amp_skips=skips,
               training_source_commits=commits, source_tree_sha256={c: source_hash(c) for c in commits},
               training_config=artifact(cfg_file), inference_config=artifact(inf/'resolved_config.py'),
               scoring_config=artifact(ev/'resolved_config.py'), initialization=init, initialization_record=artifact(root/'initialization.json'),
               final_checkpoint=ckpt, parameter_audit=artifact(audit_file), sample_trace=trace,
               inference_timing=artifact(inf/'inference_timing.json'), training_logs=[artifact(p) for p in console_logs],
               native_training_logs=[artifact(p) for p in native_logs],
               training_window_logs=[artifact(p) for p in sorted(root.glob('*.log.json'))],
               inference_log=artifact(inf/'eval.log'), evaluation_log=artifact(ev/'eval.log'), native_metrics=artifact(raw_file),
               predictions=predictions, inference_provenance=artifact(inf/'subset_provenance.json'), resources=resource,
               native_metric_values=metrics, scored_sample_sequence_sha256=hashlib.sha256('\n'.join(order).encode()).hexdigest(),
               resume_events=resumes, realized_lr_sha256=hashlib.sha256(json.dumps([r['lr'] for r in attempts]).encode()).hexdigest())
    # Validate all settings involved in the architecture distinction, allowing
    # only the predeclared attention direction to differ between the two J runs.
    comparable = {key: cfg[key] for key in ('model', 'data', 'optimizer', 'optimizer_config', 'lr_config',
                                             'fp16', 'runner', 'checkpoint_config', 'single_gpu_stage2', 'custom_hooks')}
    comparable['model'] = comparable['model'].copy()
    comparable['model']['head'] = comparable['model']['head'].copy()
    comparable['model']['head'].pop('variant')
    run['protocol_signature'] = hashlib.sha256(json.dumps(comparable, sort_keys=True).encode()).hexdigest()
    return run, metric_row, test_data


def decision(rows, runs, treatment, reference, engineering_passed):
    amounts = [{key: rows[s][treatment][key] - rows[s][reference][key] for key in ('NDS','车辆 EPA','行人 EPA','EPA_macro')}
               for s in SEEDS]
    comparable = []
    for s in SEEDS:
        a, b = (runs[f'seed{s}'][m] for m in (treatment, reference))
        shared_source = set(a['source_tree_sha256'].values()) | set(b['source_tree_sha256'].values())
        comparable.append(dict(
            complete_384_each=a['effective_updates'] == b['effective_updates'] == UPDATES,
            matching_sample_order=a['sample_trace']['sequence_sha256'] == b['sample_trace']['sequence_sha256'],
            complete_train_coverage=all((x['sample_trace']['scenes'],x['sample_trace']['frames'])==(37,1503) for x in (a,b)),
            matching_LR=a['realized_lr_sha256'] == b['realized_lr_sha256'], same_code=len(shared_source)==1,
            identical_common_configuration=a['protocol_signature']==b['protocol_signature'],
            capacity_control=(reference=='A' or a['resources']['total_trainable_parameters']==b['resources']['total_trainable_parameters'])))
    all_runs = [runs[f'seed{s}'][m] for s in SEEDS for m in (treatment,reference)]
    matching_sources = len({v for r in all_runs for v in r['source_tree_sha256'].values()}) == 1
    independent_streams = runs['seed0'][treatment]['sample_trace']['sequence_sha256'] != runs['seed1'][treatment]['sample_trace']['sequence_sha256']
    flags = dict(both_macro_positive=all(r['EPA_macro']>0 for r in amounts),
                 mean_macro_at_least_0_005=mean(r['EPA_macro'] for r in amounts)>=.005,
                 both_nds_at_least_minus_0_005=all(r['NDS']>=-.005 for r in amounts),
                 both_classes_each_seed_at_least_minus_0_005=all(r[k]>=-.005 for r in amounts for k in ('车辆 EPA','行人 EPA')),
                 engineering_passed=engineering_passed, comparable=all(all(v.values()) for v in comparable),
                 distinct_seeds=independent_streams, same_implementation_across_seeds=matching_sources)
    return dict(passed=all(flags.values()), criteria=flags, seed_checks=comparable, seed_deltas=amounts,
                mean_macro_difference=mean(r['EPA_macro'] for r in amounts))


def table(head, rows):
    return ['| '+' | '.join(str(x) for x in r)+' |' for r in (head,['---']*len(head),*rows)]


def delta(rows, seed, treatment, reference, metric):
    return rows[seed][treatment][metric]-rows[seed][reference][metric]


def score_tables(rows):
    lines = ['# S1 两个训练 seed 的原生结果', '',
             'EPA_macro 是车辆和行人 EPA 的等权平均。minADE、minFDE、MR、检测误差、AMOTP、IDS 和规划 L2 越低越好。EPA、NDS、mAP 和 AMOTA 越高越好。原生评测按每次训练的最终权重和同一 765 帧运行。', '']
    head = ['指标',*STEMS,*(a+'−'+b for a,b in PAIRS)]
    for seed in SEEDS:
        lines += [f'## Seed {seed}', '']
        values = [[k, *(f'{rows[seed][m][k]:.5f}' for m in STEMS),
                   *(f'{delta(rows,seed,a,b,k):+.5f}' for a,b in PAIRS)] for k in METRICS]
        lines += table(head, values)+['']
    lines += ['## 两 seed 的描述性算术平均', '']
    values = [[k,*(f'{mean(rows[s][m][k] for s in SEEDS):.5f}' for m in STEMS),
               *(f'{mean(delta(rows,s,a,b,k) for s in SEEDS):+.5f}' for a,b in PAIRS)] for k in METRICS]
    lines += table(head, values)+['', '[各组原始数值](long_training_results.csv) · [原始评分与权重来源](experiment_manifest.json)']
    return '\n'.join(lines)+'\n'


def ci_text(ci):
    if ci['mean'] is None:
        return '无共同目标'
    if ci['ci95_low'] is None:
        return f"{ci['mean']:+.4f}（仅一个场景）"
    return f"{ci['mean']:+.4f} [{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}]"


def paired_table(paired):
    values = []
    for seed, pairs in paired['seeds'].items():
        for name, by_class in pairs.items():
            for cls, r in by_class.items():
                d = r['difference']
                values.append([seed,name,cls,f"{r['common']}/{r['eligible']}",f"{r['common_over_eligible']:.1%}",
                               ci_text(d['min_ade_m']),ci_text(d['min_fde_m'])])
    return table(['Seed','模型差','类别','共同匹配／完整未来 GT','覆盖率','ΔminADE（m）及 95% 区间','ΔminFDE（m）及 95% 区间'], values)


def summary(rows, runs, paired, decisions, holdout):
    structural, baseline = (decisions[k] for k in ('structural','vs_baseline'))
    label = decisions['structural_verdict']
    def amounts(a,b,k):
        return '／'.join(f'{delta(rows,s,a,b,k):+.5f}' for s in SEEDS)
    def rate_delta(s,m,ref,key,field):
        x,y=(runs[f'seed{s}'][i]['resources'][key][field] for i in (m,ref))
        return x/y-1
    def cost(key,field):
        return '／'.join(f'{rate_delta(s,"J_bi","A",key,field):+.1%}' for s in SEEDS)
    n = runs['seed0']['J_bi']['resources']['new_trainable_parameters']
    extra = holdout['scenes_outside_S1']
    seen_mini = sum(r['prior_mini_development'] for r in extra)
    nearby = sum(r['same_S1_log'] and not r['prior_mini_development'] for r in extra)
    tests = [('both_macro_positive','两次 EPA_macro 均为正'),
             ('mean_macro_at_least_0_005','平均 EPA_macro 差至少 +0.005'),
             ('both_nds_at_least_minus_0_005','各 seed NDS 差至少 −0.005'),
             ('both_classes_each_seed_at_least_minus_0_005','各 seed 逐类 EPA 差至少 −0.005'),
             ('engineering_passed','工程与信息流核验通过'),('comparable','样本、更新、学习率及配置可比'),
             ('distinct_seeds','两个 seed 的样本顺序不同'),('same_implementation_across_seeds','两轮算法版本一致')]
    second_pair = paired['seeds']['seed1']['J_bi-J_uni']
    car = second_pair['car']['difference']['min_fde_m']
    pedestrian = second_pair['pedestrian']['difference']['min_fde_m']
    interpretation = (
        '这两个区间的下界均大于零，双向细化在这些共同目标上增大了远期终点误差。'
        if all(x['ci95_low'] is not None and x['ci95_low'] > 0 for x in (car, pedestrian))
        else '区间仅反映同一开发集内共同匹配目标的场景变异。'
    )
    lines = ['# SparseDrive-S 对象内当前与未来联合细化', '',
             '本轮在最后一次检测 refinement 前生成粗预测。J_uni 和 J_bi 的参数量、粗预测监督及正式运动头条件化一致，同一 seed 从相同初值分别训练。两者唯一的结构差异是当前 token 能否在同一帧读取未来 token。', '',
             f"1. **执行完成。** 六组均各完成 {STEPS:,} 个微步，使用最终权重评分相同的 19 个 S1 开发场景、765 帧。"
             + '有效更新数按 A／J_uni／J_bi 为 '
             + '，'.join(f"seed {s} "+'／'.join(str(runs[f'seed{s}'][m]['effective_updates']) for m in STEMS) for s in SEEDS)+'。',
             f"2. **双向相对单向。** `{label}`。两个 seed 的 EPA_macro 差为 {amounts('J_bi','J_uni','EPA_macro')}，两轮均值 {structural['mean_macro_difference']:+.5f}。",
             f"3. **双向相对原始 A。** 此项预设筛选{'通过' if baseline['passed'] else '未通过'}。两个 seed 的 EPA_macro 差为 {amounts('J_bi','A','EPA_macro')}，两轮均值 {baseline['mean_macro_difference']:+.5f}。{decisions['system_verdict_cn']}",
             f"4. **代价与权衡。** 双向相对单向的 NDS、AMOTA 变化分别为 {amounts('J_bi','J_uni','NDS')}、{amounts('J_bi','J_uni','AMOTA')}，车辆和行人 EPA 分别为 {amounts('J_bi','J_uni','车辆 EPA')}、{amounts('J_bi','J_uni','行人 EPA')}。双向相对 A 增加 {n:,} 个可训练参数，训练吞吐变化 {cost('train','samples_per_s')}，推理每帧耗时变化 {cost('inference','mean_ms_per_frame')}。",
             f"5. **独立场景。** `{holdout['status']}`。S1 外的 {len(extra)} 个完整本地场景包括 {seen_mini} 个已使用的 mini 场景和 {nearby} 个与 S1 相邻的同一录制日志片段。",
             '6. **本轮处置。** '+('两项预设比较均通过，扩大独立数据验证具有开发依据。' if decisions['joint_benefit_supported']
                                    else '已按预设判据封存本轮结果。'),
             '',
             f"相对 A，J_bi 的 AMOTA 变化为 {amounts('J_bi','A','AMOTA')}，规划 L2 变化为 {amounts('J_bi','A','规划 L2')} m。"
             f"以同容量的 J_uni 为对照，seed 1 的共同匹配车辆和行人 minFDE 差分别为 {ci_text(car)} m 和 {ci_text(pedestrian)} m"
             f"（场景级 95% 区间）。{interpretation}",
             '', '## 预设判据', '', '每格按全部未舍入的开发集评分判定。0.005 是绝对指标差。', '']
    lines += table(['判据','J_bi−J_uni','J_bi−A'],[[text, *('通过' if d['criteria'][key] else '未通过' for d in (structural,baseline))]
                                                  for key,text in tests])
    lines += ['', '## 系统任务差值', '', '每格依次为 seed 0／seed 1。箭头给出期望方向。', '']
    display = [('EPA_macro ↑','EPA_macro'),('NDS ↑','NDS'),('AMOTA ↑','AMOTA'),('IDS ↓','IDS'),('车辆 EPA ↑','车辆 EPA'),
               ('行人 EPA ↑','行人 EPA'),('车辆 minFDE ↓','车辆 minFDE'),('行人 minFDE ↓','行人 minFDE'),
               ('地图 mAP ↑','地图 mAP'),('规划 L2 ↓','规划 L2')]
    lines += table(['指标',*(a+'−'+b for a,b in PAIRS)],[[label,*(amounts(a,b,k) for a,b in PAIRS)] for label,k in display])
    lines += ['', '[两轮全部指标、三组差值和均值](seed_comparison.md) · [评分表](long_training_results.csv)',
              '', '## 共同 GT 轨迹误差', '',
              '每个模型对分别取共同匹配且具有完整十二步未来的 GT。负差表示 J_bi 在该集合上的轨迹误差较小。区间通过场景配对 bootstrap 得到。', '']
    lines += paired_table(paired)
    lines += ['', '[分母、匹配数与场景区间](paired_forecast_results.json)', '', '## 工程与资源', '']
    profile = []
    for s in SEEDS:
        for m in STEMS:
            w=runs[f'seed{s}'][m]['resources']
            t,i=w['train'],w['inference']
            profile.append([s,m,w['new_trainable_parameters'],f"{t['samples_per_s']:.3f}",f"{i['mean_ms_per_frame']:.2f}",
                            f"{t['peak_allocated_mib']:.1f}／{t['peak_reserved_mib']:.1f}／{t['gpu_used_mib_sampled']:.1f}",
                            f"{i['peak_allocated_mib']:.1f}／{i['peak_reserved_mib']:.1f}／{i['gpu_used_mib_sampled']:.1f}"])
    lines += table(['Seed','模型','新增参数','训练帧／秒','推理 ms／帧','训练 allocated／reserved／设备采样 MiB','推理 allocated／reserved／设备采样 MiB'], profile)
    lines += ['', '[工程实测](engineering_report.json) · [资源记录](resource_profile.json) · [架构和相关工作](architecture.md) · [训练协议与恢复](training_protocol.md)',
              '', '最终权重、完整日志、预测和原始评分保存在本机的 `work_dirs/pnp_joint_refinement_v1/seed{0,1}/{a_long,uni_long,bi_long}/`。每个训练目录的 `iter_18432.pth` 同时用于恢复与最终评测。数据、代码、文件路径、校验和以及恢复事件均已登记。 [实验清单](experiment_manifest.json) · [独立场景清点](holdout_inventory.json) · [解释范围](known_limitations.md)']
    return '\n'.join(lines)+'\n'


def collect(study, output):
    split = read(DATA)['S1']['splits']
    eng_file = output/'engineering_report.json'
    engineering = read(eng_file)
    holdout = read(output/'holdout_inventory.json')
    require(holdout['status']=='INDEPENDENT_HOLDOUT_NOT_AVAILABLE' and not holdout['eligible'], 'S2 needs independent evaluation')
    runs, rows, test_config = {}, {}, None
    for seed in SEEDS:
        name = f'seed{seed}'
        runs[name], rows[seed] = {}, {}
        for model in STEMS:
            print(f'Verifying {name}/{model}',flush=True)
            run, metrics, cfg = collect_run(study,seed,model,split)
            require(test_config is None or test_config==cfg, f'Validation configurations differ {name}/{model}')
            test_config = cfg
            runs[name][model], rows[seed][model] = run, metrics
    passed = bool(engineering['passed'] and engineering['frames']['passed'] and engineering['smoke']['passed'])
    structural = decision(rows,runs,'J_bi','J_uni',passed)
    baseline = decision(rows,runs,'J_bi','A',passed)
    supported = structural['passed'] and baseline['passed']
    system_cn = ('JOINT_MODEL_BENEFIT_SUPPORTED_ON_S1' if supported else
                 ('相对单向对照有开发证据，但尚未建立相对原始 A 的系统优势。' if structural['passed']
                  else '联合模型的系统收益未获两项比较共同支持。'))
    study_decision = dict(structural=structural,vs_baseline=baseline,joint_benefit_supported=supported,
                          structural_verdict=('STRUCTURAL_EFFECT_SUPPORTED_ON_S1' if structural['passed']
                                              else 'STRUCTURAL_HYPOTHESIS_NOT_ESTABLISHED'), system_verdict_cn=system_cn)
    paired = paired_forecasts(test_config,split['val'],runs)
    results = [dict(seed=s,model=m,scope=SCOPE,microsteps=STEPS,updates=runs[f'seed{s}'][m]['effective_updates'],
                    **{key: rows[s][m][key] for key in METRICS}) for s in SEEDS for m in STEMS]
    write_csv(output/'long_training_results.csv',results)
    write_json(output/'paired_forecast_results.json',paired)
    write_json(output/'resource_profile.json',dict(hardware_start=read(output/'hardware_start.json'),
               work_volume_free_bytes_at_collection=shutil.disk_usage(study).free,
               task_file_bytes_at_collection=sum(f.stat().st_size for f in study.rglob('*') if f.is_file() and not f.is_symlink()),
               units='Memory MiB. Training throughput excludes first 48 microsteps. Inference wall time includes serialization; mean_ms_per_frame uses synchronized inference loop.',
               runs={s:{m:r['resources'] for m,r in group.items()} for s,group in runs.items()}))
    manifest=dict(scope=SCOPE,branch='research/pnp-joint-refinement-v1',
                  fixed_parent='014c3c8bc61585d8a6e0dc5ae90e54df3070087d', dataset_manifest=artifact(DATA),
                  training_infos_sha256=split['train']['infos_sha256'], validation_infos_sha256=split['val']['infos_sha256'],
                  official_stage2=artifact(Path('ckpt/sparsedrive_stage2.pth')),
                  engineering=artifact(eng_file),holdout=artifact(output/'holdout_inventory.json'),
                  fixed_protocol=artifact(output/'training_protocol.md'),
                  frozen_implementation_paths=list(SOURCE_PATHS), train_execution_order=['0/A','0/J_uni','0/J_bi','1/A','1/J_bi','1/J_uni'],
                  same_sample_sequence_within_seed={s:len({r['sample_trace']['sequence_sha256'] for r in g.values()})==1
                                                    for s,g in runs.items()},
                  logs_and_weights='Paths relative to the local SparseDrive repository unless absolute.',
                  diagnostics={k:artifact(output/k) for k in ('long_training_results.csv','paired_forecast_results.json','resource_profile.json')},
                  research_decision=study_decision,runs=runs)
    require(manifest['official_stage2']['sha256']==INIT_SHA,'Official initialization file changed')
    write_json(output/'experiment_manifest.json',manifest)
    (output/'seed_comparison.md').write_text(score_tables(rows))
    (output/'README.md').write_text(summary(rows,runs,paired,study_decision,holdout))
    print(study_decision['structural_verdict'],system_cn,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=STUDY)
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    collect(args.study,args.output)
