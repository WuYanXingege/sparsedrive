"""Compare two completed S1 collector exports without loading model weights."""

import argparse
import csv
import json
import math
import os
from pathlib import Path


REPORT = Path('docs/research/eb_pnp_v2')
SCOPE = 'DEVELOPMENT_SUBSET_RESULTS'
MODELS = ('A', 'D1', 'D2')
STAGE2_SHA = 'a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'
V1_SHA = 'b1d999a389111e0d4e7a168608fdd148ab392d5c'
OFFICIAL = (
    ('NDS', 'img_bbox_NuScenes/NDS'), ('检测 mAP', 'img_bbox_NuScenes/mAP'),
    ('AMOTA', 'img_bbox_NuScenes/amota'), ('AMOTP', 'img_bbox_NuScenes/amotp'),
    ('IDS', 'img_bbox_NuScenes/ids'), ('车辆 EPA', 'car_EPA'), ('行人 EPA', 'pedestrian_EPA'),
    ('车辆 minADE', 'car_min_ade_err'), ('车辆 minFDE', 'car_min_fde_err'), ('车辆 MR', 'car_miss_rate_err'),
    ('行人 minADE', 'pedestrian_min_ade_err'), ('行人 minFDE', 'pedestrian_min_fde_err'),
    ('行人 MR', 'pedestrian_miss_rate_err'), ('地图 mAP', 'mAP_normal'), ('规划 L2', 'L2'),
)
PERTURBATIONS = ('conflict_0.5', 'conflict_1.5', 'conflict_3', 'conflict_6', 'missing', 'missing_conflict_6')
GROUPS = ('all', 'car', 'pedestrian', 'low_visibility', 'fast')
FOCUS = (('clean', 'correct'), ('missing_conflict_6', 'wrong'))
SOURCE_FILES = ('experiment_manifest.json', 'long_training_results.csv', 'mechanism_results.csv',
                'calibration_results.csv', 'mechanism_pairs.json', 'forecast_cohorts.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path, *fields):
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    index = {tuple(row[field] for field in fields): row for row in rows}
    require(bool(index) and len(index) == len(rows), f'Empty or duplicate CSV records in {path}')
    return index


def read_study(directory, seed):
    manifest, pairs, forecast = (json.loads((directory / filename).read_text())
                                 for filename in ('experiment_manifest.json', 'mechanism_pairs.json', 'forecast_cohorts.json'))
    training = read_csv(directory / 'long_training_results.csv', 'model')
    mechanisms = read_csv(directory / 'mechanism_results.csv', 'model', 'mode', 'condition')
    calibration = read_csv(directory / 'calibration_results.csv', 'model', 'mode', 'condition')
    require(all(item['scope'] == SCOPE for item in (manifest, pairs, forecast)), f'Invalid split scope in {directory}')
    require(manifest['seed'] == seed and manifest['fixed_V1_parent'] == V1_SHA
            and manifest['official_stage2_sha256'] == STAGE2_SHA, f'Unexpected seed or initialization in {directory}')
    require(set(manifest['runs']) == set(forecast['sources']) == {key[0] for key in training} == set(MODELS)
            and (forecast['samples'], forecast['scenes']) == (765, 19), f'Incomplete S1 validation in {directory}')
    require(len(set(pairs['sample_tokens'])) == len(pairs['sample_tokens']) == 152
            and set(pairs['checkpoint_hashes']) == {'D1', 'D2'}, f'Incomplete mechanism run in {directory}')
    recursive = {(model, 'recursive', condition) for model in ('D1', 'D2')
                 for condition in ('clean', *PERTURBATIONS)}
    controls = {(model, 'same_weights_control', condition)
                for model, perturbation in (('D2-no_risk', 'missing_conflict_6'), ('D2-no_visual', 'conflict_6'))
                for condition in ('clean', perturbation)}
    fixed = {(model, 'fixed_candidates', condition) for model in ('D1', 'D2')
             for condition in ('clean', 'missing', 'conflict_6', 'missing_conflict_6')}
    require(set(mechanisms) == recursive | controls and set(calibration) == recursive | controls | fixed,
            f'Calibration and mechanism conditions differ in {directory}')
    streams, schedules, checkpoints = set(), [], set()
    for model in MODELS:
        run = manifest['runs'][model]
        row = training[model,]
        state = run['final_training_state']
        trace = run['sample_trace']
        source = forecast['sources'][model]
        checkpoint = run['checkpoint_sha256']
        require(run['seed'] == source['seed'] == seed and run['variant'] == model
                and (row['scope'], row['seed'], row['frames'], row['scenes']) == (SCOPE, str(seed), '765', '19'),
                f'Seed, model or validation coverage differs for {model} in {directory}')
        require((state['micro_iter'], state['seen_samples'], state['optimizer_attempt'], state['successful_updates'],
                 run['total_amp_skips']) == (4608, 4608, 96, 96, 0)
                and (row['microsteps'], row['optimizer_updates'], row['amp_skips']) == ('4608', '96', '0')
                and (trace['frames'], trace['scenes']) == (1503, 37), f'Incomplete training for {model} in {directory}')
        require(checkpoint == row['checkpoint_sha256'] == source['checkpoint_sha256']
                and (model == 'A' or checkpoint == pairs['checkpoint_hashes'][model])
                and run['scored_predictions_sha256'] == source['predictions_sha256'],
                f'Checkpoint or predictions differ for {model} in {directory}')
        official = json.loads((directory / f'official_metrics_{model.lower()}.json').read_text())
        require(all(math.isfinite(float(row[key])) and float(row[key]) == official[key] for _, key in OFFICIAL),
                f'CSV and official score disagree for {model} in {directory}')
        attempts = run['amp_optimizer_attempts_observed']
        require([(item['micro_iter'], item['optimizer_attempt'], item['successful_updates'], item['skipped'])
                 for item in attempts] == [(48 * step, step, step, 0) for step in range(1, 97)],
                f'Invalid update history for {model} in {directory}')
        schedules.append([item['lr'] for item in attempts])
        streams.add(trace['sequence_sha256'])
        checkpoints.add(checkpoint)
    require(len(streams) == 1 and len(checkpoints) == 3 and all(lr == schedules[0] for lr in schedules)
            and manifest['same_delivered_sample_order'] and manifest['same_realized_lr_schedule'],
            f'Training streams, weights or learning rates differ from the paired protocol in {directory}')
    return dict(directory=directory, seed=seed, manifest=manifest, training=training, pairs=pairs, forecast=forecast,
                calibration=calibration, sequence=streams.pop(), schedule=schedules[0], checkpoints=checkpoints)


def table(headers, rows):
    return ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in (headers, ['---'] * len(headers), *rows)]


def interval(result):
    return f"{result['mean']:+.4f} [{result['ci95_low']:+.4f}, {result['ci95_high']:+.4f}]"


def render(studies, output):
    lines = ['# EB-PnP V2 独立训练 seed 对照', '',
             '每个 seed 的 A、D1、D2 均从同一官方 Stage 2 权重开始，实际执行 4,608 个 microstep 和 96 次优化器更新，AMP 跳步均为零。组内采样顺序一致，两个 seed 的实际采样序列不同。两组共用已用于开发的 S1 验证划分。', '',
             f'官方 Stage 2 SHA256 为 `{STAGE2_SHA}`。', '']
    for study in studies:
        links = [f'[{name}]({os.path.relpath(study["directory"] / name, output.parent)})' for name in SOURCE_FILES]
        lines.append(f'- Seed {study["seed"]} 的采样序列 SHA256 为 `{study["sequence"]}`。 ' + ' · '.join(links))
    rows = []
    for label, key in OFFICIAL:
        values = [label]
        for study in studies:
            a, d1, d2 = (float(study['training'][name,][key]) for name in MODELS)
            digits = 0 if label == 'IDS' else 5
            values.extend([*(f'{value:.{digits}f}' for value in (a, d1, d2)), f'{d2 - d1:+.{digits}f}'])
        rows.append(values)
    lines += ['', '## 完整 S1 正式指标', ''] + table(
        ('指标', *(f'Seed {study["seed"]} {label}' for study in studies for label in (*MODELS, 'D2−D1'))), rows)

    rows = []
    for study in studies:
        for mode in ('recursive', 'fixed_candidates'):
            for condition, label in FOCUS:
                for model in ('D1', 'D2'):
                    row = study['calibration'][model, mode, condition]
                    rows.append((study['seed'], mode, condition, label, model, row[f'{label}_candidates'],
                                 f"{float(row[f'{label}_acceptance']):.2%}",
                                 *(f'{float(row[key]):.4f}' for key in (f'raw_reliability_{label}',
                                    f'feedback_control_{label}', f'{label}_mass_per_candidate', f'{label}_mass_per_target'))))
    lines += ['', '## 历史候选分数与反馈', '',
              '接受率按已知身份和正确性标签的候选计数，阈值为 `g ≥ 0.5`。每目标反馈质量以至少有一个已知标签候选的目标数为分母。', ''] + table(
        ('Seed', '检索方式', '条件', '历史标签', '模型', '候选数', '接受率', '平均 g', '平均 c', '候选质量', '每目标质量'), rows)

    rows = []
    for study in studies:
        for pair, view, label in (('clean_to_missing', 'observed', 'correct'),
                                  ('conflict_6_to_missing_conflict_6', 'observed', 'wrong'),
                                  ('conflict_6_to_missing_conflict_6', 'missing', 'wrong')):
            row = study['pairs']['fixed_mask_pairs'][pair]['D2_minus_D1_same_targets_and_label'][view][label]
            rows.append((study['seed'], pair, view, label, row['g']['targets'], row['g']['scenes'],
                         *(interval(row[metric]) for metric in ('g', 'c', 'mass'))))
    lines += ['', '### 固定候选身份及标签的 D2−D1 配对差值', '',
              '括号内为按场景重采样的 95% 区间。', ''] + table(
        ('Seed', '配对条件', '证据', '历史标签', '候选数', '场景数', 'Δg', 'Δc', 'Δ反馈质量'), rows)

    rows = []
    for study in studies:
        for condition in PERTURBATIONS:
            row = study['pairs']['D2_minus_D1_degradation_same_targets'][condition]
            rows.append((study['seed'], condition, row['min_ade_m']['targets'], row['min_ade_m']['scenes'],
                         *(interval(row[metric]) for metric in ('min_ade_m', 'min_fde_m', 'center_error_m'))))
    lines += ['', '### 共同 GT 的递归扰动误差', '',
              '每项为 D2 的扰动相对干净误差变化减去 D1 的同类变化，单位为米。负值表示 D2 的误差增加较少。每个配对集合要求两个模型在两个条件下都匹配到同一 GT。', ''] + table(
        ('Seed', '条件', '共同 GT', '场景数', 'ΔminADE', 'ΔminFDE', 'Δ中心误差'), rows)

    rows = []
    for study in studies:
        for group in GROUPS:
            cohort = study['forecast']['groups'][group]
            matches = [cohort['models'][model] for model in MODELS]
            require(all(row['matched'] / cohort['eligible'] == row['coverage'] for row in matches)
                    and 0 < cohort['common'] <= min(row['matched'] for row in matches), f'Invalid coverage for {group}')
            rows.append((study['seed'], group, cohort['eligible'], cohort['common'],
                         *(f"{row['matched']} ({row['coverage']:.2%})" for row in matches),
                         *(interval(cohort['D2_minus_D1'][metric]) for metric in
                           ('min_ade_m', 'min_fde_m', 'position_error_m'))))
    lines += ['', '## 全 S1 的有效轨迹覆盖和共同 GT', '',
              '覆盖率以该组具有完整 12 步未来标注的 GT 为分母。误差差值以三个模型共同匹配的 GT 计算，单位为米。', ''] + table(
        ('Seed', '目标组', '有效 GT', '共同 GT', *MODELS, 'D2−D1 minADE', 'D2−D1 minFDE', 'D2−D1 中心误差'), rows)
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed0', type=Path, default=REPORT)
    parser.add_argument('--seed1', type=Path, default=REPORT / 'seed1')
    parser.add_argument('--out', type=Path, default=REPORT / 'seed_comparison.md')
    args = parser.parse_args()
    try:
        first, second = studies = [read_study(path, seed) for seed, path in enumerate((args.seed0, args.seed1))]
        require(first['sequence'] != second['sequence'] and not first['checkpoints'] & second['checkpoints'],
                'The two seeds must use different sample orders and trained checkpoints')
        require(first['manifest']['dataset_manifest_sha256'] == second['manifest']['dataset_manifest_sha256']
                and first['schedule'] == second['schedule']
                and first['pairs']['sample_tokens'] == second['pairs']['sample_tokens']
                and all(first['forecast']['groups'][group]['eligible'] == second['forecast']['groups'][group]['eligible']
                        for group in GROUPS), 'Dataset, learning-rate schedule or evaluation cohorts differ between seeds')
        content = render(studies, args.out)
        args.out.write_text(content)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Cannot compare completed S1 results: {error}\n')


if __name__ == '__main__':
    main()
