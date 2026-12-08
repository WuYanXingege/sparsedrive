"""Update the formal-experiment section from two completed V3 collector exports."""

import argparse
import csv
import json
import math
from pathlib import Path
import re


SEEDS = (0, 1)
MODELS = ('A', 'D1', 'D2', 'F', 'G')
OFFICIAL = {'NDS': 'img_bbox_NuScenes/NDS', 'AMOTA': 'img_bbox_NuScenes/amota', '车辆 EPA': 'car_EPA',
            '行人 EPA': 'pedestrian_EPA', '行人 MR': 'pedestrian_miss_rate_err', '规划 L2（m）': 'L2'}
CONDITIONS = ('clean', 'missing_conflict_6')


def read_csv(path, *index):
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    result = {tuple(row[k] for k in index): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate result keys in {path}')
    return result


def number(x, fmt='.4f'):
    if x in ('', None):
        return '—'
    if not math.isfinite(float(x)):
        raise ValueError('Nonfinite result')
    return format(float(x), fmt)


def interval(value):
    return f"{number(value['mean'], '+.4f')} [{number(value['ci95_low'], '+.4f')}, {number(value['ci95_high'], '+.4f')}]"


def majority_accuracy(row):
    positive = int(row['positive_utility_count'])
    negative = int(row['negative_utility_count'])
    count = positive + negative
    return max(positive, negative) / count if count else None


def fixed_candidate_rows(seed, comparisons):
    rows = []
    for condition in CONDITIONS:
        pair = comparisons[f'fixed_candidates/{condition}']['fixed_assignment_utility_G_minus_F']
        fixed = pair['same_complete_candidate_set']
        benefit, harm = fixed['both_beneficial'], fixed['both_harmful']
        rows.append((seed, condition,
                     f"{fixed['all']['usage']['targets']}／{pair['common_gt']['all']['usage']['targets']}",
                     f"{benefit['usage']['targets']}／{harm['usage']['targets']}",
                     interval(benefit['usage']), interval(harm['usage']),
                     interval(benefit['control']), interval(harm['control'])))
    return rows


def table(labels, rows):
    return ['| ' + ' | '.join(map(str, row)) + ' |' for row in (labels, ['---'] * len(labels), *rows)]


def report(root, decision, reason):
    def load(file):
        return json.loads((root / file).read_text())

    official = read_csv(root/'long_training_results.csv', 'seed', 'model')
    mechanism = read_csv(root/'mechanism_results.csv', 'seed', 'model', 'mode', 'condition')
    calibration = read_csv(root/'utility_calibration_results.csv', 'seed', 'model', 'mode', 'condition', 'cohort')
    manifest, resource = load('experiment_manifest.json'), load('resource_profile.json')
    pairs = [load(f'seed{s}/mechanism_pairs.json') for s in SEEDS]
    traces = []
    if len(official) != 10 or len(calibration) != 440 or len(mechanism) != 44:
        raise ValueError('Incomplete two-seed F/G evidence or inherited controls')
    for s, p in enumerate(pairs):
        runs = manifest['runs'][f'seed{s}']
        stream = {r['sample_trace']['sequence_sha256'] for r in runs.values()}
        if (len(stream) != 1 or p['seed'] != s or p['scope'] != 'DEVELOPMENT_SUBSET_RESULTS' or
                p['checkpoint_hashes'] != {m: runs[m]['checkpoint_sha256'] for m in ('F','G')} or
                len(set(p['sample_tokens'])) != 152 or p['sample_tokens'] != pairs[0]['sample_tokens']):
            raise ValueError(f'Unpaired seed {s} artifacts')
        traces.append(stream.pop())
        for m in MODELS:
            row = official[str(s), m]
            if (row['scope'], row['frames'], row['scenes'], row['optimizer_updates'], row['microsteps'], row['amp_skips']) != (
                    'DEVELOPMENT_SUBSET_RESULTS','765','19','96','4608','0'):
                raise ValueError(f'Incomplete training/evaluation for {m} seed {s}')
            if m in runs and (row['checkpoint_sha256'] != runs[m]['checkpoint_sha256'] or
                              (runs[m]['sample_trace']['frames'], runs[m]['sample_trace']['scenes']) != (1503,37)):
                raise ValueError(f'Wrong trained checkpoint or sample trace for {m} seed {s}')
    if traces[0] == traces[1]:
        raise ValueError('Training seeds delivered the same sequence')

    lines = ['## 正式实验', '', '四组新训练 F/G 和六组已有 A/D1/D2 对照均完成每组 4,608 步、96 次有效更新。各组按同一 S1 的 19 个场景、765 帧评分。两个 seed 各自采用相同的组内训练样本顺序，覆盖 1,503 帧、37 个训练场景。', '']
    if decision != 'pending':
        label = 'TASK_UTILITY_HYPOTHESIS_NOT_ESTABLISHED' if decision == 'not-established' else '开发验证集内支持本轮假设'
        lines += [f'**{label}**。{reason}', '']
    else:
        lines += ['跨指标研究判定待复核。以下数值来自两个已完成的训练 seed。', '']
    metric_rows = []
    for label in (*MODELS, 'G−F', 'G−A'):
        cells = [label]
        for key in OFFICIAL.values():
            values = []
            for s in map(str, SEEDS):
                if '−' in label:
                    values.append(number(float(official[s, 'G'][key]) - float(official[s, label[-1]][key]), '+.4f'))
                else:
                    values.append(number(official[s, label][key]))
            cells.append('／'.join(values))
        metric_rows.append(cells)
    lines += ['### S1 原始指标', '', '每格依次列出 seed 0／seed 1。行人 MR 和规划 L2 越低越好。', ''] + table(['模型', *OFFICIAL], metric_rows)
    lines += ['', '[全部原始指标](long_training_results.csv) · [两轮对照](seed_comparison.md)', '', '### 检测局部效用和反馈使用', '', '下表包含有历史且有监督的前景及分类背景查询。方向准确率只计 |U|>10⁻⁵ 的查询。多数类参考值按同一组有方向查询计算，等于数量较多的方向所占比例。有益／有害采用率分别衡量各方向内控制强度 c>0.5 的比例。实际候选残差连续乘以 c，0.49 和 0.51 对应 49% 和 51% 的候选残差。F 固定采用完整候选，方向预测和相关性仅对 G 有定义。', '']
    rows = []
    for s in map(str, SEEDS):
        for cond in CONDITIONS:
            for m in ('F','G'):
                u = calibration[s,m,'recursive',cond,'all']
                rows.append([s,cond,m,u['queries'],f"{u['positive_utility_count']}／{u['negative_utility_count']}／{u['neutral_utility_count']}",
                             f"{number(u['utility_sign_accuracy'],'.2%')}／{number(majority_accuracy(u),'.2%')}",
                             f"{number(u['beneficial_usage'],'.2%')}／{number(u['harmful_usage'],'.2%')}",
                             f"{number(u['beneficial_mean_control'],'.5f')}／{number(u['harmful_mean_control'],'.5f')}",
                             f"{number(u['beneficial_recall'],'.1%')}／{number(u['harmful_identification'],'.1%')}",
                             f"{number(u['pearson'])}／{number(u['spearman'])}",f"{number(u['proposal_utility_mean'],'.3g')}／{number(u['realized_local_utility_mean'],'.3g')}"])
    lines += table(['Seed','条件','模型','查询','有益／有害／近零','方向准确率／多数类参考','有益／有害采用率','有益／有害平均 c','有益召回／有害识别','Pearson／Spearman','候选／实际采用的平均 U'],rows)
    lines += ['', '干净条件按门控前权重最大的历史候选划分正确性。U 衡量整个查询的候选反馈。表中另列只有一个候选的 G 查询数。', '']
    rows = []
    for s in map(str, SEEDS):
        for group in ('correct_neutral','correct_beneficial','incorrect_beneficial','incorrect_harmful'):
            f,g = (calibration[s,m,'recursive','clean',group] for m in ('F','G'))
            rows.append((s,group,f['queries'],g['queries'],g['single_candidate_queries'],number(g['proposal_utility_mean'],'.3g'),number(g['selected_fraction'],'.1%')))
    lines += table(['Seed','正确性与效用','F 查询','G 查询','G 单候选','G 平均候选 U','G 采用率'],rows)
    lines += ['', '[各干预、前景与背景、四类代表分组及校准误差](utility_calibration_results.csv) · [正确及错误历史反馈质量、检测与轨迹误差](mechanism_results.csv)', '', '### 配对干预及资源开销', '', '缺证据加 6 m 错历史时，下游差值为 G 的扰动减干净误差变化，再减去 F 的同类变化。共同 GT 同时在两个模型和两个条件下匹配。固定候选部分要求 F/G 的所有有效候选身份多重集合完全相同且已知。95% 区间按场景重采样。', '']
    rows = []
    controls = []
    for s, p in enumerate(pairs):
        err = p['comparison']['recursive/missing_conflict_6']['degradation_G_minus_F']
        rows.append((s, err['min_ade_m']['targets'], interval(err['min_ade_m']),
                     interval(err['min_fde_m']), interval(err['center_error_m'])))
        controls.extend(fixed_candidate_rows(s, p['comparison']))
    lines += table(['Seed','共同 GT','ΔminADE（m）','ΔminFDE（m）','Δ中心误差（m）'],rows)
    lines += ['', '固定同一 GT 及完整候选身份集合后，分别在两个模型效用方向一致的有益组和有害组中比较严格采用率与连续控制强度。各列为 G−F 的配对均值及 95% 区间。', '']
    lines += table(['Seed','条件','同候选集／共同赋值 GT','共同有益／有害数','有益采用率差','有害采用率差','有益平均 c 差','有害平均 c 差'],controls)
    lines += ['', '[Seed 0 配对区间](seed0/mechanism_pairs.json) · [Seed 1 配对区间](seed1/mechanism_pairs.json)', '']
    for s in SEEDS:
        f,g = (resource['runs'][f'seed{s}'][m] for m in ('F','G'))
        a,b = f['benchmark'],g['benchmark']
        lines.append(f"- Seed {s} 的 F／G 吞吐为 {a['samples_per_s']:.3f}／{b['samples_per_s']:.3f} 帧／秒，G 的每帧耗时相对变化 {a['samples_per_s']/b['samples_per_s']-1:+.1%}。峰值 PyTorch allocated 为 {a['peak_allocated_mib']:.2f}／{b['peak_allocated_mib']:.2f} MiB，G 比 F 多 {g['total_trainable_parameters']-f['total_trainable_parameters']:,} 个可训练参数。")
    lines += ['', '[训练资源](resource_profile.json) · [检查点、日志和采样序列哈希](experiment_manifest.json) · [解释范围](known_limitations.md)']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('docs/research/eb_pnp_v3'))
    parser.add_argument('--conclusion', choices=('pending', 'not-established', 'supported'), default='pending')
    parser.add_argument('--reason', help='人工按预先固定判据审核后的证据说明。')
    args = parser.parse_args()
    if args.conclusion != 'pending' and not (args.reason and args.reason.strip()):
        parser.error('--reason is required for a reviewed conclusion')
    readme = args.root / 'README.md'
    original = readme.read_text()
    section = re.compile(r'^## 正式实验[ \t]*\n.*?(?=^## |\Z)', re.M | re.S)
    if len(list(section.finditer(original))) != 1:
        parser.error('Expected exactly one 正式实验 section')
    result = report(args.root, args.conclusion, args.reason)
    replacement = section.sub(lambda m: result + ('\n' if m.end() < len(original) else ''), original)
    if replacement != original:
        readme.write_text(replacement)


if __name__ == '__main__':
    main()
