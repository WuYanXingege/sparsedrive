"""Verify the new F/G runs against the frozen A/D1/D2 studies and publish S1 reports."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from mmcv import Config

from reproduction.checkpoints import sha256
from reproduction.collect_eb_pnp_v2 import INIT_SHA, finished_run, trace_summary
from reproduction.compare_eb_pnp_v2_seeds import OFFICIAL
from reproduction.eb_pnp_v2_stats import write_csv, write_json


V2_COMMIT = '3d766a848d97ba139d1476543d113826ccc27977'
DATA = Path('docs/research/eb_pnp_v1/dataset_manifest.json')
V2 = Path('docs/research/eb_pnp_v2')


def csv_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def collect(study, output):
    dataset = json.loads(DATA.read_text())['S1']
    expected = {token: scene['token'] for scene in dataset['splits']['train']['scenes']
                for token in scene['sample_tokens']}
    output.mkdir(parents=True, exist_ok=True)
    metrics, runs, resources, diagnostics = [], {}, {}, {}
    combined = {'mechanism_results.csv': [], 'utility_calibration_results.csv': []}
    sequences = []
    for seed in (0, 1):
        key = f'seed{seed}'
        prior = V2 if seed == 0 else V2 / key
        baseline = json.loads((prior / 'experiment_manifest.json').read_text())
        if baseline['seed'] != seed or baseline['official_stage2_sha256'] != INIT_SHA:
            raise ValueError(f'Incompatible existing controls for {key}')
        controls = csv_rows(prior / 'long_training_results.csv')
        if {row['model'] for row in controls} != {'A', 'D1', 'D2'}:
            raise ValueError('Missing A/D1/D2 controls')
        metrics.extend(controls)
        reference = baseline['runs']['A']
        sequences.append(reference['sample_trace']['sequence_sha256'])
        root = study / key
        destination = output / key
        destination.mkdir(exist_ok=True)
        runs[key], resources[key] = {}, {}
        for name in ('F', 'G'):
            run = root / f'{name.lower()}_long'
            config = Config.fromfile(str(run / f'{name.lower()}_long.py'))
            belief = config.model.head.belief_config
            if (belief.variant, belief.ctuf_warmup_updates, belief.ctuf_scale, belief.ctuf_loss_weight) != (name, 8, 0.01, 0.1):
                raise ValueError(f'Unexpected CTUF protocol in {run}')
            record, row = finished_run(root, name, dataset, DATA, destination, seed)
            _, trace = trace_summary(run / 'sample_trace.jsonl', expected)
            lr = [entry['lr'] for entry in record['amp_optimizer_attempts_observed']]
            if trace['sequence_sha256'] != sequences[-1] or lr != [entry['lr'] for entry in reference['amp_optimizer_attempts_observed']]:
                raise ValueError(f'Delivered stream or realized LR differs from the same-seed baseline for {run}')
            record['sample_trace'] = trace
            record['parameter_audit_sha256'] = sha256(record['parameter_audit'])
            metrics.append(row)
            runs[key][name] = record
            resources[key][name] = {k: record[k] for k in ('benchmark','total_trainable_parameters',
                                     'new_trainable_parameters','changed_research_tensors','checkpoint_write_seconds')}
        if runs[key]['F']['sample_trace']['orbu_read_views'] != runs[key]['G']['sample_trace']['orbu_read_views']:
            raise ValueError(f'Different training interventions for {key}')
        for file, rows in combined.items():
            observations = csv_rows(root / file)
            if not observations:
                raise ValueError(f'No observations in {root / file}')
            rows.extend(dict(row, seed=seed) for row in observations)
        pairs = root / 'mechanism_pairs.json'
        payload = json.loads(pairs.read_text())
        if payload['checkpoint_hashes'] != {name: runs[key][name]['checkpoint_sha256'] for name in ('F','G')}:
            raise ValueError(f'Mechanism checkpoint mismatch in {pairs}')
        shutil.copyfile(pairs, destination / pairs.name)
        diagnostics[key] = {file: sha256(root / file) for file in (*combined, pairs.name)}
    if sequences[0] == sequences[1]:
        raise ValueError('Independent seeds delivered the same training stream')
    write_csv(output / 'long_training_results.csv', metrics)
    for file, rows in combined.items():
        write_csv(output / file, rows)
    write_json(output / 'experiment_manifest.json', dict(scope='DEVELOPMENT_SUBSET_RESULTS',
               v2_parent=V2_COMMIT, original_controls=str(V2), stage2_sha256=INIT_SHA,
               data_manifest=str(DATA), data_manifest_sha256=sha256(DATA), runs=runs, mechanisms=diagnostics))
    write_json(output / 'resource_profile.json', dict(device='NVIDIA GeForce RTX 5070 Ti', runs=resources))
    lines = ['# 两个训练 seed 的 S1 评分', '',
             'A、D1、D2 引自固定 V2 提交。F、G 分别从官方 Stage 2 重新训练。每组使用全部 765 帧验证。', '']
    for seed in (0, 1):
        by_model = {row['model']:row for row in metrics if int(row['seed']) == seed}
        lines += [f'## Seed {seed}', '', '| 指标 | A | D1 | D2 | F | G | G−F |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for label, key in OFFICIAL:
            values = [float(by_model[m][key]) for m in ('A','D1','D2','F','G')]
            lines.append('| ' + label + ' | ' + ' | '.join(f'{v:.5f}' for v in values) + f' | {values[-1]-values[-2]:+.5f} |')
        lines.append('')
    lines += ['[完整评分](long_training_results.csv) · [效用校准](utility_calibration_results.csv) · [递归干预](mechanism_results.csv) · [Seed 0 配对区间](seed0/mechanism_pairs.json) · [Seed 1 配对区间](seed1/mechanism_pairs.json)', '']
    (output / 'seed_comparison.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path('work_dirs/eb_pnp_v3'))
    parser.add_argument('--output', type=Path, default=Path('docs/research/eb_pnp_v3'))
    args = parser.parse_args()
    collect(args.study, args.output)
