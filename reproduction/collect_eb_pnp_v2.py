"""Publish verified long-run logs, stream coverage and S1 results."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from mmcv import Config

from reproduction.checkpoints import sha256
from reproduction.collect_eb_pnp_study import METRIC_KEYS, export_training
from reproduction.eb_pnp_v2_stats import write_csv, write_json
from reproduction.summarize_metrics import validated_subset


INIT_SHA = 'a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'
BASE_SOURCE = 'b1d999a389111e0d4e7a168608fdd148ab392d5c'


def read_json(path):
    return json.loads(path.read_text())


def trace_summary(path, expected):
    rows = {}
    duplicates = 0
    for line in path.read_text().splitlines():
        item = json.loads(line)
        step = item['microstep']
        duplicates += int(step in rows)
        rows[step] = item
    if sorted(rows) != list(range(1, 4609)):
        raise ValueError(f'Sample trace does not exactly cover training step indices: {path}')
    ordered = [row['sample_token'] for _, row in sorted(rows.items())]
    observed = set(ordered)
    if observed != expected.keys() or any(expected[row['sample_token']] != row['scene_token'] for row in rows.values()):
        raise ValueError(f'Training stream misses or adds samples in the fixed split: {path}')
    frames = defaultdict(set)
    visits = Counter()
    for row in rows.values():
        scene = row['scene_token']
        frames[scene].add(row['sample_token'])
        visits[scene] += 1
    return ordered, dict(trace=str(path), exact_file_sha256=sha256(path), repeated_step_records=duplicates,
                         sequence_sha256=hashlib.sha256('\n'.join(ordered).encode()).hexdigest(),
                         frames=len(observed), scenes=len(frames), exposure_by_scene={
                             scene: dict(unique_frames=len(items), visits=visits[scene]) for scene, items in sorted(frames.items())
                         }, orbu_read_views=dict(Counter(row['read_view'] for row in rows.values() if 'read_view' in row)))


def finished_run(root, model, selection, manifest, output, seed=0):
    name = f'{model.lower()}_long'
    path = root / name
    eval_path = path / 'evaluation'
    raw = read_json(eval_path / 'metrics.json')
    cfg = Config.fromfile(str(path / f'{name}.py'))
    if (raw['seed'] != seed or cfg.single_gpu_stage2.stage2_sha256 != INIT_SHA or
        cfg.optimizer_config.cumulative_iters != 48 or cfg.data.samples_per_gpu != 1 or
        cfg.runner.max_iters != 4608 or cfg.lr_config.warmup_iters != 8 or
        sha256(cfg.data.train.ann_file) != selection['splits']['train']['infos_sha256']):
        raise ValueError(f'Long-run phase, data, initialization or seed differs: {path}')
    record = export_training(path, model.lower(), 4608, config_stem=name, seed=seed)
    if raw['checkpoint_sha256'] != record['checkpoint_sha256']:
        raise ValueError(f'Trained weight hash and official scoring provenance differ: {path}')
    if record['final_training_state']['successful_updates'] != 96 or record['total_amp_skips'] != 0:
        raise ValueError(f'Effective optimizer budget or AMP skips differ: {path}')
    record['source_commits'] = sorted({p.read_text().strip() for p in path.glob('source-*.txt')})
    logs = dict(training=Path(record['training_log']), inference=path / 'inference/eval.log',
                evaluation=eval_path / 'eval.log')
    record['logs'] = {name: dict(path=str(log), sha256=sha256(log)) for name, log in logs.items()}
    record['scored_predictions_sha256'] = raw['predictions_sha256']
    record['official_metrics_file'] = str(eval_path / 'metrics.json')
    eval_metrics, count, scenes = validated_subset(eval_path, manifest, 'S1', raw)
    write_json(output / f'official_metrics_{model.lower()}.json', eval_metrics)
    metrics = dict(model=model, scope='DEVELOPMENT_SUBSET_RESULTS', seed=seed, frames=count, scenes=scenes,
                   microsteps=4608, optimizer_updates=96, amp_skips=0, checkpoint_sha256=record['checkpoint_sha256'],
                   **{key: eval_metrics[key] for key in METRIC_KEYS})
    return record, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('docs/research/eb_pnp_v1/dataset_manifest.json'))
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = read_json(args.manifest)['S1']
    train = data['splits']['train']
    expected = {token: scene['token'] for scene in train['scenes'] for token in scene['sample_tokens']}
    runs, metrics, sequences = {}, [], []
    for model in ('A', 'D1', 'D2'):
        record, row = finished_run(args.study, model, data, args.manifest, args.output, seed=args.seed)
        order, trace = trace_summary(args.study / f'{model.lower()}_long/sample_trace.jsonl', expected)
        record['sample_trace'] = trace
        runs[model] = record
        metrics.append(row)
        sequences.append(order)
    if not all(order == sequences[0] for order in sequences):
        raise ValueError('Actual training sample order differs between runs')
    rates = [[step['lr'] for step in run['amp_optimizer_attempts_observed']] for run in runs.values()]
    if not all(rate == rates[0] for rate in rates):
        raise ValueError('The shared learning-rate schedule was not identical')
    write_csv(args.output / 'long_training_results.csv', metrics)
    disk = shutil.disk_usage(args.study)
    write_json(args.output / 'resource_profile.json', dict(
        scope='DEVELOPMENT_SUBSET_RESULTS', seed=args.seed, free_workspace_bytes=disk.free,
        study_runtime={model: {key: record[key] for key in (
            'benchmark', 'checkpoint_write_seconds', 'total_trainable_parameters', 'new_trainable_parameters',
            'changed_research_tensors', 'research_tensors', 'total_amp_skips',
        )} for model, record in runs.items()},
    ))
    write_json(args.output / 'experiment_manifest.json', dict(
        scope='DEVELOPMENT_SUBSET_RESULTS', seed=args.seed, fixed_V1_parent=BASE_SOURCE, official_stage2_sha256=INIT_SHA,
        dataset_manifest=str(args.manifest), dataset_manifest_sha256=sha256(args.manifest),
        same_delivered_sample_order=True, same_realized_lr_schedule=True, runs=runs,
        diagnostics={
            'mechanisms': 'mechanism_results.csv', 'candidate_calibration': 'calibration_results.csv',
            'paired_uncertainty': 'mechanism_pairs.json', 'full_S1_forecast_cohorts': 'forecast_cohorts.json',
        },
    ))
    for name in ('mechanism_results.csv', 'calibration_results.csv', 'mechanism_pairs.json', 'forecast_cohorts.json'):
        shutil.copyfile(args.study / name, args.output / name)
    if args.seed == 0:
        shutil.copyfile(args.study / 'holdout_inventory.json', args.output / 'holdout_inventory.json')
        for name in ('orbu_cpu.json', 'real_frames_grid.json'):
            shutil.copyfile(args.study / 'engineering' / name, args.output / name)
    print('Verified all five artifact types, 96 updates per model, and equal realized streams and learning rates.', flush=True)


if __name__ == '__main__':
    main()
