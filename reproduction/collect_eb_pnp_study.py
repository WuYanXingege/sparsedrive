"""Collect completed development metrics and training provenance from local runs."""

import argparse
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import re

from reproduction.checkpoints import sha256
from reproduction.summarize_metrics import validated_subset


CONFIGS = {'a': 'a_baseline', 'b': 'b_memory', 'c': 'c_calibrated', 'd': 'd_full', 'e': 'e_attention'}
METRIC_KEYS = (
    'img_bbox_NuScenes/NDS', 'img_bbox_NuScenes/mAP', 'img_bbox_NuScenes/mATE', 'img_bbox_NuScenes/mAVE',
    'img_bbox_NuScenes/amota', 'img_bbox_NuScenes/amotp', 'img_bbox_NuScenes/ids', 'img_bbox_NuScenes/recall',
    'car_EPA', 'pedestrian_EPA', 'car_min_ade_err', 'car_min_fde_err', 'car_miss_rate_err',
    'pedestrian_min_ade_err', 'pedestrian_min_fde_err', 'pedestrian_miss_rate_err',
    'mAP_normal', 'L2', 'obj_box_col',
)
AMP = re.compile(r'AMP micro_iter=(\d+) optimizer_attempt=(\d+) successful_updates=(\d+) '
                 r'seen_samples=(\d+) lr=(\[[^\]]+\]) amp_scale=([^ ]+) skipped=(\d+)')
TIMING = re.compile(r'Benchmark warmup=(\d+) samples=(\d+) elapsed_s=([\d.]+) samples_per_s=([\d.]+) '
                    r'dataloader_wait_s=([\d.]+) peak_allocated_mib=([\d.]+) peak_reserved_mib=([\d.]+) '
                    r'gpu_used_mib_sampled=([\d.]+) trainer_peak_rss_mib=([\d.]+)')
TIMING_FIELDS = ('warmup_samples', 'samples', 'elapsed_s', 'samples_per_s', 'dataloader_wait_s',
                 'peak_allocated_mib', 'peak_reserved_mib', 'gpu_used_mib_sampled', 'trainer_peak_rss_mib')


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def export_training(path, variant, stop, *, config_stem=None, seed=0):
    audit_path = path / 'parameter_audit.json'
    audit = read_json(audit_path)
    log = sorted(path.glob('train-*.log'))[-1]
    message = log.read_text()
    amp = [dict(micro_iter=int(step), optimizer_attempt=int(attempt), successful_updates=int(updates),
                seen_samples=int(seen), lr=json.loads(lr), amp_scale=float(scale), skipped=int(skipped))
           for step, attempt, updates, seen, lr, scale, skipped in AMP.findall(message)]
    final = amp[-1]
    if audit['micro_iters'] != stop or final['micro_iter'] != stop or (
        audit['successful_updates'] != final['successful_updates']
    ):
        raise ValueError(f'Incomplete or inconsistent training record in {path}')
    checkpoint = path / f'iter_{stop}.pth'
    report = dict(
        variant=variant.upper(), seed=seed, training_log=str(log),
        resolved_config=str(path / f'{config_stem or CONFIGS[variant]}.py'),
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
        final_training_state=final, amp_optimizer_attempts_observed=amp,
        total_amp_skips=sum(row['skipped'] for row in amp),
        parameter_audit=str(audit_path),
        total_trainable_parameters=audit['total_trainable_parameters'],
        new_trainable_parameters=audit['new_trainable_parameters'],
        changed_research_tensors=sum(value > 0 for value in audit['max_parameter_change'].values()),
        research_tensors=len(audit['max_parameter_change']),
    )
    timing = TIMING.search(message)
    if timing:
        report['benchmark'] = dict(zip(TIMING_FIELDS, (*map(int, timing.groups()[:2]), *map(float, timing.groups()[2:]))))
    assert all(Path(report[key]).is_file() for key in ('checkpoint', 'resolved_config', 'training_log'))
    report['resolved_config_sha256'] = sha256(report['resolved_config'])
    report['checkpoint_write_seconds'] = {
        step: float(duration) for step, duration in re.findall(r'Checkpoint I/O micro_iter=(\d+) elapsed_s=([\d.]+)', message)
    }
    windows = sorted(path.glob('*.log.json'))[-1]
    report['training_windows'] = str(windows)
    report['loss_curve'] = []
    for line in windows.read_text().splitlines():
        row = json.loads(line)
        if row.get('mode') == 'train':
            report['loss_curve'].append({key: value for key, value in row.items()
                                         if key.startswith(('loss', 'eb_')) or key == 'iter'})
    return report


def export_metrics(root, output, stage, records, manifest):
    rows = []
    for label, training in records.items():
        directory = root / f'{stage.lower()}_eval_{label.lower()}'
        metric_file = directory / 'metrics.json'
        if not metric_file.is_file():
            continue
        raw = read_json(metric_file)
        values, count, scene_count = validated_subset(directory, manifest, stage, raw)
        if 'checkpoint_sha256' in raw and raw['checkpoint_sha256'] != training['checkpoint_sha256']:
            raise ValueError(f'Eval weights differ from trained checkpoint in {directory}')
        training['evaluation'] = str(metric_file)
        if 'predictions_sha256' in raw:
            training['predictions_sha256'] = raw['predictions_sha256']
        rows.append({
            'scope': 'DEVELOPMENT_SUBSET_RESULTS', 'stage': stage, 'variant': label,
            'validation_scenes': scene_count, 'validation_frames': count,
            'optimizer_updates': training['final_training_state']['successful_updates'],
            'checkpoint_sha256': training['checkpoint_sha256'],
            **{key: values[key] for key in METRIC_KEYS},
        })
    if rows:
        with (output / ('mini_results.csv' if stage == 'S0' else 'subset_results.csv')).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def replay_training_stream(config_path, steps, seed):
    from mmcv import Config
    from mmdet.datasets import build_dataset
    import projects.mmdet3d_plugin  # Register SparseDrive datasets.
    from projects.mmdet3d_plugin.datasets.samplers import GroupInBatchSampler

    cfg = Config.fromfile(config_path)
    dataset = build_dataset(cfg.data.train)
    sampler = GroupInBatchSampler(dataset, seed=seed, world_size=1, rank=0)
    indices = [item[0]['idx'] for item in islice(sampler, steps)]
    tokens = [dataset.data_infos[index]['token'] for index in indices]
    return {
        'method': 'Replayed GroupInBatchSampler with the resolved dataset and seed',
        'sample_tokens': tokens,
        'sequence_sha256': hashlib.sha256('\n'.join(tokens).encode()).hexdigest(),
        'unique_frames': len(set(tokens)),
        'scenes_seen': len({dataset.data_infos[index]['scene_token'] for index in indices}),
    }


def export_strata(source, target):
    report = read_json(source)
    for group in report['groups'].values():
        group.pop('members', None)
        group.pop('forecast_members', None)
    write_json(target, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--s1-belief-training-commit')
    parser.add_argument('--mechanism-commit', action='append', nargs=2, default=[], metavar=('STAGE', 'SHA'))
    args = parser.parse_args()
    root = args.work_dir
    output = args.output
    dataset = output / 'dataset_manifest.json'
    resource_path = output / 'resource_profile.json'
    resources = read_json(resource_path)
    mechanism_commits = dict(args.mechanism_commit)
    manifest = {
        'scope': 'DEVELOPMENT_SUBSET_RESULTS', 'source_commit': args.source_commit,
        'path_base': 'SparseDrive repository root', 'seed': 0,
        'initialization': resources['initialization'], 'dataset_manifest': str(dataset),
        'dataset_manifest_sha256': sha256(dataset),
        'commands': str(output / 'reproduction_commands.md'), 'runs': {}, 'mechanisms': {}, 'training_streams': {},
    }
    for stage, cases, stop in (('S0', {'a': 'a_dev', 'd': 'd_short'}, 96),
                               ('S1', {variant: f's1_{variant}' for variant in CONFIGS}, 384)):
        stage_runs = {}
        manifest['runs'][stage] = stage_runs
        for variant, directory in cases.items():
            path = root / directory
            if not (path / 'parameter_audit.json').is_file():
                continue
            if stage == 'S0':
                record = dict(resources['training_runs'][f's0_{variant}'])
                record.update(export_training(path, variant, stop))
            else:
                record = export_training(path, variant, stop)
                resources['training_runs'][directory] = record
            record['source_commit'] = (args.s1_belief_training_commit or args.source_commit
                                       if stage == 'S1' and variant != 'a' else args.source_commit)
            stage_runs[variant.upper()] = record
        export_metrics(root, output, stage, stage_runs, dataset)
        if stage_runs:
            first = next(iter(stage_runs.values()))
            manifest['training_streams'][stage] = replay_training_stream(first['resolved_config'], stop, first['seed'])
        mechanisms = root / f'mechanisms-{stage.lower()}'
        if (mechanisms / 'mechanism_results.json').is_file():
            name = 'mechanism_results' if stage == 'S0' else 'mechanism_results_s1'
            report = read_json(mechanisms / 'mechanism_results.json')
            if 'strata_manifest' in report:
                export_strata(mechanisms / report['strata_manifest'], output / 'strata_manifest_mechanisms_s1.json')
                report['strata_manifest'] = 'strata_manifest_mechanisms_s1.json'
            write_json(output / f'{name}.json', report)
            (output / f'{name}.csv').write_text((mechanisms / 'mechanism_results.csv').read_text())
            manifest['mechanisms'][stage] = dict(local=str(mechanisms), exported=name,
                                                  source_commit=mechanism_commits.get(stage, args.source_commit))
    if manifest['runs']['S1']:
        resources['scope'] = 'S0 AND S1 DEVELOPMENT SUBSET RESULTS'
    strata = root / 'strata-s1'
    if (strata / 'mechanism_results.csv').is_file():
        (output / 'strata_results_s1.csv').write_text((strata / 'mechanism_results.csv').read_text())
        export_strata(strata / 'strata.json', output / 'strata_manifest_s1.json')
        manifest['mechanisms']['S1_strata'] = dict(local=str(strata), exported='strata_results_s1.csv',
                                                    source_commit=mechanism_commits.get('S1', args.source_commit))
    wrong_modes = root / 'wrong-modes-s1'
    if (wrong_modes / 'mechanism_results.json').is_file():
        for extension in ('json', 'csv'):
            (output / f'wrong_modes_results_s1.{extension}').write_text(
                (wrong_modes / f'mechanism_results.{extension}').read_text(),
            )
        manifest['mechanisms']['S1_wrong_modes'] = dict(local=str(wrong_modes), exported='wrong_modes_results_s1',
                                                         source_commit=mechanism_commits.get('S1', args.source_commit))
    low_confidence = root / 'low_confidence_s1.json'
    if low_confidence.is_file():
        write_json(output / 'low_confidence_s1.json', read_json(low_confidence))
        manifest['mechanisms']['S1_low_confidence'] = dict(local=str(low_confidence), exported=low_confidence.name)
    resources['source_tree']['research_commit'] = args.source_commit
    write_json(resource_path, resources)
    write_json(output / 'experiment_manifest.json', manifest)


if __name__ == '__main__':
    main()
