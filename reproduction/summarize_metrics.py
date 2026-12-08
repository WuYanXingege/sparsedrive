"""Report the actual prediction count and the release metric comparison."""

import argparse
import json
from pathlib import Path

from reproduction.predictions import load_local_predictions


PNP_METRICS = (
    ('NDS', 'img_bbox_NuScenes/NDS', 0.5257),
    ('Detection mAP', 'img_bbox_NuScenes/mAP', 0.4151),
    ('Map mAP', 'mAP_normal', 0.5656),
    ('AMOTA', 'img_bbox_NuScenes/amota', 0.372),
    ('AMOTP', 'img_bbox_NuScenes/amotp', 1.248),
    ('car EPA', 'car_EPA', 0.492),
    ('car minADE (m)', 'car_min_ade_err', 0.61),
    ('car minFDE (m)', 'car_min_fde_err', 0.95),
    ('car MissRate', 'car_miss_rate_err', 0.133),
    ('pedestrian EPA', 'pedestrian_EPA', 0.4074),
    ('pedestrian minADE (m)', 'pedestrian_min_ade_err', 0.7208),
    ('pedestrian minFDE (m)', 'pedestrian_min_fde_err', 1.0624),
    ('pedestrian MissRate', 'pedestrian_miss_rate_err', 0.1442),
    ('Planning box collision rate', 'obj_box_col', 0.00097),
    ('Planning L2 (m)', 'L2', 0.61),
)
SUBSET_SCOPE = 'DEVELOPMENT_SUBSET_RESULTS'


def validated_subset(run_dir, manifest_path, stage, metrics):
    selection = json.loads(manifest_path.read_text())[stage]
    selection = selection.get('validation', selection)
    val = selection['splits']['val']
    expected_tokens = {token for scene in val['scenes'] for token in scene['sample_tokens']}
    actual_tokens = json.loads((run_dir / 'results_nusc.json').read_text())['results'].keys()
    if actual_tokens != expected_tokens or len(actual_tokens) != val['sample_count']:
        raise SystemExit('Result sample tokens must match the fixed validation manifest')
    if 'metrics' in metrics:
        if (metrics.get('scope') != SUBSET_SCOPE or metrics.get('version') != selection['version']
                or metrics.get('sample_count') != len(expected_tokens)
                or metrics.get('infos_sha256') != val['infos_sha256']):
            raise SystemExit('Metric provenance must match the fixed validation manifest')
        metrics = metrics['metrics']
    return metrics, len(expected_tokens), val['scene_count']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--split', choices=('mini', 'trainval'))
    scope.add_argument('--subset', choices=('S0', 'S1'))
    parser.add_argument('--manifest', type=Path, default=Path('docs/research/eb_pnp_v1/dataset_manifest.json'))
    args = parser.parse_args()
    metrics = json.loads((args.run_dir / 'metrics.json').read_text())
    prediction_file = Path(metrics.get('predictions', args.run_dir / 'predictions.pkl'))
    if args.subset:
        metrics, expected, scene_count = validated_subset(args.run_dir, args.manifest, args.subset, metrics)
        lines = [f'# {SUBSET_SCOPE}', '', f'Validation split `{args.subset}` · {scene_count} scenes · {expected} samples', '',
                 '| Metric | Local value |', '|---|---:|']
    else:
        audit = json.loads((args.run_dir / 'data_audit.json').read_text())
        if audit['version'] != 'v1.0-' + args.split:
            raise SystemExit('Reported split must match the data audit')
        expected = audit['splits']['val']['samples']
        if args.split == 'trainval' and expected != 6019:
            raise SystemExit('Complete trainval validation must contain all 6019 official samples')
        lines = [f'Validation split `{args.split}` · {expected} samples', '',
                 'References use the published README and the release log for detection mAP and pedestrian.', '',
                 '| Metric | Published trainval Stage 2 | Local value | Δ |',
                 '|---|---:|---:|---:|']
    predictions = load_local_predictions(prediction_file)
    if len(predictions) != expected:
        raise SystemExit(f'Prediction count {len(predictions)} differs from audited validation count {expected}')
    logged_keys = set()
    for name, key, published in PNP_METRICS:
        actual = metrics[key]
        local = f'{actual:.4f}' if actual is not None else '—'
        if args.subset:
            lines.append(f'| {name} | {local} |')
        else:
            reference = f'{published:.4f}' if published is not None else '—'
            comparable = args.split == 'trainval' and published is not None and actual is not None
            diff = f'{actual - published:+.4f}' if comparable else '—'
            lines.append(f'| {name} | {reference} | {local} | {diff} |')
        logged_keys.add(key)
    lines.extend(['', 'Additional detection, tracking, map and planning metrics', '',
                  '| Metric | Local value |', '|---|---:|'])
    for key, value in sorted(metrics.items()):
        if key not in logged_keys:
            display = '—' if value is None else f'{value:.6g}'
            lines.append(f'| `{key}` | {display} |')
    report = 'metrics_development_subset.md' if args.subset else 'metrics.md'
    (args.run_dir / report).write_text('\n'.join(lines) + '\n')
