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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--split', required=True, choices=('mini', 'trainval'))
    args = parser.parse_args()
    metrics = json.loads((args.run_dir / 'metrics.json').read_text())
    audit = json.loads((args.run_dir / 'data_audit.json').read_text())
    if audit['version'] != 'v1.0-' + args.split:
        raise SystemExit('Reported split must match the data audit')
    predictions = load_local_predictions(args.run_dir / 'predictions.pkl')
    expected = audit['splits']['val']['samples']
    if len(predictions) != expected:
        raise SystemExit(f'Prediction count {len(predictions)} differs from audited validation count {expected}')
    lines = [f'Validation split `{args.split}` · {expected} samples', '',
             'References use the published README and the release log for detection mAP and pedestrian.', '',
             '| Metric | Published trainval Stage 2 | Local value | Δ |',
             '|---|---:|---:|---:|']
    logged_keys = set()
    for name, key, published in PNP_METRICS:
        actual = metrics[key]
        reference = f'{published:.4f}' if published is not None else '—'
        comparable = args.split == 'trainval' and published is not None and actual is not None
        diff = f'{actual - published:+.4f}' if comparable else '—'
        local = f'{actual:.4f}' if actual is not None else '—'
        lines.append(f'| {name} | {reference} | {local} | {diff} |')
        logged_keys.add(key)
    lines.extend(['', 'Additional detection, tracking, map and planning metrics', '',
                  '| Metric | Local value |', '|---|---:|'])
    for key, value in sorted(metrics.items()):
        if key not in logged_keys:
            display = '—' if value is None else f'{value:.6g}'
            lines.append(f'| `{key}` | {display} |')
    (args.run_dir / 'metrics.md').write_text('\n'.join(lines) + '\n')
