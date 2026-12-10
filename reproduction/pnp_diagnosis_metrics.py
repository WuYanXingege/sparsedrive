"""Export native S1 results for the frozen PnP diagnosis. Run from the repository root."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path


V2 = '3d766a848d97ba139d1476543d113826ccc27977'
JOINT = '5d9066cae37b3ad57fb0251fc34600828ef93935'
JOINT_MANIFEST = 'docs/research/pnp_joint_refinement_v1/experiment_manifest.json'
OFFICIAL_EVALUATION = Path('work_dirs/pnp_result_diagnosis_v1/official/evaluation')
OUTPUT = Path('docs/research/pnp_result_diagnosis_v1/metrics.csv')

DETECTION = 'img_bbox_NuScenes/'
METRIC_KEYS = {
    'NDS': DETECTION + 'NDS', 'det_mAP': DETECTION + 'mAP',
    **{name: DETECTION + name for name in ('mATE', 'mASE', 'mAOE', 'mAVE', 'mAAE')},
    **{name.upper(): DETECTION + name for name in ('amota', 'amotp', 'ids')},
}
for category in ('car', 'pedestrian'):
    for name, suffix in [('EPA', 'EPA'), ('minADE', 'min_ade_err'),
                         ('minFDE', 'min_fde_err'), ('MR', 'miss_rate_err')]:
        METRIC_KEYS[f'{category}_{name}'] = f'{category}_{suffix}'
METRIC_KEYS.update(map_mAP='mAP_normal', planning_L2='L2', obj_col='obj_col', obj_box_col='obj_box_col')


def frozen(commit, path):
    return json.loads(subprocess.check_output(['git', 'show', f'{commit}:{path}']))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def small_asset(path):
    data = path.read_bytes()
    return {'path': str(path), 'bytes': len(data), 'sha256': sha(data)}


def recorded_asset(path, digest):
    # Large artifacts are read by inference or the pairing audit. Here use the
    # digest recorded by the scorer and the byte count of the local file.
    return {'path': str(path), 'bytes': Path(path).stat().st_size, 'sha256': digest}


def order_hash(path):
    tokens = json.loads(path.read_bytes())['results']
    if len(tokens) != 765:
        raise ValueError(f'Unexpected number of scored S1 tokens in {path}')
    return sha('\n'.join(tokens).encode())


def planning_horizons(log, metrics):
    # The native planner prints cumulative means through each horizon. Only
    # its averages of the 1, 2 and 3 s columns are returned as JSON numbers.
    # Preserve printed digits and units without inferring higher precision.
    steps = ('0.5s', '1.0s', '1.5s', '2.0s', '2.5s', '3.0s')
    parsed = {}
    for line in log.read_text().splitlines():
        if not line.startswith('|'):
            continue
        fields = [s.strip() for s in line.strip('|').split('|')]
        key = fields[0]
        if key not in ('L2', 'obj_col', 'obj_box_col'):
            continue
        percent = key != 'L2'
        expected = f'{metrics[key] * 100:.3f}%' if percent else f'{metrics[key]:.4f}'
        if len(fields) != 8 or fields[-1] != expected:
            raise ValueError(f'Planning table and JSON disagree for {key} in {log}')
        unit = 'pct' if percent else 'm'
        for step, value in zip(steps, fields[1:-1]):
            parsed[f'{key}_{step}_{unit}_display'] = value.removesuffix('%')
    if len(parsed) != 18:
        raise ValueError(f'Missing planning horizon rows in {log}')
    return parsed


def collect_metrics(official_evaluation=OFFICIAL_EVALUATION):
    """Return the nine numeric rows and associated evidence records, keyed by model."""
    official_evaluation = Path(official_evaluation)
    joint = frozen(JOINT, JOINT_MANIFEST)
    token_hash = joint['runs']['seed0']['A']['scored_sample_sequence_sha256']
    rows, sources = [], {}

    def append(name, seed, updates, location, raw, archived_values, checkpoint, predictions,
               metrics_path, log_path, archived_log_sha=None):
        if (raw['scope'] != 'DEVELOPMENT_SUBSET_RESULTS' or raw['version'] != 'v1.0-trainval'
                or (raw['sample_count'], raw['scene_count']) != (765, 19)
                or raw['infos_sha256'] != joint['validation_infos_sha256']
                or raw['checkpoint_sha256'] != checkpoint['sha256']
                or raw['predictions_sha256'] != predictions['sha256']
                or (seed is not None and raw['seed'] != seed)
                or raw['metrics'] != archived_values):
            raise ValueError(f'Raw score provenance disagrees with the frozen record for {name}')
        if order_hash(metrics_path.with_name('results_nusc.json')) != token_hash:
            raise ValueError(f'Scored S1 frame order disagrees for {name}')
        log_asset = small_asset(log_path)
        if archived_log_sha and log_asset['sha256'] != archived_log_sha:
            raise ValueError(f'Unexpected evaluation log digest for {name}')
        row = dict(model=name, training_seed=seed, effective_updates=updates, result_source=location)
        row.update({column: archived_values[native] for column, native in METRIC_KEYS.items()})
        row['EPA_macro'] = (row['car_EPA'] + row['pedestrian_EPA']) / 2
        row.update({k: v for k, v in archived_values.items() if k not in METRIC_KEYS.values()})
        row.update(planning_horizons(log_path, archived_values))
        rows.append(row)
        sources[name] = dict(result_source=location, checkpoint=checkpoint, predictions=predictions,
                             native_metrics=small_asset(metrics_path), evaluation_log=log_asset,
                             inference_rng_seed=raw['seed'], scored_sample_sequence_sha256=token_hash)

    metrics_path = official_evaluation / 'metrics.json'
    raw = json.loads(metrics_path.read_bytes())
    pred = recorded_asset(official_evaluation.parent / 'inference/predictions.pkl', raw['predictions_sha256'])
    append('A_official_0update', None, 0, f'{metrics_path}#/metrics', raw, raw['metrics'],
           joint['official_stage2'], pred, metrics_path, official_evaluation / 'eval.log')

    for seed, subdir in enumerate(('', 'seed1/')):
        base = f'docs/research/eb_pnp_v2/{subdir}'
        manifest_path = base + 'experiment_manifest.json'
        metrics_blob = base + 'official_metrics_a.json'
        manifest = frozen(V2, manifest_path)
        run = manifest['runs']['A']
        updates = run['final_training_state']['successful_updates']
        if (updates != 96 or run['seed'] != seed
                or manifest['official_stage2_sha256'] != joint['official_stage2']['sha256']):
            raise ValueError(f'Unexpected V2 A training provenance for seed {seed}')
        metrics_path = Path(run['official_metrics_file'])
        log = run['logs']['evaluation']
        raw = json.loads(metrics_path.read_bytes())
        pred_path = metrics_path.parent.parent / 'inference/predictions.pkl'
        name = f'A_96_seed{seed}'
        append(name, seed, updates, f'{V2}:{metrics_blob}', raw, frozen(V2, metrics_blob),
               recorded_asset(run['checkpoint'], run['checkpoint_sha256']),
               recorded_asset(pred_path, run['scored_predictions_sha256']),
               metrics_path, Path(log['path']), log['sha256'])
        sources[name]['training_provenance'] = f'{V2}:{manifest_path}#/runs/A'

    for variant in ('A', 'J_uni', 'J_bi'):
        for seed in (0, 1):
            run = joint['runs'][f'seed{seed}'][variant]
            if (run['effective_updates'] != 384 or run['seed'] != seed or run['model'] != variant
                    or run['scored_sample_sequence_sha256'] != token_hash
                    or run['initialization']['sha256'] != joint['official_stage2']['sha256']):
                raise ValueError(f'Unexpected joint training provenance for {variant}, seed {seed}')
            metrics_path = Path(run['native_metrics']['path'])
            data = metrics_path.read_bytes()
            if sha(data) != run['native_metrics']['sha256']:
                raise ValueError(f'Unexpected native score digest in {metrics_path}')
            raw = json.loads(data)
            reference = f'{JOINT}:{JOINT_MANIFEST}#/runs/seed{seed}/{variant}'
            log = run['evaluation_log']
            name = f'{variant}_384_seed{seed}'
            append(name, seed, 384, reference + '/native_metric_values', raw, run['native_metric_values'],
                   run['final_checkpoint'], run['predictions'], metrics_path, Path(log['path']), log['sha256'])
            sources[name]['training_provenance'] = reference
    return rows, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-evaluation', type=Path, default=OFFICIAL_EVALUATION)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows, _ = collect_metrics(args.official_evaluation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output)
    print(f'{len(rows)} native S1 rows written to {args.output}')


if __name__ == '__main__':
    main()
