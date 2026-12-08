"""Build fixed GT-only diagnostic strata from held-out nuScenes keyframes."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import pickle

import numpy as np
from nuscenes.utils import splits


MOTOR_VEHICLES = frozenset({'car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'motorcycle'})
VEHICLES = MOTOR_VEHICLES | {'bicycle'}
DETECTION_CLASSES = VEHICLES | {'pedestrian', 'traffic_cone', 'barrier'}
THRESHOLDS = {
    'far_distance_m': 40.0,
    'fast_speed_m_per_s': 8.0,
    'sharp_turn_angle_deg': 15.0,
    'sharp_turn_min_speed_m_per_s': 1.0,
    'adjacent_keyframe_max_gap_s': 0.75,
    'low_visibility_tokens': ['1', '2'],
    'severe_occlusion_proxy_tokens': ['1'],
    'short_history_prior_steps': 2,
    'crowd_radius_m': 40.0,
    'crowded_vehicle_min_count': 15,
    'crowded_pedestrian_min_count': 8,
}
GROUPS = {
    'far': 'Planar center distance from the keyframe LiDAR origin at least far_distance_m.',
    'fast': 'Finite original info XY speed at least fast_speed_m_per_s.',
    'sharp_turn': 'Moving motor vehicle with enough speed and at least the threshold absolute wrapped global annotation heading change from the preceding keyframe.',
    'low_visibility': 'Official whole-object visibility bins v0-40 and v40-60.',
    'severe_occlusion_proxy': 'Official whole-object visibility bin v0-40 as a proxy for severe occlusion.',
    'short_history': 'Fewer than short_history_prior_steps of consecutive preceding same-instance selected GT observations within the scene.',
    'crowded_vehicle': 'In-radius selected vehicle targets in frames with at least crowded_vehicle_min_count such vehicles.',
    'crowded_pedestrian': 'In-radius selected pedestrian targets in frames with at least crowded_pedestrian_min_count such pedestrians.',
}


def read_table(directory, name):
    return json.loads((directory / f'{name}.json').read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def previous_observation(annotation, annotations, samples):
    previous = annotations.get(annotation['prev'])
    if previous is None:
        return None
    now = samples[annotation['sample_token']]
    before = samples[previous['sample_token']]
    timestamp_gap = (now['timestamp'] - before['timestamp']) / 1e6
    if (now['prev'] != before['token'] or now['scene_token'] != before['scene_token']
            or previous['instance_token'] != annotation['instance_token']
            or not 0 < timestamp_gap <= THRESHOLDS['adjacent_keyframe_max_gap_s']):
        return None
    return previous


def short_history(annotation, annotations, samples, selected_annotations):
    for _ in range(THRESHOLDS['short_history_prior_steps']):
        annotation = previous_observation(annotation, annotations, samples)
        if annotation is None or annotation['token'] not in selected_annotations:
            return True
    return False


def yaw(rotation):
    w, x, y, z = rotation
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def turned_sharply(annotation, annotations, samples):
    previous = previous_observation(annotation, annotations, samples)
    if previous is None:
        return False
    difference = yaw(annotation['rotation']) - yaw(previous['rotation'])
    return math.degrees(abs(math.atan2(math.sin(difference), math.cos(difference)))) >= THRESHOLDS['sharp_turn_angle_deg']


def build_strata(dataset_root, infos_path, *, use_valid_flag=False, sample_tokens=None, classes=DETECTION_CLASSES):
    """Index each group by sample token and post-mask get_ann_info GT row index.

    ``sample_tokens`` limits the reported frames without truncating the held-out
    source history. ``forecast_members`` adds the native full 12-step mask.
    """
    dataset_root = Path(dataset_root)
    infos_path = Path(infos_path)
    with infos_path.open('rb') as source:
        # Explicit trusted local SparseDrive converter output.
        info_data = pickle.load(source)
    version = info_data['metadata']['version']
    if version != 'v1.0-trainval':
        raise ValueError('The S1 strata require v1.0-trainval validation infos')
    root = dataset_root / version
    samples = {row['token']: row for row in read_table(root, 'sample')}
    scenes = {row['token']: row['name'] for row in read_table(root, 'scene')}
    infos = sorted(info_data['infos'], key=lambda info: info['timestamp'])
    info_tokens = {info['token'] for info in infos}
    if len(info_tokens) != len(infos) or not {scenes[info['scene_token']] for info in infos} <= set(splits.val):
        raise ValueError('Expected unique samples exclusively from official held-out validation scenes')
    requested = info_tokens if sample_tokens is None else set(sample_tokens)
    if not requested or not requested <= info_tokens:
        raise ValueError('Requested sample tokens must belong to the held-out infos')

    visibility = {row['token']: row['level'] for row in read_table(root, 'visibility')}
    instances = {row['token']: index for index, row in enumerate(read_table(root, 'instance'))}
    annotations = {}
    annotations_by_sample = defaultdict(list)
    for annotation in read_table(root, 'sample_annotation'):
        if annotation['sample_token'] in info_tokens:
            annotations[annotation['token']] = annotation
            annotations_by_sample[annotation['sample_token']].append(annotation)

    selected_annotations = set()
    frames = {}
    for info in infos:
        token = info['token']
        if (samples[token]['scene_token'], samples[token]['timestamp']) != (info['scene_token'], info['timestamp']):
            raise ValueError(f'Raw sample and infos mismatch: {token}')
        rows = annotations_by_sample[token]
        raw_instance_ids = [instances[row['instance_token']] for row in rows]
        if (not np.array_equal(raw_instance_ids, info['instance_inds'])
                or not np.array_equal([row['num_lidar_pts'] for row in rows], info['num_lidar_pts'])
                or not np.array_equal([row['num_radar_pts'] for row in rows], info['num_radar_pts'])):
            raise ValueError(f'Raw annotations do not match converter row order: {token}')
        mask = np.asarray(info['valid_flag'], dtype=bool) if use_valid_flag else info['num_lidar_pts'] > 0
        indexes = np.flatnonzero(mask)
        targets = [(selected, raw, rows[raw]) for selected, raw in enumerate(indexes)
                   if info['gt_names'][raw] in classes]
        selected_annotations.update(row['token'] for _, _, row in targets)
        frames[token] = targets

    groups = {name: {'definition': definition, 'members': {}, 'forecast_members': {}}
              for name, definition in GROUPS.items()}
    for info in infos:
        token = info['token']
        if token not in requested:
            continue
        memberships = defaultdict(list)
        vehicles = []
        pedestrians = []
        for selected, raw, annotation in frames[token]:
            category = info['gt_names'][raw]
            distance = float(np.linalg.norm(info['gt_boxes'][raw, :2]))
            speed = float(np.linalg.norm(info['gt_velocity'][raw]))
            pair = (selected, raw)
            if distance >= THRESHOLDS['far_distance_m']:
                memberships['far'].append(pair)
            if math.isfinite(speed) and speed >= THRESHOLDS['fast_speed_m_per_s']:
                memberships['fast'].append(pair)
            if (category in MOTOR_VEHICLES and math.isfinite(speed) and speed >= THRESHOLDS['sharp_turn_min_speed_m_per_s']
                    and turned_sharply(annotation, annotations, samples)):
                memberships['sharp_turn'].append(pair)
            if annotation['visibility_token'] in THRESHOLDS['low_visibility_tokens']:
                memberships['low_visibility'].append(pair)
            if annotation['visibility_token'] in THRESHOLDS['severe_occlusion_proxy_tokens']:
                memberships['severe_occlusion_proxy'].append(pair)
            if short_history(annotation, annotations, samples, selected_annotations):
                memberships['short_history'].append(pair)
            if distance <= THRESHOLDS['crowd_radius_m']:
                if category in VEHICLES:
                    vehicles.append(pair)
                if category == 'pedestrian':
                    pedestrians.append(pair)
        if len(vehicles) >= THRESHOLDS['crowded_vehicle_min_count']:
            memberships['crowded_vehicle'] = vehicles
        if len(pedestrians) >= THRESHOLDS['crowded_pedestrian_min_count']:
            memberships['crowded_pedestrian'] = pedestrians
        for name, selection in memberships.items():
            group = groups[name]
            group['members'][token] = [selected for selected, _ in selection]
            forecast = [selected for selected, raw in selection if info['gt_agent_fut_masks'][raw].all()]
            if forecast:
                group['forecast_members'][token] = forecast
    for group in groups.values():
        group['sample_count'] = len(group['members'])
        group['target_count'] = sum(map(len, group['members'].values()))
        group['forecast_sample_count'] = len(group['forecast_members'])
        group['forecast_target_count'] = sum(map(len, group['forecast_members'].values()))

    analysed = [info for info in infos if info['token'] in requested]
    return {
        'scope': 'DEVELOPMENT_SUBSET_RESULTS',
        'version': version,
        'dataset_root': str(dataset_root),
        'infos': str(infos_path),
        'infos_sha256': sha256(infos_path),
        'raw_metadata_sha256': {name: sha256(root / f'{name}.json')
                                for name in ('scene', 'sample', 'sample_annotation', 'visibility', 'instance')},
        'gt_mask': 'valid_flag' if use_valid_flag else 'num_lidar_pts > 0',
        'member_index': 'zero-based GT row in NuScenes3DDataset.get_ann_info',
        'sample_count': len(analysed),
        'scene_count': len({info['scene_token'] for info in analysed}),
        'sample_tokens': [info['token'] for info in analysed],
        'thresholds': THRESHOLDS,
        'visibility_bins': visibility,
        'groups': groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--infos', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--use-valid-flag', action='store_true')
    args = parser.parse_args()
    report = build_strata(args.dataset_root, args.infos, use_valid_flag=args.use_valid_flag)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    for name, group in report['groups'].items():
        print(f'{name}: {group["sample_count"]} samples / {group["target_count"]} GT targets; '
              f'{group["forecast_sample_count"]} samples / {group["forecast_target_count"]} with full forecast')


if __name__ == '__main__':
    main()
