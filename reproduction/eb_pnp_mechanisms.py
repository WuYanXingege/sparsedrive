"""Diagnostic matching and controlled history interventions on real sequences.

This tool leaves official detection, tracking and EPA evaluation intact.
"""

import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from scipy.optimize import linear_sum_assignment

import projects.mmdet3d_plugin  # Register native and research modules.
from projects.mmdet3d_plugin.models.belief.belief_motion_decoder import MODE_ALIGNMENTS
from reproduction.checkpoints import load_checkpoint_file
from reproduction.eb_pnp_strata import build_strata


def match(positions, labels, scores, annotation):
    target = annotation['gt_bboxes_3d'][:, :2]
    if not len(positions) or not len(target):
        return []
    distance = np.linalg.norm(positions[:, None] - target[None], axis=-1)
    compatible = (labels[:, None] == annotation['gt_labels_3d'][None]) & (scores[:, None] >= 0.2)
    acceptable = compatible & (distance <= 2.0)
    rows, cols = linear_sum_assignment(np.where(acceptable, distance, 1e6))
    return [(int(row), int(col), float(distance[row, col])) for row, col in zip(rows, cols)
            if acceptable[row, col]]


def frame_results(dataset, index, det, motion, diagnostics, history_matches, previous_native_matches):
    annotation = dataset.get_ann_info(index)
    score, category = det['classification'][-1][0].sigmoid().max(dim=-1)
    centers = det['prediction'][-1][0, :, :2].float().cpu().numpy()
    forecast = motion['prediction'][-1][0].float().cpu().numpy().cumsum(axis=-2)
    if 'mode_probs' in motion:
        probabilities = motion['mode_probs'][0].float().cpu().numpy()
        variances = motion['variance'][0].float().cpu().numpy()
    else:
        native_scores = motion['classification'][-1][0].float()
        probabilities = torch.nn.functional.logsigmoid(native_scores).softmax(dim=-1).cpu().numpy()
        variances = None
    matches = match(centers, category.cpu().numpy(), score.cpu().numpy(), annotation)
    frame = dataset.data_infos[index]['token']
    truth = annotation['gt_agent_fut_trajs'].cumsum(axis=-2) + annotation['gt_bboxes_3d'][:, None, :2]
    valid = annotation['gt_agent_fut_masks'].astype(bool)
    ids = annotation['instance_inds']
    native_ids = det['instance_id'][0].cpu().numpy()
    native_matches = {int(native_ids[query]): int(ids[gt]) for query, gt, _ in matches if native_ids[query] >= 0}
    previously_matched = set(previous_native_matches.values())
    current_matches = {query: int(ids[gt]) for query, gt, _ in matches}
    instances = source_valid = None
    if diagnostics and 'source_frame_index' in diagnostics:
        frames = diagnostics['source_frame_index'][0].cpu().numpy()
        queries = diagnostics['source_query_indices'][0].cpu().numpy()
        source_valid = diagnostics['source_valid'][0].any(dim=-1).cpu().numpy()
        instances = np.array([history_matches.get(frame, {}).get(query, -1)
                              for frame, query in zip(frames, queries)])
    eligible = {f'{frame}:{i}': int(label) for i, label in enumerate(annotation['gt_labels_3d'])
                if valid[i].all()}
    observations = {}
    for qi, gi, position_error in matches:
        key = f'{frame}:{gi}'
        if key not in eligible:
            continue
        forecast_xy = forecast[qi] + centers[qi, None, None]
        delta = np.linalg.norm(forecast_xy - truth[gi][None], axis=-1)
        row = dict(ade=float(delta.mean(-1).min()), fde=float(delta[:, -1].min()), position_error=position_error,
                   miss_2m=float(delta[:, -1].min() > 2), detection_score=float(score[qi]))
        if ids[gi] in previously_matched:
            previous_id = previous_native_matches.get(int(native_ids[qi]))
            row['native_identity_correct'] = float(previous_id == ids[gi])
            row['native_wrong_identity_reused'] = float(previous_id is not None and previous_id != ids[gi])
        probability = probabilities[qi]
        oracle = int(delta.mean(-1).argmin())
        top_mode = int(probability.argmax())
        row['mode_brier'] = float(((probability - np.eye(len(probability))[oracle]) ** 2).sum())
        row['mode_confidence'] = float(probability[top_mode])
        row['mode_correct'] = float(top_mode == oracle)
        row['mode_entropy'] = float(-(probability * np.log(probability.clip(1e-8))).sum())
        if variances is not None:
            variance = variances[qi]
            if variance.ndim == 2:
                variance = variance[:, None]
            nll = 0.5 * ((forecast_xy - truth[gi]) ** 2 / variance + np.log(2 * np.pi * variance)).sum(axis=-1)
            row['marginal_nll'] = float(-np.logaddexp.reduce(np.log(probability[:, None].clip(1e-8)) - nll, axis=0).mean())
            row['mean_variance_m2'] = float(variance.mean())
            mahalanobis = ((forecast_xy[top_mode] - truth[gi]) ** 2 / variance[top_mode]).sum(axis=-1)
            row['top_mode_coverage95'] = float((mahalanobis <= 5.991464547).mean())
        if diagnostics:
            valid_candidates = diagnostics['valid'][0, qi].any(-1)
            row['history_mass'] = float(diagnostics['history_mass'][0, qi])
            row['null_probability'] = float(diagnostics['association'][0, qi, -1])
            row['candidate_count'] = int(valid_candidates.sum())
            if valid_candidates.any():
                row['reliability'] = float(diagnostics['reliability'][0, qi][valid_candidates].mean())
            before = diagnostics['pre_feedback_anchor'][0, qi, :2].float().cpu().numpy()
            after = diagnostics['feedback_anchor'][0, qi, :2].float().cpu().numpy()
            target = annotation['gt_bboxes_3d'][gi, :2]
            row['feedback_position_error_before'] = float(np.linalg.norm(before - target))
            row['feedback_position_error_after'] = float(np.linalg.norm(after - target))
            shift = after - before
            row['feedback_shift'] = float(np.linalg.norm(shift))
            if instances is not None and np.any((instances == ids[gi]) & source_valid):
                picked = diagnostics['indices'][0, qi].cpu().numpy()
                candidate = (picked >= 0) & valid_candidates.cpu().numpy()
                candidate_ids = np.where(candidate, instances[picked.clip(0)], -1)
                correct_id = candidate_ids == ids[gi]
                row['candidate_recalled'] = float(correct_id.any())
                association = diagnostics['association'][0, qi].cpu().numpy()
                row['association_correct'] = float(np.r_[correct_id, not correct_id.any()][association.argmax()])
                prior_xy = diagnostics['prior_position'][0, qi].cpu().numpy()
                valid_modes = diagnostics['valid'][0, qi].cpu().numpy()
                agreement = np.any((np.linalg.norm(prior_xy - target, axis=-1) <= 1.5) & valid_modes, axis=-1)
                reliable = correct_id & agreement
                accepted = diagnostics['reliability'][0, qi].cpu().numpy() >= 0.5
                if reliable.any():
                    row['correct_history_rejected'] = float((~accepted[reliable]).mean())
                wrong = candidate & (candidate_ids >= 0) & ~reliable
                if wrong.any():
                    row['wrong_history_accepted'] = float(accepted[wrong].mean())
        observations[key] = row
    return eligible, observations, current_matches, native_matches


@torch.no_grad()
def run(cfg, weights, dataset, indices, intervention, motion_output_dir=None, *, mode_alignment='learned',
        load_batch):
    model = build_detector(cfg.model)
    model.load_state_dict(weights, strict=True)
    wrap_fp16_model(model)
    model = model.cuda().eval()
    head = model.head
    native_perturbation = intervention and intervention[0] in ('native', 'native_identity')
    if mode_alignment != 'learned':
        if head.variant != 'D':
            raise ValueError('BCMD mode alignment controls require variant D.')
        head.belief_decoder.mode_alignment = mode_alignment
    if head.variant != 'A':
        head.capture_belief = True
        head.belief_intervention = None if native_perturbation else intervention
    if native_perturbation:
        bank = head.det_head.instance_bank
        get_instance = bank.get

        def perturb(*args, **kwargs):
            if intervention[0] == 'native' and bank.cached_anchor is not None:
                bank.cached_anchor = bank.cached_anchor.clone()
                bank.cached_anchor[..., 0] += intervention[1]
            if intervention[0] == 'native_identity' and bank.instance_id is not None:
                identities = bank.instance_id.clone()
                for row in identities:
                    active = row >= 0
                    row[active] = row[active].roll(1)
                bank.instance_id = identities
            return get_instance(*args, **kwargs)

        bank.get = perturb

    eligible, observations = {}, {}
    history_matches, decoded = {}, []
    previous_native_matches, previous_frame = {}, None
    times = []
    for index in indices:
        batch = scatter(load_batch(index), [0])[0]
        image = batch.pop('img')
        torch.cuda.synchronize()
        start = time.monotonic()
        features = model.extract_feat(image)
        outputs = head(features, batch)
        det, _, motion, _ = outputs
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        frame = dataset.data_infos[index]
        if previous_frame is None or frame['scene_token'] != previous_frame['scene_token'] or not (
            0 < frame['timestamp'] - previous_frame['timestamp'] <= 1_000_000
        ):
            previous_native_matches = {}
        truth, pred, current, previous_native_matches = frame_results(
            dataset, index, det, motion, getattr(head, 'belief_diagnostics', None), history_matches,
            previous_native_matches,
        )
        previous_frame = frame
        eligible.update(truth)
        observations.update(pred)
        if head.variant != 'A':
            frame = head.belief_memory.last_frame_index
            history_matches[frame] = current
            history_matches.pop(frame - head.belief_memory._history.maxlen, None)
        if motion_output_dir:
            decoded.extend({'img_bbox': result} for result in head.post_process(outputs, batch))
    official_motion = {}
    if motion_output_dir:
        motion_output_dir.mkdir(parents=True, exist_ok=True)
        results_file = dataset.format_motion_results(
            decoded, jsonfile_prefix=str(motion_output_dir), thresh=cfg.eval_mode.motion_threshhold,
        )
        official_motion = {key: float(value) if math.isfinite(value) else None for key, value in
                           dataset._evaluate_single_motion(results_file, str(motion_output_dir)).items()}
    return eligible, observations, times, official_motion


def summary(truth, rows, common):
    keys = ('ade', 'fde', 'miss_2m', 'position_error', 'history_mass', 'null_probability', 'candidate_count',
            'reliability', 'feedback_shift', 'feedback_position_error_before', 'feedback_position_error_after',
            'marginal_nll', 'mode_brier', 'mode_entropy', 'mean_variance_m2', 'top_mode_coverage95',
            'candidate_recalled', 'association_correct', 'correct_history_rejected', 'wrong_history_accepted',
            'native_identity_correct', 'native_wrong_identity_reused')
    result = dict(eligible=len(truth), matched=len(rows), unmatched=len(truth) - len(rows),
                  matched_common=len(common), coverage=len(rows) / len(truth) if truth else None)
    for group, selection in (('matched', rows), ('common', common)):
        for key in keys:
            values = [rows[row][key] for row in sorted(selection) if key in rows[row]]
            if values:
                result[f'{group}_{key}'] = float(np.mean(values))
                if key in ('history_mass', 'reliability', 'mean_variance_m2'):
                    result[f'{group}_{key}_p10'] = float(np.quantile(values, 0.1))
                    result[f'{group}_{key}_p90'] = float(np.quantile(values, 0.9))
                if key in ('candidate_recalled', 'association_correct', 'correct_history_rejected',
                           'wrong_history_accepted', 'native_identity_correct', 'native_wrong_identity_reused'):
                    result[f'{group}_{key}_n'] = len(values)
        calibrated = [rows[row] for row in selection if 'mode_confidence' in rows[row]]
        if calibrated:
            confidence = np.array([row['mode_confidence'] for row in calibrated])
            correct = np.array([row['mode_correct'] for row in calibrated])
            bins = (confidence * 10).astype(int).clip(0, 9)
            result[f'{group}_mode_ece'] = float(sum(
                abs((confidence - correct)[bins == bin_index].sum()) for bin_index in range(10)
            ) / len(calibrated))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', action='append', nargs=4, metavar=('LABEL', 'CONFIG', 'CHECKPOINT', 'INTERVENTION'),
                        required=True, help='Use none or KIND:SIZE for an intervention.')
    parser.add_argument('--frames-per-scene', type=int, default=12)
    parser.add_argument('--dataset-root')
    parser.add_argument('--ann-file')
    parser.add_argument('--version')
    parser.add_argument('--trusted-checkpoint', action='append', nargs=2, default=[], metavar=('PATH', 'SHA256'))
    parser.add_argument('--official-epa-condition', action='append', default=[], metavar='LABEL',
                        help='Run the unchanged motion evaluator for an entire selected split.')
    parser.add_argument('--mode-alignment', action='append', nargs=2, default=[], metavar=('LABEL', 'METHOD'),
                        help='Override D alignment for a condition: learned, fixed_index or geometry.')
    parser.add_argument('--strata', action='store_true', help='Report annotation-defined S1 difficulty groups.')
    parser.add_argument('--reuse-preprocessed-frames', action='store_true',
                        help='Reuse CPU inputs for repeated conditions on at most 160 selected frames.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    mode_alignments = dict(args.mode_alignment)
    labels = {condition[0] for condition in args.condition}
    if any(label not in labels or method not in MODE_ALIGNMENTS for label, method in mode_alignments.items()):
        parser.error('Mode alignment must specify a condition label and learned, fixed_index or geometry.')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    reference = Config.fromfile(args.condition[0][1])
    reference.data.test.pop('samples_per_gpu', None)
    for key in ('dataset_root', 'ann_file', 'version'):
        value = getattr(args, key)
        if value is not None:
            reference.data.test['data_root' if key == 'dataset_root' else key] = value
    dataset = build_dataset(reference.data.test)
    selected = {}
    for index, row in enumerate(dataset.data_infos):
        indices = selected.setdefault(row['scene_token'], [])
        if len(indices) < args.frames_per_scene:
            indices.append(index)
    indices = sorted(index for scene in selected.values() for index in scene)
    cache_size = len(indices) if args.reuse_preprocessed_frames and len(indices) <= 160 else 0

    @lru_cache(maxsize=cache_size)
    def load_batch(index):
        return collate([dataset[index]], samples_per_gpu=1)

    sample_tokens = [dataset.data_infos[index]['token'] for index in indices]
    if args.official_epa_condition and len(indices) != len(dataset):
        parser.error('Official EPA requires every frame in the split.')
    strata, strata_keys = None, {}
    if args.strata:
        if dataset.version != 'v1.0-trainval':
            parser.error('Difficulty strata require v1.0-trainval metadata.')
        strata = build_strata(dataset.data_root, dataset.ann_file, use_valid_flag=dataset.use_valid_flag,
                              classes=dataset.CLASSES, sample_tokens=sample_tokens)
        strata_keys = {name: {f'{token}:{target}' for token, targets in group['forecast_members'].items()
                              for target in targets} for name, group in strata['groups'].items()}
    conditions = {}
    trusted = dict(args.trusted_checkpoint)
    previous_path = None
    for label, config, path, perturbation in args.condition:
        intervention = None
        if perturbation != 'none':
            name, size = perturbation.split(':')
            intervention = (name, float(size))
        if path != previous_path:
            weights = load_checkpoint_file(path, trusted.get(path))[1]
            previous_path = path
        epa_dir = None
        if label in args.official_epa_condition:
            epa_dir = args.out / 'epa' / label.replace('/', '_')
        predictions = run(Config.fromfile(config), weights, dataset, indices, intervention, epa_dir,
                          mode_alignment=mode_alignments.get(label, 'learned'), load_batch=load_batch)
        conditions[label] = predictions
        print(f'{label}: {len(predictions[1])} matched targets on {len(indices)} frames', flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    payload = dict(scope='DEVELOPMENT_SUBSET_RESULTS', conditions=args.condition,
                   mode_alignments=mode_alignments, sample_tokens=sample_tokens, results={})
    if strata is not None:
        (args.out / 'strata.json').write_text(json.dumps(strata, indent=2) + '\n')
        payload['strata_manifest'] = 'strata.json'
    classes = {'car': dataset.CLASSES.index('car'), 'pedestrian': dataset.CLASSES.index('pedestrian')}
    for label, (eligible, rows, times, official_motion) in conditions.items():
        # Pair each intervention with its own unperturbed model. Compare clean
        # variants to clean A when available, otherwise use the clean run itself.
        reference_label = label.rpartition('/')[0] or 'A'
        paired = conditions.get(reference_label, conditions[label])[1]
        truth_groups = {'all': set(eligible)}
        truth_groups.update({name: {key for key, cls in eligible.items() if cls == label_id}
                             for name, label_id in classes.items()})
        truth_groups.update({name: subset & eligible.keys() for name, subset in strata_keys.items()})
        for name, truth in truth_groups.items():
            matching = {key: value for key, value in rows.items() if key in truth}
            common = set(matching) & set(paired)
            result = summary(truth, matching, common)
            paired_result = summary(truth, paired, common)
            result.update({'paired_' + key: value for key, value in paired_result.items() if key.startswith('common_')})
            if name in classes and official_motion:
                result.update({f'official_{key[len(name) + 1:]}': value for key, value in official_motion.items()
                               if key.startswith(name + '_')})
            result['latency_median_ms_after_two_frames'] = 1e3 * float(np.median(times[2:] or times))
            payload['results'][label + '/' + name] = result

    (args.out / 'mechanism_results.json').write_text(json.dumps(payload, indent=2) + '\n')
    fields = sorted({key for row in payload['results'].values() for key in row})
    with (args.out / 'mechanism_results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['condition_class', *fields], lineterminator='\n')
        writer.writeheader()
        for key, row in payload['results'].items():
            writer.writerow(dict(condition_class=key, **row))


if __name__ == '__main__':
    main()
