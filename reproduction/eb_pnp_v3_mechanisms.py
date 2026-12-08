"""Measure CTUF local detection utility and recursive S1 effects on the fixed V1 cohort."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector

from projects.mmdet3d_plugin.models.belief.ctuf_targets import fixed_targets, fixed_utility, local_refinement
from projects.mmdet3d_plugin.models.belief.orbu_interventions import masks, observation_view
from reproduction.checkpoints import load_checkpoint_file
from reproduction.eb_pnp_mechanisms import match
from reproduction.eb_pnp_v2_mechanisms import (ERRORS, OBSERVATIONS, capture, decode_candidates,
                                               fixed_conditions, paired_feedback, summarize)
from reproduction.eb_pnp_v2_stats import scene_interval, write_csv, write_json
from reproduction.eb_pnp_v3_calibration import NEUTRAL, UtilitySamples, calibration_rows, paired_utility


def cpu(x):
    return x.detach().cpu().numpy()


def gt_for_teacher(ann, class_ranges, device):
    labels = np.asarray(ann['gt_labels_3d'], dtype=np.int64)
    boxes = ann['gt_bboxes_3d']
    mask = (labels >= 0) & (labels < len(class_ranges))
    mask[mask] &= np.linalg.norm(boxes[mask, :2], axis=1) <= class_ranges[labels[mask]]
    indices = np.flatnonzero(mask)
    return dict(gt_labels_3d=[torch.as_tensor(labels[indices], device=device, dtype=torch.long)],
                gt_bboxes_3d=[torch.as_tensor(boxes[indices], device=device, dtype=torch.float32)]), indices


def source_identities(prior, history, scene):
    if prior is None:
        return []
    frames, queries = cpu(prior['frame_index'][0]), cpu(prior['query_indices'][0])
    result = []
    for frame, query in zip(frames, queries):
        origin, token, ids = history.get(int(frame), (None, None, {}))
        identity = ids.get(int(query))
        result.append((token, identity) if origin == scene and identity is not None else None)
    return result


def tag_history(state, qids, annotation_ids, annotation, prior, history, scene):
    # The label refers to the dominant ungated history. The utility concerns the entire proposal.
    correct = np.full(len(qids), -1, dtype=np.int8)
    signatures = [None] * len(qids)
    assigned = np.flatnonzero(annotation_ids >= 0)
    if not len(assigned):
        return correct, signatures
    sources = source_identities(prior, history, scene)
    subset = torch.as_tensor(qids[assigned], device=state['indices'].device)
    indices = cpu(state['indices'][0].index_select(0, subset))
    modes = cpu(state['valid'][0].index_select(0, subset))
    mass = cpu(state['weights'][0].index_select(0, subset).float().sum(-1))
    position = cpu(state['prior_position'][0].index_select(0, subset).float())
    for j, dest in enumerate(assigned):
        gt = annotation_ids[dest]
        valid_slots = np.flatnonzero(modes[j].any(-1))
        if not len(valid_slots):
            continue
        identities = [sources[indices[j, slot]] for slot in valid_slots]
        if all(key is not None for key in identities):
            signatures[dest] = tuple(sorted(identities))
        dominant = int(valid_slots[np.argmax(mass[j, valid_slots])])
        origin = sources[indices[j, dominant]]
        if origin is None or mass[j, dominant] <= 0:
            continue
        identity_ok = origin[1] == int(annotation['instance_inds'][gt])
        errors = np.linalg.norm(position[j, dominant] - annotation['gt_bboxes_3d'][gt, :2], axis=-1)
        correct[dest] = int(identity_ok and np.any(modes[j, dominant] & (errors <= 1.5)))
    return correct, signatures


def record_utility(head, samples, view, base, targets, ann, teacher_indices, history, scene, token, model):
    feature, anchor, prior, state, chosen_q, chosen_a, dt = view
    proposal_q, proposal_a = state['candidate_feature'], state['candidate_anchor']
    raw = local_refinement(head.det_head, proposal_q, proposal_a, dt)
    proposal = fixed_utility(head.det_head, (base, raw), targets=targets)
    if model == 'F':
        realized = proposal
    else:
        selected = local_refinement(head.det_head, chosen_q, chosen_a, dt)
        realized = fixed_utility(head.det_head, (base, selected), targets=targets)
    supervised = proposal['valid'][0] & realized['valid'][0]
    history_valid = state['historical_candidate_valid'][0].any(-1)
    idx = (supervised & history_valid).nonzero().flatten()
    qids = cpu(idx)
    gt_idx = cpu(proposal['gt_index'][0, idx])
    positive = gt_idx >= 0
    ids = np.full(len(qids), -1, dtype=np.int64)
    ids[positive] = teacher_indices[gt_idx[positive]]
    correct, signatures = tag_history(state, qids, ids, ann, prior, history, scene)
    selected_control = state['utility_control'].reshape_as(proposal['utility_target'])
    cols = dict(proposal=cpu(proposal['utility_target'][0, idx]), realized=cpu(realized['utility_target'][0, idx]),
                prediction=(cpu(state['utility_prediction'].reshape_as(selected_control)[0, idx]) if model == 'G'
                            else np.full(len(qids), np.nan)), control=cpu(selected_control[0, idx]),
                mass=cpu(state['effective_weights'][0, idx].float().sum((-1, -2))), positive=positive, correct=correct,
                candidates=cpu(state['historical_candidate_valid'][0, idx].sum(-1)),
                feature_residual=cpu((proposal_q[0, idx].float() - feature[0, idx].float()).norm(dim=-1)),
                center_residual_m=cpu((proposal_a[0, idx, :2].float() - anchor[0, idx, :2].float()).norm(dim=-1)))
    if any(not np.isfinite(value).all() for key, value in cols.items() if key != 'prediction'):
        raise FloatingPointError(f'Invalid local utility diagnostic on {token}')
    samples.add(cols, ids, signatures, scene, token, int(supervised.sum()))


def forecast_errors(detection, motion, annotation, future, ground, token, scene):
    scores, labels = detection['classification'][-1][0].float().sigmoid().max(-1)
    centers = cpu(detection['prediction'][-1][0, :, :2].float())
    predictions = cpu(motion['prediction'][-1][0].float()).cumsum(axis=-2)
    matches = match(centers, cpu(labels), cpu(scores), annotation)
    targets, rows = [], {}
    for q, gt, center_error in matches:
        if future[gt]:
            error = np.linalg.norm(predictions[q] + centers[q] - ground[gt][None], axis=-1)
            rows[token, gt] = dict(scene=scene, min_ade_m=float(error.mean(-1).min()),
                                   min_fde_m=float(error[:, -1].min()), center_error_m=center_error)
            targets.append((q, gt))
    return matches, targets, rows


def capture_views(head, cache, fixed):
    def observe(feature, anchor, logits, feature_maps, metas, prior, actual, continuity):
        dt = actual['ctuf_time_interval']
        views = [('recursive', prior, dict(actual))]
        if fixed:
            for name in fixed_conditions():
                if name == 'clean':
                    continue
                read, geo, visual = observation_view(prior, *OBSERVATIONS[name])
                cand_q, cand_a, state = head.belief_update(
                    feature, anchor, logits, feature_maps, metas, read, fixed_indices=actual['indices'],
                    continuity_ids=continuity, **masks(anchor, geo, visual))
                state['candidate_feature'], state['candidate_anchor'] = cand_q, cand_a
                views.append((name, read, state))
        for name, read, state in views:
            q, a = head.ctuf_feedback(feature, anchor, state['candidate_feature'], state['candidate_anchor'], state)
            cache[name] = feature, anchor, read, state, q, a, dt
    return observe


@torch.no_grad()
def replay(cfg, weights, frames, load_batch, condition, name, class_ranges):
    model = build_detector(cfg.model)
    model.load_state_dict(weights, strict=True)
    wrap_fp16_model(model)
    head = model.cuda().eval().head
    head.belief_intervention = OBSERVATIONS[condition]
    captured, history = {}, {}
    fixed = condition == 'clean'
    head.belief_observer = capture_views(head, captured, fixed)
    by_view = {kind: ({}, {}, UtilitySamples()) for kind in ('recursive', *(fixed_conditions()[1:] if fixed else ()))}
    for index, row, annotation, future, ground in frames:
        captured.clear()
        batch = scatter(load_batch(index), [0])[0]
        feature_maps = model.extract_feat(batch.pop('img'))
        detection, _, motion, _ = head(feature_maps, batch)
        token, scene = row['token'], row['scene_token']
        matches, targets, errors = forecast_errors(detection, motion, annotation, future, ground, token, scene)
        feature, anchor, _, _, _, _, dt = captured['recursive']
        base = local_refinement(head.det_head, feature, anchor, dt)
        data, teacher_indices = gt_for_teacher(annotation, class_ranges, feature.device)
        teacher_targets = fixed_targets(head.det_head, base, data)
        for kind, view in captured.items():
            all_rows, candidates, utility = by_view[kind]
            feature, anchor, prior, state, q, a, _ = view
            proposal = capture(state, prior, anchor, a, feature, q)
            proposal['weights'] = state['effective_weights']
            proposal['feedback_control'] = state['utility_control'].reshape(*state['indices'].shape[:2], 1).expand_as(state['indices'])
            rows = errors if kind == 'recursive' else {key: dict(scene=scene) for key in errors}
            candidates.update(decode_candidates(proposal, targets, rows, annotation, history, token, scene))
            all_rows.update(rows)
            record_utility(head, utility, view, base, teacher_targets, annotation, teacher_indices, history, scene, token, name)
        index_in_memory = head.belief_memory.last_frame_index
        history[index_in_memory] = scene, token, {q: int(annotation['instance_inds'][gt]) for q, gt, _ in matches}
        for old in [old for old in history if old < index_in_memory - 1]:
            history.pop(old)
    return by_view


def paired_report(evaluations):
    result = {}
    for (mode, condition), (first, second) in evaluations.items():
        a, ac, au = first
        b, bc, bu = second
        common = sorted(a.keys() & b.keys())
        common_candidates = set(ac) & set(bc)
        same_labels = {key for key in common_candidates if ac[key]['correct'] == bc[key]['correct']}
        row = dict(common_gt=len(common), common_known_candidates=len(common_candidates),
                   common_same_label_candidates=len(same_labels),
                   effective_feedback_G_minus_F=paired_feedback(ac, bc, same_labels),
                   fixed_assignment_utility_G_minus_F=paired_utility(au, bu))
        if mode == 'recursive':
            row['GT_errors_G_minus_F'] = {field: scene_interval((a[k]['scene'], b[k][field] - a[k][field]) for k in common)
                                          for field in ERRORS}
            if condition != 'clean':
                f0, g0 = (item[0] for item in evaluations['recursive', 'clean'])
                keys = sorted(a.keys() & b.keys() & f0.keys() & g0.keys())
                row['degradation_G_minus_F'] = {field: scene_interval((a[k]['scene'],
                    (b[k][field] - g0[k][field]) - (a[k][field] - f0[k][field])) for k in keys) for field in ERRORS}
        result[f'{mode}/{condition}'] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--cohort', type=Path, default=Path('docs/research/eb_pnp_v1/mechanism_results_s1.json'))
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cohort = json.loads(args.cohort.read_text())['sample_tokens']
    configs = {name: Config.fromfile(f'projects/configs/eb_pnp_v3/{name.lower()}_long.py') for name in ('F', 'G')}
    test = configs['F'].data.test.copy()
    test.pop('samples_per_gpu', None)
    dataset = build_dataset(test)
    pipeline = configs['F'].data.train.pipeline
    ranges = np.asarray(next(transform['class_dist_thred'] for transform in pipeline if transform['type'] == 'CircleObjectRangeFilter'))
    if len(ranges) != len(dataset.CLASSES):
        raise ValueError('Class range filter and validation categories disagree')
    frames = []
    for idx, row in enumerate(dataset.data_infos):
        if row['token'] in cohort:
            ann = dataset.get_ann_info(idx)
            future = ann['gt_agent_fut_masks'].astype(bool).all(-1)
            ground = ann['gt_agent_fut_trajs'].cumsum(axis=-2) + ann['gt_bboxes_3d'][:, None, :2]
            frames.append((idx, row, ann, future, ground))
    if [row['token'] for _, row, _, _, _ in frames] != cohort:
        raise ValueError('Replayed tokens must exactly match the fixed S1 cohort order')
    eligible = sum(int(future.sum()) for _, _, _, future, _ in frames)

    @lru_cache(maxsize=len(frames))
    def load_batch(index):
        return collate([dataset[index]], samples_per_gpu=1)

    mechanism, calibration, comparisons, checkpoints = [], [], {}, {}
    for model, cfg in configs.items():
        run = args.study / f'{model.lower()}_long'
        source = json.loads((run/'inference/subset_provenance.json').read_text())
        if source['seed'] != args.seed or (source['sample_count'], source['scene_count']) != (765, 19):
            raise ValueError(f'Wrong seed or validation provenance for {run}')
        checkpoints[model] = source['checkpoint_sha256']
        weights = load_checkpoint_file(run/'iter_4608.pth', checkpoints[model])[1]
        for condition in OBSERVATIONS:
            views = replay(cfg, weights, frames, load_batch, condition, model, ranges)
            if condition == 'clean':
                views['clean'] = views['recursive']
            for kind, (targets, candidates, samples) in views.items():
                mode = 'recursive' if kind == 'recursive' else 'fixed_candidates'
                cond = condition if kind == 'recursive' else kind
                mechanism.append(dict(seed=args.seed, **summarize(eligible, targets, candidates, cond, model, mode)))
                calibration.extend(calibration_rows(samples, model, mode, cond, args.seed, cfg.model.head.belief_config.ctuf_scale))
                comparisons.setdefault((mode, cond), []).append((targets, candidates, samples.foreground))
            print(f'{model}/{condition} complete, {len(views["recursive"][0])} forecast matches', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/'utility_calibration_results.csv', calibration)
    write_csv(args.out/'mechanism_results.csv', mechanism)
    write_json(args.out/'mechanism_pairs.json', dict(
        scope='DEVELOPMENT_SUBSET_RESULTS', seed=args.seed, sample_tokens=cohort, checkpoint_hashes=checkpoints,
        conditions=OBSERVATIONS, utility_neutral_epsilon=NEUTRAL, use_threshold='query control > 0.5; also report mean continuous control',
        comparison=paired_report(comparisons), bootstrap='2000 paired scene-cluster draws, pooled target-weighted differences',
        local_utility='Native final detection refinement loss numerator at zero feedback minus that at full proposal or selected action, single no-feedback assignment per view family. Eligible ordinary queries have supervision and one valid history candidate; negatives receive focal classification supervision.',
        correctness_by_utility='History correctness for an assigned query describes its largest raw-mass candidate with known prior GT (same GT and at least one valid prior mode within 1.5m). U labels the full query-level proposal. Unknown and unassigned background are separate cohorts.',
        common_candidate_sets='Matched no-feedback GT, identical complete multiset of (source token, source GT identity) for all valid candidates across F/G; discard sets containing unknown identities. Fixed replay also locks clean candidate indices and the clean no-feedback assignment within each model.',
        forecast_matching='Predicted class, score >= 0.2, one-to-one <= 2m, complete 12-step future GT. Fixed mask views replay the last local head while holding the clean query/past cache fixed; downstream trajectory errors are reported on recursive rollouts only.',
    ))


if __name__ == '__main__':
    main()
