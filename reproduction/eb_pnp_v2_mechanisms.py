"""Replay S1 history interventions and fixed-candidate observations."""

import argparse
from collections import defaultdict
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

from projects.mmdet3d_plugin.models.belief.orbu_interventions import masks, observation_view
from reproduction.checkpoints import load_checkpoint_file
from reproduction.eb_pnp_mechanisms import match
from reproduction.eb_pnp_v2_stats import scene_interval, write_csv, write_json


OBSERVATIONS = {
    'clean': None, 'conflict_0.5': ('conflict', 0.5), 'conflict_1.5': ('conflict', 1.5),
    'conflict_3': ('conflict', 3.0), 'conflict_6': ('conflict', 6.0), 'missing': ('missing', 0.0),
    'missing_conflict_6': ('missing_conflict', 6.0),
}
PAIRED_MASKS = [('clean', 'missing'), ('conflict_6', 'missing_conflict_6')]
ERRORS = ('min_ade_m', 'min_fde_m', 'center_error_m')


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def optional_mean(rows, field):
    return mean(row[field] for row in rows if field in row)


def capture(state, prior, anchor, refined, feature, refined_feature):
    result = dict(state, pre_feedback_anchor=anchor, feedback_anchor=refined,
                  feature_shift=torch.linalg.vector_norm((refined_feature - feature).float(), dim=-1))
    if prior is not None:
        result.update(source_valid=prior['valid'], source_frame_index=prior['frame_index'],
                      source_query_indices=prior['query_indices'])
    return result


def fixed_observer(head, views):
    def observe(feature, anchor, class_logits, feature_maps, metas, prior, state, continuity):
        for name in ('missing', 'conflict_6', 'missing_conflict_6'):
            perturbed, geo, visual = observation_view(prior, *OBSERVATIONS[name])
            kwargs = dict(fixed_indices=state['indices'])
            if head.orbu:
                kwargs.update(continuity_ids=continuity, **masks(anchor, geo, visual))
            elif not geo:
                kwargs['observation_valid'] = torch.zeros_like(anchor[..., 0], dtype=torch.bool)
            feature_out, anchor_out, result = head.belief_update(
                feature, anchor, class_logits, feature_maps, metas, perturbed, **kwargs,
            )
            views[name] = capture(result, perturbed, anchor, anchor_out, feature, feature_out)
    return observe


def decode_candidates(diagnostics, targets, rows, annotations, history, token, scene):
    if diagnostics is None or not targets:
        return {}

    def array(name, select=None):
        item = diagnostics[name][0]
        if select is not None:
            item = item.index_select(0, select)
        return item.cpu().numpy()

    qids = torch.tensor([q for q, _ in targets], device=diagnostics['indices'].device)
    chosen = array('indices', qids)
    valid = array('valid', qids)
    position = array('prior_position', qids)
    reliability = array('reliability', qids)
    control = array('feedback_control', qids) if 'feedback_control' in diagnostics else valid.any(-1).astype(float)
    association = array('association', qids)
    mass = array('weights', qids).sum(-1)
    feature_shift = array('feature_shift', qids)
    center_shift = np.linalg.norm(array('feedback_anchor', qids)[:, :2] - array('pre_feedback_anchor', qids)[:, :2], axis=1)
    geometry = array('geometry_evidence_available' if 'geometry_evidence_available' in diagnostics else 'geometry_valid', qids)
    visual = array('visual_valid', qids).any(-1)
    gt_ids = annotations['instance_inds']
    if 'source_valid' in diagnostics:
        source_valid = array('source_valid').any(-1)
        frames = array('source_frame_index')
        source_queries = array('source_query_indices')
        sources = []
        for frame, query in zip(frames, source_queries):
            scene_token, source_sample, assignments = history.get(int(frame), (None, None, {}))
            sources.append((source_sample, assignments.get(int(query), -1) if scene == scene_token else -1))
    else:
        source_valid = np.empty(0, dtype=bool)
        sources = []
    available = {identity for has_history, (_, identity) in zip(source_valid, sources) if has_history and identity >= 0}

    candidates = {}
    for item, (_, target) in enumerate(targets):
        identity = int(gt_ids[target])
        key = token, target
        selected = valid[item].any(-1)
        rows[key].update(history_mass=float(mass[item].sum()), null_probability=float(association[item, -1]),
                         feature_shift=float(feature_shift[item]), center_shift=float(center_shift[item]),
                         geometry_available=bool(geometry[item]), visual_available=bool(visual[item].any()),
                         valid_candidates=int(selected.sum()), source_available=identity in available)
        right = False
        for cand in np.flatnonzero(selected):
            prior_token, source_identity = sources[chosen[item, cand]]
            if source_identity < 0:
                continue
            same = source_identity == identity
            right = right or same
            error = np.linalg.norm(position[item, cand] - annotations['gt_bboxes_3d'][target, :2], axis=-1)
            correct = bool(same and np.any((error <= 1.5) & valid[item, cand]))
            cid = token, target, prior_token, source_identity
            candidates[cid] = dict(scene=scene, correct=correct, g=float(reliability[item, cand]),
                                   c=float(control[item, cand]), mass=float(mass[item, cand]))
        rows[key]['candidate_recalled'] = right
    return candidates


@torch.no_grad()
def run_condition(cfg, weights, frames, load_batch, intervention, *, fixed=False, control=None):
    model = build_detector(cfg.model)
    model.load_state_dict(weights, strict=True)
    wrap_fp16_model(model)
    model = model.cuda().eval()
    head = model.head
    head.capture_belief = True
    head.belief_intervention = intervention
    if control == 'no_risk':
        head.belief_update.use_feedback_risk = False
    elif control == 'no_visual':
        head.belief_update.use_visual_evidence = False
    views = {}
    if fixed:
        head.belief_observer = fixed_observer(head, views)
    history, errors, candidates = {}, {}, {}
    fixed_rows = {name: {} for name in fixed_conditions()} if fixed else {}
    fixed_candidates = {name: {} for name in fixed_rows}
    for index, row, annotations, future, ground in frames:
        views.clear()
        batch = scatter(load_batch(index), [0])[0]
        feature_maps = model.extract_feat(batch.pop('img'))
        detection, _, motion, _ = head(feature_maps, batch)
        scores, labels = detection['classification'][-1][0].float().sigmoid().max(-1)
        centers = detection['prediction'][-1][0, :, :2].float().cpu().numpy()
        predicted = motion['prediction'][-1][0].float().cpu().numpy().cumsum(axis=-2)
        matches = match(centers, labels.cpu().numpy(), scores.cpu().numpy(), annotations)
        token, scene = row['token'], row['scene_token']
        targets = []
        for query, target, center_error in matches:
            if future[target]:
                targets.append((query, target))
                error = np.linalg.norm(predicted[query] + centers[query] - ground[target][None], axis=-1)
                errors[token, target] = dict(scene=scene, min_ade_m=float(error.mean(-1).min()),
                                             min_fde_m=float(error[:, -1].min()), center_error_m=center_error)
        diagnostics = head.belief_diagnostics
        matched = decode_candidates(diagnostics, targets, errors, annotations, history, token, scene)
        candidates.update(matched)
        if fixed:
            fixed_rows['clean'].update({(token, gt): errors[token, gt] for _, gt in targets})
            fixed_candidates['clean'].update(matched)
            for name, state in views.items():
                target_rows = {(token, gt): dict(scene=scene) for _, gt in targets}
                fixed_candidates[name].update(decode_candidates(state, targets, target_rows, annotations, history, token, scene))
                fixed_rows[name].update(target_rows)
        index_in_memory = head.belief_memory.last_frame_index
        history[index_in_memory] = (scene, token, {q: int(annotations['instance_inds'][gt]) for q, gt, _ in matches})
        for old in [old for old in history if old < index_in_memory - 1]:
            history.pop(old)
    return (errors, candidates), {name: (fixed_rows[name], fixed_candidates[name]) for name in fixed_rows}


def fixed_conditions():
    return ('clean', 'missing', 'conflict_6', 'missing_conflict_6')


def calibration(targets, candidates):
    correct = [row for row in candidates.values() if row['correct']]
    wrong = [row for row in candidates.values() if not row['correct']]
    n_targets = len({key[:2] for key in candidates})
    probability = np.array([row['g'] for row in candidates.values()])
    label = np.array([row['correct'] for row in candidates.values()], dtype=float)
    ece = brier = nll = None
    if len(label):
        bins = np.clip((10 * probability).astype(int), 0, 9)
        ece = float(np.abs(np.bincount(bins, weights=probability - label, minlength=10)).sum() / len(label))
        brier = float(((probability - label) ** 2).mean())
        p = np.clip(probability, 1e-6, 1 - 1e-6)
        nll = float(-(label * np.log(p) + (1 - label) * np.log1p(-p)).mean())
    return dict(targets_with_labels=n_targets, valid_candidates=sum(row['valid_candidates'] for row in targets.values()),
                labeled_candidates=len(candidates), correct_candidates=len(correct), wrong_candidates=len(wrong),
                correct_acceptance=mean(row['g'] >= 0.5 for row in correct),
                wrong_acceptance=mean(row['g'] >= 0.5 for row in wrong),
                raw_reliability_correct=mean(row['g'] for row in correct), raw_reliability_wrong=mean(row['g'] for row in wrong),
                feedback_control_correct=mean(row['c'] for row in correct), feedback_control_wrong=mean(row['c'] for row in wrong),
                correct_mass_per_target=sum(row['mass'] for row in correct) / n_targets if n_targets else None,
                wrong_mass_per_target=sum(row['mass'] for row in wrong) / n_targets if n_targets else None,
                correct_mass_per_candidate=mean(row['mass'] for row in correct), wrong_mass_per_candidate=mean(row['mass'] for row in wrong),
                ECE=ece, Brier=brier, NLL=nll)


def summarize(eligible, targets, candidates, condition, model, mode):
    recall_scope = [row for row in targets.values() if row.get('source_available')]
    return dict(model=model, mode=mode, condition=condition, eligible_targets=eligible,
                matched_targets=len(targets), target_coverage=len(targets) / eligible,
                recall_eligible_targets=len(recall_scope), candidate_recall=optional_mean(recall_scope, 'candidate_recalled'),
                **{key: optional_mean(targets.values(), key) for key in (
                    *ERRORS, 'history_mass', 'null_probability', 'feature_shift', 'center_shift',
                    'geometry_available', 'visual_available')}, **calibration(targets, candidates))


def paired_errors(model_rows, condition):
    clean = model_rows['clean'][0]
    perturbed = model_rows[condition][0]
    keys = clean.keys() & perturbed.keys()
    return {field: scene_interval((clean[key]['scene'], perturbed[key][field] - clean[key][field]) for key in sorted(keys))
            for field in ERRORS}


def paired_feedback(first, second, keys):
    groups = defaultdict(list)
    for key in sorted(keys):
        a, b = first[key], second[key]
        if a['correct'] == b['correct']:
            groups['correct' if a['correct'] else 'wrong'].append((a, b))
    return {label: {field: scene_interval((a['scene'], b[field] - a[field]) for a, b in rows)
                    for field in ('g', 'c', 'mass')} for label, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--cohort', type=Path, default=Path('docs/research/eb_pnp_v1/mechanism_results_s1.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cohort = json.loads(args.cohort.read_text())['sample_tokens']
    configs = {name: Config.fromfile(f'projects/configs/eb_pnp_v2/{name.lower()}_long.py') for name in ('D1', 'D2')}
    test = configs['D1'].data.test.copy()
    test.pop('samples_per_gpu', None)
    dataset = build_dataset(test)
    frames = []
    for idx, row in enumerate(dataset.data_infos):
        if row['token'] in cohort:
            annotations = dataset.get_ann_info(idx)
            future = annotations['gt_agent_fut_masks'].astype(bool).all(-1)
            ground = annotations['gt_agent_fut_trajs'].cumsum(axis=-2) + annotations['gt_bboxes_3d'][:, None, :2]
            frames.append((idx, row, annotations, future, ground))
    if [row['token'] for _, row, _, _, _ in frames] != cohort:
        raise ValueError('V1 and V2 mechanism sample order differs')
    eligible = sum(int(future.sum()) for _, _, _, future, _ in frames)

    @lru_cache(maxsize=len(frames))
    def load_batch(index):
        return collate([dataset[index]], samples_per_gpu=1)

    rows, calibration_rows, evaluations, fixed_evaluations, hashes = [], [], {}, {}, {}
    for name, cfg in configs.items():
        source = args.study / f'{name.lower()}_long'
        provenance = json.loads((source / 'inference/subset_provenance.json').read_text())
        hashes[name] = provenance['checkpoint_sha256']
        weights = load_checkpoint_file(source / 'iter_4608.pth', hashes[name])[1]
        evaluations[name] = {}
        for condition, intervention in OBSERVATIONS.items():
            result, fixed = run_condition(cfg, weights, frames, load_batch, intervention, fixed=condition == 'clean')
            evaluations[name][condition] = result
            rate = summarize(eligible, *result, condition, name, 'recursive')
            rows.append({key: val for key, val in rate.items() if key not in ('ECE', 'Brier', 'NLL')})
            calibration_rows.append(rate)
            print(f'{name}/{condition}: {len(result[0])} matched targets', flush=True)
            if fixed:
                fixed_evaluations[name] = fixed
                for fixed_name, record in fixed.items():
                    calibration_rows.append(summarize(eligible, *record, fixed_name, name, 'fixed_candidates'))
        if name == 'D2':
            for control, conditions in (('no_risk', ('clean', 'missing_conflict_6')), ('no_visual', ('clean', 'conflict_6'))):
                label = f'D2-{control}'
                evaluations[label] = {}
                for condition in conditions:
                    result, _ = run_condition(cfg, weights, frames, load_batch, OBSERVATIONS[condition], control=control)
                    evaluations[label][condition] = result
                    rate = summarize(eligible, *result, condition, label, 'same_weights_control')
                    rows.append({key: val for key, val in rate.items() if key not in ('ECE', 'Brier', 'NLL')})
                    calibration_rows.append(rate)
                    print(f'{label}/{condition}: {len(result[0])} matched targets', flush=True)

    degradation = {name: {condition: paired_errors(values, condition)
                          for condition in values if condition != 'clean'} for name, values in evaluations.items()}
    shared = {}
    for condition in OBSERVATIONS:
        if condition == 'clean':
            continue
        d1, d2 = evaluations['D1'], evaluations['D2']
        a, ac, b, bc = d1[condition][0], d1['clean'][0], d2[condition][0], d2['clean'][0]
        keys = a.keys() & b.keys() & ac.keys() & bc.keys()
        shared[condition] = {field: scene_interval(
            (a[key]['scene'], (b[key][field] - bc[key][field]) - (a[key][field] - ac[key][field])) for key in sorted(keys)
        ) for field in ERRORS}

    mask_pairs = {}
    for clean, masked in PAIRED_MASKS:
        pair = {}
        all_sources = []
        for name, views in fixed_evaluations.items():
            first, second = views[clean][1], views[masked][1]
            all_sources.extend((first.keys(), second.keys()))
            keys = first.keys() & second.keys()
            pair[name] = dict(shared_candidates=len(keys), missing_minus_observed=paired_feedback(first, second, keys))
        common = set.intersection(*(set(keys) for keys in all_sources))
        pair['cross_model_shared_candidates'] = len(common)
        a0, a1 = (fixed_evaluations['D1'][name][1] for name in (clean, masked))
        b0, b1 = (fixed_evaluations['D2'][name][1] for name in (clean, masked))
        same_label = {key for key in common if a0[key]['correct'] == a1[key]['correct'] == b0[key]['correct'] == b1[key]['correct']}
        pair['cross_model_shared_candidates_with_same_label'] = len(same_label)
        pair['D2_minus_D1_same_targets_and_label'] = dict(
            observed=paired_feedback(a0, b0, same_label), missing=paired_feedback(a1, b1, same_label),
        )
        for name, views in fixed_evaluations.items():
            pair[name]['cross_model_cohort'] = paired_feedback(views[clean][1], views[masked][1], common)
        mask_pairs[f'{clean}_to_{masked}'] = pair

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'mechanism_results.csv', rows)
    write_csv(args.out / 'calibration_results.csv', calibration_rows)
    write_json(args.out / 'mechanism_pairs.json', dict(
        scope='DEVELOPMENT_SUBSET_RESULTS', checkpoint_hashes=hashes, sample_tokens=cohort, conditions=OBSERVATIONS,
        within_model_degradation=degradation, D2_minus_D1_degradation_same_targets=shared, fixed_mask_pairs=mask_pairs,
        matching='Raw query category, score >=0.2, one-to-one <=2 m, 12-step GT required for evaluated targets',
        candidate_labels='On matched current targets, known past GT identity and at least one prior mode within 1.5 m. Unknown past GT identities are never counted as negatives.',
        candidate_denominator='Counts are candidate-level with unique target/sample/GT and past sample/GT keys. Mass per target divides by the number of targets with any labeled candidate.',
        bootstrap='2000 paired scene-cluster draws, target-weighted pooled differences.',
    ))


if __name__ == '__main__':
    main()
