"""Paired, class-specific forecast errors on decoded S1 predictions."""

from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
from mmdet.datasets import build_dataset

from reproduction.check_eb_pnp_low_confidence import observations
from reproduction.eb_pnp_v2_stats import scene_interval


CLASSES = ('car', 'pedestrian')
ERRORS = ('min_ade_m', 'min_fde_m')


def eligible_targets(dataset, selection):
    scenes = {row['token']: row['scene_token'] for row in dataset.data_infos}
    expected = {sample: scene['token'] for scene in selection['scenes'] for sample in scene['sample_tokens']}
    if scenes != expected or len(dataset) != len(expected):
        raise ValueError('Dataset frames or scene memberships differ from the selected S1 split')
    by_class = defaultdict(set)
    count = 0
    for idx, row in enumerate(dataset.data_infos):
        ann = dataset.get_ann_info(idx)
        valid = ann['gt_agent_fut_masks'].astype(bool)
        if valid.ndim != 2 or valid.shape[1] != 12:
            raise ValueError(f"Invalid forecast horizon in sample {row['token']}")
        for gt in np.flatnonzero(valid.all(axis=1)):
            count += 1
            label = ann['gt_labels_3d'][gt]
            if label >= 0:
                by_class[dataset.CLASSES[label]].add((row['token'], int(gt)))
    return scenes, by_class, count


def compare(predictions, eligible, scenes, treatment, reference):
    result = {}
    for cls in CLASSES:
        keys = eligible[cls]
        a, b = predictions[treatment], predictions[reference]
        ka, kb = keys.intersection(a), keys.intersection(b)
        common = sorted(ka.intersection(kb))
        result[cls] = dict(
            eligible=len(keys),
            matched={treatment: len(ka), reference: len(kb)},
            common=len(common),
            common_over_eligible=len(common) / len(keys) if keys else None,
            common_over_union_matched=len(common) / len(ka | kb) if ka or kb else None,
            common_frames=len({sample for sample, _ in common}),
            common_scenes=len({scenes[sample] for sample, _ in common}),
            common_means={model: {metric: float(np.mean([values[k][metric] for k in common])) if common else None
                                  for metric in ERRORS} for model, values in ((treatment, a), (reference, b))},
            difference={metric: scene_interval((scenes[k[0]], a[k][metric] - b[k][metric]) for k in common)
                        for metric in ERRORS})
    return result


def paired_forecasts(test_config, selection, runs):
    dataset = build_dataset(test_config)
    scenes, eligible, count = eligible_targets(dataset, selection)
    order_digest = hashlib.sha256('\n'.join(scenes).encode()).hexdigest()
    report = dict(
        scope='DEVELOPMENT_SUBSET_RESULTS', frames=len(dataset), scenes=len(set(scenes.values())),
        matching='Per-frame Hungarian on decoded centers. Same detection class, score >=0.2, center distance <=2 m. GT requires all 12 valid future steps. This diagnostic uses the identical matched frame+GT row per pair.',
        error='minADE chooses the six-mode minimum of mean stepwise L2. minFDE chooses the minimum last-step L2. GT is accumulated once and translated by the current LiDAR center. Units are metres.',
        coverage='common_over_eligible divides by all complete-future GT observations of the class. common_over_union_matched divides by all that either member matched.',
        bootstrap='2000 within-seed paired scene-cluster draws (fixed bootstrap RNG seed 0), pooled target-weighted mean, percentile 95% interval. Only represented scenes contribute. No NDS or training-seed interval is inferred.',
        seeds={})
    for seed, models in runs.items():
        predictions = {}
        for name, run in models.items():
            if run['scored_sample_sequence_sha256'] != order_digest:
                raise ValueError(f'Ordered scored sample tokens differ from the GT dataset in {seed}/{name}')
            values, total, shape = observations(dataset, Path(run['predictions']['path']))
            if total != count or shape != [6, 12, 2]:
                raise ValueError(f'Invalid cohort or forecast shape for {seed}/{name}')
            predictions[name] = values
        report['seeds'][seed] = {f'J_bi-{r}': compare(predictions, eligible, scenes, 'J_bi', r)
                                  for r in ('J_uni', 'A')}
    return report
