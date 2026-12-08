"""Trace all-S1 matching and scene-paired forecast errors from scored predictions."""

import argparse
import json
from pathlib import Path

from mmdet.datasets import build_dataset

from reproduction.check_eb_pnp_low_confidence import METRICS, averages, observations, variant_source
from reproduction.eb_pnp_strata import build_strata
from reproduction.eb_pnp_v2_stats import scene_interval, write_json


def summarize(eligible, predictions, scenes):
    common = eligible.intersection(*(items.keys() for items in predictions.values()))
    return dict(
        eligible=len(eligible), common=len(common),
        models={name: dict(
            matched=len(items.keys() & eligible), coverage=len(items.keys() & eligible) / len(eligible) if eligible else None,
            matched_errors=averages([items[k] for k in sorted(items.keys() & eligible)]),
            common_errors=averages([items[k] for k in sorted(common)]),
        ) for name, items in predictions.items()},
        paired={f'{name}-A': paired(predictions[name], predictions['A'], common, scenes)
                for name in ('D1', 'D2')},
        D2_minus_D1=paired(predictions['D2'], predictions['D1'], common, scenes),
    )


def paired(all_items, baseline, cohort, scenes):
    return {key: scene_interval((scenes[sample], all_items[sample, gt][key] - baseline[sample, gt][key])
                                for sample, gt in sorted(cohort)) for key in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('docs/research/eb_pnp_v1/dataset_manifest.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.manifest.read_text())['S1']['splits']['val']
    sources, test_configs = {}, {}
    for model in ('A', 'D1', 'D2'):
        directory = args.study / f'{model.lower()}_long' / 'inference'
        test_configs[model], sources[model] = variant_source(directory, selection, model[0])
    if len({source['seed'] for source in sources.values()}) != 1 or any(
        config != test_configs['A'] for config in test_configs.values()
    ):
        raise ValueError('The three models need the same validation data configuration and seed')

    dataset = build_dataset(test_configs['A'])
    scenes = {row['token']: row['scene_token'] for row in dataset.data_infos}
    expected = {sample for scene in selection['scenes'] for sample in scene['sample_tokens']}
    if set(scenes) != expected or len(dataset) != selection['sample_count']:
        raise ValueError('S1 cohort and manifest differ')
    valid, categories = set(), {}
    for idx, row in enumerate(dataset.data_infos):
        annotations = dataset.get_ann_info(idx)
        for gt, complete in enumerate(annotations['gt_agent_fut_masks'].astype(bool).all(axis=-1)):
            if complete:
                key = row['token'], gt
                valid.add(key)
                categories[key] = annotations['gt_labels_3d'][gt]
    predictions = {}
    for model, source in sources.items():
        predictions[model], count, _ = observations(dataset, Path(source['predictions']))
        if count != len(valid):
            raise ValueError('Prediction and annotation cohort counts differ')

    splits = {'all': valid}
    for label in ('car', 'pedestrian'):
        label_id = dataset.CLASSES.index(label)
        splits[label] = {key for key in valid if categories[key] == label_id}
    strata = build_strata(dataset.data_root, dataset.ann_file, use_valid_flag=dataset.use_valid_flag, classes=dataset.CLASSES)
    for group in ('low_visibility', 'fast'):
        splits[group] = {(sample, idx) for sample, indices in strata['groups'][group]['forecast_members'].items() for idx in indices}
    results = {group: summarize(keys, predictions, scenes) for group, keys in splits.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(scope='DEVELOPMENT_SUBSET_RESULTS', samples=len(dataset), scenes=len(set(scenes.values())),
                              sources=sources, groups=results,
                              matching='Decoded scores >= 0.2, same class and <= 2 m, equal 12 valid future steps',
                              bootstrap='2000 paired scene-cluster draws, target-weighted pooled differences'))
    print(f'Wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
