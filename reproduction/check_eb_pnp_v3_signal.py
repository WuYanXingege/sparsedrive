"""Check a trained candidate on the first eight frames of two fixed S1 train scenes."""

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import wrap_fp16_model
from mmdet.apis import set_random_seed
from mmdet.datasets import build_dataset
from mmdet.models import build_detector

import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.models.belief.ctuf_targets import fixed_utility, local_refinements
from reproduction.checkpoints import load_strict_model, sha256
from reproduction.eb_pnp_v2_stats import write_json


@torch.no_grad()
def verify(cfg, checkpoint):
    set_random_seed(0, deterministic=True)
    dataset = build_dataset(cfg.data.train)
    model = build_detector(cfg.model)
    digest = sha256(checkpoint)
    load_strict_model(model, checkpoint, digest)
    wrap_fp16_model(model)
    model.cuda().eval()
    head = model.head
    head.capture_belief = True
    scenes = list(dict.fromkeys(row['scene_token'] for row in dataset.data_infos))[:2]
    summary = {}
    det = head.det_head
    bank = det.instance_bank
    for scene in scenes:
        counts = Counter()
        samples = []
        augmentation = dataset.get_augmentation()
        indices = [i for i, row in enumerate(dataset.data_infos) if row['scene_token'] == scene][:8]
        for index in indices:
            batch = scatter(collate([dataset[dict(idx=index, aug_config=deepcopy(augmentation))]],
                                    samples_per_gpu=1), [0])[0]
            samples.append(dataset.data_infos[index]['token'])
            inputs = {k:v for k,v in batch.items() if not k.startswith('gt_') or k == 'gt_ego_fut_cmd'}
            inputs['img_metas'] = [{k:v for k,v in meta.items() if k != 'instance_id'} for meta in batch['img_metas']]
            with ExitStack() as stack:
                cache = stack.enter_context(patch.object(bank, 'cache', wraps=bank.cache))
                ids = stack.enter_context(patch.object(bank, 'get_instance_id', wraps=bank.get_instance_id))
                memory = stack.enter_context(patch.object(head.belief_memory, 'update', wraps=head.belief_memory.update))
                backbone = stack.enter_context(patch.object(model.img_backbone, 'forward', wraps=model.img_backbone.forward))
                model(**inputs)
                normal = (cache.call_count, ids.call_count, memory.call_count, backbone.call_count)
                if normal != (1, 1, 1, 1):
                    raise RuntimeError(f'Expected one native commit, ID call, memory update and backbone, got {normal}')
                diag = head.belief_diagnostics
                eligible = diag['valid'].any(dim=(-1, -2))
                if not eligible.any():
                    counts['no_history_frames'] += 1
                    continue
                args = [diag[k] for k in ('pre_feedback_feature', 'pre_feedback_anchor', 'candidate_feature',
                                          'candidate_anchor', 'ctuf_time_interval')]
                pair = local_refinements(det, *args)
                labels = fixed_utility(det, pair, batch)
                repeat = fixed_utility(det, local_refinements(det, *args), batch)
                for key in ('gt_index', 'valid', 'utility_target'):
                    torch.testing.assert_close(labels[key], repeat[key], rtol=0, atol=0)
                neutral = fixed_utility(det, (pair[0], pair[0]), batch)
                assert torch.count_nonzero(neutral['utility_target'][neutral['valid']]) == 0
                assert normal == (cache.call_count, ids.call_count, memory.call_count, backbone.call_count)
                valid = eligible & labels['valid']
                utility = labels['utility_target'][valid]
                assert torch.isfinite(utility).all()
                counts['with_history_frames'] += 1
                counts['valid'] += utility.numel()
                counts['positive'] += int((utility > 1e-5).sum())
                counts['negative'] += int((utility < -1e-5).sum())
                counts['matched_foreground'] += int((labels['positive'] & valid).sum())
                counts['classification_background'] += int((~labels['positive'] & valid).sum())
                counts['feature_changed'] += int((args[2] != args[0]).any(-1)[valid].sum())
                counts['anchor_changed'] += int((args[3] != args[1]).any(-1)[valid].sum())
        counts['near_zero'] = counts['valid'] - counts['positive'] - counts['negative']
        summary[scene] = dict(samples=samples, counts=dict(counts))
    passed = len(scenes) == 2 and all(all(item['counts'].get(k, 0) > 0 for k in
                  ('positive', 'negative', 'feature_changed', 'matched_foreground', 'classification_background'))
                  and (item['counts']['positive'] + item['counts']['negative']) >= 0.01 * item['counts']['valid']
                  for item in summary.values())
    return dict(passed=passed, checkpoint=str(checkpoint), checkpoint_sha256=digest,
                student_input='detection GT and future labels removed; native route command retained',
                teacher_repeated_bitwise=True, zero_residual_control_exact=True,
                side_effects='one instance bank commit, track-ID call, MPBM write and backbone per frame',
                threshold_raw_units=1e-5, scenes=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/eb_pnp_v3/g_long.py')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(Config.fromfile(args.config), args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result, indent=2), flush=True)
    if not result['passed']:
        raise SystemExit('Training-only probe did not establish two-sided real utility in both scenes.')
