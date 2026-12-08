"""Check the CTUF local teacher against the native SparseDrive loss on CPU."""

import argparse
import json
from pathlib import Path

from mmcv import Config
from mmdet.models import build_head
import torch

import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.models.belief.ctuf_targets import fixed_targets, fixed_utility, local_refinements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.manual_seed(1731)
    det = build_head(Config.fromfile('projects/configs/eb_pnp_v2/d2_long.py').model.head.det_head)
    feat = torch.randn(1, 24, 256, requires_grad=True)
    anchor = torch.randn(1, 24, 11, requires_grad=True)
    dt = torch.tensor([0.5])
    gt = torch.tensor([[0., 0., 0., 4., 2., 2., 0.2, 0., 0.],
                       [1., 1., 0., 2., 1., 1., 0.8, 0., 0.]])
    data = {det.gt_cls_key: [torch.tensor([1, 2])], det.gt_reg_key: [gt]}
    unchanged = local_refinements(det, feat, anchor, feat, anchor, dt)
    zero = fixed_utility(det, unchanged, data)['utility_target']
    assert zero.count_nonzero() == 0

    old_indices = object()
    det.sampler.indices = old_indices
    old_modes = [module.training for module in det.modules()]
    pair = local_refinements(det, feat, anchor, feat + .15 * torch.randn_like(feat), anchor + .05, dt)
    targets = fixed_targets(det, pair[0], data)
    utility = fixed_utility(det, pair, targets=targets)
    assert det.sampler.indices is old_indices
    assert old_modes == [module.training for module in det.modules()]
    assert all(not value.requires_grad for value in utility.values())
    assert utility['valid'].all() and utility['positive'].sum() == len(gt)
    assert set(utility['gt_index'][utility['positive']].tolist()) == {0, 1}
    assert utility['utility_target'][~utility['positive']].abs().max() > 0
    assert utility['utility_target'][utility['positive']].abs().max() > 0

    reg, cls, quality = pair[0]
    native = det.loss(dict(classification=[cls], prediction=[reg], quality=[quality]), data)
    delta = abs(sum(float(loss) for loss in native.values()) -
                float(utility['loss0'].sum() / utility['positive'].sum()))
    assert delta < 1e-4, delta
    empty_data = {det.gt_cls_key: [torch.empty(0, dtype=torch.long)], det.gt_reg_key: [gt[:0]]}
    background = fixed_utility(det, pair, empty_data)
    assert background['valid'].all() and not background['positive'].any()
    result = dict(input='synthetic queries and annotated boxes; configured native final refinement and losses',
                  device='cpu', queries=feat.shape[1], positive=int(utility['positive'].sum()),
                  background=int((~utility['positive']).sum()), zero_residual_abs_utility=float(zero.abs().max()),
                  native_loss_aggregate_difference=delta, assignment_preserved=True, teacher_detached=True,
                  module_training_modes_restored=True, empty_gt_uses_background=True)
    output = json.dumps(result, indent=2) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output)
    print(output)


if __name__ == '__main__':
    main()
