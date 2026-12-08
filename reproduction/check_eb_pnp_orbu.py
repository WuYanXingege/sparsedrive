"""Exercise ORBU masks, calibrated mass and actual gradient paths."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from projects.mmdet3d_plugin.models.belief.belief_losses import BeliefSupervision
from projects.mmdet3d_plugin.models.belief.evidence_update import EvidenceUpdate, _gather
from projects.mmdet3d_plugin.models.belief.orbu import ORBU
from projects.mmdet3d_plugin.models.belief.orbu_interventions import observation_view, training_intervention
from reproduction.check_eb_pnp_evidence import fixture


def check_disturbed_labels(device):
    supervision = BeliefSupervision({'association': 0.05, 'rejection': 0.1})
    supervision.frames[0] = torch.tensor([[42, 42, 99, -1]], device=device)
    history = dict(frame_index=torch.zeros(1, 4, dtype=torch.long, device=device),
                   query_indices=torch.arange(4, device=device)[None],
                   valid=torch.ones(1, 4, 1, dtype=torch.bool, device=device))
    shape = (1, 1, 4, 1)
    state = dict(indices=torch.arange(4, device=device).view(1, 1, 4),
                 valid=torch.ones(shape, dtype=torch.bool, device=device),
                 association=torch.full((1, 1, 5), 0.2, device=device),
                 prior_position=torch.tensor([[[[[1., 0.]], [[2., 0.]], [[1., 0.]], [[0., 0.]]]]], device=device),
                 reliability_logits=torch.tensor([[[-4., 4., 4., 4.]]], device=device, requires_grad=True))
    state['reliability'] = state['reliability_logits'].sigmoid()
    losses = {}
    supervision.history_losses(losses, state, history, torch.tensor([[42]], device=device),
                               torch.zeros(1, 1, 2, device=device), supervise_belief=False)
    gradient = torch.autograd.grad(losses['loss_eb_rejection'], state['reliability_logits'])[0]
    assert losses['eb_rejection_targets'].item() == 3
    assert gradient.flatten()[0] < 0 and (gradient.flatten()[1:3] > 0).all() and gradient.flatten()[3] == 0
    return gradient.flatten().tolist()


def check(device):
    torch.manual_seed(17)
    inputs, prior = fixture(device)
    feature, anchor, logits, levels, metas = inputs
    torch.manual_seed(23)
    v1 = EvidenceUpdate(embed_dims=32, motion_dim=8)
    random_after_v1 = torch.rand(8)
    torch.manual_seed(23)
    model = ORBU(embed_dims=32, motion_dim=8)
    random_after_v2 = torch.rand(8)
    for name, data in v1.state_dict().items():
        torch.testing.assert_close(data, model.state_dict()[name], rtol=0, atol=0)
    assert torch.equal(random_after_v1, random_after_v2)
    model.to(device)

    unavailable = torch.zeros(feature.shape[:2], dtype=torch.bool, device=device)
    _, _, clean = model(*inputs, prior)
    _, _, missing = model(*inputs, prior, geometry_available=unavailable, visual_available=unavailable)
    _, _, missing_geo = model(*inputs, prior, geometry_available=unavailable)
    _, _, missing_vis = model(*inputs, prior, visual_available=unavailable)
    for state in (clean, missing, missing_geo, missing_vis):
        assert torch.equal(state['indices'], clean['indices'])
        torch.testing.assert_close(state['association'].sum(-1), torch.ones_like(state['history_mass']))
        torch.testing.assert_close(state['mode_probs'].sum(-1), state['historical_candidate_valid'].float())
        assert state['weights'].isfinite().all() and state['history_mass'].le(1 + 1e-6).all()
    assert clean['geometry_evidence_available'].all() and clean['visual_evidence_available'].all()
    assert not missing_geo['geometry_evidence_available'].any() and missing_geo['visual_evidence_available'].all()
    assert missing_vis['geometry_evidence_available'].all() and not missing_vis['visual_evidence_available'].any()
    assert not missing['geometry_evidence_available'].any() and not missing['visual_evidence_available'].any()
    torch.testing.assert_close(missing['mode_probs'], _gather(prior['mode_probs'], missing['indices']))
    torch.testing.assert_close(missing['position'], missing['prior_position'])
    assert (missing['variance'] >= missing['prior_variance']).all()
    assert missing['history_mass'].gt(0).all() and missing['feedback_control'].lt(0.45).all()

    original = prior['position'].clone()
    read, geo, visual = observation_view(prior, 'missing_conflict', 25.0)
    assert not geo and not visual and torch.equal(prior['position'], original)
    adj = model(*inputs, read, geometry_available=unavailable, visual_available=unavailable)[-1]
    assert adj['indices'].eq(-1).all() and adj['association'][..., -1].eq(1).all()
    assert adj['history_mass'].eq(0).all()
    fixed = model(*inputs, read, geometry_available=unavailable, visual_available=unavailable,
                  fixed_indices=clean['indices'])[-1]
    assert torch.equal(fixed['indices'], clean['indices'])
    # Degenerate anchors may use surviving native identity, but cannot overwrite
    # the original coordinate with an arbitrary replacement.
    invalid_anchor = anchor.detach().clone().fill_(float('nan'))
    ids = prior['instance_id'][:, :1].expand_as(unavailable)
    fused, _, fallback = model(feature, invalid_anchor, logits, levels, metas, prior, continuity_ids=ids)
    assert fallback['indices'].eq(0).any(dim=-1).all() and fused.isfinite().all()

    model.use_feedback_risk = False
    uncapped = model(*inputs, prior, geometry_available=unavailable, visual_available=unavailable)[-1]
    torch.testing.assert_close(uncapped['reliability'], missing['reliability'])
    torch.testing.assert_close(uncapped['weights'], uncapped['association'][..., :-1, None]
                               * uncapped['reliability'][..., None] * uncapped['mode_probs'])
    assert (uncapped['history_mass'] >= missing['history_mass']).all()
    empty_feature, empty_anchor, empty = model(*inputs, None)
    assert torch.equal(empty_feature, feature) and torch.equal(empty_anchor, anchor)
    assert empty['association'][..., -1].eq(1).all() and empty['history_mass'].eq(0).all()

    loss = F.binary_cross_entropy_with_logits(clean['reliability_logits'], torch.ones_like(clean['reliability']))
    gradient = torch.autograd.grad(loss, model.observation_adjustment.weight)[0]
    assert gradient.isfinite().all() and gradient.abs().amax().item() > 0
    return dict(device=str(device), passed=True, shared_initialization_tensors=len(v1.state_dict()),
                gradient_max=gradient.abs().max().item(),
                rejection_gradient_positive_two_wrong_one_unknown=check_disturbed_labels(device),
                history_mass=dict(clean=clean['history_mass'].mean().item(), missing=missing['history_mass'].mean().item(),
                                  missing_uncapped=uncapped['history_mass'].mean().item()),
                # This samples the intervention schedule without requiring cached identities.
                intervention_schedule={kind: sum(training_intervention(0, step, None)[0] == kind for step in range(4608))
                                       for kind in ('clean', 'visual_missing', 'geometry_missing', 'missing',
                                                    'conflict', 'identity', 'missing_conflict')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = check(torch.device(args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
