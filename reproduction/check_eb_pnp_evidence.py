"""Small numerical checks for EB-PnP's evidence update and feedback."""

import argparse

import torch

from projects.mmdet3d_plugin.models.belief.evidence_update import EvidenceUpdate, sample_visual_features


def fixture(device):
    batch, queries, instances, modes, width, motion_dim = 1, 4, 3, 6, 32, 8
    center = torch.tensor([2.0, 3.0, 1.0], device=device)
    feature = torch.randn(batch, queries, width, device=device, requires_grad=True)
    anchor = torch.zeros(batch, queries, 11, device=device)
    anchor[..., :3] = center
    anchor.requires_grad_()
    logits = torch.randn(batch, queries, 10, device=device)
    levels = [torch.randn(batch, 2, width, size, size, device=device, requires_grad=True) for size in (16, 8)]
    metas = dict(
        projection_mat=torch.eye(4, device=device).reshape(1, 1, 4, 4).repeat(batch, 2, 1, 1),
        image_wh=torch.full((batch, 2, 2), 8.0, device=device),
    )
    prior = dict(
        position=center + torch.randn(batch, instances, modes, 3, device=device) * 0.21,
        variance=torch.full((batch, instances, modes, 2), 0.8, device=device),
        mode_probs=torch.randn(batch, instances, modes, device=device).softmax(dim=-1),
        motion_features=torch.randn(batch, instances, modes, motion_dim, device=device),
        instance_feature=torch.randn(batch, instances, width, device=device),
        class_probs=torch.rand(batch, instances, 10, device=device),
        existence=torch.ones(batch, instances, device=device),
        instance_id=torch.arange(instances, device=device).reshape(batch, instances),
        valid=torch.ones(batch, instances, modes, dtype=torch.bool, device=device),
        age=torch.full((batch, instances), 0.5, device=device),
    )
    return (feature, anchor, logits, levels, metas), prior


def check_camera_support(inputs, device):
    _, _, _, levels, metas = inputs
    all_points = torch.tensor([[2.0, 3.0, 1.0], [2.0, 3.0, -1.0], [30.0, 3.0, 1.0]], device=device)[None]
    valid = torch.ones(1, 3, dtype=torch.bool, device=device)
    samples, camera_support = sample_visual_features(levels, all_points, valid, metas)
    assert camera_support.tolist() == [[True, False, False]]
    assert (samples[:, 1:] == 0).all()
    if device.type == 'cuda':
        from projects.mmdet3d_plugin.ops import feature_maps_format

        packed, packed_support = sample_visual_features(feature_maps_format(levels), all_points, valid, metas)
        torch.testing.assert_close(packed, samples, atol=1e-5, rtol=1e-5)
        assert torch.equal(packed_support, camera_support)
        packed_grad = torch.autograd.grad(packed.square().sum(), levels)
        plain_grad = torch.autograd.grad(samples.square().sum(), levels)
        for actual, reference in zip(packed_grad, plain_grad):
            torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)


def check_update(device):
    inputs, prior = fixture(device)
    feature, anchor, _, levels, _ = inputs
    for variant in 'BCDE':
        model = EvidenceUpdate(embed_dims=32, motion_dim=8, variant=variant).to(device)
        refined, refined_anchor, posterior = model(*inputs, prior)
        assert torch.equal(refined, feature) and torch.equal(refined_anchor, anchor), variant
        torch.testing.assert_close(posterior['mode_probs'].sum(-1), posterior['valid'].any(-1).float())
        torch.testing.assert_close(posterior['weights'].sum((-1, -2)), posterior['history_mass'])
        assert (posterior['history_mass'] <= 1.0 + 1e-6).all()

    model = EvidenceUpdate(embed_dims=32, motion_dim=8).to(device)
    refined, refined_anchor, nominal = model(*inputs, prior)
    no_observation = torch.zeros(feature.shape[:2], dtype=torch.bool, device=device)
    _, _, missing = model(*inputs, prior, observation_valid=no_observation)
    displacement = torch.tensor([8.0, 0.0, 0.0], device=device)
    _, _, conflict = model(*inputs, {**prior, 'position': prior['position'] + displacement})
    assert missing['history_mass'].mean() > conflict['history_mass'].mean() * 4
    batch_indices = torch.arange(feature.shape[0], device=device)[:, None, None]
    prior_mode_prob = prior['mode_probs'][batch_indices, missing['indices']]
    torch.testing.assert_close(missing['mode_probs'], prior_mode_prob)
    torch.testing.assert_close(missing['position'], missing['prior_position'])

    corrupt = {**prior, 'valid': torch.zeros_like(prior['valid']),
               'position': torch.full_like(prior['position'], float('nan'))}
    for history in (None, corrupt):
        _, _, empty = model(*inputs, history)
        assert empty['association'][..., -1].eq(1).all() and empty['history_mass'].eq(0).all()

    order = torch.tensor([4, 2, 5, 0, 3, 1], device=device)
    mode_keys = ('position', 'variance', 'mode_probs', 'motion_features', 'valid')
    permuted = {key: value.index_select(2, order) if key in mode_keys else value for key, value in prior.items()}
    _, _, permuted_result = model(*inputs, permuted)
    torch.testing.assert_close(nominal['history_mass'], permuted_result['history_mass'])
    torch.testing.assert_close(nominal['mode_probs'], permuted_result['mode_probs'].index_select(3, order.argsort()))

    autocast_type = torch.float16 if device.type == 'cuda' else torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=autocast_type):
        _, _, mixed = model(*inputs, prior)
    assert mixed['mode_probs'].dtype == torch.float32 and mixed['variance'].dtype == torch.float32
    assert mixed['mode_probs'].isfinite().all() and (mixed['variance'] > 0).all()

    loss = (refined.square().mean() + refined_anchor.square().mean() + nominal['weights'].square().sum()
            + nominal['observation_variance'].sum() + nominal['existence_logits'].square().sum())
    loss.backward()
    for name, parameter in model.named_parameters():
        if not name.startswith('feedback.0.'):
            grad = parameter.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    assert all(level.grad is not None and level.grad.abs().sum() > 0 for level in levels)
    check_camera_support(inputs, device)
    print('EBAU synthetic checks passed on', device)
    print('Nominal, missing and conflict history mass',
          *(result['history_mass'].mean().item() for result in (nominal, missing, conflict)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.manual_seed(17)
    check_update(torch.device(args.device))
