"""Read-time evidence and prior views, without annotations or global RNG use."""

import random

import torch


TRAIN_INTERVENTIONS = (
    'clean', 'visual_missing', 'geometry_missing', 'missing', 'conflict', 'identity', 'missing_conflict',
)
TRAIN_WEIGHTS = (35, 12, 10, 13, 12, 8, 10)


def training_intervention(seed, microstep, prior):
    rng = random.Random((seed << 32) ^ microstep)
    condition = rng.choices(TRAIN_INTERVENTIONS, weights=TRAIN_WEIGHTS, k=1)[0]
    distance = rng.choice((1.5, 3.0, 6.0)) * rng.choice((-1, 1))
    return condition, observation_view(prior, condition, distance, partial=rng.randrange(2))


def observation_view(prior, condition, distance=0.0, *, partial=None):
    """Return disposable history, plus whether each observation channel is enabled."""
    geometry = condition not in ('geometry_missing', 'missing', 'missing_conflict')
    visual = condition not in ('visual_missing', 'missing', 'missing_conflict')
    if prior is None or condition not in ('conflict', 'missing_conflict', 'identity'):
        return prior, geometry, visual
    view = prior.copy()
    if condition in ('conflict', 'missing_conflict'):
        position = prior['position'].clone()
        selected = slice(None) if partial is None else slice(partial, None, 2)
        position[:, selected, :, 0] += distance
        view['position'] = position
    else:
        # Swap the identity payload and annotation lookup together. The
        # geometric hypotheses stay in their slots, so the mismatch is real.
        order = torch.arange(prior['valid'].shape[1], device=prior['valid'].device).expand(prior['valid'].shape[0], -1).clone()
        for lane, active in zip(order, prior['valid'].any(-1)):
            lane[active] = lane[active].roll(1)
        batch = torch.arange(order.shape[0], device=order.device)[:, None]
        for key in ('motion_features', 'instance_feature', 'class_probs', 'existence', 'instance_id', 'frame_index', 'query_indices'):
            view[key] = prior[key][batch, order]
    return view, geometry, visual


def masks(anchor, geometry, visual):
    disabled = torch.zeros_like(anchor[..., 0], dtype=torch.bool)
    return dict(geometry_available=None if geometry else disabled, visual_available=None if visual else disabled)
