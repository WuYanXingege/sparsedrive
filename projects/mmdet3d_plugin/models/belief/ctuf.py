"""Query-level local detection utility on a fixed candidate feedback proposal."""

import torch
from torch import nn
from torch.nn import functional as F


class TaskUtilityHead(nn.Module):
    def __init__(self, embed_dims):
        super().__init__()
        # Keep subsequent shared initialization and data augmentation identical for F/G.
        with torch.random.fork_rng(devices=[]):
            self.layers = nn.Sequential(nn.Linear(2 * embed_dims + 10, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

    def forward(self, feature, anchor, candidate_feature, candidate_anchor, state):
        # The teacher fits this estimator only. No incentive for the candidate
        # generator or the visual network to reshape the prediction targets.
        with torch.no_grad():
            current = feature.float()
            feature_delta = candidate_feature.float() - current
            anchor_delta = (candidate_anchor[..., :2].float() - anchor[..., :2].float()).nan_to_num()
            valid = state['valid']
            association = state['association'][..., :-1].float()
            geom = state['geometry_evidence_available']
            visual = state['visual_valid'].any(-1)
            offset = state['prior_position'] - anchor[..., None, None, :2].float()
            distance = torch.linalg.vector_norm(offset, dim=-1).masked_fill(~valid, torch.inf).amin((-1, -2))
            distance = torch.where(geom & valid.any((-1, -2)), distance, 0.0)
            spread = (state['mode_probs'] * state['prior_variance'].mean(-1)).sum(-1)
            cues = torch.stack((geom.float(), (association * visual).sum(-1), state['anchor_valid'].float(),
                               (association * state['reliability']).sum(-1), state['history_mass'],
                               association.amax(-1), (association * spread).sum(-1).log1p(), distance.log1p(),
                               anchor_delta[..., 0], anchor_delta[..., 1]), dim=-1)
            context = torch.cat((current, feature_delta, cues), dim=-1)
        return self.layers(context).squeeze(-1).float()


def utility_statistics(score, state, labels, *, scale, train_score):
    target = labels['utility_target'].detach().float()
    eligible = labels['valid'] & state['historical_candidate_valid'].any(-1)
    positive = eligible & labels['positive']
    background = eligible & ~labels['positive']
    weight = eligible.float()
    count = weight.sum().clamp_min(1)
    benefit = eligible & (target > 1e-5)
    harm = eligible & (target < -1e-5)
    active = benefit | harm

    def average(value):
        return value.detach().float().masked_fill(~eligible, 0).sum() / count

    metrics = dict(eb_utility_targets=weight.sum(), eb_utility_foreground=positive.sum().float(),
                   eb_utility_background=background.sum().float(),
                   eb_utility_positive_fraction=benefit.sum() / count,
                   eb_utility_negative_fraction=harm.sum() / count,
                   eb_utility_neutral_fraction=(eligible & ~active).sum() / count,
                   eb_utility_raw_mean=average(target), eb_utility_abs_mean=average(target.abs()),
                   eb_utility_mean_control=average(state['utility_control']),
                   eb_utility_candidate_feature_norm=average(state['candidate_feature_norm']),
                   eb_utility_candidate_xy_norm=average(state['candidate_xy_norm']))
    if train_score:
        # Separate mean for assigned foreground and classification background,
        # so the many easy unassigned queries cannot erase foreground signals.
        finite_target = target.masked_fill(~eligible, 0)
        error = F.smooth_l1_loss(score.float(), finite_target / scale, reduction='none')
        foreground_loss = error.masked_fill(~positive, 0).sum() / positive.sum().clamp_min(1)
        background_loss = error.masked_fill(~background, 0).sum() / background.sum().clamp_min(1)
        groups = positive.any().float() + background.any().float()
        metrics['loss_eb_utility'] = (foreground_loss + background_loss) / groups.clamp_min(1)
        accurate = (benefit & (score.detach() > 0)) | (harm & (score.detach() < 0))
        metrics['eb_utility_sign_accuracy'] = accurate.sum() / active.sum().clamp_min(1)
    return metrics
