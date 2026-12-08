"""Training-only supervision for the causal belief interface."""

import math

import torch
from torch.nn import functional as F


def masked_mean(values, mask):
    mask = mask.expand_as(values)
    return torch.where(mask, values, 0).sum() / mask.sum().clamp_min(1)


def gaussian_nll(target, position, variance):
    variance = variance.float().clamp(0.02, 100.0)
    return 0.5 * (
        (target.float() - position.float()).square() / variance
        + variance.log() + math.log(2 * math.pi)
    ).sum(dim=-1)


class BeliefSupervision:
    """Join detector matches across frames for loss targets only.

    This sidecar is read and written exclusively in ``loss``. The forward
    stream holds predictions and dataset frame identifiers, never these IDs.
    """

    def __init__(self, weights, reliability_radius=1.5):
        self.weights = weights
        self.reliability_radius = reliability_radius
        self.frames = {}

    def __call__(self, detection, motion, data, matches, calibrated):
        aux = motion['belief_posterior']
        history = motion['belief_prior']
        logits = aux['existence_logits'].float()
        if logits.ndim == 3:
            logits = logits.squeeze(-1)
        batch, queries = logits.shape
        ids = torch.full((batch, queries), -1, device=logits.device, dtype=torch.long)
        matched_xy = logits.new_zeros(batch, queries, 2)
        matched = torch.zeros_like(ids, dtype=torch.bool)
        negatives = torch.zeros_like(matched)
        future = logits.new_zeros(batch, queries, *motion['prediction'][-1].shape[-2:])
        future_mask = torch.zeros_like(future[..., 0], dtype=torch.bool)
        for b, (pred_index, gt_index) in enumerate(matches):
            gt_boxes = data['gt_bboxes_3d'][b].to(logits.device).float()
            if len(gt_boxes):
                candidates = detection['prediction'][-1][b, :, :2].detach().float()
                distances = torch.cdist(candidates, gt_boxes[:, :2]).amin(dim=-1)
                negatives[b] = (distances > 4.0) & (distances < 12.0)
            if pred_index is None or len(pred_index) == 0:
                continue
            p = torch.as_tensor(pred_index, device=logits.device, dtype=torch.long)
            g = torch.as_tensor(gt_index, device=logits.device, dtype=torch.long)
            gt_ids = torch.as_tensor(data['img_metas'][b]['instance_id'], device=logits.device)
            ids[b, p] = gt_ids[g]
            matched[b, p] = True
            matched_xy[b, p] = gt_boxes[g, :2]
            future[b, p] = data['gt_agent_fut_trajs'][b][g].float().cumsum(dim=-2)
            future_mask[b, p] = data['gt_agent_fut_masks'][b][g].bool()

        future_targets = future_mask.any(dim=-1)
        losses = dict(
            eb_existence_positive_targets=matched.sum().float(),
            eb_existence_negative_targets=(negatives & ~matched).sum().float(),
            eb_uncertainty_targets=future_targets.sum().float(),
            eb_mean_history_mass=aux['history_mass'].detach().float().mean(),
            eb_mean_anchor_shift_m=aux['anchor_shift_m'],
            eb_mean_history_reliability=masked_mean(aux['reliability'].detach().float(), aux['valid'].any(-1)),
            eb_mean_motion_variance_m2=motion['variance'].detach().float().mean(),
        )
        self.add(losses, 'existence', masked_mean(
            F.binary_cross_entropy_with_logits(logits, matched.float(), reduction='none'),
            matched | negatives,
        ))
        variance = motion['variance']
        if variance.ndim == 4:
            variance = variance.unsqueeze(-2)
        means = motion['prediction'][-1].float().cumsum(dim=-2)
        step_nll = gaussian_nll(future.unsqueeze(2), means, variance)
        nll = (step_nll * future_mask.unsqueeze(2)).sum(dim=-1)
        nll = -torch.logsumexp(motion['mode_probs'].float().clamp_min(1e-8).log() - nll, dim=-1)
        self.add(losses, 'uncertainty', masked_mean(
            nll / future_mask.sum(-1).clamp_min(1), future_targets
        ))

        if calibrated and history is not None:
            self.history_losses(losses, aux, history, ids, matched_xy)
        auxiliary = motion.get('belief_auxiliary')
        if auxiliary is not None:
            augmented = {}
            self.history_losses(augmented, auxiliary['posterior'], auxiliary['prior'], ids, matched_xy, supervise_belief=False)
            for task in ('association', 'rejection'):
                loss = f'loss_eb_{task}'
                if loss in augmented:
                    amount = augmented[f'eb_{task}_targets']
                    losses[loss] = torch.where(amount > 0, 0.5 * (losses[loss] + augmented[loss]), losses[loss])
            losses.update({f'{key}_read_view': value for key, value in augmented.items() if key.startswith('eb_')})

        frame = motion['belief_frame_index']
        self.frames[frame] = ids.detach()
        self.frames = {key: value for key, value in self.frames.items() if key >= frame - 2}
        return losses

    def add(self, losses, name, value):
        weight = self.weights.get(name, 0.0)
        if weight:
            losses[f'loss_eb_{name}'] = weight * value

    def history_losses(self, losses, aux, history, ids, xy, *, supervise_belief=True):
        frames = history['frame_index']
        query = history['query_indices'].clamp_min(0)
        source_id = torch.full_like(query, -1)
        for frame, previous in self.frames.items():
            if previous.shape[0] == query.shape[0]:
                source_id = torch.where(frames == frame, previous.gather(1, query), source_id)

        indices = aux['indices'].clamp_min(0)
        candidates = source_id.gather(1, indices.flatten(1)).reshape_as(indices)
        valid = aux['valid']
        valid_candidate = valid.any(dim=-1)
        same = (candidates == ids.unsqueeze(-1)) & (ids.unsqueeze(-1) >= 0) & valid_candidate
        eligible = ids >= 0
        has_known = (source_id >= 0).any(dim=-1, keepdim=True)
        available = ((ids.unsqueeze(-1) == source_id.unsqueeze(1)) & history['valid'].any(-1).unsqueeze(1)).any(-1)
        retrieved = same.any(dim=-1)
        probabilities = aux['association'].float()
        correct_mass = (probabilities[..., :-1] * same).sum(-1)
        correct_mass = torch.where(retrieved, correct_mass, probabilities[..., -1])
        self.add(losses, 'association', masked_mean(-correct_mass.clamp_min(1e-8).log(), eligible & has_known))
        losses['eb_association_targets'] = (eligible & has_known).sum().float()
        monitored = eligible & available
        losses['eb_candidates_available'] = monitored.sum().float().detach()
        losses['eb_candidates_recalled'] = (monitored & retrieved).sum().float().detach()

        if supervise_belief:
            evidence_nll = gaussian_nll(xy[:, :, None, None], aux['position'][..., :2], aux['variance'])
            probability = aux['mode_probs'].float().clamp_min(1e-8)
            mixture = (-evidence_nll + probability.log()).masked_fill(~valid, -1e6)
            self.add(losses, 'belief', masked_mean(-torch.logsumexp(mixture, dim=-1), same))
            losses['eb_belief_targets'] = same.sum().float()

        prior_positions = aux['prior_position'][..., :2].float().detach()
        distance = torch.linalg.vector_norm(prior_positions - xy[:, :, None, None], dim=-1)
        reliable = same & (distance.masked_fill(~valid, float('inf')).amin(-1) <= self.reliability_radius)
        labeled = eligible.unsqueeze(-1) & (candidates >= 0) & valid_candidate
        reliability = aux['reliability_logits'].float()
        self.add(losses, 'rejection', masked_mean(
            F.binary_cross_entropy_with_logits(reliability, reliable.float(), reduction='none'), labeled
        ))
        losses['eb_rejection_targets'] = labeled.sum().float()
        gate = aux['reliability'].float().detach()
        accepted = gate >= 0.5
        losses['eb_correct_history_rejected'] = masked_mean((~accepted).float(), labeled & reliable)
        losses['eb_wrong_history_accepted'] = masked_mean(accepted.float(), labeled & ~reliable)
        if 'feedback_control' in aux:
            mass = aux['weights'].detach().sum(dim=-1)
            losses['eb_feedback_control'] = masked_mean(aux['feedback_control'].detach(), valid_candidate)
            losses['eb_correct_feedback_mass'] = masked_mean(mass, labeled & reliable)
            losses['eb_wrong_feedback_mass'] = masked_mean(mass, labeled & ~reliable)
