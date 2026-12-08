"""Observation-aware belief updates with separately bounded feedback."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .evidence_update import EvidenceUpdate, MASK_LOGIT, _gather, _masked_softmax, prepare_history


class ORBU(EvidenceUpdate):
    def __init__(self, **kwargs):
        super().__init__(variant='D', **kwargs)
        # Zero initialization leaves conditional evidence to the supervision,
        # without consuming the shared decoder's random initialization stream.
        with torch.random.fork_rng(devices=[]):
            self.observation_adjustment = nn.Linear(5, 2, bias=False)
        nn.init.zeros_(self.observation_adjustment.weight)
        self.use_feedback_risk = True

    @torch.no_grad()
    def retrieve(self, feature, xy, anchor_valid, position, history_valid, classes, prior, continuity_ids):
        with torch.autocast(device_type=xy.device.type, enabled=False):
            distance = torch.cdist(
                xy, position[..., :2].flatten(1, 2).contiguous(),
                compute_mode='donot_use_mm_for_euclid_dist',
            ).unflatten(-1, position.shape[1:3])
            distance = distance.masked_fill(~history_valid[:, None], torch.inf).amin(-1)
            semantic = F.normalize(classes, dim=-1) @ F.normalize(prior['class_probs'].float(), dim=-1).transpose(1, 2)
            appearance = F.normalize(feature.float(), dim=-1) @ F.normalize(
                prior['instance_feature'].float(), dim=-1,
            ).transpose(1, 2)
            continuous = torch.zeros_like(semantic, dtype=torch.bool)
            if continuity_ids is not None:
                continuous = (continuity_ids[..., None] >= 0) & (continuity_ids[..., None] == prior['instance_id'][:, None])
            fallback = continuous | ((semantic >= 0.5) & (appearance >= 0.4))
            eligible = history_valid.any(-1)[:, None] & torch.where(
                anchor_valid[..., None], distance < self.search_distance, fallback,
            )
            age_cost = 0.2 * prior['age'].float()[:, None]
            cost = 2 * (1 - semantic.clamp(0, 1)) + age_cost
            cost = cost + torch.where(anchor_valid[..., None], distance, 2 * (1 - appearance) - continuous.float())
            values, indices = cost.masked_fill(~eligible, torch.inf).topk(
                min(position.shape[1], self.max_candidates), dim=-1, largest=False,
            )
        return F.pad(indices.masked_fill(~values.isfinite(), -1), (0, self.max_candidates - indices.shape[-1]), value=-1)

    def forward(self, feature, anchor, class_logits, feature_maps, metas, prior, *, geometry_available=None,
                visual_available=None, continuity_ids=None, fixed_indices=None, apply_feedback=True):
        class_logits = class_logits.float()
        existence_logits = self.existence_head(feature).squeeze(-1).float() + 0.5 * class_logits.amax(-1)
        xyz = anchor[..., :3].float()
        anchor_valid = xyz.isfinite().all(dim=-1)
        geometry_query = anchor_valid if geometry_available is None else anchor_valid & geometry_available
        visual_query = anchor_valid if visual_available is None else anchor_valid & visual_available
        if prior is None or prior['position'].shape[1] == 0:
            feature, anchor, state = self._empty(feature, anchor, existence_logits)
            state.update(anchor_valid=anchor_valid, geometry_evidence_available=geometry_query & self.use_geometry_likelihood,
                         visual_evidence_available=state['valid'].any(-1),
                         historical_candidate_valid=state['valid'].any(-1), feedback_control=state['reliability'])
            return feature, anchor, state

        position, variance, history_valid, prior_probs = prepare_history(prior, self.variance_min, self.variance_max)
        xyz = torch.where(anchor_valid[..., None], xyz, 0.0)
        indices = fixed_indices
        if indices is None:
            indices = self.retrieve(feature, xyz[..., :2], anchor_valid, position, history_valid,
                                    class_logits.sigmoid(), prior, continuity_ids)
        valid = _gather(history_valid, indices) & (indices >= 0)[..., None]
        candidate_valid = valid.any(-1)
        xy = _gather(position[..., :2], indices).masked_fill(~valid[..., None], 0)
        prior_variance = _gather(variance, indices).masked_fill(~valid[..., None], self.variance_min)
        probabilities = _gather(prior_probs, indices).masked_fill(~valid, 0)
        motion_features = _gather(prior['motion_features'], indices).masked_fill(~valid[..., None], 0)

        visual = torch.zeros_like(probabilities)
        visual_valid = torch.zeros_like(valid)
        dispersion = torch.zeros_like(candidate_valid, dtype=torch.float32)
        if self.use_visual_evidence:
            visual, visual_valid, dispersion = self._visual_evidence(
                xyz, visual_query, feature_maps, metas, position, prior_probs, history_valid, indices, valid,
            )
        geometry_valid = geometry_query[..., None, None] & valid & self.use_geometry_likelihood
        observation_var = (F.softplus(self.uncertainty_head(feature).float()) + self.variance_min).clamp(
            self.variance_min, self.variance_max,
        )
        innovation = xyz[..., None, None, :2] - xy
        combined_variance = prior_variance + observation_var[..., None, None, :]
        log_geometry = -0.5 * ((innovation.square() / combined_variance + combined_variance.log()).sum(-1)
                               + 2 * math.log(2 * math.pi))
        geometry = torch.where(geometry_valid, log_geometry, 0.0)
        log_prior = probabilities.clamp_min(1e-8).log()
        posterior_probs = _masked_softmax(log_prior + geometry + visual, valid)
        posterior_probs = torch.where((geometry_valid | visual_valid).any(-1, keepdim=True), posterior_probs, probabilities)

        geometry_support = geometry_valid.any(-1)
        visual_support = visual_valid.any(-1)
        marginal = torch.logsumexp((log_prior + geometry).masked_fill(~valid, MASK_LOGIT), dim=-1)
        nearest = torch.linalg.vector_norm(innovation, dim=-1).masked_fill(~valid, self.search_distance).amin(-1)
        cue = torch.stack((torch.where(geometry_support, marginal.clamp(-12, 4) / 4, 0.0),
                           torch.where(geometry_support, nearest / self.search_distance, 0.0), geometry_support.float(),
                           (visual * posterior_probs).sum(-1), visual_valid.float().mean(-1)), dim=-1)
        adjustment = self.observation_adjustment(cue).float()

        current = self.current_encoder(feature)
        historical = _gather(self.history_encoder(prior['instance_feature']), indices)
        age = _gather(prior['age'], indices).float()
        semantic = F.cosine_similarity(class_logits.sigmoid().unsqueeze(-2), _gather(prior['class_probs'], indices), dim=-1)
        prior_spread = (prior_variance.mean(-1) * probabilities).sum(-1)
        existence = _gather(prior['existence'], indices).float()
        identity = torch.cat((current.unsqueeze(-2).expand_as(historical), historical,
                              torch.stack((semantic, age / 4, existence, prior_spread.clamp_min(0.05).log() / 4), dim=-1)), dim=-1)
        assoc_score = self.association_head(identity).squeeze(-1).float() + adjustment[..., 0]
        null = self.null_association_head(current).float()
        logits = torch.cat((assoc_score.masked_fill(~candidate_valid, MASK_LOGIT), null), dim=-1)
        association = _masked_softmax(logits, torch.cat((candidate_valid, torch.ones_like(null, dtype=torch.bool)), dim=-1))

        appearance = F.cosine_similarity(current.float().unsqueeze(-2), historical.float(), dim=-1)
        confidence = class_logits.sigmoid().amax(-1, keepdim=True).expand_as(age)
        prior_entropy = -(probabilities * log_prior).sum(-1) / math.log(max(self.num_modes, 2))
        prior_cues = torch.stack((appearance, confidence, prior_entropy), dim=-1)
        reliability = self.reliability_head(torch.cat((identity, prior_cues), dim=-1)).squeeze(-1).float()
        reliability_logits = (reliability + adjustment[..., 1]).masked_fill(~candidate_valid, MASK_LOGIT)
        correctness = reliability_logits.sigmoid() * candidate_valid
        control = self.feedback_control(correctness, geometry_support, visual_support, prior_spread, age, association)
        control = control * candidate_valid
        weights = association[..., :-1, None] * correctness[..., None] * control[..., None] * posterior_probs
        mass = weights.sum(dim=(-1, -2))

        gain = prior_variance / combined_variance
        posterior_xy = torch.where(geometry_valid[..., None], xy + gain * innovation, xy)
        missing = valid & ~(geometry_valid | visual_valid)
        posterior_variance = torch.where(geometry_valid[..., None], (1 - gain) * prior_variance, prior_variance)
        posterior_variance = (posterior_variance + 0.25 * missing[..., None]).clamp(self.variance_min, self.variance_max)
        if apply_feedback:
            safe_anchor = torch.where(anchor_valid[..., None], anchor, 0.0)
            feature, refined_anchor = self._feedback(feature, safe_anchor, indices, prior, association, weights, mass,
                                                     motion_features, posterior_xy, posterior_variance, valid)
            anchor = torch.where(anchor_valid[..., None], refined_anchor, anchor)
        return feature, anchor, dict(
            existence_logits=existence_logits, indices=indices, valid=valid,
            historical_candidate_valid=candidate_valid, anchor_valid=anchor_valid,
            geometry_evidence_available=geometry_query & self.use_geometry_likelihood,
            visual_evidence_available=visual_support, visual_valid=visual_valid, geometry_valid=geometry_query,
            association_logits=logits, association=association, reliability_logits=reliability_logits,
            reliability=correctness, feedback_control=control, position=posterior_xy, variance=posterior_variance,
            prior_position=xy, prior_variance=prior_variance, observation_variance=observation_var,
            mode_probs=posterior_probs, weights=weights, motion_features=motion_features, history_mass=mass,
            near_dispersion=dispersion,
        )

    def feedback_control(self, correctness, geometry, vision, spread, age, association):
        if not self.use_feedback_risk:
            return torch.ones_like(correctness)
        evidence = 0.5 * (geometry.float() + vision.float())
        age = (age / 1.5).clamp(0, 1)
        uncertainty = (spread / (spread + 2)).clamp(0, 1)
        ambiguity = 1 - association.amax(-1, keepdim=True)
        cost = 0.45 + 0.35 * (1 - evidence) + 0.2 * uncertainty + 0.15 * (age + ambiguity)
        utility = correctness - (1 - correctness) * cost
        return (0.45 + 0.55 * evidence) * (3 * utility).sigmoid()
