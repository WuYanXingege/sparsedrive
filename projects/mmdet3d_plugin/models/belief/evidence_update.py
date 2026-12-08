"""Calibrate retained motion modes and feed reliable state into detection."""

import math

import torch
from torch import nn
from torch.nn import functional as F

try:
    from ...ops import deformable_aggregation_function
except ImportError:
    deformable_aggregation_function = None


MASK_LOGIT = -1e4


def _gather(history, indices):
    batch = torch.arange(history.shape[0], device=indices.device)[:, None, None]
    return history[batch, indices.clamp_min(0)]


def _masked_softmax(logits, valid):
    masked = logits.float().masked_fill(~valid, -torch.inf)
    masked = torch.where(valid.any(dim=-1, keepdim=True), masked, 0.0)
    return masked.softmax(dim=-1) * valid


def prepare_history(prior, variance_min, variance_max):
    position = prior['position'].float()
    variance = prior['variance'].float()
    valid = prior['valid'] & position.isfinite().all(dim=-1) & variance.isfinite().all(dim=-1)
    position = position.masked_fill(~valid[..., None], 0)
    variance = variance.masked_fill(~valid[..., None], variance_min).clamp(variance_min, variance_max)
    probability = prior['mode_probs'].float().nan_to_num(0.0, posinf=0.0, neginf=0.0).clamp_min(0)
    probability = probability.masked_fill(~valid, 0)
    total = probability.sum(dim=-1, keepdim=True)
    probability = torch.where(
        total > 0, probability / total.clamp_min(1e-8),
        valid.float() / valid.sum(dim=-1, keepdim=True).clamp_min(1),
    )
    return position, variance, valid, probability


def _pick_representative(score, position, valid):
    """Break equal scores with geometry so mode numbering cannot select evidence."""
    best = score.masked_fill(~valid, -torch.inf).amax(dim=-1, keepdim=True)
    tied = valid & (score == best)
    for coordinate in position.unbind(dim=-1):
        minimum = coordinate.masked_fill(~tied, torch.inf).amin(dim=-1, keepdim=True)
        tied = tied & (coordinate == minimum)
    return tied.long().argmax(dim=-1, keepdim=True)


def _representatives(position, mode_probs, valid, merge_distance, max_samples):
    nearest = _pick_representative(mode_probs, position, valid)
    first = position.gather(2, nearest[..., None].expand(-1, -1, -1, 3))
    distance = torch.linalg.vector_norm(position[..., :2] - first[..., :2], dim=-1)
    dispersion = distance.masked_fill(~valid, 0).amax(dim=-1)
    reps = first
    rep_valid = valid.any(dim=-1, keepdim=True)
    if max_samples == 2:
        farthest = _pick_representative(distance, position, valid)
        second = position.gather(2, farthest[..., None].expand(-1, -1, -1, 3))
        reps = torch.cat((first, second), dim=2)
        rep_valid = torch.cat((rep_valid, rep_valid & (dispersion[..., None] > merge_distance)), dim=-1)
    mode_distance = (position[..., None, :2] - reps[..., None, :, :2]).square().sum(dim=-1)
    assignment = mode_distance.masked_fill(~rep_valid.unsqueeze(-2), torch.inf).argmin(dim=-1)
    return reps, rep_valid, assignment, dispersion


def sample_visual_features(feature_maps, points, point_valid, metas):
    """Pool available views and FPN levels at projected LiDAR positions.

    The validity output measures positive depth and in-image support. It does
    not convey whether an object is physically visible or occluded.
    """
    with torch.autocast(device_type=points.device.type, enabled=False):
        projection = metas['projection_mat'][..., :3, :4].float()
        image_wh = metas['image_wh'].float()
        homogenous = F.pad(points.float(), (0, 1), value=1)
        image_points = torch.einsum('bcij,bpj->bcpi', projection, homogenous)
        depth = image_points[..., 2]
        uv = image_points[..., :2] / depth.clamp_min(1e-5)[..., None]
        uv = uv / image_wh.clamp_min(1)[:, :, None, :]
        valid = (
            (depth > 1e-5) & torch.isfinite(depth)
            & torch.isfinite(uv).all(dim=-1)
            & ((uv > 0) & (uv < 1)).all(dim=-1)
            & point_valid[:, None]
            & (image_wh > 0).all(dim=-1, keepdim=True)
        )
        uv = torch.where(valid[..., None], uv, -1.0)
        view_weight = valid.float() / valid.sum(dim=1, keepdim=True).clamp_min(1)

        if feature_maps[0].ndim == 3:
            if deformable_aggregation_function is None:
                raise RuntimeError('Packed SparseDrive image features require the deformable CUDA extension.')
            num_levels = feature_maps[1].shape[1]
            points_2d = uv.transpose(1, 2).unsqueeze(2)
            weights = view_weight.transpose(1, 2)[:, :, None, :, None, None]
            weights = weights.expand(-1, -1, -1, -1, num_levels, -1) / num_levels
            pooled = deformable_aggregation_function(*feature_maps, points_2d, weights)
        else:
            grid = uv.flatten(0, 1).unsqueeze(-2).mul(2).sub(1)
            pooled = 0.0
            for level in feature_maps:
                sampled = F.grid_sample(level.flatten(0, 1).float(), grid, align_corners=False)
                sampled = sampled.squeeze(-1).unflatten(0, valid.shape[:2]).transpose(-1, -2)
                pooled = pooled + (sampled * view_weight[..., None]).sum(dim=1)
            pooled = pooled / len(feature_maps)
    return pooled, valid.any(dim=1)


class EvidenceUpdate(nn.Module):
    """Sparse association, diagonal position update and bounded residual feedback."""

    def __init__(
        self,
        embed_dims=256,
        motion_dim=64,
        num_modes=6,
        max_candidates=3,
        max_sampled_hypotheses=2,
        merge_distance=0.5,
        search_distance=12.0,
        variance_min=0.05,
        variance_max=25.0,
        position_limit=1.0,
        variant='D',
        use_geometry_likelihood=True,
        use_visual_evidence=True,
        use_history_rejection=True,
        use_perception_feedback=True,
        attention_dim=112,
    ):
        super().__init__()
        if max_sampled_hypotheses not in (1, 2) or min(max_candidates, num_modes) < 1:
            raise ValueError('The motion update requires at least one candidate and one or two visual representatives.')
        if variant not in ('B', 'C', 'D', 'E'):
            raise ValueError(f'Unknown EB-PnP variant {variant}')
        if not 0 < variance_min < variance_max or search_distance <= 0 or position_limit < 0:
            raise ValueError('Invalid position or uncertainty bounds.')
        self.variant = variant
        self.num_modes = num_modes
        self.motion_dim = motion_dim
        self.max_candidates = max_candidates
        self.max_sampled_hypotheses = max_sampled_hypotheses
        self.merge_distance = merge_distance
        self.search_distance = search_distance
        self.variance_min = variance_min
        self.variance_max = variance_max
        self.position_limit = position_limit
        self.embed_dims = embed_dims
        self.use_geometry_likelihood = use_geometry_likelihood
        self.use_visual_evidence = use_visual_evidence
        self.use_history_rejection = use_history_rejection
        self.use_perception_feedback = use_perception_feedback

        self.existence_head = nn.Sequential(nn.Linear(embed_dims, 32), nn.SiLU(), nn.Linear(32, 1))
        if variant in ('C', 'D'):
            self.current_encoder = nn.Linear(embed_dims, 64)
            self.history_encoder = nn.Linear(embed_dims, 64)
            self.association_head = nn.Sequential(nn.Linear(132, 64), nn.SiLU(), nn.Linear(64, 1))
            self.null_association_head = nn.Linear(64, 1)
            self.uncertainty_head = nn.Sequential(nn.Linear(embed_dims, 32), nn.SiLU(), nn.Linear(32, 2))
            if use_history_rejection:
                self.reliability_head = nn.Sequential(nn.Linear(135, 64), nn.SiLU(), nn.Linear(64, 1))
            if use_visual_evidence:
                self.visual_encoder = nn.Linear(embed_dims, 32)
                self.visual_score = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

        if variant == 'E':
            # Conventional attention with a bottleneck chosen to approximate
            # the calibrated module's parameter count at SparseDrive-S width.
            self.query = nn.Linear(embed_dims, attention_dim, bias=False)
            self.key = nn.Linear(embed_dims, attention_dim, bias=False)
            if use_perception_feedback:
                self.value = nn.Linear(embed_dims, attention_dim, bias=False)
                self.attention_out = nn.Linear(attention_dim, embed_dims)
                nn.init.zeros_(self.attention_out.weight)
                nn.init.zeros_(self.attention_out.bias)
        elif use_perception_feedback:
            self.feedback = nn.Sequential(
                nn.Linear(motion_dim + 4, 128), nn.SiLU(), nn.Linear(128, embed_dims + 2),
            )
            nn.init.zeros_(self.feedback[-1].weight)
            nn.init.zeros_(self.feedback[-1].bias)

    def _empty(self, feature, anchor, existence_logits):
        batch, queries = feature.shape[:2]
        candidate_shape = (batch, queries, self.max_candidates)
        mode_shape = (*candidate_shape, self.num_modes)
        one = existence_logits.new_ones((batch, queries, 1))
        zero = existence_logits.new_zeros(candidate_shape)
        variance = existence_logits.new_full((*mode_shape, 2), self.variance_min)
        position = existence_logits.new_zeros((*mode_shape, 2))
        association_logits = torch.cat((zero + MASK_LOGIT, one * 0), dim=-1)
        return feature, anchor, dict(
            existence_logits=existence_logits,
            indices=torch.full(candidate_shape, -1, dtype=torch.long, device=feature.device),
            valid=torch.zeros(mode_shape, dtype=torch.bool, device=feature.device),
            association_logits=association_logits,
            association=torch.cat((zero, one), dim=-1),
            reliability_logits=zero + MASK_LOGIT,
            reliability=zero,
            position=position,
            variance=variance,
            prior_position=position,
            prior_variance=variance,
            observation_variance=existence_logits.new_full((batch, queries, 2), self.variance_min),
            mode_probs=existence_logits.new_zeros(mode_shape),
            weights=existence_logits.new_zeros(mode_shape),
            motion_features=existence_logits.new_zeros((*mode_shape, self.motion_dim)),
            history_mass=existence_logits.new_zeros((batch, queries)),
            visual_valid=torch.zeros(mode_shape, dtype=torch.bool, device=feature.device),
            geometry_valid=torch.zeros((batch, queries), dtype=torch.bool, device=feature.device),
            near_dispersion=zero,
        )

    @torch.no_grad()
    def _retrieve(self, xy, position, valid, current_classes, prior, observed):
        batch, history, modes = position.shape[:3]
        with torch.autocast(device_type=xy.device.type, enabled=False):
            distance = torch.cdist(
                xy, position[..., :2].flatten(1, 2).contiguous(),
                compute_mode='donot_use_mm_for_euclid_dist',
            ).unflatten(-1, (history, modes))
            distance = distance.masked_fill(~valid[:, None], torch.inf).amin(dim=-1)
            compatibility = torch.bmm(
                F.normalize(current_classes, dim=-1),
                F.normalize(prior['class_probs'].float(), dim=-1).transpose(1, 2),
            ).clamp(0, 1)
            cost = distance + 2 * (1 - compatibility) + 0.2 * prior['age'].float()[:, None]
            # A missing observation does not invalidate an otherwise live track.
            eligible = valid.any(dim=-1)[:, None] & ((distance < self.search_distance) | ~observed[..., None])
            cost = cost.masked_fill(~eligible, torch.inf)
            values, indices = torch.topk(cost, k=min(history, self.max_candidates), dim=-1, largest=False)
            indices = indices.masked_fill(~values.isfinite(), -1)
        return F.pad(indices, (0, self.max_candidates - indices.shape[-1]), value=-1)

    def forward(self, feature, anchor, class_logits, feature_maps, metas, prior, observation_valid=None,
                *, fixed_indices=None):
        class_logits = class_logits.float()
        existence_logits = self.existence_head(feature).squeeze(-1).float() + 0.5 * class_logits.amax(-1)
        if prior is None or prior['position'].shape[1] == 0:
            return self._empty(feature, anchor, existence_logits)

        position, variance, valid, prior_mode_probs = prepare_history(prior, self.variance_min, self.variance_max)
        observation_xyz = anchor[..., :3].float()
        observed = observation_xyz.isfinite().all(dim=-1)
        if observation_valid is not None:
            observed = observed & observation_valid.to(dtype=torch.bool, device=feature.device)
        observation_xy = observation_xyz[..., :2].nan_to_num()
        indices = fixed_indices
        if indices is None:
            indices = self._retrieve(observation_xy, position, valid, class_logits.sigmoid(), prior, observed)
        mode_valid = _gather(valid, indices) & (indices >= 0)[..., None]
        history_position = _gather(position[..., :2], indices).masked_fill(~mode_valid[..., None], 0)
        history_variance = _gather(variance, indices).masked_fill(~mode_valid[..., None], self.variance_min)
        mode_probs = _gather(prior_mode_probs, indices).masked_fill(~mode_valid, 0)
        motion_features = _gather(prior['motion_features'], indices).masked_fill(~mode_valid[..., None], 0)
        delta = observation_xy[..., None, None, :] - history_position
        distance = torch.linalg.vector_norm(delta, dim=-1)
        nearest = distance.masked_fill(~mode_valid, self.search_distance).amin(dim=-1)
        geometry_valid = observed
        assoc_valid = mode_valid.any(dim=-1)
        visual_valid = torch.zeros_like(mode_valid)
        dispersion = torch.zeros_like(nearest)
        updated_position, updated_variance = history_position, history_variance
        observation_variance = observation_xy.new_full(observation_xy.shape, self.variance_min)

        if self.variant in ('C', 'D'):
            (
                association_logits, association, reliability_logits, reliability,
                updated_position, updated_variance, observation_variance, mode_probs,
                visual_valid, dispersion,
            ) = self._calibrate(
                feature, observation_xyz, geometry_valid, feature_maps, metas, prior,
                position, prior_mode_probs, valid, indices, mode_valid, assoc_valid,
                history_position, history_variance, mode_probs, delta, nearest,
            )
        else:
            association_logits, association = self._simple_association(feature, prior, indices, assoc_valid, nearest)
            reliability = assoc_valid.float()
            reliability_logits = torch.where(assoc_valid, torch.zeros_like(nearest), MASK_LOGIT)

        weights = association[..., :-1, None] * reliability[..., None] * mode_probs
        mass = weights.sum(dim=(-1, -2))
        refined_feature, refined_anchor = self._feedback(
            feature, anchor, indices, prior, association, weights, mass,
            motion_features, updated_position, updated_variance, mode_valid,
        )
        return refined_feature, refined_anchor, dict(
            existence_logits=existence_logits,
            indices=indices,
            valid=mode_valid,
            association_logits=association_logits,
            association=association,
            reliability_logits=reliability_logits,
            reliability=reliability,
            position=updated_position,
            variance=updated_variance,
            prior_position=history_position,
            prior_variance=history_variance,
            observation_variance=observation_variance,
            mode_probs=mode_probs,
            weights=weights,
            motion_features=motion_features,
            history_mass=mass,
            visual_valid=visual_valid,
            geometry_valid=geometry_valid,
            near_dispersion=dispersion,
        )

    def _simple_association(self, feature, prior, indices, valid, nearest):
        if self.variant == 'E':
            query = self.query(feature).unsqueeze(-2)
            key = _gather(self.key(prior['instance_feature']), indices)
            scores = (query * key).sum(dim=-1).float() / math.sqrt(query.shape[-1])
        else:
            scores = -nearest / 2
        scores = scores.masked_fill(~valid, MASK_LOGIT)
        null_valid = ~valid.any(dim=-1, keepdim=True)
        null = torch.zeros_like(scores[..., :1]).masked_fill(~null_valid, MASK_LOGIT)
        logits = torch.cat((scores, null), dim=-1)
        return logits, _masked_softmax(logits, torch.cat((valid, null_valid), dim=-1))

    def _calibrate(
        self, feature, observation_xyz, observed, feature_maps, metas, prior,
        position, prior_mode_probs, valid, indices, mode_valid, assoc_valid,
        history_position, history_variance, mode_probs, delta, nearest,
    ):
        current = self.current_encoder(feature).unsqueeze(-2).expand(-1, -1, indices.shape[-1], -1)
        historical = _gather(self.history_encoder(prior['instance_feature']), indices)
        age = _gather(prior['age'], indices).float()
        existence = _gather(prior['existence'], indices).float()
        conflict = torch.where(observed[..., None], nearest, 0.0)
        cues = torch.stack((conflict / self.search_distance, age / 4, existence,
                            observed[..., None].expand_as(age).float()), dim=-1)
        identity = torch.cat((current, historical, cues), dim=-1)
        assoc_scores = self.association_head(identity).squeeze(-1).float().masked_fill(~assoc_valid, MASK_LOGIT)
        null = self.null_association_head(current[..., 0, :]).float()
        association_logits = torch.cat((assoc_scores, null), dim=-1)
        association = _masked_softmax(association_logits, torch.cat((assoc_valid, torch.ones_like(null, dtype=torch.bool)), dim=-1))

        if self.use_visual_evidence:
            log_visual, visual_valid, dispersion = self._visual_evidence(
                observation_xyz, observed, feature_maps, metas, position, prior_mode_probs, valid, indices, mode_valid,
            )
        else:
            log_visual = torch.zeros_like(mode_probs)
            visual_valid = torch.zeros_like(mode_valid)
            dispersion = torch.zeros_like(nearest)
        observation_variance = (F.softplus(self.uncertainty_head(feature).float()) + self.variance_min).clamp(
            self.variance_min, self.variance_max,
        )
        variance_sum = history_variance + observation_variance[..., None, None, :]
        mahalanobis = (delta.square() / variance_sum).sum(dim=-1)
        log_geo = -0.5 * (mahalanobis + variance_sum.log().sum(dim=-1) + 2 * math.log(2 * math.pi))
        geometry_valid = observed[..., None, None] & mode_valid
        likelihood_valid = geometry_valid & self.use_geometry_likelihood
        log_geo = torch.where(likelihood_valid, log_geo, 0.0)
        updated_mode_probs = _masked_softmax(mode_probs.clamp_min(1e-8).log() + log_geo + log_visual, mode_valid)
        # No observation likelihood means the conditional mode distribution
        # stays exactly the prior, including modes with zero probability.
        updated_mode_probs = torch.where(
            (likelihood_valid | visual_valid).any(dim=-1, keepdim=True), updated_mode_probs, mode_probs,
        )

        if self.use_history_rejection:
            visual_quality = (log_visual * updated_mode_probs).sum(dim=-1)
            reliability_input = torch.cat((identity, visual_quality[..., None], visual_valid.any(-1, keepdim=True),
                                           association[..., :-1, None]), dim=-1)
            reliability_logits = self.reliability_head(reliability_input).squeeze(-1).float()
            # Use an absolute-distance conflict cue as well as the probabilistic
            # mode likelihood. Inflating uncertainty cannot remove this penalty.
            reliability_logits = (reliability_logits - 0.8 * (conflict - 0.75).relu()).masked_fill(~assoc_valid, MASK_LOGIT)
            reliability = reliability_logits.sigmoid() * assoc_valid
        else:
            reliability_logits = torch.zeros_like(nearest).masked_fill(~assoc_valid, MASK_LOGIT)
            reliability = assoc_valid.float()

        gain = history_variance / variance_sum
        updated_position = torch.where(geometry_valid[..., None], history_position + gain * delta, history_position)
        updated_variance = torch.where(geometry_valid[..., None], (1 - gain) * history_variance, history_variance)
        updated_variance = updated_variance.clamp(self.variance_min, self.variance_max)
        return (association_logits, association, reliability_logits, reliability,
                updated_position, updated_variance, observation_variance, updated_mode_probs, visual_valid, dispersion)

    def _visual_evidence(
        self, current_xyz, observed, feature_maps, metas, position, mode_probs, valid, indices, mode_valid,
    ):
        reps, rep_valid, assignment, dispersion = _representatives(
            position, mode_probs, valid, self.merge_distance, self.max_sampled_hypotheses,
        )
        points = torch.cat((current_xyz.masked_fill(~observed[..., None], 0), reps.flatten(1, 2)), dim=1)
        projectable = torch.cat((observed, rep_valid.flatten(1, 2)), dim=1)
        sampled, sampled_valid = sample_visual_features(feature_maps, points, projectable, metas)
        encoded = self.visual_encoder(sampled)
        num_queries = current_xyz.shape[1]
        observation = encoded[:, :num_queries, None, None, :]
        history = encoded[:, num_queries:].unflatten(1, reps.shape[1:3])
        history_valid = sampled_valid[:, num_queries:].unflatten(1, reps.shape[1:3])
        history = history.gather(2, assignment[..., None].expand(-1, -1, -1, history.shape[-1]))
        history_valid = history_valid.gather(2, assignment)
        paired_history = _gather(history, indices)
        visual_valid = _gather(history_valid, indices) & sampled_valid[:, :num_queries, None, None] & mode_valid
        scores = self.visual_score(torch.cat((observation.expand_as(paired_history), paired_history), dim=-1))
        return (2 * scores.squeeze(-1).float().tanh() * visual_valid, visual_valid, _gather(dispersion, indices))

    def _feedback(self, feature, anchor, indices, prior, association, weights, mass,
                  motion_features, position, variance, mode_valid):
        if not self.use_perception_feedback:
            return feature, anchor
        if self.variant == 'E':
            value = _gather(self.value(prior['instance_feature']), indices)
            context = (association[..., :-1, None] * value).sum(dim=-2)
            residual = self.attention_out(context.to(feature.dtype)) * mode_valid.any(dim=(-1, -2))[..., None]
            return feature + residual.to(feature.dtype), anchor

        # Preserve null and rejection mass by applying it exactly once. The
        # conditional average defines the residual direction only.
        conditional = weights / mass[..., None, None].clamp_min(1e-8)
        offsets = position - anchor[..., None, None, :2].float().nan_to_num()
        summary = torch.cat((motion_features.float(), offsets / self.search_distance, variance.log()), dim=-1)
        context = (conditional[..., None] * summary).sum(dim=(-2, -3))
        feature_delta, xy_delta = self.feedback(context.to(feature.dtype)).split((self.embed_dims, 2), dim=-1)
        refined = feature + mass[..., None].to(feature.dtype) * feature_delta.to(feature.dtype)
        xy = anchor[..., :2] + (self.position_limit * mass[..., None] * xy_delta.float().tanh()).to(anchor.dtype)
        return refined, torch.cat((xy, anchor[..., 2:]), dim=-1)
