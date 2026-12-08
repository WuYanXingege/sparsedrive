import torch
from mmdet.models import HEADS

from ..sparsedrive_head import SparseDriveHead
from .belief_losses import BeliefSupervision


@HEADS.register_module()
class EBPnPHead(SparseDriveHead):
    """Run a single detector pass and commit its corrected state once."""

    def __init__(self, belief_config=None, **kwargs):
        super().__init__(**kwargs)
        config = belief_config or {}
        self.variant = config.get('variant', 'A')
        if self.variant not in ('A', 'B', 'C', 'D', 'E'):
            raise ValueError(f'Unrecognized EB-PnP variant {self.variant}')
        if self.variant == 'A':
            return

        from .belief_memory import BeliefMemory
        from .belief_motion_decoder import BeliefMotionDecoder
        from .evidence_update import EvidenceUpdate

        self.belief_memory = BeliefMemory(**config.get('memory', {}))
        self.belief_update = EvidenceUpdate(variant=self.variant, **config.get('evidence', {}))
        self.belief_decoder = BeliefMotionDecoder(
            enable_conditioning=self.variant == 'D', **config.get('decoder', {})
        )
        self.belief_supervision = BeliefSupervision(config.get('loss_weights', {}))
        self.belief_intervention = None
        self.capture_belief = False
        self.belief_diagnostics = None

    def forward(self, feature_maps, metas):
        if self.variant == 'A':
            return super().forward(feature_maps, metas)

        if self.belief_decoder.mode_alignment == 'geometry':
            prior = self.belief_memory.propagate(metas, include_alignment_geometry=True)
        else:
            prior = self.belief_memory.propagate(metas)
        prior, missing = self.intervene(prior)
        posterior = {}

        def feedback(feature, anchor, class_logits):
            visible = None if not missing else torch.zeros_like(anchor[..., 0], dtype=torch.bool)
            refined_feature, refined_anchor, state = self.belief_update(
                feature, anchor, class_logits, feature_maps, metas, prior,
                observation_valid=visible,
            )
            if prior is not None and 'endpoint_displacement' in prior:
                indices = state['indices'].clamp_min(0)
                batch = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
                state['endpoint_displacement'] = prior['endpoint_displacement'][batch, indices]
                state['remaining_seconds'] = prior['remaining_seconds'][batch, indices]
            posterior.update(state)
            if self.training:
                delta = (refined_anchor[..., :2] - anchor[..., :2]).detach().float()
                posterior['anchor_shift_m'] = torch.linalg.vector_norm(delta, dim=-1).mean()
            if self.capture_belief and not self.training:
                self.belief_diagnostics = {
                    key: value.detach() for key, value in state.items() if torch.is_tensor(value)
                }
                self.belief_diagnostics['pre_feedback_anchor'] = anchor.detach()
                self.belief_diagnostics['feedback_anchor'] = refined_anchor.detach()
                if prior is not None:
                    for key in ('frame_index', 'query_indices', 'valid'):
                        self.belief_diagnostics[f'source_{key}'] = prior[key].detach()
            return refined_feature, refined_anchor

        detection = self.det_head(feature_maps, metas, feedback=feedback)
        mapping = self.map_head(feature_maps, metas)
        motion, planning = self.motion_plan_head(
            detection, mapping, feature_maps, metas,
            self.det_head.anchor_encoder, self.det_head.instance_bank.mask,
            self.det_head.instance_bank.anchor_handler,
            belief_decoder=self.belief_decoder, posterior=posterior,
            condition_motion=self.variant == 'D',
        )
        self.belief_memory.update(detection, motion, metas, posterior['existence_logits'])
        if self.training:
            motion['belief_prior'] = prior
            motion['belief_posterior'] = posterior
            motion['belief_frame_index'] = self.belief_memory.last_frame_index
        return detection, mapping, motion, planning

    def loss(self, model_outs, data):
        losses = super().loss(model_outs, data)
        if self.variant != 'A':
            detection, _, motion, _ = model_outs
            losses.update(self.belief_supervision(
                detection, motion, data, self.det_head.sampler.indices,
                calibrated=self.variant in ('C', 'D'),
            ))
        return losses

    def intervene(self, prior):
        """Perturb only model history for controlled inference experiments."""
        option = self.belief_intervention
        if option is None or prior is None:
            return prior, False
        kind, size = option
        if kind == 'missing':
            return prior, True
        changed = prior.copy()
        if kind in ('geometry', 'wrong_modes', 'conflict'):
            position = prior['position'].clone()
            position[..., 0] += size
            changed['position'] = position
        elif kind == 'wrong_some':
            position = prior['position'].clone()
            position[..., :2, 0] += size
            changed['position'] = position
        elif kind == 'wrong_probabilities':
            changed['mode_probs'] = prior['mode_probs'].flip(dims=(2,))
        elif kind == 'wrong_features':
            changed['motion_features'] = prior['motion_features'].roll(1, dims=2)
        elif kind == 'identity':
            for key in ('motion_features', 'instance_feature', 'class_probs', 'instance_id',
                        'frame_index', 'query_indices'):
                changed[key] = prior[key].roll(1, dims=1)
        elif kind == 'mode_permutation':
            for key in ('position', 'variance', 'mode_probs', 'motion_features', 'valid'):
                changed[key] = prior[key].flip(dims=(2,))
            if 'endpoint_displacement' in prior:
                changed['endpoint_displacement'] = prior['endpoint_displacement'].flip(dims=(2,))
        else:
            raise ValueError(f'Unknown prior intervention {kind}')
        return changed, False
