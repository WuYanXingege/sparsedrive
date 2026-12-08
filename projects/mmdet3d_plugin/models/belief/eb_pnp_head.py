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
        from .orbu import ORBU

        self.orbu = config.get('orbu', False)
        self.belief_memory = BeliefMemory(**config.get('memory', {}))
        self.belief_update = (ORBU(**config.get('evidence', {})) if self.orbu
                              else EvidenceUpdate(variant=self.variant, **config.get('evidence', {})))
        self.belief_decoder = BeliefMotionDecoder(
            enable_conditioning=self.variant == 'D', **config.get('decoder', {})
        )
        self.belief_supervision = BeliefSupervision(config.get('loss_weights', {}))
        self.belief_intervention = None
        self.capture_belief = False
        self.belief_diagnostics = None
        self.belief_observer = None
        self.intervention_seed = torch.initial_seed()

    def forward(self, feature_maps, metas):
        if self.variant == 'A':
            return super().forward(feature_maps, metas)

        if self.belief_decoder.mode_alignment == 'geometry':
            prior = self.belief_memory.propagate(metas, include_alignment_geometry=True)
        else:
            prior = self.belief_memory.propagate(metas)
        training_view = None
        if self.orbu:
            from .orbu_interventions import TRAIN_INTERVENTIONS, masks, observation_view, training_intervention

            geometry = visual = True
            if self.belief_intervention is not None and not self.training:
                kind, size = self.belief_intervention
                if kind in TRAIN_INTERVENTIONS:
                    prior, geometry, visual = observation_view(prior, kind, size)
                else:
                    prior, _ = self.intervene(prior)
            if self.training:
                self.study_intervention = 'clean'
                if prior is not None:
                    iteration = getattr(self, 'study_microstep', (self.belief_memory.last_frame_index or 0) + 1)
                    condition, view = training_intervention(self.intervention_seed, iteration, prior)
                    self.study_intervention = condition
                    if condition != 'clean':
                        training_view = (condition, view)
        else:
            prior, missing = self.intervene(prior)
        posterior = {}
        auxiliary = {}

        def feedback(feature, anchor, class_logits):
            continuity = self.continuity_ids(anchor) if self.orbu else None
            if self.orbu:
                refined_feature, refined_anchor, state = self.belief_update(
                    feature, anchor, class_logits, feature_maps, metas, prior,
                    continuity_ids=continuity, **masks(anchor, geometry, visual),
                )
                if training_view is not None:
                    condition, (read_prior, has_geometry, has_visual) = training_view
                    _, _, read_state = self.belief_update(
                        feature, anchor, class_logits, feature_maps, metas, read_prior,
                        continuity_ids=continuity, apply_feedback=False, **masks(anchor, has_geometry, has_visual),
                    )
                    auxiliary.update(condition=condition, prior=read_prior, posterior=read_state)
            else:
                visible = None if not missing else torch.zeros_like(anchor[..., 0], dtype=torch.bool)
                refined_feature, refined_anchor, state = self.belief_update(
                    feature, anchor, class_logits, feature_maps, metas, prior, observation_valid=visible,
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
                self.belief_diagnostics['feature_shift'] = torch.linalg.vector_norm(
                    (refined_feature - feature).detach().float(), dim=-1,
                )
                if prior is not None:
                    for key in ('frame_index', 'query_indices', 'valid'):
                        self.belief_diagnostics[f'source_{key}'] = prior[key].detach()
            if self.belief_observer is not None and not self.training:
                self.belief_observer(feature, anchor, class_logits, feature_maps, metas, prior, state, continuity)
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
            if auxiliary:
                motion['belief_auxiliary'] = auxiliary
        return detection, mapping, motion, planning

    def continuity_ids(self, anchor):
        bank = self.det_head.instance_bank
        if bank.instance_id is None or bank.mask is None:
            return None
        ids = bank.instance_id[:, :bank.num_temp_instances]
        ids = ids.masked_fill(~bank.mask[:, None], -1)
        return torch.nn.functional.pad(ids, (0, anchor.shape[1] - ids.shape[1]), value=-1)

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
        if kind in ('geometry', 'wrong_modes', 'conflict', 'missing_conflict'):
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
        return changed, kind == 'missing_conflict'
