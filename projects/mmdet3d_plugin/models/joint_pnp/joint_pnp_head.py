import torch
from mmdet.models import HEADS

from ..sparsedrive_head import SparseDriveHead
from .joint_refinement import JointRefinement


@HEADS.register_module()
class JointPnPHead(SparseDriveHead):
    def __init__(self, variant='A', **kwargs):
        super().__init__(**kwargs)
        self.variant = variant
        if variant == 'A':
            return
        if (self.motion_plan_head.fut_mode, self.motion_plan_head.fut_ts) != (6, 12):
            raise ValueError('The joint experiment requires six modes and twelve future steps')
        if self.motion_plan_head.final_refinement < 0:
            raise ValueError('The joint experiment requires a native motion refinement')
        # New modules are built on CPU. Restore the public initialization stream
        # so the remaining native modules and training augmentation match A.
        with torch.random.fork_rng(devices=[]):
            self.joint_refinement = JointRefinement(self.motion_plan_head.embed_dims, variant)

    def forward(self, feature_maps, metas):
        if self.variant == 'A':
            return super().forward(feature_maps, metas)

        frame = {}
        def refine_detection(feature, anchor, class_logits):
            anchor_embed = self.det_head.anchor_encoder(anchor)
            modes, cls, reg = self.motion_plan_head.coarse_motion(feature, anchor, anchor_embed, class_logits)
            # Native regression gives consecutive LiDAR-axis displacements. Use
            # the pre-refinement center, with one cumulative sum and one translation.
            positions = reg[..., :2, :].float().cumsum(dim=-2) + anchor[:, :, None, None, :2].float()
            delta, frame['futures'] = self.joint_refinement(feature, anchor_embed, modes, positions)
            if self.training:
                frame['coarse'] = dict(classification=[cls], prediction=[reg])
                frame['joint_current_residual_norm'] = delta.detach().float().norm(dim=-1).mean()
            return feature + delta, anchor

        def condition_motion(native_query):
            delta = self.joint_refinement.motion_residual(native_query, frame['futures'])
            if self.training:
                frame['joint_future_residual_norm'] = delta.detach().float().norm(dim=-1).mean()
            return native_query + delta

        detection = self.det_head(feature_maps, metas, feedback=refine_detection)
        mapping = self.map_head(feature_maps, metas)
        motion, planning = self.motion_plan_head(
            detection, mapping, feature_maps, metas, self.det_head.anchor_encoder,
            self.det_head.instance_bank.mask, self.det_head.instance_bank.anchor_handler,
            final_motion_query_conditioner=condition_motion,
        )
        if self.training:
            motion['coarse'] = frame['coarse']
            motion['joint_current_residual_norm'] = frame['joint_current_residual_norm']
            motion['joint_future_residual_norm'] = frame['joint_future_residual_norm']
        return detection, mapping, motion, planning

    def loss(self, model_outs, data):
        losses = super().loss(model_outs, data)
        if self.variant != 'A':
            motion = model_outs[2]
            coarse_losses = self.motion_plan_head.loss_motion(
                motion['coarse'], data, dict(indices=self.det_head.sampler.indices)
            )
            losses.update({f'coarse_{name}': 0.25 * value for name, value in coarse_losses.items()})
            losses['joint_current_residual_norm'] = motion['joint_current_residual_norm']
            losses['joint_future_residual_norm'] = motion['joint_future_residual_norm']
        return losses
