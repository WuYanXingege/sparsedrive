"""Condition native motion queries on the probability of reliable history."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MODE_ALIGNMENTS = ("learned", "fixed_index", "geometry")


class BeliefMotionDecoder(nn.Module):
    """Align native queries to historical modes without a shared mode index."""

    def __init__(
        self,
        embed_dims=256,
        belief_dim=64,
        variance_floor=0.04,
        variance_ceiling=64.0,
        enable_conditioning=True,
    ):
        super().__init__()
        if not 0 < variance_floor < 1 < variance_ceiling:
            raise ValueError("Variance bounds must include the 1 m² initialization.")
        self.variance_floor = variance_floor
        self.variance_ceiling = variance_ceiling
        self.enable_conditioning = enable_conditioning
        self.mode_alignment = "learned"
        if enable_conditioning:
            self.current_encoder = nn.Linear(embed_dims, belief_dim, bias=False)
            self.history_encoder = nn.Sequential(
                nn.Linear(belief_dim + 4, belief_dim),
                nn.LayerNorm(belief_dim),
            )
            self.null_logit = nn.Parameter(torch.tensor(-1.0))
            self.feedback = nn.Linear(belief_dim, embed_dims, bias=False)
            nn.init.normal_(self.feedback.weight, std=1e-3)

        # These heads share the exact features written to memory. Their current
        # likelihood loss trains the compression even though memory is detached.
        self.compression = nn.Sequential(
            nn.Linear(embed_dims, belief_dim),
            nn.LayerNorm(belief_dim),
        )
        self.mode_correction = nn.Linear(belief_dim, 1)
        self.log_variance = nn.Linear(belief_dim, 2)
        nn.init.normal_(self.mode_correction.weight, std=1e-2)
        nn.init.zeros_(self.mode_correction.bias)
        nn.init.normal_(self.log_variance.weight, std=1e-2)
        raw = math.log(math.expm1(1.0 - variance_floor))
        nn.init.constant_(self.log_variance.bias, raw)

    def condition(self, motion_query, posterior, *, motion_anchor=None):
        """Residual 6×6 alignment for each proposed historical identity."""
        if not self.enable_conditioning or posterior is None:
            return motion_query

        historical = posterior["motion_features"]
        position = posterior["position"].float() / 20.0
        uncertainty = posterior["variance"].float().clamp_min(self.variance_floor).log()
        history = self.history_encoder(
            torch.cat((historical, position, uncertainty), dim=-1).to(historical.dtype)
        )
        if self.mode_alignment == "learned":
            query = self.current_encoder(motion_query)
        # Broadcast one current mode against each historical mode, even when
        # their native order differs. All masks and normalization are FP32.
        with torch.autocast(device_type=motion_query.device.type, enabled=False):
            if self.mode_alignment == "learned":
                query = F.normalize(query.float(), dim=-1)
                normalized_history = F.normalize(history.float(), dim=-1)
                logits = torch.einsum("bnqd,bnjkd->bnjqk", query, normalized_history) * 3.0
            elif self.mode_alignment == "fixed_index":
                same_mode = torch.eye(motion_query.shape[-2], historical.shape[-2],
                                      dtype=torch.bool, device=history.device)
                # All mass is available only to the corresponding mode and null.
                logits = history.new_zeros(same_mode.shape, dtype=torch.float32).masked_fill(~same_mode, -torch.inf)
            elif self.mode_alignment == "geometry":
                if "endpoint_displacement" not in posterior:
                    return motion_query
                logits = self._geometry_logits(motion_anchor, posterior)
            else:
                raise ValueError(f"Unknown BCMD mode alignment: {self.mode_alignment}")
            logits = logits + posterior["mode_probs"].float().clamp_min(1e-8).log().unsqueeze(-2)
            valid = posterior["valid"].unsqueeze(-2)
            logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
            null = self.null_logit.float().expand(*logits.shape[:-1], 1)
            alignment = torch.cat((logits, null), dim=-1).softmax(dim=-1)[..., :-1]
            # Alignment normalizes a conditional distribution over modes and
            # null. Identity/reliability mass is applied exactly once.
            candidate_mass = posterior["weights"].float().sum(dim=-1)
            context = torch.einsum(
                "bnjqk,bnjkd,bnj->bnqd", alignment, history.float(), candidate_mass
            )
        residual = self.feedback(context.to(dtype=motion_query.dtype))
        return motion_query + residual.to(dtype=motion_query.dtype)

    @staticmethod
    def _geometry_logits(motion_anchor, posterior):
        # The anchors already contain cumulative 2 Hz XY displacements in
        # current LiDAR axes. Compare both paths at the old prediction's end time.
        anchor = F.pad(motion_anchor.float(), (0, 0, 1, 0))
        time = (posterior["remaining_seconds"] / 0.5).clamp(0, anchor.shape[-2] - 1)
        low = time.long()
        high = (low + 1).clamp_max(anchor.shape[-2] - 1)
        batch = torch.arange(anchor.shape[0], device=anchor.device)[:, None, None]
        query = torch.arange(anchor.shape[1], device=anchor.device)[None, :, None]
        anchor_by_time = anchor.transpose(2, 3)
        start = anchor_by_time[batch, query, low]
        end = anchor_by_time[batch, query, high]
        current = torch.lerp(start, end, (time - low)[..., None, None])
        residual = current.unsqueeze(-2) - posterior["endpoint_displacement"].float().unsqueeze(-3)
        return -torch.linalg.vector_norm(residual, dim=-1) / 2.0

    def predict(self, motion_query, motion_cls):
        """Separate normalized mixture and bounded diagonal variance heads."""
        motion_features = self.compression(motion_query)
        delta = self.mode_correction(motion_features).squeeze(-1)
        raw_variance = self.log_variance(motion_features)
        # Native focal scores are independent sigmoid probabilities. Use their
        # log scores as initialization, without changing the original loss or
        # replacing the scores used by the official motion evaluator.
        mode_logits = F.logsigmoid(motion_cls.float()) + delta.float()
        variance = (F.softplus(raw_variance.float()) + self.variance_floor).clamp_max(
            self.variance_ceiling
        )
        return {
            "mode_logits": mode_logits,
            "mode_probs": mode_logits.softmax(dim=-1),
            "variance": variance,
            "motion_features": motion_features,
        }
