"""Bounded, detached motion memory in the augmented LiDAR reference frame."""

from collections import deque

import numpy as np
import torch
from torch import nn


def _gather_instances(tensor, indices):
    batch = torch.arange(indices.shape[0], device=indices.device)[:, None]
    return tensor[batch, indices]


def _frame_meta(metas, device):
    images = metas["img_metas"]
    # Subtract timestamps in float64. Float32 epoch seconds lose frame spacing.
    timestamp = torch.as_tensor(
        metas["timestamp"], device=device, dtype=torch.float64
    ).detach().reshape(-1)
    scenes = tuple(meta["scene_token"] for meta in images)
    pose = torch.as_tensor(
        np.stack([meta["T_global"] for meta in images]),
        device=device,
        dtype=torch.float64,
    )
    inverse = torch.as_tensor(
        np.stack([meta["T_global_inv"] for meta in images]),
        device=device,
        dtype=torch.float64,
    )
    return timestamp, scenes, pose, inverse


class BeliefMemory(nn.Module):
    """Track per-stream snapshots of all K predictions for a bounded query set.

    The instance budget is shared equally by the history slots. A valid recent
    occurrence of an ID supersedes the older one within a stream.
    """

    def __init__(
        self,
        num_instances=128,
        history_frames=2,
        step_seconds=0.5,
        max_gap_seconds=1.5,
        min_detection_score=0.05,
        max_distance=70.0,
        process_noise=0.5,
        variance_floor=0.04,
        variance_ceiling=64.0,
    ):
        super().__init__()
        if not 0 < history_frames <= num_instances:
            raise ValueError("The instance budget must cover every history slot.")
        if step_seconds <= 0 or max_gap_seconds <= 0 or process_noise < 0:
            raise ValueError("Invalid history timing or process noise.")
        if not 0 < variance_floor <= variance_ceiling:
            raise ValueError("Invalid variance bounds.")
        self.per_frame = num_instances // history_frames
        self.step_seconds = step_seconds
        self.max_gap_seconds = max_gap_seconds
        self.min_detection_score = min_detection_score
        self.max_distance = max_distance
        self.process_noise = process_noise
        self.variance_floor = variance_floor
        self.variance_ceiling = variance_ceiling
        self._history = deque(maxlen=history_frames)
        self._next_frame_index = 0

    @property
    def last_frame_index(self):
        return self._next_frame_index - 1 if self._history else None

    def reset(self):
        self._history.clear()

    def _continuous(self, time, scenes, snapshot):
        same_scene = torch.tensor(
            [current == prior for current, prior in zip(scenes, snapshot["scenes"])],
            device=time.device,
            dtype=torch.bool,
        )
        dt = time - snapshot["timestamp"]
        return same_scene & (dt > 0) & (dt <= self.max_gap_seconds)

    def _interpolate(self, trajectories, dt):
        # Sample 0 is the current box, followed by the native 2 Hz predictions.
        upper_limit = trajectories.shape[-2] - 1
        t = (dt / self.step_seconds).clamp(0, upper_limit).float()
        low = t.long()
        high = (low + 1).clamp(max=upper_limit)
        index_shape = (*trajectories.shape[:3], 1, trajectories.shape[-1])
        p0 = trajectories.gather(-2, low[:, None, None, None, None].expand(index_shape))
        p1 = trajectories.gather(-2, high[:, None, None, None, None].expand(index_shape))
        return torch.lerp(p0[..., 0, :], p1[..., 0, :], (t - low)[:, None, None, None])

    def propagate(self, metas, *, include_alignment_geometry=False):
        """Return the current-frame prior. Invalid stream lanes carry zero mass."""
        if not self._history:
            return None
        recent = self._history[-1]
        device = recent["position"].device
        time, scenes, _, inverse = _frame_meta(metas, device)
        if time.shape != recent["timestamp"].shape:
            self.reset()
            return None
        continuity = self._continuous(time, scenes, recent)
        candidates = []
        for entry in reversed(self._history):
            elapsed = time - entry["timestamp"]
            same_scene = torch.tensor(
                [a == b for a, b in zip(scenes, entry["scenes"])], device=device
            )
            horizon = (entry["position"].shape[-2] - 1) * self.step_seconds
            temporal = continuity & same_scene & (elapsed > 0) & (elapsed <= horizon)
            age = elapsed.float().nan_to_num(0.0, 0.0, 0.0).clamp(0, horizon)
            current = self._propagate_snapshot(entry, inverse, age, temporal, include_alignment_geometry)
            if include_alignment_geometry:
                current["remaining_seconds"] = (horizon - age)[:, None].expand_as(entry["existence"])

            # Ignore older copies of an ID as long as a valid newer copy exists.
            for newer in candidates:
                duplicate = (
                    (current["instance_id"][:, :, None] == newer["instance_id"][:, None, :])
                    & (current["instance_id"][:, :, None] >= 0)
                    & newer["valid"].any(dim=-1)[:, None, :]
                ).any(dim=-1)
                current["valid"] = current["valid"] & ~duplicate.unsqueeze(-1)
            candidates.append(current)

        merged = {key: torch.cat([entry[key] for entry in candidates], dim=1)
                  for key in candidates[0]}
        probabilities = merged["mode_probs"] * merged["valid"]
        merged["mode_probs"] = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return merged

    def _propagate_snapshot(self, entry, inverse, age, temporal, include_alignment_geometry):
        with torch.autocast(device_type=age.device.type, enabled=False):
            transform = (inverse @ entry["pose"]).float()
            valid_pose = transform.isfinite().all(dim=(-2, -1))
            transform = transform.nan_to_num(0.0, 0.0, 0.0)
            position = self._interpolate(entry["position"], age)
            rotation = transform[:, :3, :3]
            if include_alignment_geometry:
                displacement = entry["position"][..., -1, :] - position
                endpoint_displacement = torch.einsum("bij,bmkj->bmki", rotation[:, :2], displacement)
            position = torch.einsum("bij,bmkj->bmki", rotation, position)
            position = position + transform[:, None, None, :3, 3]
            # diag(R Sigma R^T), dropping off-diagonals. Z is held fixed in
            # the native forecast and has no predicted covariance.
            variance = torch.einsum(
                "bij,bmkj->bmki",
                rotation[:, :2, :2].square(),
                entry["variance"] + self.process_noise * age[:, None, None, None].square(),
            ).clamp(self.variance_floor, self.variance_ceiling)
            valid = (
                entry["valid"] & (temporal & valid_pose)[:, None, None]
                & (position[..., :2].square().sum(dim=-1) <= self.max_distance ** 2)
            )

        current = {
            "position": position,
            "variance": variance,
            "mode_probs": entry["mode_probs"],
            "motion_features": entry["motion_features"],
            "instance_feature": entry["instance_feature"],
            "class_probs": entry["class_probs"],
            "existence": entry["existence"],
            "instance_id": entry["instance_id"],
            "valid": valid,
            "age": age[:, None].expand_as(entry["existence"]),
            "frame_index": entry["frame_index"],
            "query_indices": entry["query_indices"],
        }
        if include_alignment_geometry:
            current["endpoint_displacement"] = endpoint_displacement
        return current

    @torch.no_grad()
    def update(self, det_output, motion_output, metas, existence_logits):
        """Write final predictions and return the selected original query indices."""
        boxes = det_output["prediction"][-1].float()
        time, scenes, pose, _ = _frame_meta(metas, boxes.device)
        if self._history and time.shape != self._history[-1]["timestamp"].shape:
            self.reset()
        if self._history:
            continuity = self._continuous(time, scenes, self._history[-1])
            # Invalidate old lanes even if their original scene reappears later.
            for entry in self._history:
                entry["valid"] = entry["valid"] & continuity[:, None, None]
        classes = det_output["classification"][-1].float().sigmoid()
        score = classes.amax(dim=-1)
        existence = existence_logits.float().sigmoid()
        query_indices = (0.5 * (score + existence)).nan_to_num(-1.0).topk(
            min(self.per_frame, boxes.shape[1]), dim=1
        ).indices
        score = _gather_instances(score, query_indices)
        existence = _gather_instances(existence, query_indices)
        centers = _gather_instances(boxes[..., :3], query_indices)
        offsets = _gather_instances(motion_output["prediction"][-1].float(), query_indices)
        trajectory = torch.cat((torch.zeros_like(offsets[..., :1, :]), offsets), dim=-2)
        xy = trajectory.cumsum(dim=-2) + centers[:, :, None, None, :2]
        position = torch.cat((xy, centers[:, :, None, None, 2:].expand_as(xy[..., :1])), dim=-1)
        variance = _gather_instances(motion_output["variance"].float(), query_indices)
        if variance.ndim == 5:
            variance = variance.mean(dim=-2)
        modes = _gather_instances(motion_output["mode_probs"].float(), query_indices)
        features = _gather_instances(motion_output["motion_features"], query_indices)
        identifiers = det_output.get("instance_id")
        if identifiers is None:
            identifiers = torch.full_like(query_indices, -1)
        else:
            identifiers = _gather_instances(identifiers, query_indices)
        valid = (
            position.isfinite().all(dim=(-1, -2))
            & variance.isfinite().all(dim=-1)
            & (variance > 0).all(dim=-1)
            & modes.isfinite() & (modes > 0)
            & features.isfinite().all(dim=-1)
            & (score >= self.min_detection_score).unsqueeze(-1)
            & existence.isfinite().unsqueeze(-1)
        )
        self._history.append({
            "timestamp": time, "scenes": scenes, "pose": pose,
            "position": position.nan_to_num(0.0, 0.0, 0.0),
            "variance": variance.nan_to_num(self.variance_ceiling).clamp(
                self.variance_floor, self.variance_ceiling
            ),
            "mode_probs": modes.nan_to_num(0.0, 0.0, 0.0),
            "motion_features": features.nan_to_num(0.0, 0.0, 0.0),
            "instance_feature": _gather_instances(
                det_output["instance_feature"], query_indices
            ).nan_to_num(0.0, 0.0, 0.0),
            "class_probs": _gather_instances(classes, query_indices).nan_to_num(0.0, 0.0, 0.0),
            "existence": existence.nan_to_num(0.0, 0.0, 0.0),
            "instance_id": identifiers, "valid": valid, "query_indices": query_indices,
            "frame_index": torch.full_like(query_indices, self._next_frame_index),
        })
        self._next_frame_index += 1
        return query_indices
