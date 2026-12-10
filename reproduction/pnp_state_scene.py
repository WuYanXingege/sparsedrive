"""Explicit temporal boundaries for batch-one SparseDrive evaluation."""
import hashlib
import json
from pathlib import Path


BANK_FIELDS = ("cached_feature", "cached_anchor", "metas", "mask", "confidence",
               "temp_confidence", "instance_id", "prev_id")
QUEUE_FIELDS = ("metas", "prev_instance_id", "prev_confidence", "period", "instance_feature_queue",
                "anchor_queue", "prev_ego_status", "ego_period", "ego_feature_queue", "ego_anchor_queue")


def is_empty(value, field):
    if value is None:
        return True
    if field == "prev_id":
        return int(value) == 0
    return isinstance(value, list) and len(value) == 0


class SceneReset:
    """Reset only model history, immediately before forwarding the new scene's first frame."""

    def __init__(self, model, dataset):
        if model.training:
            raise ValueError("Scene isolation requires eval mode")
        head = model.head
        self.components = {
            "head.det_head.instance_bank": (head.det_head.instance_bank, BANK_FIELDS),
            "head.map_head.instance_bank": (head.map_head.instance_bank, BANK_FIELDS),
            "head.motion_plan_head.instance_queue": (head.motion_plan_head.instance_queue, QUEUE_FIELDS),
        }
        self.samplers = {name + ".sampler": decoder.sampler for name, decoder in
                         (("head.det_head", head.det_head), ("head.map_head", head.map_head))
                         if hasattr(decoder.sampler, "dn_metas")}
        self.scene_for = {r["token"]: r["scene_token"] for r in dataset.data_infos}
        if len(self.scene_for) != len(dataset):
            raise ValueError("Duplicate sample tokens in evaluation dataset")
        self.previous_scene = None
        self.events = []
        self.tokens = []

    def identify(self, batch):
        metadata = batch["img_metas"].data[0]
        if len(metadata) != 1:
            raise ValueError("Explicit scene reset requires batch size one")
        token = metadata[0]["token"]
        scene = self.scene_for[token]
        supplied = metadata[0].get("scene_token")
        if not scene or (supplied is not None and supplied != scene):
            raise ValueError(f"Scene identity disagrees for sample {token}")
        return token, scene

    def state(self):
        state = {name: {field: is_empty(getattr(obj, field), field) for field in fields}
                 for name, (obj, fields) in self.components.items()}
        state.update({name: {"dn_metas": obj.dn_metas is None} for name, obj in self.samplers.items()})
        return state

    def prepare(self, batch):
        token, scene = self.identify(batch)
        if scene != self.previous_scene:
            before = self.state()
            for obj, _ in self.components.values():
                obj.reset()
            for obj in self.samplers.values():
                obj.dn_metas = None
            after = self.state()
            if not all(all(fields.values()) for fields in after.values()):
                raise RuntimeError(f"Residual temporal state before model forward at {token}: {after}")
            self.events.append(dict(frame_index=len(self.tokens), sample_token=token, scene_token=scene,
                                    previous_scene_token=self.previous_scene, first_frame=self.previous_scene is None,
                                    empty_fields_before=before, empty_fields_after=after))
        self.previous_scene = scene
        self.tokens.append(token)

    def save(self, path):
        if len(self.tokens) != len(self.scene_for) or set(self.tokens) != self.scene_for.keys():
            raise ValueError("Incomplete or duplicated sample in evaluation trace")
        digest = hashlib.sha256("\n".join(self.tokens).encode()).hexdigest()
        report = dict(policy="scene_reset", frames=len(self.tokens), switches=len(self.events)-1,
                      scene_count=len({e["scene_token"] for e in self.events}), sequence_sha256=digest,
                      component_resets=list(self.components),
                      temporal_dn={k: dict(num_temp_dn_groups=v.num_temp_dn_groups) for k,v in self.samplers.items()},
                      events=self.events)
        Path(path).write_text(json.dumps(report, indent=2) + "\n")
